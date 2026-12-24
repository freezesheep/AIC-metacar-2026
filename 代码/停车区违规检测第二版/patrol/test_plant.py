"""python -B -m unittest patrol.test_plant
python -B -m patrol.test_plant --fit ../停车区违规检测/runs
"""
import csv
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

from patrol.plant import Plant


def cmd(throttle=0., brake=0., steering=0., gear=1):
    return dict(gear=gear, throttle=throttle, brake=brake, steering=steering)


class PlantTest(unittest.TestCase):
    def test_launch_and_delay(self):
        car = Plant(jitter_s=0., startup_s=2.08)
        self.assertEqual(car.sample()["scene_status"]["used_time"], 0.)
        car.step(cmd(.007), .08)
        self.assertEqual(car.gear, 3)
        car.step(cmd(.007), 1.91)
        self.assertEqual((car.speed, car.gear), (0., 1))
        car.step(cmd(.007), .40)
        self.assertGreater(car.speed, .3)
        self.assertGreater(car.peak_accel, 2.5)

    def test_brake_and_reverse(self):
        car = Plant(speed=2., gear=1)
        car.step(cmd(brake=.07, gear=3), .20)
        self.assertEqual(car.gear, 1)
        car.step(cmd(brake=.07, gear=3), 1.)
        self.assertEqual((car.speed, car.gear), (0., 3))
        car.step(cmd(.007, gear=2), 1.)
        self.assertLess(car.speed, 0.)
        car.step(cmd(brake=.08, gear=2), 2.)
        self.assertEqual(car.speed, 0.)

    def test_yaw_and_offset(self):
        car = Plant(speed=2., gear=1)
        car.step(cmd(steering=.5), .5)
        pose = car.sample()["pose_gnss"]
        self.assertLess(car.yaw, 0.)
        self.assertAlmostEqual(pose["ori_z"], -math.degrees(car.yaw))
        self.assertLess(car.y, 1.45 * math.sin(car.yaw))
        self.assertAlmostEqual(pose["vel_x"] * math.cos(car.yaw)
                               + pose["vel_y"] * math.sin(car.yaw), car.speed)

    def test_unclipped_peaks(self):
        for action in [cmd(.010), cmd(brake=.15)]:
            car = Plant(speed=3., gear=1, gain=1.3)
            car.step(action, .8)
            self.assertGreater(car.peak_accel, 5.)

    def test_jitter(self):
        def trial(seed):
            car = Plant(seed=seed)
            for _ in range(8):
                car.step(cmd(.007), .061)
            return car.speed
        self.assertEqual(trial(1), trial(1))
        self.assertNotEqual(trial(1), trial(2))


def _replay(file):
    """每秒重设一次位姿和速度，保留执行器内部状态，避免长时间开环漂移。"""
    with file.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    names = ("t_s", "x_m", "y_m", "speed_mps", "throttle_cmd", "brake_cmd",
             "steering_cmd", "yaw_deg", "accel_mps2")
    data = np.array([[float(row[k] or 0.) for k in names] for row in rows])
    t, x, y, v, throttle, brake, steer, yaw, accel = data.T
    angle = -np.unwrap(np.deg2rad(yaw))
    omega = np.gradient(angle, t)
    lateral = np.gradient(y, t) * np.cos(angle) - np.gradient(x, t) * np.sin(angle)
    corner = (np.abs(steer) > .35) & (v > 1.) & (np.abs(omega) > .10)
    offset = lateral[corner] / omega[corner]
    car = Plant(gear=1, startup_s=2.08, jitter_s=0.)
    car.t = t[0]
    start, errors, acc_errors = t[0] - 1., [], []
    gears = {"DRIVE": 1, "PARKING": 3, "NEUTRAL": 0, "REVERSE": 2}
    for i, dt in enumerate(np.diff(t)):
        if t[i] >= start + 1.:
            start = t[i]
            car.x, car.y, car.yaw, car.speed = x[i], y[i], angle[i], v[i]
        old = car.speed
        car.step(cmd(throttle[i], brake[i], steer[i], gears[rows[i]["gear_cmd"]]), dt)
        j = i + 1
        acc_errors.append((car.speed - old) / dt - accel[j])
        if t[j] >= start + 1.:
            errors.append([t[j] - start, car.speed - v[j], math.hypot(car.x - x[j], car.y - y[j]),
                           math.degrees(math.remainder(car.yaw - angle[j], math.tau))])
    return data, offset, errors, acc_errors


def fit(runs):
    """读取历史 CSV 和样本，仅向第二版 artifacts 写出经验参数复核结果。"""
    files = sorted(runs.glob("*/controls.csv"))
    if not files:
        raise FileNotFoundError(runs)
    sample_path = next(p for f in files for p in (f.parent / "samples").glob("*.json"))
    sample = json.loads(sample_path.read_text(encoding="utf-8-sig"))
    for section, values in Plant().sample().items():
        missing = values.keys() - sample[section].keys()
        if missing:
            raise ValueError(f"{section} 格式差异 {missing}")
    data, offset, errors, acc_errors = zip(*map(_replay, files))
    launch = [d[d[:, 3] > .10, 0][0] for d in data]
    peak = [d[(d[:, 0] > 2.) & (d[:, 0] < 2.5), -1].max() for d in data]
    dt = np.concatenate([np.diff(d[:, 0]) for d in data])
    data = np.concatenate(data)
    errors = np.concatenate(errors)
    acc_errors = np.concatenate(acc_errors)

    def stats(values):
        return dict(zip(("median", "p95", "max"), np.percentile(values, [50, 95, 100]).round(5).tolist()))

    report = {
        "method": "利用相同历史数据估计并复核运动特性，不含碰撞动力学。每约一秒重设实测位姿和速度，保留执行器历史。",
        "settings": {"startup_s": 2.08, "delay_s": .12, "gain": 1., "jitter_s": 0.},
        "controls_csv": [f.parent.name for f in files],
        "sample_schema": sample_path.relative_to(runs).as_posix(),
        "rows": len(data), "windows": len(errors),
        "observed": {
            "dt_s": stats(dt), "speed_mps": stats(data[:, 3]),
            "abs_accel_mps2": stats(abs(data[:, -1])),
            "first_speed_above_0.1_s": stats(launch),
            "launch_peak_mps2": stats(peak),
            "gnss_to_axle_m": stats(np.concatenate(offset)),
            "throttle": stats(data[:, 4]), "brake": stats(data[:, 5]),
            "abs_steering": stats(abs(data[:, 6])),
        },
        "replay": {
            "window_s": stats(errors[:, 0]), "abs_speed_error_mps": stats(abs(errors[:, 1])),
            "distance_error_m": stats(errors[:, 2]), "abs_yaw_error_deg": stats(abs(errors[:, 3])),
            "frame_accel_rmse_mps2": round(float(np.sqrt(np.mean(acc_errors ** 2))), 5),
        },
        "limitations": "超出实测速度、驱动力及转角范围是外推。历史含异常瞬态，离线峰值不能代替平台实测。",
    }
    output = Path(__file__).resolve().parents[1] / "artifacts" / "patrol" / "plant_fit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--fit"]:
        fit(Path(sys.argv[2]))
    else:
        unittest.main()
