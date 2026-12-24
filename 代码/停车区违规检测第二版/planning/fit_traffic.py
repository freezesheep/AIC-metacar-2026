"""在第二版目录运行 python -m planning.fit_traffic，依赖本地感知日志和 SciPy。

用相机投影的车辆中心拟合顺时针圆角矩形。验证误差反映与观测的偏差，
包含视觉定位误差，不能当作对仿真真值的测量。
"""
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .field import TIMES, forecast
from .traffic_routes import Loop, TrafficRoutes


HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "output"
SCENE = "sub-vla_IllegalParkingDetection_03-1"

# 按世界坐标与运动方向人工归组的轨迹片段。ID 只在各自存档内有效，线上无此依赖。
TRAIN = {
    "live/20261224_085618_493128": {
        "inner": [34, 47, 84, 124, 135, 198],
        "outer": [3, 97, 169, 199, 216],
    },
    "20261223_194411_439493_0_end_step25": {
        "inner": [41, 86, 170, 225, 242],
        "outer": [3, 101, 118, 151, 237],
    },
}
VALIDATION = {
    "live/20261224_091354_914476": {
        "inner": [27, 44, 60, 72, 131, 141, 163, 182, 257],
        "outer": [3, 90, 170],
    },
}
# 顺序为左下角 x、y，宽、高、圆角半径、速度 (m/s)、场景零时刻弧长 (m)。
INITIAL = {"inner": [11, 12, 26, 25, 5, 3, 4], "outer": [6, 4, 41, 41, 6, 3, 3]}
BOUNDS = ([0, -1, 20, 20, 2, 2.3, -15], [16, 19, 45, 46, 8, 3.5, 17])


def frames(folder):
    if folder.parent.name == "live":
        for path in sorted((folder / "samples").glob("*.json")):
            sample = json.loads(path.read_text(encoding="utf8"))
            if sample["scene_status"]["sub_scene_name"] != SCENE:
                raise ValueError(f"场景不符 {path}")
            yield sample["perception"]
    else:
        # 离线重放的感知结果不含场景字段，核对与已审核源记录的对应关系。
        summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
        if summary["source"] != "20261223_194411_439493":
            raise ValueError(f"重放来源不符 {folder}")
        with (folder / "frames.jsonl").open(encoding="utf8") as stream:
            for line in stream:
                yield json.loads(line)


def fresh_vehicle(obj):
    return (obj["label"] == "vehicle" and obj["motion"] == "moving"
            and obj["confirmed"] and not obj["partial"] and obj["missed_s"] == 0)


def observations(runs):
    rows = defaultdict(list)
    for run, groups in runs.items():
        segments = defaultdict(list)
        for frame in frames(OUTPUT / run):
            for obj in frame["tracks"]:
                if fresh_vehicle(obj):
                    segments[obj["id"]].append((frame["time_s"], *obj["xy_m"]))
        for name, ids in groups.items():
            for track_id in ids:
                if len(segments[track_id]) < 2:
                    raise ValueError(f"缺少有效轨迹 {run} id={track_id}")
                rows[name].extend(segments[track_id])
    return {name: np.asarray(data, float) for name, data in rows.items()}


def residual(loop, rows):
    return loop.point(rows[:, 0] * loop.speed + loop.offset) - rows[:, 1:3]


def fit(name, rows):
    result = least_squares(
        lambda p: residual(Loop(name, *p), rows).ravel(),
        INITIAL[name], bounds=BOUNDS, loss="soft_l1", f_scale=0.7,
    )
    if not result.success:
        raise RuntimeError(result.message)
    return Loop(name, *result.x.round(6).tolist())


def validate_predictions(run, groups, observed):
    """按原顺序回放。人工分组仅用于事后关联同环重编号，不提供给预测器。"""
    folder = OUTPUT / run
    static = json.loads((folder / "static.json").read_text(encoding="utf8"))
    routes = TrafficRoutes(static["vla_extension"]["regions"])
    ring = {tid: name for name, ids in groups.items() for tid in ids}
    errors = {1: [], 2: [], 3: []}
    visible = defaultdict(int)
    total = matched = 0
    for frame in frames(folder):
        now = frame["time_s"]
        current = {m.track_id: m for m in routes.update(SCENE, now, frame) if m.stamp == now}
        for obj in frame["tracks"]:
            tid = obj["id"]
            if tid not in ring or not fresh_vehicle(obj):
                continue
            total += 1
            match = current.get(tid)
            paths = (forecast(obj)[0], match.predict(now)[0]) if match else ()
            matched += bool(paths)
            # 始终用人工标记的原环选未来观测，匹配错环也照常计入误差。
            rows = observed[ring[tid]]
            for horizon, pairs in errors.items():
                t, x, y = rows[np.abs(rows[:, 0] - (now + horizon)).argmin()]
                dt = t - now
                if abs(dt - horizon) > 0.1:
                    continue
                visible[horizon] += 1
                if not paths:
                    continue
                # 两种预测都插值到未来实测时刻，避免采样间隔造成额外偏差。
                xy = np.array([[np.interp(dt, TIMES, axis) for axis in path.T] for path in paths])
                pairs.append(np.linalg.norm(xy - [x, y], axis=1))

    print(f"{run} 新鲜观测匹配 {matched}/{total}，两种预测共同覆盖的可见样本，位置偏差 P50/P95")
    for horizon, pairs in errors.items():
        if not pairs:
            raise ValueError(f"{horizon} s 没有可比较的预测")
        (a, b), (c, d) = np.percentile(pairs, [50, 95], axis=0).T
        print(f"{horizon} s 覆盖 {len(pairs)}/{visible[horizon]}，"
              f"原预测 {a:.2f}/{b:.2f} m，环线预测 {c:.2f}/{d:.2f} m")


def main():
    train = observations(TRAIN)
    loops = [fit(name, train[name]) for name in INITIAL]
    data = dict(scene=SCENE, loops=[asdict(loop) for loop in loops], sources=list(TRAIN))
    path = HERE / "traffic_routes.json"
    encoded = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if not path.exists() or path.read_text(encoding="utf8") != encoded:
        path.write_text(encoded, encoding="utf8")
    for run, groups in VALIDATION.items():
        validation = observations({run: groups})
        for loop in loops:
            rows = validation[loop.name]
            errors = np.linalg.norm(residual(loop, rows), axis=1)
            p50, p95 = np.percentile(errors, [50, 95])
            print(f"{loop.name} 速度 {loop.speed:.3f} m/s，周期 {loop.length / loop.speed:.2f} s，"
                  f"拟合 {len(train[loop.name])} 点，验证 {len(rows)} 点，"
                  f"验证位置误差 P50 {p50:.2f} m，P95 {p95:.2f} m")
        validate_predictions(run, groups, validation)


if __name__ == "__main__":
    main()
