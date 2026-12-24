"""动态采集真实入口的离线闭环，临时目录中验证原图、控制、回放和测距对应关系。"""
import csv
import io
import logging
import math
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from metacar import GearMode

from main import main
from replay import latest_recording, read_json, read_samples
from survey import run_survey
from test_survey_drive import synthetic_scene


class ModelApi:
    def __init__(self, yaw=0, restart_at=None):
        self.static, self.msg, self.frames = synthetic_scene()
        self.msg.pose_gnss.ori_z = yaw
        self.commands = []
        self.restart_at = restart_at
        self.max_speed = 0.0

    def connect(self):
        pass

    def get_scene_static_data(self):
        return self.static

    def set_vehicle_control(self, command, vla_extension=None):
        if vla_extension is not None:
            raise AssertionError("动态采集不得上报 VLA 结果")
        self.commands.append(command)

    def main_loop(self):
        msg, frames = self.msg, self.frames
        car, p = msg.main_vehicle, msg.pose_gnss
        dt = 1/15
        for i in range(155):
            if i == self.restart_at:
                p.pos_x, p.pos_y = -0.15, 0
                car.speed, car.gear = 0, GearMode.DRIVE
            restarted = self.restart_at is not None and i >= self.restart_at
            msg.scene_status.used_time = (i-self.restart_at if restarted else i)*dt
            yield msg, frames
            if len(self.commands) != i+1:
                raise AssertionError("每个仿真时刻应发送恰好一次控制")
            cmd = self.commands[-1]
            car.gear, car.brake = cmd.gear, cmd.brake
            speed = max(0.0, car.speed + dt*(180*cmd.throttle-48*cmd.brake-0.18))
            if car.gear == GearMode.PARKING:
                speed = 0.0
            d = dt*(car.speed+speed)/2
            angle = math.radians(-p.ori_z)
            p.pos_x += d*math.cos(angle)
            p.pos_y += d*math.sin(angle)
            car.speed = speed
            self.max_speed = max(self.max_speed, speed)
            # 仿真每帧约 67 ms，测试加速时仍给四路无损写盘留出时间。
            time.sleep(0.012)


class SurveyIntegration(unittest.TestCase):
    def test_survey_entry_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            api = ModelApi(yaw=270)
            with patch("metacar.SceneAPI", return_value=api), patch("config.LOGS", root), \
                    patch("logging.FileHandler", return_value=logging.NullHandler()), \
                    patch("logging.basicConfig"), patch("config.SURVEYS",root), redirect_stdout(io.StringIO()):
                self.assertEqual(main(["survey"]),0)
                with patch("metacar.SceneAPI", side_effect=AssertionError("离线回放不能连接")):
                    self.assertEqual(main(["replay","--survey","--no-open"]),0)
            folder = latest_recording(root)
            summary = read_json(folder/"summary.json")
            self.assertTrue(summary["survey"]["completed"], summary)
            self.assertTrue(3 <= summary["survey"]["progress_m"] <= 4)
            self.assertAlmostEqual(summary["survey"]["max_abs_cross_m"], 0)
            self.assertEqual(summary["warnings"], [])
            self.assertTrue((folder/"calibration.html").is_file())
            self.assertEqual(summary["calibration"]["images"],summary["images"])
            self.assertEqual(summary["images"],4*summary["samples"])
            self.assertIn("calibration.html",(folder/"index.html").read_text(encoding="utf8"))
            with (folder/"controls.csv").open(encoding="utf-8-sig") as f:
                controls = list(csv.DictReader(f))
            self.assertEqual(controls[-1]["gear_echo"],"PARKING")
            self.assertEqual(float(controls[-1]["progress_m"]),summary["survey"]["progress_m"])
            self.assertEqual(controls[0]["accel_mps2"],"")
            selected = list(read_samples(folder))
            by_t = {float(row["t_s"]): row for row in controls}
            progress = []
            for sample in selected:
                row = by_t[sample["scene_status"]["used_time"]]
                x = sample["survey"]["progress_m"]
                progress.append(x)
                self.assertEqual(float(row["progress_m"]), x)
                self.assertNotIn("obstacles", sample)
            self.assertLess(max(b-a for a,b in zip(progress,progress[1:])),0.48)
            self.assertEqual(selected[-1]["survey"]["phase"], "已驻车")
            self.assertTrue(all(not c.throttle for c in api.commands[len(controls):]))
            self.assertTrue(all(c.steering == 0 and c.throttle*c.brake == 0 for c in api.commands))

    def test_reset_does_not_repeat_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            api = ModelApi(restart_at=36)
            folder = run_survey(api, Path(tmp))
            self.assertTrue(any(c.throttle for c in api.commands[:36]))
            self.assertTrue(all(not c.throttle for c in api.commands[36:]))
            self.assertFalse(read_json(folder/"summary.json")["survey"]["completed"])
            self.assertEqual(read_json(folder/"recording.json")["received"],36)

