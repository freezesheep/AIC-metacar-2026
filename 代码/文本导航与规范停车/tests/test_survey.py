"""离线验证测绘状态机。测试数据来自静止实采快照或构造消息，绝不连接仿真端口。"""

import csv
import io
import itertools
import math
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory

import metacar
import numpy as np

import config
from main import cli
from navigation.survey_geometry import _fit, _unit_lines
from replay import read_json
from survey import run_survey
from survey_drive import SurveyDrive
from tests.example import OfflineScene, box, message, static_data


def scene(name="测绘样例"):
    static = static_data()
    raw = static.model_dump(mode="json")
    raw["vla_extension"] = {
        "regions": [],
        "buildings": [
            {**box(str(i), x, y, 49.4, 18.23), "height": 21, "name": f"{i}栋"}
            for i, (x, y) in enumerate([(-31, 35.66), (31, 35.66), (-31, 71.87), (31, 71.87)])
        ],
    }
    raw["sub_scenes"][0]["name"] = name
    static = metacar.SceneStaticData.model_validate(raw, by_name=True)
    m = message(0.0, name=name, x=0)
    m.pose_gnss.ori_z = 270.0
    m.main_vehicle.brake = 0.0
    m.obstacles = []
    cams = m.sensor.ego_rgb_cams
    cams.append(cams[1].model_copy(deep=True))
    cams[-1].orientation.ori_z = 270
    images = []
    for i, c in enumerate(cams):
        c.id = f"camera-{i}"
        c.image_width, c.image_height = 160, 120
        images.append(
            metacar.CameraFrame(id=c.id, frame=np.full((120, 160, 3), (122, 144, 160), np.uint8))
        )
    return static, m, images


class SurveyTests(unittest.TestCase):
    def setUp(self):
        self.static, self.m, self.images = scene()
        self.drive = SurveyDrive(self.static, self.m, 1.5)

    def tick(self, t):
        self.m.scene_status.used_time = t
        return self.drive.update(self.m, self.images)

    def test_timing_and_gear(self):
        self.assertAlmostEqual(self.drive.limit, 56.765)
        self.assertEqual(self.drive.cams["left"], "camera-2")
        for i in range(6):
            self.assertEqual(self.tick(i / 10).throttle, 0)
        self.assertAlmostEqual(self.tick(0.6).throttle, 0.007)
        self.m.main_vehicle.gear = metacar.GearMode.NEUTRAL
        self.assertEqual(self.tick(0.7).throttle, 0)
        self.m.main_vehicle.gear = metacar.GearMode.DRIVE
        self.assertEqual(self.tick(0.8).throttle, 0)

    def test_wait_for_brake_then_ramp_from_motion(self):
        self.drive = SurveyDrive(self.static, self.m, config.SURVEY_SPEED_MPS)
        self.m.main_vehicle.brake = config.HOLD_BRAKE
        for i in range(9):
            self.assertEqual(self.tick(i / 10).throttle, 0)
        self.m.main_vehicle.brake = 0.0
        self.assertAlmostEqual(self.tick(0.9).throttle, 0.007)
        self.tick(1.2)
        self.tick(1.5)
        self.m.main_vehicle.speed = 0.3
        self.m.pose_gnss.pos_y += 0.04
        self.tick(1.6)
        initial = self.drive.ref
        self.assertLess(initial, 1.0)
        self.tick(1.9)
        self.assertAlmostEqual(self.drive.ref - initial, config.SURVEY_ACCEL_MPS2 * 0.3)

    def test_speed_and_sampling_options(self):
        default = cli(["survey"])
        self.assertEqual((default.speed, default.interval), (3.0, 0.16))
        for speed in (0.8, 1.5, 3.0, 3.5):
            args = cli(["survey", "--speed", str(speed)])
            self.assertLessEqual(args.interval * speed, 0.5)
        custom = cli(["survey", "--speed", "1.5", "--interval", "0.33"])
        self.assertEqual(custom.interval, 0.33)
        self.assertEqual(cli(["capture"]).interval, 0.5)
        for option, value in (("--speed", "3.6"), ("--speed", "nan"), ("--interval", "0.1")):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli(["survey", option, value])
        with self.assertRaises(ValueError):
            SurveyDrive(self.static, self.m, 3.6)

    def test_guards(self):
        for reason in ("缺帧", "地面", "偏航", "速度", "横偏", "回退", "后溜", "异常值"):
            with self.subTest(reason=reason):
                self.setUp()
                self.tick(0.1)
                t = 0.2
                if reason == "缺帧":
                    self.images.pop()
                elif reason == "地面":
                    self.images[0].frame[:] = 0
                elif reason == "偏航":
                    self.m.pose_gnss.ori_z = 278
                elif reason == "速度":
                    self.m.main_vehicle.speed = 2.5
                elif reason == "横偏":
                    self.m.pose_gnss.pos_x = 2
                elif reason == "回退":
                    t = 0
                elif reason == "后溜":
                    self.m.main_vehicle.speed = -0.3
                else:
                    self.m.pose_gnss.pos_y = math.nan
                self.assertEqual(self.tick(t).throttle, 0)
                self.assertTrue(self.drive.reason)

    def test_pedestrian_crossing(self):
        o = message(0).obstacles[-1].model_copy()
        o.pos_x, o.pos_y, o.vel_x, o.vel_y = 5.0, 1.0, -3.0, 0.0
        o.width = o.length = 0.6
        o.type = metacar.ObstacleType.PEDESTRIAN
        self.m.obstacles = [o]
        self.m.main_vehicle.speed = 1.3
        self.assertGreater(self.tick(0).brake, 0)
        self.assertIn("PEDESTRIAN", self.drive.reason)

    def test_braking_still_checks_for_obstacles_and_camera_loss(self):
        for event in ("前方障碍", "缺帧"):
            with self.subTest(event=event):
                self.setUp()
                self.drive = SurveyDrive(self.static, self.m, 3.0)
                self.m.main_vehicle.speed = 3.0
                self.m.pose_gnss.pos_y += self.drive.limit - 3.8
                approach = self.tick(0.0)
                self.assertEqual(self.drive.reason, "到达楼间")
                self.assertGreater(approach.brake, 0)
                if event == "缺帧":
                    self.images.pop()
                else:
                    obj = message(0).obstacles[-1].model_copy()
                    obj.pos_x, obj.pos_y = 0, self.m.pose_gnss.pos_y + 12
                    self.m.obstacles = [obj]
                emergency = self.tick(0.1)
                self.assertIn(event, self.drive.reason)
                self.assertGreater(emergency.brake, approach.brake)
                self.m.obstacles = []
                self.assertEqual(self.tick(0.2).throttle, 0)
                self.assertIn(event, self.drive.reason)

    def test_cruise_and_speed_guard(self):
        self.drive = SurveyDrive(self.static, self.m, 3.0)
        self.m.main_vehicle.speed = 3.0
        self.tick(0.0)
        self.m.pose_gnss.pos_y += 1.20
        self.tick(0.4)
        self.assertIsNone(self.drive.reason)
        self.m.main_vehicle.speed = 3.9
        self.assertGreater(self.tick(0.5).brake, 0)
        self.assertEqual(self.drive.reason, "超出低速范围")

    def test_closed_loop(self):
        for target, (gain, delay) in itertools.product(
            (1.5, 3.0, 3.5), ((40, 1), (100, 2), (400, 2), (650, 2))
        ):
            with self.subTest(gain=gain, target=target):
                self.setUp()
                self.drive = SurveyDrive(self.static, self.m, target)
                speed = 0.0
                queue = [(0, 0)] * delay
                for i in range(1400):
                    self.m.main_vehicle.speed = speed
                    cmd = self.tick(i / 15.0)
                    self.assertEqual(cmd.throttle * cmd.brake, 0)
                    if cmd.gear == metacar.GearMode.PARKING:
                        self.assertLessEqual(speed, 0.05)
                    self.m.main_vehicle.gear = cmd.gear
                    if self.drive.parked:
                        break
                    queue.append((cmd.throttle, cmd.brake))
                    a, b = queue.pop(0)
                    self.m.main_vehicle.brake = b
                    accel = a * gain - b * 48 - 0.18
                    self.assertLess(abs(accel), 5.0)
                    speed = max(0, speed + accel / 15.0)
                    self.m.pose_gnss.pos_y += speed / 15.0
                self.assertTrue(self.drive.result()["completed"])
                self.assertGreaterEqual(self.drive.peak_speed, 0.95 * target)
                self.assertLess(self.drive.peak_speed, self.drive.speed_limit)
                self.assertLess(abs(self.drive.station - self.drive.limit), 0.6)
                if target >= 3:
                    self.assertLess(i / 15.0, 30)

    def test_capture_and_synced_files(self):
        def frames():
            for i in range(29):
                m = self.m.model_copy(deep=True)
                m.scene_status.used_time = i / 10
                if i == 17:
                    yield m, self.images[:-1]
                    continue
                if i >= 22:
                    m.main_vehicle.gear = metacar.GearMode.PARKING
                yield m, self.images

        api = OfflineScene(frames())
        api.static = self.static
        with TemporaryDirectory() as tmp:
            folder = run_survey(api, Path(tmp), 1.5, 0.5)
            self.assertEqual(len(api.commands), 29)
            self.assertTrue(any(c.throttle > 0 for c in api.commands[:17]))
            self.assertTrue(all(c.throttle == 0 for c in api.commands[17:]))
            self.assertTrue((folder / "views.csv").is_file())
            self.assertTrue((folder / "telemetry.csv").is_file())
            data = read_json(folder / "survey.json")
            self.assertGreater(data["view_pairs"], 0)
            self.assertFalse(data["recording"]["survey"]["completed"])
            self.assertTrue(data["recording"]["survey"]["parked"])

    def test_survey_accepts_numbered_scene_but_stops_on_map_change(self):
        self.m.scene_status.sub_scene_name = "sub-vla_TextNavParking_04-1"
        self.drive = SurveyDrive(self.static, self.m, 1.5)
        self.tick(0.1)
        self.assertIsNone(self.drive.reason)
        self.m.scene_status.sub_scene_name = "sub-vla_TextNavParking_04-2"
        self.assertEqual(self.tick(0.2).throttle, 0)
        self.assertEqual(self.drive.reason, "场景切换")

    def test_survey_uses_geometry_regardless_of_scene_name(self):
        for name in ("", "训练区-东", "map_027", "文本导航与规范停车（二）"):
            with self.subTest(name=name):
                static, msg, frames = scene(name)
                drive = SurveyDrive(static, msg, 1.5)
                drive.update(msg, frames)
                self.assertIsNone(drive.reason)
                self.assertAlmostEqual(drive.limit, self.drive.limit)

    def test_survey_still_requires_vla_data_and_buildings(self):
        static, msg, _ = scene("文本导航与规范停车")
        with self.assertRaisesRegex(ValueError, "VLA"):
            SurveyDrive(static.model_copy(update={"vla_extension": None}), msg, 1.5)
        static.vla_extension.buildings.clear()
        with self.assertRaisesRegex(ValueError, "缺少楼栋信息"):
            SurveyDrive(static, msg, 1.5)

    def test_braking_records_signed_acceleration_until_park(self):
        self.m.main_vehicle.speed = 1.1
        self.tick(0.1)
        self.drive.halt("人工停止")
        self.m.main_vehicle.speed = 0.9
        self.assertEqual(self.tick(0.2).throttle, 0.0)
        self.assertAlmostEqual(self.drive.accel, -2.0)
        self.m.main_vehicle.speed = 0.8
        self.tick(0.3)
        self.assertAlmostEqual(self.drive.accel, -1.0)

    def test_triangulate_with_known_camera_baseline(self):
        f, x, y, base = 152.0, 18.0, 32.0, 1.1
        pairs = [(s, f * x / (y - s - 1.6), f * (y - s) / (x - base)) for s in range(20)]
        fit = _fit(pairs, base, 1.6, 0.0)
        self.assertAlmostEqual(fit["lateral_m"], x)
        self.assertAlmostEqual(fit["station_m"], y)
        self.assertAlmostEqual(fit["effective_focal_px"], f)
        self.assertIsNone(_fit(pairs[:6], base, 1.6, 0.0))
        self.assertIsNone(_fit([pairs[0]] * 16, base, 1.6, 0.0))

    def test_low_resolution_and_unclear_strokes_abstain(self):
        gray = np.full((28, 60), 162, np.uint8)
        self.assertIsNone(_unit_lines(gray, 0, 0, 60, 28))
        gray[14, 20:39] = 95
        self.assertEqual(_unit_lines(gray, 0, 0, 60, 28), 1)
        gray[11, 20:39] = 100
        self.assertEqual(_unit_lines(gray, 0, 0, 60, 28), 2)
        self.assertIsNone(_unit_lines(gray, 0, 0, 32, 16))


class RealSurveyTests(unittest.TestCase):
    folder = config.SURVEYS / "20261217_222416_547877"

    def test_three_recorded_building_lists(self):
        folders = [
            config.CAPTURES / "20261217_212610_766951",
            config.CAPTURES / "20261217_213007_573986",
            self.folder,
        ]
        if not all((path / "static.json").is_file() for path in folders):
            self.skipTest("缺少本机三次采样的楼栋记录")
        buildings = []
        for path in folders:
            info = read_json(path / "static.json")["vla_extension"]["buildings"]
            buildings.append(sorted(info, key=lambda b: b["name"]))
        self.assertEqual([b["name"][-2] for b in buildings[0]], list("ABCDEFGH"))
        self.assertEqual(buildings[0], buildings[1])
        self.assertEqual(buildings[0], buildings[2])

    @unittest.skipUnless((folder / "telemetry_checked.csv").is_file(), "缺少本机首次动态测绘")
    def test_throttle_during_recorded_launch(self):
        # 沿用首轮的时间、速度和位移，只检查给油指令，不把回放当成新一轮实测。
        static, msg, images = scene()
        drive = SurveyDrive(static, msg, config.SURVEY_SPEED_MPS)
        initial_y = msg.pose_gnss.pos_y
        commands = []
        with (self.folder / "telemetry_checked.csv").open(encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                t = float(row["t_s"])
                if t > 3.5:
                    break
                msg.scene_status.used_time = t
                msg.pose_gnss.pos_y = initial_y + float(row["progress_m"])
                msg.main_vehicle.speed = float(row["speed_mps"])
                cmd = drive.update(msg, images)
                commands.append((t, cmd.throttle))
        self.assertIsNone(drive.reason)
        self.assertLess(next(t for t, gas in commands if gas > 0), 0.7)
        self.assertLessEqual(max(gas for _, gas in commands), 0.0074)
        self.assertGreater(min(gas for t, gas in commands if t >= 2.4), 0)

    @unittest.skipUnless((folder / "survey.json").is_file(), "缺少本机首次动态测绘")
    def test_synchronized_evidence(self):
        report = read_json(self.folder / "survey.json")
        self.assertTrue(report["recording"]["survey"]["completed"])
        self.assertEqual(report["view_pairs"], 134)
        self.assertEqual(report["inferred_unit_order"], "left_first")
        ids = {p["building"][-2]: p for p in report["plaque_estimates"]}
        self.assertEqual(set(ids), set("CDEF"))
        self.assertEqual([ids[s]["inferred_unit"] for s in "DECF"], [2, 1, None, None])
        for obj in ids.values():
            self.assertGreater(obj["paired_frames"], 40)
            self.assertLess(obj["rms_px"], 2.0)
        with (self.folder / "telemetry_checked.csv").open(encoding="utf-8-sig") as stream:
            raw = list(csv.DictReader(stream))
        for prev, now in itertools.pairwise(raw):
            dt = float(now["t_s"]) - float(prev["t_s"])
            self.assertAlmostEqual(
                float(now["accel_mps2"]), (float(now["speed_mps"]) - float(prev["speed_mps"])) / dt
            )
        self.assertEqual(raw[-1]["gear"], "PARKING")
        by_time = {tick["t_s"]: tick for tick in raw}
        with (self.folder / "views.csv").open(encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                tick = by_time[row["t_s"]]
                for field in ("x_m", "y_m", "yaw_deg", "speed_mps"):
                    self.assertEqual(tick[field], row[field])
                for camera in ("left", "right", "front", "rear"):
                    self.assertTrue((self.folder / row[camera]).is_file())


if __name__ == "__main__":
    unittest.main()
