"""第四阶段验收。不会连接训练平台。"""

import csv
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import cv2
import metacar
import numpy as np

import config
from control.safety import MotionMonitor, path_blocked
from control.speed import DriveLimits, Longitudinal
from control.steering import Tracker
from controller import navigate
from main import cli
from navigation.campus import Campus
from navigation.mission import Course
from navigation.planner import Path as PlannedPath
from navigation.planner import Planner
from perception.instruction import parse_instruction
from perception.ocr import SignReader
from perception.unit_sign import UnitVotes, _decode, inspect_signs
from replay import read_json
from tests.drive_model import CAPTURE, Inline, ModelScene, load_capture
from tests.example import message
from tests.test_planning import synthetic

LIMITS = DriveLimits(30, 5)


class SteeringTests(unittest.TestCase):
    @staticmethod
    def straight(method=None):
        points = np.zeros((81, 5))
        points[:, 0] = points[:, 3] = np.arange(81) * 0.125
        return Tracker(PlannedPath(points, 2.0, 0, method))

    def test_small_offset_needs_only_a_small_correction(self):
        track = self.straight()
        for side in (1, -1):
            pose = (1.0, side * 0.10, 0.0)
            track.update(pose)
            correction = side * track.steer(pose, 3.0)
            self.assertGreater(correction, 0.0)
            self.assertLess(correction, 0.10)

    def test_steer_is_continuous_across_samples_and_end(self):
        track = self.straight()
        # 在相同横偏下穿过预瞄采样点，再让瞄点越过终点。
        baseline = None
        for x in (0.9749, 0.9751, 4.0, 6.59, 6.61, 9.9):
            pose = (x, 0.10, 0.0)
            track.update(pose)
            command = track.steer(pose, 3.0)
            if baseline is None:
                baseline = command
            self.assertAlmostEqual(command, baseline)

    def test_passage_and_parking_have_separate_lookahead_limits(self):
        pose = (1.0, 0.10, 0.0)
        road, passage = self.straight(), self.straight("passage")
        for track in (road, passage):
            track.update(pose)
        self.assertLess(road.steer(pose, 3.0), passage.steer(pose, 3.0))
        self.assertLess(
            passage.steer(pose, 3.0),
            road.steer(pose, 3.0, lookahead=config.PARK_ENTRY_LOOKAHEAD_M),
        )


class BendTests(unittest.TestCase):
    def setUp(self):
        # 这些用例按住宅默认巡航 15 km/h 的标定值编写；巡航变量可调，这里固定为 15。
        patcher = patch.object(config, "RESIDENTIAL_CRUISE_KMH", 15.0)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def track(*arcs):
        # 只测试速度规划。指定弧长区间及有符号曲率，第四列为累计弧长。
        points = np.zeros((401, 5))
        s = points[:, 3] = np.arange(401) / 10
        for start, end, curvature in arcs:
            points[(s > start) & (s <= end), 4] = curvature
        return Tracker(PlannedPath(points, 1.0, 0))

    def test_entry_and_exit_speed_are_continuous(self):
        track = self.track((15, 20, 1 / 6.5))
        speeds = []
        for s in (0, 10, 15, 20, 20.1, 26):
            track.s = s
            speeds.append(track.turn_limit(LIMITS))
        self.assertEqual(speeds[0], LIMITS.cruise)
        self.assertGreater(speeds[0], speeds[1])
        self.assertGreater(speeds[1], speeds[2])
        self.assertAlmostEqual(speeds[2] * 3.6, config.TURN_SPEED_KMH)
        self.assertEqual(speeds[2], speeds[3])
        self.assertAlmostEqual(speeds[4] ** 2 - speeds[3] ** 2, 2 * LIMITS.accel * 0.1)
        self.assertEqual(speeds[5], LIMITS.cruise)

    def test_short_reverse_bends_do_not_accelerate_in_gap(self):
        for k in (1 / 6.5, -1 / 6.5):
            track = self.track((10, 15, k), (15.2, 20.2, -k))
            for s in (10, 14, 15.1, 17, 20.2):
                track.s = s
                self.assertAlmostEqual(track.turn_limit(LIMITS) * 3.6, config.S_BEND_SPEED_KMH)

    def test_same_radius_turns_use_total_angle_in_both_directions(self):
        for k in (math.pi / 20, -math.pi / 20):
            # 每段 5 m 对应 45°。两段同向弯有很短的连接直线，按完整直角弯处理。
            short = self.track((5, 10, k))
            medium = self.track((5, 12.5, k))
            long = self.track((5, 10, k), (10.2, 15.2, k))
            self.assertEqual(len(long.bends), 1)
            self.assertAlmostEqual(long.bends[0].sweep_rad, math.pi / 2)
            for track in (short, medium, long):
                track.s = 7.0
            self.assertAlmostEqual(short.turn_limit(LIMITS) * 3.6, config.TURN_SPEED_KMH)
            self.assertGreater(short.turn_limit(LIMITS), medium.turn_limit(LIMITS))
            self.assertGreater(medium.turn_limit(LIMITS), long.turn_limit(LIMITS))
            self.assertAlmostEqual(long.turn_limit(LIMITS) * 3.6, config.TURN_90_SPEED_KMH)

    def test_early_braking_and_alignment_sensitive_recovery(self):
        track = self.track((15, 20, -1 / 6.5))
        track.s = 8.0  # 距弯道 7 m，原先仍按巡航速度行驶
        self.assertLess(track.turn_limit(LIMITS), LIMITS.cruise)
        track.s = 20.8
        aligned = track.turn_limit(LIMITS)
        track.cross, track.angle = -0.37, math.radians(14)
        self.assertLess(track.turn_limit(LIMITS), aligned)
        self.assertAlmostEqual(track.turn_limit(LIMITS) * 3.6, config.TURN_SPEED_KMH)
        track.s = 27
        self.assertAlmostEqual(track.turn_limit(LIMITS), LIMITS.cruise)

    def test_tighter_radius_and_lower_sign_take_priority(self):
        track = self.track((5, 10, -0.25))
        track.s = 6.0
        self.assertAlmostEqual(track.turn_limit(LIMITS) ** 2 * 0.25, config.TURN_LATERAL_MPS2)
        slow = LIMITS.with_sign(7)
        self.assertEqual(track.turn_limit(slow), slow.cruise)
        self.assertEqual(self.track().turn_limit(slow), slow.cruise)

    def test_next_bend_limits_recovery(self):
        track = self.track((5, 10, 1 / 6.5), (15, 20, -1 / 6.5))
        self.assertEqual(len(track.bends), 2)
        track.s = 15 - LIMITS.cruise * config.TURN_PREVIEW_S - 0.2
        self.assertLess(track.turn_limit(LIMITS), LIMITS.cruise)
        self.assertAlmostEqual(
            track.turn_limit(LIMITS) ** 2,
            (config.TURN_SPEED_KMH / 3.6) ** 2 + 2 * config.TURN_PREVIEW_DECEL_MPS2 * 0.2,
        )
        track.s = 12.8
        self.assertAlmostEqual(track.turn_limit(LIMITS) * 3.6, config.TURN_SPEED_KMH)

    def test_door_approach_shortens_slow_section_and_respects_limits(self):
        speeds = [LIMITS.door_approach_limit(d) * 3.6 for d in (15, 10, 8, 6, 5, 1)]
        np.testing.assert_allclose(speeds, [15, 12.24, 9.90, 6.79, 4.5, 4.5], atol=0.01)
        slow = LIMITS.with_sign(7)
        self.assertEqual(slow.door_approach_limit(10), slow.cruise)
        gentle = DriveLimits(30, 1)
        self.assertLess(gentle.door_approach_limit(10), LIMITS.door_approach_limit(10))

    def test_final_s_bend_does_not_speed_up_before_stopping(self):
        # 同 B 栋门前的短反向弯，出弯后只剩 4 m 直线。
        track = self.track((10, 15, -1 / 6.5), (15.2, 20.2, 1 / 6.5))
        caps = []
        for s in np.linspace(10, 24.2, 143):
            track.s = s
            caps.append(min(track.turn_limit(LIMITS), LIMITS.door_approach_limit(24.2 - s)))
        self.assertAlmostEqual(caps[0] * 3.6, config.S_BEND_SPEED_KMH)
        self.assertAlmostEqual(caps[-1] * 3.6, config.DOOR_APPROACH_KMH)
        self.assertTrue(np.all(np.diff(caps) <= 1e-9))


class UnitSignTests(unittest.TestCase):
    @staticmethod
    def read(text, score, strokes, x):
        engine = Mock()
        engine.return_value.txts = [text]
        engine.return_value.scores = [score]
        crop = np.zeros((120, 256, 3), np.uint8)
        return dict(_decode(engine, crop, strokes, "锦汇华庭G栋"), local_x=x)

    def test_g2_ambiguous_frame_keeps_two_votes_until_next_valid_reading(self):
        # 20261218_002414_971728 左视相机在保护停车前的三次读数。
        votes = UnitVotes()
        votes.observe(46.0426941, [self.read("G张二单元", 0.80525, 2, 100.4541)])
        votes.observe(46.4150276, [self.read("G价二单元", 0.82536, 2, 100.4136)])
        blurry = self.read("一单元", 0.84653, 2, 100.5107)
        self.assertTrue(blurry["ambiguous"])
        self.assertIsNone(blurry["unit"])
        self.assertTrue(votes.observe(46.8140831, [blurry]))
        self.assertFalse(votes.conflict)
        self.assertEqual(len(votes.samples), 2)
        self.assertIsNone(votes.unit)
        self.assertIsNone(votes.x)

        # 模拟下一次清晰读数，确认停车点只取有效帧的位置。
        votes.observe(47.18, [self.read("G栋二单元", 0.95, 2, 100.45)])
        self.assertEqual(votes.unit, 2)
        self.assertAlmostEqual(votes.x, 100.45)

    def test_ambiguous_view_cannot_confirm_through_a_second_camera(self):
        votes = UnitVotes()
        blurry = self.read("G栋二单元", 0.91, 1, 10.0)
        clear = self.read("G栋一单元", 0.95, 1, 10.1)
        for t in range(4):
            votes.observe(t, [blurry, clear])
        self.assertFalse(votes.samples)
        self.assertIsNone(votes.unit)
        self.assertFalse(votes.conflict)

    def test_wrong_building_and_invalid_number_still_lock_conflict(self):
        for text in ("B栋一单元", "G栋三单元"):
            with self.subTest(text=text):
                votes = UnitVotes()
                votes.observe(0, [self.read(text, 0.95, 2, 10.0)])
                for t in (1, 2, 3):
                    votes.observe(t, [self.read("G栋二单元", 0.95, 2, 10.0)])
                self.assertTrue(votes.conflict)
                self.assertIsNone(votes.unit)


class NavigationTests(unittest.TestCase):
    def test_run_entry_and_caps(self):
        self.assertEqual(cli(["run"]).output, config.RUNS)
        self.assertEqual(LIMITS.with_sign(12).speed_kmh, 12)
        self.assertEqual(LIMITS.with_sign(40).speed_kmh, 30)
        for v in (0, -1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                DriveLimits(v, 5)
            with self.assertRaises(ValueError):
                DriveLimits(30, v)
        car = message(0).main_vehicle
        motor = Longitudinal(DriveLimits(10, 3))
        self.assertEqual(motor.update(car, 0, 0.067, 0, 4, 40, 0).throttle, 0)
        self.assertGreater(motor.update(car, 0.2, 0.067, 0, 4, 40, 0).throttle, 0)
        self.assertEqual(motor.update(car, 0.3, 0.067, 2.8, 4, 40, 0).throttle, 0)
        car.speed = 2.8
        cmd = motor.update(car, 0.4, 0.067, 0, 4, 40, 0)
        self.assertGreater(cmd.brake, 0)
        self.assertEqual(cmd.throttle, 0)

    def test_repeated_timestamp_and_conflicting_votes(self):
        votes = UnitVotes()
        item = {"unit": 1, "local_x": 10.0, "conflict": False}
        for t in [0, 0, 0.1]:
            votes.observe(t, [item, item])
        self.assertIsNone(votes.unit)
        votes.observe(0.2, [item])
        self.assertEqual(votes.unit, 1)
        votes.observe(0.3, [dict(item, unit=2)])
        self.assertTrue(votes.conflict)
        self.assertIsNone(votes.unit)

    def test_departure_from_measured_pose_and_detour(self):
        from shapely import box

        site = synthetic()
        pose = (0.07, 5.1, math.radians(87))
        goal = (90, 61.5)
        track = Tracker(Planner(site, hypothesis=True).route(goal, pose=pose))
        np.testing.assert_allclose(track.points[0, :3], pose)
        track.update(pose)
        self.assertTrue(path_blocked(site, track, pose, [box(-2, 9, 2, 14)], 2, LIMITS))
        obstacle = box(39, 59, 43, 63)
        new = Planner(site, hypothesis=True, obstacles=[obstacle]).route(goal, pose=pose)
        self.assertTrue(all(not (39 <= p[0] <= 43 and 59 <= p[1] <= 63) for p in new.points))

    def test_navigation_does_not_filter_scene_names(self):
        for name in (
            "文本导航与规范停车", "文本导航与规范停车（二）", "训练区·文本导航与规范停车 03",
            "vla_TextNavParking", "vla_TextNavParking_04", "sub-vla_TextNavParking_04-1",
            " SUB-VLA_TEXTNAVPARKING_12-3 ",
            "停车区违规检测", "文本导航", "城市道路", "",
            "sub-vla_IllegalParkingDetection_04-1", "vla_TextNavParkingViolation",
            "sub-vla_TextNavParking_04-other",
        ):
            with self.subTest(scene=name):
                MotionMonitor().read(message(0.0, name=name))

    def test_signed_acceleration_and_invalid_interval(self):
        monitor = MotionMonitor()
        for t, speed in [(0.0, 0.06), (0.06, -0.06)]:
            m = message(t, speed=speed, name="文本导航与规范停车")
            monitor.read(m)
        self.assertAlmostEqual(monitor.accel, -2.0)
        m.scene_status.used_time = 1.0
        with self.assertRaises(ValueError):
            monitor.read(m)

    def test_returning_to_rest_does_not_rearm_initial_gap_exception(self):
        monitor = MotionMonitor()
        m = message(0.0, speed=0.0)
        for i in range(5):
            m.scene_status.used_time = i * 0.1
            m.pose_gnss.pos_x += 0.012
            monitor.read(m, starting=True)
        m.scene_status.used_time = 1.3
        with self.assertRaisesRegex(ValueError, "帧间隔"):
            monitor.read(m, starting=True)

    def test_render_stall_only_at_rest(self):
        m = message(5.38218355, name="文本导航与规范停车", speed=-0.005)
        monitor = MotionMonitor()
        monitor.read(m, holding=True)
        m.scene_status.used_time = 7.151784
        m.main_vehicle.speed = 0.016
        monitor.read(m, holding=True)
        m.scene_status.used_time = 8.151784
        m.pose_gnss.pos_x += 0.1
        with self.assertRaises(ValueError):
            monitor.read(m, holding=True)


@unittest.skipUnless((CAPTURE / "static.json").is_file(), "本机采样目录缺失")
class NavigationIntegrationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)

    def simulate(self, api, reader=None):
        folders = navigate(api, self.output, LIMITS, reader or api, executor=Inline())
        self.folder = folders[-1]
        return read_json(self.folder / "result.json")

    def test_all_16_destinations(self):
        # 实采地图和相机标定，模拟控制回显和运动，所有单元门牌均不可见。
        with patch("controller.save_image", return_value="simulated.png"):
            for letter in "ABCDEFGH":
                for unit in (1, 2):
                    with self.subTest(letter=letter, unit=unit):
                        api = ModelScene(letter, unit, missing=True)
                        result = self.simulate(api)
                        self.assertTrue(result["parked"], result)
                        self.assertEqual(result["plans"], 1, result)
                        self.assertEqual(result["unit"], unit)
                        self.assertEqual(len(api.texts), 1)
                        self.assertLess(result["last_pose"][0], 100)
                        self.assertLess(result["abs_accel_peak_mps2"], 5)
                        self.assertLess(result["speed_peak_mps"], 30 / 3.6)
                        self.assertTrue(all(not cmd.throttle * cmd.brake for cmd in api.commands))
                        x, y = result["last_pose"][2:]
                        self.assertAlmostEqual(
                            x, api.block.pos_x + (-16.7 if unit == 1 else 16.7), delta=1
                        )
                        self.assertAlmostEqual(
                            y, api.block.pos_y - api.block.width / 2 - 3.5, delta=0.85
                        )
                        with (self.folder / "telemetry.csv").open(encoding="utf-8-sig") as f:
                            rows = list(csv.DictReader(f))
                        self.assertTrue(any(row["turn_limit_mps"] for row in rows))
                        self.assertTrue(all(row["entry"] == "1" for row in rows))
                        for row in rows:
                            if row["turn_limit_mps"]:
                                ref = float(row["reference_mps"])
                                self.assertLessEqual(ref, float(row["turn_limit_mps"]))
                                self.assertLessEqual(ref, float(row["scan_limit_mps"]))
                                if float(row["remaining_m"]) <= config.DOOR_APPROACH_M:
                                    self.assertLessEqual(ref, config.DOOR_APPROACH_KMH / 3.6)
                                self.assertLess(abs(float(row["cross_m"])), 0.7)
                            if row["requested_gear"] == "PARKING":
                                self.assertEqual(row["unit"], str(unit))
                                self.assertLessEqual(abs(float(row["speed_mps"])), 0.05)

    def test_reversed_sign_cannot_redirect_fixed_unit_or_override_speed_limit(self):
        api = ModelScene("D", 1, reverse=True, sign_limit=10)
        report = self.simulate(api)
        self.assertTrue(report["parked"], report)
        self.assertEqual(report["plans"], 1)
        self.assertEqual(len(api.texts), 1)
        events = [
            json.loads(line)
            for line in (self.folder / "events.jsonl").read_text(encoding="utf8").splitlines()
        ]
        self.assertEqual([e["entrance_side"] for e in events if e["event"] == "轨迹"], ["左"])
        self.assertFalse(any(e["event"] in ("单元牌", "停车重读", "重读确认") for e in events))
        self.assertLess(report["last_pose"][2], api.block.pos_x)
        self.assertLess(report["speed_peak_mps"], 10 / 3.6)
        self.assertFalse(list(self.folder.glob("crop_*.png")))

    def test_b1_without_side_views_or_facade_markers(self):
        # 用模型直接提供开场任务，整个过程只有一张前视路面图，没有黄牌供定位。
        api = ModelScene("B", 1, missing=True)
        original = api.main_loop

        def front_only():
            for msg, _ in original():
                yield msg, [api.images[0]]

        api.main_loop = front_only
        report = self.simulate(api)
        self.assertTrue(report["parked"], report)
        self.assertEqual(len(api.texts), 1)
        self.assertEqual(report["unit_source"], "fixed_layout")
        self.assertIsNone(report["observed_local_x"])
        self.assertFalse(list(self.folder.glob("unit_*.png")))
        with (self.folder / "telemetry.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertFalse(any(r["phase"] in ("复核", "停车重读") for r in rows))
        self.assertEqual(rows[-1]["gear"], "PARKING")
        self.assertLess(abs(float(rows[-1]["remaining_m"])), 0.5)

    def test_manual_stop_still_has_priority_over_direct_navigation(self):
        api = ModelScene("D", 2)
        original = api.main_loop

        def ticks():
            for msg, frames in original():
                if api.steps == 90:
                    (next(self.output.iterdir()) / "STOP").touch()
                yield msg, frames
                if api.steps >= 150:
                    break

        api.main_loop = ticks
        report = self.simulate(api)
        self.assertEqual(report["reason"], "人工停止")
        self.assertFalse(report["parked"])
        self.assertTrue(any(c.throttle > 0 for c in api.commands[:90]))
        self.assertTrue(all(c.throttle == 0 and c.brake > 0 for c in api.commands[90:]))

    def test_scene_two_uses_its_own_buildings(self):
        self.check_recorded_map("20261218_104704_887975", "文本导航与规范停车（二）", "19382")

    def test_scene_four_uses_its_own_buildings(self):
        self.check_recorded_map("20261218_111824_671487", "sub-vla_TextNavParking_04-1", "20020")

    def test_scene_four_late_camera_and_inconsistent_metadata(self):
        # 本轮只留下首帧和地图。异常字段、后续读牌和运动均为模拟，不能当作实测。
        folder = config.RUNS / "20261218_112330_861792"
        if not (folder / "stop_0.png").is_file():
            self.skipTest("缺少场景四首帧")
        meta = read_json(folder / "static.json")
        api = ModelScene("G", 2, missing=True)
        api.msg.scene_status.sub_scene_name = meta["scene"]
        api.static.vla_extension = metacar.VLAExtension.model_validate(meta, by_name=True)
        api.msg.obstacles = []
        cam = api.msg.sensor.ego_rgb_cams[0]
        cam.fov, cam.image_width, cam.image_height = 90, 1280, 720
        early = cv2.imdecode(np.fromfile(folder / "stop_0.png", np.uint8), 1)
        original = api.main_loop

        def ticks():
            for msg, frames in original():
                if api.steps == 0:
                    frames = [metacar.CameraFrame(id=cam.id, frame=early)]
                elif api.steps < 34:
                    frames = frames[1:]
                yield msg, frames

        api.main_loop = ticks
        report = self.simulate(api)
        self.assertTrue(report["parked"], report)
        self.assertEqual(report["task"]["building_id"], "19990")
        self.assertEqual(len(api.texts), 1)
        self.assertTrue(all(c.throttle == 0 for c in api.commands[:34]))
        opening = read_json(self.folder / "opening.json")
        self.assertEqual(opening["frames"][0]["shape"], [480, 640, 3])
        self.assertEqual(opening["sensor"]["ego_rgb_cams"][0]["fov"], 90)

    def test_arbitrary_scene_and_residential_name_retry_bad_target(self):
        api = ModelScene("B", 1, missing=True)
        api.msg.scene_status.sub_scene_name = "training-99"
        api.block.name = "松林苑12号楼"
        original = api.main_loop

        def ticks():
            for msg, frames in original():
                name = "不存在的Z栋" if api.steps < 18 else api.block.name
                api.task = f"在100秒内到达{name}一单元门口停车"
                yield msg, frames

        api.main_loop = ticks
        report = self.simulate(api)
        self.assertTrue(report["parked"], report)
        self.assertEqual(report["task"]["building_name"], api.block.name)
        self.assertEqual(
            [text.text_info.location_phrase for text in api.texts],
            ["不存在的Z栋一单元门口", "松林苑12号楼一单元门口"],
        )
        self.assertTrue(all(c.throttle == 0 for c in api.commands[:18]))

    def test_small_start_yaw_keeps_real_heading_and_survey_remains_strict(self):
        from platform_api import observation

        api = ModelScene("B", 1)
        ext = api.static.vla_extension.model_dump(mode="json")
        task = parse_instruction(api.task, ext["buildings"])
        start = observation(api.msg)
        start["pose_gnss"]["ori_z"] = 273.0
        with self.assertRaisesRegex(ValueError, "偏差"):
            Campus(ext, [start], task.building_id)
        course = Course.build(ext, start, task)
        self.assertEqual(course.site.yaw, 273.0)
        start["pose_gnss"]["ori_z"] = 290.0
        with self.assertRaisesRegex(ValueError, "偏差"):
            Course.build(ext, start, task)

    def test_persistent_front_loss_or_empty_map_does_not_launch(self):
        for empty in (True, False):
            with self.subTest(empty_map=empty):
                api = ModelScene("B", 1)
                api.msg.scene_status.sub_scene_name = ""
                if empty:
                    api.static.vla_extension = None

                def ticks():
                    for t in (0, 0.2, config.OPENING_CAMERA_WAIT_S + 0.1):
                        api.msg.scene_status.used_time = t
                        yield api.msg, api.frames if empty else api.frames[1:]

                api.main_loop = ticks
                report = self.simulate(api)
                self.assertIn("楼栋" if empty else "相机等待超时", report["reason"])
                self.assertTrue((self.folder / "opening.json").is_file())
                self.assertFalse(api.texts)
                self.assertTrue(all(c.throttle == 0 for c in api.commands))

    def check_recorded_map(self, folder, scene, building_id):
        # 二、四的 B 栋位置相同，编号不同。任务、车辆运动和路面由模型提供。
        path = config.RUNS / folder / "static.json"
        if not path.is_file():
            self.skipTest(f"缺少 {scene} 的楼栋表")
        meta = read_json(path)
        api = ModelScene("B", 1, missing=True)
        api.msg.scene_status.sub_scene_name = meta.get("scene", scene)
        api.static.vla_extension = metacar.VLAExtension.model_validate(meta, by_name=True)
        api.msg.obstacles = []  # 不沿用场景一的车位标记
        report = self.simulate(api)
        self.assertEqual(report["scene"], scene)
        self.assertEqual(read_json(self.folder / "static.json")["scene"], scene)
        self.assertTrue(report["parked"], report)
        self.assertEqual(len(api.texts), 1)
        self.assertEqual(report["task"]["building_id"], building_id)
        self.assertAlmostEqual(report["last_pose"][2], 524.71 - config.UNIT_OFFSET_M, delta=1)

    def test_scene_suffix_change_starts_new_run_without_time_reset(self):
        api = ModelScene("B", 1)
        names = ["文本导航与规范停车", "文本导航与规范停车（二）"]

        def ticks():
            for i, name in enumerate(names):
                api.msg.scene_status.sub_scene_name = name
                for t in (0, 0.2, 0.4, 0.6, 0.8):
                    api.msg.scene_status.used_time = i + t
                    yield api.msg, api.frames

        api.main_loop = ticks
        self.simulate(api)
        reports = [read_json(p) for p in self.output.glob("*/result.json")]
        self.assertCountEqual([r["scene"] for r in reports], names)
        self.assertEqual(len(api.texts), 2)

    def test_scenes_restart_and_missing_camera(self):
        api = ModelScene("B", 1)

        def ticks():
            for target in ("B栋一单元", "G栋二单元"):
                api.task = f"在100秒内到达锦汇华庭{target}门口停车"
                for t in (0, 0.20, 0.40, 0.60, 0.80, 1.0):
                    api.msg.scene_status.used_time = t
                    yield api.msg, api.frames if t != 0.80 else api.frames[1:]

        api.main_loop = ticks
        report = self.simulate(api)
        self.assertIn("缺帧", report["reason"])
        self.assertEqual(len(api.commands), 12)
        self.assertTrue(all(cmd.throttle == 0 for cmd in api.commands))
        self.assertEqual(
            [v.text_info.location_phrase for v in api.texts],
            ["锦汇华庭B栋一单元门口", "锦汇华庭G栋二单元门口"],
        )
        self.assertEqual(len(list(self.output.glob("*/result.json"))), 2)

    def test_assigned_slot_without_unique_building_stays_stopped(self):
        api = ModelScene("D", 2)
        api.task = "在65秒内驶入P区06号车位并停车，限速20km/h"

        def ticks():
            for i in range(16):
                api.msg.scene_status.used_time = i / 10
                yield api.msg, api.frames

        api.main_loop = ticks
        result = self.simulate(api)
        self.assertTrue(result["text_sent"])
        self.assertEqual([v.text_info.ocr_text for v in api.texts], [api.task])
        self.assertEqual(result["plans"], 0)
        self.assertTrue(all(c.throttle == 0 for c in api.commands))
        self.assertIn("指定车位", result["navigation_error"])

    def test_resume_original_path_after_temporary_roadblock(self):
        api = ModelScene("D", 2)
        original = api.main_loop

        def traffic():
            for m, images in original():
                if 4.2 < m.scene_status.used_time < 4.6:
                    roadblock = message(0).obstacles[-1].model_copy(deep=True)
                    roadblock.type = metacar.ObstacleType.ROAD_OBSTACLE
                    roadblock.pos_x = m.pose_gnss.pos_x
                    roadblock.pos_y = m.pose_gnss.pos_y + 7
                    roadblock.width = roadblock.length = 0.6
                    m.obstacles.append(roadblock)
                    yield m, images
                    m.obstacles.pop()
                else:
                    yield m, images

        api.main_loop = traffic
        r = self.simulate(api)
        self.assertTrue(r["parked"], r)
        self.assertEqual(r["active_plan"], 1)
        self.assertEqual(r["plans"], 1)
        events = (self.folder / "events.jsonl").read_text(encoding="utf8")
        self.assertIn("复核解除，恢复原路线", events)
        self.assertEqual(len(api.texts), 1)

    def test_real_board_frames_to_single_sdk_submission(self):
        reader = SignReader()
        for folder, expected in (
            ("20261217_212610_766951", "G栋二单元"),
            (CAPTURE.name, "B栋一单元"),
        ):
            if not (config.CAPTURES / folder / "static.json").is_file():
                self.skipTest("缺少开场实采")
            api = ModelScene("D", 2)

            def ticks(name=folder):
                for i in range(10):
                    _, m, frames = load_capture(config.CAPTURES / name, i)
                    m.scene_status.used_time = i / 10
                    yield m, frames

            api.main_loop = ticks
            result = self.simulate(api, reader)
            self.assertEqual(result["phase"], "行驶", result)
            self.assertEqual(len(api.texts), 1)
            self.assertIn(expected, api.texts[0].text_info.location_phrase)
            events = [
                json.loads(line)
                for line in (self.folder / "events.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            sent = [row for row in events if row["event"] == "已发送任务文本"]
            self.assertEqual(len(sent), 1)
            self.assertEqual(len(sent[0]["payload"]["TextInfo"]), 4)
            plans = [row for row in events if row["event"] == "轨迹"]
            self.assertEqual(len(plans), 1)
            plan = plans[0]
            expected_side, expected_x = (
                ("右", 736.92) if expected.startswith("G") else ("左", 536.65)
            )
            self.assertEqual(plan["entrance_side"], expected_side)
            self.assertAlmostEqual(
                plan["target_local_x"] + plan["frame"]["x"], expected_x, delta=0.3
            )
            self.assertTrue(all(cmd.throttle == 0 for cmd in api.commands[:5]))


class LiveEvidenceTests(unittest.TestCase):
    def test_b1_direct_target_from_recorded_building_and_task(self):
        folder = config.RUNS / "20261218_103614_496776"
        if not (folder / "result.json").is_file():
            self.skipTest("缺少 B 栋一单元停车重读记录")
        meta = read_json(folder / "static.json")
        start = read_json(folder / "opening.json")
        text = read_json(folder / "result.json")["task"]["ocr_text"]
        task = parse_instruction(text, meta["buildings"])
        course = Course.build(meta, start, task)
        x, y = course.site.frame.world(course.stop_x, course.stop_y)
        self.assertEqual(task.unit, 1)
        self.assertAlmostEqual(x, 536.69, places=2)
        self.assertAlmostEqual(y, 61.49, places=2)

    def test_confirmed_both_doors_and_parked_run(self):
        folder = config.RUNS / "20261217_233659_345926"
        if not (folder / "result.json").is_file():
            self.skipTest("缺少第四轮实车仿真记录")
        records = [
            json.loads(row)
            for row in (folder / "events.jsonl").read_text(encoding="utf8").splitlines()
        ]
        meta = read_json(folder / "static.json")
        start = read_json(folder / "opening.json")
        site = Campus(meta, [start], "19380")
        cams = dict(zip(("front", "right"), start["sensor"]["ego_rgb_cams"][:2]))
        sent = [event for event in records if event["event"] == "已发送任务文本"]
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0]["payload"]["TextInfo"]["LocationText"], "锦汇华庭B栋一单元门口")
        plans = [r for r in records if r["event"] == "轨迹"]
        self.assertEqual([plan["entry"] for plan in plans], [1, 2])
        for index, expected in enumerate((2, 1), start=1):
            votes = UnitVotes()
            for event in records:
                if event["event"] != "单元牌" or event["entry"] != index:
                    continue
                images = {
                    k: cv2.imdecode(np.fromfile(folder / file, np.uint8), 1)
                    for k, file in event["images"].items()
                }
                # 本轮两处确认均来自笔画，单独验证不会从目标文字读取或假设单元顺序。
                det = inspect_signs(
                    None,
                    images,
                    cams,
                    event["pose"],
                    site.target,
                    plans[0]["entrances_x"][index - 1],
                )
                votes.observe(event["time_s"], [d for d, _ in det])
            self.assertEqual(votes.unit, expected)
        with (folder / "telemetry.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(rows[-1]["gear"], "PARKING")
        self.assertLess(float(next(r["t_s"] for r in rows if r["gear"] == "PARKING")), 100)
        for row in rows:
            if float(row["t_s"]) <= sent[0]["time_s"]:
                self.assertEqual(float(row["throttle"]), 0)
            self.assertEqual(float(row["brake"]) * float(row["throttle"]), 0)
            self.assertLess(abs(float(row["speed_mps"])) * 3.6, 30)
            self.assertLess(abs(float(row["accel_mps2"])), 5)
            if row["requested_gear"] == "PARKING":
                self.assertEqual(row["unit"], "1")

    def test_render_delay_and_latest_deadline(self):
        from perception.ocr import Consensus, board_present

        folder = config.RUNS / "20261217_233408_835024"
        if not (folder / "static.json").exists():
            self.skipTest("缺少第三轮开场记录")
        reader = SignReader()
        votes = Consensus()
        task = None
        for i, file in enumerate(sorted(folder.glob("board_*.png"))):
            frame = cv2.imdecode(np.fromfile(file, np.uint8), 1)
            self.assertEqual(board_present(frame), i > 0)
            if i > 0:
                task = votes.observe(
                    float(i), [reader.read(frame, read_json(folder / "static.json")["buildings"])]
                )
        self.assertIsNotNone(task)
        self.assertEqual(task.time_phrase, "最迟在100秒内")
        self.assertEqual(task.location_phrase, "锦汇华庭G栋二单元门口")
        self.assertEqual(task.action_phrase, "抵达并停车，途中最高车速须小于等于30km/h")
        self.assertEqual(task.speed_limit_kmh, 30)

    def test_oblique_plaque_above_entrance_canopy(self):
        folder = config.RUNS / "20261217_232141_797768"
        if not (folder / "events.jsonl").is_file():
            self.skipTest("缺少首次楼前实采")
        records = [
            json.loads(line)
            for line in (folder / "events.jsonl").read_text(encoding="utf8").splitlines()
        ]
        scans = [r for r in records if r["event"] == "单元牌"]
        start = read_json(folder / "opening.json")
        site = Campus(read_json(folder / "static.json"), [start], "19380")
        cams = dict(zip(("front", "right"), start["sensor"]["ego_rgb_cams"][:2]))
        engine = SignReader().engine
        votes = UnitVotes()
        text_votes = 0
        for scan in scans:
            images = {
                key: cv2.imdecode(np.fromfile(folder / name, np.uint8), 1)
                for key, name in scan["images"].items()
            }
            det = inspect_signs(
                engine, images, cams, scan["pose"], site.target, site.target.x + 16.7
            )
            votes.observe(scan["time_s"], [d for d, _ in det])
            text_votes += any(d["ocr_unit"] == 2 for d, _ in det)
        self.assertEqual(votes.unit, 2)
        self.assertFalse(votes.conflict)
        self.assertGreaterEqual(text_votes, 3)
        self.assertAlmostEqual(site.frame.world(votes.x, site.target.face)[0], 570.1, delta=0.8)


@unittest.skipUnless(
    (config.SURVEYS / "20261217_222416_547877" / "survey.json").is_file(), "缺少动态实采"
)
class RealUnitTests(unittest.TestCase):
    def test_project_and_read_actual_plaques(self):
        folder = config.SURVEYS / "20261217_222416_547877"
        meta = read_json(folder / "static.json")
        ext = meta["vla_extension"]
        start = read_json(folder / "samples/00000.json")
        cams = {"front": start["sensor"]["ego_rgb_cams"][0]}
        engine = SignReader().engine
        for letter, sign, unit in [("D", 1, 2), ("E", -1, 1)]:
            b = next(b for b in ext["buildings"] if b["name"][-2] == letter)
            site = Campus(ext, [start], b["id"])
            votes = UnitVotes()
            for i in range(48, 65):
                sample = read_json(folder / f"samples/{i:05}.json")
                p = sample["pose_gnss"]
                pose = (*site.frame.local(p["pos_x"], p["pos_y"]), math.pi / 2)
                img = cv2.imdecode(np.fromfile(folder / sample["images"][0]["file"], np.uint8), 1)
                reads = inspect_signs(
                    engine, {"front": img}, cams, pose, site.target, site.target.x + sign * 16.7
                )
                votes.observe(sample["scene_status"]["used_time"], [d for d, _ in reads])
            self.assertEqual(votes.unit, unit)
            self.assertGreaterEqual(len(votes.samples), 5)
            self.assertLess(abs(votes.x - site.target.x - sign * 16.7), 1)
