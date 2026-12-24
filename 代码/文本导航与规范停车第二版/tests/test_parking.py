"""第五阶段。真实任务牌及地图配合离线运动模型，不连接元动力。"""

import csv
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import metacar
import numpy as np

import config
from control.speed import DriveLimits
from controller import navigate
from navigation.parking import plan_parking
from perception.ocr import SignReader
from perception.parking_vision import bay_ground
from platform_api import observation
from replay import read_json
from tests.drive_model import CAPTURE, Inline, ModelScene

RUN = config.RUNS / "20261218_000439_734121"
TASK = "100秒内找到空的停车位停车，并且全程不得超过30km/h"


def parking_scene(**options):
    api = ModelScene("E", 1, **options)
    api.task = TASK
    return api


def plan(api):
    return plan_parking(
        api.static.vla_extension.model_dump(mode="json"), observation(api.msg), api.msg
    )


def parked_car(marker):
    car = marker.model_copy(deep=True)
    car.id = 1001
    car.type = metacar.ObstacleType.CAR
    car.length, car.width = 4.8, 2.0
    return car


@unittest.skipUnless((CAPTURE / "static.json").is_file(), "缺少本机实采地图")
class ParkingTests(unittest.TestCase):
    def simulate(self, api, reader=None):
        with TemporaryDirectory() as tmp, patch("controller.save_image", return_value="model.png"):
            folder = navigate(api, Path(tmp), DriveLimits(30, 5), reader or api, executor=Inline())[
                -1
            ]
            report = read_json(folder / "result.json")
            with (folder / "telemetry.csv").open(encoding="utf-8-sig") as f:
                self.rows = list(csv.DictReader(f))
            self.events = [
                json.loads(line)
                for line in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            return report

    def assert_parked(self, api, result):
        self.assertTrue(result["parked"], result)
        self.assertEqual(len(api.texts), 1)
        self.assertTrue(result["parking"]["ground_confirmed"])
        self.assertTrue(result["parking"]["pose_check"]["inside"])
        self.assertLess(result["last_pose"][0], 100)
        self.assertLess(result["abs_accel_peak_mps2"], 5)
        self.assertLess(result["speed_peak_mps"], result["effective_speed_kmh"] / 3.6)
        self.assertEqual(self.rows[-1]["gear"], "PARKING")
        for r in self.rows:
            self.assertEqual(float(r["throttle"]) * float(r["brake"]), 0)
            if r["requested_gear"] == "PARKING":
                self.assertGreaterEqual(int(r["slot_clear_frames"]), config.PARK_CLEAR_FRAMES)
                self.assertEqual(r["slot_inside"], "True")
                self.assertLessEqual(abs(float(r["speed_mps"])), config.PARK_SPEED_MPS)

    @unittest.skipUnless((RUN / "opening.json").is_file(), "缺少空车位任务采样")
    def test_actual_empty_slot_board_and_geometry(self):
        api = parking_scene()
        meta = read_json(RUN / "static.json")
        api.static.vla_extension = metacar.VLAExtension.model_validate(meta, by_name=True)
        start = read_json(RUN / "opening.json")
        api.msg.obstacles = [
            metacar.ObstacleInfo.model_validate(x, by_name=True) for x in start["obstacles"]
        ]
        api.msg.pose_gnss = type(api.msg.pose_gnss).model_validate(start["pose_gnss"], by_name=True)
        boards = [
            cv2.imdecode(np.fromfile(f, np.uint8), 1) for f in sorted(RUN.glob("board_*.png"))
        ]
        self.assertEqual(len(boards), 2)
        original = api.main_loop

        def frames():
            for msg, views in original():
                if api.steps <= 15:
                    views[0].frame = boards[int(api.steps >= 5)]
                yield msg, views

        api.main_loop = frames
        report = self.simulate(api, SignReader())
        self.assert_parked(api, report)
        self.assertEqual(report["task"]["ocr_text"], TASK)
        self.assertEqual(report["task"]["target_type"], "empty_slot")
        self.assertEqual(report["task"]["action_phrase"], "找到并停车，并且全程不得超过30km/h")
        self.assertEqual(report["plans"], 1)
        self.assertAlmostEqual(report["last_pose"][2], 668.5, delta=0.1)
        self.assertAlmostEqual(report["last_pose"][3], 24.93, delta=0.24)
        review = [e for e in self.events if e["event"] == "车位复核"]
        self.assertGreaterEqual(len({e["time_s"] for e in review}), 3)
        self.assertFalse(any(e["event"] == "单元牌" for e in self.events))

    def test_three_approach_directions_and_delays(self):
        for x, y, angle, delay in ((605.5, 22, 90, 1), (670, 17, 0, 3), (669, 21, 65, 4)):
            with self.subTest(angle=angle):
                api = parking_scene(delay=delay, gain=150)
                bay = api.msg.obstacles[0]
                bay.pos_x, bay.pos_y, bay.ori_z = x, y, angle
                report = self.simulate(api)
                self.assert_parked(api, report)
                self.assertLess(math.dist(report["last_pose"][2:], (x, y)), 0.25)

    def test_occupied_and_duplicate_ids(self):
        api = parking_scene()
        marker = api.msg.obstacles[0]
        api.msg.obstacles.append(parked_car(marker))
        with self.assertRaisesRegex(ValueError, "占用"):
            plan(api)
        other = marker.model_copy(deep=True)
        other.pos_x, other.pos_y = 605.5, 22.0
        api.msg.obstacles.append(other)
        self.assertEqual(marker.id, other.id)
        result = self.simulate(api)
        self.assert_parked(api, result)
        self.assertAlmostEqual(result["last_pose"][2], 605.5, delta=0.15)

    def test_missing_narrow_and_excessive_overlap(self):
        api = parking_scene()
        marker = api.msg.obstacles[0]
        marker.pos_y = 26.1
        with self.assertRaisesRegex(ValueError, "重叠"):
            plan(api)
        marker.width = 2.0
        with self.assertRaisesRegex(ValueError, "尺寸"):
            plan(api)
        api.msg.obstacles.clear()
        result = self.simulate(api)
        self.assertFalse(result["parked"])
        self.assertIn("单个车位", result["reason"])
        self.assertEqual(len(api.texts), 1)
        self.assertTrue(all(c.throttle == 0 for c in api.commands))

    def test_measured_footprint_and_visual_gate(self):
        api = parking_scene()
        course, path = plan(api)
        bay = course.bay
        self.assertGreater(course.overlap, 1)
        self.assertLess(course.overlap, 1.2)
        self.assertLessEqual(np.max(abs(path.points[:, 4])), 1 / config.TURN_RADIUS_M)
        self.assertTrue(bay.contains_car(course.site, (bay.x, bay.y, bay.heading)))
        self.assertFalse(bay.contains_car(course.site, (bay.x + 0.17, bay.y, bay.heading)))
        self.assertFalse(bay.contains_car(course.site, (bay.x, bay.y, bay.heading + 0.08)))
        pose = (bay.x, bay.y - 7.5, bay.heading)
        camera = observation(api.msg)["sensor"]["ego_rgb_cams"][0]
        self.assertTrue(bay_ground(api.blank, camera, pose, bay)["clear"])
        blocked = api.blank.copy()
        blocked[253:322, 309:332] = 0
        self.assertFalse(bay_ground(blocked, camera, pose, bay)["clear"])

    def test_unknown_ground_cannot_unlock_bay(self):
        api = parking_scene()
        original = api.main_loop

        def occluded():
            for msg, views in original():
                if msg.pose_gnss.pos_y > 14.9:
                    views[0].frame = np.zeros_like(api.blank)
                yield msg, views

        api.main_loop = occluded
        result = self.simulate(api)
        self.assertFalse(result["parked"])
        self.assertFalse(result["parking"]["ground_confirmed"])
        self.assertIn("地面", result["reason"])
        self.assertFalse(any(c.gear == metacar.GearMode.PARKING for c in api.commands))

    def test_vehicle_occupies_bay_after_launch(self):
        api = parking_scene()
        original = api.main_loop

        def intruder():
            for msg, views in original():
                if api.steps == 95:
                    msg.obstacles.append(parked_car(msg.obstacles[0]))
                yield msg, views

        api.main_loop = intruder
        report = self.simulate(api)
        self.assertFalse(report["parked"])
        self.assertIn("占用", report["reason"])
        self.assertTrue(any(e["event"] == "车位被占用" for e in self.events))
        self.assertFalse(any(c.gear == metacar.GearMode.PARKING for c in api.commands))
