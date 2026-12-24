"""在已采集住宅地图上注入可控障碍。替代 SDK 和图像检测，不运行平台。"""

import csv
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import metacar
from shapely.geometry import box

import config
from control.safety import body
from control.speed import DriveLimits
from controller import navigate
from replay import read_json
from tests.drive_model import CAPTURE, Inline, ModelScene


class TrafficScene(ModelScene):
    """选取历史 G2 路线的楼前直道，按车到障碍的距离触发可重复的冲突。"""

    def __init__(self, kind, ahead, *, velocity=0., duration=math.inf, door=False, delay=2):
        super().__init__("G", 2, missing=True, delay=delay)
        self.ahead, self.duration = ahead, duration
        self.trigger = None
        self.clearance = math.inf
        self.background = list(self.msg.obstacles)
        obj = self.actor = self.background[0].model_copy(deep=True)
        obj.id, obj.type = 902, kind
        obj.vel_x, obj.vel_y, obj.ori_z = 0., velocity, 0.
        obj.length, obj.width = (.7, 2.) if kind == metacar.ObstacleType.MOTORCYCLE else (.6, .6)
        self.x = self.block.pos_x + 16.72 - 7 if door else 695.
        self.y = 59.255

    def draw_signs(self):
        self.images[0].frame = self.blank
        self.blank[0, 0, 0] = self.steps % 255
        self.msg.obstacles = self.background.copy()
        t, p = self.msg.scene_status.used_time, self.msg.pose_gnss
        if self.trigger is None:
            if p.pos_x < self.x - self.ahead:
                return
            self.trigger = t
        age = t - self.trigger
        if age > self.duration:
            return
        obj = self.actor
        obj.pos_x, obj.pos_y = self.x, self.y + (age - 2.5) * obj.vel_y
        if obj.pos_y > self.y + 4:
            return
        self.msg.obstacles.append(obj)
        a, b = obj.length / 2, obj.width / 2
        shape = box(obj.pos_x - a, obj.pos_y - b, obj.pos_x + a, obj.pos_y + b)
        car = body(self.msg.main_vehicle, (p.pos_x, p.pos_y, self.heading))
        self.clearance = min(self.clearance, car.distance(shape))


@unittest.skipUnless((CAPTURE / "static.json").is_file(), "缺少本机楼群采样")
class DynamicDriveTests(unittest.TestCase):
    def simulate(self, scene):
        with (TemporaryDirectory() as tmp, patch("controller.save_image", return_value="mock.png"),
              patch("control.avoidance.detect_obstacles", return_value=[])):
            folder = navigate(scene, Path(tmp), DriveLimits(30, 5), scene, executor=Inline())[-1]
            report = read_json(folder / "result.json")
            with (folder / "telemetry.csv").open(encoding="utf-8-sig") as stream:
                self.frames = list(csv.DictReader(stream))
            self.events = [json.loads(row) for row in (folder / "events.jsonl").read_text(
                encoding="utf8").splitlines()]
        self.assertIsNotNone(scene.trigger)
        self.assertTrue(report["parked"], report)
        self.assertIsNone(report["impact"])
        self.assertEqual(report["retreats"], 0)
        self.assertGreaterEqual(scene.clearance, config.BODY_MARGIN_M)
        self.assertLess(report["abs_accel_peak_mps2"], 5.)
        self.assertLess(report["last_pose"][0], 100.)
        self.assertTrue(all(not (c.throttle and c.brake) for c in scene.commands))
        return report

    def test_first_route_waits_for_launch_corridor_without_resubmitting_board(self):
        scene = ModelScene("G", 2, missing=True)
        original = scene.main_loop
        actor = scene.msg.obstacles[0].model_copy(deep=True)
        actor.type, actor.id = metacar.ObstacleType.ROAD_OBSTACLE, 903
        actor.pos_x = scene.msg.pose_gnss.pos_x
        actor.pos_y = scene.msg.pose_gnss.pos_y + 5.
        actor.length, actor.width, actor.ori_z = 12., .5, 0.
        actor.vel_x = actor.vel_y = 0.

        def temporary_block():
            for msg, frames in original():
                if msg.scene_status.used_time < 5.:
                    msg.obstacles.append(actor)
                    yield msg, frames
                    msg.obstacles.pop()
                else:
                    yield msg, frames

        scene.main_loop = temporary_block
        with (TemporaryDirectory() as tmp, patch("controller.save_image", return_value="mock.png"),
              patch("control.avoidance.detect_obstacles", return_value=[])):
            folder = navigate(scene, Path(tmp), DriveLimits(30, 5), scene, executor=Inline())[-1]
            report = read_json(folder / "result.json")
        self.assertTrue(report["parked"], report)
        self.assertEqual(report["text_send_count"], 1)
        self.assertEqual((report["plans"], report["blocked_waits"]), (2, 1))
        self.assertTrue(all(cmd.throttle == 0 for cmd in scene.commands[:75]))

    def test_pedestrian_and_motorcycle_cross_without_chasing_a_detour(self):
        for kind, ahead, velocity in ((metacar.ObstacleType.PEDESTRIAN, 9, 1.4),
                                      (metacar.ObstacleType.MOTORCYCLE, 12, 3.2)):
            with self.subTest(kind=kind):
                report = self.simulate(TrafficScene(kind, ahead, velocity=velocity))
                self.assertEqual(report["replans"], 0)
                self.assertTrue(any(f["motion_ttc_s"] and f["motion_mode"] in ("yield", "stop")
                                    for f in self.frames))
                self.assertTrue(any(e["event"] == "动态避障" and e["mode"] == "clear"
                                    for e in self.events))

    def test_late_block_releases_after_retries_and_missing_rear(self):
        scene = TrafficScene(metacar.ObstacleType.ROAD_OBSTACLE, 8, duration=8.)
        report = self.simulate(scene)
        self.assertEqual(report["blocked_waits"], 1)
        self.assertEqual(report["replans"], config.REPLAN_MAX_TRIES)
        release = next(e for e in self.events if e["event"] == "复核解除，恢复原路线")
        self.assertGreaterEqual(release["time_s"] - scene.trigger, scene.duration + config.BLOCKED_REVIEW_S)
        self.assertEqual(report["active_plan"], 1)

    def test_early_shift_ends_inside_original_door_area(self):
        report = self.simulate(TrafficScene(metacar.ObstacleType.ROAD_OBSTACLE, 18, door=True))
        self.assertEqual(report["replans"], 1)
        self.assertGreater(max(map(abs, report["stop_offset_m"])), 1.)
        actual = report["last_pose"][2:]
        for center, pos in zip(report["nominal_stop_world"], actual):
            self.assertLess(abs(pos - center), config.TARGET_SIZE_M / 2)
