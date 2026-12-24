"""实采楼体与标定，合成银色护栏和车辆动力学。不连接训练平台。"""

import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from shapely import LineString

import config
from control.safety import body
from control.speed import DriveLimits
from controller import navigate
from replay import read_json
from tests.drive_model import CAPTURE, Inline, ModelScene
from tests.test_guardrail_vision import render


class RailTrip(ModelScene):
    def __init__(self, letter, unit, ahead, right, edge):
        super().__init__(letter, unit, missing=True)
        self.camera = self.msg.sensor.ego_rgb_cams[0].model_dump(mode="json")
        p = self.msg.pose_gnss
        # 采样起点朝北。横梁的真实位置仅由仿真器用于成像与独立测距。
        self.center = p.pos_x + right, p.pos_y + ahead
        self.edge = edge
        self.clearance = math.inf
        endpoints = [(self.center[0] + k * edge[0], self.center[1] + k * edge[1]) for k in (-1, 1)]
        self.rail = LineString(endpoints).buffer(config.GUARDRAIL_RADIUS_M)

    def draw_signs(self):
        super().draw_signs()
        p = self.msg.pose_gnss
        c, s = math.cos(self.heading), math.sin(self.heading)

        def local(x, y):
            return x * c + y * s, x * s - y * c

        center = local(self.center[0] - p.pos_x, self.center[1] - p.pos_y)
        if 3.5 < center[0] < 23 and abs(center[1]) < 17:
            frame = render(self.camera, center, local(*self.edge))
        else:
            frame = self.blank.copy()
        frame[0, 0, 0] = self.steps % 256  # 区分静止画面与重复帧
        self.images[0].frame = frame
        hull = body(self.msg.main_vehicle, (p.pos_x, p.pos_y, self.heading))
        self.clearance = min(self.clearance, hull.distance(self.rail))


@unittest.skipUnless((CAPTURE / "frames/00004_00.png").is_file(), "缺少本机楼群采样原图")
class GuardrailDriveTests(unittest.TestCase):
    def simulate(self, letter, unit, ahead, right, edge, plans):
        with TemporaryDirectory() as tmp, patch("controller.save_image", return_value="simulated.png"):
            api = RailTrip(letter, unit, ahead, right, edge)
            folder = navigate(api, Path(tmp), DriveLimits(30, 5), api, executor=Inline())[-1]
            result = read_json(folder / "result.json")
            events = [json.loads(line) for line in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            confirmed = [e for e in events if e["event"] == "确认银色护栏"]
            self.assertTrue(confirmed)
            self.assertTrue(result["parked"], result)
            self.assertEqual(result["plans"], plans)
            self.assertLess(result["last_pose"][0], 100)
            self.assertGreaterEqual(api.clearance, config.BODY_MARGIN_M)
            self.assertLess(result["abs_accel_peak_mps2"], 5)
            return api.clearance, result["last_pose"][0], result["abs_accel_peak_mps2"], len(confirmed)

    def test_crossing_center_can_rejoin_after_bend(self):
        self.simulate("B", 1, 35, 0., (1.25, 0.), 2)

    def test_far_roadside_rail_does_not_cause_route_oscillation(self):
        self.simulate("C", 1, 37, 3.5, (1.25, 0.), 1)

    def test_oblique_and_partial_intrusions(self):
        for case in (("G", 2, 30, -1.6, (1.1, .65)), ("B", 1, 35, 1.8, (1.25, 0.)),
                     ("F", 1, 32, 1.7, (.85, .92))):
            with self.subTest(case=case):
                self.simulate(*case, 2)
