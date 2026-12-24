"""住宅门前近端重规划。覆盖实采弯中停车、镜像入口、平行横偏和净空不足。"""

import json
import math
import unittest
from types import SimpleNamespace

import numpy as np
from shapely import Point

import config
from navigation.mission import Course
from navigation.planner import Planner
from replay import read_json
from tests.test_planning import synthetic


class DoorApproachTests(unittest.TestCase):
    def check_path(self, path, pose, goal, heading):
        self.assertEqual(path.method, "door_approach")
        self.assertGreaterEqual(path.clearance, config.BODY_MARGIN_M)
        p = path.points
        np.testing.assert_allclose(p[0, :4], (*pose, 0.0), atol=1e-8)
        np.testing.assert_allclose(p[-1, :2], goal, atol=1e-6, rtol=0)
        self.assertAlmostEqual(math.remainder(p[-1, 2] - heading, math.tau), 0., delta=1e-6)
        ds = np.diff(p[:, 3])
        self.assertTrue(np.all((ds > 0) & (ds <= config.PATH_STEP_M + 1e-8)))
        self.assertLessEqual(np.max(abs(p[:, 4])), 1 / config.TURN_RADIUS_M)
        np.testing.assert_allclose(np.diff(p[:, 2]), p[1:, 4] * ds, atol=1e-8)

    def test_recorded_stop_after_railing_disappears(self):
        folder = config.RUNS / "20261222_142314_007141"
        files = ("static.json", "opening.json", "result.json", "events.jsonl")
        if not all((folder / name).is_file() for name in files):
            self.skipTest("缺少场景四门前栏杆采样")
        task = SimpleNamespace(**read_json(folder / "result.json")["task"])
        course = Course.build(read_json(folder / "static.json"), read_json(folder / "opening.json"), task)
        with (folder / "events.jsonl").open(encoding="utf8") as src:
            stop = next(row["pose"] for row in map(json.loads, src) if row["event"] == "保护停车")
        frame = course.site.frame
        pose = (*frame.local(stop["pos_x"], stop["pos_y"]), -math.radians(stop["ori_z"]) - frame.angle)
        path = course.plan(pose, [])
        self.check_path(path, pose, (course.stop_x, course.stop_y), math.pi)
        self.assertLess(path.points[-1, 3], 9.)

    def test_both_directions_from_non_grid_yaw(self):
        for sign, name in ((-1, "E"), (1, "H")):
            with self.subTest(sign=sign):
                end = math.pi if sign < 0 else 0.
                pose = (sign * 89.908, 60.082, end + sign * math.radians(26.944))
                goal = (sign * 98., 61.5)
                path = Planner(synthetic(target=name), hypothesis=True).route(goal, pose=pose)
                self.check_path(path, pose, goal, end)
                last_turn = np.flatnonzero(path.points[:, 4])[-1]
                tail = path.points[-1, 3] - path.points[last_turn, 3]
                self.assertTrue(3.5 < tail < config.FINAL_STRAIGHT_M)

    def test_shorter_than_normal_straight_and_approach_from_other_side(self):
        goal = (98., 61.5)
        planner = Planner(synthetic(), hypothesis=True)
        for pose in ((96.3, 61.5, 0.), (100., 61.5, math.pi), (*goal, math.pi)):
            path = planner.route(goal, pose=pose)
            self.check_path(path, pose, goal, pose[2])
            self.assertAlmostEqual(path.points[-1, 3], abs(goal[0] - pose[0]))
        pose = (94.1, 61.17, 0.)
        path = planner.route(goal, pose=pose)
        self.check_path(path, pose, goal, 0.)
        self.assertLess(path.points[:, 4].min(), 0.)
        self.assertGreater(path.points[:, 4].max(), 0.)

    def test_near_door_checks_body_sides_and_occupied_stop(self):
        pose, goal = (89., 61.5, 0.), (98., 61.5)
        # 物体在中心线之外，但会侵入车侧安全距离。
        side = Point(94., 63.4).buffer(.2)
        planner = Planner(synthetic(), hypothesis=True, obstacles=[side])
        self.assertIsNone(planner._near_door(pose, (*goal, 0.)))
        occupied = Planner(synthetic(), hypothesis=True, obstacles=[Point(*goal).buffer(.3)])
        with self.assertRaises(ValueError):
            occupied.route(goal, pose=pose)
