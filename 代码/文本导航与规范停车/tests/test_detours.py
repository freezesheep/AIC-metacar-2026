"""用合成地图检查中途绕行、旧路线重接与跨坐标系车位复核。"""

import math
import unittest

import numpy as np
from shapely import Point, box

import config
from control.safety import body
from navigation.mission import Course
from navigation.parking import plan_parking
from navigation.planner import TRACKING_MARGIN_M, sample_segments
from platform_api import observation
from tests.example import message
from tests.test_planning import synthetic


class DetourTests(unittest.TestCase):
    def check_path(self, site, path, start, goal, objects):
        p = path.points
        np.testing.assert_allclose(p[0, :4], (*start, 0))
        np.testing.assert_allclose(p[-1, :2], goal, atol=1e-6)
        ds = np.diff(p[:, 3])
        self.assertTrue(np.all((ds > 0) & (ds <= config.PATH_STEP_M + 1e-7)))
        self.assertLessEqual(np.max(np.abs(p[:, 4])), 1 / config.TURN_RADIUS_M)
        np.testing.assert_allclose(np.diff(np.unwrap(p[:, 2])), ds * p[1:, 4], atol=1e-7)
        self.assertGreaterEqual(path.clearance, config.BODY_MARGIN_M)
        for row in p:
            car = body(site, row[:3])
            for obstacle in objects:
                self.assertGreaterEqual(
                    car.distance(obstacle), config.BODY_MARGIN_M + TRACKING_MARGIN_M
                )

    def test_parallel_both_directions_bypass_away_from_facade(self):
        for sign, target, heading in ((1, "H", 0), (-1, "E", math.pi)):
            with self.subTest(target=target):
                site = synthetic(target=target)
                course = Course(site, sign * 98, 61.5)
                pose = (sign * 60.0, course.stop_y, heading)
                cone = Point(sign * 72, course.stop_y).buffer(0.55)
                path = course.plan(pose, [cone])
                self.check_path(site, path, pose, (course.stop_x, course.stop_y), [cone])
                self.assertEqual(path.expanded, 0)
                self.assertLess(path.points[:, 1].min(), course.stop_y - 2.3)
                last_bend = np.flatnonzero(path.points[:, 4])[-1]
                self.assertGreaterEqual(
                    path.points[-1, 3] - path.points[last_bend, 3], config.FINAL_STRAIGHT_M
                )

    def test_rejoin_central_aisle_before_turn_from_moving_pose(self):
        site = synthetic()
        r = config.TURN_RADIUS_M
        course = Course(site, 98, 61.5)
        # 模拟后台搜索期间，车辆从旧轨迹的第 10 米继续前行并产生少量横偏。
        prior = sample_segments(
            (0, 0, math.pi / 2),
            ((course.stop_y - r, 0), (r * math.pi / 2, -1 / r), (course.stop_x - r, 0)),
        )[80:]
        original = prior.copy()
        pose = (0.07, 12.3, math.pi / 2)
        objects = [Point(0, 29.5).buffer(0.42), box(-0.5, 32.6, 0.3, 33.4)]
        path = course.plan(pose, objects, prior=prior)
        self.assertEqual(path.expanded, 0)
        self.check_path(site, path, pose, (course.stop_x, course.stop_y), objects)
        np.testing.assert_array_equal(prior, original)
        np.testing.assert_allclose(path.points[-200:, :3], prior[-200:, :3])
        # 后段出现新物体后，不能复用不再安全的旧路线或驶入被占用的终点。
        objects.append(Point(course.stop_x, course.stop_y).buffer(0.4))
        with self.assertRaises(ValueError):
            course.plan(pose, objects, prior=prior)

    def test_new_estimate_invalidates_old_detour(self):
        site = synthetic()
        course = Course(site, 98, 61.5)
        first = course.plan((50, 61.5, 0), [Point(69, 61.5).buffer(0.5)])
        # 车辆向前行驶后，近处观测把障碍修正到旧绕行通道的边缘。
        corrected = Point(68.5, 60.6).buffer(0.45)
        self.assertTrue(any(body(site, p[:3]).distance(corrected) < 0.5 for p in first.points))
        pose = (54, 61.5, 0)
        revised = course.plan(pose, [corrected], prior=first.points[28:])
        self.assertEqual(revised.expanded, 0)
        self.check_path(site, revised, pose, (98, 61.5), [corrected])

    def test_rotated_parking_uses_world_map_for_approach_and_destination(self):
        # 车辆从世界坐标 (100,-3) 向 -X 前进，与局部 +Y 一致。
        msg = message(0, x=100)
        msg.pose_gnss.ori_z = 180
        marker = msg.obstacles[0]
        marker.pos_x, marker.pos_y, marker.ori_z = 53, -3, 180
        msg.obstacles = [marker]
        ext = {
            "regions": [],
            "buildings": [
                dict(
                    id=str(side),
                    name="楼",
                    pos_x=23,
                    pos_y=-3 + 31 * side,
                    ori_z=270,
                    length=49,
                    width=18,
                )
                for side in (-1, 1)
            ],
        }
        start = observation(msg)
        cone = Point(79, -3).buffer(0.45)
        course, path = plan_parking(ext, start, msg, world_obstacles=[cone])
        self.check_path(
            course.site, path, (0, 0, math.pi / 2), (0, 47), [Point(0, 21).buffer(0.45)]
        )
        self.assertGreater(np.abs(path.points[:, 0]).max(), 2.3)
        with self.assertRaisesRegex(ValueError, "占用"):
            plan_parking(ext, start, msg, world_obstacles=[Point(53, -3).buffer(0.4)])
