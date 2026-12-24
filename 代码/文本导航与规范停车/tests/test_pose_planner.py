"""在旋转坐标、非整格终点和有路障的园区内检查泊车 A*。"""

import math
import unittest
from types import SimpleNamespace

import numpy as np
from shapely import Point, box

import config
from navigation.planner import Planner


def _site():
    return SimpleNamespace(
        geometry=box(-70, -70, 70, 70),
        length=4.814,
        width=2.18,
        radius=math.hypot(4.814, 2.18) / 2,
    )


class PosePlannerTests(unittest.TestCase):
    def check_pose(self, path, pose, goal, lead, tail):
        p = path.points
        np.testing.assert_allclose(p[0, :4], (*pose, 0.0), atol=1e-8)
        np.testing.assert_allclose(p[-1, :2], goal[:2], atol=1e-7)
        self.assertAlmostEqual(math.remainder(p[-1, 2] - goal[2], math.tau), 0)
        ds = np.diff(p[:, 3])
        self.assertTrue(((ds > 0) & (ds <= config.PATH_STEP_M + 1e-8)).all())
        np.testing.assert_allclose(np.diff(np.unwrap(p[:, 2])), ds * p[1:, 4], atol=1e-7)
        self.assertLessEqual(np.max(np.abs(p[:, 4])), 1 / config.TURN_RADIUS_M)
        bends = np.flatnonzero(p[:, 4])
        self.assertGreaterEqual(p[bends[0] - 1, 3], lead - 1e-7)
        self.assertGreaterEqual(p[-1, 3] - p[bends[-1], 3], tail - 1e-7)
        self.assertGreaterEqual(path.clearance, config.BODY_MARGIN_M)
        self.assertGreater(path.expanded, 0)

    def test_arbitrary_heading_exact_finish_and_non_grid_pose(self):
        solver = Planner(_site(), hypothesis=True)
        offset = math.radians(7)
        # 起步直线后先转回车位方向，额外的 9 cm 必须由轨迹消除，不能舍入。
        side = 6.5 * math.sin(offset) + config.TURN_RADIUS_M * (1 - math.cos(offset)) + 0.09
        for heading in (math.radians(23), math.radians(-130)):
            with self.subTest(heading=heading):
                c, s = math.cos(heading), math.sin(heading)
                pose = (0.126, 0.07, heading + offset)
                goal = (pose[0] + 45.07 * c - side * s, pose[1] + 45.07 * s + side * c, heading)
                path = solver.route_to_pose(goal, pose=pose, lead=6.5)
                self.check_pose(path, pose, goal, 6.5, 10)

    def test_cone_detour_with_reserved_bays_and_exact_alignment(self):
        pose, goal = (0, 0, 0), (58.19, 0.08, 0)
        cone = Point(25, 0).buffer(0.6)
        # 右侧车位挡住绕行方向，目标左侧相邻车位允许贴近但不能跨线。
        others = [box(21, -70, 29, -1.8), box(55.59, 1.48, 60.79, 4.28)]
        solver = Planner(_site(), hypothesis=True, obstacles=[cone])
        path = solver.route_to_pose(goal, pose=pose, lead=6.5, reserved=others)
        self.check_pose(path, pose, goal, 6.5, 10)
        near_cone = np.argmin(np.abs(path.points[:, 0] - 25))
        self.assertGreater(path.points[near_cone, 1], 3.5)

    def test_blocked_lead_tail_and_separated_corridors(self):
        for obstacle in (Point(4, 0).buffer(0.4), Point(52, 0).buffer(0.4), box(20, -70, 21, 70)):
            with self.subTest(obstacle=obstacle):
                solver = Planner(_site(), hypothesis=True, obstacles=[obstacle])
                with self.assertRaises(ValueError):
                    solver.route_to_pose((58, 0, 0), pose=(0, 0, 0), lead=6.5)
