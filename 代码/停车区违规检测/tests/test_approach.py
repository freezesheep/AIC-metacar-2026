"""外圈按视觉目标靠近。使用合成停车场验证原路径冻结、转弯和净空约束。"""
import math
import unittest

import numpy as np
import shapely

from navigation import settings as cfg
from navigation.approach import adjust
from navigation.perimeter import plan_loop
from navigation.site import Size, path_gap, region_shape


def stations(path):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]


class ApproachTest(unittest.TestCase):
    def setUp(self):
        self.size = Size(4.814, 2.18)
        x = np.arange(0., 42., .20)
        self.path = np.column_stack((x, 0*x, 0*x))
        self.region = shapely.box(-1., 3.5, 43., 26.)

    def check_change(self, original, result, station, zone):
        self.assertEqual(original.shape, result.shape)
        self.assertGreater(np.linalg.norm(result-original), 0.)
        frozen = stations(original) <= station + cfg.MAX_LOOKAHEAD_M
        np.testing.assert_array_equal(result[frozen], original[frozen])
        np.testing.assert_array_equal(result[-1], original[-1])
        self.assertEqual(path_gap(result, self.size, zone, planning=True), len(result))
        for q in (original, result):
            ds = np.diff(stations(q))
            angle = np.diff(np.unwrap(q[:, 2]))
            self.assertTrue(np.all(2*abs(np.sin(angle/2))*cfg.TURN_RADIUS_M <= ds+1e-7))

    def test_skip_no_near_past_outside_and_invalid_targets(self):
        for targets in ([], [(23., 5.)], [(1., 16.)], [(23., -11.)], [(np.nan, 13.)]):
            route = adjust(self.path, 8., targets, self.size, self.region)
            np.testing.assert_array_equal(route, self.path)
        late = adjust(self.path, 30., [(38., 16.)], self.size, self.region)
        np.testing.assert_array_equal(late, self.path)

    def test_turns_toward_both_sides_and_does_not_modify_original(self):
        original = self.path.copy()
        for side in (-1, 1):
            target = (23., side*13.)
            zone = shapely.box(0, 3.5*side, 42., 24.*side)
            route = adjust(self.path, 7., [target], self.size, zone)
            self.check_change(original, route, 7., zone)
            self.assertGreater(np.interp(23., route[:, 0], side*route[:, 1]), .5)
            np.testing.assert_array_equal(original, self.path)
            np.testing.assert_array_equal(adjust(original, 7., [target], self.size, zone), route)

    def test_early_hint_keeps_oblique_views_straight(self):
        goal = (21., 11.)
        route = adjust(self.path, 0., [goal], self.size, self.region)
        window = (route[:, 0] >= goal[0]-.45*goal[1]-1.67) & (route[:, 0] <= goal[0]+.45*goal[1]+2.17)
        self.assertGreater(route[window, 1].min(), .5)
        np.testing.assert_allclose(route[window, 2], 0., atol=1e-7)

    def test_obstacle_limits_or_cancels_approach(self):
        target = [(23., 13.)]
        narrow = shapely.box(-1., 3., 43., 26.)
        limited = adjust(self.path, 4., target, self.size, narrow)
        self.check_change(self.path, limited, 4., narrow)
        full = adjust(self.path, 4., target, self.size, self.region)
        self.assertLess(limited[:, 1].max(), full[:, 1].max())
        blocked = shapely.union_all([self.region, shapely.box(22., 2.15, 24., 4.)])
        route = adjust(self.path, 4., target, self.size, blocked)
        np.testing.assert_array_equal(route, self.path)
        protruding = adjust(self.path, 4., target+[(23., 4.7)], self.size, self.region)
        np.testing.assert_array_equal(protruding, self.path)

    def test_far_only_still_approaches_but_keeps_clearance(self):
        target = [(23., 22.)]
        route = adjust(self.path, 4., target, self.size, self.region)
        self.check_change(self.path, route, 4., self.region)
        self.assertGreater(route[:, 1].max(), .9)
        wall = shapely.box(5., 8., 41., 9.)
        hidden = adjust(self.path, 4., target, self.size, self.region, obstacles=wall)
        np.testing.assert_array_equal(hidden, self.path)
        block = shapely.box(20., 2.15, 27., 3.)
        blocked = adjust(self.path, 4., target, self.size, self.region, obstacles=block)
        np.testing.assert_array_equal(blocked, self.path)

    def test_choose_one_visible_side_giving_unread_number_priority(self):
        zones = self.region.union(shapely.box(-1., -26., 43., -3.5))
        goals = [(21., 11.), (19., -22.)]
        route = adjust(self.path, 1., goals, self.size, zones)
        self.check_change(self.path, route, 1., zones)
        self.assertLess(route[:,1].min(), -.5)
        urgent = adjust(self.path, 1., goals, self.size, zones, pending=goals[:1])
        self.check_change(self.path, urgent, 1., zones)
        self.assertGreater(urgent[:,1].max(), .5)

    def test_actual_planner_loop_returns_to_tangent_before_corner(self):
        regions = [dict(type=0, pos_x=26.2, pos_y=0., ori_z=0., length=30., width=6.),
                   dict(type=1, pos_x=26.2, pos_y=21.9, ori_z=0., length=30., width=30.)]
        sample = dict(pose_gnss=dict(pos_x=-.15, pos_y=0., ori_z=0.),
                      main_vehicle=dict(width=self.size.width, length=self.size.length))
        original = np.array(plan_loop(regions, sample))
        zone = shapely.union_all([region_shape(r) for r in regions])
        arc = stations(original)
        east = np.flatnonzero(np.isclose(original[:, 0], original[:, 0].max()))
        j = east[len(east)//2]
        station = arc[j]-11.
        target = (original[j, 0]-11., original[j, 1])
        route = adjust(original, station, [target], self.size, zone)
        self.check_change(original, route, station, zone)
        self.assertLess(math.dist(route[j, :2], target), math.dist(original[j, :2], target)-.5)
        straight = (arc >= arc[east[0]]+1) & (arc <= arc[east[-1]]-1)
        np.testing.assert_array_equal(original[~straight], route[~straight])


if __name__ == "__main__":
    unittest.main()
