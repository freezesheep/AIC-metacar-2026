"""外圈的几何检查，离线运行，无需元动力和采集目录。"""
import math
import unittest

import numpy as np
import shapely

from navigation import settings as cfg
from navigation.perimeter import plan_loop
from navigation.site import Size, inspection_bounds, pose_of, region_shape, visual_shapes


class PerimeterTest(unittest.TestCase):
    def setUp(self):
        self.regions = [
            dict(type=0, pos_x=26.2, pos_y=0., length=30., width=6., ori_z=0.),
            dict(type=1, pos_x=26.2, pos_y=21.9, length=30., width=30., ori_z=0.),
        ]
        self.sample = dict(pose_gnss=dict(pos_x=-0.15, pos_y=0., ori_z=0.),
                           main_vehicle=dict(length=4.814, width=2.18))

    def check_route(self, obstacles=()):
        points = np.array(plan_loop(self.regions, self.sample, obstacles))
        np.testing.assert_allclose(points[0], pose_of(self.sample["pose_gnss"]), atol=1e-7)
        ds = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
        self.assertGreater(ds.min(), 1e-6)
        self.assertLessEqual(ds.max(), cfg.PATH_STEP_M + 1e-7)
        delta = np.abs(np.diff(points[:, 2]))
        self.assertTrue(np.all(delta <= 2*np.arcsin(ds / (2*cfg.TURN_RADIUS_M)) + 1e-7))

        # 找到入环点，验证一周闭合，整条路径上的车身均在两区的共同外沿之外。
        match = np.linalg.norm(points[:, :2] - points[-1, :2], axis=1) < 1e-6
        self.assertEqual(match.sum(), 2)
        loop = points[np.flatnonzero(match)[0]:]
        self.assertAlmostEqual(abs(loop[-1, 2] - loop[0, 2]), math.tau, places=6)
        region = shapely.union_all([region_shape(r) for r in self.regions]).convex_hull
        self.assertTrue(shapely.Polygon(loop[:, :2]).contains(region))
        blocked = shapely.union_all([region, *visual_shapes(obstacles)])
        cars = Size.of(self.sample["main_vehicle"]).corners(points)
        clearance = shapely.distance(shapely.polygons(cars), blocked).min()
        self.assertGreater(clearance, cfg.BODY_MARGIN_M + cfg.TRACKING_MARGIN_M)
        return ds.sum()

    def test_two_regions(self):
        self.assertAlmostEqual(self.check_route(), 168.01358, places=4)

    def test_unequal_widths_open_only_the_outside_corner(self):
        # 场景二公开尺寸及开场左相机近景车心。旧外接矩形误封了右转空间。
        self.regions[1].update(pos_y=26.1, length=40., width=40.)
        obstacles = [list(shapely.Point(xy).buffer(1.4).exterior.coords)
                     for xy in [(9.32, 7.52), (13.02, 11.84)]]
        envelope, blocked = inspection_bounds(self.regions, obstacles)
        self.assertTrue(envelope.contains(shapely.Point(7., -2.)))
        self.assertFalse(blocked.contains(shapely.Point(7., -2.)))
        self.assertTrue(blocked.contains(shapely.Point(26., 4.5)))
        self.assertAlmostEqual(self.check_route(obstacles), 209.82032, places=4)
        # 同一块空地出现真实障碍时绝不能强行驶入。
        wall = [(5., -4.), (7., -4.), (7., 2.), (5., 2.)]
        with self.assertRaises(ValueError):
            plan_loop(self.regions, self.sample, obstacles + [wall])

    def test_offset_for_obstacle(self):
        regular = self.check_route()
        blocked = self.check_route([[(24, -5), (28, -5), (28, -7), (24, -7)]])
        self.assertGreater(blocked, regular)

    def test_rotate_translate(self):
        angle = math.radians(-37)
        a, b = math.cos(angle), math.sin(angle)
        for r in [*self.regions, self.sample["pose_gnss"]]:
            x, y = r["pos_x"], r["pos_y"]
            r.update(pos_x=a*x-b*y-103, pos_y=b*x+a*y+52, ori_z=37)
        self.check_route()

    def test_no_region_or_no_clearance(self):
        with self.assertRaises(ValueError):
            plan_loop([], self.sample)
        self.sample["pose_gnss"].update(pos_x=26., pos_y=5.)
        with self.assertRaises(ValueError):
            plan_loop(self.regions, self.sample)

    def test_no_partial_route_when_obstructed(self):
        with self.assertRaises(ValueError):
            plan_loop(self.regions, self.sample, [[(24,-3), (26,-3), (26,-19), (24,-19)]])


if __name__ == "__main__":
    unittest.main()
