"""合成位姿核查观察位置选择，不连接平台。"""
import unittest

import numpy as np
import shapely

from navigation.perimeter import plan_loop
from navigation.viewpoints import select_views


class ViewpointsTest(unittest.TestCase):
    def setUp(self):
        self.arc = np.arange(0., 50., .16)
        self.poses = np.column_stack((self.arc, 0*self.arc, 0*self.arc))
        self.bends = np.zeros(len(self.arc)-1, dtype=bool)

    def views(self, targets, **kwargs):
        return select_views(self.poses, self.arc, self.bends, targets, 1.67, -2.17, **kwargs)

    def test_pending_without_new_map_and_camera_crop_margin(self):
        target = (25., 11.)
        for ratio in (.385, .56):
            front, rear = self.views([], pending=[target], edge_ratio=ratio)
            self.assertEqual((front.camera, rear.camera), ("front", "rear"))
            self.assertGreaterEqual(target[0]-self.arc[front.index]-1.67, ratio*11.+.45)
            self.assertGreaterEqual(self.arc[rear.index]-2.17-target[0], ratio*11.+.45)
            self.assertFalse(front.far or rear.far)
            self.assertEqual(front.target, target)
        self.assertEqual(self.views([target], station=26.)[0].camera, "rear")
        self.bends[:] = True
        self.assertFalse(self.views([target]))

    def test_side_camera_can_supply_near_view_when_both_oblique_views_are_far(self):
        for sign, camera in ((1., "left"), (-1., "right")):
            target = (25., sign*14.6)
            shots = self.views([target])
            self.assertEqual({v.camera for v in shots}, {"front", "rear", camera})
            side, = [v for v in shots if v.camera == camera]
            self.assertLess(np.hypot(25.-self.arc[side.index], 14.6-1.09), 15.)
            for v in shots:
                if v.camera in ("front", "rear"):
                    mount = 1.67 if v.camera == "front" else -2.17
                    self.assertGreater(np.hypot(25.-self.arc[v.index]-mount, 14.6), 15.)

    def test_visibility_moves_or_cancels_window_without_losing_target(self):
        target = (23., -21.)
        v, = self.views([target])
        self.assertEqual(v.camera, "right")
        self.assertTrue(v.far)
        self.assertAlmostEqual(self.arc[v.index], 23., delta=.1)
        wall = shapely.box(0., -10., 49., -11.)
        self.assertFalse(self.views([target], obstacles=wall))
        for closer, mask in (([], shapely.box(22., -10., 24., -11.)), ([(23., -10.)], None)):
            visible = self.views([target]+closer, obstacles=mask)
            offset, = [w for w in visible if w.target == target]
            self.assertGreater(abs(self.arc[offset.index]-23.), 1.9)

    def test_independent_views_of_distant_targets_on_large_field(self):
        regions = [dict(type=0, pos_x=26.2, pos_y=0., ori_z=0., length=30., width=6.),
                   dict(type=1, pos_x=26.2, pos_y=26.1, ori_z=0., length=40., width=40.)]
        sample = dict(pose_gnss=dict(pos_x=-.15, pos_y=0., ori_z=0.),
                      main_vehicle=dict(width=2.18, length=4.814))
        path = np.array(plan_loop(regions, sample))
        bends = abs(np.diff(path[:, 2])) > 1e-6
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
        a, b = (24.97, 21.71), (25.15, 31.84)
        windows = select_views(path, arc, bends, (a, b), 1.67, -2.17)
        west = [v for v in windows if v.target == a and v.camera == "left"]
        self.assertEqual(len(west), 2)
        bearings = path[[v.index for v in west], 2]
        self.assertLess(abs(np.cos(bearings[0]-bearings[1])), .7)
        self.assertTrue(any(path[v.index, 0] < 6.2 for v in west))
        self.assertTrue(any(v.target == b and v.camera == "left" and
                            path[v.index, 1] > 46.1 for v in windows))

    def test_prioritise_pending_and_deduplicate_stale_locations(self):
        target = (22., 10.)
        regular, _ = self.views([target])
        urgent, _ = self.views([(21.7, 10.1)], pending=[target])
        self.assertGreater(urgent.score, regular.score)
        first, second = self.views([target], pending=[target],
                                   previous=[dict(target=target, from_m=self.arc[regular.index]-1.)])
        self.assertLess(first.score, second.score)
        retry, _ = self.views([target], pending=[target],
                              previous=[dict(target=target, from_m=self.arc[regular.index]-1., cancelled=True)])
        self.assertEqual(retry, urgent)
        self.assertEqual(self.views([(np.nan, 0.), (25., 38.)]), [])


if __name__ == "__main__":
    unittest.main()
