"""地面记忆的几何、时间和类别约束。"""
import unittest
import numpy as np

from .ground import RoadMemory


def _sample(t, x=0., y=0., yaw=0., scene="A", vehicle=1, digest=None):
    return dict(scene_status=dict(used_time=t, sub_scene_name=scene),
                main_vehicle=dict(id=vehicle), pose_gnss=dict(pos_x=x, pos_y=y, ori_z=yaw),
                images=[] if digest is None else [dict(id="0", sha256=digest)])


class RoadTests(unittest.TestCase):
    def setUp(self):
        self.memory = RoadMemory()
        self.grid = np.zeros((200, 200), np.uint8)

    def test_ground_classes(self):
        self.grid[70, :8] = np.arange(8)
        out = self.memory.update(_sample(0.), self.grid)
        self.assertEqual(out["paint"].dtype, np.float32)
        for key in ("known", "forbidden"):
            self.assertEqual(out[key].dtype, bool)
        np.testing.assert_array_equal(np.flatnonzero(out["known"][70]), [1, 2, 3, 6])
        np.testing.assert_array_equal(np.flatnonzero(out["forbidden"][70]), [7])
        np.testing.assert_array_equal(np.flatnonzero(out["paint"][70]), [2, 3])
        self.assertLess(out["paint"].max(), 1.)

    def test_transform_and_fade(self):
        self.grid[70, 110] = 3  # 世界坐标 (6, -2)
        self.grid[60, 100] = 7  # 世界坐标 (8, 0)
        self.memory.update(_sample(0.), self.grid)
        self.grid.fill(0)
        out = self.memory.update(_sample(.25, x=1., y=.4), self.grid)
        self.assertTrue(out["known"][75, 112])
        self.assertTrue(out["forbidden"][65, 102])
        self.assertLess(out["paint"][75, 112], .55)
        out = self.memory.update(_sample(1., x=1., y=.4, yaw=90.), self.grid)
        self.assertTrue(out["known"][88, 75])
        self.assertTrue(out["forbidden"][98, 65])
        self.assertEqual(out["known"].sum(), 1)
        out = self.memory.update(_sample(1.21, x=1., y=.4, yaw=90.), self.grid)
        self.assertFalse(any(v.any() for v in out.values()))

    def test_occlusion_newer_surface_wins(self):
        self.grid[80, 90] = 2
        self.memory.update(_sample(0.), self.grid)
        self.grid[80, 90] = 4
        out = self.memory.update(_sample(.3), self.grid)
        self.assertGreater(out["paint"][80, 90], 0.)
        self.grid[80, 90] = 1
        self.memory.update(_sample(.6), self.grid)
        self.grid[80, 90] = 0
        out = self.memory.update(_sample(.9), self.grid)
        self.assertEqual(out["paint"][80, 90], 0.)
        self.assertTrue(out["known"][80, 90])

    def test_duplicate_time_and_images(self):
        self.grid[40:50] = 1
        self.memory.update(_sample(0., digest="a"), self.grid)
        self.grid[50:60] = 3
        same = self.memory.update(_sample(0., digest="b"), self.grid)
        self.assertFalse(same["paint"].any())
        for t in (.4, .8, 1.3):
            old = self.memory.update(_sample(t, digest="a"), self.grid)
        self.assertFalse(old["known"].any())
        new = self.memory.update(_sample(1.4, digest="b"), self.grid)
        self.assertEqual(new["known"].sum(), 4000)

    def test_no_wrap_or_angular_discontinuity(self):
        self.grid[-1, 100] = 7
        self.grid[95, 100] = 1
        self.memory.update(_sample(0., yaw=359.9), self.grid)
        self.grid.fill(0)
        out = self.memory.update(_sample(.1, x=.4, yaw=.1), self.grid)
        self.assertFalse(out["forbidden"].any())
        self.assertTrue(out["known"][97, 100])

    def test_frozen_image_after_long_gap(self):
        self.grid.fill(1)
        self.memory.update(_sample(0., digest="same"), self.grid)
        frozen = self.memory.update(_sample(3., digest="same"), self.grid)
        self.assertFalse(frozen["known"].any())
        changed = self.memory.update(_sample(3.2, digest="fresh"), self.grid)
        self.assertTrue(changed["known"].all())

    def test_discontinuities_clear_memory(self):
        for change in (_sample(.2), _sample(.7, scene="B"), _sample(.6, vehicle=2),
                       _sample(.6, x=5.), _sample(.6, yaw=100.)):
            with self.subTest(change=change):
                memory = RoadMemory()
                memory.update(_sample(.5), np.ones_like(self.grid))
                self.assertFalse(memory.update(change, self.grid)["known"].any())

    def test_high_rate_no_subpixel_drift(self):
        self.grid[70, 100] = 2
        self.memory.update(_sample(0.), self.grid)
        self.grid.fill(0)
        self.grid[100,100] = 6
        for i in range(1, 61):
            out = self.memory.update(_sample(i/60, x=i*.02), self.grid)
        self.assertTrue(out["known"][76, 100])
        self.assertEqual(np.count_nonzero(out["paint"]), 1)
        self.assertLessEqual(len(self.memory.history), 9)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            self.memory.update(_sample(1.), self.grid[:20])
        with self.assertRaises(ValueError):
            self.memory.update(_sample(1., yaw=float("nan")), self.grid)
        with self.assertRaises(ValueError):
            RoadMemory(ttl_s=0.)


if __name__ == "__main__":
    unittest.main()
