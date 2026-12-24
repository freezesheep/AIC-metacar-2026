"""多帧关联和缺测恢复的确定性检查。"""
import math
import unittest
import numpy as np

from .geometry import Observation
from .tracking import Tracker, _assign


def car(x, y=0., *, camera="0", score=.9, sigma=.30, partial=False):
    return Observation(np.array([x,y], float), "vehicle", score,
                       1.35 if partial else sigma, {camera}, partial)


class AssociationTests(unittest.TestCase):
    def test_global_assignment_beats_greedy_and_allows_unmatched(self):
        # 贪心给首行第一列会使另一行失去可用的候选。
        costs = [[-3., -2.5], [-2., math.inf], [math.inf, .1]]
        self.assertEqual(sorted(_assign(costs)), [(0, 1), (1, 0)])
        self.assertEqual(_assign([[math.inf], [.01]]), [])
        self.assertEqual(_assign([]), [])

    def test_weak_clutter_requires_repeated_support(self):
        tracker = Tracker()
        for i in range(8):
            row = tracker.update([car(8., score=.37, sigma=.72)], i*.2)[0]
            if i < 2:
                self.assertFalse(row["confirmed"])
        self.assertTrue(row["confirmed"])
        self.assertEqual(row["motion"], "stationary")

    def test_short_occlusion_and_camera_switch(self):
        tracker = Tracker()
        for i in range(12):
            before = tracker.update([car(2*i*.2)], i*.2)[0]
        missing = tracker.update([], 2.6)[0]
        self.assertGreater(missing["sigma_m"], before["sigma_m"])
        after = tracker.update([car(6., camera="2")], 3.)[0]
        self.assertEqual(after["id"], before["id"])
        self.assertEqual(after["cameras"], ["2"])
        self.assertAlmostEqual(after["xy_m"][0], 6., delta=.1)

    def test_truncated_cannot_renew_identity_forever(self):
        tr = Tracker()
        tr.update([car(3.)], 0.)
        initial = tr.update([car(3.)], .2)[0]
        self.assertTrue(initial["confirmed"])
        for now in (.4, .8, 1.2, 1.6):
            record = tr.update([car(3., partial=True)], now)[0]
        self.assertFalse(record["confirmed"])
        self.assertNotEqual(record["id"], initial["id"])
        self.assertEqual(record["full_hits"], 0)

    def test_full_box_not_displaced_by_truncation(self):
        tr = Tracker()
        for i in range(8):
            tr.update([car(5.)], .2*i)
        result = tr.update([car(5.,partial=True), car(5.62)], 1.6)
        self.assertEqual(result[0]["full_hits"], 9)
        self.assertFalse(result[0]["partial"])

    def test_irregular_sparse_sampling_can_confirm_motion(self):
        tr = Tracker()
        for t in (0., .5, 1.1, 1.65, 2.21, 2.72):
            result = tr.update([car(3.*t)], t)[0]
        self.assertEqual(result["motion"], "moving")


if __name__ == "__main__":
    unittest.main()
