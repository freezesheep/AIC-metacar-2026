"""合成前视落地点，不启动仿真或 OCR。"""

import math
import unittest
from dataclasses import replace

from shapely import Point

from navigation.obstacle_map import ObstacleMap
from perception.obstacle_vision import Detection


CAMERA = {
    "position": {"x": 1.67, "y": 0, "z": 1.91},
    "orientation": {"ori_x": 0, "ori_y": 0, "ori_z": 0},
    "intrinsic_matrix": [123.168, 0, 320, 0, 123.168, 240, 0, 0, 1],
    "image_width": 640,
    "image_height": 480,
    "frame_shape": [480, 640, 3],
}


def hit(forward, right=0.0, sigma=0.2, kind="cone", confidence=0.9):
    return Detection(kind, forward, right, 0.25, sigma, confidence, (310, 247, 8, 14))


class ObstacleMapTests(unittest.TestCase):
    def setUp(self):
        self.map = ObstacleMap()

    def tick(self, t, *detections, pose=(0.0, 0.0, 0.0)):
        return self.map.update(t, pose, detections, CAMERA)

    def test_timestamps_duplicate_boxes_and_reset(self):
        one, = self.tick(0, hit(10), hit(10.03))
        self.assertFalse(one.confirmed)
        self.assertEqual(self.tick(0, hit(10))[0].hits, 1)
        both = self.tick(0.1, hit(10), hit(10.1, right=0.9))
        self.assertEqual([tr.hits for tr in both], [2, 1])
        self.assertEqual([tr.confirmed for tr in both], [True, False])
        self.assertEqual(one.hits, 1)
        self.assertEqual(self.tick(0), [])

    def test_two_small_dark_fragments_stay_pending_until_more_evidence(self):
        small = replace(hit(15., confidence=.63), box=(301, 253, 2, 4), tiny_cone=True)
        self.tick(0., small)
        self.assertFalse(self.tick(.2, small)[0].confirmed)
        self.assertFalse(self.tick(.2, small)[0].confirmed)
        self.assertTrue(self.tick(.4, small)[0].confirmed)
        self.map.reset()
        self.tick(0., small)
        self.assertTrue(self.tick(.2, hit(15.))[0].confirmed)

    def test_weak_vehicle_is_one_candidate_until_three_capture_times(self):
        car = hit(7., kind="parked_car", confidence=.24)
        self.assertFalse(self.tick(0., car))
        weak = replace(car, weak_vehicle=True)
        self.assertFalse(self.tick(.1, weak, weak)[0].confirmed)
        self.assertFalse(self.tick(.2, weak)[0].confirmed)
        self.assertTrue(self.tick(.3, weak)[0].confirmed)

    def test_temporal_and_multiview_refinement(self):
        # 初次估计位置偏远。车辆沿 Y 正向接近时，右手方向为 X 正向。
        first, = self.tick(0, hit(16, 2, 1.6), pose=(3, -1, math.pi / 2))
        self.assertAlmostEqual(first.x, 5)
        self.assertAlmostEqual(first.y, 15)
        left, bottom, right, top = first.shape.bounds
        self.assertGreater(top - bottom, 3 * (right - left))
        second, = self.tick(0.1, hit(14.8, 2, 0.8), pose=(3, 0, math.pi / 2))
        last, = self.tick(0.2, hit(10, 2, 0.25), pose=(3, 4, math.pi / 2))
        self.assertEqual(first.id, last.id)
        self.assertTrue(last.confirmed)
        self.assertLess(last.sigma, second.sigma)
        self.assertLess(second.sigma, first.sigma)
        self.assertAlmostEqual(last.y, 14, delta=0.20)
        self.assertTrue(last.shape.covers(Point(5, 14)))
        self.assertLess(last.shape.area, first.shape.area)

    def test_turning_vehicle_keeps_same_world_point(self):
        before, = self.tick(0, hit(8, -8))
        after, = self.tick(0.1, hit(8, 4), pose=(4, 0, math.pi / 2))
        self.assertEqual(after.id, before.id)
        self.assertAlmostEqual(after.x, 8)
        self.assertAlmostEqual(after.y, 8)
        self.assertFalse(after.moving)

    def test_same_view_has_uncertainty_floor_and_misses_do_not_refine(self):
        first, = self.tick(0, hit(15, sigma=1.4))
        for i in range(1, 80):
            latest, = self.tick(i / 15, hit(15, sigma=1.4))
        self.assertGreater(latest.sigma, 0.35 * first.sigma)
        missed, = self.tick(5.6)
        self.assertGreaterEqual(missed.sigma, latest.sigma)
        self.assertEqual(missed.hits, latest.hits)

    def test_bad_measurements_and_outlier_do_not_move_confirmed_cones(self):
        self.assertEqual(self.tick(0, hit(math.nan), hit(10, sigma=-1), hit(5, confidence=0.1)), [])
        self.tick(0.1, hit(9, -0.45), hit(9, 0.45))
        a, b = self.tick(0.2, hit(9, 0.46), hit(9, -0.46))
        self.assertTrue(a.confirmed and b.confirmed)
        self.assertGreater(a.y, b.y)
        a, b, noise = self.tick(0.3, hit(9, 2.0))
        self.assertFalse(noise.confirmed)
        self.assertEqual((a.hits, b.hits), (2, 2))
        self.assertEqual(len(self.tick(0.8)), 2)
        self.assertEqual(self.tick(1.2, hit(9, -0.45))[0].hits, 3)

    def test_occlusion_then_persistent_visible_misses(self):
        self.tick(0, hit(10))
        known, = self.tick(0.1, hit(10))
        for i in range(2, 15):
            tracks = self.tick(i / 10, hit(6, kind="object"))
            self.assertIn(known.id, [tr.id for tr in tracks])
        self.assertEqual(len(self.tick(1.5)), 2)
        for i in range(16, 25):
            tracks = self.tick(i / 10)
        self.assertEqual(tracks, [])

    def test_stopping_in_hood_blind_spot_does_not_erase_cone(self):
        self.tick(0, hit(6))
        self.tick(0.1, hit(6))
        for t in (0.2, 0.8, 1.2, 10, 20):
            item, = self.tick(t, pose=(3, 0, 0))
            self.assertTrue(item.confirmed)
            self.assertAlmostEqual(item.x, 6)
        self.assertEqual(self.tick(22, pose=(11, 0, 0)), [])

    def test_unconfirmed_close_object_cannot_time_out_in_blind_spot(self):
        self.tick(0, hit(4.2))
        for t in (0.15, 0.6, 1.2, 4.0):
            item, = self.tick(t, pose=(1.2, 0, 0))
            self.assertFalse(item.confirmed)
        for t in (4.1, 4.3, 4.6):
            items = self.tick(t, pose=(0, 0, 0))
        self.assertEqual(items, [])

    def test_isolated_near_vehicle_votes_do_not_confirm_across_a_long_gap(self):
        car = hit(2.66, kind="parked_car")
        first, = self.tick(50.45, car)
        blind, = self.tick(51.33)
        self.assertEqual(blind.id, first.id)
        isolated, = self.tick(52.89, car)
        self.assertFalse(isolated.confirmed)
        self.assertEqual(isolated.hits, 1)
        self.assertTrue(self.tick(53.43, car)[0].confirmed)
        self.assertTrue(self.tick(55., car)[0].confirmed)

    def test_motion_compensated_for_ego_and_swept_for_crossing_object(self):
        for i in range(12):
            t = i / 10
            parked, crossing = self.tick(
                t, hit(10 - t, -3, 0.12, "object"), hit(7 - t, 1 - 1.6 * t, 0.12, "object"),
                pose=(t, 0, 0),
            )
            if i == 1:
                self.assertFalse(parked.confirmed)
        self.assertTrue(parked.confirmed and crossing.confirmed)
        self.assertFalse(parked.moving)
        self.assertTrue(crossing.moving)
        self.assertGreater(crossing.vy, 1.0)
        self.assertTrue(crossing.shape.covers(Point(7, crossing.y + 1.5)))
        _, missing = self.tick(1.5, pose=(1.5, 0, 0))
        self.assertGreater(missing.y, crossing.y)
        self.assertTrue(missing.shape.covers(Point(crossing.x, crossing.y)))
