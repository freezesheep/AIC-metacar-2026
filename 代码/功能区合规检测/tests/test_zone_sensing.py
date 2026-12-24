"""同步巡检感知的离线回归。检查采样时间、冻结画面和观测过期。"""
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

import zone_sensing
from .test_zone_inventory import spec
from zone_sensing import PatrolVision


def views(pixel=0):
    cameras = {}
    for direction in (0, 90, 180, 270):
        frame = np.full((480, 640, 3), 150, np.uint8)
        if direction == 270:
            frame[-1, 0] = pixel
        cameras[direction] = dict(spec(), id=str(direction)), frame
    return cameras


def silver(x, *, clipped=False) -> dict:
    return dict(kind="银色车", box=(0 if clipped else 10, 240, 96, 65),
                clipped=clipped, center_xy=None if clipped else [x, 1.])


class PatrolVisionTests(unittest.TestCase):
    def setUp(self):
        self.vision = PatrolVision()
        self.pose = dict(pos_x=0., pos_y=0., ori_z=0.)

    def test_repeated_frames_do_not_clear_visible_edge_or_extend_coordinates(self):
        def detect(frame, camera, pose):
            if camera["id"] == "270" and frame[-1, 0, 0] == 0:
                return [silver(1.), silver(2., clipped=True)]
            return []

        v = self.vision
        with patch.object(zone_sensing, zone_sensing.candidates.__name__, side_effect=detect) as calls:
            image = views()
            v.update(1., image, self.pose)
            v.update(1.05, views(1), self.pose)
            self.assertEqual(v.fresh_s, 1.)
            v.update(1.2, image, self.pose)
            self.assertEqual(calls.call_count, 4)
            point, = v.moving
            self.assertEqual(point["state"], "uncertain")
            self.assertIsNone(point["velocity"])
            self.assertTrue(point["predicted"])
            self.assertEqual(point["age_s"], .2)
            v.update(1.5, image, self.pose)
            self.assertEqual((v.changed_s, v.fresh_s), (1., 1.5))
            self.assertEqual(v.moving, [])
            self.assertEqual(v.clipped, {270})
            v.update(1.7, views(2), self.pose)
            self.assertEqual(calls.call_count, 5)
            self.assertEqual(v.changed_s, 1.7)
            self.assertFalse(v.clipped)

    def test_parallel_scans_match_serial_and_skip_unchanged_cameras(self):
        def detect(frame, camera, pose):
            if camera["id"] == "0":
                return [silver(4., clipped=True)]
            if camera["id"] == "270":
                return [silver(4.+int(frame[-1, 0, 0]))]
            return [dict(kind="水马", box=(100, 246, 35, 17), clipped=False, foot_xy=(4., 3.))]

        with (ThreadPoolExecutor(max_workers=4) as workers,
              patch.object(zone_sensing, "_objects", side_effect=detect) as calls):
            parallel = PatrolVision(workers)
            for step, i in enumerate((0, 1, 2, 2, 3)):
                images = views(i)
                for v in (parallel, self.vision):
                    v.update(step*.3, images, self.pose)
                for name in ("fixed", "moving", "clipped", "visible_frames", "changed_s"):
                    self.assertEqual(getattr(parallel, name), getattr(self.vision, name))
            self.assertEqual(calls.call_count, 2*(4+3))

    def test_same_image_two_cars_and_short_prediction(self):
        def detect(frame, camera, pose):
            if camera["id"] != "270":
                return []
            x = 2.*int(frame[-1, 0, 0])
            return [silver(x), silver(x+10.)]

        v = self.vision
        with patch.object(zone_sensing, zone_sensing.candidates.__name__, side_effect=detect):
            for i in range(3):
                v.update(i*.3, views(i), self.pose)
            self.assertEqual([p["state"] for p in v.moving], ["moving", "moving"])
            v.update(.65, views(3), self.pose)
            self.assertTrue(all(p["predicted"] and p["age_s"] == .05 for p in v.moving))
            self.assertAlmostEqual(v.moving[0]["xy"][0], 4.333, places=3)
            v.update(1.31, views(2), self.pose)
            self.assertFalse(v.moving)

    def test_fixed_only_after_independent_samples(self):
        def detect(frame, camera, pose):
            return [dict(kind="锥桶", box=(20, 241, 15, 25), clipped=False, foot_xy=(3., 1.))]

        v = self.vision
        with patch.object(zone_sensing, zone_sensing.candidates.__name__, side_effect=detect):
            for t, pixel in ((0., 0), (.3, 0), (.6, 1)):
                v.update(t, views(pixel), self.pose)
                self.assertFalse(v.fixed)
            v.update(.9, views(2), self.pose)
            point, = v.fixed
            self.assertEqual(point["votes"], 3)
            self.assertEqual(point["xy"], [3., 1.])
            self.assertFalse(v.moving)

    def test_distant_box_provenance_and_near_overlap(self):
        image = views()
        far = (292, 244, 30, 13)
        with patch.object(zone_sensing, zone_sensing.distant_boxes.__name__, return_value=[far]):
            self.vision.update(1., image, self.pose)
            p, = self.vision.moving
            self.assertTrue(p["distant"])
            self.assertIsNone(p["velocity"])
            self.assertLess(p["xy"][1], -14.)
            closer = dict(silver(2.), box=(282, 243, 60, 40))
            with patch.object(zone_sensing, zone_sensing.candidates.__name__, return_value=[closer]):
                v = PatrolVision()
                v.update(1., image, self.pose)
                p, = v.moving
                self.assertFalse(p["distant"])
                self.assertEqual(p["xy"], [2., 1.])
