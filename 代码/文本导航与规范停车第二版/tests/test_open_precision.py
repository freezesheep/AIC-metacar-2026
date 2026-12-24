"""园区短车位的停车精度、制动预判和地面复核。"""

import math
import unittest
from types import SimpleNamespace

import numpy as np
from shapely import box

import config
from control.parking import ParkingEntry
from control.speed import DriveLimits
from navigation.parking import Bay
from perception.parking_vision import bay_ground, near_ground
from tests.test_obstacle_map import CAMERA


class OpenPrecisionTests(unittest.TestCase):
    def setUp(self):
        self.bay = Bay("-1", 0, 0, 0, 5.2, 2.8, box(-2.6, -1.4, 2.6, 1.4))
        site = SimpleNamespace(length=4.814, width=2.18)
        self.entry = ParkingEntry(SimpleNamespace(site=site, bay=self.bay, layout="open"))
        self.limits = DriveLimits(30, 5)
        self.image = np.full((480, 640, 3), (222, 211, 194), dtype=np.uint8)

    def test_review_concrete_asphalt_and_obstruction(self):
        pose = (-8, 0, 0)
        for bgr in ((222, 211, 194), (47, 43, 39)):
            with self.subTest(color=bgr):
                self.image[:] = bgr
                self.assertTrue(bay_ground(self.image, CAMERA, pose, self.bay, open_campus=True)["clear"])
                self.assertTrue(near_ground(self.image, CAMERA, pose, self.bay, 2.18, open_campus=True))
        for bgr in ((0, 0, 0), (255, 255, 255), (0, 65, 230)):
            with self.subTest(obstruction=bgr):
                self.image[251:367, 300:340] = bgr
                check = bay_ground(self.image, CAMERA, pose, self.bay, open_campus=True)
                self.assertFalse(check["clear"])
                self.assertFalse(near_ground(self.image, CAMERA, pose, self.bay, 2.18, open_campus=True))

    def test_confirmation_required_before_blind_zone(self):
        near = (self.image, CAMERA, (0, 0, 0), self.bay, 2.18)
        self.assertFalse(near_ground(*near, open_campus=True))
        for i in range(config.PARK_CLEAR_FRAMES):
            self.assertFalse(self.entry.confirmed)
            self.entry.review(i * 0.2, self.image, CAMERA, (-8, 0, 0), 8)
        self.assertTrue(self.entry.confirmed)
        self.assertTrue(near_ground(*near, open_campus=True, confirmed=self.entry.confirmed))

    def test_braking_depends_on_speed_deceleration_and_corner_clearance(self):
        self.entry.confirmed = True
        self.entry.review(0, self.image, CAMERA, (-0.12, 0, 0), 0.12)
        self.assertFalse(self.entry.stop_now(0.3, self.limits))
        self.assertTrue(self.entry.stop_now(0.5, self.limits))
        self.assertTrue(self.entry.stop_now(0.3, DriveLimits(30, 0.8)))
        normal, _ = self.entry.targets(0.12, self.limits)
        self.entry.review(0.2, self.image, CAMERA, (-0.12, 0, math.radians(1.8)), 0.12)
        angled, _ = self.entry.targets(0.12, self.limits)
        self.assertLess(angled, normal)

    def test_centering_and_footprint_are_independent(self):
        self.entry.confirmed = True
        for pose in ((-0.13, 0, 0), (0, 0.14, 0), (0, 0, math.radians(2.5))):
            with self.subTest(pose=pose):
                self.entry.review(0, self.image, CAMERA, pose, 0.1)
                self.assertTrue(self.entry.errors["inside"])
                self.assertFalse(self.entry.ready_to_park())
        self.entry.review(1, self.image, CAMERA, (-0.04, 0.03, math.radians(-1)), 0.04)
        self.assertTrue(self.entry.ready_to_park())
        self.entry.course.site.length = 5.2
        self.entry.review(2, self.image, CAMERA, (0, 0, 0), 0)
        self.assertTrue(self.entry.errors["precision_ok"])
        self.assertFalse(self.entry.ready_to_park())

    def test_only_one_forward_adjustment_while_aligned(self):
        self.entry.confirmed = True
        for pose in ((0.12, 0, 0), (-0.13, 0.18, 0), (-0.13, 0, math.radians(3))):
            self.entry.review(0, self.image, CAMERA, pose, 0.13)
            self.assertFalse(self.entry.can_trim_forward())
        self.entry.review(0.2, self.image, CAMERA, (-0.13, 0, 0), 0.13)
        self.assertTrue(self.entry.can_trim_forward())
        self.entry.trimmed = True
        self.assertFalse(self.entry.can_trim_forward())
        self.assertLessEqual(self.entry.targets(0.13, self.limits)[0], 0.2)
