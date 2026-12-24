"""用可复算的相机姿态检查粗定位，不依赖训练端采样目录。"""
import unittest

import cv2
import numpy as np

from perception.camera import Camera
from perception.vehicle import find_cars


def lens(yaw=0):
    params = dict(id="0", position=dict(x=0, y=0, z=1.875), orientation=dict(ori_z=yaw),
                  intrinsic_matrix=[128., 0., 320., 0., 128., 240., 0., 0., 1.])
    return Camera(params, dict(pos_x=2., pos_y=4., ori_z=0), (480, 640))


class VehicleTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((480, 640, 3), 170, np.uint8)

    def test_body_ground_point_and_view_direction(self):
        self.image[245:265, 295:346] = (20, 25, 80)
        # 车底比主点低 24 像素，对应前方 10 m；侧视移入约半车宽。
        for yaw, expected in [(0, [12.925, 4]), (270, [2, 14.925]), (90, [2, -6.925])]:
            car, = find_cars(self.image, lens(yaw))
            np.testing.assert_allclose(car["center"], expected)
            self.assertAlmostEqual(car["distance"], 10.925)
            self.assertEqual(car["box"], [295, 245, 51, 20])
            self.assertFalse(car["coarse"])
            self.assertGreater(car["score"], 0.35)

    def test_distant_and_wide_silhouettes_are_hints(self):
        self.image[243:251, 300:321] = 50
        self.image[250:275, 365:495] = 40
        cars = find_cars(self.image, lens())
        self.assertEqual(len(cars), 2)
        self.assertTrue(all(c["coarse"] and 0 < c["score"] <= 0.35 for c in cars))

    def test_markings_sky_and_surface_defects(self):
        self.image[:240] = 40
        cv2.line(self.image, (70, 280), (520, 350), (10, 228, 248), thickness=11)
        cv2.line(self.image, (70, 350), (520, 280), (255, 255, 255), thickness=11)
        self.image[326:348, 110:138] = 45
        self.image[414:, 240:390] = 45
        self.assertEqual(find_cars(self.image, lens()), [])

    def test_missing_image_is_not_an_empty_area(self):
        for invalid in (None, self.image[:240], self.image[:, :, 0]):
            with self.assertRaises(ValueError):
                find_cars(invalid, lens())
