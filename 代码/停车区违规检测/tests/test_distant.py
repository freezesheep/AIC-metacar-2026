"""合成不同方位的车身投影。近景与远景相互独立，测试不读取比赛文件。"""
import math
from unittest import TestCase

import numpy as np

from detection.footprint import estimate
from detection.positions import PositionMap
from detection.violation import Rect
from test_positions import camera, scene


def series(n=48, *, color=(15, 25, 130), drift=0., sweep=360., repeat=False, interval=.45,
           center=(4., -2.), zone=1, shift=0.):
    region = dict(id=7, pos_x=center[0]+shift, pos_y=center[1], length=28., width=25.,
                  ori_z=0., type=zone)
    positions = PositionMap([region])
    for k in range(n):
        yaw = sweep*k/n
        u = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
        xy = np.asarray(center) + drift*(k/(n-1)-.5)*np.array([1., .5])
        car = Rect(*xy, 4.3, 1.85, .42)
        cam = camera(*(np.array(center) - u*23.), -yaw)
        uv = cam.project(np.array(car.shape().exterior.coords))
        x1, x2 = round(min(uv[:, 0])), round(max(uv[:, 0]))
        y = round(max(uv[:, 1]))
        image = scene()
        image[242:y+1, x1:x2+1] = color
        positions.observe(image, cam, f"{k%3 if repeat else k}.png", k*interval)
    return positions


class DistantTest(TestCase):
    def test_evidence_is_separate_from_guidance(self):
        for xy, color in [((4., -2.), (15, 25, 130)), ((-13., 9.), (20, 110, 20))]:
            positions = series(center=xy, color=color)
            self.assertEqual(len(positions.guidance()), 1)
            self.assertFalse(positions.reviewable)
            car, = positions.vehicles()
            np.testing.assert_allclose(car["center"], xy, atol=.1)
            self.assertEqual(positions.stats["near"], 0)
            self.assertEqual(positions.stats["distant_confirmed"], 1)
            self.assertEqual(car["distant_outline"]["views"], 48)
            self.assertFalse(positions.reviewable)
            footprint = estimate(car, [positions.zones[0][0]], [])
            self.assertEqual(footprint["status"], "violation")
            self.assertEqual(footprint["footprint_source"], "silhouettes")
            self.assertEqual(positions.vehicles(), [car])

    def test_ambiguous_geometry_and_reused_frames_do_not_count(self):
        for options in [dict(repeat=True), dict(sweep=3.), dict(interval=.05), dict(n=16),
                        dict(drift=1.5), dict(drift=4.), dict(zone=0), dict(shift=13.)]:
            with self.subTest(**options):
                self.assertEqual(series(**options).vehicles(), [])

    def test_silver_or_orange_is_not_distant_evidence(self):
        for color in [(70, 70, 70), (5, 50, 150)]:
            positions = series(color=color)
            self.assertGreater(positions.stats["far"], 24)
            self.assertEqual(positions.vehicles(), [])

    def test_silver_body_and_windows_never_confirm_stationary_nearby(self):
        region = dict(id=9, pos_x=10, pos_y=0, length=16, width=16, ori_z=0., type=1)
        positions = PositionMap([region])
        image = scene()
        image[245:265, 295:345] = (75, 43, 15)
        image[253:261, 298:342] = (160, 157, 155)
        for k in range(20):
            positions.observe(image, camera(0, 0), f"silver{k}.png", .25*k)
        self.assertGreater(positions.stats["near"], 10)
        self.assertEqual(positions.vehicles(), [])
        positions.guidance()
        self.assertFalse(positions.reviewable)

    def test_later_near_frame_sequence_supersedes_far_evidence(self):
        positions = series()
        self.assertEqual(len(positions.vehicles()), 1)
        for k in range(12):
            positions.observe(scene((295, 245, 50, 20)), camera(-6., -2.), f"near{k}.png", 25+k*.2)
        car, = positions.vehicles()
        self.assertNotIn("distant_outline", car)
        self.assertEqual(positions.stats["distant_confirmed"], 0)
        self.assertEqual(len(positions.guidance()), 1)
        self.assertTrue(positions.reviewable)
