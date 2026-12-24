"""合成车身左右切线，验证几何判定和降级，不读取比赛录像。"""

import math
import unittest

import numpy as np

from detection.footprint import estimate
from detection.violation import Rect


def car(x=0., y=0., angle=0.):
    rect = Rect(x, y, 4.4, 1.8, angle)
    xy = np.array(rect.shape().exterior.coords)
    views = []
    for i, theta in enumerate(np.arange(0, 360, 15)):
        az = math.radians(theta)
        origin = [x-9*math.cos(az), y-9*math.sin(az), 1.9]
        delta = xy-origin[:2]
        bearings = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
        views.append(dict(origin=origin, bearing_edges=[bearings.max(), bearings.min()],
                          file=f"frame{i}"))
    return dict(center=[x+.1, y-.08], silhouettes=views)


def region(x=0, y=0, angle=0, kind=0):
    return dict(pos_x=x, pos_y=y, ori_z=angle, length=6., width=2.6, type=kind)


class FootprintTests(unittest.TestCase):
    def test_rotated_with_bad_view(self):
        target = car(-7, 14, math.radians(32))
        target["silhouettes"][0]["bearing_edges"] = [-.65, .65]
        target["silhouettes"].append(dict(target["silhouettes"][1], truncated=True, file="bad"))
        result = estimate(target, [], [region(-7, 14, -32)])
        self.assertEqual(result["status"], "normal")
        self.assertEqual(result["fit_views"], 24)
        self.assertEqual(len(result["polygon"]), 4)
        np.testing.assert_allclose(result["body_center"], [-7, 14], atol=.04)
        self.assertAlmostEqual(result["length_m"], 4.4, delta=.1)
        self.assertAlmostEqual(result["width_m"], 1.8, delta=.1)
        self.assertAlmostEqual(result["heading_deg"], 32., delta=1.)

    def test_restricted_crossing_and_boundary(self):
        self.assertEqual(estimate(car(), [region(kind=1)], [])["reasons"], ["占用禁停区"])
        across = estimate(car(), [region(y=-1.3), region(y=1.3)], [])
        self.assertIn("跨车位停车", across["reasons"])
        outside = estimate(car(y=.8), [region()], [])
        self.assertEqual(outside["status"], "violation")
        self.assertLess(outside["clearance_m"], 0)
        self.assertEqual(estimate(car(y=.35), [region()], [])["status"], "uncertain")

    def test_inadequate_views(self):
        target = car()
        target["silhouettes"] = target["silhouettes"][:1]*10
        for obj in [target, dict(center=[0., 0.], views=[{}])]:
            result = estimate(obj, [region()], [])
            self.assertEqual(result["status"], "uncertain")
            self.assertEqual(result["footprint_source"], "prior")
            self.assertEqual(estimate(obj, [region(kind=1)], [])["status"], "violation")
        with self.assertRaises(ValueError):
            estimate(dict(center=[float("nan"), 0]), [], [])

