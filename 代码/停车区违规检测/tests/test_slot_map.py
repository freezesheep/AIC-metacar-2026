"""用世界坐标反向绘制车位线，不依赖训练端或实采目录。"""
import json
import math
import unittest

import cv2
import numpy as np

from detection.violation import Rect
from perception.camera import Camera
from perception.slot_map import SlotMap


def survey(centers=(-3., 0., 3.), *, yaw=0., hidden=None, fixed=False, color=(247, 247, 247)):
    region = dict(id="block", type=0, pos_x=4., pos_y=2., ori_z=yaw, length=13., width=5.4)
    model = SlotMap([region])
    theta = -math.radians(yaw)
    u = np.array([math.cos(theta), math.sin(theta)])
    v = np.array([-u[1], u[0]])
    mid = np.array([region["pos_x"], region["pos_y"]])
    for t, along in enumerate(np.linspace(-5., 5., 21)):
        eye = mid - 5.8*v + (0. if fixed else along)*u
        sensor = dict(id='2', position=dict(x=0, y=0, z=1.9), orientation=dict(ori_z=270),
                      intrinsic_matrix=[160., 0., 320., 0., 160., 240., 0., 0., 1.])
        cam = Camera(sensor, dict(pos_x=eye[0], pos_y=eye[1], ori_z=yaw), (480, 640))
        image = np.full((480, 640, 3), 134, np.uint8)
        for x in centers:
            corners = mid + np.array([(x-1.15, -2.64), (x-1.15, 2.64),
                                      (x+1.15, 2.64), (x+1.15, -2.64)]) @ np.array([u, v])
            pixels = np.rint(cam.project(corners)).astype(np.int32)
            for i in range(4):
                if i != 1 or x != hidden:
                    cv2.line(image, pixels[i], pixels[(i+1) % 4], color, 1)
        model.observe(image, cam, t)
    return model


class SlotMapTest(unittest.TestCase):
    def test_rotated_row_and_gaps(self):
        model = survey(yaw=25.)
        slots = model.slots()
        self.assertEqual(len(slots), 3)
        self.assertTrue(all(Rect.region(s).single for s in slots))
        self.assertAlmostEqual(slots[1]["ori_z"], 115.)
        self.assertAlmostEqual(slots[1]["width"], 2.30, delta=.04)
        self.assertAlmostEqual(slots[1]["length"], 5.28, delta=.06)
        self.assertEqual(model.stats["shared_end"], 0)
        json.dumps(model.stats, allow_nan=False)

    def test_hidden_end_requires_multiple_matching_neighbours(self):
        model = survey(hidden=0.)
        self.assertEqual(len(model.slots()), 3)
        self.assertEqual(model.stats["shared_end"], 1)
        self.assertEqual(len(survey((-3., 0.), hidden=0.).slots()), 1)

    def test_gap_is_never_inferred_from_slot_pitch(self):
        slots = survey((-3., 3.)).slots()
        self.assertEqual(len(slots), 2)

    def test_stationary_or_unrelated_marks(self):
        self.assertFalse(survey(fixed=True).slots())
        for color in [(23, 191, 218), (56, 56, 56), (151, 151, 151)]:
            self.assertFalse(survey(color=color).slots())


if __name__ == "__main__":
    unittest.main()
