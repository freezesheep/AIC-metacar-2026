"""远处银车与有号牌的蓝车相邻时，应只保留银车的定位点。"""
import json
import unittest

import cv2
import numpy as np

from .test_zone_vehicles import scene
from zone_data import ROOT
from zone_projection import View
from zone_silver import silver_boxes


class FarSilverTests(unittest.TestCase):
    def test_split_in_both_directions_and_reject_blue(self):
        frame = scene()
        frame[243:250, 100:140] = (73, 18, 3)
        frame[250:256, 100:140] = (179, 162, 159)
        frame[256:261, 100:140] = (92, 47, 30)
        frame[243:261, 142:200] = (205, 48, 9)
        frame[256:261, 142:200] = (73, 18, 3)
        frame[235:245, 160:180] = (8, 180, 222)
        for image, center in ((frame, 120), (cv2.flip(frame, 1), 520)):
            (box,) = silver_boxes(image)
            x, _, w, _ = box
            self.assertLess(abs(x+w/2-center), 10)
        frame[250:256, 100:140] = (205, 48, 9)
        self.assertEqual(silver_boxes(frame), [])

    def test_two_vehicles_and_separate_ground_contacts(self):
        for run in ("20261219_124122_317358", "20261219_125614_211455"):
            root = ROOT/"submissions"/run
            if not root.is_dir():
                self.skipTest("需要两轮场景三入口原图")
            with self.subTest(run=run):
                points = []
                for index in range(27, 32):
                    path = root/"frames"/f"{index:05d}_02.png"
                    boxes = silver_boxes(cv2.imdecode(np.fromfile(path, np.uint8), 1))
                    if index == 27:
                        self.assertEqual(len(boxes), 2)
                    sample = json.loads((root/"samples"/f"{index:05d}.json").read_text(encoding="utf8"))
                    spec = next(c for c in sample["sensor"]["ego_rgb_cams"] if c["id"] == "2")
                    view = View(spec, sample["pose_gnss"])
                    (box,) = [b for b in boxes if b[0] > 480]
                    if box[0]+box[2] >= 640:
                        continue
                    offset, _, _ = view.ground_contact(box)
                    points.append(view.origin[:2]+offset)
                self.assertGreaterEqual(len(points), 3)
                self.assertTrue(all(9 < x < 15 for x, _ in points))
                self.assertGreater(points[0][1]-points[-1][1], 2)
