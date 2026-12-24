"""远景感知只用于提前观察，不放宽近景停车名单的视觉筛选。"""
import unittest

import cv2
import numpy as np

from .test_zone_vehicles import scene
from zone_data import ROOT, read_json
from zone_projection import View
from zone_silver import distant_boxes, silver_boxes
from zone_tracking import ObstacleTracker


class DistantSilverTests(unittest.TestCase):
    def test_small_side_and_yellow_roof(self):
        image = scene()
        for bad in (None, image.astype(float), image[:, :, 0], image[:24], image):
            self.assertEqual(distant_boxes(bad), [])
        image[243:247, 200:240] = (73, 18, 3)
        image[247:249, 200:240] = (179, 162, 159)
        image[249:255, 200:240] = (92, 47, 30)
        image[243:255, 243:283] = (205, 48, 9)
        self.assertEqual(silver_boxes(image), [])
        self.assertEqual(distant_boxes(image), [(200, 243, 40, 12)])
        self.assertEqual(distant_boxes(cv2.flip(image, 1)), [(400, 243, 40, 12)])
        image[236:241, 207:229] = (8, 180, 222)
        self.assertEqual(distant_boxes(image), [])

    def test_trike_and_numbered_cars_do_not_warn(self):
        for run, files in (("20261219_122907_845764", ("00109_01", "00152_01", "00350_01")),
                           ("20261219_123926_679156", ("00178_00", "00310_01"))):
            folder = ROOT/"submissions"/run/"survey/frames"
            if not folder.is_dir():
                self.skipTest("需要场景二巡检原图")
            for name in files:
                frame = cv2.imdecode(np.fromfile(folder/(name+".png"), np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(distant_boxes(frame), [], name)

    def test_three_replays_see_moving_vehicle_before_the_turn(self):
        for run, first in (("20261219_124122_317358", 74), ("20261219_125614_211455", 104),
                           ("20261219_131321_820656", 110)):
            folder = ROOT/"submissions"/run/"survey"
            if not folder.is_dir():
                self.skipTest("需要三轮场景三巡检原图")
            with self.subTest(run=run):
                tracker = ObstacleTracker()
                for i in range(first, first+5):
                    sample = read_json(folder/"samples"/f"{i:05d}.json")
                    img = next(c for c in sample["images"] if c["id"] == "2")
                    spec = next(c for c in sample["sensor"]["ego_rgb_cams"] if c["id"] == img["id"])
                    view = View(spec, sample["pose_gnss"])
                    frame = cv2.imdecode(np.fromfile(folder/img["file"], np.uint8), cv2.IMREAD_COLOR)
                    rows = []
                    for box in distant_boxes(frame):
                        car = view.locate({"box": box})
                        if car:
                            rows.append(dict(kind="银色车", camera_id=img["id"], clipped=False, box=box,
                                             center_xy=car["xy"], file=img["file"], sha256=img["sha256"]))
                    tracker.update(sample["scene_status"]["used_time"], rows)
                track, = tracker.tracks
                self.assertEqual(track["state"], "moving")
                self.assertLess(track["first_moving_s"], 34.8)
                point = next(p for p in track["points"] if p["state"] == "moving")
                self.assertTrue(-9. < point["velocity"][0] < -4.)
                self.assertLess(abs(point["velocity"][1]), 1.)
                self.assertTrue(-25 < point["xy"][1] < -21)
