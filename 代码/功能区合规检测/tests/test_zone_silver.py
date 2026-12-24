"""银色车单帧外观候选的合成测试及本机场景三回归。"""
import unittest

import cv2
import numpy as np

from .test_zone_vehicles import scene, sedan
from zone_data import ROOT, read_json
from zone_inventory import project_cars
from zone_silver import silver_boxes
from zone_tracking import ObstacleTracker

FRAMES = ROOT/"submissions/20261219_124122_317358/survey/frames"
OVERLAP = ROOT/"submissions/20261219_155650_365467"


class SilverTests(unittest.TestCase):
    @unittest.skipUnless((OVERLAP/"tracks.json").is_file(), "需要银车经过背光水马的实采记录")
    def test_passing_car_above_shaded_water_follows_silver_motion(self):
        tracker = ObstacleTracker()
        tracker.tracks = read_json(OVERLAP/"tracks.json")["tracks"]
        fixed = read_json(OVERLAP/"route.json")["fixed"]
        rows = []
        for i in (176, 177, 179, 181, 183):
            sample = read_json(OVERLAP/f"survey/samples/{i:05}.json")
            file = f"frames/{i:05}_03.png"
            image = cv2.imdecode(np.fromfile(OVERLAP/"survey"/file, np.uint8), 1)
            spec = next(c for c in sample["sensor"]["ego_rgb_cams"] if c["id"] == "3")
            cars = project_cars(image, spec, sample["pose_gnss"], fixed)
            car, = [c for c in cars if 285 < c["box"][0] < 440]
            self.assertTrue(24 < car["xy"][0] < 27, car)
            rows.append(dict(car, file=file, camera_id="3", time_s=sample["scene_status"]["used_time"]))
        self.assertEqual(tracker.moving_fragments([rows]), {(r["file"], r["box"]) for r in rows})

    def test_invalid_empty_and_numbered_car(self):
        frame = scene()
        sedan(frame)
        for image in (None, frame[:, :, 0], frame.astype(float), frame[:0], scene(), frame):
            self.assertEqual(silver_boxes(image), [])

    def test_separate_cars_and_color_rejection(self):
        frame = scene()
        for x in (30, 520):
            frame[247:260, x+15:x+76] = (73, 18, 3)
            frame[260:269, x+5:x+85] = (179, 162, 159)
            frame[269:287, x:x+90] = (92, 47, 30)
        sedan(frame)
        before = frame.copy()
        self.assertCountEqual([b[0] for b in silver_boxes(frame)], [30, 520])
        np.testing.assert_array_equal(before, frame)
        frame[245:255, 30:108] = (7, 183, 224)    # 黄色顶棚
        frame[259:276, 520:596] = (198, 51, 3)   # 饱和蓝漆
        self.assertEqual(silver_boxes(frame), [])

    @unittest.skipUnless(FRAMES.is_dir(), "需要场景三的巡检原图")
    def test_crossing_and_side_approach(self):
        def read(name):
            return cv2.imdecode(np.fromfile(FRAMES/(name+".png"), np.uint8), cv2.IMREAD_COLOR)

        for name, point in (("00048_01", (495, 266)), ("00053_03", (270, 258)),
                            ("00093_03", (575, 291)), ("00098_02", (355, 292))):
            x, y, w, h = silver_boxes(read(name))[0]
            self.assertTrue(x <= point[0] < x+w and y <= point[1] < y+h, name)
        for i in range(85, 94):
            name = f"{i:05d}_02"
            self.assertEqual(len(silver_boxes(read(name))), 1, name)
        for name in ("00019_00", "00023_00", "00030_01", "00086_01"):
            self.assertEqual(silver_boxes(read(name)), [], name)
