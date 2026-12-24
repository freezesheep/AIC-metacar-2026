"""锥桶、水马外观和实采回归。只读本地原图。"""
import unittest

import cv2
import numpy as np

from .test_zone_vehicles import scene, sedan
from zone_barriers import barrier_boxes
from zone_data import ROOT, read_json
from zone_inventory import project_cars
from zone_tracking import candidates
from zone_vehicles import detect_vehicles

THIRD = ROOT / "submissions/20261219_124122_317358/survey/frames"
STOP = ROOT / "submissions/20261219_140301_117955/survey"
PASS = ROOT / "submissions/20261219_152924_856184/survey"


class BarrierTests(unittest.TestCase):
    def test_mixed_scene_requires_cone_band(self):
        image = scene()
        image[290:300, 173:179] = (0, 142, 244)
        image[300:306, 171:181] = (234, 235, 237)
        image[306:321, 169:183] = (0, 145, 241)
        image[274:296, 283:336] = (13, 32, 248)
        barrier = ("水马", (283, 274, 53, 22))
        self.assertCountEqual(barrier_boxes(image), [barrier, ("锥桶", (169, 290, 14, 31))])
        image[300:306, 171:181] = (36, 35, 36)
        self.assertEqual(barrier_boxes(image), [barrier])

    def test_empty_input_and_red_sedan(self):
        image = scene()
        sedan(image, paint=(17, 24, 180))
        for item in (None, image[:, :, 0], image.astype(float), scene(), image):
            self.assertEqual(barrier_boxes(item), [])

    def test_red_car_in_front_of_confirmed_barrier(self):
        frame = scene()
        sedan(frame, paint=(17, 24, 222))
        # 收窄车身，让车漆尺寸和已知位置都符合水马条件，仍须保留底下的车轮。
        frame = cv2.resize(frame, (400, 480))
        expected = detect_vehicles(frame)
        self.assertEqual(expected[0]["color"], "红色")
        self.assertEqual(detect_vehicles(frame, [(195, 309)]), expected)

    @unittest.skipUnless(STOP.is_dir(), "需要场景三水马误停原图")
    def test_water_and_sedan_do_not_share_a_ground_contact(self):
        # 首次粘连前已定位到的水马。167、265 帧两次遮挡，单帧检测没有检出水马。
        water = [dict(kind="水马", xy=(-12.44, 2.56))]

        def near_water(car):
            x, y = car["xy"]
            return -15 < x < -11 and 0 < y < 5

        for i in (165, 167, 260, 262, 265):
            with self.subTest(frame=i):
                sample = read_json(STOP/f"samples/{i:05}.json")
                frame = cv2.imdecode(np.fromfile(STOP/f"frames/{i:05}_00.png", np.uint8), 1)
                spec = next(c for c in sample["sensor"]["ego_rgb_cams"] if c["id"] == "0")
                args = frame, spec, sample["pose_gnss"]
                before = frame.copy()
                self.assertTrue(any(near_water(c) for c in project_cars(*args)))
                cars = list(project_cars(*args, water))
                self.assertFalse(any(near_water(c) for c in cars))
                self.assertTrue(any(c["color"] == "红色" and c["xy"][0] < -17
                                    and c["xy"][1] > 11 for c in cars))
                np.testing.assert_array_equal(before, frame)

    @unittest.skipUnless(PASS.is_dir(), "需要后视相机中的远处水马和过路银车原图")
    def test_small_water_barrier_cannot_supply_the_bottom_of_a_passing_car(self):
        fixed = [o for o in read_json(PASS.parent/"route.json")["fixed"] if o["kind"] == "水马"]
        for index in (298, 300, 302, 304, 306):
            with self.subTest(index=index):
                sample = read_json(PASS/f"samples/{index:05}.json")
                frame = cv2.imdecode(np.fromfile(PASS/f"frames/{index:05}_03.png", np.uint8), 1)
                spec = next(c for c in sample["sensor"]["ego_rgb_cams"] if c["id"] == "3")
                args = frame, spec, sample["pose_gnss"]
                self.assertTrue(any(260 <= c["box"][0] <= 300 and c["distance_m"] < 13
                                    for c in project_cars(*args)))
                self.assertFalse(any(260 <= c["box"][0] <= 300 and c["distance_m"] < 13
                                     for c in project_cars(*args, fixed)))

    @unittest.skipUnless(STOP.is_dir(), "需要场景三锥桶与银车重叠原图")
    def test_cone_base_below_silver_car_does_not_pull_vehicle_closer(self):
        for i in (251, 252, 253):
            sample = read_json(STOP/f"samples/{i:05}.json")
            frame = cv2.imdecode(np.fromfile(STOP/f"frames/{i:05}_01.png", np.uint8), 1)
            spec = next(c for c in sample["sensor"]["ego_rgb_cams"] if c["id"] == "1")
            car, = [o for o in candidates(frame, spec, sample["pose_gnss"]) if o["kind"] == "银色车"]
            # 相邻时间的后视图也看到这辆车在约 x=12 m 的通道内行驶。
            self.assertTrue(11. < car["center_xy"][0] < 13., car)

    @unittest.skipUnless(THIRD.is_dir(), "需要场景三巡检原图")
    def test_scene_three(self):
        # 近处截边、侧视斜拍和背光条件下，目标中心都应在候选框内。
        for name, kind, cx, cy in (("00019_00", "水马", 240, 289), ("00023_00", "水马", 80, 389),
                                   ("00048_01", "锥桶", 244, 304), ("00049_01", "锥桶", 274, 305),
                                   ("00086_01", "水马", 340, 277), ("00093_01", "水马", 347, 279)):
            with self.subTest(name=name):
                frame = cv2.imdecode(np.fromfile(THIRD/f"{name}.png", np.uint8), cv2.IMREAD_COLOR)
                (label, (x, y, w, h)), = barrier_boxes(frame)
                self.assertEqual(label, kind)
                self.assertTrue(x <= cx < x+w and y <= cy < y+h)

    def test_other_scenes(self):
        for source in ("20261219_122528_733710", "20261219_122907_845764"):
            folder = ROOT / "submissions" / source / "survey/frames"
            if not folder.is_dir():
                self.skipTest("需要场景一、二巡检原图")
            for name in ("00008_00", "00142_00", "00132_00", "00256_00"):
                with self.subTest(source=source, name=name):
                    frame = cv2.imdecode(np.fromfile(folder/f"{name}.png", np.uint8), cv2.IMREAD_COLOR)
                    self.assertEqual(barrier_boxes(frame), [])
