"""巡检多车遮挡和相机交接的回归。归档的照片只读，未保留时跳过录像用例。"""
import json
from pathlib import Path
import unittest

import cv2
import numpy as np

from perception.hazards import HazardTracker, _windshield


class TrafficTracks(unittest.TestCase):
    folder = Path(__file__).resolve().parents[1]/"runs"/"20261222_133513_562852"

    def setUp(self):
        self.tracker = HazardTracker()

    def observe(self, index, cameras, stationary=()):
        path = self.folder/"samples"/f"{index:05d}.json"
        if not path.is_file():
            self.skipTest("本机未保留该次巡检采样")
        row = json.loads(path.read_text("utf8"))
        frames = {}
        for image in row["images"]:
            if image["id"] not in cameras:
                continue
            path = self.folder/image["file"]
            if not path.is_file():
                self.skipTest("本机未保留该次巡检照片")
            frames[image["id"]] = cv2.imdecode(np.fromfile(path, np.uint8), 1)
        return row["scene_status"]["used_time"], self.tracker.observe(row, frames, stationary)

    def test_static_paint_beside_passing_rear_vehicle(self):
        self.folder = self.folder.parent/"20261222_141749_997322"
        # 同一车的定位中心和车身拟合中心略有不同，两种输入都要消除假运动。
        for center in ((40.49, 32.67), (40.45, 32.77)):
            self.tracker = HazardTracker()
            for i in range(738, 766):
                _, hits = self.observe(i, ("0", "1", "3"), stationary=(center,))
                if i in (754, 765):
                    car, = [h for h in hits if h.kind == "parked" and
                            np.hypot(h.x-center[0], h.y-center[1]) < 1.5]
                    self.assertTrue(car.confirmed and not car.moving, i)
                    self.assertEqual((car.vx, car.vy), (0., 0.))

    def test_far_painted_car_during_camera_handover_and_passing_silver(self):
        self.folder = self.folder.parent/"20261222_144816_716331"
        center = (40.52, 33.)
        for known in ((), (center,)):
            self.tracker = HazardTracker()
            approaching = False
            for i in range(228, 289):
                _, hits = self.observe(i, ("0", "1", "2", "3"), stationary=known)
                self.assertFalse(any(h.kind == "parked" and h.moving for h in hits), (known, i))
                if i >= 257:
                    red, = [h for h in hits if h.kind == "parked" and
                            np.hypot(h.x-center[0], h.y-center[1]) < 2.8]
                    self.assertTrue(red.confirmed)
                    self.assertEqual((red.vx, red.vy), (0., 0.))
                    approaching |= any(h.kind == "vehicle" and h.moving and h.y > 30. and h.vy < -1.
                                       for h in hits)
            self.assertTrue(approaching)

    def test_close_window_requires_silver_hood(self):
        glass = np.zeros((150, 240), np.uint8)
        glass[10:45, 70:150] = 255
        hsv = np.zeros((150, 240, 3), np.uint8)
        for paint in ((175, 180, 135), (100, 30, 70), (18, 42, 190)):
            hsv[45:80, 70:150] = paint
            self.assertIsNone(_windshield(glass, hsv))
        hsv[45:80, 70:150] = (100, 30, 150)
        self.assertEqual(_windshield(glass, hsv), (70, 10, 80, 35))

    def test_static_red_car_does_not_move_on_camera_switch(self):
        # 稀疏选择前视和左视，模拟其中一个相机复用上一帧。
        for i, key in ((439, "0"), (443, "0"), (450, "2"), (451, "0")):
            _, hits = self.observe(i, (key,))
            car, = [h for h in hits if 8 < h.x < 15 and 7 < h.y < 13]
            self.assertEqual(car.kind, "parked")
            self.assertFalse(car.moving, i)
            if i == 439:
                first = car.track_id
            self.assertEqual(car.track_id, first)

    def test_rear_vehicle_keeps_track_across_short_occlusion_and_camera_overlap(self):
        for i in range(536, 556):
            _, hits = self.observe(i, ("1", "3"))
            car, = [h for h in hits if h.kind == "vehicle" and 9 < h.y < 21]
            if i == 536:
                first = car.track_id
            self.assertEqual(car.track_id, first, i)
            if i >= 543:
                self.assertTrue(car.moving, i)
                self.assertGreater(car.vy, 0., i)

    def test_silver_car_emerges_beside_red_car_and_turns_toward_ego(self):
        for i in range(556, 576):
            t, hits = self.observe(i, ("2",))
            car, = [h for h in hits if h.kind == "vehicle"]
            if i == 556:
                first = car.track_id
                self.assertFalse(car.confirmed)
            self.assertEqual(car.track_id, first, i)
            if i >= 558:
                self.assertTrue(car.moving and car.confirmed, i)
                self.assertGreater(car.vy, 1., i)
            if i == 558:
                self.assertLess(car.vx, -1.)
            if i >= 570:
                # 前窗逐帧放大，即使轮胎和车底离开画面也不能仅靠过期位置外推。
                self.assertEqual(car.seen_s, t, i)
                self.assertLess(abs(car.vx), 1., i)
                self.assertGreater(car.vy, 2., i)
