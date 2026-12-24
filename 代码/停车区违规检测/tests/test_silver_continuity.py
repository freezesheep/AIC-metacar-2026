"""合成观测和只读巡检照片回归，未保留历史数据时跳过实拍部分。"""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from perception.hazards import Hazard, HazardTracker
from test_hazards import camera, road, sample


class SilverContinuity(unittest.TestCase):
    def setUp(self):
        self.tracker = HazardTracker()

    def observe(self, t, measurements, *, frozen=None):
        """只替代像素测距，保留相机模型、时间戳、关联和估速。"""
        cams = (camera("front"), camera("left", -90))
        images = {}
        for key in measurements:
            frame = road()
            frame[300, 0, 0] = round(100*t)
            images[key] = frame
        if frozen is not None:
            images["front"] = frozen

        def detect(frame, model, now):
            x, y, kind = measurements[model.id]
            return [Hazard(x, y, 2.5, 0., 0., kind, now)]

        with patch("perception.hazards._detections", side_effect=detect):
            return self.tracker.observe(sample(t, cams=cams), images)

    def approach(self):
        for t in (0., .2, .4):
            car, = self.observe(t, {"front": (8., 3*t, "vehicle")})
        self.assertTrue(car.confirmed and car.moving)
        return car

    def test_reacquire_only_with_new_evidence_in_predicted_direction(self):
        car = self.approach()
        self.assertEqual(self.observe(.91, {}), (car,))
        self.assertEqual(self.observe(1.35, {}), ())
        resumed, = self.observe(1.5, {"left": (8., 4.5, "vehicle")})
        self.assertEqual(resumed.track_id, car.track_id)
        self.assertAlmostEqual(resumed.vy, 3.)
        self.assertTrue(resumed.confirmed and resumed.moving)

    def test_unrelated_target_after_gap_does_not_inherit_motion(self):
        car = self.approach()
        other, = self.observe(1.5, {"left": (8., 1.2, "vehicle")})
        self.assertNotEqual(other.track_id, car.track_id)
        self.assertFalse(other.confirmed or other.moving)

    def test_old_camera_cannot_clear_motion_during_handover(self):
        car = self.approach()
        frozen = road()
        frozen[300, 0, 0] = 40
        self.assertEqual(self.observe(.8, {}, frozen=frozen), (car,))
        switched, = self.observe(1.05, {"left": (8., 3.15, "vehicle")}, frozen=frozen)
        self.assertEqual(switched.track_id, car.track_id)
        self.assertAlmostEqual(switched.vy, 3.)
        self.assertEqual(self.observe(1.72, {}, frozen=frozen), (switched,))

    def test_clipped_view_counted_once_without_collapsing_neighbors(self):
        car, = self.observe(.1, {"front": (5.67, 9., "vehicle"), "left": (5.67, 6., "vehicle")})
        self.assertFalse(car.confirmed)
        self.assertAlmostEqual(car.y, 6.)
        self.tracker = HazardTracker()
        pair = self.observe(.1, {"front": (5.67, 9., "vehicle"), "left": (8.67, 9., "vehicle")})
        self.assertEqual(len(pair), 2)

    def test_mixed_color_history_cannot_start_a_parked_car(self):
        self.observe(.1, {"front": (8., -2., "vehicle")})
        self.observe(.3, {"front": (8., -1., "parked")})
        red, = self.observe(.5, {"front": (8., 0., "parked")})
        self.assertFalse(red.moving)
        hits = self.observe(.7, {"front": (8., .9, "vehicle")})
        self.assertEqual({h.kind for h in hits}, {"vehicle", "parked"})
        self.assertFalse(any(h.moving for h in hits))

    def test_distant_map_depth_uncertainty_preserves_real_departures(self):
        # 同一片远处车漆。自车后退时，仅沿视线远离约两行像素仍不足以确认起步。
        # 自车静止、彩车接近或横穿时，不能套用这个判定。
        for ego, vx, vy, moving in ((-1., 3., 0., False), (0., 3., 0., True),
                                     (-1., -3., 0., True), (-1., 0., 3., True)):
            tracker = HazardTracker()
            for i in range(5):
                t = .25*i
                h = Hazard(16.+vx*t, vy*t, 2.5, 0., 0., "parked", t)
                image = road()
                image[300, 0] = i
                with patch("perception.hazards._detections", return_value=[h]):
                    target, = tracker.observe(sample(t, x=ego*t), {"front": image}, ((16., 0.),))
            self.assertEqual(target.moving, moving, (ego, vx, vy))
            self.assertTrue(target.confirmed)

    def frames(self, indices, stationary=()):
        base = Path(__file__).resolve().parents[1]/"runs"/"20261223_194411_439493"
        for i in indices:
            path = base/"samples"/f"{i:05d}.json"
            if not path.is_file():
                self.skipTest("本机没有这组巡检照片")
            row = json.loads(path.read_text("utf8"))
            images = {}
            for im in row["images"]:
                if not im["file"] or not (base/im["file"]).is_file():
                    self.skipTest("本机没有这组巡检照片")
                images[im["id"]] = cv2.imdecode(np.fromfile(base/im["file"], np.uint8), 1)
            yield i, row["scene_status"]["used_time"], self.tracker.observe(row, images, stationary)

    def test_recorded_front_left_rear_handover(self):
        indices = [183, 184, 185, 186, 187, 188, 189, 191, 192, 194, 196, 197, 199, 201,
                   202, 204, 207, 210, 212, 214, 216, 218, 220, 222, 223, 225, 227, 228,
                   230, 231, 232, 233, 234, 235, 236, 237]
        for i, t, hits in self.frames(indices):
            car, = [h for h in hits if h.kind == "vehicle" and 26 < h.x < 48 and 0 < h.y < 15]
            if i == indices[0]:
                track = car.track_id
            self.assertEqual(car.track_id, track, i)
            if i >= 188:
                self.assertTrue(car.confirmed and car.moving, i)
            if i >= 230:
                self.assertEqual(car.seen_s, t, i)
                self.assertLess(car.vx, -1., i)

    def test_recorded_oncoming_vehicle_beside_grid(self):
        indices = [429, 431, 433, 435, 437, 439, 442, 444, 446, 448, 450, 452, 454,
                   455, 457, 458, 459, 460, 461, 462, 463, 464, 465]
        for i, t, hits in self.frames(indices):
            car, = [h for h in hits if h.kind == "vehicle" and h.x > 37. and h.y > 25.]
            if i == indices[0]:
                track = car.track_id
            self.assertEqual(car.track_id, track, i)
            if i >= 442:
                self.assertTrue(car.confirmed and car.moving, i)
            if i >= 459:
                self.assertEqual(car.seen_s, t, i)
                self.assertLess(car.vy, -1., i)

    def test_recorded_silver_exits_from_behind_red_and_switches_camera(self):
        indices = [571, 572, 573, 574, 575, 576, 577, 578, 579, 580, 582, 583, 585, 586,
                   587, 588, 589, 591, 592, 593, 594, 595, 596, 597, 598, 599, 600, 601,
                   603, 604, 605, 606, 608, 610, 612, 614, 616, 618, 619, 620, 621, 622,
                   623, 624]
        for i, _, hits in self.frames(indices, ((15.4, 25.4),)):
            red = [h for h in hits if h.kind == "parked" and 12 < h.x < 18 and 22 < h.y < 28]
            self.assertFalse(any(h.moving for h in red), i)
            if i == 601:
                self.assertTrue(red)
            if i >= 586:
                car, = [h for h in hits if h.kind == "vehicle" and 8 < h.x < 20 and h.y > 26.]
                if i == 586:
                    track = car.track_id
                self.assertEqual(car.track_id, track, i)
                if i >= 594:
                    self.assertTrue(car.confirmed and car.moving, i)

