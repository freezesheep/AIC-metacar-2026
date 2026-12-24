"""小目标复核、骑手合并与真实前侧视帧序列，不连接平台。"""

import json
import math
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import config
from navigation.fusion import FusionMap
from perception.camera import GroundProjection
from perception.vehicle_stream import VehicleStream, _ZoomBudget, project_vehicle
from perception.yolo import VehicleBox, VehicleDetector, _decode, _pair_riders
from replay import read_json
from tests.drive_model import Inline
from tests.test_obstacle_map import CAMERA


def read_image(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


def boxes_image():
    output = np.zeros((1, 3549, 85), np.float32)
    for col, row, label, width, height in ((10, 24, 0, 2, 5), (24, 26, 3, 4, 3),
                                           (24, 24, 0, 2, 5)):
        pred = output[0, row * 52 + col]
        pred[2:5] = math.log(width), math.log(height), .9
        pred[5 + label] = .9
    return output


class RoadUserTests(unittest.TestCase):
    def test_person_beside_rider_keeps_separate_contact(self):
        boxes = _decode(boxes_image(), (416, 416, 3), (1., 1.))
        bike, walker = boxes
        self.assertEqual((bike.kind, bike.rider, walker.kind), ("motorcycle", True, "pedestrian"))
        self.assertEqual(bike.y + bike.h, 220)
        self.assertEqual(_pair_riders(boxes), boxes)
        self.assertLess(walker.x + walker.w, bike.x)

    def test_projection_scale_and_height_reject_short_cone_and_wall(self):
        shape = (480, 640, 3)
        model = GroundProjection.from_camera(CAMERA, shape)
        def project(box):
            return project_vehicle(box, model, shape)

        self.assertIsNone(project(VehicleBox(505, 280, 25, 29, .71, "pedestrian")))
        self.assertIsNone(project(VehicleBox(302, 134, 36, 137, .84, "pedestrian")))
        self.assertIsNone(project(VehicleBox(302, 414, 36, 66, .9, "motorcycle")))
        self.assertIsNone(project(VehicleBox(308, 241, 16, 32, .11, "motorcycle")))
        person = project(VehicleBox(314, 242, 12, 32, .81, "pedestrian"))
        self.assertEqual(person.kind, "pedestrian")
        self.assertAlmostEqual(person.right, 0.)
        bike = project(VehicleBox(307, 245, 26, 29, .74, "motorcycle", rider=True))
        self.assertEqual(bike.kind, "motorcycle")
        self.assertGreater(bike.radius, person.radius)

    def test_zoom_interval_and_full_frame_budget(self):
        rate = _ZoomBudget()
        self.assertTrue(rate.available(0.))
        rate.last = .1
        self.assertFalse(rate.available(.2))
        self.assertTrue(rate.available(1.))
        with patch.object(config, "YOLO_ZOOM_PERIOD_S", 0.):
            self.assertFalse(rate.available(2.))
        detector = VehicleDetector.__new__(VehicleDetector)
        image = np.zeros((416, 416, 3), np.uint8)
        model = GroundProjection.from_camera(CAMERA, image.shape)
        with patch.object(config, "YOLO_ZOOM_BUDGET_MS", 0.), patch.object(
                detector, "_predict", return_value=(boxes_image(), (1., 1.))) as predict:
            found, region = detector.inspect(image, model, allow_zoom=True)
            self.assertEqual(predict.call_count, 1)
            self.assertIsNone(region)
            self.assertTrue(found[0].rider)


class RecordedRoadUsers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = VehicleDetector()

    def test_matching_rider_in_both_user_images_and_blue_car(self):
        for suffix in ("22", "29", "48"):
            with self.subTest(suffix=suffix):
                path = Path.home() / "Desktop" / f"PixPin_2026-12-23_13-11-{suffix}.png"
                if not path.is_file():
                    self.skipTest("本机缺少对应的用户裁图")
                result = self.detector(read_image(path))
                if suffix == "48":
                    self.assertTrue(any(b.kind == "parked_car" for b in result))
                else:
                    self.assertEqual(sum(b.kind == "motorcycle" and b.rider for b in result), 1)
                    self.assertFalse(any(b.kind == "pedestrian" for b in result))

    @patch.object(config, "YOLO_ZOOM_BUDGET_MS", math.inf)
    def test_raw_front_and_left_frames_confirm_one_rider(self):
        folder = config.RUNS / "20261223_131057_849426"
        names = ["yolo_-1_27.6069.png", "yolo_0_28.2857.png", "yolo_-1_28.6327.png"]
        if not all((folder / n).is_file() for n in (*names, "static.json", "opening.json", "obstacles.jsonl")):
            self.skipTest("缺少摩托车经过前侧视重叠区的实采")
        cams = {}
        for cam in read_json(folder / "opening.json")["sensor"]["ego_rgb_cams"]:
            angle = math.radians(cam["orientation"]["ori_z"])
            c, s = math.cos(angle), math.sin(angle)
            p = cam["position"]
            p["x"], p["y"] = c * p["x"] - s * p["y"], s * p["x"] + c * p["y"]
            cam["orientation"]["ori_z"] = 0.
            cams[str(cam["id"])] = cam
        with (folder / "obstacles.jsonl").open(encoding="utf8") as src:
            records = {(r["view"], round(r["capture_s"], 4)): r
                       for line in src for r in json.loads(line)["yolo"] if not r["stale"]}
        stream = VehicleStream(self.detector, Inline(), read_json(folder / "static.json")["buildings"])
        self.addCleanup(stream.close)
        world = FusionMap()
        for i, name in enumerate(names):
            _, v, ts = Path(name).stem.split("_")
            key = int(v)
            record = records[key, float(ts)]
            pose, t = record["pose_xy_yaw_rad"], record["capture_s"]
            image = read_image(folder / name)
            cam = cams[str(record["camera_id"])]
            stream.offer(key, t, pose, cam, image)
            stream.poll(t, pose)
            local = stream.poll(t + .04, pose)
            r, = stream.records
            self.assertIsNotNone(r["zoom_roi"])
            self.assertTrue(any(b["zoomed"] and b["kind"] == "motorcycle" for b in r["boxes"]))
            if key == 0:
                self.assertFalse(any(b["kind"] == "parked_car" for b in r["boxes"]))
            views = {k: [o for o in local if stream.track_views[o.id] == k] for k in stream.maps}
            fused = world.update(t + .04, pose, 0., views, {}, None)
            confirmed = [o for o in fused if o.confirmed]
            self.assertEqual(len(confirmed), int(i == 2))
        self.assertEqual(confirmed[0].kind, "motorcycle")
        self.assertEqual(set(confirmed[0].views), {-1, 0})
        self.assertEqual(stream.zoom_count, 3)
        self.assertTrue(r["boxes"][-1]["rider"])
        self.assertFalse(any(o.kind == "pedestrian" for o in fused))
