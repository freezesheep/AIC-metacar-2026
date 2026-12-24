"""用已知像素和网络输出检查 YOLOX 的图像变换与车辆框解码。"""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

import config
from navigation.vehicle_gate import VehicleGate
from perception.camera import GroundProjection
from perception.vehicle_stream import project_vehicle
from perception.yolo import VehicleBox, VehicleDetector, _decode, _preprocess
from replay import read_json


class VehicleDetectorTests(unittest.TestCase):
    def test_bgr_scale_and_padding(self):
        image = np.full((416, 832, 3), (12, 53, 201), np.uint8)
        tensor, scale = _preprocess(image)
        self.assertEqual(tensor.shape, (1, 3, 416, 416))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertEqual(scale, (2, 2))
        np.testing.assert_array_equal(tensor[0, :, 207, 415], (12, 53, 201))
        np.testing.assert_array_equal(tensor[0, :, 208, 0], (114, 114, 114))
        with self.assertRaises(ValueError):
            _preprocess(image[:, :, 0])

    @patch.multiple(config, YOLO_CONFIDENCE=0.35, YOLO_NMS_IOU=0.45)
    def test_decode_three_strides_and_suppress_same_vehicle(self):
        output = np.zeros((1, 3549, 85), np.float32)
        # 两层分别认为同一位置是小车、货车。保留物体概率乘以分类概率更高的框。
        car = output[0, 12 * 52 + 26]
        car[2:5] = math.log(8), math.log(4), 0.9
        car[5 + 2] = 0.9
        truck = output[0, 52**2 + 6 * 26 + 13]
        truck[2:5] = math.log(4), math.log(2), 0.95
        truck[5 + 7] = 0.9
        # 第三层的公交车在左侧只露出半个车身。
        bus = output[0, 52**2 + 26**2 + 13]
        bus[2:5] = math.log(2), 0, 0.75
        bus[5 + 5] = 1.0
        boxes = _decode(output, (416, 832, 3), (2, 2))
        self.assertEqual(len(boxes), 2)
        self.assertEqual(boxes[0], VehicleBox(352, 160, 128, 64, boxes[0].score))
        self.assertAlmostEqual(boxes[0].score, 0.855)
        self.assertEqual(boxes[1], VehicleBox(0, 32, 64, 64, 0.75))

    @patch.object(config, "YOLO_CONFIDENCE", 0.35)
    def test_reject_non_vehicle_weak_score_padding_and_invalid_output(self):
        output = np.zeros((1, 3549, 85), np.float32)
        output[0, 53, [4, 5, 7]] = 1.0, 0.9, 0.6
        output[0, 55, [4, 7]] = 0.6, 0.55
        output[0, -1, [4, 7]] = 1.0, 1.0
        self.assertEqual(_decode(output, (416, 832, 3), (2, 2)), [])
        with self.assertRaises(ValueError):
            _decode(output[:, :-1], (416, 832, 3), (2, 2))
        output[0, 53, 4] = np.nan
        with self.assertRaises(ValueError):
            _decode(output, (416, 832, 3), (2, 2))

    def test_weak_car_needs_grid_agreement_and_physical_dimensions(self):
        output = np.zeros((1, 3549, 85), np.float32)
        for offset in range(3):
            car = output[0, 30 * 52 + 23 + offset]
            car[:5] = 1 - offset, 0, math.log(9), math.log(3), .3
            car[7] = .8
            boxes = _decode(output, (416, 416, 3), (1, 1))
            self.assertEqual(len(boxes), int(offset == 2))
        self.assertAlmostEqual(boxes[0].score, .24)
        model = GroundProjection(.25, .25, .5, .5, "test", 1.6, 0., 1.9, 0.)
        shape = (416, 416, 3)
        self.assertTrue(project_vehicle(VehicleBox(170, 210, 76, 32, .24), model, shape).weak_vehicle)
        for box in (VehicleBox(0, 210, 76, 32, .24), VehicleBox(170, 170, 76, 72, .24)):
            self.assertIsNone(project_vehicle(box, model, shape))

    def test_corrupt_weights_rejected_before_session_init(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "broken.onnx"
            path.write_bytes(b"incomplete")
            with patch.object(config, "YOLO_MODEL", path):
                with self.assertRaisesRegex(ValueError, "权重校验失败"):
                    VehicleDetector()

    def test_local_weights_and_cpu_inference(self):
        detector = VehicleDetector()
        result = detector(np.zeros((480, 640, 3), np.uint8))
        self.assertIsInstance(result, list)

    def recorded_vehicles(self, run, filename, pose):
        folder = config.RUNS / run
        if not all((folder / f).is_file() for f in (filename, "static.json", "opening.json")):
            self.skipTest(f"缺少本机实采图及标定 {run}")
        image = cv2.imdecode(np.fromfile(folder / filename, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            self.fail(f"实采图解码失败 {filename}")
        image = np.asarray(image)
        camera = read_json(folder / "opening.json")["sensor"]["ego_rgb_cams"][0]
        model = GroundProjection.from_camera(camera, image.shape)
        gate = VehicleGate(read_json(folder / "static.json")["buildings"])
        boxes = VehicleDetector()(image)
        items = [d for box in boxes if (d := project_vehicle(box, model, image.shape)) is not None]
        return gate.filter(pose, camera, items)[0]

    def test_recorded_two_vehicles_before_turn(self):
        items = self.recorded_vehicles("20261220_204139_830847", "before_9.9675.png",
                                       (642.469, 5.124, -math.radians(312.324)))
        self.assertTrue(any(-4 < d.right < 0 and d.forward < 10 for d in items), items)
        self.assertTrue(any(d.right > 1 for d in items), items)

    def test_recorded_blue_windows_are_not_vehicles(self):
        items = self.recorded_vehicles("20261222_120203_933583", "obstacle_40.0386.png",
                                       (578.515, 54.387, -math.radians(186.37)))
        self.assertEqual(items, [])
        # 同一类楼体底部的空调外机也会产生多个高度重合的弱框。用各自拍摄位姿验证建筑过滤。
        cases = (
            ("20261222_145346_158819", "yolo_0_38.5526.png", (548.118, 57.5, -math.pi)),
            ("20261222_144053_850450", "yolo_0_45.5367.png", (524.494, 57.5, -math.pi)),
            ("20261222_133215_409209", "obstacle_40.2482.png", (702.018, 59.109, -math.radians(354.165))),
            ("20261222_133215_409209", "obstacle_45.9191.png", (724.784, 59.25, 0.)),
        )
        for run, name, pose in cases:
            with self.subTest(image=name):
                self.assertEqual(self.recorded_vehicles(run, name, pose), [])

    def test_recorded_hood_at_residential_entrance_is_not_a_vehicle(self):
        folder = "20261222_144053_850450"
        for name, pose in (
            ("yolo_0_50.4497.png", (512.949, 61.031, -math.radians(195.256))),
            ("yolo_0_52.8908.png", (512.368, 61.116, -math.radians(192.893))),
        ):
            with self.subTest(name=name):
                self.assertEqual(self.recorded_vehicles(folder, name, pose), [])
