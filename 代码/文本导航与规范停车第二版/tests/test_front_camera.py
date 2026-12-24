"""相机尺寸、标定和安全检查，不依赖实采目录或 OCR 权重。"""

import math
import unittest
from types import SimpleNamespace

import numpy as np

import config
from control.safety import front_camera, road_visible
from perception.camera import GroundProjection
from perception.parking_vision import bay_ground, near_ground
from tests.example import message


def view(cam, shape=(480, 640, 3)):
    return SimpleNamespace(id=cam.id, frame=np.full(shape, (120, 145, 160), np.uint8))


class FrontCameraTests(unittest.TestCase):
    def setUp(self):
        self.msg = message(0, name="无关编号")
        self.front, self.right = self.msg.sensor.ego_rgb_cams
        self.front.position.x = 1.67
        self.front.position.z = 1.91
        self.front.image_width, self.front.image_height = 640, 480
        self.front.intrinsic_matrix = [184.752075, 0, 320, 0, 138.564056, 240, 0, 0, 1]
        self.front.fov = 120.000008

    def test_render_calibration_uses_actual_frame(self):
        # 模拟标称 FOV 或尺寸与画面不一致。可用 K 仍应保留已测得的投影。
        for fov, width, height in [(120, 640, 480), (90, 1280, 960), (0, 640, 480)]:
            with self.subTest(fov=fov):
                self.front.fov = fov
                if fov == 0:
                    self.front.image_width, self.front.image_height = 1920, 1080
                frame = view(self.front, (height, width, 3))
                camera, image = front_camera(self.msg, [view(self.right), frame])
                self.assertIs(image, frame.frame)
                model = GroundProjection.from_camera(camera, image.shape)
                self.assertAlmostEqual(model.fx * width, config.EFFECTIVE_FOCAL_PX * height / 480, 3)
                self.assertAlmostEqual(model.fy * height, model.fx * width, 3)
                depth, u, v = model.project(5.67, 1.0)
                self.assertAlmostEqual(depth, 4)
                self.assertAlmostEqual(u * 640, 351, 3)
                self.assertAlmostEqual(v * 480, 240 + 1.91 * 31, 3)

    def test_standard_matrix_or_fov_can_supply_projection(self):
        msg = message(0)
        cam = msg.sensor.ego_rgb_cams[0]
        cam.fov = 0
        camera, frame = front_camera(msg, [view(cam, (720, 1280, 3))])
        model = GroundProjection.from_camera(camera, frame.shape)
        self.assertAlmostEqual(model.fx * 1280, 640)
        self.assertAlmostEqual(model.fy * 720, 640)
        cam.intrinsic_matrix = [0.0] * 9
        with self.assertRaisesRegex(ValueError, "内参"):
            front_camera(msg, [view(cam)])
        cam.fov = 90
        camera, frame = front_camera(msg, [view(cam)])
        model = GroundProjection.from_camera(camera, frame.shape)
        self.assertEqual(model.source, "fov")
        self.assertGreater(model.near_depth, 1.52)

    def test_multiple_cameras_and_motion_lock(self):
        alt = self.front.model_copy(deep=True)
        alt.id = "备用前视"
        alt.orientation.ori_z = 359.0
        self.msg.sensor.ego_rgb_cams.insert(0, alt)
        frames = [view(alt), view(self.right), view(self.front)]
        chosen, _ = front_camera(self.msg, frames)
        self.assertEqual(chosen["id"], self.front.id)
        frames[0].frame[120:208, 180:400] = (5, 185, 250)
        showing, _ = front_camera(self.msg, frames)
        self.assertEqual(showing["id"], alt.id)
        locked, _ = front_camera(self.msg, frames, chosen)
        self.assertEqual(locked["id"], self.front.id)
        backup, _ = front_camera(self.msg, frames[:-1])
        self.assertEqual(backup["id"], alt.id)
        with self.assertRaisesRegex(ValueError, "缺帧"):
            front_camera(self.msg, frames[:-1], chosen)
        self.front.position.z += 0.5
        with self.assertRaisesRegex(ValueError, "变化"):
            front_camera(self.msg, frames, chosen)
        self.front.position.z = math.nan
        with self.assertRaisesRegex(ValueError, "位置"):
            front_camera(self.msg, frames, chosen)

    def test_image_format_and_id_must_be_valid(self):
        frame = view(self.front)
        for images in ([view(self.right)], [frame, frame], []):
            with self.assertRaisesRegex(ValueError, "缺帧"):
                front_camera(self.msg, images)
        frame.frame = np.zeros((480, 640), np.uint8)
        with self.assertRaisesRegex(ValueError, "图像无效"):
            front_camera(self.msg, [frame])

    def test_road_and_bay_share_projection_and_reject_obstruction(self):
        pose = (0, 0, 0)
        path = np.column_stack((np.linspace(0, 8, 32), np.zeros(32)))
        tracker = SimpleNamespace(end=8, s=0, ahead=lambda length: path)
        site = SimpleNamespace(width=2.1)
        limits = SimpleNamespace(decel=1.5)
        bay = SimpleNamespace(x=7.5, y=0, heading=0, length=5.5, width=2.8)
        for height, width in ((480, 640), (960, 1280), (720, 1280)):
            with self.subTest(shape=(height, width)):
                cam, img = front_camera(self.msg, [view(self.front, (height, width, 3))])
                self.assertTrue(road_visible(site, tracker, pose, img, cam, 2, limits))
                self.assertTrue(bay_ground(img, cam, pose, bay)["clear"])
                img[height // 2 :, width // 2 - 30 : width // 2 + 30] = (165, 75, 20)
                self.assertTrue(road_visible(site, tracker, pose, img, cam, 2, limits))
                img[height // 2 :, width // 2 - 30 : width // 2 + 30] = 0
                self.assertFalse(road_visible(site, tracker, pose, img, cam, 2, limits))
                self.assertFalse(bay_ground(img, cam, pose, bay)["clear"])
        bay.errors = lambda pose: (0, 0, 0)
        self.assertFalse(near_ground(img, cam, pose, bay, 2))
