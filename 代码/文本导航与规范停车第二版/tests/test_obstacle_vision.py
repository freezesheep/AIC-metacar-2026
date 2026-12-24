"""合成路障验证几何和类别，实采起步画面用于排查地面纹理误检。"""

import math
import unittest

import cv2
import numpy as np

import config
from perception.camera import GroundProjection
from perception.obstacle_vision import detect_obstacles
from replay import read_json


def _camera():
    return {
        "position": {"x": 1.67, "y": 0.0, "z": 1.91},
        "orientation": {"ori_x": 0.0, "ori_y": 0.0, "ori_z": 0.0},
        "image_width": 640,
        "image_height": 480,
        "intrinsic_matrix": [123.168, 0, 320, 0, 123.168, 240, 0, 0, 1],
        "fov": 125.666,
    }


def _blank():
    return np.full((480, 640, 3), (120, 145, 160), np.uint8)


def _cone(frame, u, bottom, half, tall, *, white=True, color=(5, 93, 240)):
    points = np.int32([[u, bottom - tall], [u - half, bottom], [u + half, bottom]])
    cv2.fillConvexPoly(frame, points, color)
    if white:
        row = bottom - tall // 2
        cv2.line(frame, (u - half // 2, row), (u + half // 2, row), (240, 240, 240), 1)


class ObstacleVisionTests(unittest.TestCase):
    def _recorded_roadblocks(self, folder, name):
        path = folder / (name + ".png")
        if not path.is_file():
            self.skipTest(f"缺少场景四路障样本 {name}")
        frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        return detect_obstacles(frame, _camera(), vehicle_cues=False)

    def test_recorded_entrance_rail_is_not_a_cone(self):
        folder = config.RUNS / "20261222_142314_007141"
        # 入口左扶手在转弯时两次形成同一轨迹，停车后又被单独检测一次。
        for name, u in (("obstacle_47.8252", 311), ("obstacle_48.1252", 302),
                        ("obstacle_49.9776", 292)):
            with self.subTest(frame=name):
                items = self._recorded_roadblocks(folder, name)
                self.assertFalse([d for d in items if d.kind == "cone"
                                  and abs(d.box[0] + d.box[2] / 2 - u) <= 5])

    def test_dim_cone_needs_independent_base_when_beside_rails(self):
        frame = _blank()
        # 同一暗轮廓分别放在空地、连续立柱旁、未结束的竖纹上。
        # 最后一个带有黑底及明显橙色锥身，应当能在栏杆旁保留。
        for x in (220, 270, 330, 380):
            for row, width in enumerate((1, 1, 1, 2, 2, 3, 4)):
                left = x + (4 - width) // 2
                frame[252 + row, left:left + width] = (70, 84, 96)
        for x in (270, 380):
            frame[251:260, x + 6] = (81, 85, 90)
        frame[259:261, 330:334] = (102, 99, 98)
        frame[258, 380:384] = (8, 8, 8)
        items = detect_obstacles(frame, _camera(), vehicle_cues=False)
        self.assertEqual(sorted(d.box[0] for d in items if d.kind == "cone"), [220, 380])

    def test_small_warm_metal_stem_does_not_supply_an_orange_base(self):
        frame = _blank()
        for x in (242, 348):
            frame[253:257, x] = (94, 105, 116)
            frame[256, x + 1] = (94, 105, 116)
        _cone(frame, 300, 254, 2, 6)
        cone, = detect_obstacles(frame, _camera(), vehicle_cues=False)
        self.assertEqual(cone.kind, "cone")
        self.assertAlmostEqual(cone.box[0] + cone.box[2] / 2, 300, delta=1)

    def test_dim_tapered_cone_but_not_neutral_shadow(self):
        frame = _blank()
        for u in (310, 326):
            frame[249:252, u] = (85, 87, 88)
            frame[252, u - 1:u + 1] = (66, 69, 73)
            frame[253, u - 1:u + 2] = (9, 9, 9)
        frame[249, 326] = (85, 91, 98)
        frame[253, 326] = (0, 3, 10)
        cone, = detect_obstacles(frame, _camera(), vehicle_cues=False)
        self.assertEqual((cone.kind, cone.box), ("cone", (325, 249, 3, 5)))
        self.assertGreater(cone.forward, 18)
        self.assertGreater(cone.sigma, 1)

    def test_recorded_backlit_cone_before_old_braking_point(self):
        folder = config.RUNS / "20261222_133215_409209"
        for name, forward in (("yolo_0_50.6962", 19.1), ("yolo_0_51.8932", 14.4),
                              ("obstacle_52.3638", 12.6)):
            with self.subTest(frame=name):
                candidates = self._recorded_roadblocks(folder, name)
                cone, = [d for d in candidates if d.kind == "cone" and 0.6 < d.right < 1.25]
                self.assertAlmostEqual(cone.forward, forward, delta=0.6)

    def test_projection_corrects_mount_offset_and_yaw(self):
        cam = _camera()
        cam["orientation"]["ori_z"] = 358.0
        cam["position"]["y"] = 0.35
        frame = _blank()
        _cone(frame, 308, 270, 4, 13)
        cone, = [item for item in detect_obstacles(frame, cam) if item.kind == "cone"]
        model = GroundProjection.from_camera(cam, frame.shape)
        _, u, v = model.project(cone.forward, cone.right)
        self.assertAlmostEqual(u * 640, 308, delta=1)
        self.assertAlmostEqual(v * 480, 270, delta=1)
        self.assertLess(cone.right, -1)
        self.assertTrue(0.18 <= cone.radius <= 0.45)
        self.assertGreater(cone.confidence, 0.75)
        self.assertEqual(cone.box, (304, 257, 9, 14))

    def test_small_distant_red_cone_and_near_orange_cone(self):
        frame = _blank()
        _cone(frame, 338, 254, 2, 6, color=(20, 15, 230))
        _cone(frame, 270, 300, 7, 26, white=False)
        near, far = [item for item in detect_obstacles(frame, _camera()) if item.kind == "cone"]
        self.assertTrue(near.right < 0 < far.right)
        self.assertAlmostEqual(near.forward, 1.67 + 123.168 * 1.91 / 60, delta=0.15)
        self.assertAlmostEqual(far.forward, 1.67 + 123.168 * 1.91 / 14, delta=1.0)
        self.assertLess(near.sigma, far.sigma)
        self.assertTrue(math.isfinite(far.sigma))

    def test_dark_base_and_changed_resolution(self):
        frame = _blank()
        _cone(frame, 320, 281, 6, 18)
        cv2.rectangle(frame, (313, 282), (327, 283), (15, 15, 15), -1)
        base, = [item for item in detect_obstacles(frame, _camera()) if item.kind == "cone"]
        self.assertAlmostEqual(base.forward, 1.67 + 123.168 * 1.91 / 43, delta=0.15)
        large = cv2.resize(frame, (1280, 960), interpolation=cv2.INTER_NEAREST)
        again, = [item for item in detect_obstacles(large, _camera()) if item.kind == "cone"]
        self.assertAlmostEqual(base.forward, again.forward, delta=0.30)
        self.assertAlmostEqual(again.box[0], 2 * base.box[0], delta=2)

    def test_plain_blocks_even_red_are_not_roadblocks(self):
        for color in ((21, 22, 23), (195, 55, 5), (104, 104, 104), (10, 240, 10), (0, 70, 250)):
            with self.subTest(bgr=color):
                frame = _blank()
                cv2.rectangle(frame, (302, 251), (327, 271), color, -1)
                self.assertEqual(detect_obstacles(frame, _camera()), [])

    def test_red_white_barrier_requires_repeated_bands(self):
        frame = _blank()
        frame[260:280, 290:350] = (5, 55, 240)
        frame[260:280, 300:310] = 235
        self.assertEqual(detect_obstacles(frame, _camera()), [])
        frame[260:280, 320:330] = 235
        frame[260:280, 340:350] = 235
        barrier, = detect_obstacles(frame, _camera())
        self.assertEqual(barrier.kind, "barrier")
        self.assertGreater(barrier.radius, 1.3)
        self.assertAlmostEqual(barrier.right, 0, delta=0.05)

    def test_close_mark_ignored_but_cone_same_location_detected(self):
        frame = _blank()
        cv2.line(frame, (257, 355), (244, 370), (122, 123, 125), 10)
        self.assertEqual(detect_obstacles(frame, _camera()), [])
        _cone(frame, 252, 375, 12, 39)
        cone, = detect_obstacles(frame, _camera())
        self.assertEqual(cone.kind, "cone")
        self.assertAlmostEqual(cone.forward, 3.41, delta=0.15)
        self.assertAlmostEqual(cone.right, -0.96, delta=0.1)

    def test_sky_sign_marking_dark_scratch_and_hood_are_not_obstacles(self):
        frame = _blank()
        _cone(frame, 322, 225, 10, 35)
        cv2.rectangle(frame, (210, 122), (405, 203), (5, 180, 246), -1)
        cv2.line(frame, (300, 271), (380, 280), (250, 250, 250), 2)
        cv2.rectangle(frame, (283, 318), (295, 323), (50, 45, 52), -1)
        cv2.rectangle(frame, (180, 425), (460, 479), (10, 55, 220), -1)
        self.assertEqual(detect_obstacles(frame, _camera()), [])

    def test_missing_frame_is_not_a_clear_road(self):
        for bad in (None, np.zeros((480, 640), np.uint8), np.empty((0, 640, 3), np.uint8)):
            with self.assertRaisesRegex(ValueError, "前视"):
                detect_obstacles(bad, _camera())

    def test_recorded_opening_has_no_false_obstacle_in_straight_corridor(self):
        folder = config.RUNS / "20261218_120209_080042"
        path = folder / "board_0.3333.png"
        if not path.is_file() or not (folder / "opening.json").is_file():
            self.skipTest("缺少场景四开场图")
        frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        cam = read_json(folder / "opening.json")["sensor"]["ego_rgb_cams"][0]
        obstacles = detect_obstacles(frame, cam)
        self.assertFalse([o for o in obstacles if abs(o.right) <= o.radius + 1.6])

    def test_recorded_scene_four_launch_and_stop(self):
        folder = config.RUNS / "20261218_125252_861557"
        if not (folder / "opening.json").is_file():
            self.skipTest("缺少场景四起步误刹样本")
        cam = read_json(folder / "opening.json")["sensor"]["ego_rgb_cams"][0]
        for name in ("obstacle_4.4201.png", "obstacle_4.5535.png", "stop_0.png"):
            with self.subTest(frame=name):
                path = folder / name
                if not path.is_file():
                    self.skipTest(f"缺少实采画面 {name}")
                frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                objects = detect_obstacles(frame, cam)
                self.assertFalse([o for o in objects if abs(o.right) <= o.radius + 1.6])
