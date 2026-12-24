"""合成标定相机画面，覆盖视觉测距、墙面遮挡、倒车和真实规划器之间的连接。"""

import json
import math
import unittest
from types import SimpleNamespace

import cv2
import numpy as np
from shapely import LineString

import config
from control.retreat import _rear_clear
from control.safety import body
from navigation.vehicle_gate import VehicleGate
from perception.camera import GroundProjection
from perception.guardrail import find_guardrails
from perception.obstacle_vision import detect_obstacles
from tests import test_live_avoidance as live
from tests.test_obstacle_vision import _camera
from tests.test_vehicle_gate import _building


def render(camera, center, edge=(0., 1.25), *, posts=3, groove=True):
    """已知三维位置的单段波形梁，坐标系前、右、上。仅用于离线投影自检。"""
    w, h = camera["image_width"], camera["image_height"]
    scale = 4
    image = np.full((scale * h, scale * w, 3), (170, 184, 193), np.uint8)
    model = GroundProjection.from_camera(camera, (h, w, 3))
    # 标定以原图为准，先在高分辨率光栅绘制，再平滑采样为相机图像。
    def point(k, z, side=0.):
        depth, u, v = model.project(center[0] + k * edge[0], center[1] + k * edge[1] + side)
        return round(u * w * scale), round((v - model.fy * z / depth) * h * scale)

    for k in np.linspace(-.89, .89, posts):
        quad = [point(k, z, d) for z, d in ((0, -.054), (0, .054), (.70, .054), (.70, -.054))]
        cv2.fillConvexPoly(image, np.int32(quad), (168, 133, 108))
    for z, color in ((.57, (164, 132, 111)), (.62, (223, 212, 201)),
                     (.72, (145, 114, 104) if groove else (223, 212, 201)),
                     (.78, (237, 233, 227))):
        quad = [point(-1, z), point(1, z), point(1, .86), point(-1, .86)]
        cv2.fillConvexPoly(image, np.int32(quad), color)
    return cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)


def detect(image):
    return detect_obstacles(image, _camera(), vehicle_cues=False)


class GuardrailVisionTests(unittest.TestCase):
    def test_ground_endpoints_including_overhangs(self):
        for center, edge in (((6., -1.5), (0., 1.25)), ((9., .4), (.8, 1.)),
                             ((11., .4), (-1.1, .65)), ((15., .4), (0., 1.25))):
            with self.subTest(center=center, edge=edge):
                item, = detect(render(_camera(), center, edge))
                self.assertEqual(item.kind, "guardrail")
                for sign in (-1, 1):
                    expected = [x + sign * e for x, e in zip(center, edge)]
                    actual = [item.forward + sign * item.half_edge[0], item.right + sign * item.half_edge[1]]
                    self.assertLess(math.dist(expected, actual), .25)

    def test_appearances_without_camera_and_partial_occlusion(self):
        image = render(_camera(), (7., .4), (.8, 1.))
        rail, = find_guardrails(image[249:311, 245:390])
        self.assertEqual(len(rail.feet), 3)
        self.assertGreater(rail.feet[0][1], rail.feet[-1][1])
        for posts in (0, 1, 2, 5):
            self.assertEqual(detect(render(_camera(), (7., .4), posts=posts)), [])
        self.assertFalse(find_guardrails(render(_camera(), (7., .4), groove=False)))

    def test_no_range_from_object_above_horizon_or_outside_distance(self):
        image = render(_camera(), (8., 0.))
        self.assertFalse(detect(np.roll(image, -95, axis=0)))
        self.assertFalse(detect(render(_camera(), (26., .4))))

    def test_corners_of_building_can_hide_only_one_end(self):
        camera = _camera()
        rail, = detect(render(camera, (11., .4)))
        for y, expected in ((0., []), (3.9, [rail])):
            gate = VehicleGate([_building(7., y)])
            visible, hidden = gate.filter((0, 0, 0), camera, [rail], roadblocks=True)
            self.assertEqual(visible, expected)
            self.assertEqual(hidden, 1 - len(expected))

    def test_rear_footprint_checks_the_tip(self):
        camera = _camera()
        image = render(camera, (4.2, 2.5))
        model = GroundProjection.from_camera(camera, image.shape)
        site = SimpleNamespace(length=4.8, width=2.1)
        with self.assertRaisesRegex(ValueError, "银色护栏"):
            _rear_clear(site, image, camera, model, 1.8)

    def test_recorded_handrails_wheels_and_paint(self):
        samples = [
            config.RUNS / "20261222_133215_409209" / "stop_2.png",
            config.RUNS / "20261222_142314_007141" / "obstacle_48.1252.png",
            config.RUNS / "20261223_115455_594027" / "slot_1_45.2279.png",
            config.RUNS / "20261223_115455_594027" / "yolo_0_35.4977.png",
        ]
        present = [p for p in samples if p.is_file()]
        if not present:
            self.skipTest("本地没有门前扶手和车位线样本")
        for path in present:
            with self.subTest(path=path):
                image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                self.assertFalse([o for o in detect(image) if o.kind == "guardrail"])

    def test_pixels_to_detour_and_confirmation_log(self):
        scene = live.LiveAvoidanceTests()
        self.addCleanup(scene.doCleanups)
        scene.setUp()
        nav, msg = scene.nav, scene.msg
        camera = msg.sensor.ego_rgb_cams[0].model_dump(mode="json")
        for i in range(3):
            msg.scene_status.used_time = 6. + .1 * i
            msg.pose_gnss.pos_x = 22. + .4 * i
            # 输入相机像素，不注入检测框或地图。真实护栏中心在路线右侧 2.25 m。
            scene.frames[0].frame = render(camera, (36. - msg.pose_gnss.pos_x, 2.25))
            nav.respond(scene.api, msg, scene.frames)
            self.assertEqual(nav.world.detections[0].kind, "guardrail")
            if i == 0:
                self.assertTrue(math.isfinite(nav.conflict.pending))
                self.assertGreater(scene.api.set_vehicle_control.call_args.args[0].brake, 0)
        self.assertEqual(nav.active_plan, 2)
        self.assertFalse(nav.conflict.blocked)
        beam = LineString([(36., 58.), (36., 60.5)]).buffer(config.GUARDRAIL_RADIUS_M)
        gap = min(body(nav.course.site, p[:3]).distance(beam) for p in nav.tracker.points)
        self.assertGreaterEqual(gap, config.BODY_MARGIN_M)
        events = (scene.folder / "events.jsonl").read_text(encoding="utf-8").splitlines()
        confirmation, = [json.loads(line) for line in events if "确认银色护栏" in line]
        self.assertEqual(confirmation["hits"], 2)
        self.assertEqual(len(confirmation["endpoints_m"]), 2)
        self.assertIn("银栏", (scene.folder / "obstacle_map.svg").read_text(encoding="utf-8"))
