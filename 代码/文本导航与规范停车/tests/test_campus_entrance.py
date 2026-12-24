"""园区方向入口的方位、实采地图、车位保护和路障重规划。"""

import math
import unittest
from unittest.mock import patch

import numpy as np
from shapely import Point

import config
from navigation.entrance import CampusEntrance
from navigation.map_builder import SLOT
from navigation.planner import check_body, free_domain
from perception.instruction import parse_instruction
from replay import read_json
from tests.example import box

RUN = config.RUNS / "20261218_132947_206478"


def make_course(direction, angle=90, *, regions=(), markers=()):
    building = dict(box("target", 100, 80, 22, 40, angle), name="学术中心")
    ext = {"buildings": [building], "regions": regions}
    start = {
        "pose_gnss": {"pos_x": 51, "pos_y": 125, "ori_z": 37},
        "main_vehicle": {"length": 4.8, "width": 2.18},
        "obstacles": markers,
    }
    task = parse_instruction(f"80秒内抵达学术中心{direction}入口停车", [building])
    return CampusEntrance.build(ext, start, task)


class CampusEntranceTests(unittest.TestCase):
    def test_directions_in_world_frame_with_rotated_start_and_building(self):
        for direction, wall, normal in (
            ("东", (120, 80), (1, 0)), ("西", (80, 80), (-1, 0)),
            ("南", (100, 69), (0, -1)), ("北", (100, 91), (0, 1)),
        ):
            with self.subTest(direction=direction):
                course = make_course(direction)
                planned = course.record()
                self.assertEqual(planned["direction"], direction)
                np.testing.assert_allclose(planned["wall_midpoint_world"], wall, atol=1e-6)
                stop = np.array(wall) + config.DOOR_STANDOFF_M * np.array(normal)
                np.testing.assert_allclose(planned["stop_world"], stop, atol=1e-6)
                heading = course.tangent + course.site.frame.angle
                self.assertAlmostEqual(np.dot((math.cos(heading), math.sin(heading)), normal), 0)

    def test_oblique_wall_and_ambiguous_corner(self):
        course = make_course("东", 25)
        h = math.radians(25)
        expected = (100 + 11 * math.cos(h), 80 - 11 * math.sin(h))
        np.testing.assert_allclose(course.record()["wall_midpoint_world"], expected, atol=1e-6)
        with self.assertRaisesRegex(ValueError, "无法唯一定位"):
            make_course("北", 45)

    def test_face_wall_when_parallel_approaches_are_closed(self):
        buildings = [
            dict(box("office", 49, 0, 18, 44), name="科研楼"),
            dict(box("side1", 24, 11, 32, 12), name="北馆"),
            dict(box("side2", 24, -11, 32, 12), name="南馆"),
        ]
        start = {
            "pose_gnss": {"pos_x": 0, "pos_y": 0, "ori_z": 0},
            "main_vehicle": {"length": 4.814, "width": 2.18},
            "obstacles": [],
        }
        task = parse_instruction("80秒内抵达科研楼西入口停车", buildings)
        course = CampusEntrance.build({"buildings": buildings, "regions": []}, start, task)
        path = course.plan((0, 0, 0), [])
        self.assertEqual(course.record(path)["approach"], "face_wall")
        np.testing.assert_allclose(path.points[-1, :3], (36.5, 0, 0), atol=1e-6)
        self.assertGreaterEqual(path.clearance, config.BODY_MARGIN_M)
        with self.assertRaisesRegex(ValueError, "净空"):
            course.plan((0, 0, 0), [Point(37, 0).buffer(0.5)])

    def test_entrance_cannot_use_parking_area_or_initial_slot(self):
        area = dict(box("region", 76.5, 80, 5.2, 2.8), type=0)
        marker = {**area, "type": SLOT, "id": -1}
        for course in (make_course("西", regions=[area]), make_course("西", markers=[marker])):
            self.assertFalse(course.site.geometry.covers(Point(course.stop_x, course.stop_y)))
            with self.assertRaisesRegex(ValueError, "净空"):
                course.plan((0, 0, 0), [])

    @unittest.skipUnless((RUN / "opening.json").is_file() and (RUN / "static.json").is_file(),
                         "缺少场景三实采地图")
    @patch.object(config, "CAMPUS_EAST_DEG", 0.0)
    def test_original_axis_route_and_replanning_keep_the_gate_clear_of_the_slot(self):
        ext = read_json(RUN / "static.json")
        start = read_json(RUN / "opening.json")
        task = parse_instruction("100秒内到达147培训基地西入口停车", ext["buildings"])
        course = CampusEntrance.build(ext, start, task)
        site = course.site
        slots = [site.frame.rectangle(o) for o in start["obstacles"] if o["type"] == SLOT]
        self.assertTrue(slots)
        path = course.plan((0, 0, 0), slots)
        self.assertEqual(path.expanded, 0)
        self.assertAlmostEqual(path.points[-1, 3], 13.5 + 6.5 * math.pi / 2 + 29.5)
        np.testing.assert_allclose(path.points[-1, :3], (20, -36, -math.pi / 2), atol=1e-6)
        self.assertGreaterEqual(path.clearance, config.BODY_MARGIN_M)
        self.assertLessEqual(np.max(abs(path.points[:, 4])), 1 / config.TURN_RADIUS_M + 1e-6)

        # 右转后的原直道出现路障，重算时保持同一个入口，不允许改停相邻车位。
        i = int(np.argmin(np.abs(path.points[:, 1] + 7.5)))
        pose = path.points[i, :3]
        objects = [*slots, Point(20, -20).buffer(0.35)]
        domain = free_domain(site.geometry, objects)
        with self.assertRaises(ValueError):
            check_body(path.points[i:], site, domain)
        detour = course.plan(pose, objects, prior=path.points[i:])
        np.testing.assert_allclose(detour.points[0, :3], pose, atol=1e-6)
        np.testing.assert_allclose(detour.points[-1, :3], path.points[-1, :3], atol=1e-6)
        check_body(detour.points, site, domain, reserved=slots)
        with self.assertRaisesRegex(ValueError, "净空"):
            course.plan(pose, [*slots, Point(20, -36).buffer(0.5)], prior=path.points[i:])
