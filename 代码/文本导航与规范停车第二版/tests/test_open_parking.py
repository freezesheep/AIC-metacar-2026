"""园区规划回归。模拟地图与实采数据分开，所有场景均走离线接口。"""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import metacar
import numpy as np
from shapely import Point

import config
from control.safety import body
from control.speed import DriveLimits
from controller import navigate
from navigation.parking import parking_layout, plan_parking
from perception.instruction import parse_instruction
from perception.ocr import SignReader
from platform_api import observation
from replay import read_json
from tests.drive_model import CAPTURE, Inline, ModelScene
from tests.example import box, message

RUN = config.RUNS / "20261218_130808_106911"
BOARD = "100秒内找到并停入147培训基地停车区01号停车位，全程不得超过30km/h"


def campus(angle=0.0):
    msg = message(0, x=43, name="任意地图名称")
    p = msg.pose_gnss
    p.ori_z = angle
    h = -math.radians(angle)

    def xy(x, y):
        return (p.pos_x + x * math.cos(h) - y * math.sin(h),
                p.pos_y + x * math.sin(h) + y * math.cos(h))

    buildings = [
        dict(box("main", *xy(80, 0), 22, 55, angle), name="学术中心"),
        dict(box("side", *xy(-20, -32), 15, 21, angle), name="体育馆"),
        dict(box("other", *xy(-20, 32), 24, 25, angle), name="阅览室"),
    ]
    slot = msg.obstacles[0]
    slot.id, slot.ori_z = -1, angle
    slot.pos_x, slot.pos_y = xy(64, 0)
    slot.length, slot.width = 5.2, 2.8
    msg.obstacles = [slot]
    area = dict(box("area-937", *xy(64, 0), 5.2, 2.8, angle), type=0)
    task = parse_instruction("90秒内找到并停入学术中心停车区04号车位", buildings)
    return {"buildings": buildings, "regions": [area]}, observation(msg), msg, task


class OpenParkingTests(unittest.TestCase):
    def test_relative_pose_and_merged_geometry(self):
        for angle in (0, 38, 270):
            with self.subTest(angle=angle):
                ext, start, msg, task = campus(angle)
                msg.obstacles[0].pos_x += 0.08
                info = []
                course, path = plan_parking(ext, start, msg, task=task, diagnostics=info)
                self.assertEqual(course.layout, "open")
                self.assertEqual(course.selection["slot_number"], "04")
                self.assertEqual(course.selection["region_id"], "area-937")
                self.assertEqual(course.selection["sdk_slot_id"], "-1")
                self.assertEqual(len([e for e in info if e["event"] == "车位几何"]), 1)
                self.assertTrue(course.observed(msg))
                np.testing.assert_allclose(path.points[-1, :3], [64, 0, 0], atol=1e-6)
                msg.obstacles.clear()
                self.assertFalse(course.observed(msg))
                with self.assertRaisesRegex(ValueError, "实时车位"):
                    plan_parking(ext, start, msg, task=task)

    def test_mismatch_or_multiple_candidates_cannot_guess_number(self):
        ext, start, msg, task = campus()
        msg.obstacles[0].pos_y += 0.25
        with self.assertRaisesRegex(ValueError, "唯一"):
            plan_parking(ext, start, msg, task=task)
        msg.obstacles[0].pos_y -= 0.25
        second = msg.obstacles[0].model_copy(deep=True)
        second.pos_y += 10
        msg.obstacles.append(second)
        ext["regions"].append(dict(ext["regions"][0], id="area-2", pos_y=second.pos_y))
        with self.assertRaisesRegex(ValueError, "唯一"):
            plan_parking(ext, start, msg, task=task)

    def test_assigned_does_not_switch_while_empty_slot_can_reselect(self):
        ext, start, msg, task = campus()
        original, _ = plan_parking(ext, start, msg, task=task)
        parked = msg.obstacles[0].model_copy(deep=True)
        parked.type, parked.id = metacar.ObstacleType.CAR, 1208
        msg.obstacles.append(parked)
        with self.assertRaisesRegex(ValueError, "占用"):
            plan_parking(ext, start, msg, task=task, previous=original)
        msg.obstacles[0].pos_y += 10
        ext["regions"][0]["pos_y"] += 10
        with self.assertRaisesRegex(ValueError, "禁止切换"):
            plan_parking(ext, start, msg, task=task, previous=original)
        other = msg.obstacles[0].model_copy(deep=True)
        other.pos_y -= 10
        msg.obstacles.append(other)
        free, _ = plan_parking(ext, start, msg, task=parse_instruction("90秒内找到空的停车位停车"))
        self.assertAlmostEqual(free.bay.y, 10)

    def test_replan_from_current_pose_keeps_assigned_target_and_avoids_cone(self):
        ext, start, msg, task = campus()
        course, _ = plan_parking(ext, start, msg, task=task)
        msg.pose_gnss.pos_x += 6
        cone = Point(*course.site.frame.world(30, 0)).buffer(0.4)
        next_course, path = plan_parking(
            ext, start, msg, task=task, previous=course, world_obstacles=[cone]
        )
        self.assertEqual(next_course.selection["slot_number"], "04")
        np.testing.assert_allclose(path.points[0, :3], (6, 0, 0), atol=1e-6)
        np.testing.assert_allclose(path.points[-1, :2], (64, 0), atol=1e-6)
        local = next_course.site.frame.to_local_shape(cone)
        for row in path.points:
            self.assertGreaterEqual(body(next_course.site, row[:3]).distance(local), config.BODY_MARGIN_M)

    def test_restricted_zone_and_ambiguous_building(self):
        ext, start, msg, task = campus()
        ext["regions"].append(dict(ext["regions"][0], type=1))
        with self.assertRaisesRegex(ValueError, "受限|限制"):
            plan_parking(ext, start, msg, task=task)
        ext["regions"].pop()
        ext["buildings"].append(dict(ext["buildings"][0], id="twin", name="另一栋"))
        with self.assertRaisesRegex(ValueError, "归属"):
            plan_parking(ext, start, msg, task=task)

    def test_recorded_housing_maps_stay_on_original_branch(self):
        found = False
        for folder in config.RUNS.glob("*/static.json"):
            ext = read_json(folder)
            if len(ext.get("buildings", [])) != 8 or not (folder.parent / "opening.json").is_file():
                continue
            if not all("锦汇华庭" in b["name"] for b in ext["buildings"]):
                continue
            found = True
            start = read_json(folder.parent / "opening.json")
            self.assertEqual(parking_layout(ext, start), "residential")
        if not found:
            self.skipTest("缺少住宅实采地图")

    @unittest.skipUnless((RUN / "opening.json").is_file(), "缺少场景三实采")
    def test_scene_three_recorded_start_and_parking_route(self):
        ext = read_json(RUN / "static.json")
        start = read_json(RUN / "opening.json")
        msg = message(0)
        msg.pose_gnss = type(msg.pose_gnss).model_validate(start["pose_gnss"], by_name=True)
        msg.obstacles = [metacar.ObstacleInfo.model_validate(o, by_name=True) for o in start["obstacles"]]
        task = parse_instruction(BOARD, ext["buildings"])
        course, path = plan_parking(ext, start, msg, task=task)
        self.assertEqual(course.selection["building"], "147培训基地")
        self.assertEqual(course.selection["slot_number"], "01")
        self.assertAlmostEqual(course.selection["building_gap_m"], 2.2)
        self.assertEqual(course.reserved, [])
        np.testing.assert_allclose(path.points[0, :3], (0, 0, 0), atol=1e-6)
        np.testing.assert_allclose(
            course.site.frame.world(*path.points[-1, :2]), (198.7, -58), atol=1e-6
        )
        self.assertGreaterEqual(path.clearance, config.BODY_MARGIN_M)
        self.assertTrue(course.bay.contains_car(course.site, path.points[-1, :3]))
        self.assertEqual(course.selection["method"], "arc")
        self.assertLess(path.points[:, 4].min(), 0)
        self.assertGreater(path.points[:, 4].max(), 0)

    @unittest.skipUnless((RUN / "opening.json").is_file() and (CAPTURE / "static.json").is_file(),
                         "缺少场景三图像或离线模型基础采样")
    def test_recorded_board_and_map_with_simulated_motion(self):
        api = ModelScene("E", 1, missing=True)
        ext, start = read_json(RUN / "static.json"), read_json(RUN / "opening.json")
        api.static.vla_extension = metacar.VLAExtension.model_validate(ext, by_name=True)
        api.msg.pose_gnss = type(api.msg.pose_gnss).model_validate(start["pose_gnss"], by_name=True)
        api.msg.obstacles = [metacar.ObstacleInfo.model_validate(o, by_name=True) for o in start["obstacles"]]
        api.heading = 0
        api.msg.scene_status.sub_scene_name = "任意名称"
        api.blank[:] = (216, 217, 218)
        photos = [cv2.imdecode(np.fromfile(f, np.uint8), 1) for f in sorted(RUN.glob("board_*.png"))]
        self.assertEqual(len(photos), 2)
        original = api.main_loop

        def frames():
            for msg, views in original():
                if api.steps <= 15:
                    views[0].frame = photos[int(api.steps >= 5)]
                yield msg, views

        api.main_loop = frames
        with TemporaryDirectory() as tmp, patch("controller.save_image", return_value="model.png"):
            folder = navigate(api, Path(tmp), DriveLimits(30, 5), SignReader(), executor=Inline())[-1]
            result = read_json(folder / "result.json")
            self.assertTrue((folder / "parking_candidates_01.json").is_file())
        self.assertEqual(len(api.texts), 1)
        self.assertEqual(result["task"]["ocr_text"], BOARD)
        self.assertTrue(result["parked"], result)
        self.assertTrue(result["parking"]["pose_check"]["inside"])
        self.assertTrue(result["parking"]["pose_check"]["precision_ok"])
        self.assertLess(result["last_pose"][0], 100)
        self.assertEqual(api.commands[-1].gear, metacar.GearMode.PARKING)
