"""目标推算与规划测试。人工制造的几何场景和两轮真实输入分开检查。"""

import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from shapely import LineString, box

import config
from navigation.campus import Campus, Frame
from navigation.plan import analyze_plan
from navigation.planner import Planner, motion
from navigation.target import fit_front, locate, repeated_markers
from replay import load_plan, plan_digest


def synthetic(*, start=(0, 0), target="H", obstacles=()):
    buildings = []
    for name, x, y in zip("ABCDEFGH", [-82, -31, 31, 82] * 2, [38] * 4 + [74] * 4):
        buildings.append(
            {
                "name": name + "栋",
                "pos_x": x,
                "pos_y": y,
                "width": 18,
                "length": 49,
                "ori_z": 0,
                "id": name,
            }
        )
    sample = {
        "pose_gnss": {"pos_x": start[0], "pos_y": start[1], "ori_z": 270},
        "main_vehicle": {"id": 11, "width": 2.18, "length": 4.814},
        "obstacles": obstacles,
    }
    return Campus({"buildings": buildings, "regions": []}, [sample], target)


class PlanTests(unittest.TestCase):
    def test_pose_transform_rotation_and_oriented_rectangle(self):
        frame = Frame(40, 73, math.pi / 2)
        np.testing.assert_allclose(frame.world(2, 5), (35, 75))
        np.testing.assert_allclose(frame.local(35, 75), (2, 5))
        rect = frame.rectangle({"pos_x": 35, "pos_y": 75, "ori_z": 270, "length": 8, "width": 2})
        np.testing.assert_allclose(rect.bounds, (-2, 4, 6, 6))

    def test_marker_fit_is_from_pixels(self):
        c = synthetic()
        img = np.zeros((480, 640, 3), np.uint8)
        # 合成的每个单元距楼心 14 m，与实际采样使用不同的尺寸和像素比例。
        for x in [-68, -45, -17, 17, 45, 68]:
            u = 320 + x * 4
            cv2.rectangle(img, (u - 7, 222), (u + 6, 228), (0, 170, 245), -1)
        cam = {
            "position": {"x": 1.7, "y": 0},
            "image_width": 640,
            "intrinsic_matrix": [184, 0, 320],
        }
        fit = fit_front(c, cam, [img, img])
        self.assertAlmostEqual(fit["offset_m"], 14)
        self.assertAlmostEqual(fit["px_per_m"], 4)
        dest = {"building_name": "H栋", "unit": 2, "target_type": "entrance"}
        a, b = (locate(c, fit, dest, key) for key in ("left_first", "right_first"))
        self.assertEqual(locate(c, fit, dest), a)
        np.testing.assert_allclose(a["door"], (96, 65))
        np.testing.assert_allclose(b["door"], (68, 65))
        with self.assertRaises(ValueError):
            locate(c, fit, {**dest, "unit": None}, "left_first")
        with self.assertRaises(ValueError):
            locate(c, fit, {**dest, "building_name": "X栋"}, "left_first")

    def test_no_markers_no_guess(self):
        with self.assertRaises(ValueError):
            repeated_markers([np.zeros((480, 640, 3), np.uint8)] * 3)

    def test_unknown_never_becomes_free(self):
        c = synthetic()
        with self.assertRaisesRegex(ValueError, "核实"):
            Planner(c)
        c.verified = box(-5, -5, 5, 30)
        with self.assertRaises(ValueError):
            Planner(c).route((98, 61.5))

    def test_route_changes_with_start_and_target(self):
        for start, name, offset in [((1, -5), "G", 16), ((-1, -2), "F", -16), ((0, 1), "D", 16)]:
            with self.subTest(start=start, target=name):
                c = synthetic(start=start, target=name)
                goal = (c.target.x + offset, c.target.face - 3.5)
                path = Planner(c, hypothesis=True).route(goal)
                self.assertGreaterEqual(path.clearance, config.BODY_MARGIN_M)
                self.assertLess(math.dist(path.points[-1, :2], goal), config.GRID_M)
                np.testing.assert_allclose(path.points[0, :2], (0, 0))
                self.assertEqual(path.points[-1, 4], 0)

    def test_all_turns_land_on_grid_with_correct_heading(self):
        for h in range(8):
            for turn in (-1, 0, 1):
                m = motion(h, turn)
                last = m.points[-1]
                np.testing.assert_allclose(
                    last[:2], np.array((m.dx, m.dy)) * config.GRID_M, atol=1e-8
                )
                self.assertAlmostEqual(
                    math.remainder(last[2] - m.heading * math.pi / 4, 2 * math.pi), 0
                )
                self.assertLessEqual(np.max(np.abs(m.points[:, 4])), 1 / config.TURN_RADIUS_M)

    def test_blocked_entry_no_detour_through_unmapped_space(self):
        wall = {"type": 1, "id": 30, "pos_x": 0, "pos_y": 33, "length": 16, "width": 1, "ori_z": 0}
        c = synthetic(obstacles=[wall])
        with self.assertRaisesRegex(ValueError, "连通"):
            Planner(c, hypothesis=True).route((98, 61.5))

    def test_parked_car_forces_route_change(self):
        car = {
            "type": 1,
            "id": 50,
            "pos_x": 48,
            "pos_y": 61.5,
            "length": 5,
            "width": 2.2,
            "ori_z": 25,
        }
        empty = synthetic()
        with_car = synthetic(obstacles=[car])
        goal = (98, 61.5)
        first = Planner(empty, hypothesis=True).route(goal)
        new = Planner(with_car, hypothesis=True).route(goal)
        obstacle = with_car.outer[0][1]
        self.assertTrue(LineString(first.points[:, :2]).intersects(obstacle))
        self.assertGreater(LineString(new.points[:, :2]).distance(obstacle), with_car.radius)
        self.assertGreater(new.clearance, config.BODY_MARGIN_M)

    def test_replay_hides_outdated_plan(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            task = {"decision": "confirmed", "instruction": {"unit": 1}}
            meta = {"buildings": [1, 2]}
            data = {
                "input_sha256": plan_digest(meta, [], task),
                "status": "hypothesis_only",
                "routes": [{}],
            }
            (folder / "plan.json").write_text(json.dumps(data), encoding="utf8")
            warnings = []
            self.assertEqual(load_plan(folder, meta, [], task, warnings), data)
            self.assertIsNone(load_plan(folder, meta, [{"pose": 2}], task, warnings))
            task["instruction"]["unit"] = 2
            self.assertIsNone(load_plan(folder, meta, [], task, warnings))
            self.assertEqual(len(warnings), 2)


RUNS = {"20261217_212610_766951": ("19352", 2, 1), "20261217_213007_573986": ("19380", 1, -1)}


@unittest.skipUnless(
    all((config.CAPTURES / name / "ocr.json").is_file() for name in RUNS), "缺少本机实采或 OCR 文件"
)
class RealPlanTests(unittest.TestCase):
    def test_both_recordings_and_both_numbering_hypotheses(self):
        for folder, (building, unit, direction) in RUNS.items():
            c, report, sheets = analyze_plan(config.CAPTURES / folder)
            self.assertFalse(report["executable"])
            self.assertIsNone(report["verified_route"])
            self.assertEqual((report["building_id"], report["unit"]), (building, unit))
            self.assertEqual(len(report["marker_fit"]["markers"]), 6)
            self.assertGreaterEqual(report["marker_fit"]["stable_frames"], 9)
            self.assertLess(report["marker_fit"]["rms_px"], 1)
            self.assertTrue(16 < report["marker_fit"]["offset_m"] < 17.5)
            self.assertEqual(len(report["routes"]), 2)
            self.assertEqual(report["routes"][0]["order"], "left_first")
            self.assertAlmostEqual(report["gap_width_m"], 13.1)
            for a in report["routes"]:
                with self.subTest(folder=folder, order=a["order"]):
                    self.assertTrue(a["occluded_by"])
                    self.assertFalse(a["unit_confirmed"])
                    self.assertIsNotNone(a["sign_review"])
                    self.assertLessEqual(math.dist(a["sign_review"]["xy"], a["door"]), 14.0)
                    side = direction if a["order"] == "left_first" else -direction
                    self.assertGreater(side * (a["door_local"][0] - c.target.x), 0)
                    rows = np.array(sheets[a["order"]])
                    np.testing.assert_allclose(rows[0, :4], (0, 637, -3, 270))
                    ds = np.diff(rows[:, 0])
                    self.assertTrue(np.all((ds > 0) & (ds <= config.PATH_STEP_M + 1e-5)))
                    self.assertLessEqual(a["endpoint_error_m"], config.GRID_M / 2 + 1e-5)
                    self.assertGreaterEqual(a["last_straight_m"], config.FINAL_STRAIGHT_M - 0.125)
                    self.assertGreaterEqual(
                        a["known_clearance_lower_bound_m"], config.BODY_MARGIN_M
                    )
                    # 独立检查导出的顺时针角度、曲率和位移能否相互还原。
                    dtheta = np.diff(np.unwrap(-np.deg2rad(rows[:, 3])))
                    np.testing.assert_allclose(dtheta, ds * rows[1:, 4], atol=3e-6)
                    np.testing.assert_allclose(
                        np.linalg.norm(np.diff(rows[:, 1:3], axis=0), axis=1), ds, atol=3e-5
                    )
                    trace = LineString([c.frame.local(*p) for p in rows[:, 1:3]])
                    self.assertTrue(c.geometry.covers(trace))
                    self.assertGreater(trace.distance(c.blocked), c.radius + config.BODY_MARGIN_M)
