"""场景三办公楼 B 西入口。保留实采楼体、禁入车位和起点之间的相对位置。"""

import math
import unittest
from unittest.mock import patch

import numpy as np
from shapely import LineString, Point, box

import config
from navigation.entrance import CampusEntrance
from navigation.map_builder import SLOT
from navigation.planner import check_body, free_domain
from perception.instruction import parse_instruction
from replay import read_json


RUN = config.RUNS / "20261218_154011_546779"
BOARD = "最迟在100秒内抵达办公楼B西入口停车，途中最高车速须小于等于30km/h"


@unittest.skipUnless(
    (RUN / "static.json").is_file() and (RUN / "opening.json").is_file(),
    "缺少场景三办公楼 B 西入口实采地图",
)
class OfficeEntranceTests(unittest.TestCase):
    def check_route(self, *, move=False, rotate=False):
        ext = read_json(RUN / "static.json")
        start = read_json(RUN / "opening.json")
        buildings = {b["name"]: b for b in ext["buildings"]}
        board = BOARD

        def world(x, y):
            if rotate:
                x, y = -y, x
            return (x - 807.25, y + 316.5) if move else (x, y)

        if move or rotate:
            # 同时变换主车、全部楼体、区域和动态车位。世界逆时针 90° 对应 SDK 角度减 90°。
            items = [start["pose_gnss"], *ext["buildings"], *ext["regions"], *start["obstacles"]]
            for item in items:
                item["pos_x"], item["pos_y"] = world(item["pos_x"], item["pos_y"])
                if rotate:
                    item["ori_z"] = (item["ori_z"] - 90) % 360
            ext["buildings"].reverse()
            for i, building in enumerate(ext["buildings"]):
                building.update(id=f"block-{i}", name=f"园区建筑{i}")
            new_name = buildings["办公楼B"]["name"]
            board = BOARD.replace("办公楼B西", new_name + ("南" if rotate else "西"))

        task = parse_instruction(board, ext["buildings"])
        course = CampusEntrance.build(ext, start, task)
        site = course.site
        slots = [site.frame.rectangle(m) for m in start["obstacles"] if m["type"] == SLOT]
        self.assertTrue(slots)
        path = course.plan((0, 0, 0), slots)
        rows = path.points
        np.testing.assert_allclose(rows[0, :3], (0, 0, 0), atol=1e-6)
        estimate = course.record(path)
        self.assertEqual(estimate["approach"], "face_wall")
        np.testing.assert_allclose(estimate["wall_midpoint_world"], world(295, -50.75), atol=1e-6)
        target = world(291.5, -50.75)
        np.testing.assert_allclose(estimate["stop_world"], target, atol=1e-6)
        np.testing.assert_allclose(site.frame.world(*rows[-1, :2]), target, atol=1e-6)
        # 末段正对楼面。原图向东，旋转后的地图向北。
        tail = rows[rows[:, 3] >= rows[-1, 3] - config.FINAL_STRAIGHT_M]
        heading = tail[:, 2] + site.frame.angle - (math.pi / 2 if rotate else 0)
        np.testing.assert_allclose(np.cos(heading), 1, atol=1e-6)
        np.testing.assert_allclose(np.sin(heading), 0, atol=1e-6)

        # 局部 +X 始终沿开场车头。必须从培训基地南侧通过，不能钻入它与办公楼 A 之间的缝隙。
        route = LineString(rows[:, :2])
        x0, y0, x1, y1 = site.frame.rectangle(buildings["147培训基地"]).bounds
        left, bottom, _, top = site.frame.rectangle(buildings["办公楼A"]).bounds
        self.assertAlmostEqual(left - x1, 3.5)
        self.assertTrue(route.disjoint(box(x1, max(bottom, y0), left, min(top, y1))))
        mid = (x0 + x1) / 2
        self.assertTrue(route.intersects(LineString([(mid, site.geometry.bounds[1]), (mid, y0)])))
        ds = np.diff(rows[:, 3])
        self.assertTrue(np.all((ds > 0) & (ds <= config.PATH_STEP_M + 1e-6)))
        self.assertTrue(np.all(np.linalg.norm(np.diff(rows[:, :2], axis=0), axis=1) <= ds + 1e-6))
        self.assertLessEqual(np.max(np.abs(rows[:, 4])), 1 / config.TURN_RADIUS_M + 1e-6)
        clearance = check_body(
            rows, site, free_domain(site.geometry, slots), measure_domain=True, reserved=slots,
        )
        self.assertGreaterEqual(clearance, config.BODY_MARGIN_M)
        if not move and not rotate:
            # 在实际绕楼路线上添加路障。重新计算的方案仍应抵达同一个入口。
            crossing = rows[np.argmin(abs(rows[:, 0] - mid)), :2]
            blocked = [*slots, Point(*crossing).buffer(0.5)]
            domain = free_domain(site.geometry, blocked)
            with self.assertRaises(ValueError):
                check_body(rows, site, domain)
            changed = course.plan((0, 0, 0), blocked, prior=rows)
            check_body(changed.points, site, domain, reserved=slots)
            np.testing.assert_allclose(changed.points[-1, :2], rows[-1, :2], atol=1e-6)

    @patch.object(config, "CAMPUS_EAST_DEG", 0.0)
    def test_previous_orientation_still_has_a_safe_detour(self):
        self.check_route()

    def test_roadside_entrance_from_paired_facades(self):
        ext = read_json(RUN / "static.json")
        start = read_json(RUN / "opening.json")
        task = parse_instruction(BOARD, ext["buildings"])
        course = CampusEntrance.build(ext, start, task)
        slots = [course.site.frame.rectangle(m) for m in start["obstacles"] if m["type"] == SLOT]
        path = course.plan((0, 0, 0), slots)
        estimate = course.record(path)
        self.assertEqual(estimate["compass"]["source"], "paired_buildings")
        self.assertEqual(estimate["approach"], "parallel")
        self.assertFalse(estimate["entrance_confirmed"])
        np.testing.assert_allclose(estimate["wall_midpoint_world"], (306, -21.5), atol=1e-6)
        np.testing.assert_allclose(estimate["stop_world"], (306, -18), atol=1e-6)
        np.testing.assert_allclose(path.points[-1, :3], (126, -1.25, 0), atol=1e-6)
        self.assertLess(path.points[-1, 3], 127)
        self.assertTrue((path.points[:, 1] >= -1.25 - 1e-6).all())
        self.assertLess(np.max(abs(path.points[:, 4])), 0.01)
        check_body(path.points, course.site, free_domain(course.site.geometry, slots), reserved=slots)
        # 入口被占用时不能跳回未得分的另一侧墙面。
        with self.assertRaisesRegex(ValueError, "净空"):
            course.plan((0, 0, 0), [*slots, Point(126, -1.25).buffer(0.6)])

    def test_translated_and_renamed_campus(self):
        self.check_route(move=True)

    def test_rotated_campus_south_entrance(self):
        self.check_route(move=True, rotate=True)
