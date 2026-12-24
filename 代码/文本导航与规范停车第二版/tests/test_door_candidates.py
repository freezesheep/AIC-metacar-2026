"""住宅单元门前的局部落点选择。路障均为人工叠加，末例复用采样的底图。"""

import math
import unittest
from types import SimpleNamespace

import numpy as np
from shapely import Point, box

import config
from control.safety import obstacles
from navigation.mission import Course
from navigation.planner import check_body, free_domain
from platform_api import observation
from replay import read_json
from tests.drive_model import CAPTURE, ModelScene
from tests.test_planning import synthetic


class DoorCandidateTests(unittest.TestCase):
    def check_route(self, original, selected, path, pose, shapes):
        self.assertEqual(selected.nominal_stop, original.nominal_stop)
        self.assertNotEqual(selected.stop_offset, (0, 0))
        self.assertLessEqual(max(map(abs, selected.stop_offset)) + 1.1, config.TARGET_SIZE_M / 2)
        np.testing.assert_allclose(path.points[0, :3], pose, atol=1e-6)
        np.testing.assert_allclose(path.points[-1, :2], (selected.stop_x, selected.stop_y), atol=1e-6)
        domain = free_domain(original.site.geometry, shapes)
        clearance = check_body(path.points, original.site, domain, measure_domain=True)
        self.assertGreaterEqual(clearance, config.BODY_MARGIN_M)
        self.assertLessEqual(abs(path.points[:, 4]).max(), 1 / config.TURN_RADIUS_M + 1e-8)

    def test_approach_from_either_side_of_both_buildings(self):
        for name, center in (("E", -66.), ("H", 66.)):
            for direction in (1, -1):
                with self.subTest(name=name, direction=direction):
                    # 从建筑物外侧接近时也必须有完整车身空间，故使用内侧单元。
                    original = Course(synthetic(target=name), center, 61.5)
                    pose = (center - direction * 12, 61.5, 0. if direction > 0 else math.pi)
                    static = [Point(center + direction, 61.5).buffer(.30)]
                    selected, path = original.plan_arrival(pose, static)
                    self.check_route(original, selected, path, pose, static)
                    self.assertLess(selected.stop_offset[0] * direction, 0)
                    self.assertAlmostEqual(selected.stop_offset[1], 0.)
                    self.assertEqual(original.stop_offset, (0., 0.))

    def test_lateral_adjustment_from_start_and_near_door(self):
        original = Course(synthetic(), 98., 61.5)
        static = [Point(*original.nominal_stop).buffer(.30)]
        for pose in ((0., 0., math.pi / 2), (86., 61.5, 0.)):
            with self.subTest(pose=pose):
                selected, path = original.plan_arrival(pose, static)
                self.check_route(original, selected, path, pose, static)
                self.assertLess(selected.stop_offset[1], -2.)
                self.assertGreater(abs(path.points[:, 4]).max(), 0.)

    def test_long_approach_after_detouring_to_opposite_side(self):
        for name, x, direction in (("E", -66., 1), ("H", 66., -1)):
            original = Course(synthetic(target=name), x, 61.5)
            yaw = 0. if direction > 0 else math.pi
            pose = (x - direction * 23, 61.5, yaw)
            obstacle_x = x - direction * 7
            static = [box(obstacle_x - .25, 61.25, obstacle_x + .25, 61.75)]
            selected, path = original.plan_arrival(pose, static)
            self.check_route(original, selected, path, pose, static)
            self.assertAlmostEqual(path.points[-1, 2], yaw)
            restored, straight = selected.plan_arrival(pose, [], prior=path.points)
            self.assertEqual(restored, original)
            self.assertAlmostEqual(straight.points[-1, 3], 23.)

    def test_replan_stays_bounded_and_returns_to_original_goal(self):
        original = Course(synthetic(), 98., 61.5)
        pose = (86., 61.5, 0.)
        static = [Point(99., 61.5).buffer(.30)]
        first, path = original.plan_arrival(pose, static)
        again, _ = first.plan_arrival(pose, static, prior=path.points)
        self.assertIs(first, again)
        # 再次改停的参考点必须仍是原单元门口。
        static = [Point(98., 61.5).buffer(.30)]
        changed, path = first.plan_arrival(pose, static, prior=path.points)
        self.check_route(original, changed, path, pose, static)
        self.assertNotEqual(first.stop_offset, changed.stop_offset)
        restored, _ = changed.plan_arrival(pose, [], prior=path.points)
        self.assertEqual(restored, original)

    def test_temporary_occupancy_and_slot_do_not_authorize_an_offset(self):
        original = Course(synthetic(), 98., 61.5)
        pose = (86., 61.5, 0.)
        item = Point(*original.nominal_stop).buffer(.3)
        with self.assertRaises(ValueError):
            original.plan_arrival(pose, [], temporary=[item])
        original.site.outer.append(("slot", item))
        with self.assertRaises(ValueError):
            original.plan_arrival(pose, [item])
        selected, _ = original.plan_arrival(pose, [Point(65., 61.).buffer(.3)])
        self.assertIs(selected, original)

    def test_no_solution_does_not_leave_target_area(self):
        original = Course(synthetic(), 98., 61.5)
        with self.assertRaisesRegex(ValueError, "目标区内"):
            original.plan_arrival((86., 61.5, 0.), [box(94., 57.5, 102., 65.5)])
        with self.assertRaisesRegex(ValueError, "目标区内"):
            original.plan_arrival((86., 61.5, 0.), [Point(98., 61.5).buffer(.3)],
                                  temporary=[box(94., 57.5, 102., 65.5)])

    @unittest.skipUnless((CAPTURE / "static.json").is_file(), "缺少住宅训练样本")
    def test_shift_early_when_there_is_no_room_to_return_to_centerline(self):
        scene = ModelScene("G", 2, missing=True)
        original = Course.build(
            scene.static.vla_extension.model_dump(mode="json"), observation(scene.msg),
            SimpleNamespace(building_name=scene.block.name, building_id=scene.block.id, unit=2),
        )
        x, y = original.nominal_stop
        temporary = []
        fixed = obstacles(original.site, scene.msg, temporary=temporary)
        # 末段 4 m 之前还有一个路障。仅绕回原线的双横移轨迹无法通过。
        fixed.append(box(x - 7.25, y - .25, x - 6.75, y + .25))
        for dist, yaw in ((25., 0.), (21., .025), (18., -.03)):
            pose = (x - dist, y, yaw)
            selected, path = original.plan_arrival(pose, fixed, temporary=temporary)
            self.check_route(original, selected, path, pose, fixed + temporary)
            self.assertEqual(path.method, "door_shift")
            self.assertLess(selected.stop_offset[1], -2.)
            # 车头抵达障碍物前已经回正，余下直行并保持停车横向偏移。
            at_barrier = x - 7.25 - original.site.length / 2
            tail = path.points[path.points[:, 0] >= at_barrier]
            np.testing.assert_allclose(tail[:, 1], selected.stop_y, atol=1e-6)
            np.testing.assert_allclose(tail[:, 4], 0., atol=1e-6)

    def test_recorded_residential_map_with_simulated_obstruction(self):
        folder = config.RUNS / "20261223_131057_849426"
        if not all((folder / name).is_file() for name in ("static.json", "opening.json", "result.json")):
            self.skipTest("缺少住宅采样地图")
        task = SimpleNamespace(**read_json(folder / "result.json")["task"])
        original = Course.build(read_json(folder / "static.json"), read_json(folder / "opening.json"), task)
        x, y = original.nominal_stop
        pose = (x - 12, y, 0.)
        static = [Point(x + 1, y).buffer(.30)]
        selected, path = original.plan_arrival(pose, static)
        self.check_route(original, selected, path, pose, static)
