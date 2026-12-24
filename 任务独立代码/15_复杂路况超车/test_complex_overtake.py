"""复杂路况超车的车道规划、状态机与离线闭环测试（只使用标准库）。

运行：在 15_复杂路况超车 目录执行
``python -m unittest -v test_complex_overtake``。
"""

import unittest
from types import SimpleNamespace

from complex_overtake.controller import (
    ComplexOvertakeController,
    ComplexOvertakeSettings,
    ObservedVehicle,
    PolylinePath,
    VehicleState,
    route_has_lane_change,
)
from complex_overtake.demo import (
    EGO_LENGTH_M,
    EGO_WIDTH_M,
    LANE_WIDTH_M,
    PASS_OFFSET_M,
    _simulate,
    _straight_path,
)
from complex_overtake.lanes import plan_lanes
from complex_overtake.metacar_runner import _build_path


def _ego(station_m: float = 0.0, speed_mps: float = 4.0) -> VehicleState:
    return VehicleState(station_m, 0.0, 0.0, speed_mps,
                        EGO_LENGTH_M, EGO_WIDTH_M)


def _vehicle(vehicle_id: int, station_m: float, lateral_m: float = 0.0,
             speed_mps: float = 2.5, length_m: float = 4.5) -> ObservedVehicle:
    return ObservedVehicle(
        id=vehicle_id, x=station_m, y=lateral_m, yaw_rad=0.0,
        vx_mps=speed_mps, vy_mps=0.0,
        length_m=length_m, width_m=1.8,
    )


def _lane(lane_id: str, lateral_m: float, left_id: str,
          reverse: bool = False) -> SimpleNamespace:
    points = [(0.0, lateral_m), (100.0, lateral_m)]
    if reverse:
        points.reverse()
    return SimpleNamespace(
        id=lane_id,
        width=LANE_WIDTH_M,
        left_lane_id=left_id,
        right_lane_id="",
        path_points=[SimpleNamespace(x=x, y=y) for x, y in points],
    )


def _controller(pass_offset_m: float = PASS_OFFSET_M,
                length_m: float = 300.0) -> ComplexOvertakeController:
    return ComplexOvertakeController(
        _straight_path(length_m), ComplexOvertakeSettings(),
        pass_offset_m=pass_offset_m, return_offset_m=0.0,
    )


class PolylinePathTest(unittest.TestCase):
    def test_straight_projection(self) -> None:
        path = PolylinePath([(0.0, 0.0), (10.0, 0.0)])
        left = path.project(3.0, 1.0)
        self.assertAlmostEqual(left.station_m, 3.0, places=6)
        self.assertAlmostEqual(left.lateral_m, 1.0, places=6)
        self.assertAlmostEqual(path.project(3.0, -1.0).lateral_m, -1.0, places=6)

    def test_route_is_trimmed_to_start_and_end(self) -> None:
        route = [(0.0, 0.0), (50.0, 0.0)]
        path = PolylinePath.from_route(route, (10.0, 0.0), (20.0, 0.0),
                                       fillet_radius_m=None)
        self.assertAlmostEqual(path.length_m, 10.0, places=6)

    def test_route_can_be_reversed(self) -> None:
        route = [(40.0, 0.0), (0.0, 0.0)]
        path = PolylinePath.from_route(route, (0.0, 0.0), (40.0, 0.0),
                                       fillet_radius_m=None)
        self.assertEqual(path.points[0], (0.0, 0.0))
        self.assertAlmostEqual(path.length_m, 40.0, places=6)

    def test_hairpin_route_is_rejected(self) -> None:
        route = [(0.0, 0.0), (20.0, 0.0), (0.0, 0.2)]
        with self.assertRaises(ValueError):
            PolylinePath.from_route(route, (0.0, 0.0), (0.0, 0.2),
                                    fillet_radius_m=None)


class RouteLaneChangeTest(unittest.TestCase):
    @staticmethod
    def _weave_route() -> list[tuple[float, float]]:
        points = [(0.0, 0.0)]
        for x in range(5, 51, 5):
            points.append((float(x), 0.0))
        for step in range(1, 9):
            progress = step / 8.0
            blend = progress * progress * (3.0 - 2.0 * progress)
            points.append((50.0 + 20.0 * progress, 3.5 * blend))
        for x in range(75, 121, 5):
            points.append((float(x), 3.5))
        return points

    def test_straight_route_has_no_lane_change(self) -> None:
        path = PolylinePath([(0.0, 0.0), (100.0, 0.0)])
        self.assertFalse(route_has_lane_change(path))

    def test_weaving_route_is_detected(self) -> None:
        path = PolylinePath.from_route(
            self._weave_route(), (0.0, 0.0), (120.0, 3.5),
            fillet_radius_m=None,
        )
        self.assertTrue(route_has_lane_change(path))

    def test_turning_route_is_not_treated_as_lane_change(self) -> None:
        path = PolylinePath.from_route(
            [(0.0, 0.0), (50.0, 0.0), (50.0, 50.0)],
            (0.0, 0.0), (50.0, 50.0), fillet_radius_m=None,
        )
        self.assertFalse(route_has_lane_change(path))

    def test_rightward_lane_change_is_not_overtake_route(self) -> None:
        path = PolylinePath.from_route(
            [(0.0, 0.0), (30.0, 0.0), (50.0, -1.75),
             (70.0, -3.5), (100.0, -3.5)],
            (0.0, 0.0), (100.0, -3.5), fillet_radius_m=None,
        )
        self.assertFalse(route_has_lane_change(path))


class LanePlanTest(unittest.TestCase):
    def setUp(self) -> None:
        self.bottom = _lane("1", 0.0, "2")
        self.middle = _lane("2", LANE_WIDTH_M, "3")
        self.top = _lane("3", PASS_OFFSET_M, "")
        self.roads = [SimpleNamespace(lanes=[self.bottom, self.middle, self.top])]
        self.path = PolylinePath([(0.0, 0.0), (100.0, 0.0)])

    def test_three_lanes_plan_two_lane_shift(self) -> None:
        plan = plan_lanes(self.roads, (0.0, 0.0), (100.0, 0.0), self.path)
        self.assertEqual(plan.left_lane_count, 2)
        self.assertAlmostEqual(plan.high_speed_offset_m, PASS_OFFSET_M, places=6)
        self.assertAlmostEqual(plan.return_offset_m, 0.0, places=6)
        self.assertEqual(plan.high_speed_lane_id, "3")
        self.assertAlmostEqual(plan.lane_width_m, LANE_WIDTH_M, places=6)

    def test_oncoming_lane_is_not_counted(self) -> None:
        oncoming = _lane("3", PASS_OFFSET_M, "", reverse=True)
        roads = [SimpleNamespace(lanes=[self.bottom, self.middle, oncoming])]
        plan = plan_lanes(roads, (0.0, 0.0), (100.0, 0.0), self.path)
        self.assertEqual(plan.left_lane_count, 1)
        self.assertAlmostEqual(plan.high_speed_offset_m, LANE_WIDTH_M, places=6)

    def test_start_in_middle_lane_only_shifts_one_lane(self) -> None:
        path = PolylinePath([(0.0, LANE_WIDTH_M), (100.0, LANE_WIDTH_M)])
        plan = plan_lanes(self.roads, (0.0, LANE_WIDTH_M),
                          (100.0, LANE_WIDTH_M), path)
        self.assertEqual(plan.left_lane_count, 1)
        self.assertAlmostEqual(plan.high_speed_offset_m, LANE_WIDTH_M, places=6)
        self.assertAlmostEqual(plan.return_offset_m, 0.0, places=6)

    def test_start_in_high_speed_lane_needs_no_shift(self) -> None:
        path = PolylinePath([(0.0, PASS_OFFSET_M), (100.0, PASS_OFFSET_M)])
        plan = plan_lanes(self.roads, (0.0, PASS_OFFSET_M),
                          (100.0, PASS_OFFSET_M), path)
        self.assertEqual(plan.left_lane_count, 0)
        self.assertEqual(plan.high_speed_offset_m, 0.0)
        self.assertEqual(plan.source, "起点已在最左侧高速车道")

    def test_road_center_path_keeps_start_lane_offset(self) -> None:
        # 平台路线若给的是道路中心线（中间车道），起点仍在低速车道，
        # 控制器需要先沿 -3.5 m 行驶，而不是被拉到中间车道。
        center_path = PolylinePath(
            [(0.0, LANE_WIDTH_M), (100.0, LANE_WIDTH_M)]
        )
        plan = plan_lanes(self.roads, (0.0, 0.0), (100.0, 0.0), center_path)
        self.assertAlmostEqual(plan.start_offset_m, -LANE_WIDTH_M, places=6)
        self.assertAlmostEqual(plan.high_speed_offset_m, LANE_WIDTH_M, places=6)
        self.assertAlmostEqual(plan.return_offset_m, -LANE_WIDTH_M, places=6)

    def test_no_roads_falls_back_to_one_lane(self) -> None:
        plan = plan_lanes([], (0.0, 0.0), (100.0, 0.0), self.path)
        self.assertEqual(plan.left_lane_count, 1)
        self.assertAlmostEqual(plan.high_speed_offset_m, LANE_WIDTH_M, places=6)


class SettingsTest(unittest.TestCase):
    def test_time_limit_is_at_most_200_seconds(self) -> None:
        ComplexOvertakeSettings(time_limit_s=200.0)
        with self.assertRaises(ValueError):
            ComplexOvertakeSettings(time_limit_s=200.1)

    def test_finish_zone_must_cover_braking_distance(self) -> None:
        with self.assertRaises(ValueError):
            ComplexOvertakeSettings(cruise_speed_kmh=50.0, finish_zone_m=24.0)

    def test_lane_geometry_is_validated(self) -> None:
        with self.assertRaises(ValueError):
            ComplexOvertakeSettings(lane_width_m=1.0)
        with self.assertRaises(ValueError):
            ComplexOvertakeSettings(lane_change_length_m=10.0)
        with self.assertRaises(ValueError):
            ComplexOvertakeSettings(trigger_center_gap_m=10.0)

    def test_default_settings_are_valid(self) -> None:
        settings = ComplexOvertakeSettings()
        self.assertGreater(settings.finish_zone_m,
                           settings.cruise_speed_mps ** 2
                           / (2.0 * settings.finish_decel_mps2))


class OffsetProfileTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = ComplexOvertakeSettings()
        self.controller = _controller()

    def test_offset_ramps_out_and_stays(self) -> None:
        self.controller.shift_out_start = 50.0
        self.assertAlmostEqual(self.controller._offset_at(49.0), 0.0)
        self.assertAlmostEqual(
            self.controller._offset_at(66.0), PASS_OFFSET_M / 2.0
        )
        self.assertAlmostEqual(
            self.controller._offset_at(82.0), PASS_OFFSET_M
        )
        self.assertAlmostEqual(
            self.controller._offset_at(120.0), PASS_OFFSET_M
        )

    def test_offset_returns_to_zero(self) -> None:
        self.controller.shift_out_start = 50.0
        self.controller.shift_back_start = 120.0
        self.assertAlmostEqual(
            self.controller._offset_at(120.0), PASS_OFFSET_M
        )
        self.assertAlmostEqual(
            self.controller._offset_at(136.0), PASS_OFFSET_M / 2.0
        )
        self.assertAlmostEqual(self.controller._offset_at(152.0), 0.0)

    def test_start_offset_applies_before_shift(self) -> None:
        controller = ComplexOvertakeController(
            _straight_path(300.0), ComplexOvertakeSettings(),
            pass_offset_m=LANE_WIDTH_M, return_offset_m=-LANE_WIDTH_M,
            start_offset_m=-LANE_WIDTH_M,
        )
        self.assertAlmostEqual(controller._offset_at(0.0), -LANE_WIDTH_M)
        lead = controller._select_lane_lead(
            0.0, controller.start_offset_m, 1.9,
            (_vehicle(2, 30.0, lateral_m=-LANE_WIDTH_M, speed_mps=2.0),),
        )
        self.assertIsNotNone(lead)

    def test_offset_is_continuous_at_shift_ends(self) -> None:
        self.controller.shift_out_start = 50.0
        before = self.controller._offset_at(82.0 - 1e-3)
        after = self.controller._offset_at(82.0 + 1e-3)
        self.assertAlmostEqual(before, after, delta=1e-3)
        self.controller.shift_back_start = 150.0
        before = self.controller._offset_at(150.0 - 1e-3)
        after = self.controller._offset_at(150.0 + 1e-3)
        self.assertAlmostEqual(before, after, delta=1e-3)


class DecisionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.controller = _controller()

    def _observe(self, obstacles, elapsed: float = 0.35) -> None:
        self.controller.update(_ego(0.0), 0.0, 0.05, obstacles)
        self.controller.update(_ego(0.0), elapsed, 0.05, obstacles)

    def test_clear_high_speed_lane_starts_shift(self) -> None:
        self._observe((_vehicle(2, 30.0, speed_mps=2.0),))
        self.assertEqual(self.controller.stage, "变道")
        self.assertTrue(self.controller.shift_out_start is not None)

    def test_middle_lane_car_blocks_shift(self) -> None:
        self._observe((
            _vehicle(2, 30.0, speed_mps=2.0),
            _vehicle(3, 10.0, lateral_m=LANE_WIDTH_M, speed_mps=2.0),
        ))
        self.assertEqual(self.controller.stage, "跟车")

    def test_target_lane_car_alongside_blocks_shift(self) -> None:
        self._observe((
            _vehicle(2, 30.0, speed_mps=2.0),
            _vehicle(3, 2.0, lateral_m=PASS_OFFSET_M, speed_mps=2.0),
        ))
        self.assertEqual(self.controller.stage, "跟车")

    def test_far_lead_does_not_trigger_shift(self) -> None:
        self._observe((_vehicle(2, 80.0, speed_mps=2.0),))
        self.assertEqual(self.controller.stage, "跟车")

    def test_return_waits_for_pass_target(self) -> None:
        self.controller.stage = "超车"
        self.controller.shift_out_start = 0.0
        self.controller.pass_target_id = 2
        target = _vehicle(2, 30.0, speed_mps=2.0)
        self.controller.update(_ego(20.0, speed_mps=5.0), 2.0, 0.05,
                               (target,))
        self.assertEqual(self.controller.stage, "超车")
        self.controller.update(_ego(50.0, speed_mps=5.0), 3.0, 0.05,
                               (_vehicle(2, 30.0, speed_mps=2.0),))
        self.assertEqual(self.controller.stage, "返回")

    def test_force_return_compresses_near_finish(self) -> None:
        controller = _controller(length_m=200.0)
        controller.stage = "超车"
        controller.shift_out_start = 0.0
        controller.pass_target_id = 2
        controller.update(_ego(190.0, speed_mps=5.0), 10.0, 0.05, ())
        self.assertEqual(controller.stage, "返回")
        self.assertLessEqual(controller.shift_back_length, 9.0)
        self.assertGreaterEqual(controller.shift_back_length, 2.0)

    def test_timeout_brakes_with_ramp(self) -> None:
        command = self.controller.update(
            _ego(0.0), self.controller.settings.time_limit_s, 0.05, (),
        )
        self.assertEqual(command.phase, "超时")
        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)
        for _ in range(20):
            command = self.controller.update(
                _ego(0.0), self.controller.settings.time_limit_s + 0.05,
                0.05, (),
            )
        self.assertAlmostEqual(
            command.brake, self.controller.settings.stop_brake_max, places=6
        )

    def test_low_lane_pass_cap_limits_speed_before_shift(self) -> None:
        cap = self.controller._low_lane_pass_cap(
            0.0, (_vehicle(3, 10.0, lateral_m=LANE_WIDTH_M, speed_mps=3.0),)
        )
        self.assertIsNotNone(cap)
        self.assertLessEqual(cap, 3.0 - 0.6 + 1e-9)

    def test_no_pass_cap_inside_high_speed_lane(self) -> None:
        self.controller.shift_out_start = 0.0
        cap = self.controller._low_lane_pass_cap(
            60.0, (_vehicle(3, 70.0, lateral_m=LANE_WIDTH_M + 0.2,
                            speed_mps=2.0),)
        )
        self.assertIsNone(cap)

    def test_vehicle_beyond_path_end_is_ignored(self) -> None:
        with self.assertRaises(ValueError):
            self.controller._project_object(_vehicle(2, 320.0))
        self.assertEqual(self.controller._select_lane_lead(
            0.0, 0.0, 1.9, (_vehicle(2, 320.0),)
        ), None)

    def test_finish_envelope_is_continuous(self) -> None:
        settings = self.controller.settings
        boundary = (settings.cruise_speed_mps ** 2
                    / (2.0 * settings.finish_decel_mps2)
                    + settings.stop_margin_m)
        just_outside, _, _ = self.controller._target_speed(
            station_m=self.controller.path.length_m - boundary - 0.01,
            remaining_m=boundary + 0.01,
            speed=settings.cruise_speed_mps,
        )
        just_inside, _, _ = self.controller._target_speed(
            station_m=self.controller.path.length_m - boundary + 0.01,
            remaining_m=boundary - 0.01,
            speed=settings.cruise_speed_mps,
        )
        self.assertAlmostEqual(just_outside, just_inside, delta=0.01)


class BuildPathTest(unittest.TestCase):
    def test_route_is_preferred(self) -> None:
        path, source = _build_path(
            [(0.0, 0.0), (100.0, 0.0)], [], (0.0, 0.0), (100.0, 0.0)
        )
        self.assertEqual(source, "平台路线")
        self.assertAlmostEqual(path.length_m, 100.0, places=6)

    def test_trajectory_is_used_when_route_is_invalid(self) -> None:
        path, source = _build_path(
            [(0.0, 0.0)], [(0.0, 0.0), (50.0, 0.0)], (0.0, 0.0), (50.0, 0.0)
        )
        self.assertEqual(source, "推荐轨迹")
        self.assertAlmostEqual(path.length_m, 50.0, places=6)

    def test_straight_line_is_the_fallback(self) -> None:
        path, source = _build_path([], [], (0.0, 0.0), (80.0, 0.0))
        self.assertEqual(source, "起终点连线（兜底）")
        self.assertAlmostEqual(path.length_m, 80.0, places=6)


class ClosedLoopTest(unittest.TestCase):
    def test_three_lane_demo_overtakes_and_returns(self) -> None:
        result = _simulate(ComplexOvertakeSettings(), _straight_path())
        self.assertIsNotNone(result)
        self.assertLess(result["finish_s"], 200.0)
        self.assertFalse(result["collision"])
        self.assertGreaterEqual(result["lower_passes"], 1)
        self.assertEqual(result["low_lane_pass_violations"], 0)
        self.assertLessEqual(result["final_offset_m"], 0.5)
        self.assertGreater(result["min_lateral_clearance_m"], 0.1)
        self.assertLessEqual(result["peak_accel_mps2"], 5.0)
        self.assertGreaterEqual(result["min_y_m"], -0.75)
        self.assertLessEqual(result["max_y_m"], PASS_OFFSET_M + 0.75)
        self.assertTrue({"变道", "超车", "返回", "跟车"}
                        <= result["stages"])

    def test_short_scene_finishes_in_correct_lane(self) -> None:
        traffic = (
            (2, 80.0, 0.0, 8.0),
            (3, 140.0, 0.0, 9.0),
            (4, 60.0, LANE_WIDTH_M, 12.0),
            (5, 120.0, LANE_WIDTH_M, 12.0),
            (6, 30.0, PASS_OFFSET_M, 21.0),
            (7, 150.0, PASS_OFFSET_M, 19.0),
        )
        result = _simulate(ComplexOvertakeSettings(), _straight_path(180.0),
                           traffic)
        self.assertIsNotNone(result)
        self.assertLess(result["finish_s"], 200.0)
        self.assertFalse(result["collision"])
        self.assertEqual(result["low_lane_pass_violations"], 0)
        self.assertLessEqual(result["final_offset_m"], 1.5)
        self.assertGreater(result["min_lateral_clearance_m"], 0.1)


if __name__ == "__main__":
    unittest.main()
