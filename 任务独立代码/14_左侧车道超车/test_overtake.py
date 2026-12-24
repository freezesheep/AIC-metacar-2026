"""左侧车道超车路径、超车决策与离线闭环的单元测试（只使用标准库）。

运行：在 14_左侧车道超车 目录执行 ``python -m unittest -v test_overtake``。
"""

import math
import unittest

from overtake.controller import (
    ObservedVehicle,
    OvertakeController,
    OvertakeSettings,
    PolylinePath,
    VehicleState,
    route_has_lane_change,
)
from overtake.demo import (
    EGO_LENGTH_M,
    EGO_WIDTH_M,
    LEAD_LENGTH_M,
    LEAD_WIDTH_M,
    _simulate,
    _straight_path,
)
from overtake.metacar_runner import _build_path


def _ego(station_m: float = 0.0, speed_mps: float = 4.0) -> VehicleState:
    return VehicleState(station_m, 0.0, 0.0, speed_mps, EGO_LENGTH_M, EGO_WIDTH_M)


def _vehicle(vehicle_id: int, station_m: float, lateral_m: float = 0.0,
             speed_mps: float = 2.5) -> ObservedVehicle:
    return ObservedVehicle(
        id=vehicle_id, x=station_m, y=lateral_m, yaw_rad=0.0,
        vx_mps=speed_mps, vy_mps=0.0,
        length_m=LEAD_LENGTH_M, width_m=LEAD_WIDTH_M,
    )


class PolylinePathTest(unittest.TestCase):
    def test_straight_projection(self) -> None:
        path = PolylinePath([(0.0, 0.0), (10.0, 0.0)])
        left = path.project(3.0, 1.0)
        self.assertAlmostEqual(left.station_m, 3.0, places=6)
        self.assertAlmostEqual(left.lateral_m, 1.0, places=6)
        self.assertAlmostEqual(path.project(3.0, -1.0).lateral_m, -1.0, places=6)

    def test_fillet_replaces_sharp_corner_with_arc(self) -> None:
        raw = PolylinePath([(0.0, 0.0), (30.0, 0.0), (30.0, 30.0)])
        smooth = raw.fillet_corners(10.0)
        self.assertGreater(len(smooth.points), len(raw.points))
        self.assertLess(smooth.max_abs_turn(), math.radians(10.0))
        self.assertAlmostEqual(smooth.length_m, 20.0 + math.pi * 10.0 / 2.0
                               + 20.0, delta=0.2)

    def test_route_uses_full_path_when_endpoints_match(self) -> None:
        route = [(0.0, 0.0), (40.0, 0.0)]
        path = PolylinePath.from_route(route, (0.0, 0.0), (40.0, 0.0),
                                       fillet_radius_m=None)
        self.assertAlmostEqual(path.length_m, 40.0, places=6)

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


class SettingsTest(unittest.TestCase):
    def test_time_limit_is_at_most_200_seconds(self) -> None:
        OvertakeSettings(time_limit_s=200.0)
        with self.assertRaises(ValueError):
            OvertakeSettings(time_limit_s=200.1)

    def test_finish_zone_must_cover_braking_distance(self) -> None:
        with self.assertRaises(ValueError):
            OvertakeSettings(cruise_speed_kmh=50.0, finish_zone_m=24.0)

    def test_lane_geometry_is_validated(self) -> None:
        with self.assertRaises(ValueError):
            OvertakeSettings(lane_width_m=1.0)
        with self.assertRaises(ValueError):
            OvertakeSettings(lane_change_length_m=5.0)
        with self.assertRaises(ValueError):
            OvertakeSettings(trigger_center_gap_m=10.0)

    def test_default_settings_are_valid(self) -> None:
        settings = OvertakeSettings()
        self.assertGreater(settings.finish_zone_m,
                           settings.cruise_speed_mps ** 2
                           / (2.0 * settings.finish_decel_mps2))


class OffsetProfileTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = OvertakeSettings()
        self.path = _straight_path(200.0)
        self.controller = OvertakeController(self.path, self.settings)

    def test_offset_ramps_out_and_stays(self) -> None:
        self.controller.shift_out_start = 50.0
        self.assertAlmostEqual(self.controller._offset_at(49.0), 0.0)
        self.assertAlmostEqual(
            self.controller._offset_at(60.0), self.settings.lane_width_m / 2.0
        )
        self.assertAlmostEqual(
            self.controller._offset_at(70.0), self.settings.lane_width_m
        )
        self.assertAlmostEqual(
            self.controller._offset_at(100.0), self.settings.lane_width_m
        )

    def test_offset_returns_to_zero(self) -> None:
        self.controller.shift_out_start = 50.0
        self.controller.shift_back_start = 120.0
        self.assertAlmostEqual(
            self.controller._offset_at(120.0), self.settings.lane_width_m
        )
        self.assertAlmostEqual(
            self.controller._offset_at(130.0), self.settings.lane_width_m / 2.0
        )
        self.assertAlmostEqual(self.controller._offset_at(140.0), 0.0)

    def test_aborting_mid_shift_keeps_offset_continuous(self) -> None:
        self.controller.shift_out_start = 50.0
        self.controller.shift_back_start = 60.0
        before = self.controller._offset_at(59.999)
        after = self.controller._offset_at(60.001)
        self.assertAlmostEqual(before, after, delta=0.01)
        self.assertAlmostEqual(self.controller._offset_at(80.0), 0.0)

    def test_no_offset_when_route_already_changes_lane(self) -> None:
        controller = OvertakeController(self.path, self.settings,
                                        auto_lane_offset=False)
        controller.shift_out_start = 50.0
        self.assertEqual(controller._offset_at(70.0), 0.0)


class DecisionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = OvertakeSettings()
        self.path = _straight_path(200.0)
        self.controller = OvertakeController(self.path, self.settings)

    def test_slow_lead_triggers_left_lane_change(self) -> None:
        self.controller.update(_ego(0.0), 0.0, 0.05, (_vehicle(2, 25.0),))
        command = self.controller.update(
            _ego(0.0), 0.35, 0.05, (_vehicle(2, 25.0),)
        )
        self.assertEqual(command.stage, "变道")
        self.assertTrue(command.left_blinker)
        self.assertIsNotNone(self.controller.shift_out_start)

    def test_occupied_left_lane_blocks_overtake(self) -> None:
        command = self.controller.update(
            _ego(0.0), 0.0, 0.05,
            (_vehicle(2, 25.0), _vehicle(3, 20.0, lateral_m=3.5)),
        )
        self.assertEqual(command.stage, "跟车")

    def test_right_lane_vehicle_does_not_block_overtake(self) -> None:
        obstacles = (_vehicle(2, 25.0), _vehicle(3, 20.0, lateral_m=-3.5))
        self.controller.update(_ego(0.0), 0.0, 0.05, obstacles)
        self.controller.update(_ego(0.0), 0.35, 0.05, obstacles)
        self.assertEqual(self.controller.stage, "变道")

    def test_close_lead_limits_target_speed(self) -> None:
        command = self.controller.update(
            _ego(0.0, speed_mps=5.0), 0.0, 0.05,
            (_vehicle(2, 10.0), _vehicle(3, 15.0, lateral_m=3.5)),
        )
        self.assertEqual(command.stage, "跟车")
        self.assertLess(command.target_speed_mps,
                        self.settings.cruise_speed_mps)

    def test_obstacle_in_left_lane_aborts_pass(self) -> None:
        self.controller.stage = "超车"
        self.controller.shift_out_start = 0.0
        command = self.controller.update(
            _ego(30.0, speed_mps=5.5), 1.0, 0.05,
            (_vehicle(2, 10.0), _vehicle(3, 42.0, lateral_m=3.5, speed_mps=1.0)),
        )
        self.assertEqual(command.stage, "返回")
        self.assertLess(command.target_speed_mps,
                        self.settings.cruise_speed_mps)

    def test_return_starts_after_passing_lead(self) -> None:
        self.controller.stage = "超车"
        self.controller.shift_out_start = 0.0
        self.controller.last_lead_station = 30.0
        self.controller.last_lead_time = 2.0
        command = self.controller.update(
            _ego(55.0, speed_mps=5.5), 3.0, 0.05, (),
        )
        self.assertEqual(command.stage, "返回")
        self.assertIsNotNone(self.controller.shift_back_start)

    def test_return_completes_back_to_follow(self) -> None:
        self.controller.stage = "返回"
        self.controller.shift_out_start = 0.0
        self.controller.shift_back_start = 60.0
        command = self.controller.update(
            _ego(90.0, speed_mps=5.5), 5.0, 0.05, (),
        )
        self.assertEqual(command.stage, "跟车")
        self.assertEqual(command.offset_m, 0.0)

    def test_timeout_brakes_with_ramp(self) -> None:
        command = self.controller.update(
            _ego(0.0), self.settings.time_limit_s, 0.05, (),
        )
        self.assertEqual(command.phase, "超时")
        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)
        for _ in range(20):
            command = self.controller.update(
                _ego(0.0), self.settings.time_limit_s + 0.05, 0.05, (),
            )
        self.assertAlmostEqual(
            command.brake, self.settings.stop_brake_max, places=6
        )

    def test_finish_envelope_is_continuous(self) -> None:
        boundary = (self.settings.cruise_speed_mps ** 2
                    / (2.0 * self.settings.finish_decel_mps2)
                    + self.settings.stop_margin_m)
        just_outside, _, _ = self.controller._target_speed(
            station_m=self.path.length_m - boundary - 0.01,
            remaining_m=boundary + 0.01,
            speed=self.settings.cruise_speed_mps,
        )
        just_inside, _, _ = self.controller._target_speed(
            station_m=self.path.length_m - boundary + 0.01,
            remaining_m=boundary - 0.01,
            speed=self.settings.cruise_speed_mps,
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


def _simulate_short_scene(settings: OvertakeSettings) -> dict:
    """复现训练端 80 m 短场景：前车 11 km/h，15 s 后停在约 72 m。

    自车按平台实测上限 17.2 km/h 限速；用于验证终点前会提前回移，
    而不是一直留在左车道越过检查点。
    """
    path = _straight_path(80.0)
    controller = OvertakeController(path, settings)
    x = y = yaw = speed = 0.0
    lead_x = 26.7
    step_s = 0.05
    speed_cap_mps = 17.2 / 3.6
    min_clearance = math.inf
    collision = False
    return_remaining = None
    finish_s = None
    final_offset = None

    for tick in range(2000):
        elapsed = tick * step_s
        if elapsed < 15.0:
            lead_speed = 11.0 / 3.6
        elif elapsed < 16.0:
            lead_speed = max(0.0, 11.0 / 3.6 - 3.0556 * (elapsed - 15.0))
        else:
            lead_speed = 0.0
        lead = ObservedVehicle(
            id=2, x=lead_x, y=0.0, yaw_rad=0.0,
            vx_mps=lead_speed, vy_mps=0.0,
            length_m=LEAD_LENGTH_M, width_m=LEAD_WIDTH_M,
        )
        command = controller.update(
            VehicleState(x, y, yaw, speed, EGO_LENGTH_M, EGO_WIDTH_M),
            elapsed, step_s, (lead,),
        )
        if command.stage == "返回" and return_remaining is None:
            return_remaining = command.remaining_m
        if abs(lead_x - x) < 0.5 * (EGO_LENGTH_M + LEAD_LENGTH_M):
            clearance = abs(y) - 0.5 * (EGO_WIDTH_M + LEAD_WIDTH_M)
            min_clearance = min(min_clearance, clearance)
            if clearance <= 0.0:
                collision = True
        if command.remaining_m <= 0.0:
            finish_s = elapsed
            final_offset = abs(y)
            break

        acceleration = (
            300.0 * command.throttle
            - 20.0 * command.brake
            - (0.15 + 0.01 * speed)
        )
        new_speed = max(0.0, min(speed_cap_mps, speed + acceleration * step_s))
        front_angle = -0.70 * command.steering
        yaw += new_speed * math.tan(front_angle) / 2.7 * step_s
        x += new_speed * math.cos(yaw) * step_s
        y += new_speed * math.sin(yaw) * step_s
        speed = new_speed
        lead_x += lead_speed * step_s

    return {
        "finish_s": finish_s,
        "final_offset_m": final_offset,
        "return_remaining_m": return_remaining,
        "min_lateral_clearance_m": min_clearance,
        "collision": collision,
    }


class ClosedLoopTest(unittest.TestCase):
    def test_closed_loop_overtakes_and_returns(self) -> None:
        result = _simulate(OvertakeSettings(), _straight_path())
        self.assertIsNotNone(result)
        self.assertLess(result["finish_s"], 200.0)
        self.assertFalse(result["collision"])
        self.assertTrue(result["lead_passed"])
        self.assertLessEqual(result["peak_accel_mps2"], 5.0)
        self.assertLessEqual(result["final_offset_m"], 0.35)
        self.assertGreater(result["min_lateral_clearance_m"], 0.1)
        self.assertGreater(result["min_follow_gap_m"], 4.0)

    def test_short_scene_returns_before_finish(self) -> None:
        result = _simulate_short_scene(OvertakeSettings())
        self.assertIsNotNone(result["finish_s"])
        self.assertLess(result["finish_s"], 30.0)
        self.assertFalse(result["collision"])
        self.assertLess(result["final_offset_m"], 1.0)
        self.assertGreater(result["min_lateral_clearance_m"], 0.3)
        self.assertIsNotNone(result["return_remaining_m"])
        self.assertLess(result["return_remaining_m"], 6.0)


if __name__ == "__main__":
    unittest.main()
