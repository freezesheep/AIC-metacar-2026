"""丁字路口通行的路径、路口识别、让行决策与离线闭环测试。"""

import math
import unittest

from junction.controller import (
    JunctionController,
    JunctionSettings,
    ObservedVehicle,
    PolylinePath,
    VehicleState,
    _Conflict,
)
from junction.demo import (
    EGO_LENGTH_M,
    EGO_WIDTH_M,
    _junction_path,
    _rect_overlap,
    _simulate,
)
from junction.metacar_runner import _build_path


def _vehicle(vehicle_id: int, x: float, y: float,
             vx: float = 0.0, vy: float = 0.0) -> ObservedVehicle:
    return ObservedVehicle(
        id=vehicle_id, x=x, y=y, yaw_rad=0.0,
        vx_mps=vx, vy_mps=vy,
        length_m=4.5, width_m=1.8,
    )


def _straight_path(length_m: float = 100.0) -> PolylinePath:
    return PolylinePath([(0.0, 0.0), (length_m, 0.0)], "测试直路")


def _left_turn_path() -> PolylinePath:
    # 从南侧支路左转进入主路西向车道。
    radius = 8.0
    points = [(-1.75, -80.0), (-1.75, -9.75)]
    center_x, center_y = -1.75 - radius, -9.75
    for index in range(1, 25):
        angle = 0.5 * math.pi * index / 24
        points.append((
            center_x + radius * math.cos(angle),
            center_y + radius * math.sin(angle),
        ))
    points.append((-140.0, -1.75))
    return PolylinePath(points, "左转测试路")


class PolylinePathTest(unittest.TestCase):
    def test_straight_projection(self) -> None:
        path = PolylinePath([(0.0, 0.0), (10.0, 0.0)])
        projection = path.project(3.0, 1.0)
        self.assertAlmostEqual(projection.station_m, 3.0, places=6)
        self.assertAlmostEqual(projection.lateral_m, 1.0, places=6)

    def test_route_is_trimmed(self) -> None:
        path = PolylinePath.from_route(
            [(0.0, 0.0), (50.0, 0.0)], (10.0, 0.0), (20.0, 0.0),
            fillet_radius_m=None,
        )
        self.assertAlmostEqual(path.length_m, 10.0, places=6)

    def test_route_can_be_reversed(self) -> None:
        path = PolylinePath.from_route(
            [(40.0, 0.0), (0.0, 0.0)], (0.0, 0.0), (40.0, 0.0),
            fillet_radius_m=None,
        )
        self.assertEqual(path.points[0], (0.0, 0.0))

    def test_hairpin_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PolylinePath.from_route(
                [(0.0, 0.0), (20.0, 0.0), (0.0, 0.2)],
                (0.0, 0.0), (0.0, 0.2), fillet_radius_m=None,
            )


class JunctionDetectionTest(unittest.TestCase):
    def test_right_turn_junction_is_found(self) -> None:
        controller = JunctionController(_junction_path(), JunctionSettings())
        self.assertIsNotNone(controller.junction_station)
        self.assertIsNotNone(controller.turn_entry_station)
        self.assertLess(controller.turn_entry_station,
                        controller.junction_station)
        self.assertLess(controller.yield_station,
                        controller.turn_entry_station)
        self.assertTrue(controller.turn_right)

    def test_straight_path_has_no_junction(self) -> None:
        controller = JunctionController(_straight_path(), JunctionSettings())
        self.assertIsNone(controller.junction_station)
        self.assertIsNone(controller.yield_station)

    def test_left_turn_direction_is_detected(self) -> None:
        controller = JunctionController(_left_turn_path(), JunctionSettings())
        self.assertIsNotNone(controller.junction_station)
        self.assertFalse(controller.turn_right)


class SettingsTest(unittest.TestCase):
    def test_time_limit_is_at_most_200(self) -> None:
        JunctionSettings(time_limit_s=200.0)
        with self.assertRaises(ValueError):
            JunctionSettings(time_limit_s=200.1)

    def test_junction_speed_must_be_below_cruise(self) -> None:
        with self.assertRaises(ValueError):
            JunctionSettings(junction_speed_kmh=25.0, cruise_speed_kmh=20.0)

    def test_yield_parameters_are_validated(self) -> None:
        with self.assertRaises(ValueError):
            JunctionSettings(yield_horizon_s=20.0)
        with self.assertRaises(ValueError):
            JunctionSettings(release_gap_m=2.0)
        with self.assertRaises(ValueError):
            JunctionSettings(yield_offset_m=1.0)

    def test_finish_zone_must_cover_braking_distance(self) -> None:
        with self.assertRaises(ValueError):
            JunctionSettings(cruise_speed_kmh=50.0, finish_zone_m=24.0)

    def test_default_settings_are_valid(self) -> None:
        settings = JunctionSettings()
        self.assertGreater(settings.finish_zone_m,
                           settings.cruise_speed_mps ** 2
                           / (2.0 * settings.finish_decel_mps2))


class ConflictTest(unittest.TestCase):
    def setUp(self) -> None:
        self.controller = JunctionController(_junction_path(),
                                             JunctionSettings())

    def test_crossing_vehicle_is_detected(self) -> None:
        conflict = self.controller._predict_conflict(
            60.0, 4.0, (_vehicle(2, -10.0, -1.75, vx=3.0),)
        )
        self.assertIsNotNone(conflict)
        self.assertEqual(conflict.vehicle_id, 2)

    def test_opposite_lane_vehicle_does_not_conflict(self) -> None:
        conflict = self.controller._predict_conflict(
            60.0, 4.0, (_vehicle(2, -10.0, 1.75, vx=3.0),)
        )
        self.assertIsNone(conflict)

    def test_same_lane_lead_is_not_a_crossing_conflict(self) -> None:
        conflict = self.controller._predict_conflict(
            60.0, 4.0, (_vehicle(2, 30.0, -1.75, vx=3.0),)
        )
        self.assertIsNone(conflict)

    def test_far_vehicle_does_not_conflict(self) -> None:
        conflict = self.controller._predict_conflict(
            60.0, 4.0, (_vehicle(2, -200.0, -1.75, vx=3.0),)
        )
        self.assertIsNone(conflict)

    def test_release_blocks_approaching_vehicle(self) -> None:
        self.assertTrue(self.controller._release_blocked(
            (_vehicle(2, 10.0, -1.75, vx=3.0),)
        ))

    def test_release_allows_vehicle_moving_away(self) -> None:
        self.assertFalse(self.controller._release_blocked(
            (_vehicle(2, 20.0, -1.75, vx=3.0),)
        ))

    def test_release_ignores_opposite_lane(self) -> None:
        self.assertFalse(self.controller._release_blocked(
            (_vehicle(2, 10.0, 1.75, vx=3.0),)
        ))

    def test_stopped_vehicle_near_junction_blocks_release(self) -> None:
        self.assertTrue(self.controller._release_blocked(
            (_vehicle(2, 10.0, -1.75),)
        ))


class YieldStateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.controller = JunctionController(_junction_path(),
                                             JunctionSettings())

    def test_conflict_near_yield_line_starts_yielding(self) -> None:
        station = self.controller.yield_station - 10.0
        self.controller.conflict = _Conflict(2, 3.0)
        self.controller.release_blocked = False
        self.controller._update_yield(station, 0.05)
        self.assertTrue(self.controller.yielding)

    def test_yielding_releases_after_clear_dwell(self) -> None:
        station = self.controller.yield_station - 10.0
        self.controller.yielding = True
        self.controller.conflict = None
        self.controller.release_blocked = False
        for _ in range(14):
            self.controller._update_yield(station, 0.05)
        self.assertFalse(self.controller.yielding)

    def test_vehicle_past_turn_entry_is_committed(self) -> None:
        self.controller.yielding = True
        self.controller.conflict = _Conflict(2, 1.0)
        self.controller._update_yield(
            self.controller.turn_entry_station + 2.0, 0.05
        )
        self.assertFalse(self.controller.yielding)

    def test_yield_target_speed_stops_before_line(self) -> None:
        self.controller.yielding = True
        station = self.controller.yield_station - 3.0
        target, _, _ = self.controller._target_speed(
            station, self.controller.path.length_m - station, 2.0
        )
        self.assertLessEqual(target, 2.5)
        station = self.controller.yield_station - 0.2
        target, _, _ = self.controller._target_speed(
            station, self.controller.path.length_m - station, 0.5
        )
        self.assertEqual(target, 0.0)

    def test_junction_approach_limits_speed(self) -> None:
        self.controller.yielding = False
        station = self.controller.junction_station - 10.0
        target, _, _ = self.controller._target_speed(
            station, self.controller.path.length_m - station, 5.0
        )
        self.assertLessEqual(target, self.controller.settings.junction_speed_mps + 1e-9)


class EmergencyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.controller = JunctionController(_junction_path(),
                                             JunctionSettings())

    def test_close_vehicle_triggers_emergency(self) -> None:
        station = 60.0
        x, y, heading = self.controller.path.point_at(station)
        state = VehicleState(x, y, heading, 2.0, EGO_LENGTH_M, EGO_WIDTH_M)
        obstacle_point = self.controller.path.point_at(station + 1.0)
        self.assertTrue(self.controller._emergency_conflict(
            state, (_vehicle(2, obstacle_point[0], obstacle_point[1]),)
        ))

    def test_far_vehicle_does_not_trigger_emergency(self) -> None:
        station = 60.0
        x, y, heading = self.controller.path.point_at(station)
        state = VehicleState(x, y, heading, 2.0, EGO_LENGTH_M, EGO_WIDTH_M)
        obstacle_point = self.controller.path.point_at(station + 10.0)
        self.assertFalse(self.controller._emergency_conflict(
            state, (_vehicle(2, obstacle_point[0], obstacle_point[1]),)
        ))


class FinishEnvelopeTest(unittest.TestCase):
    def test_finish_envelope_is_continuous(self) -> None:
        controller = JunctionController(_junction_path(), JunctionSettings())
        settings = controller.settings
        boundary = (settings.cruise_speed_mps ** 2
                    / (2.0 * settings.finish_decel_mps2)
                    + settings.stop_margin_m)
        just_outside, _, _ = controller._target_speed(
            controller.path.length_m - boundary - 0.01,
            boundary + 0.01, settings.cruise_speed_mps,
        )
        just_inside, _, _ = controller._target_speed(
            controller.path.length_m - boundary + 0.01,
            boundary - 0.01, settings.cruise_speed_mps,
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

    def test_no_straight_fallback_for_junction(self) -> None:
        with self.assertRaises(ValueError):
            _build_path([], [], (0.0, 0.0), (50.0, 0.0))


class DemoTurnTest(unittest.TestCase):
    def test_right_turn_path_has_expected_shape(self) -> None:
        path = _junction_path()
        start_x, start_y, start_heading = path.point_at(0.0)
        end_x, end_y, end_heading = path.point_at(path.length_m)
        self.assertAlmostEqual(start_x, 1.75, places=6)
        self.assertAlmostEqual(start_y, -80.0, places=6)
        self.assertAlmostEqual(start_heading, math.pi / 2.0, places=6)
        self.assertAlmostEqual(end_x, 140.0, places=6)
        self.assertAlmostEqual(end_y, -1.75, places=6)
        self.assertAlmostEqual(end_heading, 0.0, places=6)

    def test_obb_overlap(self) -> None:
        self.assertTrue(_rect_overlap(
            0.0, 0.0, 0.0, 4.6, 1.8,
            0.0, 0.0, math.pi / 2.0, 4.5, 1.8,
        ))
        self.assertFalse(_rect_overlap(
            0.0, 0.0, 0.0, 4.6, 1.8,
            0.0, 5.0, 0.0, 4.5, 1.8,
        ))


class ClosedLoopTest(unittest.TestCase):
    def test_demo_yields_and_finishes(self) -> None:
        result = _simulate(JunctionSettings(), _junction_path())
        self.assertIsNotNone(result)
        self.assertLess(result["finish_s"], 200.0)
        self.assertFalse(result["collision"])
        self.assertGreaterEqual(result["yield_events"], 1)
        self.assertTrue(result["junction_passed"])
        self.assertLessEqual(result["final_offset_m"], 1.0)
        self.assertGreater(result["min_center_distance_m"], 1.0)
        self.assertLessEqual(result["peak_accel_mps2"], 5.0)


if __name__ == "__main__":
    unittest.main()
