"""十字路口通行的信号灯、停止线、冲突与离线闭环测试。"""

import math
import unittest
from types import SimpleNamespace

from crossroad.controller import (
    CrossroadController,
    CrossroadSettings,
    ObservedVehicle,
    PolylinePath,
    SignalState,
    VehicleState,
)
from crossroad.demo import (
    EGO_LENGTH_M,
    EGO_WIDTH_M,
    STOP_LINE_STATION_M,
    _rect_overlap,
    _simulate,
    _straight_path,
)
from crossroad.metacar_runner import (
    _build_path,
    _nearest_lane_road,
    _signal_for,
    _stop_line_from_lights,
    _stop_line_station,
)


def _vehicle(vehicle_id: int, x: float, y: float,
             vx: float = 0.0, vy: float = 0.0) -> ObservedVehicle:
    return ObservedVehicle(
        id=vehicle_id, x=x, y=y, yaw_rad=0.0,
        vx_mps=vx, vy_mps=vy,
        length_m=4.5, width_m=1.8,
    )


def _lane_points(x: float) -> list[SimpleNamespace]:
    return [SimpleNamespace(x=x, y=-80.0), SimpleNamespace(x=x, y=80.0)]


def _roads():
    lane = SimpleNamespace(
        id="lane1", width=3.75, path_points=_lane_points(1.75),
        left_lane_id="", right_lane_id="",
    )
    road = SimpleNamespace(
        id="R1", lanes=[lane], stop_line=[
            SimpleNamespace(x=0.0, y=-10.0),
            SimpleNamespace(x=3.5, y=-10.0),
        ],
    )
    return [road]


def _light(light_id: str, x: float, y: float, road_id: str,
           state_name: str = "RED", remaining: float = 5.0) -> SimpleNamespace:
    return SimpleNamespace(
        id=light_id, road_id=road_id,
        position=SimpleNamespace(x=x, y=y),
        straight_state=SimpleNamespace(name=state_name),
        straight_remaining_time=remaining,
        left_state=SimpleNamespace(name=state_name),
        left_remaining_time=remaining,
        right_state=SimpleNamespace(name=state_name),
        right_remaining_time=remaining,
    )


def _state_at(station_m: float, speed_mps: float = 1.0) -> VehicleState:
    path = _straight_path()
    x, y, heading = path.point_at(station_m)
    return VehicleState(x, y, heading, speed_mps, EGO_LENGTH_M, EGO_WIDTH_M)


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

    def test_hairpin_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PolylinePath.from_route(
                [(0.0, 0.0), (20.0, 0.0), (0.0, 0.2)],
                (0.0, 0.0), (0.0, 0.2), fillet_radius_m=None,
            )


class SettingsTest(unittest.TestCase):
    def test_time_limit_is_at_most_200(self) -> None:
        CrossroadSettings(time_limit_s=200.0)
        with self.assertRaises(ValueError):
            CrossroadSettings(time_limit_s=200.1)

    def test_red_stop_front_is_within_scoring_range(self) -> None:
        CrossroadSettings(red_stop_front_m=1.5)
        with self.assertRaises(ValueError):
            CrossroadSettings(red_stop_front_m=3.5)

    def test_intersection_speed_below_cruise(self) -> None:
        with self.assertRaises(ValueError):
            CrossroadSettings(intersection_speed_kmh=25.0, cruise_speed_kmh=20.0)

    def test_default_settings_are_valid(self) -> None:
        settings = CrossroadSettings()
        self.assertGreater(settings.finish_zone_m,
                           settings.cruise_speed_mps ** 2
                           / (2.0 * settings.finish_decel_mps2))


class ContextTest(unittest.TestCase):
    def test_nearest_lane_road(self) -> None:
        road_id, width = _nearest_lane_road(_roads(), (1.75, -80.0))
        self.assertEqual(road_id, "R1")
        self.assertAlmostEqual(width, 3.75)

    def test_stop_line_station_from_road(self) -> None:
        station = _stop_line_station(_roads(), _straight_path(), "R1")
        self.assertAlmostEqual(station, 70.0, places=6)

    def test_stop_line_from_light_position(self) -> None:
        message = SimpleNamespace(traffic_light_groups=[
            SimpleNamespace(traffic_lights=[_light("L1", 3.0, -10.0, "R1")])
        ])
        station = _stop_line_from_lights(message, _straight_path())
        self.assertAlmostEqual(station, 70.0, places=6)

    def test_signal_prefers_approach_road(self) -> None:
        message = SimpleNamespace(traffic_light_groups=[
            SimpleNamespace(traffic_lights=[
                _light("other", 1.75, -10.0, "R2", "GREEN", 9.0),
                _light("mine", 4.5, -10.0, "R1", "RED", 5.0),
            ])
        ])
        signal = _signal_for(message, _straight_path(), 70.0, "R1")
        self.assertEqual(signal.light_id, "mine")
        self.assertEqual(signal.state, "red")
        self.assertAlmostEqual(signal.remaining_s, 5.0)

    def test_signal_unknown_without_lights(self) -> None:
        message = SimpleNamespace(traffic_light_groups=[])
        signal = _signal_for(message, _straight_path(), 70.0, "R1")
        self.assertEqual(signal.state, "unknown")

    def test_build_path_requires_route(self) -> None:
        path, source = _build_path(
            [(0.0, 0.0), (100.0, 0.0)], [], (0.0, 0.0), (100.0, 0.0)
        )
        self.assertEqual(source, "平台路线")
        with self.assertRaises(ValueError):
            _build_path([], [], (0.0, 0.0), (50.0, 0.0))


class RedLightTest(unittest.TestCase):
    def setUp(self) -> None:
        self.controller = CrossroadController(
            _straight_path(), CrossroadSettings(),
            stop_line_station=STOP_LINE_STATION_M,
        )

    def test_red_far_away_starts_stopping(self) -> None:
        command = self.controller.update(
            _state_at(55.0, 4.0), 1.0, 0.05, (),
            SignalState("red", 10.0),
        )
        self.assertTrue(command.red_stop)
        self.assertFalse(command.red_violation)
        self.assertLess(command.target_speed_mps, 5.0)

    def test_red_stop_front_distance_is_in_range(self) -> None:
        stop_center = (STOP_LINE_STATION_M - 0.5 * EGO_LENGTH_M
                       - self.controller.settings.red_stop_front_m)
        command = self.controller.update(
            _state_at(stop_center, 0.0), 5.0, 0.05, (),
            SignalState("red", 5.0),
        )
        self.assertTrue(command.red_stop)
        self.assertAlmostEqual(command.stopped_front_m, 1.5, delta=0.1)
        self.assertIsNotNone(command.stopped_front_m)
        self.assertTrue(0.0 <= command.stopped_front_m <= 3.0)
        self.assertGreater(command.brake, 0.0)

    def test_green_does_not_stop_at_line(self) -> None:
        stop_center = (STOP_LINE_STATION_M - 0.5 * EGO_LENGTH_M
                       - self.controller.settings.red_stop_front_m)
        command = self.controller.update(
            _state_at(stop_center, 0.0), 5.0, 0.05, (),
            SignalState("green", 10.0),
        )
        self.assertFalse(command.red_stop)
        self.assertGreater(command.target_speed_mps, 0.0)

    def test_yellow_commit_inside_three_metres(self) -> None:
        stop_center = STOP_LINE_STATION_M - 0.5 * EGO_LENGTH_M - 2.0
        command = self.controller.update(
            _state_at(stop_center, 1.0), 5.0, 0.05, (),
            SignalState("yellow", 1.0),
        )
        self.assertFalse(command.red_stop)

    def test_red_crossing_sets_violation(self) -> None:
        front_margin = STOP_LINE_STATION_M - 0.5 * EGO_LENGTH_M
        self.controller.update(
            _state_at(front_margin - 0.1, 1.0), 5.0, 0.05, (),
            SignalState("red", 2.0),
        )
        command = self.controller.update(
            _state_at(front_margin + 0.2, 1.0), 5.05, 0.05, (),
            SignalState("red", 1.9),
        )
        self.assertTrue(command.red_violation)

    def test_stop_line_front_distance(self) -> None:
        command = self.controller.update(
            _state_at(60.0, 2.0), 1.0, 0.05, (),
            SignalState("red", 5.0),
        )
        expected = STOP_LINE_STATION_M - (60.0 + 0.5 * EGO_LENGTH_M)
        self.assertAlmostEqual(command.stop_line_distance_m, expected)


class ConflictTest(unittest.TestCase):
    def setUp(self) -> None:
        self.controller = CrossroadController(
            _straight_path(), CrossroadSettings(),
            stop_line_station=STOP_LINE_STATION_M,
        )

    def test_cross_traffic_conflicts(self) -> None:
        conflict = self.controller._predict_conflict(
            55.0, 4.0, (_vehicle(2, -20.0, 0.0, vx=3.0),)
        )
        self.assertIsNotNone(conflict)
        self.assertEqual(conflict.vehicle_id, 2)

    def test_same_lane_lead_is_not_crossing_conflict(self) -> None:
        conflict = self.controller._predict_conflict(
            55.0, 4.0, (_vehicle(2, 1.75, 20.0, vy=2.0),)
        )
        self.assertIsNone(conflict)

    def test_intersection_occupied(self) -> None:
        self.assertTrue(self.controller._intersection_occupied(
            (_vehicle(2, 1.75, 0.0),)
        ))
        self.assertFalse(self.controller._intersection_occupied(
            (_vehicle(2, 1.75, 20.0),)
        ))

    def test_close_vehicle_triggers_emergency(self) -> None:
        state = _state_at(60.0, 2.0)
        self.assertTrue(self.controller._emergency_conflict(
            state, (_vehicle(2, state.x, state.y + 1.0),)
        ))
        self.assertFalse(self.controller._emergency_conflict(
            state, (_vehicle(2, state.x, state.y + 10.0),)
        ))


class FinishEnvelopeTest(unittest.TestCase):
    def test_finish_envelope_is_continuous(self) -> None:
        controller = CrossroadController(
            _straight_path(), CrossroadSettings(),
            stop_line_station=STOP_LINE_STATION_M,
        )
        settings = controller.settings
        boundary = (settings.cruise_speed_mps ** 2
                    / (2.0 * settings.finish_decel_mps2)
                    + settings.stop_margin_m)
        just_outside, _, _ = controller._target_speed(
            controller.path.length_m - boundary - 0.01,
            boundary + 0.01, settings.cruise_speed_mps, 100.0,
        )
        just_inside, _, _ = controller._target_speed(
            controller.path.length_m - boundary + 0.01,
            boundary - 0.01, settings.cruise_speed_mps, 100.0,
        )
        self.assertAlmostEqual(just_outside, just_inside, delta=0.01)


class DemoTurnTest(unittest.TestCase):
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
    def test_demo_stops_on_red_and_finishes(self) -> None:
        result = _simulate(CrossroadSettings(), _straight_path())
        self.assertIsNotNone(result)
        self.assertLess(result["finish_s"], 200.0)
        self.assertFalse(result["collision"])
        self.assertTrue(result["red_stop_seen"])
        self.assertFalse(result["red_violation"])
        stopped_front = result["stopped_front_m"]
        self.assertIsNotNone(stopped_front)
        self.assertTrue(0.0 <= stopped_front <= 3.0)
        self.assertGreater(result["min_center_distance_m"], 1.0)
        self.assertLessEqual(result["peak_accel_mps2"], 5.0)


if __name__ == "__main__":
    unittest.main()
