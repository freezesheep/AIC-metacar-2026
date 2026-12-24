"""无保护左转的信号灯、停止线、对向车流间隙与离线闭环测试。"""

import math
import unittest
from types import SimpleNamespace

from unprotected_left_turn.controller import (
    LeftTurnController,
    LeftTurnSettings,
    ObservedVehicle,
    PolylinePath,
    SignalState,
    VehicleState,
)
from unprotected_left_turn.demo import (
    EGO_LENGTH_M,
    EGO_WIDTH_M,
    STOP_LINE_STATION_M,
    _left_turn_path,
    _rect_overlap,
    _simulate,
)
from unprotected_left_turn.metacar_runner import (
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
    return [SimpleNamespace(x=x, y=-80.0), SimpleNamespace(x=x, y=10.0)]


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
           state_name: str = "RED", remaining: float = 5.0,
           with_left: bool = True) -> SimpleNamespace:
    fields = dict(
        id=light_id, road_id=road_id,
        position=SimpleNamespace(x=x, y=y),
        straight_state=SimpleNamespace(name=state_name),
        straight_remaining_time=remaining,
        right_state=SimpleNamespace(name=state_name),
        right_remaining_time=remaining,
    )
    if with_left:
        fields["left_state"] = SimpleNamespace(name=state_name)
        fields["left_remaining_time"] = remaining
    return SimpleNamespace(**fields)


def _state_at(station_m: float, speed_mps: float = 1.0) -> VehicleState:
    path = _left_turn_path()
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
        LeftTurnSettings(time_limit_s=200.0)
        with self.assertRaises(ValueError):
            LeftTurnSettings(time_limit_s=200.1)

    def test_red_stop_front_is_within_scoring_range(self) -> None:
        LeftTurnSettings(red_stop_front_m=1.5)
        with self.assertRaises(ValueError):
            LeftTurnSettings(red_stop_front_m=3.5)

    def test_turn_speed_below_intersection_speed(self) -> None:
        with self.assertRaises(ValueError):
            LeftTurnSettings(turn_speed_kmh=13.0,
                             intersection_speed_kmh=12.0)

    def test_gap_window_shorter_than_conflict_horizon(self) -> None:
        with self.assertRaises(ValueError):
            LeftTurnSettings(gap_release_horizon_s=11.0,
                             conflict_horizon_s=10.0)

    def test_default_settings_are_valid(self) -> None:
        settings = LeftTurnSettings()
        self.assertGreater(settings.finish_zone_m,
                           settings.cruise_speed_mps ** 2
                           / (2.0 * settings.finish_decel_mps2))


class ContextTest(unittest.TestCase):
    def test_nearest_lane_road(self) -> None:
        road_id, width = _nearest_lane_road(_roads(), (1.75, -80.0))
        self.assertEqual(road_id, "R1")
        self.assertAlmostEqual(width, 3.75)

    def test_stop_line_station_from_road(self) -> None:
        station = _stop_line_station(_roads(), _left_turn_path(), "R1")
        self.assertAlmostEqual(station, 70.0, places=6)

    def test_stop_line_from_light_position(self) -> None:
        message = SimpleNamespace(traffic_light_groups=[
            SimpleNamespace(traffic_lights=[_light("L1", 3.0, -10.0, "R1")])
        ])
        station = _stop_line_from_lights(message, _left_turn_path())
        self.assertAlmostEqual(station, 70.0, places=6)

    def test_signal_uses_left_phase_for_left_turn(self) -> None:
        message = SimpleNamespace(traffic_light_groups=[
            SimpleNamespace(traffic_lights=[
                _light("L1", 3.0, -10.0, "R1", "RED", 5.0)
            ])
        ])
        signal = _signal_for(message, _left_turn_path(), 70.0, "R1")
        self.assertEqual(signal.light_id, "L1")
        self.assertEqual(signal.state, "red")

    def test_signal_falls_back_to_straight_without_left_field(self) -> None:
        message = SimpleNamespace(traffic_light_groups=[
            SimpleNamespace(traffic_lights=[
                _light("L1", 3.0, -10.0, "R1", "GREEN", 9.0,
                       with_left=False)
            ])
        ])
        signal = _signal_for(message, _left_turn_path(), 70.0, "R1")
        self.assertEqual(signal.state, "green")

    def test_straight_green_overrides_left_red(self) -> None:
        light = _light("L1", 3.0, -10.0, "R1", "GREEN", 9.0)
        light.left_state = SimpleNamespace(name="RED")
        light.left_remaining_time = 5.0
        message = SimpleNamespace(traffic_light_groups=[
            SimpleNamespace(traffic_lights=[light])
        ])
        signal = _signal_for(message, _left_turn_path(), 70.0, "R1")
        self.assertEqual(signal.state, "green")
        self.assertEqual(signal.straight_state, "green")
        self.assertEqual(signal.left_state, "red")

    def test_left_green_used_when_straight_red(self) -> None:
        light = _light("L1", 3.0, -10.0, "R1", "RED", 5.0)
        light.left_state = SimpleNamespace(name="GREEN")
        light.left_remaining_time = 9.0
        message = SimpleNamespace(traffic_light_groups=[
            SimpleNamespace(traffic_lights=[light])
        ])
        signal = _signal_for(message, _left_turn_path(), 70.0, "R1")
        self.assertEqual(signal.state, "green")
        self.assertEqual(signal.left_state, "green")

    def test_signal_prefers_approach_road(self) -> None:
        message = SimpleNamespace(traffic_light_groups=[
            SimpleNamespace(traffic_lights=[
                _light("other", 1.75, -10.0, "R2", "GREEN", 9.0),
                _light("mine", 4.5, -10.0, "R1", "RED", 5.0),
            ])
        ])
        signal = _signal_for(message, _left_turn_path(), 70.0, "R1")
        self.assertEqual(signal.light_id, "mine")
        self.assertEqual(signal.state, "red")

    def test_far_light_on_approach_road_is_preferred(self) -> None:
        message = SimpleNamespace(traffic_light_groups=[
            SimpleNamespace(traffic_lights=[
                _light("near", 3.5, -10.0, "R3", "GREEN", 9.0),
                _light("far", 1.75, 30.0, "R1", "RED", 5.0),
            ])
        ])
        signal = _signal_for(message, _left_turn_path(), 70.0, "R1")
        self.assertEqual(signal.light_id, "far")
        self.assertEqual(signal.state, "red")

    def test_nearest_is_not_always_the_ego_light(self) -> None:
        # 复现任务 19 平台日志：主车绿灯在停止线后 40 m、横向 7.8 m；
        # 更近的相邻道路灯横向 11.6~22 m 且全红。应按横向距离选绿灯。
        message = SimpleNamespace(traffic_light_groups=[
            SimpleNamespace(traffic_lights=[
                _light("ego", -6.05, 30.0, "R1", "GREEN", 10.0),
                _light("near", 13.35, -10.2, "R4", "RED", 15.0),
                _light("left_road", -16.55, 0.3, "R3", "RED", 15.0),
                _light("right_road", 23.85, 19.7, "R6", "RED", 15.0),
            ])
        ])
        signal = _signal_for(message, _left_turn_path(), 70.0, "R0")
        self.assertEqual(signal.light_id, "ego")
        self.assertEqual(signal.state, "green")

    def test_signal_unknown_without_lights(self) -> None:
        message = SimpleNamespace(traffic_light_groups=[])
        signal = _signal_for(message, _left_turn_path(), 70.0, "R1")
        self.assertEqual(signal.state, "unknown")

    def test_build_path_requires_route(self) -> None:
        path, source = _build_path(
            [(0.0, 0.0), (100.0, 0.0)], [], (0.0, 0.0), (100.0, 0.0)
        )
        self.assertEqual(source, "平台路线")
        with self.assertRaises(ValueError):
            _build_path([], [], (0.0, 0.0), (50.0, 0.0))


class TurnDetectionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.path = _left_turn_path()

    def test_left_turn_is_detected(self) -> None:
        controller = LeftTurnController(
            self.path, LeftTurnSettings(),
            stop_line_station=STOP_LINE_STATION_M,
        )
        self.assertEqual(controller.turn_direction, "left")
        self.assertTrue(controller.turn_left)

    def test_straight_path_is_not_a_turn(self) -> None:
        straight = PolylinePath([(0.0, 0.0), (0.0, 100.0)])
        controller = LeftTurnController(
            straight, LeftTurnSettings(), stop_line_station=70.0
        )
        self.assertEqual(controller.turn_direction, "none")

    def test_right_turn_is_detected(self) -> None:
        right = PolylinePath([
            (0.0, 0.0), (0.0, 10.0), (10.0, 10.0), (80.0, 10.0),
        ])
        controller = LeftTurnController(
            right, LeftTurnSettings(), stop_line_station=10.0
        )
        self.assertEqual(controller.turn_direction, "right")

    def test_no_stop_line_uses_global_turn(self) -> None:
        controller = LeftTurnController(self.path, LeftTurnSettings())
        self.assertEqual(controller.turn_direction, "left")


class RedLightTest(unittest.TestCase):
    def setUp(self) -> None:
        self.controller = LeftTurnController(
            _left_turn_path(), LeftTurnSettings(),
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
        self.assertIsNotNone(command.stopped_front_m)
        self.assertAlmostEqual(command.stopped_front_m, 1.5, delta=0.1)
        self.assertTrue(0.0 <= command.stopped_front_m <= 3.0)
        self.assertEqual(command.brake, self.controller.settings.hold_brake)
        self.assertTrue(command.park)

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


class OncomingYieldTest(unittest.TestCase):
    def setUp(self) -> None:
        self.controller = LeftTurnController(
            _left_turn_path(), LeftTurnSettings(),
            stop_line_station=STOP_LINE_STATION_M,
        )

    def test_oncoming_vehicle_creates_conflict(self) -> None:
        conflict = self.controller._predict_conflict(
            60.0, 2.0, (_vehicle(2, -1.75, 40.0, vy=-5.0),)
        )
        self.assertIsNotNone(conflict)
        self.assertEqual(conflict.vehicle_id, 2)

    def test_departing_oncoming_vehicle_is_not_conflict(self) -> None:
        conflict = self.controller._predict_conflict(
            60.0, 2.0, (_vehicle(2, -1.75, 10.0, vy=-5.0),)
        )
        self.assertIsNone(conflict)

    def test_green_yields_for_oncoming_traffic(self) -> None:
        command = self.controller.update(
            _state_at(66.0, 0.0), 5.0, 0.05,
            (_vehicle(2, -1.75, 40.0, vy=-5.0),),
            SignalState("green", 10.0),
        )
        self.assertTrue(command.yielding)
        self.assertEqual(command.stage, "左转让行")
        self.assertLess(command.target_speed_mps, 1.0)

    def test_yield_releases_after_clear_dwell(self) -> None:
        self.controller.update(
            _state_at(60.0, 1.0), 5.0, 0.05,
            (_vehicle(2, -1.75, 40.0, vy=-5.0),),
            SignalState("green", 10.0),
        )
        command = None
        for step in range(14):
            command = self.controller.update(
                _state_at(60.0, 0.0), 5.05 + 0.05 * step, 0.05, (),
                SignalState("green", 10.0),
            )
        self.assertIsNotNone(command)
        self.assertFalse(command.yielding)
        self.assertGreater(command.target_speed_mps, 0.0)

    def test_long_wait_accepts_far_conflict(self) -> None:
        car = (_vehicle(2, -1.75, 40.0, vy=-5.0),)
        self.controller.wait_elapsed = 13.0
        command = self.controller.update(
            _state_at(60.0, 0.0), 20.0, 0.05, car,
            SignalState("green", 10.0),
        )
        self.assertFalse(command.yielding)

    def test_short_wait_keeps_yielding_for_far_conflict(self) -> None:
        car = (_vehicle(2, -1.75, 40.0, vy=-5.0),)
        command = self.controller.update(
            _state_at(60.0, 0.0), 20.0, 0.05, car,
            SignalState("green", 10.0),
        )
        self.assertTrue(command.yielding)

    def test_intersection_occupied_only_by_stopped_vehicle(self) -> None:
        x, y, _ = _left_turn_path().point_at(80.0)
        self.assertTrue(self.controller._intersection_occupied(
            (_vehicle(2, x, y),)
        ))
        self.assertFalse(self.controller._intersection_occupied(
            (_vehicle(2, x, y, vy=3.0),)
        ))

    def test_stopped_vehicle_off_path_does_not_block(self) -> None:
        self.assertFalse(self.controller._intersection_occupied(
            (_vehicle(2, -1.75, 8.0),)
        ))

    def test_red_hold_does_not_chatter_with_speed_noise(self) -> None:
        stop_center = (STOP_LINE_STATION_M - 0.5 * EGO_LENGTH_M
                       - self.controller.settings.red_stop_front_m)
        brakes: list[float] = []
        for step in range(24):
            # 模拟平台低速回显在 0~0.9 km/h 之间跳动
            speed = 0.0 if step % 2 == 0 else 0.25
            command = self.controller.update(
                _state_at(stop_center, speed), 5.0 + 0.05 * step, 0.05, (),
                SignalState("red", 5.0),
            )
            brakes.append(command.brake)
        self.assertGreaterEqual(min(brakes[-10:]), 0.5)

    def test_emergency_ignores_parallel_passing_car(self) -> None:
        state = _state_at(66.2, 0.0)
        self.assertFalse(self.controller._emergency_conflict(
            state, (_vehicle(2, -1.75, -11.5),)
        ))

    def test_emergency_detects_head_on_car(self) -> None:
        state = _state_at(66.2, 0.0)
        self.assertTrue(self.controller._emergency_conflict(
            state, (_vehicle(2, 1.75, -10.0, vy=-1.5),)
        ))

    def test_left_blinker_on_approach(self) -> None:
        command = self.controller.update(
            _state_at(55.0, 4.0), 1.0, 0.05, (),
            SignalState("red", 10.0),
        )
        self.assertTrue(command.left_blinker)
        self.assertFalse(command.right_blinker)

    def test_left_turn_speed_cap(self) -> None:
        command = self.controller.update(
            _state_at(75.0, 5.0), 10.0, 0.05, (),
            SignalState("green", 10.0),
        )
        self.assertLessEqual(command.target_speed_mps,
                             self.controller.settings.turn_speed_mps + 1e-6)


class FinalApproachTest(unittest.TestCase):
    def test_final_approach_aims_at_endpoint_not_tail_curve(self) -> None:
        # 路线最后 10 m 带一个右弯再回到终点；车辆在弯前直行，
        # 终点前应直接瞄准终点，而不是被前视点带向右转。
        path = PolylinePath([
            (0.0, 0.0), (0.0, 30.0), (3.0, 31.5),
            (3.0, 33.5), (0.0, 35.0),
        ])
        controller = LeftTurnController(path, LeftTurnSettings())
        state = VehicleState(0.0, 30.0, math.pi / 2.0, 3.0,
                             EGO_LENGTH_M, EGO_WIDTH_M)
        steering = controller._steering_control(state, 30.0, 3.0, 0.05)
        self.assertAlmostEqual(steering, 0.0, delta=0.05)

    def test_far_from_end_uses_path_curvature(self) -> None:
        path = PolylinePath([(0.0, 0.0), (0.0, 40.0), (3.0, 43.0)])
        controller = LeftTurnController(
            path, LeftTurnSettings(final_approach_m=3.0)
        )
        state = VehicleState(0.0, 38.0, math.pi / 2.0, 3.0,
                             EGO_LENGTH_M, EGO_WIDTH_M)
        steering = controller._steering_control(state, 38.0, 3.0, 0.05)
        self.assertGreater(steering, 0.0)


class FinishEnvelopeTest(unittest.TestCase):
    def test_finish_envelope_is_continuous(self) -> None:
        controller = LeftTurnController(
            _left_turn_path(), LeftTurnSettings(),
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


class DemoTest(unittest.TestCase):
    def test_obb_overlap(self) -> None:
        self.assertTrue(_rect_overlap(
            0.0, 0.0, 0.0, 4.6, 1.8,
            0.0, 0.0, math.pi / 2.0, 4.5, 1.8,
        ))
        self.assertFalse(_rect_overlap(
            0.0, 0.0, 0.0, 4.6, 1.8,
            0.0, 5.0, 0.0, 4.5, 1.8,
        ))

    def test_demo_stops_on_red_and_finishes(self) -> None:
        result = _simulate(LeftTurnSettings(), _left_turn_path())
        self.assertIsNotNone(result)
        self.assertTrue(result["turn_left"])
        self.assertLess(result["finish_s"], 200.0)
        self.assertFalse(result["collision"])
        self.assertTrue(result["red_stop_seen"])
        self.assertFalse(result["red_violation"])
        self.assertTrue(result["yield_seen"])
        self.assertTrue(result["left_blinker_seen"])
        stopped_front = result["stopped_front_m"]
        self.assertIsNotNone(stopped_front)
        self.assertTrue(0.0 <= stopped_front <= 3.0)
        self.assertGreater(result["min_center_distance_m"], 1.0)
        self.assertLessEqual(result["peak_accel_mps2"], 5.0)


if __name__ == "__main__":
    unittest.main()
