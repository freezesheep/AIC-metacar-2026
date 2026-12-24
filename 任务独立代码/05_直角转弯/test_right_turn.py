"""直角转弯路径与离线闭环的单元测试（只使用标准库）。

运行：在 05_直角转弯 目录执行 ``python -m unittest -v test_right_turn``。
"""

import math
import unittest

from right_turn.controller import (
    PolylinePath,
    RightTurnController,
    TurnSettings,
    VehicleState,
)
from right_turn.demo import _simulate


class PolylinePathTest(unittest.TestCase):
    def test_straight_projection(self) -> None:
        path = PolylinePath([(0.0, 0.0), (10.0, 0.0)])
        left = path.project(3.0, 1.0)
        right = path.project(3.0, -1.0)
        self.assertAlmostEqual(left.station_m, 3.0, places=6)
        self.assertAlmostEqual(left.lateral_m, 1.0, places=6)
        self.assertAlmostEqual(left.distance_m, 1.0, places=6)
        self.assertAlmostEqual(right.lateral_m, -1.0, places=6)

    def test_project_prefers_hint_near_corner(self) -> None:
        path = PolylinePath([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)])
        # 拐角内侧的点到两段距离相同，提示弧长应能保持段号稳定。
        near_entry = path.project(9.9, 0.1, hint_station=9.0)
        near_exit = path.project(9.9, 0.1, hint_station=11.0)
        self.assertLess(near_entry.station_m, 10.0)
        self.assertGreater(near_exit.station_m, 10.0)

    def test_slice_stations(self) -> None:
        path = PolylinePath([(0.0, 0.0), (30.0, 0.0)])
        trimmed = path.slice_stations(5.0, 25.0, spacing_m=1.0)
        self.assertAlmostEqual(trimmed.length_m, 20.0, places=6)
        self.assertAlmostEqual(trimmed.points[0][0], 5.0, places=6)
        self.assertAlmostEqual(trimmed.points[-1][0], 25.0, places=6)


class FallbackPathTest(unittest.TestCase):
    def test_right_turn_geometry(self) -> None:
        path = PolylinePath.right_angle_fallback(
            (0.0, 0.0), (30.0, -30.0), 0.0, 3.0
        )
        expected_length = (30.0 - 3.0) + math.pi / 2.0 * 3.0 + (30.0 - 3.0)
        # 圆弧用 0.25 m 折线近似，长度误差应远小于 1 cm。
        self.assertAlmostEqual(path.length_m, expected_length, delta=0.01)
        self.assertAlmostEqual(path.points[-1][0], 30.0, places=6)
        self.assertAlmostEqual(path.points[-1][1], -30.0, places=6)
        self.assertAlmostEqual(path.point_at(0.0)[2], 0.0, places=6)
        self.assertAlmostEqual(
            path.point_at(path.length_m)[2], -math.pi / 2.0, places=6
        )
        # 弧段中点的曲率应为 1/3 1/m。
        self.assertAlmostEqual(path.curvature_ahead(28.0, 2.0), 1.0 / 3.0, places=3)

    def test_left_turn_geometry(self) -> None:
        path = PolylinePath.right_angle_fallback(
            (0.0, 0.0), (30.0, 30.0), 0.0, 3.0
        )
        self.assertAlmostEqual(path.points[-1][0], 30.0, places=6)
        self.assertAlmostEqual(path.points[-1][1], 30.0, places=6)
        self.assertAlmostEqual(
            path.point_at(path.length_m)[2], math.pi / 2.0, places=6
        )

    def test_radius_is_limited_by_short_exit(self) -> None:
        # 出口只有 1.5 m，圆弧半径应缩到 1.5 m 而不是越过终点。
        path = PolylinePath.right_angle_fallback(
            (0.0, 0.0), (10.0, -1.5), 0.0, 3.0
        )
        self.assertGreater(path.length_m, 1.0)
        self.assertAlmostEqual(path.points[-1][1], -1.5, places=6)


class RoutePathTest(unittest.TestCase):
    def test_route_is_trimmed_to_start_and_end(self) -> None:
        route = [
            (0.0, 0.0), (10.0, 0.0), (20.0, 0.0), (20.0, -10.0), (20.0, -20.0),
        ]
        path = PolylinePath.from_route(
            route, start=(5.0, 0.0), end=(20.0, -12.0), fillet_radius_m=None
        )
        self.assertAlmostEqual(path.length_m, 27.0, places=2)
        self.assertAlmostEqual(path.points[0][0], 5.0, places=6)
        self.assertAlmostEqual(path.points[-1][0], 20.0, places=6)
        self.assertAlmostEqual(path.points[-1][1], -12.0, places=6)

    def test_sharp_corner_is_filleted(self) -> None:
        route = [(0.0, 0.0), (20.0, 0.0), (20.0, -20.0)]
        straight = PolylinePath.from_route(
            route, start=(0.0, 0.0), end=(20.0, -20.0), fillet_radius_m=None
        )
        filleted = PolylinePath.from_route(
            route, start=(0.0, 0.0), end=(20.0, -20.0), fillet_radius_m=3.0
        )
        expected = 17.0 + math.pi / 2.0 * 3.0 + 17.0
        self.assertAlmostEqual(straight.length_m, 40.0, places=2)
        self.assertAlmostEqual(filleted.length_m, expected, delta=0.01)
        self.assertAlmostEqual(filleted.curvature_ahead(18.0, 2.0), 1.0 / 3.0,
                               places=3)

    def test_dense_straight_points_do_not_shrink_fillet(self) -> None:
        route = [(float(x), 0.0) for x in range(21)] \
            + [(20.0, -float(y)) for y in range(1, 21)]
        path = PolylinePath.from_route(
            route, start=(0.0, 0.0), end=(20.0, -20.0), fillet_radius_m=3.0
        )
        expected = 17.0 + math.pi / 2.0 * 3.0 + 17.0
        self.assertAlmostEqual(path.length_m, expected, delta=0.01)
        result = _simulate(TurnSettings(), path)
        self.assertIsNotNone(result)
        self.assertLess(result["finish_s"], 100.0)
        self.assertLessEqual(result["max_lateral_m"], 2.0)

    def test_dense_arc_route_is_not_over_smoothed(self) -> None:
        exact = PolylinePath.right_angle_fallback(
            (0.0, 0.0), (30.0, -30.0), 0.0, 3.0
        )
        path = PolylinePath.from_route(
            exact.points, start=(0.0, 0.0), end=(30.0, -30.0),
            fillet_radius_m=3.0,
        )
        self.assertAlmostEqual(path.length_m, exact.length_m, delta=0.05)

    def test_reversed_route_is_detected(self) -> None:
        route = [(20.0, -20.0), (20.0, 0.0), (0.0, 0.0)]
        path = PolylinePath.from_route(
            route, start=(2.0, 0.0), end=(20.0, -10.0), fillet_radius_m=None
        )
        self.assertAlmostEqual(path.length_m, 28.0, places=2)
        self.assertAlmostEqual(path.points[0][0], 2.0, places=6)
        self.assertAlmostEqual(path.points[-1][0], 20.0, places=6)
        self.assertAlmostEqual(path.points[-1][1], -10.0, places=6)

    def test_far_start_is_rejected(self) -> None:
        route = [(0.0, 0.0), (10.0, 0.0)]
        with self.assertRaises(ValueError):
            PolylinePath.from_route(route, start=(5.0, 20.0), end=(10.0, 0.0))


class ControllerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = TurnSettings()
        self.path = PolylinePath.right_angle_fallback(
            (0.0, 0.0), (30.0, -30.0), 0.0, 3.0
        )
        self.controller = RightTurnController(self.path, self.settings)

    def test_curve_preview_reduces_target_speed(self) -> None:
        target, curvature, phase = self.controller._target_speed(
            station_m=25.0, remaining_m=self.path.length_m - 25.0, speed=3.0
        )
        self.assertGreater(curvature, 0.3)
        self.assertLess(target, self.settings.cruise_speed_mps)
        self.assertEqual(phase, "弯前减速")

    def test_straight_preview_keeps_cruise_speed(self) -> None:
        target, curvature, phase = self.controller._target_speed(
            station_m=5.0, remaining_m=self.path.length_m - 5.0, speed=3.0
        )
        self.assertEqual(curvature, 0.0)
        self.assertAlmostEqual(target, self.settings.cruise_speed_mps)
        self.assertEqual(phase, "巡航")

    def test_target_speed_drop_is_slew_limited(self) -> None:
        self.controller.previous_target_speed = 3.33
        limited = self.controller._slew_target_speed(0.8, 0.05)
        self.assertAlmostEqual(limited, 3.33 - self.settings.target_drop_rate_mps2 * 0.05)
        self.assertGreater(limited, 3.2)

    def test_finish_envelope_is_continuous_at_zone_entry(self) -> None:
        just_outside, _, _ = self.controller._target_speed(
            station_m=self.path.length_m - 12.01, remaining_m=12.01, speed=3.33
        )
        just_inside, _, _ = self.controller._target_speed(
            station_m=self.path.length_m - 12.0, remaining_m=12.0, speed=3.33
        )
        self.assertAlmostEqual(just_outside, just_inside, delta=0.01)

    def test_too_short_finish_zone_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TurnSettings(cruise_speed_kmh=30.0, finish_zone_m=4.0)

    def test_timeout_brakes(self) -> None:
        command = self.controller.update(
            VehicleState(0.0, 0.0, 0.0, 0.0),
            self.settings.time_limit_s,
            0.05,
        )
        self.assertEqual(command.phase, "超时")
        self.assertGreater(command.brake, 0.4)
        self.assertEqual(command.throttle, 0.0)

    def test_invalid_step_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.controller.update(VehicleState(0.0, 0.0, 0.0, 0.0), 0.0, 0.0)

    def test_closed_loop_right_and_left_turn(self) -> None:
        for end in ((30.0, -30.0), (30.0, 30.0)):
            path = PolylinePath.right_angle_fallback(
                (0.0, 0.0), end, 0.0, 3.0
            )
            result = _simulate(TurnSettings(), path)
            self.assertIsNotNone(result)
            self.assertLess(result["finish_s"], 100.0)
            self.assertLessEqual(result["peak_accel_mps2"], 5.0)
            self.assertLessEqual(result["max_lateral_m"], 2.0)


if __name__ == "__main__":
    unittest.main()
