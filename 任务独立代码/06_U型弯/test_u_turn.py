"""U 型弯路径与离线闭环的单元测试（只使用标准库）。

运行：在 06_U型弯 目录执行 ``python -m unittest -v test_u_turn``。
"""

import math
import unittest

from u_turn.controller import (
    PolylinePath,
    UTurnController,
    UTurnSettings,
    VehicleState,
)
from u_turn.demo import _simulate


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
        near_entry = path.project(9.9, 0.1, hint_station=9.0)
        near_exit = path.project(9.9, 0.1, hint_station=11.0)
        self.assertLess(near_entry.station_m, 10.0)
        self.assertGreater(near_exit.station_m, 10.0)

    def test_hairpin_turn_is_detected(self) -> None:
        path = PolylinePath([(0.0, 0.0), (20.0, 0.0), (0.0, 0.2)])
        self.assertGreater(path.max_abs_turn(), math.radians(160.0))

    def test_slice_stations(self) -> None:
        path = PolylinePath([(0.0, 0.0), (30.0, 0.0)])
        trimmed = path.slice_stations(5.0, 25.0, spacing_m=1.0)
        self.assertAlmostEqual(trimmed.length_m, 20.0, places=6)
        self.assertAlmostEqual(trimmed.points[0][0], 5.0, places=6)
        self.assertAlmostEqual(trimmed.points[-1][0], 25.0, places=6)


class FallbackPathTest(unittest.TestCase):
    def test_right_u_turn_geometry(self) -> None:
        path = PolylinePath.u_turn_fallback(
            (0.0, 0.0), (-30.0, -100.0), 0.0, 50.0
        )
        expected = 15.0 + math.pi * 50.0 + 45.0
        self.assertAlmostEqual(path.length_m, expected, delta=0.05)
        self.assertAlmostEqual(path.points[0][0], 0.0, places=6)
        self.assertAlmostEqual(path.points[0][1], 0.0, places=6)
        self.assertAlmostEqual(path.points[-1][0], -30.0, places=6)
        self.assertAlmostEqual(path.points[-1][1], -100.0, places=6)
        self.assertAlmostEqual(path.point_at(0.0)[2], 0.0, places=6)
        self.assertAlmostEqual(path.point_at(path.length_m)[2], math.pi, places=6)
        self.assertAlmostEqual(path.curvature_ahead(90.0, 2.0), 1.0 / 50.0,
                               places=4)

    def test_left_u_turn_geometry(self) -> None:
        path = PolylinePath.u_turn_fallback(
            (0.0, 0.0), (-30.0, 100.0), 0.0, 50.0
        )
        self.assertAlmostEqual(path.length_m,
                               15.0 + math.pi * 50.0 + 45.0, delta=0.05)
        self.assertAlmostEqual(path.points[-1][0], -30.0, places=6)
        self.assertAlmostEqual(path.points[-1][1], 100.0, places=6)
        self.assertAlmostEqual(path.point_at(path.length_m)[2], math.pi, places=6)

    def test_radius_follows_lane_separation(self) -> None:
        # 对向车道只相隔 20 m 时，圆弧半径应缩到 10 m 才能连到终点。
        path = PolylinePath.u_turn_fallback(
            (0.0, 0.0), (-30.0, -20.0), 0.0, 50.0
        )
        expected = 15.0 + math.pi * 10.0 + 45.0
        self.assertAlmostEqual(path.length_m, expected, delta=0.05)
        self.assertAlmostEqual(path.points[-1][1], -20.0, places=6)
        arc_station = 15.0 + math.pi * 10.0 / 2.0
        self.assertAlmostEqual(path.curvature_ahead(arc_station, 2.0), 0.1,
                               places=4)

    def test_not_a_u_turn_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PolylinePath.u_turn_fallback((0.0, 0.0), (30.0, 0.0), 0.0, 50.0)

    def test_hairpin_vertex_is_not_filleted_into_tiny_arc(self) -> None:
        path = PolylinePath([(0.0, 0.0), (20.0, 0.0), (0.0, 0.2)])
        filleted = path.fillet_corners(50.0)
        self.assertEqual(len(filleted.points), 3)
        self.assertGreater(filleted.length_m, 20.0)


class RoutePathTest(unittest.TestCase):
    def _u_route(self, spacing_m: float = 5.0):
        exact = PolylinePath.u_turn_fallback(
            (0.0, 0.0), (-30.0, -100.0), 0.0, 50.0
        )
        sampled = [exact.points[0]]
        last = exact.points[0]
        for point in exact.points[1:]:
            if math.hypot(point[0] - last[0], point[1] - last[1]) >= spacing_m:
                sampled.append(point)
                last = point
        if sampled[-1] != exact.points[-1]:
            sampled.append(exact.points[-1])
        return sampled

    def test_route_is_trimmed_and_followed(self) -> None:
        route = self._u_route(5.0)
        path = PolylinePath.from_route(
            route, start=(0.0, 0.0), end=(-30.0, -100.0),
            fillet_radius_m=50.0,
        )
        self.assertAlmostEqual(path.points[0][0], 0.0, places=6)
        self.assertAlmostEqual(path.points[-1][0], -30.0, places=6)
        self.assertAlmostEqual(path.points[-1][1], -100.0, places=6)
        result = _simulate(UTurnSettings(), path)
        self.assertIsNotNone(result)
        self.assertLess(result["finish_s"], 100.0)
        self.assertLessEqual(result["peak_accel_mps2"], 5.0)
        self.assertLessEqual(result["max_lateral_m"], 2.0)

    def test_reversed_route_is_detected(self) -> None:
        route = list(reversed(self._u_route(5.0)))
        path = PolylinePath.from_route(
            route, start=(0.0, 0.0), end=(-30.0, -100.0),
            fillet_radius_m=None,
        )
        self.assertAlmostEqual(path.points[0][0], 0.0, places=6)
        self.assertAlmostEqual(path.points[-1][1], -100.0, places=6)

    def test_far_start_is_rejected(self) -> None:
        route = [(0.0, 0.0), (10.0, 0.0)]
        with self.assertRaises(ValueError):
            PolylinePath.from_route(route, start=(5.0, 20.0), end=(10.0, 0.0))


class ControllerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = UTurnSettings()
        self.path = PolylinePath.u_turn_fallback(
            (0.0, 0.0), (-30.0, -100.0), 0.0, 50.0
        )
        self.controller = UTurnController(self.path, self.settings)

    def test_u_turn_keeps_cruise_speed(self) -> None:
        target, curvature, phase = self.controller._target_speed(
            station_m=90.0, remaining_m=self.path.length_m - 90.0, speed=4.7
        )
        self.assertGreater(curvature, 0.019)
        self.assertAlmostEqual(target, self.settings.cruise_speed_mps)
        self.assertEqual(phase, "巡航")

    def test_target_speed_drop_is_slew_limited(self) -> None:
        self.controller.previous_target_speed = 4.7
        limited = self.controller._slew_target_speed(0.8, 0.05)
        self.assertAlmostEqual(
            limited, 4.7 - self.settings.target_drop_rate_mps2 * 0.05
        )
        self.assertGreater(limited, 4.6)

    def test_finish_envelope_is_continuous_at_zone_entry(self) -> None:
        just_outside, _, _ = self.controller._target_speed(
            station_m=self.path.length_m - 24.01, remaining_m=24.01, speed=4.7
        )
        just_inside, _, _ = self.controller._target_speed(
            station_m=self.path.length_m - 24.0, remaining_m=24.0, speed=4.7
        )
        self.assertAlmostEqual(just_outside, just_inside, delta=0.01)

    def test_too_short_finish_zone_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            UTurnSettings(cruise_speed_kmh=40.0, finish_zone_m=24.0)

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

    def test_closed_loop_right_and_left_u_turn(self) -> None:
        for end in ((-30.0, -100.0), (-30.0, 100.0)):
            path = PolylinePath.u_turn_fallback(
                (0.0, 0.0), end, 0.0, 50.0
            )
            result = _simulate(UTurnSettings(), path)
            self.assertIsNotNone(result)
            self.assertLess(result["finish_s"], 100.0)
            self.assertLessEqual(result["peak_accel_mps2"], 5.0)
            self.assertLessEqual(result["max_lateral_m"], 2.0)


if __name__ == "__main__":
    unittest.main()
