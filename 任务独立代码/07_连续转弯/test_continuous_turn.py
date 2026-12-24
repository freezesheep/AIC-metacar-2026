"""连续转弯路径与离线闭环的单元测试（只使用标准库）。

运行：在 07_连续转弯 目录执行 ``python -m unittest -v test_continuous_turn``。
"""

import math
import unittest

from continuous_turn.controller import (
    ContinuousTurnController,
    ContinuousTurnSettings,
    PolylinePath,
    VehicleState,
)
from continuous_turn.demo import _serpentine_path, _simulate
from continuous_turn.metacar_runner import _build_path


class PolylinePathTest(unittest.TestCase):
    def test_straight_projection(self) -> None:
        path = PolylinePath([(0.0, 0.0), (10.0, 0.0)])
        left = path.project(3.0, 1.0)
        self.assertAlmostEqual(left.station_m, 3.0, places=6)
        self.assertAlmostEqual(left.lateral_m, 1.0, places=6)
        self.assertAlmostEqual(path.project(3.0, -1.0).lateral_m, -1.0, places=6)

    def test_slice_stations(self) -> None:
        path = PolylinePath([(0.0, 0.0), (30.0, 0.0)])
        trimmed = path.slice_stations(5.0, 25.0, spacing_m=1.0)
        self.assertAlmostEqual(trimmed.length_m, 20.0, places=6)

    def test_hairpin_turn_is_detected(self) -> None:
        path = PolylinePath([(0.0, 0.0), (20.0, 0.0), (0.0, 0.2)])
        self.assertGreater(path.max_abs_turn(), math.radians(160.0))


class ControllerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = ContinuousTurnSettings()
        self.path = _serpentine_path()
        self.controller = ContinuousTurnController(self.path, self.settings)

    def test_straight_section_keeps_cruise(self) -> None:
        projection = self.path.project(0.0, 0.0)
        target, curvature, phase = self.controller._target_speed(
            projection.station_m, self.path.length_m - projection.station_m,
            self.settings.cruise_speed_mps,
        )
        self.assertLess(curvature, 0.01)
        self.assertAlmostEqual(target, self.settings.cruise_speed_mps)
        self.assertEqual(phase, "巡航")

    def test_tight_curve_reduces_target_speed(self) -> None:
        apex = self.path.project(22.0, 110.0 / 4.0)
        target, curvature, phase = self.controller._target_speed(
            apex.station_m, self.path.length_m - apex.station_m,
            self.settings.cruise_speed_mps,
        )
        self.assertGreater(curvature, 0.05)
        self.assertLess(target, self.settings.cruise_speed_mps)
        self.assertEqual(phase, "弯前减速")

    def test_target_speed_drop_is_slew_limited(self) -> None:
        self.controller.previous_target_speed = 4.4
        limited = self.controller._slew_target_speed(0.8, 0.05)
        self.assertAlmostEqual(
            limited, 4.4 - self.settings.target_drop_rate_mps2 * 0.05
        )
        self.assertGreater(limited, 4.3)

    def test_finish_envelope_is_continuous(self) -> None:
        just_outside, _, _ = self.controller._target_speed(
            station_m=self.path.length_m - 18.01, remaining_m=18.01, speed=4.4
        )
        just_inside, _, _ = self.controller._target_speed(
            station_m=self.path.length_m - 18.0, remaining_m=18.0, speed=4.4
        )
        self.assertAlmostEqual(just_outside, just_inside, delta=0.01)

    def test_too_short_finish_zone_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ContinuousTurnSettings(cruise_speed_kmh=40.0, finish_zone_m=18.0)

    def test_timeout_brakes(self) -> None:
        command = self.controller.update(
            VehicleState(0.0, 0.0, 0.0, 0.0),
            self.settings.time_limit_s, 0.05,
        )
        self.assertEqual(command.phase, "超时")
        self.assertGreater(command.brake, 0.4)
        self.assertEqual(command.throttle, 0.0)

    def test_invalid_step_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.controller.update(VehicleState(0.0, 0.0, 0.0, 0.0), 0.0, 0.0)

    def test_closed_loop(self) -> None:
        result = _simulate(self.settings, self.path)
        self.assertIsNotNone(result)
        self.assertLess(result["finish_s"], 100.0)
        self.assertLessEqual(result["peak_accel_mps2"], 5.0)
        self.assertLessEqual(result["max_lateral_m"], 2.0)


class RouteTest(unittest.TestCase):
    def test_route_is_followed(self) -> None:
        exact = _serpentine_path()
        path = PolylinePath.from_route(
            exact.points, start=exact.points[0], end=exact.points[-1],
            fillet_radius_m=None,
        )
        self.assertAlmostEqual(path.length_m, exact.length_m, delta=0.2)
        result = _simulate(ContinuousTurnSettings(), path)
        self.assertIsNotNone(result)
        self.assertLess(result["finish_s"], 100.0)

    def test_route_uses_endpoints_when_aligned(self) -> None:
        # 路线末端折返到起点附近；端点匹配时应使用整条路线，
        # 而不是把起点投影到折返段后从中间开始。
        route = [(0.0, 0.0), (10.0, 0.0), (10.0, -10.0),
                 (0.0, -10.0), (0.0, -0.5), (5.0, -0.5)]
        path = PolylinePath.from_route(
            route, start=(0.0, 0.0), end=(5.0, -0.5), fillet_radius_m=None
        )
        self.assertGreater(path.length_m, 30.0)

    def test_reversed_route_is_detected(self) -> None:
        route = [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)]
        path = PolylinePath.from_route(
            list(reversed(route)), start=(2.0, 0.0), end=(18.0, 0.0),
            fillet_radius_m=None,
        )
        self.assertAlmostEqual(path.points[0][0], 2.0, places=6)
        self.assertAlmostEqual(path.points[-1][0], 18.0, places=6)

    def test_far_start_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PolylinePath.from_route(
                [(0.0, 0.0), (10.0, 0.0)], start=(5.0, 20.0), end=(10.0, 0.0)
            )

    def test_build_path_requires_route_or_trajectory(self) -> None:
        with self.assertRaises(ValueError):
            _build_path([], [], (0.0, 0.0), (10.0, 0.0))
        path, source = _build_path(
            [(0.0, 0.0), (10.0, 0.0)], [], (0.0, 0.0), (10.0, 0.0)
        )
        self.assertEqual(source, "平台路线")
        self.assertAlmostEqual(path.length_m, 10.0, places=6)


if __name__ == "__main__":
    unittest.main()
