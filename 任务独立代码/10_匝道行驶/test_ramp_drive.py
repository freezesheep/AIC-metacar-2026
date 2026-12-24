"""匝道行驶路径、控制与离线闭环的单元测试（只使用标准库）。

运行：在 10_匝道行驶 目录执行 ``python -m unittest -v test_ramp_drive``。
"""

import math
import unittest

from ramp_drive.controller import (
    PolylinePath,
    RampController,
    RampSettings,
    VehicleState,
)
from ramp_drive.demo import _ramp_path, _simulate
from ramp_drive.metacar_runner import _build_path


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
        route = [(0.0, 0.0), (30.0, 0.0), (30.0, 30.0)]
        path = PolylinePath.from_route(route, (0.0, 0.0), (30.0, 30.0),
                                       fillet_radius_m=None)
        self.assertAlmostEqual(path.length_m, 60.0, places=6)
        self.assertEqual(path.points[0], (0.0, 0.0))
        self.assertEqual(path.points[-1], (30.0, 30.0))

    def test_route_can_be_reversed(self) -> None:
        route = [(30.0, 30.0), (30.0, 0.0), (0.0, 0.0)]
        path = PolylinePath.from_route(route, (0.0, 0.0), (30.0, 30.0),
                                       fillet_radius_m=None)
        self.assertEqual(path.points[0], (0.0, 0.0))
        self.assertEqual(path.points[-1], (30.0, 30.0))
        self.assertAlmostEqual(path.length_m, 60.0, places=6)

    def test_route_endpoint_is_appended_when_slightly_offset(self) -> None:
        route = [(0.0, 0.0), (10.0, 0.0)]
        path = PolylinePath.from_route(route, (0.0, 0.0), (10.0, 1.0),
                                       fillet_radius_m=None)
        self.assertAlmostEqual(path.points[-1][0], 10.0, places=6)
        self.assertAlmostEqual(path.points[-1][1], 1.0, places=6)

    def test_hairpin_route_is_rejected(self) -> None:
        route = [(0.0, 0.0), (20.0, 0.0), (0.0, 0.2)]
        with self.assertRaises(ValueError):
            PolylinePath.from_route(route, (0.0, 0.0), (0.0, 0.2),
                                    fillet_radius_m=None)


class SettingsTest(unittest.TestCase):
    def test_time_limit_is_at_most_200_seconds(self) -> None:
        RampSettings(time_limit_s=200.0)
        with self.assertRaises(ValueError):
            RampSettings(time_limit_s=200.1)

    def test_finish_zone_must_cover_braking_distance(self) -> None:
        with self.assertRaises(ValueError):
            RampSettings(cruise_speed_kmh=50.0, finish_zone_m=18.0)


class ControllerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = RampSettings()
        self.path = _ramp_path()
        self.controller = RampController(self.path, self.settings)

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
        tight = PolylinePath(
            [(0.0, 0.0), (30.0, 0.0), (30.0, 30.0)]
        ).fillet_corners(10.0)
        controller = RampController(tight, self.settings)
        apex = tight.project(20.0, 0.0)
        target, curvature, phase = controller._target_speed(
            apex.station_m, tight.length_m - apex.station_m,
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

    def test_timeout_brakes_with_ramp(self) -> None:
        command = self.controller.update(
            VehicleState(0.0, 0.0, 0.0, 0.0),
            self.settings.time_limit_s, 0.05,
        )
        self.assertEqual(command.phase, "超时")
        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)
        for _ in range(20):
            command = self.controller.update(
                VehicleState(0.0, 0.0, 0.0, 0.0),
                self.settings.time_limit_s + 0.05, 0.05,
            )
            self.assertLessEqual(
                command.brake, self.settings.stop_brake_max + 1e-9
            )
        self.assertAlmostEqual(
            command.brake, self.settings.stop_brake_max, places=6
        )

    def test_closed_loop_tracks_ramp(self) -> None:
        result = _simulate(self.settings, self.path)
        self.assertIsNotNone(result)
        self.assertLess(result["finish_s"], 200.0)
        self.assertLessEqual(result["peak_accel_mps2"], 5.0)
        self.assertLessEqual(result["max_lateral_m"], 1.0)


class BuildPathTest(unittest.TestCase):
    def test_route_is_preferred(self) -> None:
        route = [(0.0, 0.0), (30.0, 0.0), (30.0, 30.0)]
        path, source = _build_path(route, [], (0.0, 0.0), (30.0, 30.0))
        self.assertEqual(source, "平台路线")
        self.assertGreater(path.length_m, 50.0)

    def test_trajectory_is_used_when_route_is_invalid(self) -> None:
        path, source = _build_path(
            [(0.0, 0.0)], [(0.0, 0.0), (10.0, 0.0)], (0.0, 0.0), (10.0, 0.0)
        )
        self.assertEqual(source, "推荐轨迹")
        self.assertAlmostEqual(path.length_m, 10.0, places=6)

    def test_missing_both_paths_raises(self) -> None:
        with self.assertRaises(ValueError):
            _build_path([], [], (0.0, 0.0), (10.0, 0.0))


if __name__ == "__main__":
    unittest.main()
