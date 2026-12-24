"""限速行驶路径、限速解析和离线闭环的单元测试（只使用标准库）。"""

import math
import unittest

from metacar.models import ObstacleType

from speed_limit.controller import (
    PolylinePath,
    SpeedLimitController,
    SpeedLimitSettings,
    VehicleState,
)
from speed_limit.demo import _simulate, _straight_path
from speed_limit.metacar_runner import _build_path, _parse_speed_limit


class _Sign:
    def __init__(self, extra_info, type_=ObstacleType.SPEED_LIMIT_SIGN):
        self.extra_info = extra_info
        self.type = type_


class SpeedLimitParseTest(unittest.TestCase):
    def test_parse_value(self) -> None:
        self.assertAlmostEqual(
            _parse_speed_limit([_Sign("SpeedLimit|30")]), 30.0
        )
        self.assertAlmostEqual(
            _parse_speed_limit([_Sign("SpeedLimit | 25.5")]), 25.5
        )

    def test_strictest_of_multiple_signs(self) -> None:
        signs = [_Sign("SpeedLimit|30"), _Sign("SpeedLimit|20")]
        self.assertAlmostEqual(_parse_speed_limit(signs), 20.0)

    def test_sign_without_value_uses_default(self) -> None:
        self.assertAlmostEqual(
            _parse_speed_limit([_Sign(None)], default_kmh=8.0), 8.0
        )

    def test_no_sign_returns_none(self) -> None:
        self.assertIsNone(_parse_speed_limit([]))
        self.assertIsNone(_parse_speed_limit([_Sign("", ObstacleType.CAR)]))


class ControllerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = SpeedLimitSettings()
        self.path = PolylinePath([(0.0, 0.0), (120.0, 0.0)])
        self.controller = SpeedLimitController(self.path, self.settings)

    def test_limit_margin_and_strictest_limit(self) -> None:
        self.assertAlmostEqual(self.controller.set_speed_limit(20.0), 19.0)
        # 之后的更高限速不会放宽已经收敛的严格值。
        self.assertAlmostEqual(self.controller.set_speed_limit(30.0), 19.0)
        # 更低限速会立即收紧。
        self.assertAlmostEqual(self.controller.set_speed_limit(10.0), 9.0)

    def test_target_speed_uses_limit(self) -> None:
        self.controller.set_speed_limit(20.0)
        target, _, phase = self.controller._target_speed(
            station_m=10.0, remaining_m=110.0, speed=5.0
        )
        self.assertAlmostEqual(target, 19.0 / 3.6, places=6)
        self.assertEqual(phase, "巡航")

    def test_invalid_limit_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.controller.set_speed_limit(0.0)

    def test_timeout_brakes(self) -> None:
        command = self.controller.update(
            VehicleState(0.0, 0.0, 0.0, 0.0),
            self.settings.time_limit_s, 0.05,
        )
        self.assertEqual(command.phase, "超时")
        self.assertGreater(command.brake, 0.4)
        self.assertEqual(command.throttle, 0.0)

    def test_closed_loop_does_not_exceed_limit(self) -> None:
        result = _simulate(self.settings, _straight_path(), 20.0)
        self.assertIsNotNone(result)
        self.assertLessEqual(result["max_speed_kmh"], 20.0 + 1e-6)
        self.assertLess(result["finish_s"], 200.0)
        self.assertLessEqual(result["peak_accel_mps2"], 5.0)
        self.assertLessEqual(result["max_lateral_m"], 2.0)


class PathTest(unittest.TestCase):
    def test_straight_path_projection(self) -> None:
        path = PolylinePath([(0.0, 0.0), (20.0, 0.0)])
        projection = path.project(5.0, 1.0)
        self.assertAlmostEqual(projection.station_m, 5.0, places=6)
        self.assertAlmostEqual(projection.lateral_m, 1.0, places=6)

    def test_build_path_falls_back_to_straight_line(self) -> None:
        path, source = _build_path([], [], (0.0, 0.0), (20.0, 0.0))
        self.assertEqual(source, "直线兜底")
        self.assertAlmostEqual(path.length_m, 20.0, places=6)

    def test_build_path_rejects_zero_length(self) -> None:
        with self.assertRaises(ValueError):
            _build_path([], [], (0.0, 0.0), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
