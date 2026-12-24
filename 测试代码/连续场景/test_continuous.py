"""连续场景注册表、适配器、调度器和离线闭环的单元测试（只使用标准库）。

运行：在 连续场景 目录执行 ``python -m unittest -v test_continuous``。
"""

import math
import unittest
from types import SimpleNamespace
from unittest import mock

from continuous.demo import _elements, _route, run_demo
from continuous.dispatcher import ContinuousDispatcher
from continuous.model import AdapterContext, Command, Element, ElementAdapter, VehicleState
from continuous.tasks import (
    HillParkingAdapter,
    HoldAdapter,
    ParkingAdapter,
    RouteFallbackAdapter,
    TaskLibrary,
    _normalize_control,
    _obstacles,
    build_adapter,
    get_spec,
)


def _point(x, y, z=0.0):
    return SimpleNamespace(x=x, y=y, z=z)


def _element(name, start=(0.0, 0.0), end=(20.0, 0.0), route=None):
    if route is None:
        route = (start, end)
    return Element(name, start, end, tuple(route))


def _context(name, start=(0.0, 0.0), end=(20.0, 0.0), route=None):
    return AdapterContext(
        element=_element(name, start, end, route),
        static_data=SimpleNamespace(roads=(), sub_scenes=()),
        car=SimpleNamespace(length=4.81, width=2.18),
        route=tuple(route) if route else (start, end),
        extra={"heading_rad": 0.0, "ego_id": 1},
    )


def _state(x=0.0, y=0.0, yaw=0.0, speed=0.0):
    return VehicleState(x, y, yaw, speed, speed, 0.0, 4.81, 2.18)


class SpecTest(unittest.TestCase):
    def test_all_27_tasks_are_registered(self) -> None:
        names = [
            "车辆直行", "车辆停止", "车辆跟随", "车辆紧急停止", "直角转弯",
            "U型弯", "连续转弯", "环形转弯", "限速行驶", "匝道行驶",
            "车辆变道", "辅路驶入驶出", "环岛驶入驶出", "左侧车道超车",
            "复杂路况超车", "上下坡驻车", "丁字路口通行", "十字路口通行",
            "无保护左转", "有行人右转", "垂直车道泊车", "平行车道泊车",
            "异形车道泊车", "斜坡泊车", "绿灯禁行", "车辆汇入", "车辆切出",
        ]
        for name in names:
            with self.subTest(name=name):
                self.assertIsNotNone(get_spec(name))

    def test_alias_whitespace_and_punctuation_are_ignored(self) -> None:
        self.assertEqual(get_spec("U 型弯").names[0], "U型弯")
        self.assertEqual(get_spec("辅路驶入、驶出").names[0], "辅路驶入驶出")
        self.assertEqual(get_spec("环岛驶入，驶出").names[0], "环岛驶入驶出")
        self.assertEqual(get_spec("垂直泊车").names[0], "垂直车道泊车")
        self.assertEqual(get_spec("平行泊车").names[0], "平行车道泊车")

    def test_unknown_task_returns_none(self) -> None:
        self.assertIsNone(get_spec("不存在的场景"))

    def test_every_registered_task_directory_exists(self) -> None:
        from continuous.tasks import TASK_ROOT, _TASKS

        for spec in _TASKS:
            with self.subTest(task=spec.names[0]):
                self.assertTrue((TASK_ROOT / spec.directory).is_dir())


class AdapterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.library = TaskLibrary()

    def test_straight_adapter_uses_adaptive_pedal_and_exposes_target(self) -> None:
        adapter = build_adapter(get_spec("车辆直行"),
                                _context("车辆直行"), self.library)
        command = adapter.update(_state(), 0.0, 0.05)
        self.assertEqual(command.gear, "D")
        self.assertLessEqual(command.throttle, 0.02)
        self.assertAlmostEqual(command.target_speed_mps, 8.0, places=6)
        self.assertEqual(command.phase, "巡航")

    def test_cruise_speed_reaches_task_settings(self) -> None:
        ctx = _context("车辆直行")
        ctx.extra["cruise_speed_kmh"] = 15.0
        adapter = build_adapter(get_spec("车辆直行"), ctx, self.library)
        self.assertAlmostEqual(adapter.settings.target_speed_kmh, 15.0)
        command = adapter.update(_state(), 0.0, 0.05)
        self.assertAlmostEqual(command.target_speed_mps, 15.0 / 3.6, places=3)

    def test_cruise_speed_can_raise_tuned_task_and_extends_finish_zone(self) -> None:
        route = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0)]
        ctx = _context("直角转弯", (0.0, 0.0), (20.0, 20.0), route)
        ctx.extra["cruise_speed_kmh"] = 20.0
        adapter = build_adapter(get_spec("直角转弯"), ctx, self.library)
        self.assertAlmostEqual(adapter.settings.cruise_speed_kmh, 20.0)
        needed = (20.0 / 3.6) ** 2 / (2.0 * 0.5) + 0.10
        self.assertGreaterEqual(adapter.settings.finish_zone_m, needed)

    def test_cruise_speed_can_lower_tuned_task_speed(self) -> None:
        route = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0)]
        ctx = _context("直角转弯", (0.0, 0.0), (20.0, 20.0), route)
        ctx.extra["cruise_speed_kmh"] = 8.0
        adapter = build_adapter(get_spec("直角转弯"), ctx, self.library)
        self.assertAlmostEqual(adapter.settings.cruise_speed_kmh, 8.0)

    def test_cruise_speed_is_forwarded_to_controller_api(self) -> None:
        # 09 的限速牌目标不在 Settings 里，通过 set_speed_limit 限制。
        ctx = _context("限速行驶")
        ctx.extra["cruise_speed_kmh"] = 10.0
        adapter = build_adapter(get_spec("限速行驶"), ctx, self.library)
        self.assertIsNotNone(adapter.controller.speed_limit_mps)
        self.assertLessEqual(adapter.controller.speed_limit_mps * 3.6, 10.0)

    def test_single_task_timeout_is_clamped_in_continuous_mode(self) -> None:
        adapter = build_adapter(get_spec("连续转弯"),
                                _context("连续转弯"), self.library)
        command = adapter.update(_state(), 150.0, 0.05)
        self.assertNotEqual(command.phase, "超时")

    def test_turn_adapter_exposes_curvature_limited_target(self) -> None:
        route = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0)]
        adapter = build_adapter(get_spec("直角转弯"),
                                _context("直角转弯", (0.0, 0.0), (20.0, 20.0),
                                         route), self.library)
        command = adapter.update(_state(), 0.0, 0.05)
        self.assertTrue(math.isfinite(command.steering))
        self.assertGreater(command.target_speed_mps, 0.0)
        self.assertLessEqual(command.target_speed_mps, 20.0 / 3.6 + 1e-6)

    def test_trajectory_is_used_when_global_route_cannot_cover_element(self) -> None:
        ctx = _context("车辆切出", (0.0, 0.0), (5.0, 20.0),
                       [(0.0, 0.0), (20.0, 0.0)])
        ctx.message = SimpleNamespace(trajectory=(
            _point(0.0, 0.0), _point(0.0, 10.0), _point(5.0, 20.0),
        ))
        adapter = build_adapter(get_spec("车辆切出"), ctx, self.library)
        self.assertNotIsInstance(adapter, HoldAdapter)
        self.assertIsNotNone(adapter.path)
        self.assertGreater(adapter.path.length_m, 15.0)
        command = adapter.update(_state(), 0.0, 0.05)
        self.assertTrue(math.isfinite(command.remaining_m))

    def test_unknown_element_falls_back_to_route_following(self) -> None:
        adapter = build_adapter(None, _context("未知元素"), self.library)
        self.assertIsInstance(adapter, RouteFallbackAdapter)
        command = adapter.update(_state(), 0.0, 0.05)
        self.assertTrue(math.isfinite(command.remaining_m))

    def test_flat_tasks_fall_back_to_route_following(self) -> None:
        for name in ("斜坡泊车", "绿灯禁行", "车辆汇入"):
            with self.subTest(name=name):
                self.assertIsInstance(
                    build_adapter(get_spec(name), _context(name), self.library),
                    RouteFallbackAdapter,
                )

    def test_degenerate_route_uses_brake_hold_instead_of_crashing(self) -> None:
        adapter = build_adapter(None, _context("退化路线", (0.0, 0.0), (0.0, 0.0),
                                               [(0.0, 0.0)]), self.library)
        self.assertIsInstance(adapter, HoldAdapter)
        command = adapter.update(_state(), 0.0, 0.05)
        self.assertEqual(command.throttle, 0.0)
        self.assertGreaterEqual(command.brake, 0.5)

    def test_control_normalization(self) -> None:
        control = SimpleNamespace(
            throttle=0.12, brake=0.0, steering=-0.25, gear="R",
            phase="倒车", remaining_m=3.5, target_speed_mps=1.2,
            left_blinker=True,
        )
        command = _normalize_control(control, None)
        self.assertEqual(command.gear, "R")
        self.assertAlmostEqual(command.target_speed_mps, 1.2)
        self.assertTrue(command.left_blinker)

    def test_control_without_target_keeps_none(self) -> None:
        command = _normalize_control(SimpleNamespace(throttle=0.0), None)
        self.assertIsNone(command.target_speed_mps)

    def test_generic_obstacle_conversion_for_runners_without_helper(self) -> None:
        module = self.library.controller_module(get_spec("车辆跟随"))
        lead = SimpleNamespace(
            id=2, type=None, pos_x=8.0, pos_y=1.0, ori_z=0.0,
            vel_x=2.0, vel_y=0.0, length=4.5, width=1.9,
        )
        ego = SimpleNamespace(
            id=1, type=None, pos_x=0.0, pos_y=0.0, ori_z=0.0,
            vel_x=0.0, vel_y=0.0, length=4.8, width=2.0,
        )
        broken = SimpleNamespace(
            id=3, type=None, pos_x=math.nan, pos_y=0.0, ori_z=0.0,
            vel_x=0.0, vel_y=0.0, length=4.5, width=1.9,
        )
        message = SimpleNamespace(obstacles=(lead, ego, broken))
        converted = _obstacles(None, message, 1, module)
        self.assertEqual(len(converted), 1)
        self.assertEqual(converted[0].id, 2)
        self.assertAlmostEqual(converted[0].x, 8.0)
        self.assertAlmostEqual(converted[0].vx_mps, 2.0)


class HillParkingAdapterTest(unittest.TestCase):
    def test_hill_adapter_builds_with_3d_endpoints(self) -> None:
        library = TaskLibrary()
        element = Element(
            "上下坡驻车", (0.0, 0.0), (15.0, 0.0), ((0.0, 0.0), (15.0, 0.0)),
            start_z=0.0, end_z=2.0,
        )
        ctx = AdapterContext(
            element=element, static_data=SimpleNamespace(roads=(), sub_scenes=()),
            car=SimpleNamespace(length=4.81, width=2.18), route=element.route,
            extra={"heading_rad": 0.0, "ego_id": 1},
        )
        adapter = build_adapter(get_spec("上下坡驻车"), ctx, library)
        self.assertIsInstance(adapter, HillParkingAdapter)
        command = adapter.update(
            VehicleState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.81, 2.18), 0.0, 0.05
        )
        self.assertEqual(command.gear, "D")
        self.assertTrue(math.isfinite(command.remaining_m))


class ParkingAdapterTest(unittest.TestCase):
    """21–23 泊车适配器：用任务自己的 ObservedObject 模拟平台车位。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.library = TaskLibrary()

    def _build(self, name, yaw_rad, length, width, start_xy=None):
        spec = get_spec(name)
        runner = self.library.runner_module(spec)
        slots = self.library.module(spec, "slots")
        slot = slots.ObservedObject(
            id=2, x=20.0, y=-3.0, yaw_rad=yaw_rad, vx_mps=0.0, vy_mps=0.0,
            length_m=length, width_m=width, kind="slot",
        )
        points = [SimpleNamespace(x=float(x), y=0.0, z=0.0) for x in range(41)]
        route = tuple((point.x, point.y) for point in points)
        static = SimpleNamespace(
            route=points,
            roads=(SimpleNamespace(id="r1",
                                   lanes=(SimpleNamespace(path_points=points),)),),
            sub_scenes=(),
        )
        ctx = AdapterContext(
            element=Element(name, (0.0, 0.0), (20.0, -3.0), route),
            static_data=static, car=SimpleNamespace(length=4.81, width=2.18),
            route=route, message=SimpleNamespace(obstacles=()),
            extra={"heading_rad": 0.0, "ego_id": 1},
        )
        if start_xy is not None:
            ctx.extra["start_xy"] = start_xy
        with mock.patch.object(runner, "_objects",
                               lambda message, ego_id: (slot,)):
            return build_adapter(spec, ctx, self.library)

    def test_perpendicular_parking_adapter_builds_and_drives(self) -> None:
        adapter = self._build("垂直车道泊车", math.pi / 2.0, 5.5, 3.0)
        self.assertIsInstance(adapter, ParkingAdapter)
        command = adapter.update(_state(), 0.0, 0.05)
        self.assertEqual(command.gear, "D")
        self.assertAlmostEqual(command.remaining_m, 23.5, places=6)

    def test_parallel_parking_adapter_builds_and_drives(self) -> None:
        adapter = self._build("平行车道泊车", 0.0, 6.5, 2.5)
        self.assertIsInstance(adapter, ParkingAdapter)
        self.assertIn("接近", adapter.update(_state(), 0.0, 0.05).phase)

    def test_angled_parking_adapter_builds_and_drives(self) -> None:
        adapter = self._build("异形车道泊车", math.radians(45.0), 5.5, 3.0)
        self.assertIsInstance(adapter, ParkingAdapter)
        self.assertIn("接近", adapter.update(_state(), 0.0, 0.05).phase)

    def test_parking_aisle_starts_at_entry_pose_and_plans_reverse(self) -> None:
        adapter = self._build("垂直车道泊车", math.pi / 2.0, 5.5, 3.0,
                              start_xy=(5.0, 0.0))
        self.assertIsInstance(adapter, ParkingAdapter)
        self.assertAlmostEqual(adapter.controller.path.points[0][0], 5.0)
        self.assertEqual(adapter.controller.entry, "reverse")
        self.assertFalse(any("入库段" in note for note in adapter.controller.notes))

    def test_parking_controller_receives_signed_reverse_speed(self) -> None:
        adapter = self._build("垂直车道泊车", math.pi / 2.0, 5.5, 3.0)
        captured = {}
        original = adapter.controller.update

        def capture(state, elapsed_s, step_s):
            captured["state"] = state
            return original(state, elapsed_s, step_s)

        adapter.controller.update = capture
        adapter.update(VehicleState(0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 4.81, 2.18),
                       0.0, 0.05)
        self.assertAlmostEqual(captured["state"].speed_mps, -1.0)


class _FakeAdapter(ElementAdapter):
    def __init__(self, ctx):
        self.name = ctx.element.name
        self.remaining_m = 10.0
        self.calls: list[tuple[float, float]] = []

    def update(self, state, elapsed_s, step_s, message=None) -> Command:
        self.calls.append((elapsed_s, step_s))
        return Command(throttle=0.1, brake=0.0, remaining_m=10.0,
                       target_speed_mps=3.0)


class _RaisingAdapter(ElementAdapter):
    def __init__(self):
        self.name = "故障适配器"
        self.remaining_m = 10.0

    def update(self, state, elapsed_s, step_s, message=None) -> Command:
        raise RuntimeError("模拟控制器异常")


def _message(name, elapsed, end=(10.0, 0.0)):
    return SimpleNamespace(
        scene_status=SimpleNamespace(
            sub_scene_name=name, used_time=elapsed, time_limit=100.0,
            end_point=_point(*end),
        ),
        main_vehicle=SimpleNamespace(id=1, gear=SimpleNamespace(name="DRIVE")),
    )


def _static(names):
    subscenes = tuple(
        SimpleNamespace(name=name, start_point=_point(0.0, 0.0),
                        end_point=_point(10.0, 0.0))
        for name in names
    )
    return SimpleNamespace(
        route=(_point(0.0, 0.0), _point(10.0, 0.0)),
        roads=(), sub_scenes=subscenes,
    )


class DispatcherTest(unittest.TestCase):
    def _dispatcher(self, names=("车辆直行", "直角转弯")):
        calls = []

        def factory(spec, ctx):
            adapter = _FakeAdapter(ctx)
            calls.append(adapter)
            return adapter

        dispatcher = ContinuousDispatcher(
            _static(names), SimpleNamespace(length=4.81, width=2.18),
            [(0.0, 0.0), (10.0, 0.0)], adapter_factory=factory,
        )
        return dispatcher, calls

    def test_dispatcher_passes_cruise_speed_to_adapters(self) -> None:
        captured = {}

        def factory(spec, ctx):
            captured["extra"] = dict(ctx.extra)
            return _FakeAdapter(ctx)

        dispatcher = ContinuousDispatcher(
            _static(("车辆直行",)), SimpleNamespace(length=4.81, width=2.18),
            [(0.0, 0.0), (10.0, 0.0)], adapter_factory=factory,
            cruise_speed_kmh=18.0,
        )
        dispatcher.update(_state(speed=1.0), _message("车辆直行", 0.0), 0.0)
        self.assertEqual(captured["extra"]["cruise_speed_kmh"], 18.0)

    def test_invalid_cruise_speed_is_rejected(self) -> None:
        for speed in (5.0, 70.0):
            with self.subTest(speed=speed):
                with self.assertRaises(ValueError):
                    ContinuousDispatcher(
                        _static(("车辆直行",)),
                        SimpleNamespace(length=4.81, width=2.18),
                        [(0.0, 0.0), (10.0, 0.0)], cruise_speed_kmh=speed,
                    )

    def test_elements_switch_and_each_starts_with_fresh_elapsed_time(self) -> None:
        dispatcher, calls = self._dispatcher()
        dispatcher.update(_state(speed=1.0), _message("车辆直行", 0.0), 0.0)
        dispatcher.update(_state(x=0.5, speed=1.0), _message("车辆直行", 0.1), 0.1)
        self.assertEqual(dispatcher.elements_started, ["车辆直行"])
        self.assertAlmostEqual(dispatcher.session.adapter.calls[-1][0], 0.1)

        dispatcher.update(_state(x=1.0, speed=1.0), _message("直角转弯", 0.2), 0.2)
        self.assertEqual(dispatcher.elements_started, ["车辆直行", "直角转弯"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[-1].calls[0][0], 0.0)
        dispatcher.update(_state(x=1.1, speed=1.0), _message("直角转弯", 0.25), 0.25)
        self.assertAlmostEqual(calls[-1].calls[-1][0], 0.05, places=6)

    def test_teleport_back_to_start_restarts_element(self) -> None:
        dispatcher, _ = self._dispatcher()
        dispatcher.update(_state(speed=1.0), _message("车辆直行", 0.0), 0.0)
        dispatcher.update(_state(x=20.0, speed=1.0), _message("车辆直行", 0.1), 0.1)
        dispatcher.update(_state(x=0.0, speed=1.0), _message("车辆直行", 0.2), 0.2)
        self.assertEqual(dispatcher.restarts, 1)
        self.assertEqual(dispatcher.elements_started, ["车辆直行", "车辆直行"])

    def test_empty_subscene_name_keeps_current_element(self) -> None:
        dispatcher, _ = self._dispatcher()
        dispatcher.update(_state(speed=1.0), _message("车辆直行", 0.0), 0.0)
        dispatcher.update(_state(x=0.5, speed=1.0), _message("", 0.1), 0.1)
        self.assertEqual(dispatcher.elements_started, ["车辆直行"])
        self.assertEqual(dispatcher.session.element.name, "车辆直行")

    def test_invalid_state_is_rejected(self) -> None:
        dispatcher, _ = self._dispatcher()
        with self.assertRaises(ValueError):
            dispatcher.update(
                VehicleState(math.nan, 0.0, 0.0, 1.0),
                _message("车辆直行", 0.0), 0.0,
            )

    def test_controller_exception_switches_to_route_fallback(self) -> None:
        dispatcher = ContinuousDispatcher(
            _static(("车辆直行",)), SimpleNamespace(length=4.81, width=2.18),
            [(0.0, 0.0), (10.0, 0.0)],
        )
        dispatcher.update(_state(speed=1.0), _message("车辆直行", 0.0), 0.0)
        dispatcher.session.adapter = _RaisingAdapter()
        command = dispatcher.update(
            _state(x=1.0, speed=1.0), _message("车辆直行", 0.1), 0.1
        )
        self.assertIsInstance(dispatcher.session.adapter, RouteFallbackAdapter)
        self.assertTrue(math.isfinite(command.remaining_m))

    def test_hold_adapter_is_last_resort(self) -> None:
        dispatcher = ContinuousDispatcher(
            SimpleNamespace(route=(), roads=(), sub_scenes=()),
            SimpleNamespace(length=4.81, width=2.18), (),
        )
        dispatcher.update(_state(speed=1.0),
                          _message("未知元素", 0.0, end=(0.0, 0.0)), 0.0)
        self.assertIsInstance(dispatcher.session.adapter, HoldAdapter)


class DemoTurnTest(unittest.TestCase):
    def test_demo_elements_are_chained_end_to_end(self) -> None:
        elements = _elements()
        self.assertEqual([name for name, *_ in elements],
                         ["车辆直行", "直角转弯", "车辆变道"])
        for previous, following in zip(elements, elements[1:]):
            self.assertAlmostEqual(previous[2][0], following[1][0], places=6)
            self.assertAlmostEqual(previous[2][1], following[1][1], places=6)

    def test_demo_route_ends_at_last_element(self) -> None:
        route = _route()
        self.assertEqual(route[0], (0.0, 0.0))
        self.assertAlmostEqual(route[-1][0], _elements()[-1][2][0], places=6)
        self.assertAlmostEqual(route[-1][1], _elements()[-1][2][1], places=6)

    def test_demo_runs_all_elements_within_acceleration_limit(self) -> None:
        self.assertEqual(run_demo(), 0)


if __name__ == "__main__":
    unittest.main()
