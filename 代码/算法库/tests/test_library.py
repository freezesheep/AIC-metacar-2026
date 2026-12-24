"""统一算法库的注册表、适配器、调度器和离线闭环测试（仅标准库）。

在算法库目录执行 ``python -B -m unittest -v tests.test_library``。
"""

import importlib
import math
import sys
import tempfile
import unittest
from collections import deque
from dataclasses import replace
from inspect import signature
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from aic_algo import (
    TASKS,
    AdapterContext,
    Command,
    ContinuousDispatcher,
    Element,
    ElementAdapter,
    PolylinePath,
    VehicleState,
    build_adapter,
    get_spec,
    load_module,
    make_settings,
    run_demo,
)
from aic_algo.core.adapters import (
    HillParkingAdapter,
    HoldAdapter,
    ParkingApproachAdapter,
    ParkingAdapter,
    RouteFallbackAdapter,
    SlopeParkingAdapter,
    _normalize_control,
    _obstacles,
)
from aic_algo.core.longitudinal import ROAD_ROLLING_ACCEL_MPS2
from aic_algo.core.runner import _state as runner_state


def _point(x, y, z=0.0):
    return SimpleNamespace(x=x, y=y, z=z)


def _element(name, start=(0.0, 0.0), end=(20.0, 0.0), route=None):
    if route is None:
        route = (start, end)
    return Element(name, start, end, tuple(route))


def _context(name, start=(0.0, 0.0), end=(20.0, 0.0), route=None):
    return AdapterContext(
        element=_element(name, start, end, route),
        static_data=SimpleNamespace(roads=(), sub_scenes=(), route=()),
        car=SimpleNamespace(length=4.81, width=2.18),
        route=tuple(route) if route else (start, end),
        extra={"heading_rad": 0.0, "ego_id": 1},
    )


def _state(x=0.0, y=0.0, yaw=0.0, speed=0.0):
    return VehicleState(x, y, yaw, speed, speed, 0.0, 4.81, 2.18)


class RegistryTest(unittest.TestCase):
    def test_all_27_tasks_are_registered(self) -> None:
        names = [
            "车辆直行", "车辆停止", "车辆跟随", "车辆紧急停止", "直角转弯",
            "U型弯", "连续转弯", "环形转弯", "限速行驶", "匝道行驶",
            "车辆变道", "辅路驶入驶出", "环岛驶入驶出", "左侧车道超车",
            "复杂路况超车", "上下坡驻车", "丁字路口通行", "十字路口通行",
            "无保护左转", "有行人右转", "垂直车道泊车", "平行车道泊车",
            "异形车道泊车", "斜坡泊车", "绿灯禁行", "车辆汇入", "车辆切出",
        ]
        self.assertEqual(len(TASKS), 27)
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

    def test_every_task_controller_is_importable(self) -> None:
        for spec in TASKS:
            with self.subTest(task=spec.names[0]):
                module = importlib.import_module(spec.module_name)
                self.assertTrue(hasattr(module, spec.controller))
                if spec.settings is not None:
                    self.assertTrue(hasattr(module, spec.settings))

    def test_task_settings_with_a_cruise_speed_accept_the_unified_target(self) -> None:
        from aic_algo.core.adapters import _apply_speed, _cruise_speed_mps

        for spec in TASKS:
            settings = make_settings(spec.names[0])
            if _cruise_speed_mps(settings, None) is None:
                continue
            with self.subTest(task=spec.names[0]):
                raised = _apply_speed(settings, 30.0)
                self.assertAlmostEqual(_cruise_speed_mps(raised, None), 30.0 / 3.6)

    def test_create_controller_filters_unknown_kwargs(self) -> None:
        from aic_algo import create_controller
        path = PolylinePath([(0.0, 0.0), (50.0, 0.0), (50.0, 30.0)])
        controller = create_controller(
            "直角转弯", path=path,
            settings=make_settings("直角转弯"), unused="ignored",
        )
        self.assertEqual(type(controller).__name__, "RightTurnController")


class StopParkingTest(unittest.TestCase):
    def test_task_two_does_not_relaunch_just_before_the_stop_line(self) -> None:
        adapter = build_adapter(get_spec("车辆停止"), _context("车辆停止"))
        message = SimpleNamespace(main_vehicle=SimpleNamespace(gear="DRIVE", brake=0.0))
        step = 1.0 / 30.0
        positions_and_speeds = ((19.86, 0.28), (19.92, 0.199), (19.94, 0.116),
                                (19.95, 0.043), (19.95, 0.030), (19.95, 0.018))
        for frame, (x, speed) in enumerate(positions_and_speeds):
            command = adapter.update(_state(x, speed=speed), frame * step, step, message)
            self.assertEqual(command.throttle, 0.0)

        for frame in range(len(positions_and_speeds), 18):
            command = adapter.update(_state(19.95), frame * step, step, message)
        self.assertEqual(command.gear, "P")
        self.assertEqual((command.throttle, command.brake), (0.0, 0.0))
        self.assertAlmostEqual(adapter.controller.stop_error, 0.05)

    def test_task_two_starts_with_a_small_probe_and_trims_when_moving(self) -> None:
        adapter = build_adapter(get_spec("车辆停止"), _context("车辆停止"))
        first = adapter.update(_state(), 0.0, 1.0 / 30.0)
        moving = adapter.update(_state(0.01, speed=0.08), 1.0 / 30.0, 1.0 / 30.0)
        self.assertAlmostEqual(first.throttle, 0.0032)
        self.assertLess(moving.throttle, first.throttle)
        self.assertEqual(moving.brake, 0.0)

    def test_task_two_parks_with_zero_pedals_and_waits_for_echo(self) -> None:
        adapter = build_adapter(get_spec("车辆停止"), _context("车辆停止"))
        message = SimpleNamespace(main_vehicle=SimpleNamespace(gear=SimpleNamespace(name="DRIVE")))
        step = 0.05
        state = _state(19.98, speed=0.18)
        command = adapter.update(state, 0.0, step, message)
        self.assertEqual(command.gear, "D")
        self.assertLessEqual(command.brake, 0.10)
        self.assertEqual(command.throttle, 0.0)

        # 车速回显很小但位置仍在移动，不能单凭低速回显挂 P。
        for index in range(1, 8):
            moving = _state(19.98 + 0.007 * index, speed=0.01)
            command = adapter.update(moving, index * step, step, message)
            self.assertEqual(command.gear, "D")
            self.assertLessEqual(command.brake, 0.10)

        # 停稳后经真实适配器下发 P 和零踏板，平台 D 回显期间不累计保持时间。
        stopped = _state(moving.x)
        for index in range(8, 126):
            command = adapter.update(stopped, index * step, step, message)
            if command.gear == "P":
                self.assertEqual((command.throttle, command.brake), (0.0, 0.0))
            self.assertEqual(adapter.controller.hold_elapsed, 0.0)
        self.assertEqual(command.gear, "P")

        message.main_vehicle.gear = SimpleNamespace(name="PARKING")
        command = adapter.update(stopped, 126 * step, step, message)
        self.assertEqual(adapter.controller.hold_elapsed, 0.0)
        self.assertEqual((command.gear, command.brake), ("P", 0.0))
        for index in range(127, 227):
            command = adapter.update(stopped, index * step, step, message)
        self.assertGreaterEqual(adapter.controller.hold_elapsed, 5.0)
        self.assertEqual((command.gear, command.throttle, command.brake), ("P", 0.0, 0.0))

        # 挡位回显丢失后清零计时，避免进错挡也被视为已经驻车。
        message.main_vehicle.gear = None
        adapter.update(stopped, 227 * step, step, message)
        self.assertEqual(adapter.controller.hold_elapsed, 0.0)


class EmergencyParkingTest(unittest.TestCase):
    @staticmethod
    def _message(lead_x: float, lead_speed: float = 0.0):
        return SimpleNamespace(
            main_vehicle=SimpleNamespace(id=1, gear=SimpleNamespace(name="DRIVE")),
            obstacles=(SimpleNamespace(id=2, pos_x=lead_x, pos_y=0.0, ori_z=0.0,
                                       vel_x=lead_speed, vel_y=0.0, length=4.0, width=1.8),),
        )

    def test_parks_after_stopping_behind_lead_and_waits_for_gear_echo(self) -> None:
        adapter = build_adapter(get_spec("车辆紧急停止"), _context("车辆紧急停止"))
        message = self._message(25.05)
        step = 0.05
        for index in range(11):
            command = adapter.update(_state(19.98, speed=0.18), index * step, step, message)
        self.assertTrue(adapter.controller.holding)
        self.assertEqual(command.gear, "D")
        self.assertLessEqual(command.brake, 0.10)

        for index in range(11, 17):
            creep = _state(19.98 + 0.007 * (index - 10), speed=0.03)
            command = adapter.update(creep, index * step, step, message)
            self.assertEqual(command.gear, "D")
            self.assertLessEqual(command.brake, 0.10)

        stopped = _state(creep.x)
        for index in range(17, 130):
            command = adapter.update(stopped, index * step, step, message)
            if command.gear == "P":
                self.assertEqual((command.throttle, command.brake), (0.0, 0.0))
            self.assertEqual(adapter.controller.hold_elapsed, 0.0)
        self.assertEqual(command.gear, "P")

        message.main_vehicle.gear = SimpleNamespace(name="PARKING")
        for index in range(130, 232):
            command = adapter.update(stopped, index * step, step, message)
        self.assertEqual((command.gear, command.throttle, command.brake), ("P", 0.0, 0.0))
        self.assertGreaterEqual(adapter.controller.hold_elapsed, 5.0)

    def test_closing_in_motion_still_uses_emergency_braking(self) -> None:
        adapter = build_adapter(get_spec("车辆紧急停止"), _context("车辆紧急停止"))
        message = self._message(5.30)
        command = adapter.update(_state(speed=4.0), 0.0, 0.1, message)
        self.assertIn("紧急制动", command.phase)
        self.assertEqual((command.gear, command.throttle), ("D", 0.0))
        self.assertGreater(command.brake, 0.10)

    def test_emergency_brake_preempts_an_active_standing_start(self) -> None:
        adapter = build_adapter(get_spec("车辆紧急停止"), _context("车辆紧急停止", end=(100.0, 0.0)))
        moving_lead = self._message(16.0, lead_speed=2.0)
        first = adapter.update(_state(), 0.0, 1 / 30, moving_lead)
        self.assertEqual(first.phase, "静止起步")
        self.assertAlmostEqual(first.throttle, 0.0044)
        stopped_lead = self._message(4.55)
        command = adapter.update(_state(0.1, speed=0.75), 1 / 30, 1 / 30, stopped_lead)
        self.assertIn("紧急制动", command.phase)
        self.assertEqual((command.target_speed_mps, command.throttle), (0.0, 0.0))
        self.assertGreater(command.brake, 0.0)
        self.assertIsNone(adapter.controller.tracker.standing_start)

    def test_emergency_approach_with_delayed_brake_and_close_endpoint(self):
        for gain in (40, 55, 60):
            with self.subTest(brake_gain=gain):
                ctx = _context("车辆紧急停止", end=(46., 0.))
                ctx.extra["cruise_speed_kmh"] = 55
                adapter = build_adapter(get_spec(ctx.element.name), ctx)
                message = self._message(50.72)
                pending = deque([0.] * 4)
                x, speed, dt = 20.0, 4.75, 1 / 30
                onset = None
                for tick in range(330):
                    cmd = adapter.update(_state(x, speed=speed), tick * dt, dt, message)
                    if cmd.gear == "P":
                        break
                    if onset is None and tick > 15 and cmd.brake > 0.012:
                        onset = tick
                    pending.append(cmd.brake)
                    brake = pending.popleft()
                    accel = -gain * brake - 0.17 if brake or cmd.brake else min(1., cmd.throttle * 40 - 0.15)
                    self.assertGreater(accel, -5.0)
                    speed = max(0., speed + dt * accel)
                    x += speed * dt
                self.assertEqual(cmd.gear, "P")
                self.assertIsNotNone(onset)
                self.assertLess((tick - onset) * dt, 4.6)
                self.assertLess(abs(46 - x), 0.20)
                self.assertGreater(50.72 - x - (4.81 + 4.0) / 2, 0.40)

    def test_emergency_stop_uses_scored_endpoint_with_collision_clearance(self) -> None:
        adapter = build_adapter(get_spec("车辆紧急停止"), _context("车辆紧急停止", end=(46.0, 0.0)))
        message = self._message(50.68)
        message.obstacles[0].length = 4.5
        message.main_vehicle.brake = 0.0
        first = adapter.update(_state(26.0, speed=7.0), 0.0, 0.05, message)
        self.assertLessEqual(first.brake, 0.035)
        for frame in range(1, 15):
            command = adapter.update(_state(45.86), frame * 0.05, 0.05, message)
        controller = adapter.controller
        self.assertAlmostEqual(controller.score_station, 46.0)
        self.assertAlmostEqual(controller.stop_error, 0.14)
        self.assertLessEqual(controller.stop_target_station, 50.68 - 0.5 * (4.8 + 4.5))
        self.assertEqual((command.gear, command.throttle, command.brake), ("P", 0.0, 0.0))


class LongitudinalTest(unittest.TestCase):
    def test_bends_recover_from_rolling_drag_and_a_positive_pedal_stall(self):
        # 先带速，随后有负载地降到旧日志中 8.4 km/h 的弯中目标以下。
        for name in ("环形转弯", "连续转弯", "U型弯", "环岛驶入驶出", "车辆变道"):
            with self.subTest(task=name):
                tracker = load_module(get_spec(name), "drive").PedalTracker()
                dt = 1 / 30
                target = 8.4 / 3.6
                def launch(frame, speed, echo, brake=0., gear="D", goal=target):
                    return tracker.start_from_rest(
                        progress_m=0., speed=speed, target_speed=goal, elapsed_s=frame * dt,
                        gear_echo=gear, brake_echo=brake, throttle_echo=echo)

                self.assertIsNone(launch(0, 5., 0.))
                tracker.update(target, 5., dt)
                for i in range(91):
                    speed = 2.7 - i * 0.016
                    throttle, brake = tracker.update(target, speed, dt)
                    self.assertEqual(throttle * brake, 0.)
                self.assertGreater(throttle, 0.010)
                self.assertEqual(tracker.update(target, speed, dt, brake_only=True)[0], 0.)

                tracker.resync(0.0042, 0.)
                for _ in range(12):
                    tracker.update(target, 0., dt)
                self.assertEqual(launch(100, 0., 0.004, brake=0.08)[0], 0.)
                self.assertEqual(launch(101, 0., 0.004, gear="P")[0], 0.)
                pedal = 0.
                for i in range(102, 154):
                    pedal, phase = launch(i, 0., round(pedal, 3))
                    self.assertIn("起步", phase)
                self.assertGreater(pedal, tracker.START_THROTTLE)
                self.assertLessEqual(pedal, tracker.RESTART_MAX)
                self.assertIsNone(launch(154, 0., pedal, goal=0.))
                self.assertEqual(tracker.update(0., 0., dt)[0], 0.)

    def test_continuous_turn_releases_throttle_before_cruise_and_bend(self) -> None:
        from aic_algo.tasks.continuous_turn.drive import PedalTracker

        # 连续 3 首弯前的入场车速、踏板与目标下降斜率。模拟驱动力建立延迟。
        for delay in (2, 4, 6):
            with self.subTest(delay=delay):
                tracker = PedalTracker()
                speed, dt, accel = 34.7 / 3.6, 1 / 30, 1.86
                tracker.resync(0.1551, speed)
                tracker.accel_filtered = accel
                tracker.last_target = 55 / 3.6
                pending = deque([(0.1551, 0.0)] * delay)
                peak = 0.0
                for frame in range(215):
                    target = max(45.5 / 3.6, 55 / 3.6 - 1.2 * max(0.0, frame * dt - 3.4))
                    pending.append(tracker.update(target, speed, dt))
                    gas, brake = pending.popleft()
                    self.assertEqual(gas * brake, 0.0)
                    demand = 13 * gas - 0.35 - 0.045 * (speed - 10) - 36 * brake
                    accel += -math.expm1(-dt / 0.095) * (demand - accel)
                    speed += accel * dt
                    peak = max(peak, speed * 3.6)
                    self.assertLess(abs(accel), 4.5)
                self.assertGreater(peak, 52.0)
                self.assertLess(peak, 55.5)
                self.assertLess(speed * 3.6, 47.0)

    def test_curve_pedals_settle_with_delayed_response(self) -> None:
        from aic_algo.tasks.ring_turn.drive import PedalTracker

        dt = 1 / 30
        for gain, delay in ((30.0, 2), (85.0, 5)):
            with self.subTest(gain=gain, delay=delay):
                tracker = PedalTracker()
                speed, throttle, brake, accel = 7.7, 0.036, 0.0, 0.0
                tracker.resync(throttle, speed)
                pending = deque([(throttle, brake)] * delay)
                for frame in range(660):
                    t = frame * dt
                    # 入弯减速，弯心持速，出弯恢复加速。
                    target = 7.7 - min(1.6, max(0.0, 0.8 * (t - 2.0)))
                    target += min(2.2, max(0.0, 0.85 * (t - 9.0)))
                    tracker.brake_echo = brake
                    command = tracker.update(target, speed, dt)
                    self.assertEqual(command[0] * command[1], 0.0)
                    pending.append(command)
                    drive, stop = pending.popleft()
                    throttle += -math.expm1(-dt / 0.07) * (drive - throttle)
                    brake += -math.expm1(-dt / 0.07) * (stop - brake)
                    drag = 0.036 + 0.005 * (speed - 7.7)
                    demand = gain * (throttle - drag) - 35.0 * brake
                    accel += -math.expm1(-dt / 0.08) * (demand - accel)
                    speed += accel * dt
                    self.assertLess(abs(accel), 2.3)
                    if t >= 20.0:
                        self.assertAlmostEqual(speed, target, delta=0.10)

    def test_rolling_speed_requests_more_acceleration_than_launch(self) -> None:
        from aic_algo import PedalTracker

        tracker = PedalTracker()
        with mock.patch.object(tracker, "_pedal_command", return_value=(0.02, 0.0)) as drive:
            tracker.update(12.0, 6.0, 0.05)
        self.assertAlmostEqual(drive.call_args.args[0], ROAD_ROLLING_ACCEL_MPS2)

        tracker = PedalTracker()
        with mock.patch.object(tracker, "_launch_step", return_value=(0.01, 0.0)) as launch:
            tracker.update(12.0, 0.0, 0.05)
        self.assertLessEqual(launch.call_args.args[0], tracker._ACCEL_COMMAND_MAX)

    def test_standard_preset_matches_original_constants(self) -> None:
        from aic_algo import PedalTracker
        tracker = PedalTracker()
        self.assertAlmostEqual(tracker._LAUNCH_PEDAL_MIN, 0.01)
        self.assertEqual(tracker._LAUNCH_PROBE_MODE, "growth")
        self.assertFalse(tracker._SIGNAL)

    def test_soft_preset_keeps_probe_growth_and_long_window(self) -> None:
        from aic_algo import SoftLaunchPedalTracker
        tracker = SoftLaunchPedalTracker()
        self.assertAlmostEqual(tracker._LAUNCH_PEDAL_GROWTH, 1.35)
        self.assertAlmostEqual(tracker._LAUNCH_HOLD_WINDOW_S, 1.0)
        self.assertEqual(tracker._LAUNCH_HOLD_MODE, "stall")

    def test_signal_preset_supports_brake_only_and_hold(self) -> None:
        from aic_algo import SignalPedalTracker
        tracker = SignalPedalTracker()
        throttle, brake = tracker.update(5.0, 0.0, 0.05, brake_only=True)
        self.assertEqual(throttle, 0.0)
        self.assertGreaterEqual(brake, 0.0)
        throttle, brake = tracker.hold(0.2, 0.0, 0.05, fixed=True)
        self.assertEqual(throttle, 0.0)
        self.assertAlmostEqual(brake, 0.2)

    def test_signal_relaunch_starts_below_learned_breakaway(self) -> None:
        from aic_algo import SignalPedalTracker
        tracker = SignalPedalTracker()
        tracker.breakaway_pedal = 0.009
        tracker.update(5.0, 0.0, 0.05, crossing=True)
        # 绿灯重启从 60% 的 breakaway 踏板开始，避免速度阶跃。
        self.assertLessEqual(tracker.launch_pedal, 0.6 * 0.009 + 1e-9)

    def test_signal_probe_uses_fine_step_near_breakaway(self) -> None:
        from aic_algo import SignalPedalTracker
        tracker = SignalPedalTracker()
        tracker.phase = "起步"
        tracker.breakaway_pedal = 0.009
        tracker.launch_pedal = 0.0077
        tracker.launch_timer = tracker._LAUNCH_PROBE_HOLD_S
        tracker.accel_filtered = 0.0
        tracker._launch_step(0.8, 0.0, 0.05, False)
        self.assertAlmostEqual(tracker.launch_pedal, 0.0077 + 0.00015, places=9)

    def test_first_update_does_not_treat_cruise_speed_as_acceleration(self) -> None:
        from aic_algo import PedalTracker
        tracker = PedalTracker()
        throttle, brake = tracker.update(8.0, 8.0, 0.05)
        self.assertEqual(tracker.accel_filtered, 0.0)
        self.assertLess(throttle, 0.001)
        self.assertAlmostEqual(brake, 0.0, places=6)

    def test_standard_pedal_recovers_rolling_speed_without_false_start_braking(self) -> None:
        from aic_algo import PedalTracker

        tracker = PedalTracker()
        dt = 1 / 30
        tracker.prepare_handoff(6.6, 0.10)
        initial, brake = tracker.update(45 / 3.6, 6.6, dt)
        self.assertGreater(initial, 0.025)
        self.assertEqual(brake, 0.0)
        # 用前次直行的持续掉速工况作为输入，跨过原来触发起步斜坡的 2 m/s。
        for frame in range(1, 610):
            speed = 6.6 - 0.24 * frame * dt
            throttle, brake = tracker.update(45 / 3.6, speed, dt)
            self.assertEqual(brake, 0.0)
            self.assertFalse(tracker.ramp_active)
        self.assertGreater(throttle, initial)

        throttle, brake = tracker.update(0.5, speed, dt)
        self.assertEqual(throttle, 0.0)
        self.assertGreater(brake, 0.0)

    def test_ramp_recovery_is_for_rolling_only_and_yields_to_braking(self) -> None:
        from aic_algo.tasks.ramp_drive.drive import PedalTracker

        tracker = PedalTracker()
        start = tracker.start_from_rest(progress_m=0., speed=0., target_speed=8.,
                                        elapsed_s=0., gear_echo="D", brake_echo=0.)
        self.assertLessEqual(start[0], tracker.MAX_START_THROTTLE)
        for frame in range(71):
            speed = max(2.6, 4.0 - 0.035 * frame)
            throttle, brake = tracker.update(2.6 if frame < 40 else 6., speed, 1 / 30)
        self.assertGreater(throttle, 0.025)
        self.assertEqual(brake, 0.)
        throttle, brake = tracker.update(0., speed, 1 / 30, emergency_decel_mps2=4.)
        self.assertEqual(throttle, 0.)
        self.assertGreater(brake, 0.)

    def test_ramp_keeps_rolling_throttle_at_element_handoff(self) -> None:
        ctx = _context("匝道行驶", end=(200.0, 0.0))
        ctx.extra["cruise_speed_kmh"] = 28.0
        adapter = build_adapter(get_spec(ctx.element.name), ctx)
        message = SimpleNamespace(main_vehicle=SimpleNamespace(throttle=0.050, brake=0.0))
        initial = adapter.update(_state(2.0, speed=12.8 / 3.6), 0.0, 1 / 30, message)
        self.assertAlmostEqual(initial.throttle, 0.025)
        for frame in range(1, 45):
            command = adapter.update(_state(2 + 0.1 * frame, speed=12.8 / 3.6 - 0.008 * frame),
                                     frame / 30, 1 / 30, message)
        self.assertGreater(command.throttle, initial.throttle)
        self.assertEqual(command.brake, 0.0)

    def test_side_road_breaks_persistent_cap_on_clear_straight_and_cancels_on_traffic(self) -> None:
        ctx = _context("辅路驶入、驶出", end=(300.0, 0.0))
        ctx.extra["cruise_speed_kmh"] = 28.0
        adapter = build_adapter(get_spec(ctx.element.name), ctx)
        ego = SimpleNamespace(id=1, gear="PARKING", throttle=0.0, brake=1.0)
        message = SimpleNamespace(main_vehicle=ego, obstacles=())
        dt = 1 / 30
        state = _state(10.0, speed=17.2 / 3.6)
        self.assertEqual(adapter.update(_state(), 0.0, dt, message).throttle, 0.0)
        ego.gear, ego.brake = "DRIVE", 0.0
        obstacle = SimpleNamespace(id=7, pos_x=24.0, pos_y=0.0, ori_z=0.0,
                                   vel_x=0.0, vel_y=0.0, length=4.0, width=1.8)
        message.obstacles = (obstacle,)
        for frame in range(1, 34):
            command = adapter.update(state, frame * dt, dt, message)
            self.assertLess(command.throttle, 1.0)
        message.obstacles = ()
        for frame in range(34, 75):
            command = adapter.update(state, frame * dt, dt, message)
            if command.throttle == 1.0:
                break
        self.assertEqual(command.throttle, 1.0)
        self.assertIn("限速突破", command.phase)
        message.obstacles = (obstacle,)
        command = adapter.update(state, (frame + 1) * dt, dt, message)
        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)

    def test_task_shims_select_the_right_preset(self) -> None:
        follow = importlib.import_module("aic_algo.tasks.follow_control.drive")
        signal = importlib.import_module("aic_algo.tasks.green_no_entry.drive")
        straight = importlib.import_module("aic_algo.tasks.straight_drive.drive")
        self.assertEqual(follow.PedalTracker()._PRESET, "launch")
        self.assertEqual(signal.PedalTracker()._PRESET, "signal")
        self.assertEqual(straight.PedalTracker()._PRESET, "launch")

    def test_forward_pedal_recovers_while_rolling_and_yields_to_brake_echo(self) -> None:
        from aic_algo.tasks.follow_control.drive import PedalTracker

        tracker = PedalTracker()
        dt = 1.0 / 30.0
        initial, _ = tracker.update(28 / 3.6, 5.1, dt, throttle_echo=0.148)
        self.assertGreater(initial, 0.008)
        self.assertLessEqual(initial, 0.025)
        for frame in range(1, 61):
            throttle, brake = tracker.update(28 / 3.6, 5.1 - 0.2 * frame * dt, dt)
            self.assertEqual(brake, 0.0)
        self.assertGreater(throttle, initial)
        self.assertLess(throttle, 0.05)

        throttle, brake = tracker.update(28 / 3.6, 4.7, dt, brake_echo=0.08)
        self.assertEqual((throttle, brake), (0.0, 0.0))
        resumed, _ = tracker.update(28 / 3.6, 4.7, dt, brake_echo=0.0)
        self.assertGreater(resumed, 0.0)
        self.assertLess(resumed, initial)

    def test_forward_pedal_does_not_restart_on_small_speed_jitter(self) -> None:
        from aic_algo.core.longitudinal import ForwardPedalTracker

        tracker = ForwardPedalTracker()
        pedals = []
        for frame in range(150):
            speed = (0.0, 0.018, 0.071, 0.026)[frame % 4]
            throttle, brake = tracker.update(28 / 3.6, speed, 1 / 30)
            self.assertEqual(brake, 0.0)
            pedals.append(throttle)
        self.assertEqual(pedals[0], 0.0)
        self.assertGreater(min(pedals[-30:]), 0.015)
        self.assertLess(max(pedals), 0.05)

    def test_smooth_road_tracker_high_speed_gain_and_throttle(self) -> None:
        from aic_algo.core.longitudinal import SmoothRoadPedalTracker

        tracker = SmoothRoadPedalTracker()
        dt = 1.0 / 30.0
        for _ in range(60):
            tracker.update(25.0 / 3.6, 25.0 / 3.6, dt)
        # 25 km/h 时不能沿用低速 260 的油门增益下限，否则油门只有 0.001。
        self.assertLessEqual(tracker.throttle_gain, 20.0)
        self.assertGreater(tracker.pedal, 0.01)

    def test_junction_exit_accelerates_smoothly_with_delayed_throttle(self) -> None:
        from aic_algo.tasks.junction.drive import PedalTracker

        # 丁字路口实跑从 12 km/h 出弯，目标按 2 m/s² 上升。
        # 简化车辆响应，覆盖不同油门灵敏度和 2～5 帧执行延迟。
        dt, cruise = 1 / 30, 12 / 3.6
        for delay in (2, 3, 5):
            for gain in (205, 260, 350):
                with self.subTest(delay=delay, gain=gain):
                    tracker = PedalTracker()
                    pending = deque([0.002] * delay)
                    speed = cruise
                    for frame in range(135):
                        elapsed = (frame - 45) * dt
                        target = cruise + 2.0 * max(0.0, min(elapsed, 1.3))
                        throttle, brake = tracker.update(target, speed, dt)
                        self.assertEqual(throttle * brake, 0.0)
                        pending.append(throttle)
                        accel = gain * (pending.popleft() - 0.002) - 0.15 * (speed - cruise) - 24 * brake
                        speed += accel * dt
                        if frame >= 45:
                            self.assertLess(abs(accel), 4.5)
                        if frame == 90:
                            self.assertGreater(speed * 3.6, 18.0)

    def test_junction_exit_brakes_immediately_for_stopped_vehicle(self) -> None:
        from aic_algo.tasks.junction.controller import ObservedVehicle

        name = "丁字路口通行"
        for distance, emergency in ((16.0, False), (10.0, True)):
            with self.subTest(distance=distance):
                context = _context(name, end=(90.0, 0.0))
                controller = build_adapter(get_spec(name), context).controller
                controller.tracker.resync(0.025, 4.0)
                stopped = ObservedVehicle(2, distance, 0.0, 0.0, 0.0, 0.0, 4.6, 1.8)
                cmd = controller.update(_state(speed=4.0), 0.0, 1 / 30, (stopped,), gear_echo="D")
                self.assertEqual(cmd.target_speed_mps == 0.0, emergency)
                self.assertEqual(cmd.throttle, 0.0)
                self.assertGreater(cmd.brake, 0.0)

    def test_roundabout_tracker_adds_rolling_throttle_feedforward(self) -> None:
        from aic_algo.tasks.roundabout.drive import PedalTracker

        # 日志中 27.5 km/h 维持油门约 0.025；standard 初始增益 400 只给
        # 0.003，环岛入口会从 16 km/h 一路滑到 0。
        tracker = PedalTracker()
        high, brake = tracker.update(28.0 / 3.6, 27.5 / 3.6, 1 / 30)
        self.assertGreaterEqual(high, 0.020)
        self.assertEqual(brake, 0.0)

        tracker = PedalTracker()
        curve, brake = tracker.update(12.6 / 3.6, 12.6 / 3.6, 1 / 30)
        self.assertGreaterEqual(curve, 0.018)
        self.assertEqual(brake, 0.0)

        # 目标为 0 时不能补维持油门，否则终点/停车段会刹不住。
        tracker = PedalTracker()
        stopped, brake = tracker.update(0.0, 0.0, 1 / 30)
        self.assertEqual((stopped, brake), (0.0, 0.0))

    def test_roundabout_exit_keeps_rolling_torque_and_can_restart(self) -> None:
        from aic_algo.tasks.roundabout.drive import PedalTracker

        tracker = PedalTracker()
        dt = 1 / 30

        def step(speed, frame, target=3.5, brake_echo=0.0):
            start = tracker.start_from_rest(
                progress_m=0.0, speed=speed, target_speed=target,
                elapsed_s=frame * dt, gear_echo="D", brake_echo=brake_echo,
            )
            if start is not None:
                return start[0], start[1]
            return tracker.update(target, speed, dt, brake_echo=brake_echo)[0], "跟踪"

        step(4.0, 0)
        throttles = [step(3.5 - frame * 0.01, frame)[0] for frame in range(1, 126)]
        # 8.6 km/h 是巡航回落与低速控制的交接处，不能把仍需要的油门切成 0.0045。
        self.assertGreater(throttles[109], 0.02)
        self.assertGreaterEqual(throttles[110], throttles[109] - 0.002)
        self.assertEqual(step(2.25, 126, brake_echo=0.10)[0], 0.0)

        # 即便旧轨迹已经滑停，残留的正油门也不能阻止重新起步。
        tracker.resync(0.0045, 0.0)
        starts = [step(0.0, frame) for frame in range(127, 153)]
        self.assertIn((tracker.START_THROTTLE, "静止起步"), starts)
        self.assertLessEqual(max(pedal for pedal, _ in starts), tracker.MAX_START_THROTTLE)
        self.assertEqual(step(0.0, 153, brake_echo=0.10)[0], 0.0)
        self.assertEqual(step(0.0, 154, target=0.0)[0], 0.0)

    def test_roundabout_sliding_stop_does_not_latch_as_moving(self):
        from aic_algo.tasks.roundabout.drive import PedalTracker

        tracker = PedalTracker()
        tracker.standing_start = None
        tracker.stall_time, tracker.pedal = 0.30, 0.0045
        # 场景 5 环岛，起步第二帧尚有 0.015 m/s 余速，随后长期没有前移。
        echo = 0.004
        for i in range(90):
            speed = (0.023, 0.015, 0.003)[i] if i < 3 else 0.001
            throttle, phase = tracker.start_from_rest(
                progress_m=0.0009 if i else 0., speed=speed, target_speed=4.16,
                elapsed_s=i / 30, gear_echo="D", brake_echo=0., throttle_echo=echo)
            self.assertGreaterEqual(throttle, tracker.START_THROTTLE)
            self.assertLessEqual(throttle, tracker.RESTART_MAX)
            echo = round(throttle, 3)
        self.assertGreater(throttle, 0.007)
        for i in range(90, 120):
            result = tracker.start_from_rest(
                progress_m=(i - 90) * 0.003, speed=0.09, target_speed=4.16,
                elapsed_s=i / 30, gear_echo="D", brake_echo=0., throttle_echo=echo)
            if result is None:
                break
            echo = round(result[0], 3)
        self.assertIsNone(tracker.standing_start)
        self.assertEqual(tracker.update(0., 0.09, 1 / 30)[0], 0.)

    def test_roundabout_loaded_restart_waits_for_echo_and_stops_on_brake(self):
        from aic_algo.tasks.roundabout.drive import PedalTracker

        tracker = PedalTracker()
        tracker.standing_start = None
        tracker.stall_time, tracker.turn_load = 0.30, 1.
        echo = 0.
        for i in range(165):
            throttle, _ = tracker.start_from_rest(
                progress_m=0., speed=0., target_speed=4., elapsed_s=i / 30, gear_echo="D",
                brake_echo=0.05 if i == 164 else 0., throttle_echo=echo)
            if i < 45:
                self.assertEqual(throttle, tracker.START_THROTTLE)
            else:
                echo = round(throttle, 3)
            self.assertLessEqual(throttle, tracker.TIGHT_TURN_RESTART_MAX)
            if i == 163:
                self.assertGreater(throttle, tracker.RESTART_MAX)
        self.assertEqual(throttle, 0.)

    def test_roundabout_corner_keeps_drive_under_load_and_yields_to_braking(self):
        from aic_algo.tasks.roundabout.drive import PedalTracker

        tracker = PedalTracker()
        tracker.update(3.5, 4., 1 / 30)
        tracker.turn_load = 1.
        samples = []
        for i in range(90):
            speed = 3.5 - i * 0.029
            throttle, brake = tracker.update(3.5, speed, 1 / 30)
            if speed <= 1.7:
                samples.append(throttle)
                self.assertEqual(brake, 0.)
        self.assertGreater(min(samples), 0.035)
        self.assertGreaterEqual(samples[-1], samples[0])
        self.assertEqual(tracker.update(3.5, speed, 1 / 30, brake_echo=0.08)[0], 0.)
        self.assertEqual(tracker.update(0., 0., 1 / 30, emergency_decel_mps2=4.)[0], 0.)

    def test_roundabout_recovery_crosses_low_speed_boundary_without_throttle_drop(self):
        from aic_algo.tasks.roundabout.drive import PedalTracker

        tracker = PedalTracker()
        tracker.update(4.0, 4.0, 1 / 30)
        pedals = [tracker.update(6.0, 2.2 + i / 60, 1 / 30)[0] for i in range(70)]
        self.assertGreater(pedals[60], 0.050)
        self.assertGreaterEqual(min(pedals[66:]), pedals[65] - 0.002)
        self.assertEqual(tracker.update(6.0, 3.4, 1 / 30, brake_echo=0.05)[0], 0.0)
        self.assertEqual(tracker.update(2.0, 3.4, 1 / 30)[0], 0.0)

    def test_roundabout_delayed_pedal_after_braking(self):
        from aic_algo.tasks.roundabout.drive import PedalTracker

        for delay in (0, 3, 6):
            tracker = PedalTracker()
            tracker.update(2.0, 4.0, 1 / 30)
            pending = [(0.0, 0.0)] * delay
            speed = 2.2
            for _ in range(120):
                pending.append(tracker.update(6.0, speed, 1 / 30))
                throttle, brake = pending.pop(0)
                acceleration = 205 * throttle - 24 * brake - 0.15
                self.assertLess(acceleration, 5.0)
                speed += acceleration / 30
            self.assertGreater(speed, 5.5)

    def test_roundabout_breaks_speed_cap_after_curve(self) -> None:
        from aic_algo.tasks.roundabout.controller import (
            PolylinePath,
            RoundaboutController,
            RoundaboutSettings,
            VehicleState,
        )

        path = PolylinePath([(0.0, 0.0), (300.0, 0.0)])
        settings = RoundaboutSettings(
            cruise_speed_kmh=28.0, finish_zone_m=60.0,
        )
        controller = RoundaboutController(path, settings)
        state = VehicleState(10.0, 0.0, 0.0, 17.2 / 3.6)
        pulse = None
        for frame in range(60):
            command = controller.update(state, frame / 30.0, 1 / 30.0)
            if command.throttle >= 0.99:
                pulse = command
                break
        self.assertIsNotNone(pulse)
        self.assertIn("限速突破", pulse.phase)
        self.assertEqual(controller.breaker.pulse_count, 1)

    def test_roundabout_corner_replans_and_tracks_with_delayed_steering(self):
        from aic_algo.core.adapters import _prepare_task_road_curve
        from aic_algo.core.curve_planning import LaneEdges
        from aic_algo.core.geometry import STEERING_SPEED_LOSS
        from aic_algo.tasks.roundabout.controller import PolylinePath, RoundaboutController, RoundaboutSettings

        # 合成直角弯，内侧有折线路沿，转向和踏板各有执行延迟。
        edge = SimpleNamespace(path_points=((0., -2.), (66., -2.), (68., -4.), (68., -80.)))
        roads = (SimpleNamespace(lanes=(SimpleNamespace(right_border=edge),)),)
        edges = LaneEdges(roads)
        raw = PolylinePath(((0., 0.), (70., 0.), (70., -80.))).fillet_corners(3.)
        path, plan = _prepare_task_road_curve(get_spec("环岛驶入驶出"), raw, RoundaboutSettings(),
                                              roads, 2.18, 4.814, continuous_scene=True)
        self.assertIs(plan.path, path)
        for index in (0, -1):
            self.assertLess(math.dist(path.points[index], raw.points[index]), 1e-6)
        self.assertLess(max(map(abs, plan.curvatures)), 0.24)
        for lag in (0.10, 0.20):
            controller = RoundaboutController(path, plan.settings, curve_plan=plan)
            x, y, yaw, travel, speed = 52., 0., 0., 0., 5.5
            ax, ay, steering, dt = x - 1.5, y, 0., 1 / 30
            pending = deque([(0., 0.)] * 3)
            for frame in range(360):
                state = replace(_state(x, y, yaw, speed), travel_yaw_rad=travel)
                cmd = controller.update(state, frame * dt, dt, gear_echo="D",
                                        throttle_echo=round(pending[0][0], 3), brake_echo=pending[0][1])
                self.assertGreater(edges.body_clearance(x, y, yaw, 2.407, 1.09), 0.10)
                self.assertLess(abs(cmd.steering), 0.90)
                self.assertLess(abs(cmd.lateral_m), 0.45)
                self.assertGreater(speed * 3.6, 8.)
                pending.append((cmd.throttle, cmd.brake))
                throttle, brake = pending.popleft()
                drag = 0.28 + 3.1 * steering**2 * min(1., speed / 2.2)
                speed += (48 * throttle - 38 * brake - drag) * dt
                steering += (cmd.steering - steering) * dt / lag
                delta = speed * math.tan(-0.7 * steering) * dt / (2.7 * (1 + STEERING_SPEED_LOSS * speed**2))
                ax += speed * math.cos(yaw + delta / 2) * dt
                ay += speed * math.sin(yaw + delta / 2) * dt
                yaw += delta
                nx, ny = ax + 1.5 * math.cos(yaw), ay + 1.5 * math.sin(yaw)
                travel = math.atan2(ny - y, nx - x)
                x, y = nx, ny
                if y < -14.:
                    break
            self.assertLess(y, -14.)

    def test_roundabout_slows_before_sharp_corner(self) -> None:
        from aic_algo.tasks.roundabout.controller import (
            PolylinePath,
            RoundaboutController,
            RoundaboutSettings,
            VehicleState,
        )

        path = PolylinePath([(0.0, 0.0), (80.0, 0.0), (80.0, 70.0)])
        path = path.fillet_corners(5.0)
        settings = RoundaboutSettings(
            cruise_speed_kmh=25.0, finish_zone_m=40.0,
        )
        controller = RoundaboutController(path, settings)
        self.assertEqual(controller.tracker._PRESET, "launch")
        # 车辆先巡航，再按可用制动距离减速，不在 35 m 前直接压到弯中速度。
        far = controller._target_speed(55.0, path.length_m - 55.0, 25.0 / 3.6)
        self.assertAlmostEqual(far[0], 25.0 / 3.6)
        command = controller.update(
            VehicleState(73.0, 0.0, 0.0, 25.0 / 3.6), 0.0, 1.0 / 30.0,
        )
        self.assertEqual(command.phase, "弯前减速")
        self.assertLess(command.target_speed_mps, 4.0)
        self.assertGreaterEqual(
            command.target_speed_mps, settings.min_curve_speed_mps - 1e-9)
        self.assertGreater(command.brake, 0.01)
        exit_target, _, exit_phase = controller._target_speed(
            90.0, path.length_m - 90.0, 3.5,
        )
        self.assertEqual(exit_phase, "出弯加速")
        self.assertGreater(exit_target, command.target_speed_mps)

    def test_crossroad_plans_stop_line_and_steering_on_the_smoothed_path(self) -> None:
        from aic_algo.tasks.crossroad import scene

        radius = 24.0
        def points(offset):
            arc = [(30.0 + (radius + offset) * math.sin(math.pi * i / 60.0),
                    radius - (radius + offset) * math.cos(math.pi * i / 60.0))
                   for i in range(31)]
            return ((0.0, arc[0][1]), *arc, (arc[-1][0], 60.0))

        route = points(0.0)
        ctx = _context("十字路口通行", route[0], route[-1], route)
        ctx.static_data.roads = (SimpleNamespace(lanes=(SimpleNamespace(
            left_border=SimpleNamespace(path_points=points(-2.5)),
            right_border=SimpleNamespace(path_points=points(2.5)),
        ),)),)
        with mock.patch.object(scene, "_stop_line_station", return_value=(5.0, "R1")) as stop_line:
            adapter = build_adapter(get_spec(ctx.element.name), ctx)
        path = adapter.path
        self.assertIs(stop_line.call_args.args[1], path)
        self.assertIs(adapter.controller.curve_plan.path, path)
        self.assertEqual(adapter.controller.stop_line_station, 5.0)
        self.assertEqual(path.points[0], route[0])
        self.assertEqual(path.points[-1], route[-1])
        station = 48.0
        x, y, yaw = path.point_at(station)
        command = adapter.update(_state(x, y, yaw, 4.0), 0.0, 1.0 / 30.0)
        self.assertLess(command.steering, 0.0)

    def test_roundabout_exit_ramps_target_and_throttle(self) -> None:
        ctx = _context("环岛驶入、驶出", end=(50.0, 0.0))
        ctx.extra["cruise_speed_kmh"] = 18.0
        adapter = build_adapter(get_spec(ctx.element.name), ctx)
        dt = 1 / 30
        state = _state(23.0, speed=4.7 / 3.6)
        targets = [(1.50, 0.50, "弯前减速"), *[(5.0, 0.0, "巡航")] * 6]
        with mock.patch.object(adapter.controller, "_target_speed", side_effect=targets):
            previous = adapter.update(state, 0.0, dt)
            for frame in range(1, len(targets)):
                command = adapter.update(state, frame * dt, dt)
                self.assertGreater(command.target_speed_mps, previous.target_speed_mps)
                self.assertLessEqual(command.target_speed_mps - previous.target_speed_mps,
                                     ROAD_ROLLING_ACCEL_MPS2 * dt + 1e-9)
                # 目标和踏板继续平滑上升。
                self.assertLessEqual(command.throttle - previous.throttle, 1.5 * dt + 1e-9)
                self.assertEqual(command.brake, 0.0)
                previous = command


class GeometryTest(unittest.TestCase):
    def test_curve_speed_plan_allows_room_to_brake_before_the_bend(self) -> None:
        from aic_algo.core.geometry import braking_curve_speed

        path = PolylinePath([(0.0, 0.0), (80.0, 0.0), (80.0, 4.0)])
        def planned_speed(station):
            return braking_curve_speed(
                path, station, 28.0 / 3.6, lateral_accel_mps2=0.85,
                decel_mps2=1.2, min_curve_speed_mps=1.0,
            )

        self.assertAlmostEqual(planned_speed(40.0), 28.0 / 3.6)
        self.assertGreater(planned_speed(60.0), planned_speed(75.0))

    def test_unified_geometry_exposes_all_used_helpers(self) -> None:
        path = PolylinePath([(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)])
        self.assertIsNotNone(path.project(5.0, 1.0))
        self.assertGreaterEqual(path.length_m, 19.9)
        self.assertGreater(path.extend_straight(5.0).length_m, path.length_m)
        self.assertIsNotNone(path.slice_stations_raw(1.0, 5.0))
        self.assertTrue(hasattr(path, "curvature_ahead"))
        self.assertTrue(hasattr(path, "from_route"))
        from aic_algo import point_in_obb, obb_overlap_axes
        self.assertTrue(point_in_obb(0.0, 0.0, 0.0, 0.0,
                                     ((1.0, 0.0), (0.0, 1.0)), (1.0, 1.0)))
        self.assertTrue(obb_overlap_axes(
            0.0, 0.0, ((1.0, 0.0), (0.0, 1.0)), (1.0, 1.0),
            0.0, 0.0, 0.0, 1.0, 1.0,
        ))


class AdapterTest(unittest.TestCase):
    def test_straight_adapter_uses_adaptive_pedal_and_exposes_target(self) -> None:
        adapter = build_adapter(get_spec("车辆直行"), _context("车辆直行"))
        command = adapter.update(_state(), 0.0, 0.05)
        self.assertEqual(command.gear, "D")
        self.assertLessEqual(command.throttle, 0.02)
        self.assertAlmostEqual(command.target_speed_mps, 8.0, places=6)
        self.assertEqual(command.phase, "静止起步")

    def test_straight_keeps_rolling_control_below_the_old_launch_speed(self) -> None:
        adapter = build_adapter(get_spec("车辆直行"), _context("车辆直行"))
        command = adapter.update(_state(speed=0.12), 0.0, 0.05)
        self.assertEqual(command.phase, "低速跟踪")
        self.assertIsNone(adapter.controller.launch)
        self.assertEqual(command.brake, 0.0)

    def test_straight_rolling_pedal_is_bounded_when_speed_stalls(self) -> None:
        from aic_algo.tasks.straight_drive.drive import PedalTracker

        tracker = PedalTracker()
        tracker.accept_launch(0.71, 0.0048)
        throttle = 0.0048
        dt = 1 / 30
        for frame in range(100):
            speed = max(0.55, 0.71 - 0.016 * frame) if frame < 16 else 0.93
            previous = throttle
            throttle, brake = tracker.update(16 / 3.6, speed, dt)
            self.assertEqual(brake, 0.0)
            self.assertLessEqual(throttle, 0.0064)
            self.assertLessEqual(throttle - previous, 0.0024 * dt + 1e-9)
            self.assertLessEqual(tracker.last_target - speed, 0.24 + 1e-9)
        self.assertGreater(throttle, 0.0048)

    def test_straight_rolling_guard_allows_requested_braking(self) -> None:
        from aic_algo.tasks.straight_drive.drive import PedalTracker

        tracker = PedalTracker()
        tracker.accept_launch(1.1, 0.006)
        throttle, brake = tracker.update(0.55, 1.1, 0.05)
        self.assertEqual(throttle, 0.0)
        self.assertGreater(brake, 0.0)

    def test_straight_holds_rolling_throttle_near_six_kmh(self) -> None:
        from aic_algo.tasks.straight_drive.drive import PedalTracker

        tracker = PedalTracker()
        speed = 6 / 3.6
        target = 16 / 3.6
        dt = 1 / 30
        tracker.accept_launch(speed, 0.0048)
        for _ in range(35):
            throttle, brake = tracker.update(target, speed, dt)
            self.assertEqual(brake, 0.0)
        self.assertGreater(throttle, 0.0061)
        self.assertLessEqual(throttle, 0.0071)
        self.assertGreater(tracker.last_target - speed, 0.24)
        for speed in (speed + 0.02, speed + 0.04, speed + 0.06):
            throttle, brake = tracker.update(target, speed, dt)
            self.assertGreaterEqual(throttle, 0.0048)
            self.assertEqual(brake, 0.0)
        reduced, brake = tracker.update(target, speed + 0.13, dt)
        self.assertLess(reduced, throttle)
        self.assertEqual(brake, 0.0)

    def test_straight_roll_keeps_torque_through_platform_response_delay(self) -> None:
        from aic_algo.tasks.straight_drive.drive import PedalTracker

        tracker = PedalTracker()
        dt = 1 / 30
        tracker.accept_launch(0.62, 0.006)
        throttle, _ = tracker.update(16 / 3.6, 0.62, dt)
        self.assertAlmostEqual(throttle, 0.006)
        for speed in (0.65, 0.70, 0.80, 0.88, 0.95, 0.99):
            throttle, brake = tracker.update(16 / 3.6, speed, dt)
            self.assertGreaterEqual(throttle, 0.005)
            self.assertEqual(brake, 0.0)
        tracker.brake_echo = 0.1
        throttle, _ = tracker.update(16 / 3.6, 0.99, dt)
        self.assertEqual(throttle, 0.0)
        self.assertIsNone(tracker.rolling_window_speed)

    def test_straight_rolling_drop_can_correct_before_the_full_response_window(self) -> None:
        from aic_algo.tasks.straight_drive.drive import PedalTracker

        tracker = PedalTracker()
        speed = 1.85
        dt = 0.03
        tracker.accept_launch(speed, 0.0052)
        for sample in (1.85, 1.843, 1.832, 1.822, 1.811):
            throttle, brake = tracker.update(16 / 3.6, sample, dt)
            self.assertAlmostEqual(throttle, 0.0052)
            self.assertEqual(brake, 0.0)
        throttle, brake = tracker.update(16 / 3.6, 1.800, dt)
        self.assertGreater(throttle, 0.0052)
        self.assertLess(throttle, 0.0054)
        self.assertEqual(brake, 0.0)

    def test_straight_initial_throttle_waits_for_drive_and_released_brake(self) -> None:
        adapter = build_adapter(get_spec("车辆直行"), _context("车辆直行"))
        vehicle = SimpleNamespace(gear="PARKING", brake=1.0)
        message = SimpleNamespace(main_vehicle=vehicle)
        for time_s, gear, brake in ((0.0, "PARKING", 1.0), (0.05, "DRIVE", 0.05)):
            vehicle.gear, vehicle.brake = gear, brake
            command = adapter.update(_state(), time_s, 0.05, message)
            self.assertEqual(command.phase, "起步等待松刹")
            self.assertEqual((command.throttle, command.brake), (0.0, 0.0))
        vehicle.brake = 0.0
        command = adapter.update(_state(), 0.10, 0.05, message)
        self.assertEqual(command.phase, "静止起步")
        self.assertAlmostEqual(command.throttle, 0.007)

    def test_flat_road_path_tasks_wire_standing_start(self) -> None:
        # 限速、变道、切出、U 型弯、环形转弯都是平路 D 挡自由加速，
        # 复用同一个静止起步。
        for name, initial in (
            ("限速行驶", 0.0070), ("车辆切出", 0.0042), ("车辆变道", 0.0044),
            ("U型弯", 0.0044), ("环形转弯", 0.0042), ("直角转弯", 0.0044),
            ("连续转弯", 0.0036), ("匝道行驶", 0.0044), ("环岛驶入驶出", 0.0056),
            ("辅路驶入驶出", 0.0044),
        ):
            with self.subTest(task=name):
                adapter = build_adapter(get_spec(name), _context(name))
                vehicle = SimpleNamespace(gear="PARKING", brake=1.0)
                message = SimpleNamespace(main_vehicle=vehicle)
                for time_s, gear, brake in ((0.0, "PARKING", 1.0), (0.05, "DRIVE", 0.05)):
                    vehicle.gear, vehicle.brake = gear, brake
                    command = adapter.update(_state(), time_s, 0.05, message)
                    self.assertEqual(command.phase, "起步等待松刹")
                    self.assertEqual((command.throttle, command.brake), (0.0, 0.0))
                vehicle.brake = 0.0
                command = adapter.update(_state(), 0.10, 0.05, message)
                self.assertEqual(command.phase, "静止起步")
                self.assertAlmostEqual(command.throttle, initial)

    def test_intersection_tasks_launch_from_standstill_on_go(self) -> None:
        # 路口任务绿灯/放行时从静止起步也复用同一套 StandingStart。
        for name in ("丁字路口通行", "无保护左转", "有行人右转"):
            with self.subTest(task=name):
                adapter = build_adapter(get_spec(name), _context(name))
                ego = SimpleNamespace(id=1, gear="DRIVE")
                message = SimpleNamespace(
                    main_vehicle=ego, obstacles=(), traffic_light_groups=(),
                )
                ego.brake = 1.0
                command = adapter.update(_state(), 0.0, 0.05, message)
                self.assertEqual(command.phase, "起步等待松刹")
                self.assertEqual((command.throttle, command.brake), (0.0, 0.0))
                ego.brake = 0.0
                command = adapter.update(_state(), 0.10, 0.05, message)
                self.assertEqual(command.phase, "静止起步")
                self.assertAlmostEqual(command.throttle, 0.0042)

    def test_merge_waits_for_drive_feedback_and_a_clear_gap_before_launching(self) -> None:
        spec = get_spec("车辆汇入")
        module = load_module(spec, "controller")
        planning = load_module(spec, "planning")
        path = PolylinePath([(0.0, 0.0), (80.0, 0.0)])
        plan = planning.MergePlan(path, (80.0, 0.0), "测试路线", "辅路", "主路", 18.0, 35.0, True, ())
        with mock.patch.object(planning, "build_plan", return_value=plan):
            adapter = build_adapter(spec, _context("车辆汇入", end=(80.0, 0.0)))
        ego = SimpleNamespace(id=1, gear="PARKING", brake=0.05)
        message = SimpleNamespace(main_vehicle=ego, obstacles=())
        self.assertEqual(adapter.update(_state(), 0.0, 0.05, message).throttle, 0.0)
        ego.gear = "DRIVE"
        self.assertEqual(adapter.update(_state(), 0.05, 0.05, message).throttle, 0.0)
        ego.brake = 0.0
        blocker = module.Obstacle(2, 5.0, 0.0, 0.0, 0.0, 0.0, 4.8, 2.0)
        with mock.patch.object(adapter.scene, "_obstacles", return_value=(blocker,)):
            self.assertEqual(adapter.update(_state(), 0.10, 0.05, message).throttle, 0.0)
        command = adapter.update(_state(), 0.15, 0.05, message)
        self.assertEqual(command.phase, "静止起步")
        self.assertAlmostEqual(command.throttle, 0.0042)

    def test_merge_and_cut_out_accept_measured_crawl_and_recover_after_stopping(self) -> None:
        from aic_algo.tasks.merge.drive import PedalTracker as MergeTracker
        from aic_algo.tasks.cut_out.drive import PedalTracker as CutOutTracker
        for tracker_type in (MergeTracker, CutOutTracker):
            with self.subTest(task=tracker_type.__module__):
                tracker = tracker_type()
                dt = 1 / 30
                progress = pedal = 0.0
                phases = []
                for frame in range(170):
                    # 模拟切出实跑：每隔几帧速度回落，但在车道上持续缓慢前移。
                    moving = 25 <= frame < 100
                    speed = (0.01 if frame % 4 == 0 else 0.08) if moving else 0.0
                    progress += speed * dt
                    cmd = tracker.start_from_rest(
                        progress_m=progress, speed=speed, target_speed=3.0,
                        elapsed_s=frame * dt, gear_echo="D", brake_echo=0.,
                        throttle_echo=pedal if frame >= 20 else 0.,
                    )
                    if cmd is None:
                        pedal, brake = tracker.update(3.0, speed, dt)
                        self.assertEqual(brake, 0.0)
                        phases.append("滚动")
                    else:
                        pedal, phase = cmd
                        phases.append(phase)
                    if frame < 20:
                        self.assertAlmostEqual(pedal, tracker.START_THROTTLE)
                    if frame == 94:
                        self.assertGreater(pedal, tracker.LOW_SPEED_THROTTLE_FLOOR)
                self.assertIn("交接低速控制", phases[25:50])
                self.assertTrue(all(p == "滚动" for p in phases[50:100]))
                self.assertEqual(phases[-1], "静止起步")
                self.assertGreater(pedal, tracker.START_THROTTLE)
                self.assertLessEqual(pedal, tracker.MAX_START_THROTTLE)
                cmd = tracker.start_from_rest(progress_m=progress + 0.01, speed=0.10, target_speed=3.0,
                                              elapsed_s=170 * dt, gear_echo="D", brake_echo=0.,
                                              throttle_echo=pedal)
                self.assertLess(cmd[0], pedal)

    def test_cut_out_launch_steering_builds_with_speed(self) -> None:
        ctx = _context("车辆切出", (0., 0.), (30., 10.), ((0., 0.), (30., 10.)))
        adapter = build_adapter(get_spec("车辆切出"), ctx)
        for frame in range(20):
            cmd = adapter.update(_state(), frame / 30, 1 / 30)
            self.assertLessEqual(abs(cmd.steering), 0.08)
        for frame in range(20, 50):
            cmd = adapter.update(_state(x=(frame - 20) * 0.02, speed=0.60), frame / 30, 1 / 30)
        self.assertGreater(abs(cmd.steering), 0.08)

    def test_crawl_rebound_still_releases_pedal_for_a_hard_acceleration(self) -> None:
        from aic_algo.tasks.cut_out.drive import PedalTracker
        tracker = PedalTracker()
        tracker.accept_launch(0.18, 0.0056)
        tracker.update(3., 0.04, 1 / 30)
        previous = tracker.pedal
        pedal, brake = tracker.update(3., 0.18, 1 / 30)
        self.assertGreater(tracker.rolling_frame_accel, 4.)
        self.assertLess(pedal, previous)
        self.assertEqual(brake, 0.)

    def test_follow_launches_from_standstill_with_standing_start(self) -> None:
        # 跟随实测对首次给油更敏感，保持标准起步流程与独立标定。
        adapter = build_adapter(get_spec("车辆跟随"), _context("车辆跟随"))
        ego = SimpleNamespace(id=1, gear="DRIVE")
        message = SimpleNamespace(main_vehicle=ego, obstacles=())
        ego.brake = 1.0
        command = adapter.update(_state(), 0.0, 0.05, message)
        self.assertEqual(command.phase, "起步等待松刹")
        self.assertEqual((command.throttle, command.brake), (0.0, 0.0))
        ego.brake = 0.0
        command = adapter.update(_state(), 0.10, 0.05, message)
        self.assertEqual(command.phase, "静止起步")
        self.assertAlmostEqual(command.throttle, 0.0044)

    def test_follow_uses_speed_limit_rolling_launch_after_handoff(self) -> None:
        from aic_algo.tasks.follow_control.drive import PedalTracker as FollowTracker
        from aic_algo.tasks.speed_limit.drive import PedalTracker as SpeedLimitTracker

        follow, limit = FollowTracker(), SpeedLimitTracker()
        self.assertIs(follow._hold_rolling_torque.__func__, limit._hold_rolling_torque.__func__)
        follow.accept_launch(1.27, 0.0032)
        limit.accept_launch(1.27, 0.0048)
        for frame in range(45):
            speed = 1.27 + 0.05 * math.sin(frame * 0.2)
            follow_command = follow.update(19 / 3.6, speed, 1 / 30)
            limit_command = limit.update(19 / 3.6, speed, 1 / 30)
            self.assertLess(follow_command[0], limit_command[0])
            self.assertGreater(follow_command[0], 0.0)
            self.assertLessEqual(follow_command[0], 0.0042)
            self.assertEqual(follow_command[1], 0.0)

    def test_follow_rolling_guard_releases_before_the_measured_spike(self) -> None:
        from aic_algo.tasks.follow_control.drive import PedalTracker

        tracker = PedalTracker()
        tracker.accept_launch(1.0, 0.004)
        for speed in (1.0, 1.034, 1.089):
            throttle, brake = tracker.update(19 / 3.6, speed, 1 / 30)
        earlier, brake = tracker.update(19 / 3.6, 1.179, 1 / 30)
        self.assertLess(earlier, throttle)
        self.assertGreater(earlier, 0.0)
        self.assertEqual(brake, 0.0)

    def test_follow_recovers_after_grace_and_brakes_on_reacquisition(self):
        from aic_algo.tasks.follow_control.controller import FollowController, FollowSettings, ObservedVehicle

        for speed in (2.5, 4.0):
            controller = FollowController((0, 0), (150, 0), FollowSettings(cruise_speed_kmh=28))
            state = _state(0, speed=speed)
            lead = ObservedVehicle(1, 12.8 + 0.45 * speed, 0, 0, speed, 0, 4.8, 2)
            first = controller.update(state, 0.0, 1 / 30, (lead,))
            for i in range(1, 46):
                cmd = controller.update(state, i / 30, 1 / 30, ())
                if i <= 15:
                    self.assertEqual(cmd.target_speed_mps, first.target_speed_mps)
            self.assertGreater(cmd.throttle, 0.020)
            close = replace(lead, x=9.6)
            cmd = controller.update(state, 46 / 30, 1 / 30, (close,))
            self.assertEqual(cmd.throttle, 0.0)
            self.assertGreater(cmd.brake, 0.0)
            self.assertEqual(controller.tracker.recovery_rise_per_s, 0.0)

    def test_follow_gap_with_delayed_pedals_and_lead_beyond_checkpoint(self) -> None:
        from aic_algo.tasks.follow_control.controller import FollowController, FollowSettings, ObservedVehicle

        for delay in (0, 3, 6):
            with self.subTest(delay=delay):
                settings = FollowSettings(cruise_speed_kmh=55, finish_speed_mps=15)
                controller = FollowController((0, 0), (52, 0), settings)
                x, lead_x, speed, lead_speed = 0.0, 29.0, 12.0, 7.0
                pending = [(0.0, 0.0)] * delay
                dt = 1 / 30
                for frame in range(400):
                    lead = ObservedVehicle(1, lead_x, 0, 0, lead_speed, 0, 4.8, 2.0)
                    command = controller.update(_state(x, speed=speed), frame * dt, dt, (lead,))
                    self.assertIsNotNone(command.bumper_gap_m)
                    self.assertGreater(command.bumper_gap_m, 5.0)
                    pending.append((command.throttle, command.brake))
                    throttle, brake = pending.pop(0)
                    speed = max(0.0, speed + dt * (22 * throttle - 24 * brake - 0.15))
                    if frame >= 70:
                        lead_speed = max(0.0, lead_speed - 2.2 * dt)
                    x += speed * dt
                    lead_x += lead_speed * dt
                self.assertGreater(lead_x, controller.path.length_m)

    def test_follow_front_gap_cancels_launch_before_braking_and_restarts_when_clear(self) -> None:
        from aic_algo.tasks.follow_control.controller import (
            FollowController, FollowSettings, ObservedVehicle, VehicleState,
        )

        controller = FollowController((0.0, 0.0), (100.0, 0.0), FollowSettings())
        stopped = VehicleState(0.0, 0.0, 0.0, 0.0, 4.8, 2.0)
        command = controller.update(stopped, 0.0, 0.05, ())
        self.assertAlmostEqual(command.throttle, 0.0044)

        lead = ObservedVehicle(2, 9.0, 0.0, 0.0, 0.0, 0.0, 4.8, 2.0)
        moving = VehicleState(0.015, 0.0, 0.0, 0.5, 4.8, 2.0)
        command = controller.update(moving, 0.05, 0.05, (lead,))
        self.assertEqual(command.phase, "车距不足，制动")
        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)
        self.assertIsNone(controller.launch)
        for frame in range(2, 9):
            command = controller.update(stopped, frame * 0.05, 0.05, (lead,))
            self.assertEqual(command.throttle, 0.0)
            self.assertLessEqual(command.brake, 0.10)
        clear = replace(lead, id=3, x=20.0)
        command = controller.update(stopped, 0.45, 0.05, (clear,))
        self.assertEqual(command.phase, "静止起步")
        self.assertAlmostEqual(command.throttle, 0.0044)

    def test_cruise_speed_reaches_task_settings(self) -> None:
        ctx = _context("车辆直行")
        ctx.extra["cruise_speed_kmh"] = 15.0
        adapter = build_adapter(get_spec("车辆直行"), ctx)
        self.assertAlmostEqual(adapter.settings.target_speed_kmh, 15.0)
        command = adapter.update(_state(), 0.0, 0.05)
        self.assertAlmostEqual(command.target_speed_mps, 15.0 / 3.6, places=3)

    def test_cruise_speed_can_raise_tuned_task_and_extends_finish_zone(self) -> None:
        route = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0)]
        ctx = _context("直角转弯", (0.0, 0.0), (20.0, 20.0), route)
        ctx.extra["cruise_speed_kmh"] = 20.0
        adapter = build_adapter(get_spec("直角转弯"), ctx)
        self.assertAlmostEqual(adapter.settings.cruise_speed_kmh, 20.0)
        needed = (20.0 / 3.6) ** 2 / (2.0 * 0.5) + 0.10
        self.assertGreaterEqual(adapter.settings.finish_zone_m, needed)

    def test_cruise_speed_can_lower_tuned_task_speed(self) -> None:
        route = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0)]
        ctx = _context("直角转弯", (0.0, 0.0), (20.0, 20.0), route)
        ctx.extra["cruise_speed_kmh"] = 8.0
        adapter = build_adapter(get_spec("直角转弯"), ctx)
        self.assertAlmostEqual(adapter.settings.cruise_speed_kmh, 8.0)

    def test_speed_limit_uses_conservative_speed_until_sign_and_respects_cruise(self) -> None:
        ctx = _context("限速行驶")
        ctx.extra["cruise_speed_kmh"] = 10.0
        adapter = build_adapter(get_spec("限速行驶"), ctx)
        self.assertIsNone(adapter.controller.speed_limit_mps)
        self.assertAlmostEqual(adapter.update(_state(), 0.0, 0.05).target_speed_mps * 3.6, 9.0)
        self.assertAlmostEqual(adapter.controller.set_speed_limit(20.0), 10.0)

    def test_speed_limit_sign_caps_checkpoint_speed_and_pulse(self) -> None:
        ctx = _context("限速行驶", end=(79.0, 0.0))
        ctx.extra["cruise_speed_kmh"] = 55.0
        adapter = build_adapter(get_spec("限速行驶"), ctx)
        message = SimpleNamespace(
            main_vehicle=SimpleNamespace(gear="DRIVE", brake=0.0),
            obstacles=(SimpleNamespace(extra_info="SpeedLimit|20"),),
        )
        speed_at_breakpoint = 17.2 / 3.6
        command = adapter.update(_state(x=14.0, speed=speed_at_breakpoint), 0.0, 0.05, message)
        self.assertAlmostEqual(command.target_speed_mps * 3.6, 19.0)
        self.assertLess(command.throttle, 1.0)
        for frame, station in enumerate((70.0, 72.4, 77.0, 78.2, 79.0, 79.5), start=1):
            with self.subTest(station=station):
                command = adapter.update(_state(x=station, speed=19.0 / 3.6), frame * 0.05, 0.05,
                                         message)
                self.assertAlmostEqual(command.target_speed_mps * 3.6, 19.0)
        # 目标下降的当帧即执行低限速，旧目标平滑不得延迟收油。
        message.obstacles = (SimpleNamespace(extra_info="SpeedLimit|10"),)
        command = adapter.update(_state(x=78.5, speed=19.0 / 3.6), 0.35, 0.05, message)
        self.assertAlmostEqual(command.target_speed_mps * 3.6, 9.0)
        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)

    def test_adapter_forwards_elapsed_time_past_the_old_task_limits(self) -> None:
        for name in ("连续转弯", "车辆停止", "车辆跟随", "车辆紧急停止", "十字路口通行"):
            with self.subTest(task=name):
                adapter = build_adapter(get_spec(name), _context(name))
                controller_update = adapter.controller.update
                with mock.patch.object(adapter.controller, "update", wraps=controller_update) as update:
                    # 保留控制器签名供适配器识别障碍、挡位等输入。
                    update.__signature__ = signature(controller_update)
                    command = adapter.update(_state(speed=2.0), 300.0, 0.05)
                self.assertEqual(update.call_args.kwargs["elapsed_s"], 300.0)
                self.assertGreater(command.target_speed_mps, 0.0)

    def test_continuous_turn_launch_softens_breakaway_with_pedal_delay(self) -> None:
        for opening_bend in (False, True):
            with self.subTest(opening_bend=opening_bend):
                self._simulate_continuous_turn_launch(opening_bend)

    def _simulate_continuous_turn_launch(self, opening_bend) -> None:
        route = ((0.0, 0.0), (45.0, 0.0), (60.0, 8.0), (90.0, 35.0), (300.0, 35.0))
        cases = [(0.0039, 1530.0, 2), (0.0047, 900.0, 2), (0.0050, 840.0, 3)]
        if opening_bend:
            cases.append((0.0058, 900.0, 3))
        for breakaway, gain, delay in cases:
            with self.subTest(breakaway=breakaway, gain=gain, delay=delay):
                ctx = _context("连续转弯", route[0], route[-1], route)
                ctx.extra["cruise_speed_kmh"] = 18.0
                if opening_bend:
                    ctx.static_data.sub_scenes = (SimpleNamespace(name="连续转弯"), SimpleNamespace(name="车辆直行"))
                adapter = build_adapter(get_spec("连续转弯"), ctx)
                ego = SimpleNamespace(gear="DRIVE", brake=0.0, throttle=0.0)
                dt = 1 / 30
                speed = distance = applied = accel = peak = 0.0
                pending = [0.0] * delay
                rolling = False
                near_four_s = 0.0
                for frame in range(450):
                    t = frame * dt
                    echo = speed if rolling else abs(0.023 * math.sin(47 * t))
                    ego.throttle = applied
                    message = SimpleNamespace(main_vehicle=ego) if opening_bend else None
                    command = adapter.update(_state(distance, 0.0, speed=echo), t, dt, message)
                    self.assertEqual(command.target_speed_mps, 5.0)
                    if frame == 0:
                        self.assertIn("起步", command.phase)
                        self.assertLessEqual(command.throttle, 0.0050 if opening_bend else 0.004)
                    if opening_bend and not rolling:
                        self.assertLessEqual(command.throttle, 0.0070)
                    pending.append(command.throttle)
                    applied += -math.expm1(-dt / 0.055) * (pending.pop(0) - applied)
                    rolling = rolling or applied >= breakaway
                    if rolling:
                        # 延迟后一阶踏板响应，加上静、动摩擦差和起步扭矩建立过程。
                        drive_accel = gain * max(0.0, applied - 0.002) - 0.30 - 0.37 * speed
                        drive_accel -= 20.0 * command.brake
                        accel += -math.expm1(-dt / 0.082) * (drive_accel - accel)
                        next_speed = max(0.0, speed + accel * dt)
                        peak = max(peak, abs(next_speed - speed) / dt)
                        if command.phase == "起步提速" and 3.8 <= accel <= 4.2:
                            near_four_s += dt
                        distance += (speed + next_speed) * dt / 2
                        speed = next_speed
                    if speed >= 4.5:
                        break
                self.assertGreaterEqual(speed, 4.5)
                self.assertLess(peak, 5.0)
                if opening_bend:
                    self.assertGreaterEqual(near_four_s, 0.3)

    def test_opening_bend_counts_only_confirmed_throttle_after_frame_gap(self) -> None:
        from aic_algo.tasks.continuous_turn.drive import SceneStartPedalTracker

        start = SceneStartPedalTracker().standing_start

        def step(t, echo):
            start.update(progress_m=0.0, speed=0.0, target_speed=6.8, elapsed_s=t,
                         drive_ready=True, throttle_echo=echo)
            return start.throttle

        for frame in range(30):
            self.assertAlmostEqual(step(frame / 30, 0.0), 0.0050)
        # 实跑从 0.97 s 跳到 4.44 s，不能把缺失的时间算作踏板已执行。
        for frame in range(5):
            self.assertAlmostEqual(step(4.44 + frame / 30, 0.0050), 0.0050)
        for frame in range(5, 20):
            self.assertAlmostEqual(step(4.44 + frame / 30, 0.0050), 0.0054)

    def test_opening_bend_does_not_stack_throttle_at_crawl_speed(self) -> None:
        from aic_algo.tasks.continuous_turn.drive import SceneStartPedalTracker

        start = SceneStartPedalTracker()._new_standing_start()
        dt = 1 / 30
        distance = 0.0
        for frame in range(60):
            # 模拟踏板已回显，但车速到 1.5 km/h 后暂时不再上升。
            speed = min(1.5 / 3.6, frame * dt)
            distance += speed * dt
            phase = start.update(progress_m=distance, speed=speed, target_speed=5.0,
                                 elapsed_s=frame * dt, drive_ready=True, throttle_echo=start.throttle)
            self.assertLessEqual(start.throttle, 0.0077)
        self.assertEqual(phase, "起步提速")
        self.assertGreaterEqual(start.throttle, start.ceiling)

    def test_opening_bend_accepts_forward_crawl_before_path_start(self) -> None:
        route = ((0., 0.), (50., 0.), (60., -12.))
        ctx = _context("连续转弯", route[0], route[-1], route)
        ctx.static_data.sub_scenes = (SimpleNamespace(name="连续转弯"), SimpleNamespace(name="车辆直行"))
        adapter = build_adapter(get_spec("连续转弯"), ctx)
        ego = SimpleNamespace(gear="DRIVE", brake=0., throttle=0.)
        message = SimpleNamespace(main_vehicle=ego)
        phases = []
        x = -0.6
        dt = 1 / 30
        for frame in range(90):
            speed = 0.0 if frame < 33 else 0.09
            x += speed * dt
            cmd = adapter.update(_state(x, 0.42, yaw=0.18, speed=speed), frame * dt, dt, message)
            if frame < 30:
                self.assertAlmostEqual(cmd.throttle, 0.0050)
                self.assertLessEqual(abs(cmd.steering), 0.10)
            else:
                ego.throttle = cmd.throttle
            phases.append(cmd.phase)
        self.assertEqual(adapter.controller.last_station, 0.)
        self.assertIn("起步提速", phases[33:65])
        self.assertGreater(cmd.throttle, 0.0050)

    def test_calibrated_standing_start_keeps_the_pedal_within_its_probe_limit(self) -> None:
        adapter = build_adapter(get_spec("连续转弯"), _context("连续转弯"))
        for frame in range(150):
            dt = 1 / 30
            command = adapter.update(_state(speed=abs(0.023 * math.sin(frame))), frame * dt, dt)
            self.assertLessEqual(command.throttle, 0.0052)
            self.assertEqual(command.brake, 0.0)
        self.assertEqual(command.phase, "静止起步")
        self.assertAlmostEqual(command.throttle, 0.0052)

    def test_turn_adapter_exposes_curvature_limited_target(self) -> None:
        route = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0)]
        adapter = build_adapter(get_spec("直角转弯"),
                                _context("直角转弯", (0.0, 0.0), (20.0, 20.0),
                                         route))
        command = adapter.update(_state(), 0.0, 0.05)
        self.assertTrue(math.isfinite(command.steering))
        self.assertGreater(command.target_speed_mps, 20.0 / 3.6)
        self.assertLessEqual(command.target_speed_mps, adapter.settings.cruise_speed_mps)
        plan = adapter.controller.plan
        apex = max(plan.stations, key=lambda station: abs(plan.curvature_at(station)))
        target, curvature, _ = plan.speed_at(apex, adapter.path.length_m - apex, 0.0)
        self.assertLess(target, command.target_speed_mps)
        self.assertLessEqual(target**2 * abs(curvature), 1.2 + 1e-8)

    def test_trajectory_is_used_when_global_route_cannot_cover_element(self) -> None:
        ctx = _context("车辆切出", (0.0, 0.0), (5.0, 20.0),
                       [(0.0, 0.0), (20.0, 0.0)])
        ctx.message = SimpleNamespace(trajectory=(
            _point(0.0, 0.0), _point(0.0, 10.0), _point(5.0, 20.0),
        ))
        adapter = build_adapter(get_spec("车辆切出"), ctx)
        self.assertNotIsInstance(adapter, HoldAdapter)
        self.assertIsNotNone(adapter.path)
        self.assertGreater(adapter.path.length_m, 15.0)
        command = adapter.update(_state(), 0.0, 0.05)
        self.assertTrue(math.isfinite(command.remaining_m))

    def test_unknown_element_falls_back_to_route_following(self) -> None:
        adapter = build_adapter(None, _context("未知元素"))
        self.assertIsInstance(adapter, RouteFallbackAdapter)
        command = adapter.update(_state(), 0.0, 0.05)
        self.assertTrue(math.isfinite(command.remaining_m))

    def test_degenerate_route_uses_brake_hold_instead_of_crashing(self) -> None:
        adapter = build_adapter(None, _context("退化路线", (0.0, 0.0), (0.0, 0.0),
                                               [(0.0, 0.0)]))
        self.assertIsInstance(adapter, HoldAdapter)
        command = adapter.update(_state(), 0.0, 0.05)
        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)
        self.assertLessEqual(command.brake, 0.10)
        command = adapter.update(_state(), 0.12, 0.05)
        self.assertEqual((command.gear, command.brake), ("P", 0.0))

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

    def test_control_normalization_accepts_enum_gear_and_blinker(self) -> None:
        control = SimpleNamespace(
            throttle=0.1, brake=0.0, steering=0.0,
            gear=SimpleNamespace(name="REVERSE"), phase="倒车",
            target_mps=1.0, blinker="left", finished=True,
        )
        command = _normalize_control(control, None)
        self.assertEqual(command.gear, "R")
        self.assertTrue(command.left_blinker)
        self.assertTrue(command.done)

    def test_control_without_target_keeps_none(self) -> None:
        command = _normalize_control(SimpleNamespace(throttle=0.0), None)
        self.assertIsNone(command.target_speed_mps)

    def test_generic_obstacle_conversion_for_tasks_without_helper(self) -> None:
        module = load_module(get_spec("车辆跟随"), "controller")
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
        converted = _obstacles(get_spec("车辆跟随"), message, 1, module)
        self.assertEqual(len(converted), 1)
        self.assertEqual(converted[0].id, 2)
        self.assertAlmostEqual(converted[0].x, 8.0)
        self.assertAlmostEqual(converted[0].vx_mps, 2.0)


class ContinuousTurnPlanningTest(unittest.TestCase):
    def test_preview_cannot_skip_a_short_speed_minimum(self):
        from aic_algo.core.curve_planning import CurvePlan
        from aic_algo.tasks.ring_turn.controller import RingTurnSettings

        plan = CurvePlan(PolylinePath([(0., 0.), (80., 0.)]), RingTurnSettings(), include_finish=False)
        # 模拟一个已经过反向减速传播的窄弯心，前视点此时已在出弯侧。
        low = 40
        plan.braking_sq[low] = 3.0 ** 2
        plan.braking_sq[low - 1] = plan.speed_sq[low - 1] = 3.2 ** 2
        target, _, _ = plan.speed_at(plan.stations[low - 1], 60., 3.2)
        self.assertAlmostEqual(target, 3.)

    def test_dense_curve_projection_advances_past_each_vertex(self):
        for name in ("环岛驶入驶出", "连续转弯", "环形转弯", "U型弯"):
            with self.subTest(task=name):
                path = load_module(get_spec(name), "controller").PolylinePath(
                    [(i / 2, 0.) for i in range(121)])
                self.assertAlmostEqual(path.project(5.08, 0.3, 5.).station_m, 5.08)
                self.assertAlmostEqual(path.project(55.1, 0.1, 5.).station_m, 55.1)

    def test_short_exit_lane_survives_clipping_in_both_directions(self):
        from aic_algo.core.lane_reference import prepare_road_reference
        from aic_algo.core.curve_planning import LaneEdges, _path_yaw

        for sign in (-1., 1.):
            approach = SimpleNamespace(
                path_points=[(0., 0.), (42., 0.)],
                left_border=SimpleNamespace(path_points=[(0., 1.9), (42., 1.9)]),
                right_border=SimpleNamespace(path_points=[(0., -1.9), (42., -1.9)]))
            exit_lane = SimpleNamespace(
                path_points=[(50., sign * y) for y in (8., 12., 18., 30.)],
                left_border=SimpleNamespace(path_points=[(52., 8.*sign), (52., 30.*sign)]),
                right_border=SimpleNamespace(path_points=[(48., 8.*sign), (48., 30.*sign)]))
            roads = (SimpleNamespace(lanes=(approach, exit_lane)),)
            raw = PolylinePath([(0., 0.), (50., 0.), (50., 14.*sign)])
            p = prepare_road_reference(raw, roads, 2.18, 4.814, smooth_lane_sections=True,
                                        check_turn_sweep=True)
            self.assertIn("分段平滑车道连接", p.name)
            self.assertEqual(p.points[-1], raw.points[-1])
            self.assertAlmostEqual(p.point_at(p.length_m)[2], sign * math.pi / 2, delta=0.03)
            edges = LaneEdges(roads)
            for i in range(int(4 * p.length_m)):
                s = i / 4
                self.assertGreater(edges.body_clearance(
                    *p.point_at(s)[:2], _path_yaw(p, s), 2.407, 1.09), 0.12)

    def test_failed_connection_does_not_discard_a_valid_long_arc(self):
        from aic_algo.core.lane_reference import prepare_road_reference
        from aic_algo.core.curve_planning import signed_path_curvature

        def arc(radius):
            return [(radius * math.sin(i / 40), radius * math.cos(i / 40)) for i in range(81)]

        lane = SimpleNamespace(path_points=arc(55.),
                               left_border=SimpleNamespace(path_points=arc(57.)),
                               right_border=SimpleNamespace(path_points=arc(53.)))
        tail = [(50., y) for y in (-35., -40., -45., -50., -55.)]
        # 末端道路另有无法容纳车身的标线，整条链无法通过净距检查。
        blocked = SimpleNamespace(path_points=tail, right_border=SimpleNamespace(path_points=tail))
        route = PolylinePath([*arc(55.)[::10], *tail])
        p = prepare_road_reference(route, (SimpleNamespace(lanes=(lane, blocked)),), 2.18, 4.814,
                                   smooth_lane_sections=True)
        self.assertIn("局部平滑车道连接", p.name)
        self.assertEqual(p.points[-1], route.points[-1])
        for s in range(30, 80):
            self.assertAlmostEqual(signed_path_curvature(p, s), -1 / 55, delta=.003)

    def test_tight_polygonal_arc_keeps_radius_and_steady_speed(self):
        def arc(radius):
            return [(radius * math.sin(i / 4), radius * math.cos(i / 4)) for i in range(13)]
        route = arc(12.5)
        lane = SimpleNamespace(path_points=[_point(*xy) for xy in route],
                               left_border=SimpleNamespace(path_points=arc(14.4)),
                               right_border=SimpleNamespace(path_points=arc(10.6)))
        ctx = _context("环形转弯", route[0], route[-1], route)
        ctx.static_data.roads = (SimpleNamespace(lanes=(lane,)),)
        ctx.extra.update(cruise_speed_kmh=55., curve_lateral_accel_mps2=3.5)
        plan = build_adapter(get_spec("环形转弯"), ctx).controller.curve_plan
        self.assertNotIn("fallback_reason", ctx.extra)
        speeds = []
        for i in range(22, 54):
            s = i / 2
            self.assertAlmostEqual(plan.curvature_at(s), -0.08, delta=0.008)
            speeds.append(plan.road_target(s, plan.path.length_m - s, 6.)[0])
        self.assertGreater(min(speeds), 5.5)
        self.assertLess(max(speeds) - min(speeds), 0.5)

    def test_side_road_smooths_long_bend_before_planning_speed(self):
        from aic_algo.core.adapters import _prepare_task_road_curve
        from aic_algo.core.curve_planning import smooth_reference, signed_path_curvature
        spec = get_spec("辅路驶入驶出")
        module = load_module(spec, "controller")
        # 小段折线拼成的缓弯，交替的折点会使方向盘周期性回正。
        raw = module.PolylinePath([(90 * math.sin(i / 9), 90 * (1 - math.cos(i / 9)) + 0.10 * (-1)**i)
                                   for i in range(17)])
        baseline = smooth_reference(raw, (), 2.18, vehicle_length_m=4.81, follow_lane_center=False,
                                    smoothing_radius_m=11)
        path, plan = _prepare_task_road_curve(spec, raw, module.SideRoadSettings(), (), 2.18, 4.81)
        def variation(p):
            samples = [signed_path_curvature(p, i) for i in range(10, int(p.length_m) - 10)]
            return sum(abs(a - b) for a, b in zip(samples, samples[1:]))
        self.assertLess(variation(path), variation(baseline))
        self.assertIs(plan.path, path)
        self.assertEqual(path.points[0], raw.points[0])
        self.assertEqual(path.points[-1], raw.points[-1])

    def test_ramp_smooths_opposite_turns_before_speed_planning(self) -> None:
        from aic_algo.core.curve_planning import limiting_path_curvatures, opposite_curve_peaks
        from aic_algo.core.lane_reference import smooth_ramp_entries

        route = [(0, 0), (25, 0), (30, -0.3), (32, -0.8), (34, -2.4),
                 (36, -3.6), (40, -5), (65, -11)]
        ctx = _context("匝道行驶", route[0], route[-1], route)
        ctx.extra.update(cruise_speed_kmh=55., curve_lateral_accel_mps2=3.5)
        adapter = build_adapter(get_spec(ctx.element.name), ctx)
        plan = adapter.controller.curve_plan
        self.assertIs(plan.path, adapter.path)
        self.assertEqual(plan.path.points[0], route[0])
        self.assertEqual(plan.path.points[-1], route[-1])
        self.assertGreater(min(plan.path.point_at(s)[2] for s in plan.stations), math.radians(-35))
        self.assertGreater(math.sqrt(min(plan.speed_sq)) * 3.6, 18.)
        curvatures = limiting_path_curvatures(plan.path, plan.stations, plan.curvatures)
        for k, v2 in zip(curvatures, plan.speed_sq):
            self.assertLessEqual(v2, plan.steering.feasible_speed_sq(k, plan.curve_limit_sq(k)) + 1e-6)
        first, last = next(opposite_curve_peaks(plan.stations, curvatures, 20.))
        accel = [(plan.speed_sq[i + 1] - plan.speed_sq[i]) / (2 * plan.step_m)
                 for i in range(first, last)]
        self.assertGreater(min(accel), 0.)
        self.assertLess(max(accel) - min(accel), 0.25)
        self.assertLessEqual(max(accel), ROAD_ROLLING_ACCEL_MPS2)

        # 开口内若有标线挡住所有连接，就不能用更快的候选替换原线。
        lane = SimpleNamespace(left_border=SimpleNamespace(path_points=[(30, -1), (35, -1)]))
        raw = PolylinePath(route)
        with self.assertLogs("aic_algo.core.lane_reference", level="INFO") as messages:
            self.assertIs(smooth_ramp_entries(raw, [SimpleNamespace(lanes=[lane])], 2.18, 4.81), raw)
        self.assertIn("保留原线", messages.output[-1])
        self.assertIn("车身净距不足", messages.output[0])

    def test_ramp_opening_changes_alignment_and_checks_swept_clearance(self) -> None:
        from aic_algo.core.lane_reference import smooth_ramp_entries, _turn_swept_gap
        from aic_algo.core.curve_planning import LaneEdges, _path_yaw

        route = [(0, 0), (25, 0), (30, -0.3), (32, -0.8), (34, -2.4),
                 (36, -3.6), (40, -5), (65, -11)]
        raw = PolylinePath(route)

        def line(*points):
            return SimpleNamespace(path_points=points)

        def fork(opening):
            main = SimpleNamespace(left_border=line((0, 2), (65, 2)),
                                   right_border=line((0, -2), (opening, -2)))
            ramp = SimpleNamespace(left_border=line((38, -2.46), (65, -8.94)),
                                   right_border=line((opening, -2), (36, -6.10), (65, -13.06)))
            return [SimpleNamespace(lanes=[main, ramp])]

        # 宽开口允许在道路内跳出旧参考线的固定 0.75 m 限制。
        wide = smooth_ramp_entries(raw, fork(25), 2.18, 4.81)
        self.assertGreater(max(raw.project(*point).distance_m for point in wide.points), 0.75)
        ctx = _context("匝道行驶", route[0], route[-1], route)
        ctx.static_data.roads = fork(30)
        ctx.static_data.sub_scenes = (ctx.element,) * 2
        ctx.extra.update(cruise_speed_kmh=55., curve_lateral_accel_mps2=3.5)
        with self.assertLogs("aic_algo.core", level="INFO") as messages:
            adapter = build_adapter(get_spec(ctx.element.name), ctx)
        self.assertTrue(any("匝道入口选用" in line for line in messages.output))
        self.assertTrue(any("匝道最终规划" in line for line in messages.output))
        plan = adapter.controller.curve_plan
        self.assertIs(plan.path, adapter.path)
        self.assertGreater(math.sqrt(min(plan.speed_sq)) * 3.6, 20.)
        self.assertLess(adapter.path.project(*wide.point_at(27)[:2]).distance_m, 2.)
        for path, roads in ((wide, fork(25)), (adapter.path, fork(30))):
            edges = LaneEdges(roads)
            for i in range(int(path.length_m * 10)):
                s = i / 10
                x, y, _ = path.point_at(s)
                yaw = _path_yaw(path, s)
                self.assertGreaterEqual(edges.body_clearance(x, y, yaw, 2.405, 1.09), 0.25)
                gap = _turn_swept_gap(path, s, edges, 2.405, 1.09, x=x, y=y, yaw=yaw)
                self.assertGreaterEqual(gap, 0.12)

    def test_turn_tasks_use_one_lane_for_the_whole_bend(self) -> None:
        from aic_algo.core.lane_reference import _single_lane_reference

        def arc(radius):
            return [(radius * math.sin(i / 40), radius * math.cos(i / 40)) for i in range(81)]

        center = arc(55.0)
        route = center[::20]  # 同一条宽弯在平台路线上只剩下四段弦。
        lane = SimpleNamespace(path_points=[_point(*xy) for xy in center],
                               left_border=SimpleNamespace(path_points=arc(57.0)),
                               right_border=SimpleNamespace(path_points=arc(53.0)))
        roads = (SimpleNamespace(lanes=(lane,)),)
        for name in ("环形转弯", "U型弯", "连续转弯", "匝道行驶"):
            with self.subTest(task=name):
                ctx = _context(name, route[0], route[-1], route)
                ctx.static_data.roads = roads
                ctx.extra.update(cruise_speed_kmh=55.0, curve_lateral_accel_mps2=3.5)
                adapter = build_adapter(get_spec(name), ctx)
                self.assertNotIn("fallback_reason", ctx.extra)
                plan = adapter.controller.plan if name == "连续转弯" else adapter.controller.curve_plan
                self.assertIs(plan.path, adapter.path)
                for index in (0, -1):
                    self.assertLess(math.dist(plan.path.points[index], route[index]), 1e-6)
                for s in range(25, 85):
                    self.assertAlmostEqual(plan.curvature_at(s), -1 / 55, delta=0.002)
                    self.assertGreater(plan.road_target(s, plan.path.length_m - s, 10)[0] * 3.6, 47)

        lane.right_border.path_points = arc(54.0)
        lane.left_border.path_points = arc(56.0)  # 两米宽的走廊容不下整车。
        self.assertIsNone(_single_lane_reference(PolylinePath(route), roads, 2.18, 4.81))

    def test_segmented_curve_plan_keeps_the_bend_through_a_lane_join(self) -> None:
        from aic_algo.core.curve_planning import LaneEdges, _path_yaw

        def arc(radius, first, last):
            return [_point(radius * math.sin(i / 40), radius * math.cos(i / 40))
                    for i in range(first, last + 1)]

        lanes = [SimpleNamespace(path_points=arc(55, first, last),
                                 left_border=SimpleNamespace(path_points=arc(57, first, last)),
                                 right_border=SimpleNamespace(path_points=arc(53, first, last)))
                 for first, last in ((0, 40), (40, 80))]
        route = [(p.x, p.y) for p in arc(55, 0, 80)[::20]]
        roads = (SimpleNamespace(lanes=lanes),)
        edges = LaneEdges(roads)
        for name, elements in (("连续转弯", 1), ("匝道行驶", 1), ("匝道行驶", 2),
                               ("环形转弯", 2), ("环岛驶入驶出", 1), ("环岛驶入驶出", 2)):
            with self.subTest(task=name, elements=elements):
                ctx = _context(name, route[0], route[-1], route)
                ctx.extra.update(cruise_speed_kmh=55.0, curve_lateral_accel_mps2=3.5)
                ctx.static_data.roads = roads
                ctx.static_data.sub_scenes = (ctx.element,) * elements
                adapter = build_adapter(get_spec(name), ctx)
                plan = adapter.controller.plan if name == "连续转弯" else adapter.controller.curve_plan
                path = adapter.path
                self.assertIs(plan.path, path)
                self.assertIn("整段车道中心线", path.name)
                for s in range(35, 76):
                    x, y, _ = path.point_at(s)
                    self.assertGreater(edges.body_clearance(x, y, _path_yaw(path, s), 2.405, 1.09), 0.35)
                    self.assertAlmostEqual(plan.curvature_at(s), -1 / 55, delta=0.002)
                    self.assertGreater(plan.road_target(s, path.length_m - s, 10)[0] * 3.6, 47)

    def test_connector_checks_swept_body_in_a_narrow_right_turn(self) -> None:
        from aic_algo.core import lane_reference
        from aic_algo.core.adapters import _prepare_task_road_curve
        from aic_algo.core.curve_planning import LaneEdges, _path_yaw
        from aic_algo.core.lane_reference import _turn_swept_gap, prepare_road_reference

        route = [(0.0, 0.0), (30.0, 0.0), (30.0, -40.0)]
        approach = SimpleNamespace(
            path_points=[(x, 0.0) for x in range(22)],
            left_border=SimpleNamespace(path_points=[(0.0, 1.8), (21.0, 1.8)]),
            right_border=SimpleNamespace(path_points=[(0.0, -1.8), (21.0, -1.8)]),
        )
        exit_lane = SimpleNamespace(
            path_points=[(30.0, -y) for y in range(8, 41)],
            left_border=SimpleNamespace(path_points=[(31.8, -8.0), (31.8, -12.0),
                                                    (31.6, -20.0), (31.8, -40.0)]),
            right_border=SimpleNamespace(path_points=[(28.2, -8.0), (28.2, -40.0)]),
        )
        roads = (SimpleNamespace(lanes=(approach, exit_lane)),)
        raw = PolylinePath(route)
        old = prepare_road_reference(raw, roads, 2.18, 4.81, check_local_curvature=True)
        path = prepare_road_reference(
            raw, roads, 2.18, 4.81, check_local_curvature=True, check_turn_sweep=True,
        )
        edges = LaneEdges(roads, longitudinal_only=True)

        def minimum_gap(reference, lateral_margin_m=0.12, exit_only=False):
            start = reference.project(30.0, -7.0).station_m if exit_only else 0.0
            end = reference.project(30.0, -20.0).station_m if exit_only else reference.length_m
            gaps = []
            for i in range(math.ceil((end - start) / 0.1)):
                s = start + i * 0.1
                x, y, _ = reference.point_at(s)
                yaw = _path_yaw(reference, s)
                gaps.append(_turn_swept_gap(reference, s, edges, 2.405, 1.09, x=x, y=y, yaw=yaw,
                                            lateral_margin_m=lateral_margin_m))
            return min(gaps)

        self.assertEqual((path.points[0], path.points[-1]), (route[0], route[-1]))
        self.assertEqual(minimum_gap(old), 0.0)
        self.assertGreater(minimum_gap(path), 0.08)

        # 丁字路口的即时建路与跨元素预规划都应把同一条有净距的路线交给控制器。
        spec = get_spec("丁字路口通行")
        settings = load_module(spec, "controller").JunctionSettings()
        for continuous in (False, True):
            with self.subTest(continuous=continuous):
                reference, plan = _prepare_task_road_curve(
                    spec, raw, settings, roads, 2.18, 4.81, continuous_scene=continuous,
                )
                self.assertIs(plan.path, reference)
                self.assertGreater(minimum_gap(reference), 0.08)

        original_connect = lane_reference._connect

        def without_exit_recovery(*args, **kwargs):
            return original_connect(*args, **dict(kwargs, exit_recovery=False))

        with mock.patch.object(lane_reference, "_connect", side_effect=without_exit_recovery):
            before = prepare_road_reference(
                raw, roads, 2.18, 4.81, check_local_curvature=True, check_turn_sweep=True,
            )
        self.assertLess(minimum_gap(before, lateral_margin_m=0.24, exit_only=True), 0.05)
        self.assertGreater(minimum_gap(path, lateral_margin_m=0.24, exit_only=True), 0.14)

    def test_ring_adapter_plans_on_the_reference_fitted_inside_lane_edges(self) -> None:
        from aic_algo.core.curve_planning import LaneEdges, _path_yaw

        # 平台路线在进入弧线前向左靠近边线，车身沿原参考线会压线。
        route = [(0.0, 0.0), (30.0, 1.65), (75.0, 1.65), (100.0, 0.0)]
        route.extend((100.0 + 30.0 * math.sin(i * math.pi / 40),
                      30.0 * (1.0 - math.cos(i * math.pi / 40))) for i in range(1, 21))
        lane = SimpleNamespace(
            left_border=SimpleNamespace(path_points=[(0.0, 2.1), (95.0, 2.1)]),
            right_border=SimpleNamespace(path_points=[(0.0, -2.1), (95.0, -2.1)]),
        )
        for name in ("环形转弯", "匝道行驶", "环岛驶入驶出", "十字路口通行"):
            with self.subTest(task=name):
                ctx = _context(name, route[0], route[-1], route)
                ctx.static_data.roads = (SimpleNamespace(lanes=(lane,)),)
                adapter = build_adapter(get_spec(name), ctx)
                plan = adapter.controller.curve_plan
                self.assertIs(adapter.path, plan.path)
                self.assertAlmostEqual(plan.brake_preview_s, 0.52)
                path = adapter.path
                station = path.project(60.0, 0.0).station_m
                edges = LaneEdges(ctx.static_data.roads)
                gap = edges.body_clearance(*path.point_at(station)[:2], _path_yaw(path, station), 2.405, 1.09)
                self.assertGreater(gap, 0.25)

    def test_crossing_route_keeps_dashed_lane_transition_with_solid_edge_clearance(self) -> None:
        from aic_algo.core.curve_planning import LaneEdges, _path_yaw

        dashed = SimpleNamespace(type=SimpleNamespace(name="DASH_LINE"), path_points=[(0.0, 1.75), (120.0, 1.75)])
        right = SimpleNamespace(type=SimpleNamespace(name="SOLID_LINE"), path_points=[(0.0, -1.9), (120.0, -1.9)])
        left = SimpleNamespace(type=SimpleNamespace(name="SOLID_LINE"), path_points=[(0.0, 5.4), (120.0, 5.4)])
        roads = (SimpleNamespace(lanes=(
            SimpleNamespace(left_border=dashed, right_border=right),
            SimpleNamespace(left_border=left, right_border=dashed),
        )),)
        route = [(0.0, 0.0), (45.0, 0.0), (51.0, 0.2), (57.0, 1.2),
                 (63.0, 2.3), (69.0, 3.3), (75.0, 3.5), (120.0, 3.5)]
        solid = LaneEdges(roads, allow_dashed_crossing=True)
        all_edges = LaneEdges(roads)
        for name in ("辅路驶入驶出", "车辆切出"):
            with self.subTest(task=name):
                ctx = _context(name, route[0], route[-1], route)
                ctx.static_data.roads = roads
                adapter = build_adapter(get_spec(name), ctx)
                path = adapter.controller.curve_plan.path
                self.assertEqual((path.points[0], path.points[-1]), (route[0], route[-1]))
                s = path.project(60.0, 1.75).station_m
                footprint = (*path.point_at(s)[:2], _path_yaw(path, s), 2.405, 1.09)
                self.assertEqual(all_edges.body_clearance(*footprint), 0.0)
                self.assertGreater(solid.body_clearance(*footprint), 0.25)

    def test_open_lane_join_replaces_sharp_corner_and_keeps_vehicle_inside_markings(self) -> None:
        from aic_algo.core.curve_planning import LaneEdges, _path_yaw, signed_path_curvature
        from aic_algo.core.lane_reference import prepare_road_reference

        path = PolylinePath(((0.0, 0.0), (30.0, 0.0), (30.0, -40.0)))
        approach = SimpleNamespace(
            path_points=[(x, 0.0) for x in range(0, 23, 2)],
            left_border=SimpleNamespace(path_points=[(0.0, 2.0), (22.0, 2.0)]),
            right_border=SimpleNamespace(path_points=[(0.0, -2.0), (22.0, -2.0)]),
        )
        exit_lane = SimpleNamespace(
            path_points=[(30.0, -y) for y in range(8, 41, 2)],
            left_border=SimpleNamespace(path_points=[(32.0, -8.0), (32.0, -40.0)]),
            right_border=SimpleNamespace(path_points=[(28.0, -8.0), (28.0, -40.0)]),
        )
        roads = (SimpleNamespace(lanes=(approach, exit_lane)),)
        result = prepare_road_reference(path, roads, 2.18, 4.81)
        self.assertIn("车道中心连接", result.name)
        self.assertEqual((result.points[0], result.points[-1]), (path.points[0], path.points[-1]))
        stations = [i / 2.0 for i in range(math.floor(2.0 * result.length_m))]
        self.assertLess(max(abs(signed_path_curvature(result, s)) for s in stations), 0.18)
        edges = LaneEdges(roads)
        min_gap = min(edges.body_clearance(*result.point_at(s)[:2], _path_yaw(result, s), 2.405, 1.09)
                      for s in stations)
        self.assertGreaterEqual(min_gap, 0.06)

    def test_tracks_left_and_right_curves_with_speed_dependent_steering(self) -> None:
        from aic_algo.tasks.continuous_turn.controller import (
            ContinuousTurnController, ContinuousTurnSettings, PolylinePath, VehicleState,
        )
        from aic_algo.tasks.continuous_turn.planning import LaneEdges, _path_yaw

        points = [(0.0, 0.0), *((40.0 + i, 10.0 * (1.0 - math.cos(math.tau * i / 160.0)))
                                 for i in range(161)), (265.0, 0.0)]
        path = PolylinePath(points)

        def border(offset):
            return SimpleNamespace(path_points=[
                (x - offset * math.sin(yaw), y + offset * math.cos(yaw))
                for x, y, yaw in (path.point_at(s) for s in range(267))
            ])

        roads = [SimpleNamespace(lanes=[SimpleNamespace(left_border=border(2.0),
                                                        right_border=border(-2.0))])]
        edges = LaneEdges(roads)
        settings = ContinuousTurnSettings(cruise_speed_kmh=55.0, finish_zone_m=170.0,
                                         finish_speed_mps=15.0, curve_lateral_accel_mps2=3.0,
                                         shift_enabled=False)
        for speed in (9.0, 14.4):
            with self.subTest(speed_mps=speed):
                control = ContinuousTurnController(path, settings, roads=roads)
                step = 1.0 / 30.0
                x, y, yaw = 0.0, 0.0, _path_yaw(control.path, 0.0)
                pending = deque([0.0] * 4)
                turn_directions = set()
                for frame in range(1000):
                    cmd = control.update(VehicleState(x, y, yaw, speed), frame * step, step)
                    if cmd.station_m >= 223.0:
                        break
                    if 55.0 < cmd.station_m < 185.0 and abs(cmd.curvature_1pm) > 0.01:
                        turn_directions.add(math.copysign(1.0, cmd.curvature_1pm))
                    self.assertLess(abs(cmd.lateral_m), 0.30)
                    self.assertGreater(edges.body_clearance(x, y, yaw, 2.405, 1.09), 0.15)
                    pending.append(cmd.steering)
                    applied = pending.popleft()
                    # 台架模型包含转向指令延迟和相对实测拟合曲线的 7% 响应偏差。
                    rate = -0.93 * speed * math.tan(0.70 * applied) / (2.7 * (1.0 + 0.0135 * speed**2))
                    yaw += rate * step
                    x += speed * math.cos(yaw) * step
                    y += speed * math.sin(yaw) * step
                self.assertGreaterEqual(cmd.station_m, 223.0)
                self.assertEqual(turn_directions, {-1.0, 1.0})

    def test_steering_capacity_limits_speed_before_a_tight_bend(self) -> None:
        from aic_algo.tasks.continuous_turn.controller import ContinuousTurnSettings, PolylinePath
        from aic_algo.tasks.continuous_turn.planning import CurvePlan, SteeringResponse

        radius = 25.0
        arc = [(145.0 + radius * math.sin(i * math.pi / 48.0),
                radius * (1.0 - math.cos(i * math.pi / 48.0))) for i in range(25)]
        path = PolylinePath([(0.0, 0.0), *arc, (arc[-1][0], 120.0)])
        settings = ContinuousTurnSettings(cruise_speed_kmh=50.0, finish_zone_m=140.0,
                                         finish_speed_mps=13.8, curve_lateral_accel_mps2=3.0,
                                         max_steering=0.22)
        steering = SteeringResponse(settings)
        base_plan, plan = CurvePlan(path, settings), CurvePlan(path, settings, steering=steering)

        def speed(curve, station):
            return curve.speed_at(station, path.length_m - station, settings.cruise_speed_mps)[0]

        self.assertAlmostEqual(speed(plan, 20.0), settings.cruise_speed_mps)
        self.assertLess(speed(plan, 132.0), speed(base_plan, 132.0))
        curve_speed = speed(plan, 160.0)
        self.assertLess(curve_speed, speed(base_plan, 160.0))
        self.assertLess(abs(steering.command(plan.curvature_at(160.0), curve_speed)), settings.max_steering)
        self.assertGreater(speed(plan, 205.0), curve_speed)

    def test_replans_a_reference_that_already_overlaps_a_lane_marking(self) -> None:
        from aic_algo.tasks.continuous_turn.controller import PolylinePath
        from aic_algo.tasks.continuous_turn.planning import LaneEdges, _path_yaw, smooth_reference

        path = PolylinePath([(0.0, 0.0), (30.0, 1.65), (110.0, 1.65), (150.0, 0.0)])
        lane = SimpleNamespace(left_border=SimpleNamespace(path_points=[(0.0, 2.1), (150.0, 2.1)]),
                               right_border=SimpleNamespace(path_points=[(0.0, -2.1), (150.0, -2.1)]))
        roads = [SimpleNamespace(lanes=[lane])]
        edges = LaneEdges(roads)
        fitted = smooth_reference(path, roads, 2.18, vehicle_length_m=4.81)
        self.assertEqual(edges.body_clearance(*path.point_at(75.0), 2.405, 1.09), 0.0)
        self.assertGreater(edges.body_clearance(*fitted.point_at(75.0)[:2], _path_yaw(fitted, 75.0),
                                               2.405, 1.09), 0.25)
        self.assertEqual((fitted.points[0], fitted.points[-1]), (path.points[0], path.points[-1]))

    def test_lane_fit_balances_clearance_on_both_turn_directions(self) -> None:
        from aic_algo.tasks.continuous_turn.controller import (
            ContinuousTurnController, ContinuousTurnSettings, PolylinePath,
        )
        from aic_algo.tasks.continuous_turn.planning import LaneEdges, _path_yaw, smooth_reference

        radius = 30.0

        def route(distance_from_center, turn):
            r = radius + distance_from_center
            arc = [(100.0 + r * math.sin(i * math.pi / 72.0),
                    turn * (radius - r * math.cos(i * math.pi / 72.0))) for i in range(37)]
            return [(0.0, arc[0][1]), *arc, (arc[-1][0], turn * 195.0)]

        for turn in (-1.0, 1.0):
            path = PolylinePath(route(0.0, turn))
            for half_lane_width in (1.5, 2.1):
                with self.subTest(turn=turn, half_lane_width=half_lane_width):
                    lane = SimpleNamespace(
                        left_border=SimpleNamespace(path_points=route(-turn * half_lane_width, turn)),
                        right_border=SimpleNamespace(path_points=route(turn * half_lane_width, turn)),
                    )
                    roads = [SimpleNamespace(lanes=[lane])]
                    edges = LaneEdges(roads)
                    original = smooth_reference(path, roads, 2.18)
                    fitted = ContinuousTurnController(path, ContinuousTurnSettings(), roads=roads).path
                    self.assertEqual((fitted.points[0], fitted.points[-1]), (path.points[0], path.points[-1]))
                    x, y, _ = original.point_at(121.0)
                    at_bend = fitted.project(x, y)
                    # 平滑后的参考线靠弯内，通过两侧边线把它移回可通行区中部。
                    self.assertGreater(turn * at_bend.lateral_m, 0.15)
                    for distance in range(85, 160):
                        fx, fy, _ = fitted.point_at(distance)
                        yaw = _path_yaw(fitted, distance)
                        self.assertGreaterEqual(edges.body_clearance(fx, fy, yaw, 2.405, 1.09), 0.25)
                    fx, fy, _ = fitted.point_at(at_bend.station_m)
                    right, left = edges.lane_bounds(fx, fy, _path_yaw(fitted, at_bend.station_m), 2.405)
                    self.assertLess(abs(right + left), 0.12)

    def test_smoothing_keeps_clearance_for_the_front_corner(self) -> None:
        from aic_algo.tasks.continuous_turn.controller import PolylinePath
        from aic_algo.tasks.continuous_turn.planning import LaneEdges, _path_yaw, smooth_reference

        source = PolylinePath([(0.0, 0.0), (25.0, 0.0), (43.0, 10.0), (60.0, 20.0)])
        border = SimpleNamespace(path_points=[(20.0, 1.5), (22.0, 1.5)])
        roads = [SimpleNamespace(lanes=[SimpleNamespace(left_border=border)])]
        edges = LaneEdges(roads)
        center_only = smooth_reference(source, roads, 2.18)
        constrained = smooth_reference(source, roads, 2.18, vehicle_length_m=4.81)
        stations = [i / 10.0 for i in range(160, 241)]

        def minimum_body_gap(path):
            return min(edges.body_clearance(*path.point_at(s)[:2], _path_yaw(path, s), 2.405, 1.09)
                       for s in stations)

        self.assertGreater(min(edges.clearance(center_only.point_at(s)[:2]) for s in stations), 1.24)
        self.assertLess(minimum_body_gap(center_only), 0.20)
        self.assertGreater(minimum_body_gap(constrained), 0.25)
        self.assertGreater(len(constrained.points), len(source.points))

    def test_plans_signed_bend_and_recovers_speed_after_exit(self) -> None:
        from aic_algo.tasks.continuous_turn.controller import (
            ContinuousTurnController, ContinuousTurnSettings, PolylinePath,
        )

        radius, angle = 24.0, math.radians(70.0)
        arc = [(75.0 + radius * math.sin(angle * i / 10),
                radius * (1.0 - math.cos(angle * i / 10))) for i in range(11)]
        x, y = arc[-1]
        source = PolylinePath([(0.0, 0.0), *arc,
                               (x + 67.0 * math.cos(angle), y + 67.0 * math.sin(angle))])
        settings = ContinuousTurnSettings(cruise_speed_kmh=30.0, finish_zone_m=52.0,
                                         finish_speed_mps=8.2)
        control = ContinuousTurnController(source, settings)
        self.assertEqual(control.path.points[0], source.points[0])
        self.assertEqual(control.path.points[-1], source.points[-1])

        def speed(station):
            return control.plan.speed_at(station, control.path.length_m - station,
                                         settings.cruise_speed_mps)[0]

        self.assertAlmostEqual(speed(20.0), settings.cruise_speed_mps)
        self.assertLess(speed(66.0), settings.cruise_speed_mps)
        bend = control.plan.next_bend(65.0, 25.0)
        self.assertIsNotNone(bend)
        self.assertGreater(bend.start_m, 65.0)
        self.assertGreater(bend.peak_curvature_1pm, 0.0)
        self.assertGreater(speed(90.0), 4.0)
        self.assertLess(speed(90.0), speed(115.0))
        self.assertLess(speed(115.0), speed(128.0))
        for station in range(65, 115):
            lateral_accel = speed(station)**2 * abs(control.plan.curvature_at(station))
            self.assertLessEqual(lateral_accel, 1.2 + 1e-8)

    def test_smoothing_tapers_where_the_route_hugs_a_lane_line(self) -> None:
        from aic_algo.tasks.continuous_turn.controller import PolylinePath
        from aic_algo.tasks.continuous_turn.planning import smooth_reference

        # 左弯的切弯量会在入口处吃掉左侧边线余量。
        path = PolylinePath([(0.0, 0.0), (25.0, 0.0), (43.0, 10.0), (60.0, 20.0)])
        border = SimpleNamespace(path_points=[(22.0, 1.30), (25.0, 1.30)])
        road = SimpleNamespace(lanes=[SimpleNamespace(left_border=border, right_border=None)])
        smooth = smooth_reference(path, [road], 2.18)
        self.assertEqual(smooth.points[0], path.points[0])
        self.assertEqual(smooth.points[-1], path.points[-1])
        self.assertGreater(len(smooth.points), 4)
        anchor = min(smooth.points, key=lambda p: abs(p[0] - 24.5))
        self.assertLess(abs(anchor[1]), 0.065)

    def test_holds_speed_across_short_relief_and_distinguishes_curve_radius(self) -> None:
        from aic_algo.tasks.continuous_turn.controller import ContinuousTurnSettings, PolylinePath
        from aic_algo.tasks.continuous_turn.planning import CurvePlan

        path = PolylinePath([(0.0, 0.0), (300.0, 0.0)])
        settings = ContinuousTurnSettings(cruise_speed_kmh=40.0, finish_zone_m=90.0)

        def curvature(_, station):
            if 30.0 <= station <= 100.0:
                return 0.008 if 62.0 <= station <= 68.0 else 0.032
            if 135.0 <= station <= 190.0:
                return 0.075 if 170.0 <= station <= 172.0 else 0.016
            return 0.0

        with mock.patch.object(CurvePlan, "_curvature", curvature):
            plan = CurvePlan(path, settings)

        def speed(station):
            return plan.speed_at(station, path.length_m - station, 7.0)[0]

        self.assertAlmostEqual(speed(58.0), speed(65.0))
        self.assertAlmostEqual(speed(65.0), speed(75.0))
        self.assertGreater(speed(113.0), speed(75.0))
        self.assertGreater(speed(145.0), speed(75.0))
        self.assertLessEqual(speed(171.0)**2 * 0.075, 1.2 + 1e-9)


class ContinuousTurnShiftTest(unittest.TestCase):
    """连续转弯被低挡限速时，用短满油门脉冲触发升挡。"""

    def _controller(self, cruise_kmh: float = 25.0, **overrides):
        from aic_algo.tasks.continuous_turn.controller import (
            ContinuousTurnController,
            ContinuousTurnSettings,
            PolylinePath,
        )
        needed = (cruise_kmh / 3.6) ** 2 / (2.0 * 0.7) + 1.0
        settings = ContinuousTurnSettings(
            cruise_speed_kmh=cruise_kmh,
            finish_zone_m=max(40.0, needed),
            **overrides,
        )
        path = PolylinePath([(0.0, 0.0), (400.0, 0.0)])
        return ContinuousTurnController(path, settings)

    def test_shift_pulse_fires_when_speed_is_pinned_below_target(self) -> None:
        from aic_algo.tasks.continuous_turn.controller import VehicleState

        controller = self._controller(cruise_kmh=25.0)
        dt = 1.0 / 30.0
        speed = 4.78          # 约 17.2 km/h，平台低挡限速点
        commands = []
        for frame in range(100):  # 3.33 s：一次脉冲 + 冷却期内不重发
            elapsed = frame * dt
            commands.append(controller.update(
                VehicleState(speed * elapsed, 0.0, 0.0, speed),
                elapsed, dt,
            ))
        pulses = [command for command in commands
                  if command.phase == "换挡脉冲"]
        self.assertGreaterEqual(len(pulses), 2)
        self.assertLessEqual(len(pulses), 4)
        for command in pulses:
            self.assertAlmostEqual(command.throttle, 1.0)
            self.assertEqual(command.brake, 0.0)
        settle = [command for command in commands
                  if command.phase == "换挡后观察"]
        self.assertEqual(len(settle), 3)   # 0.10 s 在 30 Hz 下为 3 帧
        for command in settle:
            self.assertAlmostEqual(command.throttle, 0.008)
        self.assertLess(commands[-1].throttle, 0.5)

    def test_shift_pulse_requires_target_above_speed(self) -> None:
        from aic_algo.tasks.continuous_turn.controller import VehicleState

        controller = self._controller(cruise_kmh=17.0)
        dt = 1.0 / 30.0
        speed = 4.78
        for frame in range(100):
            elapsed = frame * dt
            command = controller.update(
                VehicleState(speed * elapsed, 0.0, 0.0, speed),
                elapsed, dt,
            )
            self.assertNotEqual(command.phase, "换挡脉冲")

    def test_shift_pulse_stops_above_low_gear_band(self) -> None:
        from aic_algo.tasks.continuous_turn.controller import VehicleState

        controller = self._controller(cruise_kmh=25.0)
        dt = 1.0 / 30.0
        speed = 5.50          # 19.8 km/h，已在低挡限速区间之上
        for frame in range(100):
            elapsed = frame * dt
            command = controller.update(
                VehicleState(speed * elapsed, 0.0, 0.0, speed),
                elapsed, dt,
            )
            self.assertNotEqual(command.phase, "换挡脉冲")

    def test_adapter_with_unified_cruise_keeps_shift_enabled(self) -> None:
        route = [(0.0, 0.0), (400.0, 0.0)]
        ctx = _context("连续转弯", (0.0, 0.0), (400.0, 0.0), route)
        ctx.extra["cruise_speed_kmh"] = 25.0
        adapter = build_adapter(get_spec("连续转弯"), ctx)
        self.assertTrue(adapter.settings.shift_enabled)
        self.assertAlmostEqual(adapter.settings.cruise_speed_kmh, 25.0)

        dt = 1.0 / 30.0
        speed = 4.78
        phases = []
        for frame in range(40):   # 覆盖 0.8 s 稳定窗和 0.1 s 脉冲
            elapsed = frame * dt
            command = adapter.update(
                _state(speed * elapsed, 0.0, 0.0, speed), elapsed, dt,
            )
            phases.append(command.phase)
        self.assertIn("换挡脉冲", phases)

    def test_shift_pulse_is_suppressed_by_planned_finish_speed(self) -> None:
        from aic_algo.tasks.continuous_turn.controller import (
            ContinuousTurnController,
            ContinuousTurnSettings,
            PolylinePath,
            VehicleState,
        )

        settings = ContinuousTurnSettings(
            cruise_speed_kmh=25.0, finish_zone_m=40.0,
        )
        controller = ContinuousTurnController(
            PolylinePath([(0.0, 0.0), (100.0, 0.0)]), settings,
        )
        dt = 1.0 / 30.0
        speed = 4.78
        start = 90.0          # 剩余 10 m，终点速度包络已低于实测车速
        for frame in range(100):
            elapsed = frame * dt
            command = controller.update(
                VehicleState(start + speed * elapsed, 0.0, 0.0, speed),
                elapsed, dt,
            )
            self.assertNotEqual(command.phase, "换挡脉冲")

    def test_breakthrough_does_not_repeat_after_speed_drops_back(self) -> None:
        from aic_algo.tasks.continuous_turn.controller import VehicleState

        controller = self._controller(cruise_kmh=25.0)
        dt = 1.0 / 30.0
        commands = []
        for frame in range(240):   # 8 s
            elapsed = frame * dt
            if elapsed < 1.5:
                speed = 4.78
            elif elapsed < 4.0:
                speed = 5.50       # 已突破，高于临界区间
            else:
                speed = 4.78       # 减速回到临界点
            commands.append(controller.update(
                VehicleState(speed * elapsed, 0.0, 0.0, speed),
                elapsed, dt,
            ))
        starts = []
        previous = None
        for command in commands:
            if command.phase == "换挡脉冲" and previous != "换挡脉冲":
                starts.append(command)
            previous = command.phase
        self.assertEqual(len(starts), 1)


class RingTurnShiftTest(unittest.TestCase):
    """环形转弯也被临界速度上限限制，需要用油门 1.0 突破。"""

    def _controller(self, cruise_kmh: float = 25.0, **overrides):
        from aic_algo.tasks.ring_turn.controller import (
            PolylinePath,
            RingTurnController,
            RingTurnSettings,
        )
        needed = (cruise_kmh / 3.6) ** 2 / (2.0 * 0.7) + 1.0
        settings = RingTurnSettings(
            cruise_speed_kmh=cruise_kmh,
            finish_zone_m=max(40.0, needed),
            **overrides,
        )
        path = PolylinePath([(0.0, 0.0), (400.0, 0.0)])
        return RingTurnController(path, settings)

    def test_launch_probe_waits_for_applied_throttle(self) -> None:
        adapter = build_adapter(get_spec("环形转弯"), _context("环形转弯"))
        ego = SimpleNamespace(gear="DRIVE", brake=0.0, throttle=0.0)
        message = SimpleNamespace(main_vehicle=ego)
        for frame in range(54):
            if frame == 32:
                ego.throttle = 0.0042
            command = adapter.update(_state(), frame / 30, 1 / 30, message)
            if frame < 52:
                self.assertAlmostEqual(command.throttle, 0.0042)
        self.assertAlmostEqual(command.throttle, 0.0046)
        ego.throttle = 0.0046
        for frame in range(54, 100):
            command = adapter.update(_state(), frame / 30, 1 / 30, message)
            self.assertAlmostEqual(command.throttle, 0.0046)
        command = adapter.update(_state(x=0.003, speed=0.04), 100 / 30, 1 / 30, message)
        self.assertEqual(command.phase, "起步稳定滚动")
        self.assertAlmostEqual(command.throttle, 0.0023)
        self.assertEqual(command.brake, 0.0)

    def test_breakthrough_pulse_fires_when_speed_is_pinned(self) -> None:
        from aic_algo.tasks.ring_turn.controller import VehicleState

        controller = self._controller(cruise_kmh=25.0)
        dt = 1.0 / 30.0
        speed = 4.78          # 约 17.2 km/h
        commands = []
        for frame in range(100):  # 3.33 s：一次脉冲 + 冷却期内不重发
            elapsed = frame * dt
            commands.append(controller.update(
                VehicleState(speed * elapsed, 0.0, 0.0, speed),
                elapsed, dt,
            ))
        pulses = [command for command in commands
                  if command.phase == "限速突破脉冲"]
        self.assertGreaterEqual(len(pulses), 2)
        self.assertLessEqual(len(pulses), 4)
        for command in pulses:
            self.assertAlmostEqual(command.throttle, 1.0)
            self.assertEqual(command.brake, 0.0)
        settle = [command for command in commands
                  if command.phase == "限速突破后观察"]
        self.assertEqual(len(settle), 3)
        for command in settle:
            self.assertAlmostEqual(command.throttle, 0.008)
        self.assertLess(commands[-1].throttle, 0.5)

    def test_breakthrough_requires_target_above_speed(self) -> None:
        from aic_algo.tasks.ring_turn.controller import VehicleState

        controller = self._controller(cruise_kmh=17.0)
        dt = 1.0 / 30.0
        speed = 4.78
        for frame in range(100):
            elapsed = frame * dt
            command = controller.update(
                VehicleState(speed * elapsed, 0.0, 0.0, speed),
                elapsed, dt,
            )
            self.assertNotEqual(command.phase, "限速突破脉冲")

    def test_breakthrough_stops_above_critical_band(self) -> None:
        from aic_algo.tasks.ring_turn.controller import VehicleState

        controller = self._controller(cruise_kmh=25.0)
        dt = 1.0 / 30.0
        speed = 5.50          # 19.8 km/h，已在临界区间之上
        for frame in range(100):
            elapsed = frame * dt
            command = controller.update(
                VehicleState(speed * elapsed, 0.0, 0.0, speed),
                elapsed, dt,
            )
            self.assertNotEqual(command.phase, "限速突破脉冲")

    def test_adapter_with_unified_cruise_keeps_breakthrough_enabled(self) -> None:
        route = [(0.0, 0.0), (400.0, 0.0)]
        ctx = _context("环形转弯", (0.0, 0.0), (400.0, 0.0), route)
        ctx.extra["cruise_speed_kmh"] = 25.0
        adapter = build_adapter(get_spec("环形转弯"), ctx)
        self.assertTrue(adapter.settings.shift_enabled)
        self.assertAlmostEqual(adapter.settings.cruise_speed_kmh, 25.0)

        dt = 1.0 / 30.0
        speed = 4.78
        phases = []
        for frame in range(40):   # 覆盖 0.8 s 稳定窗和 0.1 s 脉冲
            elapsed = frame * dt
            command = adapter.update(
                _state(speed * elapsed, 0.0, 0.0, speed), elapsed, dt,
            )
            phases.append(command.phase)
        self.assertIn("限速突破脉冲", phases)

    def test_breakthrough_does_not_repeat_after_speed_drops_back(self) -> None:
        from aic_algo.tasks.ring_turn.controller import VehicleState

        controller = self._controller(cruise_kmh=25.0)
        dt = 1.0 / 30.0
        commands = []
        for frame in range(240):   # 8 s
            elapsed = frame * dt
            if elapsed < 1.5:
                speed = 4.78
            elif elapsed < 4.0:
                speed = 5.50       # 已突破，高于临界区间
            else:
                speed = 4.78       # 减速回到临界点
            commands.append(controller.update(
                VehicleState(speed * elapsed, 0.0, 0.0, speed),
                elapsed, dt,
            ))
        starts = []
        previous = None
        for command in commands:
            if (command.phase == "限速突破脉冲"
                    and previous != "限速突破脉冲"):
                starts.append(command)
            previous = command.phase
        self.assertEqual(len(starts), 1)


class ComplexOvertakeAdapterTest(unittest.TestCase):
    """任务 15 必须拿到车道规划偏移，否则只会在原车道跟车。

    适配器曾只传入 path/settings，``pass_offset_m`` 保持 0，状态机直接
    进入「超车」但横向剖面恒为 0，车辆一直跟在前车后面。
    """

    LANE_WIDTH = 3.5
    ROAD_LENGTH = 320.0

    def _lane(self, lane_id, y, left_id=""):
        return SimpleNamespace(
            id=lane_id, width=self.LANE_WIDTH, left_lane_id=left_id,
            right_lane_id="",
            path_points=[_point(0.0, y), _point(self.ROAD_LENGTH, y)],
        )

    def _adapter(self, roads, route=None):
        if route is None:
            route = ((0.0, 0.0), (self.ROAD_LENGTH, 0.0))
        static = SimpleNamespace(roads=roads, sub_scenes=(), route=())
        ctx = AdapterContext(
            element=_element("复杂路况超车", (0.0, 0.0),
                             (self.ROAD_LENGTH, 0.0), route),
            static_data=static,
            car=SimpleNamespace(length=4.81, width=2.18),
            route=route,
            extra={"heading_rad": 0.0, "ego_id": 1},
        )
        return build_adapter(get_spec("复杂路况超车"), ctx)

    def _three_lanes(self):
        return (SimpleNamespace(id="r", lanes=(
            self._lane("right", 0.0, "middle"),
            self._lane("middle", self.LANE_WIDTH, "left"),
            self._lane("left", 2.0 * self.LANE_WIDTH),
        )),)

    def test_three_lane_plan_shifts_to_leftmost_lane(self) -> None:
        adapter = self._adapter(self._three_lanes())
        controller = adapter.controller
        self.assertAlmostEqual(controller.start_offset_m, 0.0)
        self.assertAlmostEqual(controller.pass_offset_m, 2.0 * self.LANE_WIDTH)
        self.assertAlmostEqual(controller.return_offset_m, 0.0)
        self.assertTrue(controller.auto_lane_offset)
        self.assertAlmostEqual(adapter.settings.lane_change_length_m, 32.0)

    def _short_four_lane_adapter(self):
        length = 146.95
        route = ((0.0, 0.0), (length, 0.0))
        ctx = _context("复杂路况超车", route[0], route[-1], route)
        ctx.static_data.roads = (SimpleNamespace(lanes=tuple(
            self._lane(str(i), i * self.LANE_WIDTH, str(i + 1) if i < 3 else "")
            for i in range(4)
        )),)
        ctx.extra.update(cruise_speed_kmh=55.0, curve_lateral_accel_mps2=3.5)
        return build_adapter(get_spec("复杂路况超车"), ctx)

    def test_short_four_lane_scene_keeps_pass_committed_at_55_kmh(self) -> None:
        adapter = self._short_four_lane_adapter()
        ctl, module = adapter.controller, adapter.module
        length = ctl.path.length_m
        self.assertGreater(ctl.settings.finish_zone_m, length)
        self.assertAlmostEqual(ctl.pass_offset_m, 10.5)
        def update(t, station, offset, lead_s):
            traffic = () if lead_s is None else (
                module.ObservedVehicle(7, lead_s, 0.0, 0.0, 0.0, 0.0, 4.5, 1.8),
            )
            return ctl.update(module.VehicleState(station, offset, 0.0, 5.0, 4.81, 2.18),
                              t, 0.05, traffic)

        for i in range(10):
            cmd = update(i * 0.05, i * 0.1, 0.0, 42.0)
        self.assertEqual(cmd.stage, "变道")
        self.assertEqual(update(6.9, 49.95, 7.0, 75.0).stage, "变道")
        self.assertEqual(update(7.0, 50.0, 10.5, 75.0).stage, "超车")
        self.assertEqual(update(9.0, 74.0, 10.5, None).stage, "超车")
        self.assertEqual(update(9.5, 77.0, 10.5, 75.0).stage, "超车")
        self.assertEqual(update(11.0, 89.0, 10.5, 75.0).stage, "返回")
        self.assertLess(ctl.shift_back_start + ctl.shift_back_length, length)

    def test_complex_pass_keeps_speed_when_return_fits_before_checkpoint(self) -> None:
        adapter = self._short_four_lane_adapter()
        controller = adapter.controller
        controller._start_pass(0.0, 0.0)
        controller.stage = "超车"
        station = controller.path.length_m - 46
        state = adapter.module.VehicleState(station, 10.5, 0.0, 9.0, 4.81, 2.18)
        command = controller.update(state, 10.0, 1 / 30, ())
        self.assertEqual(command.stage, "返回")
        self.assertGreater(controller.shift_back_length, 32.0)
        self.assertGreaterEqual(command.target_speed_mps, 9.0)
        self.assertEqual(command.brake, 0.0)

    def test_missing_road_data_falls_back_to_one_lane(self) -> None:
        adapter = self._adapter(())
        self.assertAlmostEqual(adapter.controller.pass_offset_m,
                               self.LANE_WIDTH)
        self.assertTrue(adapter.controller.auto_lane_offset)

    def test_return_tracks_original_lead_through_duplicate_ids_and_side_dropout(self) -> None:
        for disappears in (False, True):
            with self.subTest(disappears=disappears):
                adapter = self._adapter(self._three_lanes())
                ctl, module = adapter.controller, adapter.module
                original = module.ObservedVehicle(-344300, 75, 0, 0, 0, 0, 4.5, 1.8)
                far = module.ObservedVehicle(-344300, 145, 3.5, 0, 0, 0, 4.5, 1.8)
                def update(t, station, lateral, traffic):
                    state = module.VehicleState(station, lateral, 0.0, 8.0, 4.81, 2.18)
                    return ctl.update(state, t, 0.05, traffic)
                for i in range(10):
                    update(i * 0.05, 32 + i * 0.2, 0, (original, far))
                self.assertEqual(ctl.stage, "变道")
                self.assertEqual(update(5.0, 72, 7, (far, original)).stage, "超车")
                # 齐平后短暂丢失，远处同编号的邻车不得顶替原目标。
                later = (far,) if disappears else (far, original)
                self.assertEqual(update(5.3, 74, 7, later).stage, "超车")
                self.assertEqual(update(7.2, 94, 7, later).stage, "返回")

    def test_return_checks_intermediate_car_at_lane_crossing(self) -> None:
        adapter = self._adapter(self._three_lanes())
        ctl, vehicle = adapter.controller, adapter.module.ObservedVehicle
        ctl.last_speed = 5.0
        def clear(x):
            parked = vehicle(5, x, 3.5, 0, 0, 0, 4.5, 1.8)
            return ctl._shift_corridor_clear(100, (parked,), 7.0, 0.0, 32, returning=True)
        self.assertTrue(clear(98))
        self.assertFalse(clear(117))

    def test_return_picks_clear_curve_on_first_frame_after_passing(self) -> None:
        adapter = self._short_four_lane_adapter()
        ctl, module = adapter.controller, adapter.module
        station = ctl.path.length_m - 48.01
        ctl.stage = ctl._STAGE_PASS
        ctl.shift_out_start = 1.0
        ctl._update_curve_plan()
        state = module.VehicleState(station, 10.5, 0.0, 19.9 / 3.6, 4.81, 2.18)
        middle = module.ObservedVehicle(2, 130, 3.5, 0, 0, 0, 4.5, 1.8)
        blocked = module.ObservedVehicle(3, station + 10, 0, 0, 0, 0, 4.5, 1.8)
        self.assertEqual(ctl.update(state, 19.45, 0.04, (middle, blocked)).stage, "超车")
        default_length = ctl._return_length(48.01)
        self.assertFalse(ctl._shift_corridor_clear(station, (middle,), 10.5, 0, default_length, returning=True))
        self.assertEqual(ctl.update(state, 19.49, 0.04, (middle,)).stage, "返回")
        curve = ctl.return_curve
        self.assertTrue(ctl._shift_corridor_clear(station, (middle,), 10.5, 0, curve.length_m,
                                                  returning=True, curve=curve))
        self.assertAlmostEqual(ctl._offset_at(ctl.shift_back_start + curve.length_m),
                               ctl.return_offset_m)
        self.assertLess(ctl.shift_back_start + curve.length_m, ctl.path.length_m)

    def test_missing_left_lane_chain_uses_geometry(self) -> None:
        # 平台只给车道中心线、不给 leftLane 链时仍要找到最左同向车道，
        # 不能让 pass_offset 退化成 0（那样又会只在原车道跟车）。
        roads = (SimpleNamespace(id="r", lanes=(
            self._lane("right", 0.0),
            self._lane("middle", self.LANE_WIDTH),
            self._lane("left", 2.0 * self.LANE_WIDTH),
        )),)
        adapter = self._adapter(roads)
        self.assertAlmostEqual(adapter.controller.pass_offset_m,
                               2.0 * self.LANE_WIDTH)
        self.assertAlmostEqual(adapter.settings.lane_change_length_m, 32.0)

    def test_route_that_already_changes_lane_is_tracked_directly(self) -> None:
        route = ((0.0, 0.0), (40.0, 0.0), (60.0, self.LANE_WIDTH),
                 (self.ROAD_LENGTH, self.LANE_WIDTH))
        adapter = self._adapter(self._three_lanes(), route)
        controller = adapter.controller
        self.assertFalse(controller.auto_lane_offset)
        self.assertAlmostEqual(controller.pass_offset_m, 0.0)
        self.assertAlmostEqual(controller.return_offset_m, 0.0)

    def test_still_adjacent_vehicle_releases_limit_without_stopping_ego(self) -> None:
        adapter = self._adapter(self._three_lanes())
        vehicle = adapter.module.ObservedVehicle(
            9, 15.0, self.LANE_WIDTH, 0.0, 0.0, 0.0, 4.5, 1.8,
        )
        controller = adapter.controller
        # 复现连续场景切入时仍有车速，邻车速度回显为零的条件。
        state = adapter.module.VehicleState(0.0, 0.0, 0.0, 26.5 / 3.6, 4.81, 2.18)
        dt = 1 / 30
        previous_brake = 0.0
        for frame in range(46):
            command = controller.update(state, frame * dt, dt, (vehicle,))
            self.assertGreater(command.target_speed_mps, 0.0)
            self.assertLessEqual(command.brake, 0.03)
            self.assertLessEqual(command.brake - previous_brake, 0.20 * dt + 1e-9)
            previous_brake = command.brake
        self.assertIsNone(controller.low_lane_cap_mps)
        self.assertEqual(command.phase, "巡航")

    def test_moving_adjacent_vehicle_with_zero_speed_echo_still_limits_ego(self) -> None:
        adapter = self._adapter(self._three_lanes())
        controller = adapter.controller
        state = adapter.module.VehicleState(0.0, 0.0, 0.0, 3.0, 4.81, 2.18)
        dt = 1 / 30
        for frame in range(25):
            vehicle = adapter.module.ObservedVehicle(
                9, 11.0 + 1.5 * frame * dt, self.LANE_WIDTH, 0.0,
                0.0, 0.0, 4.5, 1.8,
            )
            command = controller.update(state, frame * dt, dt, (vehicle,))
        self.assertAlmostEqual(controller._traffic_velocities[(9, 0)][0], 1.5)
        self.assertLess(controller.low_lane_cap_mps, adapter.settings.cruise_speed_mps)
        self.assertGreater(command.target_speed_mps, 0.0)
        self.assertEqual(command.phase, "低速车道禁止超车")

    def test_still_in_lane_vehicle_can_brake_above_the_routine_limit(self) -> None:
        adapter = self._adapter(self._three_lanes())
        controller = adapter.controller
        dt = 0.05
        state = adapter.module.VehicleState(0.0, 0.0, 0.0, 5.0, 4.81, 2.18)
        controller.update(state, 0.0, dt)
        obstacle = adapter.module.ObservedVehicle(
            4, 6.0, 0.0, 0.0, 0.0, 0.0, 4.5, 1.8,
        )
        command = controller.update(state, dt, dt, (obstacle,))
        self.assertEqual((command.phase, command.target_speed_mps, command.throttle),
                         ("车距不足，制动", 0.0, 0.0))
        self.assertGreater(command.brake, 0.03)

    def test_return_waits_for_lane_to_clear_through_end_of_merge(self) -> None:
        roads = (SimpleNamespace(id="r", lanes=(
            self._lane("slow", 0.0, "fast"),
            self._lane("fast", self.LANE_WIDTH),
        )),)
        adapter = self._adapter(roads)
        module, controller = adapter.module, adapter.controller
        controller.stage = controller._STAGE_PASS
        controller.shift_out_start = 200.0
        stopped_car = module.ObservedVehicle(9, 296.0, 0.0, 0.0, 0.0, 0.0, 4.5, 1.8)

        before = module.VehicleState(268.0, self.LANE_WIDTH, 0.0, 7.0, 4.81, 2.18)
        wait = controller.update(before, 39.0, 0.05, (stopped_car,))
        self.assertEqual(wait.stage, "超车")
        self.assertIsNone(controller.shift_back_start)
        self.assertGreater(wait.target_speed_mps, 0.0)
        self.assertLessEqual(wait.brake, 0.03)

        alongside = module.VehicleState(299.0, self.LANE_WIDTH, 0.0, 3.0, 4.81, 2.18)
        self.assertEqual(controller.update(alongside, 44.5, 0.05, (stopped_car,)).stage,
                         "超车")
        controller.update(alongside, 44.72, 0.05, (stopped_car,))
        # 邻车确认静止后，按最早接近车身的位置检查后方净距。
        returning = controller.update(alongside, 44.94, 0.05, (stopped_car,))
        self.assertEqual(returning.stage, "返回")
        self.assertLess(controller.shift_back_start + controller.shift_back_length,
                        controller.path.length_m)

    def test_near_finish_distinguishes_following_from_collision_risk(self) -> None:
        adapter = self._adapter(self._three_lanes())
        module, controller = adapter.module, adapter.controller
        state = module.VehicleState(288.0, 0.0, 0.0, 6.55, 4.81, 2.18)
        lead = module.ObservedVehicle(9, 305.0, 0.0, 0.0, 0.0, 0.0, 4.5, 1.8)
        follow = controller.update(state, 39.0, 0.05, (lead,))
        self.assertEqual(follow.phase, "跟随前车")
        self.assertGreater(follow.target_speed_mps, 0.0)
        self.assertLessEqual(follow.brake, 0.03)
        self.assertIsNone(controller.tracker_emergency_decel)

        state = module.VehicleState(299.0, 0.0, 0.0, 6.55, 4.81, 2.18)
        emergency = controller.update(state, 39.05, 0.05, (lead,))
        self.assertEqual((emergency.phase, emergency.target_speed_mps, emergency.throttle),
                         ("车距不足，制动", 0.0, 0.0))
        self.assertGreater(emergency.brake, 0.03)
        self.assertLessEqual(emergency.brake - follow.brake, 0.04 + 1e-9)

    def test_complex_duplicate_traffic_returns_between_cars_at_speed(self) -> None:
        """连续场景 4 简化模型，非平台回放。两车同编号，速度回显失效，刹车滞后四帧。"""
        from aic_algo.core.curve_planning import STEERING_SPEED_LOSS
        module = self._adapter(()).module
        settings = module.ComplexOvertakeSettings(
            cruise_speed_kmh=55, finish_speed_mps=55 / 3.6 - 0.05, finish_zone_m=170,
            lane_change_length_m=20, curve_lateral_accel_mps2=3.5, target_rise_rate_mps2=2,
        )
        dt = 1 / 30
        for gap, remaining, kmh, echo in ((50.21, 149.62, 54.6, 596.42), (20.09, 119.5, 51.7, 0.0)):
            with self.subTest(gap=gap):
                path = module.PolylinePath([(0, 0), (326, 0)])
                ctl = module.ComplexOvertakeController(path, settings, 3.63, -0.05, -0.11)
                x, y, yaw, speed = 326 - remaining, -0.11, 0.0, kmh / 3.6
                first_x = x + gap + 4.65
                delayed = deque([0.0] * 4)
                stages = []
                for tick in range(750):
                    t = tick * dt
                    traffic = tuple(module.ObservedVehicle(
                        7, first_x + dx + 5.24 * t, 0, 0, echo, 0, 4.5, 1.8,
                    ) for dx in (0, 30))
                    cmd = ctl.update(module.VehicleState(x, y, yaw, speed, 4.8, 2.18),
                                     t, dt, traffic, gear_echo="D", brake_echo=delayed[-1])
                    if not stages or stages[-1] != cmd.stage:
                        stages.append(cmd.stage)
                    self.assertEqual(cmd.throttle * cmd.brake, 0)
                    if abs(y) < 2.3:
                        self.assertGreater(min(abs(car.x - x) for car in traffic) - 4.65, 5)
                    if x >= 326:
                        break
                    delayed.append(cmd.brake)
                    brake = delayed.popleft()
                    accel = (-55 * brake - 0.14 if brake or cmd.brake
                             else min(1.9, 13 * cmd.throttle - 0.15))
                    self.assertGreater(accel, -5)
                    speed = max(0, speed + accel * dt)
                    yaw += speed * dt * math.tan(-0.70 * cmd.steering) / (2.7 * (1 + STEERING_SPEED_LOSS * speed**2))
                    x += speed * dt * math.cos(yaw)
                    y += speed * dt * math.sin(yaw)
                self.assertGreaterEqual(x, 326)
                self.assertAlmostEqual(y, -0.05, delta=0.3)
                self.assertEqual(stages, ["跟车", "变道", "超车", "返回", "跟车"])
                self.assertEqual(ctl._next_track_index[7], 2)

    def _left_lane_controller(self):
        module = self._adapter(()).module
        settings = module.ComplexOvertakeSettings(
            cruise_speed_kmh=55, finish_speed_mps=55 / 3.6 - 0.05, finish_zone_m=170,
            lane_change_length_m=20, curve_lateral_accel_mps2=3.5, target_rise_rate_mps2=2,
        )
        path = module.PolylinePath([(0, 0), (326, 0)])
        ctl = module.ComplexOvertakeController(path, settings, 3.63, -0.05, -0.11)
        ctl.shift_out_start = 150
        ctl.stage = "超车"
        ctl.target_cleared = True
        ctl._update_curve_plan()
        return module, ctl

    def test_replan_after_passing_when_next_gap_is_closing(self):
        """日志中的回并前距，辅以假设车流。先超越下一辆慢车，再回原车道。"""
        from aic_algo.core.curve_planning import STEERING_SPEED_LOSS
        module, ctl = self._left_lane_controller()
        x, y, speed, yaw = 326 - 73.5, 3.63, 41.9 / 3.6, 0.0
        front = x + 15.08 + 4.65
        dt = 1 / 30
        delayed = deque([0.0] * 4)
        for tick in range(360):
            t = tick * dt
            cars = tuple(module.ObservedVehicle(7, front + dx + t * 5.24, 0, 0, 5.24, 0, 4.5, 1.8)
                         for dx in (-30, 0))
            cmd = ctl.update(module.VehicleState(x, y, yaw, speed, 4.8, 2.18), t, dt, cars,
                             gear_echo="D", brake_echo=delayed[-1])
            if tick == 0:
                self.assertIsNotNone(ctl.merge_plan)
                self.assertIsNone(ctl.merge_plan.front)
            if cmd.stage == "返回":
                self.assertGreater(x - cars[1].x - 4.65, 5)
            if x >= 326:
                break
            delayed.append(cmd.brake)
            brake = delayed.popleft()
            speed += dt * (-55 * brake - 0.14 if brake or cmd.brake else min(1.9, 13 * cmd.throttle - 0.15))
            yaw += speed * dt * math.tan(-0.70 * cmd.steering) / (2.7 * (1 + STEERING_SPEED_LOSS * speed**2))
            x += speed * dt * math.cos(yaw)
            y += speed * dt * math.sin(yaw)
        self.assertGreaterEqual(x, 326)
        self.assertIsNotNone(ctl.pass_finished_s)
        self.assertAlmostEqual(y, -0.05, delta=0.3)

    def test_adjacent_stopped_car_does_not_hold_clear_passing_lane(self):
        module, ctl = self._left_lane_controller()
        x = 326 - 25.81
        state = module.VehicleState(x, 3.63, 0, 0, 4.8, 2.18)
        parked = module.ObservedVehicle(7, x + 6, 0, 0, 0, 0, 4.5, 1.8)
        for tick in range(31):
            cmd = ctl.update(state, tick / 30, 1 / 30, (parked,), gear_echo="D", brake_echo=0)
        self.assertEqual(cmd.stage, "超车")
        self.assertGreater(cmd.target_speed_mps, 0)
        self.assertGreater(cmd.throttle, 0)
        # 真正出现在左道内的障碍仍然优先于任何继续超车的方案。
        blocked = replace(parked, y=3.63)
        cmd = ctl.update(replace(state, speed_mps=3.0), 1.1, 1 / 30, (parked, blocked))
        self.assertEqual(cmd.throttle, 0)
        self.assertGreater(cmd.brake, 0)
        self.assertEqual(cmd.target_speed_mps, 0)

    def test_delayed_emergency_brake_and_release_at_speed(self) -> None:
        ctl = self._adapter(()).controller
        dt, speed = 1 / 30, 14.35
        delayed = deque([0.0] * 4)
        ctl.tracker_emergency_decel = ctl.tracker.EMERGENCY_TARGET_MPS2
        for tick in range(40):
            target = ctl._slew_target_speed(0.0, speed, dt)
            throttle, brake = ctl.tracker.update(target, speed, dt, ctl.tracker_emergency_decel,
                                                  brake_only=True)
            self.assertEqual(throttle, 0.0)
            self.assertLess(brake * 55.0, 5.0)
            delayed.append(brake)
            speed -= delayed.popleft() * 55.0 * dt
        self.assertLess(speed, 11)
        ctl.tracker_emergency_decel = None
        self.assertAlmostEqual(ctl._slew_target_speed(15.0, speed, dt), speed, delta=0.25)

    def test_complex_finish_only_parks_after_stable_stop(self) -> None:
        adapter = self._adapter(())
        def update(tick, speed, gear="D"):
            state = adapter.module.VehicleState(322, 3.5, 0, speed, 4.8, 2.18)
            control = adapter.controller.update(state, tick / 30, 1 / 30, gear_echo=gear)
            return _normalize_control(control, adapter.module)
        for tick in range(15):
            cmd = update(tick, 10)
            self.assertEqual(cmd.gear, "D")
            self.assertLess(cmd.brake * 55, 5)
            self.assertIn("错过回并", cmd.phase)
        self.assertEqual(update(15, 0.0).gear, "D")
        for tick in range(16, 21):
            cmd = update(tick, 0.01)
            self.assertLessEqual(cmd.brake, 0.035)
        self.assertEqual(cmd.gear, "P")
        parked = update(21, 0, "P")
        self.assertEqual((parked.gear, parked.throttle, parked.brake), ("P", 0, 0))

    def test_closed_loop_passes_from_leftmost_lane_and_returns(self) -> None:
        """三车道闭环：必须横移到最左车道超越慢车，再回到终点车道。"""
        adapter = self._adapter(self._three_lanes())
        module = adapter.module
        controller = adapter.controller
        traffic = [
            {"id": 2, "x": 95.0, "y": 0.0, "v": 8.0 / 3.6},
            {"id": 4, "x": 70.0, "y": self.LANE_WIDTH, "v": 13.0 / 3.6},
            {"id": 6, "x": 35.0, "y": 2.0 * self.LANE_WIDTH, "v": 21.0 / 3.6},
        ]
        step = 0.05
        x = y = yaw = speed = 0.0
        stages = []
        lower_passes = 0
        violations = 0
        previous_gap = {car["id"]: car["x"] for car in traffic}
        finish = None
        for tick in range(int(120.0 / step) + 1):
            elapsed = tick * step
            obstacles = tuple(
                module.ObservedVehicle(
                    id=car["id"], x=car["x"], y=car["y"], yaw_rad=0.0,
                    vx_mps=car["v"], vy_mps=0.0, length_m=4.5, width_m=1.8,
                )
                for car in traffic
            )
            command = controller.update(
                module.VehicleState(x, y, yaw, speed, 4.6, 1.8),
                elapsed, step, obstacles,
            )
            if not stages or stages[-1] != command.stage:
                stages.append(command.stage)
            if command.remaining_m <= 0.0:
                finish = elapsed
                break
            drag = 0.15 + 0.01 * speed
            throttle = command.throttle
            if speed < 1e-6 and throttle * 300.0 <= drag:
                drag = throttle * 300.0
            speed = max(0.0, min(17.2 / 3.6, speed + (
                300.0 * throttle - 20.0 * command.brake - drag) * step))
            front = -0.70 * command.steering
            yaw += speed * math.tan(front) / 2.7 * step
            x += speed * math.cos(yaw) * step
            y += speed * math.sin(yaw) * step
            for car in traffic:
                car["x"] += car["v"] * step
                if car["y"] < 1.5 * self.LANE_WIDTH:
                    gap = car["x"] - x
                    if previous_gap[car["id"]] > 0.0 >= gap:
                        lower_passes += 1
                        if y < 1.4 * self.LANE_WIDTH:
                            violations += 1
                    previous_gap[car["id"]] = gap
        self.assertIsNotNone(finish, "闭环未在 120 s 内到达终点")
        self.assertIn("变道", stages)
        self.assertIn("超车", stages)
        self.assertIn("返回", stages)
        self.assertGreaterEqual(lower_passes, 1)
        self.assertEqual(violations, 0)
        self.assertLessEqual(abs(y), 0.5)


class OvertakeAdapterTest(unittest.TestCase):
    """任务 14：80 m 级连续场景必须按路径长度压缩超车参数。"""

    def test_close_lead_cancels_the_active_start(self) -> None:
        adapter = self._adapter()
        module = adapter.module
        controller = adapter.controller
        yaw = math.pi / 2
        first = controller.update(module.VehicleState(0.0, 0.0, yaw, 0.0), 0.0, 0.05)
        self.assertAlmostEqual(first.throttle, 0.0044)
        lead = module.ObservedVehicle(2, 0.0, 5.8, yaw, 0.0, 0.0, 4.5, 1.8)
        command = controller.update(module.VehicleState(0.0, 0.02, yaw, 0.6),
                                    0.05, 0.05, (lead,))
        self.assertEqual(command.phase, "车距不足，制动")
        self.assertEqual((command.target_speed_mps, command.throttle), (0.0, 0.0))
        self.assertGreater(command.brake, 0.0)
        self.assertIsNone(controller.tracker.standing_start)

    def test_prelaid_pass_is_smoothed_and_does_not_get_follow_only_speed_cap(self) -> None:
        route = ((0.0, 0.0), (6.0, 0.0), (9.0, 0.0), (16.0, 3.7),
                 (22.0, 3.7), (44.0, 3.7), (51.0, 3.7), (60.0, 0.0))
        ctx = _context("左侧车道超车", route[0], route[-1], route)
        ctx.extra["cruise_speed_kmh"] = 55.0
        def border(y, name):
            return SimpleNamespace(type=SimpleNamespace(name=name),
                                   path_points=((-6.0, y), (67.0, y)))

        divider = border(1.85, "DASH_LINE")
        right = SimpleNamespace(id=1, left_lane_id=2, path_points=(_point(-6.0, 0), _point(67.0, 0)),
                                left_border=divider, right_border=border(-1.85, "SIDE_LINE"))
        left = SimpleNamespace(id=2, path_points=(_point(-6.0, 3.7), _point(67.0, 3.7)),
                               left_border=border(5.55, "MIDDLE_LINE"), right_border=divider)
        ctx.static_data.roads = (SimpleNamespace(lanes=(right, left)),)
        adapter = build_adapter(get_spec(ctx.element.name), ctx)
        self.assertIn("平缓超车回并", adapter.path.name)
        self.assertFalse(adapter.controller.auto_lane_offset)
        peak_yaw = max(abs(adapter.path.point_at(i / 2)[2]) for i in range(121))
        self.assertLess(peak_yaw, math.radians(19.0))
        target, *_ = adapter.controller._target_speed(8.0, adapter.path.length_m - 8.0, 4.4, 0.0)
        self.assertGreater(target * 3.6, 24.0)
        state = adapter.module.VehicleState(0.0, 0.0, 0.0, 7.0)
        other = adapter.module.ObservedVehicle(99, 80, 20, 0.0, 0.0, 0.0, 4.5, 1.8)
        adapter.controller.update(state, 0.0, 1/30, (other,))
        self.assertFalse(adapter.controller.auto_lane_offset)
        lead = adapter.module.ObservedVehicle(2, 23, 0, 0.0, 0.0, 0.0, 4.5, 1.8)
        adapter.controller.update(state, 1/30, 1/30, (lead,))
        self.assertEqual(adapter.controller.stage, "变道")
        self.assertEqual(adapter.controller.pass_vehicle_id, 2)
        self.assertAlmostEqual(adapter.controller.pass_offset_m, 3.7)

    def _adapter(self, cruise_speed_kmh=None, length_m=80.0):
        route = ((0.0, 0.0), (0.0, length_m))
        ctx = AdapterContext(
            element=_element("左侧车道超车", route[0], route[-1], route),
            static_data=SimpleNamespace(roads=(), sub_scenes=(), route=()),
            car=SimpleNamespace(length=4.81, width=2.18),
            route=route,
            extra={"heading_rad": math.pi / 2, "ego_id": 1,
                   "cruise_speed_kmh": cruise_speed_kmh},
        )
        return build_adapter(get_spec("左侧车道超车"), ctx)

    def test_short_scene_opens_trigger_window_and_keeps_lane_change_length(self) -> None:
        adapter = self._adapter()
        self.assertLessEqual(adapter.settings.min_overtake_remaining_m, 56.0)
        self.assertEqual(adapter.settings.lane_change_length_m, 20.0)
        # 连续场景前车净距约 38 m（中心距 42 m），触发中心距要相应放大。
        self.assertGreaterEqual(adapter.settings.trigger_center_gap_m, 42.0)
        # 回移判据按路径长度封顶，不随 30 km/h 的终点降速区扩到约 50 m。
        self.assertAlmostEqual(adapter.controller.return_zone_m, 24.0)
        self.assertTrue(adapter.controller.auto_lane_offset)
        self.assertGreater(adapter.controller.pass_offset_m, 3.0)

    def test_lead_at_continuous_scene_distance_starts_lane_change(self) -> None:
        # 与 23:21 连续场景一致：前车中心距约 42 m（净距约 38 m）。
        adapter = self._adapter()
        module = adapter.module
        for i in range(20):
            t = i * 0.05
            state = module.VehicleState(0.0, 0.5 + 3.7 * t, math.pi / 2, 3.7)
            obstacle = module.ObservedVehicle(
                id=2, x=0.0, y=42.5 + 3.0 * t, yaw_rad=math.pi / 2,
                vx_mps=0.0, vy_mps=3.0, length_m=4.5, width_m=1.8,
            )
            adapter.controller.update(state, t, 0.05, (obstacle,))
        self.assertEqual(adapter.controller.stage, "变道")
        self.assertGreater(adapter.controller._offset_at(4.0), 0.0)

    def test_short_pass_tracks_the_same_car_until_clear_and_returns_at_checkpoint(self) -> None:
        # 复现短场景：前车以约 3 m/s 行驶，随后在终点前约 7 m 停车，SDK 速度字段一直为零。
        for entry_speed in (0.0, 17.2 / 3.6):
            with self.subTest(entry_speed=entry_speed):
                adapter = self._adapter(55.0)
                module, ctl = adapter.module, adapter.controller
                speed, station = entry_speed, 0.0
                dt = 1 / 30
                for frame in range(900):
                    t = frame * dt
                    lead_s = min(72.7, 42 + 3 * t)
                    lead = module.ObservedVehicle(7, 0, lead_s, math.pi / 2, 0, 0, 4.5, 1.8)
                    lateral = ctl._offset_at(station)
                    state = module.VehicleState(-lateral, station, math.pi / 2, speed, 4.81, 2.18)
                    cmd = ctl.update(state, t, dt, (lead,))
                    if 23 < station < 50:
                        self.assertEqual(cmd.stage, "超车")
                        self.assertFalse(ctl.pass_completed)
                    if ctl.pass_completed:
                        self.assertGreaterEqual(station - lead_s, (4.81 + 4.5) / 2)
                    if cmd.stage == "返回":
                        self.assertEqual(ctl.pass_vehicle_id, 7)
                    if station >= 80:
                        break
                    speed += dt * max(-2.5, min(1.18, (cmd.target_speed_mps - speed) * 1.8))
                    station += dt * speed
                self.assertGreaterEqual(station, 80)
                self.assertTrue(ctl.pass_completed)
                self.assertLess(abs(lateral), 0.75)

    def test_obstructed_left_lane_reopens_and_lead_speed_is_shared_with_braking(self) -> None:
        adapter = self._adapter(55, length_m=160)
        module, ctl = adapter.module, adapter.controller
        for frame in range(32):
            t = frame * 0.05
            state = module.VehicleState(0, 6*t, math.pi / 2, 6)
            lead = module.ObservedVehicle(7, 0, 36 + 3*t, math.pi / 2, 0, 0, 4.5, 1.8)
            blocker = module.ObservedVehicle(8, -3.5, 6*t + 4, math.pi / 2, 0, 6, 4.5, 1.8)
            cmd = ctl.update(state, t, 0.05, (lead, blocker) if frame < 30 else (lead,))
            if frame == 29:
                self.assertEqual(cmd.stage, "跟车")
                self.assertAlmostEqual(ctl.path_blocker.forward_speed_mps, 3.0, delta=0.03)
        self.assertEqual(cmd.stage, "变道")

    def test_shift_out_can_accelerate_but_short_return_limits_speed(self) -> None:
        adapter = self._adapter(cruise_speed_kmh=45.0)
        controller = adapter.controller
        state = adapter.module.VehicleState
        controller._start_pass(0.0, 0.0)
        shift_out = controller.update(
            state(0.0, 0.0, math.pi / 2, 16.0 / 3.6), 0.0, 1.0 / 30,
        )
        self.assertEqual(shift_out.stage, "变道")
        self.assertGreater(shift_out.target_speed_mps * 3.6, 17.2)
        self.assertGreater(shift_out.curvature_1pm, 0.02)

        controller._start_return(63.0, 17.0)
        controller.previous_target_speed = 37.0 / 3.6
        returned = controller.update(
            state(-3.5, 63.0, math.pi / 2, 37.0 / 3.6), 10.0, 1.0 / 30,
        )
        self.assertEqual(returned.stage, "返回")
        self.assertLess(returned.target_speed_mps * 3.6, 24.0)
        self.assertGreater(returned.curvature_1pm, shift_out.curvature_1pm)
        # 极短回并允许占用原先固定预留的 3 m，检查点处仍须完成回正。
        self.assertAlmostEqual(controller.shift_back_start + controller.shift_back_length, 80.0)
        self.assertAlmostEqual(controller._offset_at(80.0), 0.0)
        self.assertLess(abs(controller.trajectory.point_at(controller.trajectory.length_m)[2] - math.pi / 2),
                        math.radians(1.0))

    def test_speed_cap_can_break_before_left_lane_change_finishes(self) -> None:
        adapter = self._adapter(cruise_speed_kmh=45.0)
        controller = adapter.controller
        controller._start_pass(0.0, 0.0)
        pinned = 17.2 / 3.6
        dt = 1 / 30
        message = SimpleNamespace(main_vehicle=SimpleNamespace(gear="DRIVE", brake=0.0), obstacles=())
        for frame in range(48):
            elapsed = frame * dt
            station = 6.0 + pinned * elapsed
            lateral = controller._offset_at(station)
            command = adapter.update(_state(-lateral, station, math.pi / 2, pinned), elapsed, dt, message)
            if command.throttle == 1.0:
                break
        self.assertEqual(command.throttle, 1.0)
        self.assertEqual(controller.stage, "变道")
        self.assertLess(lateral, adapter.settings.lane_width_m - 0.5)
        self.assertGreater(command.target_speed_mps, pinned)

    def test_long_return_can_keep_cruise_speed_through_both_bends(self) -> None:
        adapter = self._adapter(cruise_speed_kmh=28.0, length_m=220.0)
        controller = adapter.controller
        controller._start_pass(0.0, 0.0)
        controller._start_return(80.0, 140.0)
        speed = 28 / 3.6
        for frame, station in enumerate((80.0, 85.0, 93.0, 100.0, 105.0)):
            state = adapter.module.VehicleState(
                -controller._offset_at(station), station, math.pi / 2, speed
            )
            command = controller.update(state, 10.0 + frame / 30, 1 / 30)
            self.assertEqual(command.stage, "返回")
            self.assertAlmostEqual(command.target_speed_mps, speed)
            self.assertEqual(command.brake, 0.0)

    def test_short_return_reuses_the_previewed_speed_at_handoff(self) -> None:
        adapter = self._adapter(cruise_speed_kmh=45.0)
        controller, module = adapter.controller, adapter.module
        controller._start_pass(0.0, 0.0)
        controller.stage = "超车"
        speed = 7.55
        # 取车头到达目标车中心前后的相邻两帧。
        lead = module.ObservedVehicle(2, 0.0, 59.65, math.pi / 2, 0.0, 3.0, 4.5, 1.8)
        passing = controller.update(
            module.VehicleState(-3.5, 57.1, math.pi / 2, speed, 4.81, 2.18),
            9.6, 0.1, (lead,),
        )
        self.assertIsNotNone(controller.preview_return)
        returning = controller.update(
            module.VehicleState(-3.5, 57.855, math.pi / 2, speed, 4.81, 2.18),
            9.7, 0.1, (replace(lead, y=lead.y + 0.3),),
        )
        self.assertEqual(returning.stage, "返回")
        self.assertLess(abs(returning.target_speed_mps - passing.target_speed_mps) * 3.6, 1.0)

    def test_scene_two_pass_plans_both_shifts_before_accelerating(self) -> None:
        adapter = self._adapter(55.0, length_m=59.16)
        module = adapter.module
        settings = replace(adapter.settings, lane_width_m=3.95, lane_change_length_m=22.0,
                           curve_lateral_accel_mps2=3.5)
        ctl = module.OvertakeController(adapter.path, settings)
        ctl._start_pass(0.0, 0.0)
        ctl.pass_vehicle_id = 7
        speed, station, dt = 8.0, 0.0, 1 / 30
        ctl.tracker.prepare_handoff(speed, 0.049)
        stages = set()
        for frame in range(300):
            elapsed = frame * dt
            lead = module.ObservedVehicle(7, 0, 24.2 + 3 * elapsed, math.pi / 2, 0, 3, 4.5, 1.8)
            state = module.VehicleState(-ctl._offset_at(station), station, math.pi / 2, speed, 4.81, 2.18)
            command = ctl.update(state, elapsed, dt, (lead,))
            stages.add(command.stage)
            self.assertEqual(command.brake, 0.0)
            self.assertGreaterEqual(command.target_speed_mps, speed - 0.05)
            speed += dt * min(1.5, 2 * (command.target_speed_mps - speed))
            station += speed * dt
            if station >= ctl.path.length_m:
                break
        self.assertGreaterEqual(station, ctl.path.length_m)
        self.assertTrue({"变道", "超车", "返回"} <= stages)
        self.assertTrue(ctl.pass_completed)
        self.assertGreater(speed * 3.6, 30.0)
        self.assertLess(abs(ctl._offset_at(ctl.path.length_m)), 0.05)

    def test_clear_pass_keeps_speed_but_brakes_for_a_new_blocker(self) -> None:
        adapter = self._adapter(55.0, length_m=180.0)
        ctl, module = adapter.controller, adapter.module
        ctl.last_speed = 10.0
        ctl._start_pass(0.0, 0.0)
        self.assertGreater(ctl.shift_out_length, ctl.settings.lane_change_length_m)
        state = module.VehicleState(0, 0, math.pi / 2, 10.0, 4.81, 2.18)
        command = ctl.update(state, 0.0, 1 / 30, ())
        self.assertGreaterEqual(command.target_speed_mps, 10.0)
        self.assertEqual(command.brake, 0.0)
        blocker = module.ObservedVehicle(5, -3.5, 54, math.pi / 2, 0, 0, 4.5, 1.8)
        state = replace(state, x=-3.5, y=46)
        command = ctl.update(state, 4.6, 1 / 30, (blocker,))
        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)


class EndpointPolicyTest(unittest.TestCase):
    """连续场景检查点任务不在终点前减速；停车类任务保持原逻辑。"""

    def test_checkpoint_task_finish_speed_is_raised_to_cruise(self) -> None:
        from aic_algo.core.adapters import (_apply_endpoint_policy,
                                            _apply_speed)
        for name in ("车辆直行", "直角转弯", "限速行驶", "十字路口通行",
                     "绿灯禁行", "车辆汇入", "车辆切出"):
            with self.subTest(name=name):
                spec = get_spec(name)
                settings = _apply_speed(make_settings(name), 30.0)
                settings = _apply_endpoint_policy(settings, spec, 30.0)
                self.assertGreaterEqual(settings.finish_speed_mps,
                                        30.0 / 3.6 - 0.06)

    def test_stop_task_is_not_changed_by_endpoint_policy(self) -> None:
        from aic_algo.core.adapters import (_apply_endpoint_policy,
                                            _apply_speed)
        for name in ("车辆停止", "车辆紧急停止", "上下坡驻车",
                     "垂直车道泊车", "平行车道泊车", "异形车道泊车", "斜坡泊车"):
            with self.subTest(name=name):
                spec = get_spec(name)
                settings = _apply_speed(make_settings(name), 30.0)
                changed = _apply_endpoint_policy(settings, spec, 30.0)
                self.assertFalse(hasattr(changed, "finish_speed_mps")
                                 and getattr(changed, "finish_speed_mps") > 5.0)

    def test_lane_change_keeps_cruise_through_checkpoint(self) -> None:
        route = [(0.0, 0.0), (100.0, 0.0)]
        ctx = _context("车辆变道", (0.0, 0.0), (100.0, 0.0), route)
        ctx.extra["cruise_speed_kmh"] = 30.0
        adapter = build_adapter(get_spec("车辆变道"), ctx)
        command = adapter.update(_state(x=90.0, speed=8.0), 5.0, 0.05)
        self.assertGreater(command.target_speed_mps, 7.0)

    def test_lane_change_recovery_waits_for_pedal_feedback(self) -> None:
        from aic_algo.tasks.lane_change.drive import PedalTracker

        tracker = PedalTracker()
        tracker.prepare_handoff(3.29, 0.0167)
        tracker.throttle_echo = 0.0167
        for _ in range(24):
            throttle, brake = tracker.update(7.0, 3.29, 1 / 30)
            self.assertGreaterEqual(throttle, 0.0167)
            self.assertLessEqual(throttle, 0.02871)
            self.assertEqual(brake, 0.0)
        for _ in range(15):
            tracker.throttle_echo = throttle
            throttle, _ = tracker.update(7.0, 3.29, 1 / 30)
        self.assertGreater(throttle, 0.045)
        throttle, brake = tracker.update(0.0, 3.29, 1 / 30, 4.5, brake_only=True)
        self.assertEqual(throttle, 0.0)
        self.assertGreater(brake, 0.0)

    def test_short_lane_change_aligns_with_the_straight_entrance_of_a_bend(self):
        route = [(0., 0.), (5.7, 0.), (16., -4.), (38., -4.), (65., 30.)]
        scenes = (SimpleNamespace(name="车辆变道", start_point=_point(0., 0.), end_point=_point(16., -4.)),
                  SimpleNamespace(name="环形转弯", start_point=_point(17., -4.), end_point=_point(65., 30.)))
        ctx = _context("车辆变道", route[0], route[2], route)
        ctx.static_data.sub_scenes = scenes
        dispatcher = ContinuousDispatcher(ctx.static_data, ctx.car, route)
        heading = dispatcher._next_straight_heading(ctx.element)
        self.assertAlmostEqual(heading, 0.)
        ctx.extra.update(next_straight_heading_rad=heading)
        path = build_adapter(get_spec("车辆变道"), ctx).path
        self.assertAlmostEqual(path.point_at(path.length_m - 1.)[2], 0., delta=0.01)
        self.assertAlmostEqual(path.points[-1][1], -4.)

    def test_lane_change_aligns_a_partly_diagonal_exit_before_straight_handoff(self) -> None:
        route = [(0., 0.), (17., 0.), (55., 3.82)]
        ctx = _context("车辆变道", route[0], route[-1], route)
        ctx.extra.update(heading_rad=0., next_straight_heading_rad=0.)
        path = build_adapter(get_spec("车辆变道"), ctx).path
        for before_end in (6., 3., 0.):
            _, y, heading = path.point_at(path.length_m - before_end)
            self.assertAlmostEqual(y, 3.82, places=2)
            self.assertAlmostEqual(heading, 0., places=2)

    def test_straight_handoff_waits_for_pedal_echo_and_reports_actual_offset(self) -> None:
        ctx = _context("车辆直行", end=(120., 0.))
        ctx.extra["cruise_speed_kmh"] = 55.
        adapter = build_adapter(get_spec("车辆直行"), ctx)
        message = SimpleNamespace(main_vehicle=SimpleNamespace(gear="DRIVE", brake=0., throttle=0.058))
        adapter.controller.tracker.prepare_handoff(11., 0.058)
        previous = 0.058
        for i in range(45):
            cmd = adapter.update(_state(i * 11 / 30, 0.7, speed=11.), i / 30, 1 / 30, message)
            self.assertLessEqual(cmd.throttle, previous + 0.12 / 30 + 1e-8)
            self.assertLessEqual(cmd.throttle, message.main_vehicle.throttle + 0.01801)
            self.assertAlmostEqual(cmd.lateral_m, 0.7)
            if i > 24:
                message.main_vehicle.throttle = cmd.throttle
            previous = cmd.throttle
        self.assertGreater(previous, 0.08)

    def test_lane_change_rebuilds_diagonal_route_and_limits_speed_on_actual_bend(self) -> None:
        start, end = (-2.0, -2.0), (-6.0, -52.0)
        ctx = _context("车辆变道", start, end, (start, end))
        ctx.extra.update(heading_rad=-math.pi / 2, cruise_speed_kmh=45.0)
        adapter = build_adapter(get_spec("车辆变道"), ctx)
        path = adapter.path
        self.assertAlmostEqual(path.point_at(0.0)[2], -math.pi / 2, delta=0.001)
        self.assertAlmostEqual(path.point_at(path.length_m)[2], -math.pi / 2, delta=0.001)
        self.assertGreater(path.curvature_ahead(0.0, path.length_m), 0.01)
        x, y, heading = path.point_at(15.0)
        command = adapter.update(_state(x, y, heading, 11.0), 1.0, 1 / 30)
        self.assertLess(command.target_speed_mps, 42.0 / 3.6)
        self.assertGreater(command.brake, 0.0)


class IntersectionStopTest(unittest.TestCase):
    TASKS = ("十字路口通行", "无保护左转", "有行人右转")

    def _adapter(self, name, *, mapped_stop_line=True, stop_line_x=25.0):
        points = (_point(stop_line_x, -3.0), _point(stop_line_x, 3.0)) if mapped_stop_line else ()
        road = SimpleNamespace(id="R1", stop_line=points, lanes=())
        signal = SimpleNamespace(name="RED")
        light = SimpleNamespace(
            id="L1", road_id="R1", position=_point(stop_line_x, 1.0),
            straight_state=signal, left_state=signal, right_state=signal,
        )
        ego = SimpleNamespace(id=1, gear="DRIVE")
        message = SimpleNamespace(
            main_vehicle=ego, obstacles=(),
            traffic_light_groups=(SimpleNamespace(traffic_lights=(light,)),),
        )
        ctx = _context(name, end=(80.0, 0.0))
        ctx.static_data.roads = (road,)
        ctx.message = message
        ctx.extra["cruise_speed_kmh"] = 18.0
        return build_adapter(get_spec(name), ctx), message, signal

    def test_stop_line_crosses_path_between_points_and_parks_on_red(self) -> None:
        for name in self.TASKS:
            with self.subTest(name=name):
                adapter, message, signal = self._adapter(name)
                self.assertAlmostEqual(adapter.controller.stop_line_station, 25.0)
                stopped = _state(x=21.1)
                signal.name = "GREEN"
                adapter.update(_state(x=21.0, speed=1.0), 4.95, 0.05, message)
                signal.name = "RED"
                first_brake = adapter.update(_state(x=21.1, speed=1.0), 5.0, 0.05, message)
                self.assertEqual((first_brake.gear, first_brake.throttle), ("D", 0.0))
                self.assertGreater(first_brake.brake, 0.0)
                settling = adapter.update(stopped, 5.05, 0.05, message)
                self.assertEqual(settling.gear, "D")
                self.assertLessEqual(settling.brake, 0.10)
                pending = adapter.update(stopped, 5.20, 0.05, message)
                self.assertEqual(pending.gear, "P")
                self.assertGreater(pending.brake, 0.0)
                message.main_vehicle.gear = "PARKING"
                parked = adapter.update(_state(x=21.1, speed=0.25), 5.25, 0.05, message)
                self.assertEqual((parked.gear, parked.brake), ("P", 0.0))

                signal.name = "GREEN"
                release = adapter.update(stopped, 5.30, 0.05, message)
                self.assertEqual((release.gear, release.throttle), ("D", 0.0))
                message.main_vehicle.gear = "NEUTRAL"
                self.assertEqual(adapter.update(stopped, 5.35, 0.05, message).throttle, 0.0)
                message.main_vehicle.gear = "DRIVE"
                for i in range(7):
                    resumed = adapter.update(stopped, 5.40 + i * 0.05, 0.05, message)
                self.assertGreater(resumed.throttle, 0.0)

    def test_missing_road_stop_line_uses_signal_location(self) -> None:
        adapter, message, _ = self._adapter("十字路口通行", mapped_stop_line=False)
        command = adapter.update(_state(x=21.1), 5.0, 0.05, message)
        self.assertEqual(command.target_speed_mps, 0.0)
        self.assertGreater(command.brake, 0.0)

    def test_turn_exit_requires_sustained_speed_plateau_before_shift(self) -> None:
        for name in ("无保护左转", "有行人右转"):
            with self.subTest(name=name):
                adapter, _, _ = self._adapter(name)
                breaker = adapter.speed_breaker
                dt = 1 / 30
                # 实跑出弯连续加速，中间两帧松油和掉速。
                samples = [(v / 3.6, 0.024) for v in (16.6, 16.8, 17.1)]
                samples.extend([(17.3 / 3.6, 0.0), (17.5 / 3.6, 0.0), (17.5 / 3.6, 0.021)])
                for i, (speed, throttle) in enumerate(samples):
                    self.assertIsNone(breaker.apply(target_speed_mps=6.0, speed=speed,
                        elapsed_s=i * dt, step_s=dt, throttle=throttle, brake=0.0, in_drive=True))
                for i in range(15):
                    breaker.apply(target_speed_mps=6.0, speed=4.78, elapsed_s=(len(samples)+i)*dt,
                                  step_s=dt, throttle=0.025, brake=0.0, in_drive=True)
                self.assertEqual(breaker.pulse_count, 1)

    def test_signal_turn_pedal_rises_continuously_during_rolling_acceleration(self) -> None:
        # 左转实跑有两帧松油，随后单帧补到 0.041。两项任务都要跨过该车速段。
        for name in ("无保护左转", "有行人右转"):
            with self.subTest(name=name):
                tracker = self._adapter(name)[0].controller.tracker
                speeds = (14.0, 14.0, 14.1, 14.6, 15.0, 15.0, 14.8, 14.8,
                          14.9, 15.5, 16.0, 16.0, 15.9, 15.8, 15.7)
                tracker.resync(0.0, speeds[0] / 3.6)
                previous = peak = 0.0
                for i, kmh in enumerate(speeds):
                    throttle, _ = tracker.update((15.2 + 0.12 * i) / 3.6, kmh / 3.6, 1 / 30)
                    self.assertLessEqual(throttle - previous, 0.016 / 30 + 1e-9)
                    previous, peak = throttle, max(peak, throttle)
                self.assertGreater(peak, 0.0)

    def test_signal_turn_fits_wide_opening_in_both_directions(self) -> None:
        from aic_algo.core.lane_reference import prepare_road_reference
        from aic_algo.core.curve_planning import signed_path_curvature

        for sign in (-1, 1):
            with self.subTest(sign=sign):
                def lane(points, dx, dy):
                    return SimpleNamespace(path_points=points, left_border=SimpleNamespace(
                        path_points=[(x+dx, y+dy) for x,y in points]), right_border=SimpleNamespace(
                        path_points=[(x-dx, y-dy) for x,y in points]))

                arc = []
                for i in range(25):
                    angle = i * math.pi / 48
                    x = 22 * (1 - math.cos(angle)) + (0.55 if i == 16 else 0.0)
                    arc.append((sign * x, 20 + 22 * math.sin(angle)))
                start, end = (0, 0), (sign * 42, 42)
                raw = PolylinePath([start, *arc, end])
                roads = [SimpleNamespace(lanes=(lane([start, arc[0]], 1.9, 0),
                                                lane([arc[-1], end], 0, 1.9)))]
                path = prepare_road_reference(raw, roads, 2.18, 4.81, signal_turn=True,
                                              check_local_curvature=True)
                self.assertIn("路口转弯连接", path.name)
                self.assertEqual((path.points[0], path.points[-1]), (start, end))
                self.assertLess(max(abs(signed_path_curvature(path, i * 0.5, 1.5))
                                    for i in range(int(path.length_m * 2))), 0.08)

    def test_emergency_brakes_immediately_even_during_acceleration(self) -> None:
        for name in self.TASKS:
            with self.subTest(name=name):
                adapter, message, signal = self._adapter(name)
                signal.name = "GREEN"
                moving = _state(x=40.0, speed=3.0)
                adapter.update(moving, 5.0, 0.05, message)
                obstacle = adapter.module.ObservedVehicle(
                    id=7, x=43.0, y=0.0, yaw_rad=0.0, vx_mps=0.0, vy_mps=0.0,
                    length_m=0.5, width_m=0.5,
                    **({"kind": "pedestrian"} if name == "有行人右转" else {}),
                )
                with mock.patch("aic_algo.core.adapters._obstacles", return_value=(obstacle,)):
                    command = adapter.update(moving, 5.05, 0.05, message)
                self.assertEqual((command.target_speed_mps, command.throttle), (0.0, 0.0))
                self.assertGreater(command.brake, 0.0)

    def test_crossroad_uses_stop_line_owner_even_with_closer_cross_traffic_green(self) -> None:
        # 长元素起点与停止线属于不同道路，横向绿灯比本向红灯近 20 m 以上。
        ctx = _context("十字路口通行", end=(284., 0.))
        start = SimpleNamespace(id="start", lanes=[SimpleNamespace(
            path_points=[_point(0., 0.), _point(90., 0.)])])
        incoming = SimpleNamespace(id="in", lanes=[], stop_line=[_point(211., -4.), _point(211., 4.)])
        opposite = SimpleNamespace(id="opposite", lanes=[], stop_line=[_point(200., 3.), _point(200., 7.)])
        ctx.static_data.roads = (start, opposite, incoming)
        own = SimpleNamespace(id="ours", road_id="in", position=_point(236., 2.),
                              straight_state="RED", straight_remaining_time=5.)
        other = SimpleNamespace(id="side", road_id="side", position=_point(212., 3.),
                                straight_state="GREEN")
        group = SimpleNamespace(traffic_lights=[other, own])
        msg = SimpleNamespace(main_vehicle=SimpleNamespace(gear="DRIVE", id=1), obstacles=(),
                              traffic_light_groups=[group])
        ctx.message = msg
        adapter = build_adapter(get_spec(ctx.element.name), ctx)
        cmd = adapter.update(_state(206.5, speed=1.), 0., 1/30, msg)
        self.assertAlmostEqual(adapter.controller.stop_line_station, 211.)
        self.assertEqual(adapter.controller.signal.light_id, "ours")
        self.assertEqual(adapter.controller.signal.state, "red")
        self.assertGreater(cmd.brake, 0.)
        self.assertEqual(cmd.throttle, 0.)
        group.traffic_lights = [other]
        cmd = adapter.update(_state(206.53, speed=0.9), 1/30, 1/30, msg)
        self.assertEqual(adapter.controller.signal.state, "unknown")
        self.assertTrue(adapter.controller.red_stop)
        self.assertEqual(cmd.throttle, 0.)
        own.straight_state, other.straight_state = "GREEN", "RED"
        group.traffic_lights = [other, own]
        cmd = adapter.update(_state(206.56, speed=0.8), 2/30, 1/30, msg)
        self.assertFalse(adapter.controller.red_stop)
        self.assertEqual(cmd.brake, 0.)

    def test_crossroad_accepts_only_aligned_successor_before_incoming_light_is_seen(self) -> None:
        from aic_algo.tasks.crossroad import scene
        adapter, msg, _ = self._adapter("十字路口通行")
        incoming = SimpleNamespace(id="R1", successor_ids=["out", "side"])
        def road(rid, end):
            lane = SimpleNamespace(path_points=[_point(60., 0.), end])
            return SimpleNamespace(id=rid, lanes=[lane])
        roads = [incoming, road("side", _point(60., 10.)), road("out", _point(70., 0.))]
        adapter._exit_road = scene._exit_road(roads, adapter.path, 25., "R1")
        self.assertEqual(adapter._exit_road, "out")
        group = msg.traffic_light_groups[0]
        own = group.traffic_lights[0]
        out = SimpleNamespace(id="far", road_id="out", position=_point(60., 1.), straight_state="GREEN")
        group.traffic_lights = (out,)
        adapter.update(_state(20.4, speed=1.), 0., 1/30, msg)
        self.assertEqual(adapter.controller.signal.light_id, "far")
        group.traffic_lights = (own, out)
        adapter.update(_state(20.43, speed=1.), 1/30, 1/30, msg)
        self.assertTrue(adapter.controller.red_stop)
        group.traffic_lights = (out,)
        adapter.update(_state(20.46, speed=0.9), 2/30, 1/30, msg)
        self.assertTrue(adapter.controller.red_stop)

    def test_crossroad_conflicting_or_missing_lights_do_not_extend_green(self) -> None:
        adapter, msg, signal = self._adapter("十字路口通行")
        group = msg.traffic_light_groups[0]
        signal.name = "GREEN"
        adapter.update(_state(20.4, speed=1.), 0., 1/30, msg)
        group.traffic_lights += (SimpleNamespace(id="other", road_id="R1", position=_point(25., 2.),
                                                 straight_state="RED"),)
        cmd = adapter.update(_state(20.43, speed=1.), 1/30, 1/30, msg)
        self.assertEqual(adapter.controller.signal.state, "unknown")
        self.assertEqual(cmd.target_speed_mps, 0.)
        self.assertGreater(cmd.brake, 0.)
        group.traffic_lights = ()
        cmd = adapter.update(_state(20.46, speed=0.9), 2/30, 1/30, msg)
        self.assertEqual(cmd.throttle, 0.)
        self.assertTrue(adapter.controller.red_stop)

    def test_crossroad_logs_green_crossing_and_clears_on_later_red(self) -> None:
        adapter, msg, signal = self._adapter("十字路口通行")
        signal.name = "GREEN"
        adapter.update(_state(22.55, speed=3.), 0., 1/30, msg)
        with self.assertLogs(adapter.module.__name__, level="INFO") as events:
            adapter.update(_state(22.65, speed=3.), 1/30, 1/30, msg)
        self.assertIn("车头过线", events.output[-1])
        self.assertIn("灯号 L1 灯色 green", events.output[-1])
        signal.name = "RED"
        cmd = adapter.update(_state(22.75, speed=3.), 2/30, 1/30, msg)
        self.assertFalse(adapter.controller.red_stop)
        self.assertFalse(adapter.controller.red_violation)
        self.assertGreater(cmd.target_speed_mps, 0.)

    def test_crossroad_restarts_after_rolling_pedal_stalls_with_rounded_echo(self) -> None:
        adapter, message, signal = self._adapter("十字路口通行")
        signal.name = "GREEN"
        tracker = adapter.controller.tracker
        tracker.standing_start = None
        tracker.resync(0.0054, 0.0)
        message.main_vehicle.throttle = 0.005
        for frame in range(100):
            cmd = adapter.update(_state(21.0), frame / 30, 1 / 30, message)
            self.assertLessEqual(cmd.throttle, 0.007)
            self.assertEqual(cmd.brake, 0.0)
            message.main_vehicle.throttle = round(cmd.throttle, 3)
            if cmd.throttle >= 0.0068:
                break
        self.assertGreaterEqual(cmd.throttle, 0.0068)

    def test_crossroad_late_green_releases_brake_while_still_moving(self) -> None:
        adapter, message, signal = self._adapter("十字路口通行")
        ego = message.main_vehicle
        ego.brake = 0.012
        adapter.update(_state(x=20.48, speed=1.21), 0.0, 1 / 30, message)
        signal.name = "UNKNOWN"
        waiting = adapter.update(_state(x=20.52, speed=1.20), 1 / 30, 1 / 30, message)
        self.assertTrue(adapter.controller.red_stop)
        self.assertEqual(waiting.throttle, 0.0)
        signal.name = "GREEN"
        release = adapter.update(_state(x=20.56, speed=1.19), 2 / 30, 1 / 30, message)
        self.assertEqual((release.throttle, release.brake, release.gear), (0., 0., "D"))
        self.assertGreater(release.target_speed_mps, 1.19)
        ego.brake = 0.0
        rolling = adapter.update(_state(x=20.60, speed=1.15), 3 / 30, 1 / 30, message)
        self.assertGreater(rolling.throttle, 0.0)
        self.assertEqual(rolling.brake, 0.)
        # 惯性仍可能使车辆停住，此时接回静止起步。
        for i in range(4, 18):
            cmd = adapter.update(_state(x=20.92), i / 30, 1 / 30, message)
            self.assertLessEqual(cmd.brake, 0.10)
        self.assertGreater(cmd.throttle, 0.0)

    def test_crossroad_speed_profile_and_delayed_stop_from_55(self) -> None:
        from aic_algo.core.adapters import _road_curve_settings
        from aic_algo.tasks.crossroad.controller import CrossroadSettings, CrossroadController, SignalState
        settings = _road_curve_settings(get_spec("十字路口通行"), CrossroadSettings(), 55., 3.5)
        path = PolylinePath([(0., 0.), (240., 0.)])
        for color in ("red", "green"):
            driver = CrossroadController(path, settings, 152.405)
            cmd = driver.update(_state(x=120., speed=9.0), 0., 1/30, signal=SignalState(color))
            self.assertGreater(cmd.target_speed_mps * 3.6, 30.)
            self.assertLess(cmd.target_speed_mps * 3.6, 40.)
        for delay in (2, 5, 6):
            driver = CrossroadController(path, settings, 152.405)
            pedals = deque([(0., 0.)] * delay)
            x, speed, accel = 78., 55 / 3.6, 0.
            for frame in range(400):
                gas, brake = pedals.popleft()
                cmd = driver.update(_state(x, speed=speed), frame / 30, 1 / 30,
                                    signal=SignalState("red"), brake_echo=brake,
                                    throttle_echo=gas, gear_echo="D")
                if cmd.park:
                    break
                pedals.append((cmd.throttle, cmd.brake))
                accel += (475 * gas - 36 * brake - 0.20 - accel) / (30 * 0.095)
                speed = max(0., speed + accel / 30)
                x += speed / 30
                self.assertLess(abs(accel), 5.)
            self.assertTrue(cmd.park)
            self.assertTrue(0. < 150. - x < 3.)

    def test_crossroad_stalled_green_retries_once_with_confirmed_pedals(self) -> None:
        for acknowledge in (True, False):
            adapter, message, signal = self._adapter("十字路口通行")
            signal.name = "GREEN"
            ego = message.main_vehicle
            ego.brake = ego.throttle = 0.
            changes, last_gear, restarted = [], "D", False
            for frame in range(300):
                cmd = adapter.update(_state(x=20.44), frame / 30, 1 / 30, message)
                self.assertLessEqual(cmd.throttle, 0.007)
                self.assertLessEqual(cmd.brake, 0.1)
                if cmd.gear != last_gear:
                    self.assertEqual((cmd.throttle, ego.throttle), (0., 0.))
                    changes.append(cmd.gear)
                    last_gear = cmd.gear
                if ego.gear == "PARKING":
                    self.assertEqual((cmd.throttle, cmd.brake), (0., 0.))
                if len(changes) == 2 and cmd.throttle > 0.:
                    self.assertEqual(ego.gear, "DRIVE")
                    restarted = True
                ego.gear = "PARKING" if acknowledge and cmd.gear == "P" else "DRIVE"
                ego.throttle = round(cmd.throttle, 3)
                ego.brake = 1. if ego.gear == "PARKING" else cmd.brake
            self.assertEqual(changes, ["P", "D"])
            self.assertTrue(restarted)

    def test_crossroad_green_retry_needs_echo_and_yields_to_red(self) -> None:
        adapter, message, signal = self._adapter("十字路口通行")
        signal.name = "GREEN"
        ego = message.main_vehicle
        ego.brake = 0.
        for frame in range(180):
            cmd = adapter.update(_state(20.44), frame / 30, 1 / 30, message)
            self.assertEqual(cmd.gear, "D")
        ego.throttle = 0.007
        for frame in range(180, 210):
            cmd = adapter.update(_state(20.44), frame / 30, 1 / 30, message)
            if cmd.phase == "起步重试收油":
                break
        self.assertEqual(cmd.phase, "起步重试收油")
        signal.name = "RED"
        cmd = adapter.update(_state(20.44), (frame + 1) / 30, 1 / 30, message)
        self.assertEqual((cmd.throttle, cmd.target_speed_mps), (0., 0.))
        self.assertGreater(cmd.brake, 0.)

    def test_crossroad_arrival_includes_actual_approach_speed(self) -> None:
        adapter, _, _ = self._adapter("十字路口通行")
        driver = adapter.controller
        # 横穿车辆在 1.5 秒后到达路口，按固定 12 km/h 预测会错过冲突。
        crossing = adapter.module.ObservedVehicle(711, 25., 12., -math.pi / 2, 0., -8., 4., 1.8)
        self.assertIsNone(driver._predict_conflict(14., 3., (crossing,)))
        self.assertIsNotNone(driver._predict_conflict(14., 8., (crossing,)))

    def test_crossroad_at_speed_damps_steering_with_delayed_echo(self) -> None:
        ctx = _context("十字路口通行", end=(284.0, 0.0))
        ctx.extra["cruise_speed_kmh"] = 55.0
        ctl = build_adapter(get_spec(ctx.element.name), ctx).controller
        x, y, yaw = -1.64, -0.01, math.radians(-1.1)
        dt, speed = 1 / 30, 10.75
        pending = deque([0.083] * 4)
        for frame in range(150):
            angle = pending.popleft()
            cmd = ctl.update(_state(x, y, yaw, speed), frame * dt, dt, steering_echo=angle)
            pending.append(cmd.steering)
            yaw -= speed * dt * math.tan(0.7 * angle) / (2.7 * (1 + 0.0135 * speed**2))
            x += speed * dt * math.cos(yaw)
            y += speed * dt * math.sin(yaw)
            self.assertLess(abs(y), 0.25)
            self.assertLess(abs(cmd.steering), 0.2)
        self.assertLess(abs(y), 0.02)

    def test_crossroad_red_approach_and_restart_with_delayed_pedals(self) -> None:
        adapter, message, signal = self._adapter("十字路口通行", stop_line_x=41.0)
        dt, x, speed, accel = 1 / 30, 0.0, 17.2 / 3.6, 0.0
        pedals = deque([(0.0, 0.0)] * 5)
        release_frame = None
        worst_accel = 0.0
        for frame in range(20 * 30):
            if frame == release_frame:
                signal.name = "GREEN"
            if release_frame is not None and frame == release_frame + 2:
                message.main_vehicle.gear = "DRIVE"
            gas_echo, message.main_vehicle.brake = pedals.popleft()
            command = adapter.update(_state(x, speed=speed), frame * dt, dt, message)
            pedals.append((command.throttle, command.brake))
            if speed <= 0.10:
                self.assertLessEqual(command.brake, 0.10)
            if command.gear == "P":
                if release_frame is None:
                    self.assertTrue(0.0 < 41.0 - x - 4.81 / 2 < 3.0)
                    release_frame = frame + 30
                message.main_vehicle.gear = "PARKING"
                speed = accel = 0.0
                continue

            # 30 Hz 的简化车辆模型，包含踏板延迟、静摩擦和制动建立时间。
            desired_accel = 475.0 * gas_echo - 36.0 * message.main_vehicle.brake - 0.20
            if speed < 0.01 and gas_echo < 0.007:
                accel = 0.0
            else:
                accel += (desired_accel - accel) * dt / 0.095
            new_speed = max(0.0, speed + accel * dt)
            worst_accel = max(worst_accel, abs(new_speed - speed) / dt)
            speed = new_speed
            x += speed * dt
            if release_frame is not None and frame > release_frame and speed >= 2.0:
                break
        self.assertIsNotNone(release_frame)
        self.assertGreaterEqual(speed, 2.0)
        self.assertLess(worst_accel, 5.0)

    def test_intersections_handoff_when_first_motion_settles_at_a_crawl(self) -> None:
        # 实跑十字路口首动后一度维持约 0.2 m/s，放行时应转入滚动速度环。
        for name in ("丁字路口通行", *self.TASKS):
            with self.subTest(name=name):
                adapter, message, signal = self._adapter(name, stop_line_x=45.0)
                signal.name = "GREEN"
                dt, station = 1 / 30, 0.0
                echo = deque([0.0] * 3)
                commands = []
                for frame in range(70):
                    speed = min(0.2, max(0.0, (frame - 10) * dt))
                    station += speed * dt
                    message.main_vehicle.throttle = echo.popleft()
                    cmd = adapter.update(_state(station, speed=speed), frame * dt, dt, message)
                    echo.append(cmd.throttle)
                    commands.append(cmd)
                handoff = next(i for i, cmd in enumerate(commands) if cmd.phase == "交接低速控制")
                self.assertGreaterEqual((handoff - 10) * dt, 0.30)
                self.assertLess(handoff * dt, 1.2)
                self.assertGreater(commands[-1].throttle, commands[handoff].throttle)
                self.assertTrue(all(cmd.brake == 0.0 for cmd in commands))

    def test_crossroad_keeps_driving_on_handoff_before_red_braking_zone(self) -> None:
        adapter, message, _ = self._adapter("十字路口通行", stop_line_x=60.0)
        message.main_vehicle.throttle = 0.030
        message.main_vehicle.brake = 0.0
        command = adapter.update(_state(0.0, speed=4.4 / 3.6), 0.0, 1 / 30, message)
        self.assertEqual(command.phase, "巡航")
        self.assertAlmostEqual(command.target_speed_mps, 18.0 / 3.6)
        self.assertEqual(command.brake, 0.0)
        self.assertAlmostEqual(command.throttle, 0.025)

    def test_crossroad_preserves_emergency_reason_near_end_and_waits_for_brake_echo(self) -> None:
        adapter, message, signal = self._adapter("十字路口通行")
        signal.name = "GREEN"
        moving = _state(x=70.0, speed=4.7)
        adapter.update(moving, 0.0, 0.05, message)
        lead = adapter.module.ObservedVehicle(711, 79.2, 0.0, 0.0, 0.0, 0.0, 4.0, 1.8)
        with mock.patch("aic_algo.core.adapters._obstacles", return_value=(lead,)):
            with self.assertLogs(adapter.module.__name__, level="INFO") as log:
                braking = adapter.update(moving, 0.05, 0.05, message)
            self.assertIn("#711", log.output[0])
        self.assertEqual((braking.phase, braking.target_speed_mps, braking.throttle),
                         ("车距不足，制动", 0.0, 0.0))
        self.assertGreater(braking.brake, 0.0)
        slower = _state(x=72.0, speed=1.2)
        message.main_vehicle.brake = 0.08
        for i in range(2, 12):
            recovering = adapter.update(slower, i * 0.05, 0.05, message)
            self.assertGreaterEqual(recovering.target_speed_mps, slower.speed_mps)
            self.assertEqual(recovering.throttle, 0.0)
        message.main_vehicle.brake = 0.0
        resumed = adapter.update(slower, 0.60, 0.05, message)
        self.assertGreater(resumed.throttle, 0.0)
        self.assertLessEqual(
            resumed.throttle,
            adapter.module.PedalTracker._PEDAL_SLEW_PER_S * 0.05 + 1e-9,
        )

    def test_crossroad_checks_obstacle_motion_before_emergency_braking_near_exit(self) -> None:
        start, end = (1516.0, 3.90), (1800.0, 3.90)
        ctx = _context("十字路口通行", start, end)
        ctx.static_data.sub_scenes = (object(),) * 8
        ctx.extra["cruise_speed_kmh"] = 18.0
        adapter = build_adapter(get_spec(ctx.element.name), ctx)
        # 14:58:25 实跑日志只提供两车位置。用相邻方向直行和驶入本车道两种运动验证。
        ego = _state(1790.24, 3.90, speed=17.2 / 3.6)
        neighbour = adapter.module.ObservedVehicle(-656674, 1792.52, 0.07, 0.0, 0.0, 0.0, 4.80, 1.85)
        with mock.patch("aic_algo.core.adapters._obstacles", return_value=(neighbour,)) as observe:
            command = adapter.update(ego, 62.98, 1 / 30)
            self.assertEqual((command.phase, command.brake), ("接近终点", 0.0))
            observe.return_value = (replace(neighbour, yaw_rad=math.pi, vx_mps=-6.0),)
            passing = adapter.update(ego, 63.02, 1 / 30)
            self.assertEqual((passing.phase, passing.brake), ("接近终点", 0.0))

            # 横穿车辆在短时内进入行驶走廊，应收油并立即开始制动。
            observe.return_value = (replace(neighbour, yaw_rad=math.pi / 2, vy_mps=5.0),)
            with self.assertLogs(adapter.module.__name__, level="INFO") as log:
                braking = adapter.update(ego, 63.05, 1 / 30)
            self.assertIn("近距离车身冲突", log.output[0])
            self.assertEqual((braking.phase, braking.throttle, braking.target_speed_mps), ("紧急制动", 0.0, 0.0))
            self.assertGreater(braking.brake, 0.0)

    def test_pedestrian_dropout_retains_stop_until_clear_dwell(self) -> None:
        adapter, message, signal = self._adapter("有行人右转")
        signal.name = "GREEN"
        stopped = _state(x=40.0)
        pedestrian = adapter.module.ObservedVehicle(
            id=7, x=44.9, y=0.0, yaw_rad=0.0, vx_mps=0.0, vy_mps=0.0,
            length_m=0.5, width_m=0.5, kind="pedestrian",
        )
        with mock.patch("aic_algo.core.adapters._obstacles", return_value=(pedestrian,)):
            for i in range(4):
                command = adapter.update(stopped, 5.0 + 0.05 * i, 0.05, message)
        self.assertEqual(command.gear, "P")
        message.main_vehicle.gear = "PARKING"
        for i in range(1, 10):
            command = adapter.update(stopped, 5.15 + 0.05 * i, 0.05, message)
            self.assertEqual((command.gear, command.target_speed_mps, command.throttle, command.brake),
                             ("P", 0.0, 0.0, 0.0))
        for i in (10, 11):
            command = adapter.update(stopped, 5.15 + 0.05 * i, 0.05, message)
        self.assertEqual((command.gear, command.throttle), ("D", 0.0))

    def test_overrun_keeps_moving_brake_then_parks(self) -> None:
        for name in self.TASKS:
            with self.subTest(name=name):
                adapter, message, signal = self._adapter(name)
                signal.name = "GREEN"
                moving = adapter.update(_state(x=83.0, speed=1.0), 20.0, 0.20, message)
                self.assertEqual((moving.gear, moving.phase), ("D", "已越过终点"))
                self.assertGreater(moving.brake, 0.0)
                stopped = _state(x=83.1)
                first = adapter.update(stopped, 20.05, 0.05, message)
                self.assertLessEqual(first.brake, 0.10)
                self.assertEqual(adapter.update(stopped, 20.20, 0.05, message).gear, "P")
                message.main_vehicle.gear = "PARKING"
                parked = adapter.update(stopped, 20.25, 0.05, message)
                self.assertEqual((parked.gear, parked.brake), ("P", 0.0))


class GreenLightTest(unittest.TestCase):
    """25 绿灯禁行：绿灯剩余时间只计算到停止线，不再按整个路口估计。"""

    def _controller(self):
        module = load_module(get_spec("绿灯禁行"), "controller")
        path = PolylinePath([(0.0, 0.0), (100.0, 0.0)])
        return module, module.IntersectionController(
            path, 28.0, 68.0, module.Settings()
        )

    def test_green_exit_pulse_only_after_rear_clears_with_falling_ceiling(self):
        spec = get_spec("绿灯禁行")
        ctx = _context("绿灯禁行", end=(300.0, 0.0))
        ctx.extra["cruise_speed_kmh"] = 55.0
        junction = SimpleNamespace(stop_line=30., exit_line=70., stop_source="地图",
                                   exit_source="地图", road_id="", exit_road_id="")
        with mock.patch.object(load_module(spec, "scene"), "_junction_for", return_value=junction):
            adapter = build_adapter(spec, ctx)
        for i in range(100):
            adapter.controller.drive.speed_ceiling_mps = 12.0 - i * 0.02
            message = _message("绿灯禁行", i * 0.05)
            message.obstacles = message.traffic_light_groups = ()
            state = _state(65.0 + i * 4.77 * 0.05, speed=4.77)
            cmd = adapter.update(state, i * 0.05, 0.05, message)
            if state.x - state.length_m / 2 < junction.exit_line:
                self.assertLess(cmd.throttle, 0.5)
        self.assertEqual(adapter.speed_breaker.pulse_count, 1)

    def test_green_time_is_measured_to_the_stop_line(self) -> None:
        module, controller = self._controller()
        car = module.Car(24.1, 0.0, 0.0, 0.0, 4.8, 1.95)
        for index in range(8):
            command = controller.update(
                car, (), module.Signal("green", 1.0, "0"), index * 0.1, 0.1
            )
        self.assertEqual(command.phase, "绿灯剩余时间不足")
        self.assertLess(command.signal_crossing_time_s, 4.0)
        command = controller.update(
            car, (), module.Signal("green", 4.0, "0"), 0.8, 0.1
        )
        self.assertGreater(command.target_mps, 0.0)

    def test_far_approach_still_requires_more_green_time(self) -> None:
        module, controller = self._controller()
        car = module.Car(0.0, 0.0, 0.0, 0.0, 4.8, 1.95)
        command = controller.update(
            car, (), module.Signal("green", 3.0, "0"), 0.0, 0.1
        )
        self.assertGreater(command.signal_crossing_time_s, 3.0)
        self.assertEqual(command.phase, "绿灯剩余时间不足")

    def test_platform_park_gear_is_mapped_for_release(self) -> None:
        from aic_algo.core.adapters import _green_gear
        module = load_module(get_spec("绿灯禁行"), "controller")
        cases = (("PARKING", module.Gear.PARK), ("P", module.Gear.PARK),
                 ("DRIVE", module.Gear.DRIVE), ("D", module.Gear.DRIVE),
                 ("NEUTRAL", module.Gear.OTHER))
        for raw, expected in cases:
            with self.subTest(raw=raw):
                message = SimpleNamespace(
                    main_vehicle=SimpleNamespace(gear=SimpleNamespace(name=raw))
                )
                self.assertIs(_green_gear(module, message), expected)

    def test_park_gear_releases_after_green(self) -> None:
        # 平台回显 P 挡时，绿灯放行必须切回 D 并起步，不能一直保持制动。
        module, controller = self._controller()
        gear, brake = module.Gear.PARK, 0.05
        command = None
        for index in range(80):
            car = module.Car(24.1, 0.0, 0.0, 0.0, 4.8, 1.95, gear, brake)
            command = controller.update(
                car, (), module.Signal("green", 10.0, "0"), index * 0.05, 0.05
            )
            gear, brake = command.gear, command.brake
            if command.throttle > 0.0:
                break
        self.assertIsNotNone(command)
        self.assertGreater(command.throttle, 0.0)
        self.assertGreater(command.target_mps, 0.0)


class HillParkingAdapterTest(unittest.TestCase):
    def test_fast_hill_entry_with_pedal_delay(self):
        # 两档油门响应是假设值，用来检查控制余量，不是平台评分结果。
        dt = 1 / 30
        # 20:01 实跑在 5 m/s 以下仍持续掉速，覆盖跨过该速度后驱动力不恢复的情况。
        for high_gain, low_gain in ((10., 160.), (160., 160.), (10., 10.)):
            for grade in (-.1788, .1788):
                with self.subTest(high_gain=high_gain, low_gain=low_gain, grade=grade):
                    adapter = self._hill(end_x=273.22, end_z=30.22 * grade, cruise_speed_kmh=55.)
                    pending = deque([(0., 0.)] * 5)
                    x, speed = 0., 28 / 3.6
                    peak = 0.
                    assisted = False
                    for i in range(1400):
                        state = replace(_state(x, speed=abs(speed)), signed_speed_mps=speed,
                                        z=max(0., x-243.) * grade)
                        cmd = adapter.update(state, i*dt, dt)
                        assisted |= adapter.controller.climb_assist
                        if 273.22 - x > .8:
                            self.assertGreater(speed, .1)
                            self.assertNotEqual(cmd.phase, "起步")
                        if cmd.gear == "P":
                            break
                        pending.append((cmd.throttle, cmd.brake))
                        throttle, brake = pending.popleft()
                        gravity = 9.81 * math.sin(math.atan(grade)) if x >= 243. else 0.
                        gain = high_gain if speed > 5. else low_gain
                        drag = .15 + (.008 if high_gain == 10. else .065) * abs(speed)
                        v = speed + (gain * throttle - gravity) * dt
                        new_speed = math.copysign(max(0., abs(v) - (45 * brake + drag) * dt), v)
                        peak = max(peak, abs(new_speed - speed) / dt)
                        speed = new_speed
                        x += speed * dt
                    self.assertEqual(cmd.gear, "P")
                    self.assertEqual(assisted, grade > 0 and low_gain == 10.)
                    self.assertLess(abs(273.22 - x), .2)
                    self.assertLess(peak, 5.)

    def test_hill_stops_rollback_before_target_and_restarts_on_slope(self):
        adapter = self._hill(end_x=273.22, end_z=5.45, cruise_speed_kmh=55.)
        def frame(t, x, speed):
            return adapter.update(replace(_state(x, speed=abs(speed)), signed_speed_mps=speed,
                                          z=(x - 243.) * .18), t, .05)

        frame(0., 255., 5.5)
        frame(.15, 255.75, 4.5)
        frame(.20, 255.8, .2)
        for i, v in enumerate((.2, -.2)):
            cmd = frame(.25 + i * .05, 255.79 - .01 * i, v)
            self.assertEqual((cmd.throttle, cmd.steering, cmd.gear), (0., 0., "D"))
            self.assertGreater(cmd.brake, .05)
            self.assertAlmostEqual(math.tan(adapter.controller.local_grade), .18)
        commands = [frame(.35 + i*.05, 255.78, 0.) for i in range(18)]
        self.assertLessEqual(max(c.brake for c in commands), .10)
        self.assertGreater(max(c.throttle for c in commands), .01)
        self.assertFalse(adapter.controller.park_latched)

    def test_hill_shared_shift_and_stop_zone(self):
        from aic_algo.core.speed_cap import SpeedCapRun
        run = SpeedCapRun()
        for distance, expected in [(35., 0), (100., 1), (100., 0)]:
            adapter = self._hill(end_x=distance, cruise_speed_kmh=55., speed_cap_run=run)
            for i in range(24):
                cmd = adapter.update(_state(i * 4.77 * 0.05, speed=4.77), i * 0.05, 0.05)
                self.assertNotEqual(cmd.phase, "起步")
            self.assertEqual(adapter.speed_breaker.pulse_count, expected)

    def _hill(self, start_z=0.0, end_z=2.0, end_x=15.0, **extra):
        element = Element(
            "上下坡驻车", (0.0, 0.0), (end_x, 0.0),
            ((0.0, 0.0), (end_x, 0.0)), start_z=start_z, end_z=end_z,
        )
        ctx = AdapterContext(
            element=element, static_data=SimpleNamespace(roads=(), sub_scenes=()),
            car=SimpleNamespace(length=4.81, width=2.18), route=element.route,
            extra={"heading_rad": 0.0, "ego_id": 1, **extra},
        )
        return build_adapter(get_spec("上下坡驻车"), ctx)

    def test_hill_adapter_builds_with_3d_endpoints(self) -> None:
        adapter = self._hill()
        self.assertIsInstance(adapter, HillParkingAdapter)
        command = adapter.update(
            VehicleState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.81, 2.18), 0.0, 0.05
        )
        self.assertEqual(command.gear, "D")
        self.assertTrue(math.isfinite(command.remaining_m))

    def test_hill_sheds_cruise_throttle_when_speed_exceeds_stop_profile(self) -> None:
        speed_cap = 17.1 / 3.6
        dt = 0.05
        ramp_s = 3.0
        final_frame = math.ceil((71.0 / speed_cap + 0.5 * ramp_s) / dt)
        # 复现车速在 17.1 km/h 平台上限持续徘徊，巡航目标仍为 30 km/h。
        for end_z in (7.15, -7.15):
            with self.subTest(end_z=end_z):
                adapter = self._hill(end_x=80.0, end_z=end_z, cruise_speed_kmh=30.0)
                self.assertEqual(adapter.cruise_speed_kmh, 30.0)
                for frame in range(final_frame + 1):
                    t = frame * dt
                    ramp_time = min(t, ramp_s)
                    speed = speed_cap * ramp_time / ramp_s
                    x = min(71.0, 0.5 * speed * ramp_time + speed_cap * max(0.0, t - ramp_s))
                    z = end_z * max(0.0, x - 55.0) / 25.0
                    state = VehicleState(x, 0.0, 0.0, speed, speed, z, 4.81, 2.18)
                    command = adapter.update(state, t, dt)

                self.assertGreater(command.remaining_m, 9.0)
                self.assertEqual((command.phase, command.gear), ("减速", "D"))
                self.assertLess(command.throttle, 0.003)
                if end_z < 0:
                    self.assertGreater(command.brake, 0.06)

    def test_hill_releases_commanded_brake_only_after_parking_echo(self) -> None:
        for end_z in (-4.0, 4.0):
            with self.subTest(end_z=end_z):
                adapter = self._hill(end_z=end_z)
                message = SimpleNamespace(main_vehicle=SimpleNamespace(gear=SimpleNamespace(name="DRIVE")))
                entry = VehicleState(14.2, 0.0, 0.0, 0.3, 0.3, 14.2 / 15.0 * end_z)
                finish_z = 14.94 / 15.0 * end_z
                initial = VehicleState(14.94, 0.0, 0.0, 0.04, 0.04, finish_z)
                stopped = VehicleState(14.94, 0.0, 0.0, 0.0, 0.0, finish_z)
                adapter.update(entry, 0.0, 0.05, message)
                before = adapter.update(initial, 0.05, 0.05, message)
                self.assertEqual(before.gear, "D")

                pending = adapter.update(stopped, 0.10, 0.05, message)
                self.assertEqual(pending.gear, "P")
                self.assertGreater(pending.brake, 0.0)
                no_echo = adapter.update(stopped, 0.15, 0.05)
                self.assertGreater(no_echo.brake, 0.0)

                message.main_vehicle.gear = SimpleNamespace(name="PARKING")
                message.main_vehicle.brake = 1.0
                for i in range(4, 107):
                    command = adapter.update(stopped, i * 0.05, 0.05, message)
                    self.assertEqual((command.gear, command.throttle, command.brake), ("P", 0.0, 0.0))
                self.assertTrue(adapter.controller.finished)

    def test_launch_does_not_use_element_average_grade_on_flat_start(self) -> None:
        # 80 m 水平距离、7.15 m 高差（整体 5.1°），但起步段是平路。
        # 旧实现直接用整体坡度做重力前馈，首帧油门 0.013，越过静摩擦时
        # 平台测到 7~8.7 m/s²；平路起步应先给约 0.0075。
        adapter = self._hill(start_z=0.0, end_z=7.15, end_x=80.0)
        command = adapter.controller.update(
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, z=0.0,
        )
        self.assertLess(command.throttle, 0.0085)
        self.assertEqual(command.brake, 0.0)

    def test_motion_cuts_throttle_after_breakaway(self) -> None:
        adapter = self._hill(start_z=0.0, end_z=0.0)
        controller = adapter.controller
        t = 0.0
        command = controller.update(t, 0.0, 0.0, 0.0, 0.0, 0.0, z=0.0)
        while t < 2.0:
            t += 0.1
            command = controller.update(t, 0.0, 0.0, 0.0, 0.0, 0.0, z=0.0)
        before = command.throttle
        # 平台速度回显首次超过 0.05 m/s：下一帧必须回退油门，不能在
        # 破静摩擦的速度阶跃上继续叠加。
        command = controller.update(t + 0.1, 0.01, 0.0, 0.0, 0.1, 0.1, z=0.0)
        # 破静摩擦后先把油门压到 25%，让平台的驱动力衰减下来。
        self.assertLessEqual(command.throttle, 0.3 * before)
        self.assertGreaterEqual(command.throttle, 0.0)
        self.assertEqual(command.brake, 0.0)
        # 0.30 s 后以 70% 的维持踏板建立驱动力。
        for i in range(2, 12):
            command = controller.update(
                t + 0.1 * i, 0.02 * i, 0.0, 0.0, 0.2, 0.2, z=0.0,
            )
        self.assertGreater(command.throttle, 0.6 * before)
        self.assertLessEqual(command.throttle, 0.8 * before)

    def test_final_approach_adds_low_speed_creep_effort(self) -> None:
        # 距终点 1 m、车速 0.8 m/s：平台低速蠕行阻力大，控制器需要额外
        # 维持力，否则会在距终点半米处停住再补油，产生破静摩擦尖峰。
        adapter = self._hill(start_z=0.0, end_z=0.0, end_x=10.0)
        controller = adapter.controller
        controller.moved = True
        controller.launch_for_s = 99.0
        command = controller.update(1.0, 9.0, 0.0, 0.0, 0.8, 0.8, z=0.0)
        self.assertGreater(command.throttle, 0.009)
        self.assertEqual(command.brake, 0.0)

    def test_launch_window_does_not_rearm_near_finish(self) -> None:
        # 起步窗口只开一次：终点前车速再降到 1.5 m/s 以下时，不能重新
        # 套用 70% 的起步油门上限，否则会在距终点半米处停住再补油。
        adapter = self._hill(start_z=0.0, end_z=0.0, end_x=10.0)
        controller = adapter.controller
        t = 0.0
        for _ in range(20):
            controller.update(t, 0.0, 0.0, 0.0, 0.0, 0.0, z=0.0)
            t += 0.1
        for speed in (0.1, 0.5, 1.0, 1.6, 2.0):
            t += 0.1
            controller.update(t, 0.2, 0.0, 0.0, speed, speed, z=0.0)
        self.assertTrue(controller.launch_done)
        t += 0.1
        command = controller.update(t, 9.0, 0.0, 0.0, 0.7, 0.7, z=0.0)
        self.assertGreater(command.throttle, 0.010)

    def test_near_stop_commits_and_never_reapplies_throttle(self) -> None:
        # 距终点 0.5 m 且几乎停住：直接制动驻车，不再补油微调。
        adapter = self._hill(start_z=0.0, end_z=0.0, end_x=10.0)
        controller = adapter.controller
        controller.moved = True
        controller.launch_for_s = 99.0
        controller.update(0.0, 9.5, 0.0, 0.0, 0.03, 0.03, z=0.0)
        command = controller.update(0.05, 9.5, 0.0, 0.0, 0.03, 0.03, z=0.0)
        self.assertTrue(controller.stopping)
        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)
        for i in range(2, 10):
            command = controller.update(
                0.05 * i, 9.5, 0.0, 0.0, 0.0, 0.0, z=0.0,
            )
            self.assertEqual(command.throttle, 0.0)
            self.assertGreater(command.brake, 0.0)

    def test_rollback_at_launch_enables_grade_feedforward(self) -> None:
        # 起步就后溜说明脚下在坡上，应立即启用车道的整体坡度先验，
        # 否则车辆会一直按平路给油、持续倒溜。
        adapter = self._hill(start_z=0.0, end_z=7.15, end_x=80.0)
        controller = adapter.controller
        controller.update(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, z=0.0)
        command = controller.update(0.1, -0.02, 0.0, 0.0, -0.05, 0.05, z=-0.002)
        self.assertGreater(controller.local_grade, math.radians(4.0))
        self.assertGreater(command.throttle, 0.012)


class ParkingAdapterTest(unittest.TestCase):
    """21–23 泊车适配器：用任务自己的 ObservedObject 模拟平台车位。"""

    def _build(self, name, yaw_rad, length, width, start_xy=None):
        spec = get_spec(name)
        slots = load_module(spec, "slots")
        scene = load_module(spec, "scene")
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
        with mock.patch.object(scene, "_objects", lambda message, ego_id: (slot,)):
            return build_adapter(spec, ctx)

    def test_perpendicular_parking_adapter_builds_and_drives(self) -> None:
        adapter = self._build("垂直车道泊车", math.pi / 2.0, 5.5, 3.0)
        self.assertIsInstance(adapter, ParkingAdapter)
        command = adapter.update(_state(), 0.0, 0.05)
        self.assertEqual(command.gear, "D")
        self.assertGreater(command.remaining_m, 20.0)
        self.assertIsNotNone(adapter.controller.staging)

    def test_perpendicular_parking_rolling_entry_limits_curve_brake(self) -> None:
        adapter = self._build("垂直车道泊车", math.pi / 2.0, 5.5, 3.0)
        speed, target, step = 14.8 / 3.6, 11.2 / 3.6, 1 / 30
        with mock.patch.object(adapter.module, "signed_path_curvature", return_value=1.8 / target**2):
            commands = [adapter.update(_state(speed=speed), frame * step, step)
                        for frame in range(6)]

        self.assertAlmostEqual(commands[0].target_speed_mps, target)
        self.assertEqual(commands[0].throttle, 0.0)
        self.assertLess(commands[0].brake, 0.02)
        self.assertLess(max(command.brake for command in commands), 0.09)
        self.assertEqual(adapter.controller.accel_filtered, 0.0)

    def test_perpendicular_parking_carries_throttle_then_recovers_from_a_stop(self) -> None:
        from aic_algo.core.adapters import road_pedal_tracker

        adapter = self._build("垂直车道泊车", math.pi / 2.0, 5.5, 3.0)
        tracker = road_pedal_tracker(adapter)
        self.assertIsNotNone(tracker)
        speed, step = 4.1, 1 / 30
        tracker.prepare_handoff(speed, 0.039)
        first = adapter.update(_state(speed=speed), 0.0, step)
        self.assertGreaterEqual(first.throttle, 0.02)
        self.assertEqual(first.brake, 0.0)

        stop_frame = 210
        for frame in range(1, stop_frame):
            speed = max(0.0, 4.1 * (1.0 - frame / stop_frame))
            adapter.update(_state(speed=speed), frame * step, step)
        stopped = [adapter.update(_state(speed=0.0), frame * step, step)
                   for frame in range(stop_frame, stop_frame + 60)]
        self.assertTrue(any(command.throttle == 0.0 for command in stopped[:20]))
        self.assertGreater(stopped[-1].throttle, tracker.START_THROTTLE)
        self.assertLessEqual(max(c.throttle for c in stopped[20:]), tracker.MAX_START_THROTTLE)
        self.assertTrue(all(command.gear == "D" and command.brake == 0.0
                            for command in stopped))

    def test_perpendicular_parking_launch_before_path_start(self) -> None:
        adapter = self._build("垂直车道泊车", math.pi / 2.0, 5.5, 3.0)
        controller = adapter.controller
        step = 1 / 30
        # 在路线起点外复现踏板回显延迟与首动，投影里程在整个起步期间保持为零。
        x, y = controller.path.points[0]
        yaw = controller.path.point_at(0.0)[2]

        def sample(frame, advance, speed, gear="D", brake=0.0, throttle=0.0):
            state = _state(x=x + (advance - 3) * math.cos(yaw),
                           y=y + (advance - 3) * math.sin(yaw), yaw=yaw, speed=speed)
            return controller.update(state, frame * step, step, gear_echo=gear,
                                     brake_echo=brake, throttle_echo=throttle)

        self.assertEqual(sample(0, 0, 0, gear="P").throttle, 0)
        self.assertEqual(sample(1, 0, 0, brake=0.04).throttle, 0)
        first = sample(2, 0, 0).throttle
        self.assertGreater(first, 0)
        for frame in range(3, 40):
            self.assertEqual(sample(frame, 0, 0).throttle, first)
        launched = sample(40, 0.004, 0.06, throttle=first)
        self.assertLess(launched.throttle, first)
        for frame in range(41, 70):
            cmd = sample(frame, 0.004 + (frame - 40) * step * 0.48, 0.48)
            self.assertLessEqual(cmd.throttle, controller.road_tracker.LOW_SPEED_THROTTLE_MAX)
            self.assertEqual(cmd.brake, 0)
        self.assertEqual(controller.last_station, 0.0)
        self.assertIsNone(controller.road_tracker.standing_start)

    def test_parking_approach_recovers_after_rolling_to_a_near_stop(self) -> None:
        from aic_algo.tasks.perpendicular_parking.drive import ApproachPedalTracker
        tracker = ApproachPedalTracker()
        dt = 1 / 30
        pedal, progress = 0.0, 0.0
        for frame in range(170):
            speed = max(0.002, 0.50 - frame * 0.01)
            progress += speed * dt
            pedal, brake = tracker.drive(1.2, _state(progress, speed=speed), frame * dt, dt,
                                         "D", 0.0, pedal)
            self.assertLessEqual(pedal, tracker.MAX_START_THROTTLE)
            self.assertEqual(brake, 0.0)
        self.assertGreater(pedal, tracker.START_THROTTLE + 0.0008)
        released, _ = tracker.drive(1.2, _state(progress + 0.006, speed=0.06),
                                    170 * dt, dt, "D", 0.0, pedal)
        self.assertLess(released, pedal)

    def test_perpendicular_rolling_approach_reaches_reverse_without_teleporting_to_stage(self) -> None:
        controller = self._build("垂直车道泊车", math.pi / 2.0, 5.5, 3.0).controller
        dt = 1 / 30
        station = controller.stage_station_m - 18.0
        speed = 4.2
        gear = "D"
        applied = [(0.0, 0.0)] * 3
        max_alignment_pedal = 0.0
        for frame in range(1000):
            reference = controller.path
            rx, ry, yaw = reference.point_at(station)
            offset = controller.settings.rear_axle_offset_m
            car = _state(rx + offset * math.cos(yaw), ry + offset * math.sin(yaw), yaw, speed)
            pedal, brake = applied.pop(0)
            cmd = controller.update(car, frame * dt, dt, gear_echo=gear,
                                    brake_echo=brake, throttle_echo=pedal)
            if cmd.gear == "reverse":
                break
            if cmd.stage == "approach":
                if controller.path is not reference:
                    station = controller.last_station
                if cmd.remaining_m < 6.0:
                    max_alignment_pedal = max(max_alignment_pedal, cmd.throttle)
            gear = "P" if cmd.gear == "parking" else "D"
            applied.append((cmd.throttle, cmd.brake))
            # 合成纵向模型：有踏板滞后和滚阻，小于维持扭矩会滑停；横向沿规划线走。
            accel = 22.0 * pedal - 0.39 - 14.0 * brake
            next_speed = 0.0 if gear == "P" else max(0.0, speed + accel * dt)
            station += 0.5 * (speed + next_speed) * dt
            speed = next_speed
        self.assertEqual(cmd.gear, "reverse")
        self.assertGreater(max_alignment_pedal, 0.006)
        self.assertIsNotNone(controller.maneuver_path)

    def test_perpendicular_parking_failure_brakes_in_the_current_gear(self) -> None:
        adapter = self._build("垂直车道泊车", math.pi / 2.0, 5.5, 3.0)
        controller = adapter.controller
        controller.phase = "maneuver"
        controller.block_reason = "入库路径不可用"
        for echo, gear in (("D", "drive"), ("R", "reverse")):
            with self.subTest(gear=gear):
                command = controller.update(_state(speed=1.0), 201.0, 0.05, gear_echo=echo)
                self.assertEqual((command.gear, command.phase, command.throttle),
                                 (gear, "入库路径不可用", 0.0))
                self.assertGreater(command.brake, 0.0)

    def test_perpendicular_parking_narrow_aisle_can_reverse_with_neighbors(self) -> None:
        spec = get_spec("垂直车道泊车")
        module = load_module(spec, "controller")
        slots = load_module(spec, "slots")

        h = 3.12
        length, width = 4.81, 2.18
        lane = PolylinePath([(-28.0, 0.0), (12.0, 0.0)])
        slot = slots.ParkingSlot(1, 0.0, h, math.pi / 2, 5.5, 2.5)
        neighbors = tuple(
            slots.ObservedObject(i, x, h, math.pi / 2, 0.0, 0.0, 4.6, 1.8, "vehicle")
            for i, x in enumerate((-2.8, 2.8), 2)
        )
        target = slots.orient_slots((slot,), neighbors, lane)[0]
        settings = module.ParkingSettings(ego_length_m=length, ego_width_m=width)
        controller = module.ParkingController(lane, target, settings, objects=neighbors)
        self.assertIsNotNone(controller.staging)
        self.assertLess(controller.stage_point[1], -0.6)
        self.assertGreater(abs(controller.stage_heading), math.radians(15.0))
        speeds = self._run_perpendicular_model(module, controller, start=-25.0, speed=4.5)
        self.assertGreater(sum(v > 0.2 for v in speeds) / len(speeds), 0.75)

        scene = load_module(spec, "scene")
        edge = SimpleNamespace(type=SimpleNamespace(name="SIDE_LINE"),
                               path_points=(_point(-13.0, -1.7), _point(10.0, -1.7)))
        road = SimpleNamespace(lanes=(SimpleNamespace(left_border=edge),))
        road_edges = scene._opposite_road_edges(SimpleNamespace(roads=(road,)), target)
        self.assertEqual(len(road_edges), 1)
        blocked = module.ParkingController(lane, target, settings, objects=neighbors,
                                           road_edges=road_edges)
        command = blocked.update(module.VehicleState(-15.0, 0.0, 0.0, 0.0, length, width),
                                 0.0, 0.05)
        self.assertEqual((command.gear, command.throttle, command.stage), ("parking", 0.0, "blocked"))

    def test_perpendicular_parking_localization_offset_with_road_edge(self) -> None:
        name = "垂直车道泊车"
        spec = get_spec(name)
        scene = load_module(spec, "scene")
        h = 5.64
        slot = scene.ObservedObject(1, 0.0, h, math.pi / 2, 0.0, 0.0, 5.5, 2.5, "slot")
        neighbors = tuple(
            scene.ObservedObject(i, x, h, math.pi / 2, 0.0, 0.0, 4.6, 1.8, "vehicle")
            for i, x in enumerate((-2.8, 2.8), 2)
        )
        edge = SimpleNamespace(type=SimpleNamespace(name="SIDE_LINE"),
                               path_points=(_point(-15.0, -1.75), _point(15.0, -1.75)))
        ctx = _context(name, (-30.0, 0.0), (0.0, h))
        ctx.static_data.roads = (SimpleNamespace(lanes=(SimpleNamespace(right_border=edge),)),)
        ctx.message = SimpleNamespace(pose_gnss=SimpleNamespace(), obstacles=())
        ctx.extra["cruise_speed_kmh"] = 18.0
        with mock.patch.object(scene, "_objects", return_value=(slot, *neighbors)):
            adapter = build_adapter(spec, ctx)
        self.assertIsInstance(adapter, ParkingAdapter)
        self.assertAlmostEqual(adapter.settings.rear_axle_offset_m, 1.45)
        self.assertGreater(adapter.controller.stage_point[1], 0.6)
        self._run_perpendicular_model(adapter.module, adapter.controller, start=-30.0,
                                      speed=0.0, observed_offset=1.55, steer_lag=0.24)

    def _run_perpendicular_model(self, module, controller, *, start, speed,
                                 observed_offset=0.0, steer_lag=0.0):
        from aic_algo.core.geometry import obb_overlap

        # 模拟低速摩擦、舵机滞后以及定位点前置，保留车身矩形碰撞检查。
        x, y, yaw = start - observed_offset, 0.0, 0.0
        steering = 0.0
        gear = "drive"
        length = controller.settings.ego_length_m
        width = controller.settings.ego_width_m
        step = 0.05
        reverse_speeds = []
        for frame in range(1000):
            cx = x + observed_offset * math.cos(yaw)
            cy = y + observed_offset * math.sin(yaw)
            state = module.VehicleState(cx, cy, yaw, speed, length, width)
            echo = {"drive": "D", "reverse": "R", "parking": "P"}[gear]
            command = controller.update(state, frame * step, step, gear_echo=echo)
            gear = command.gear
            self.assertFalse(any(obb_overlap(cx, cy, yaw, length, width,
                                             car.x, car.y, car.yaw_rad, car.length_m, car.width_m)
                                 for car in controller.obstacles))
            self.assertIsNone(controller.block_reason)
            if command.done:
                break
            if command.gear == "parking":
                speed = 0.0
                continue
            reverse = command.gear == "reverse"
            direction = -1.0 if reverse else 1.0
            throttle = command.throttle
            if reverse:
                steer = abs(steering)
                threshold = (0.009 + 0.006 * steer if abs(speed) < 0.02
                             else 0.005 + 0.004 * steer)
                throttle = max(0.0, throttle - threshold)
                if command.remaining_m > 0.5:
                    reverse_speeds.append(abs(speed))
            resistance = (0.15 + 0.01 * abs(speed) + 20.0 * command.brake) if abs(speed) > 0.02 else 0.0
            speed = direction * max(0.0, min(4.77,
                        abs(speed) + (300.0 * throttle - resistance) * step))
            steering += min(1.0, step / max(step, steer_lag)) * (command.steering - steering)
            yaw += speed * math.tan(-0.70 * steering) / 2.7 * step
            x += speed * math.cos(yaw) * step
            y += speed * math.sin(yaw) * step
        self.assertTrue(command.done)
        self.assertGreaterEqual(controller.hold_elapsed, 5.0)
        self.assertLess(math.dist((cx, cy), controller.center), 0.12)
        return reverse_speeds

    def test_perpendicular_parking_keeps_long_approach_and_reverses(self) -> None:
        name = "垂直泊车"
        spec = get_spec(name)
        scene = load_module(spec, "scene")
        start, end = (-249.22, 506.18), (-430.20, 509.48)
        heading = math.radians(-191.3)
        # 用日志中交接位姿与终点合成一条有弯的进场路线，末段包含驶入车位。
        bend = (-269.22, 510.18)
        route = ((-229.22, 502.18), start, bend, (-320.0, 505.0), (-426.2, 505.0))
        route += tuple(
            (-426.2 - 4.0 * math.sin(angle), 505.0 + 4.0 * (1.0 - math.cos(angle)))
            for angle in (math.radians(i) for i in range(10, 91, 10))
        ) + (end,)
        slot = scene.ObservedObject(
            id=1, x=end[0], y=end[1], yaw_rad=math.pi / 2, vx_mps=0.0, vy_mps=0.0,
            length_m=5.3, width_m=2.7, kind="slot",
        )
        ctx = _context(name, start, end, route)
        ctx.element.index = 4
        ctx.static_data.sub_scenes = (
            SimpleNamespace(name="连续转弯"), SimpleNamespace(name=name),
        )
        ctx.static_data.route = tuple(_point(*xy) for xy in route)
        ctx.extra.update(heading_rad=heading, start_xy=start)
        for objects, cruise_kmh in (((slot,), 45.0), ((), 18.0), ((slot,), 6.0)):
            with self.subTest(slot_detected=bool(objects), cruise_kmh=cruise_kmh):
                ctx.extra["cruise_speed_kmh"] = cruise_kmh
                with mock.patch.object(scene, "_objects", return_value=objects):
                    adapter = build_adapter(spec, ctx)
                self.assertIsInstance(adapter, ParkingAdapter)
                controller = adapter.controller
                self.assertEqual(controller.settings.cruise_speed_kmh, cruise_kmh)
                self.assertEqual(controller.plan.entry, "reverse")
                self.assertFalse(controller.plan.route_guided)
                self.assertAlmostEqual(controller.path.project(*bend).distance_m, 0.0)
                self.assertAlmostEqual(controller.path.project(*end).distance_m, 4.48, places=2)

                command = adapter.update(_state(*start, yaw=heading, speed=16.9 / 3.6), 0.0, 0.05)
                self.assertEqual((command.gear, command.phase), ("D", "接近车位"))
                self.assertGreater(command.remaining_m, 170.0)
                self.assertLess(command.brake, 0.10)
                self.assertGreaterEqual(command.target_speed_mps, min(16.0, cruise_kmh) / 3.6 - 1e-8)
                if cruise_kmh > 20.0:
                    self.assertGreater(command.target_speed_mps, 20.0 / 3.6)
                self.assertLessEqual(command.target_speed_mps, cruise_kmh / 3.6)
                station = controller.stage_station_m - 6.0
                self.assertLessEqual(controller._approach_speed(station, 6.0, 4.0), 1.2)

                stopped = _state(*controller.stage_point, yaw=controller.lane_heading)
                for frame in range(10):
                    command = adapter.update(stopped, 45.0 + 0.05 * frame, 0.05)
                    if command.gear == "R":
                        break
                self.assertEqual(command.gear, "R")
                self.assertIsNotNone(controller.maneuver_path)

        ctx.static_data.route = (_point(*start), _point(*end))
        with mock.patch.object(scene, "_objects", return_value=(slot,)):
            self.assertIsInstance(build_adapter(spec, ctx), HoldAdapter)

    def test_parallel_parking_adapter_builds_and_drives(self) -> None:
        adapter = self._build("平行车道泊车", 0.0, 6.5, 2.5)
        self.assertIsInstance(adapter, ParkingAdapter)
        self.assertIn("接近", adapter.update(_state(), 0.0, 0.05).phase)

    def test_parallel_parking_keeps_tracking_past_old_timeout_while_advancing(self) -> None:
        controller = self._build("平行车道泊车", 0.0, 6.5, 2.5).controller
        track = controller.reverse_track
        controller.maneuver_path = track.path
        controller.phase = "maneuver"
        controller.maneuver_started_s = 30.0
        controller.maneuver_progress = (1.5, 29.9)
        body = track.body_pose(track.at(2.0), controller.reverse_car, True)
        state = replace(_state(body.x, body.y, body.yaw, 0.10), signed_speed_mps=-0.10)
        command = controller.update(state, 45.0, 0.05, gear_echo="R")
        self.assertEqual((command.stage, command.gear), ("maneuver", "reverse"))
        self.assertGreater(command.remaining_m, 1.0)

        controller.maneuver_started_s += 7.1
        command = controller.update(state, 52.1, 0.05, gear_echo="R")
        self.assertEqual(command.stage, "blocked")
        self.assertFalse(command.done)

    def test_standalone_parallel_parking_finishes_with_body_inside_training_slot(self) -> None:
        self._run_standalone_parallel()

    def test_standalone_parallel_real_curb_reverses_without_forward_trim(self):
        # 21:04 的实跑车位。沿车位的路沿离中心仅约 1.17 m，不能以居中代替净空检查。
        edges = [(-11.125, 30.535, -90.49, 3.51), (-10.97, 26.82, -89.7, 3.86),
                 (-10.975, 22.895, -90.43, 3.99), (-11.0, 18.905, -90.29, 3.99),
                 (-11.005, 14.915, -89.86, 3.99), (-11.0, 11.39, -90.0, 3.06),
                 (-10.96, 7.965, -90.3, 3.81), (-10.96, 4.5, -90.0, 3.1),
                 (-10.95, 0.965, -89.71, 3.97), (-10.95, -3.015, -90.29, 3.99),
                 (-10.96, -7.01, -90.0, 4.0), (-10.94, -10.985, -89.42, 3.95),
                 (-10.93, -14.95, -90.29, 3.98), (-10.96, -18.945, -90.57, 4.01)]
        lanes = []
        for x, y, degrees, length in edges:
            angle = math.radians(degrees)
            points = tuple(_point(x + d * math.cos(angle), y + d * math.sin(angle))
                           for d in (-length / 2, length / 2))
            edge = SimpleNamespace(type=SimpleNamespace(name="SIDE_LINE"), path_points=points)
            lanes.append(SimpleNamespace(left_border=edge, right_border=None))
        for lag in (0.10, 0.32):
            with self.subTest(lag=lag):
                self._run_standalone_parallel((SimpleNamespace(lanes=tuple(lanes)),), lag)

    def _run_standalone_parallel(self, roads=None, lag=0.10):
        from aic_algo.tasks.slope_parking.planner import Pose, clear, fits

        start, end = (-6.35, 30.0), (-9.78, -2.84)
        yaw = -math.pi / 2.0
        ctx = _context("平行车道泊车", start, end)
        ctx.extra.update(start_xy=start, heading_rad=yaw, cruise_speed_kmh=18.0)
        ctx.static_data.sub_scenes = (SimpleNamespace(name=ctx.element.name),)
        ctx.message = SimpleNamespace(main_vehicle=SimpleNamespace(id=100, gear="DRIVE"), obstacles=(object(),))

        def edge(x):
            return SimpleNamespace(type=SimpleNamespace(name="SIDE_LINE"),
                                   path_points=(_point(x, -15.0), _point(x, 35.0)))

        # 车位及相邻车辆使用 17:53 实跑坐标，测试边沿为单独构造的几何。
        ctx.static_data.roads = roads or (SimpleNamespace(lanes=(
            SimpleNamespace(left_border=edge(-4.90), right_border=edge(-11.38)),)),)
        spec = get_spec(ctx.element.name)
        scene = load_module(spec, "scene")
        objects = (scene.ObservedObject(1, *end, yaw, 0.0, 0.0, 5.5, 2.5, "slot"),
                   scene.ObservedObject(2, -9.78, -8.97, yaw, 0.0, 0.0, 4.0, 1.69),
                   scene.ObservedObject(3, -9.78, 3.79, yaw, 0.0, 0.0, 4.0, 1.81))
        with mock.patch.object(scene, "_objects", return_value=objects):
            adapter = build_adapter(spec, ctx)
            self.assertIsInstance(adapter, ParkingAdapter)
            controller = adapter.controller
            self.assertIsNotNone(controller.reverse_track)
            self.assertAlmostEqual(controller.reverse_clearance_m, 0.065)
            failed_pose = _state(-9.27, -2.80, math.radians(-66.4))
            self.assertFalse(controller._slot_pose_acceptable(failed_pose)[0])

            speed = applied_brake = applied_throttle = applied_steering = 0.0
            gears = ["D"]
            dt = 0.05
            x, y = start
            axle_x, axle_y = x - 1.50 * math.cos(yaw), y - 1.50 * math.sin(yaw)
            gear = requested = "D"
            request_frame = 0
            echoes = {"D": "DRIVE", "R": "REVERSE", "P": "PARKING"}
            for frame in range(round(60.0 / dt)):
                self.assertTrue(clear(Pose(x, y, yaw), controller.reverse_car,
                                      controller._reverse_obstacles(), ()))
                ctx.message.main_vehicle.gear = echoes[gear]
                state = replace(_state(x, y, yaw, abs(speed)), signed_speed_mps=speed)
                command = adapter.update(state, 201.0 + frame * dt, dt, ctx.message)
                if command.done:
                    break
                if command.gear != requested:
                    gears.append(command.gear)
                    requested, request_frame = command.gear, frame
                if requested != gear and frame - request_frame >= 2:
                    gear = requested
                response = -math.expm1(-dt / 0.075)
                applied_throttle += response * (command.throttle - applied_throttle)
                applied_brake += response * (command.brake - applied_brake)
                if gear == "P":
                    speed = 0.0
                else:
                    drag = (0.92 + 0.83 * abs(command.steering) + 0.16 * abs(speed)
                            + (0.24 if abs(speed) < 0.02 else 0.0)) if gear == "R" else 0.2
                    effort = 205.0 * applied_throttle - 28.0 * applied_brake - drag
                    speed = math.copysign(max(0.0, abs(speed) + effort * dt), -1.0 if gear == "R" else 1.0)
                if gear == "R":
                    # 逆向转向增益取实跑反算值，并加入约 0.1 s 的转向响应滞后。
                    applied_steering += -math.expm1(-dt / lag) * (command.steering - applied_steering)
                    wheel_angle = -0.67 * applied_steering
                else:
                    applied_steering = command.steering
                    wheel_angle = -0.70 * applied_steering
                yaw += speed * math.tan(wheel_angle) / 2.70 * dt
                axle_x += speed * math.cos(yaw) * dt
                axle_y += speed * math.sin(yaw) * dt
                x = axle_x + 1.50 * math.cos(yaw)
                y = axle_y + 1.50 * math.sin(yaw)
            self.assertTrue(command.done)
            self.assertEqual(gear, "P")
            self.assertTrue(fits(Pose(x, y, yaw), controller.reverse_car, controller._rear_axle_slot(), 0.02))
            if roads:
                self.assertEqual(gears, ["D", "R", "P"])
                self.assertLess(math.dist((x, y), end), 0.20)
                self.assertLess(abs(math.degrees(yaw) + 90), 1.0)
                self.assertLess(frame * dt, 60.0)

    def test_angled_parking_adapter_builds_and_drives(self) -> None:
        adapter = self._build("异形车道泊车", math.radians(45.0), 5.5, 3.0)
        self.assertIsInstance(adapter, ParkingAdapter)
        self.assertIn("接近", adapter.update(_state(), 0.0, 0.05).phase)

    def test_angled_parking_uses_geometric_aisle_not_ego_chord(self) -> None:
        """斜列车位不能用起点航向直线：那条线会从车位矩形内部穿过。

        连续场景实测车位中心距起点航向直线只有 2.13 m，而斜列几何要求
        约 4.77 m；按 2.13 m 建车道会让正向/倒车圆弧都无解并退回路线
        跟随，车辆就会直接开进车位撞到左侧车辆。
        """
        spec = get_spec("异形车道泊车")
        slots = load_module(spec, "slots")
        scene = load_module(spec, "scene")
        slot = slots.ObservedObject(
            id=-1, x=20.0, y=-2.13, yaw_rad=math.radians(68.7),
            vx_mps=0.0, vy_mps=0.0, length_m=5.5, width_m=2.5,
            kind="slot",
        )
        neighbour_a = slots.ObservedObject(
            id=7, x=20.0, y=-4.70, yaw_rad=math.radians(68.7),
            vx_mps=0.0, vy_mps=0.0, length_m=4.0, width_m=1.7,
            kind="vehicle",
        )
        neighbour_b = slots.ObservedObject(
            id=8, x=20.0, y=0.56, yaw_rad=math.radians(68.7),
            vx_mps=0.0, vy_mps=0.0, length_m=4.0, width_m=1.8,
            kind="vehicle",
        )
        objects = (slot, neighbour_a, neighbour_b)
        static = SimpleNamespace(route=(), roads=(), sub_scenes=())
        ctx = AdapterContext(
            element=Element("异形车道泊车", (0.0, 0.0), (20.0, -2.13)),
            static_data=static,
            car=SimpleNamespace(length=4.81, width=2.0),
            message=SimpleNamespace(obstacles=()),
            extra={"heading_rad": 0.0, "ego_id": 1},
        )
        with mock.patch.object(scene, "_objects", return_value=objects):
            # 这两个位置在旋转后的车位坐标中实际挡住目标，不能勉强选碰撞轨迹。
            self.assertIsInstance(build_adapter(spec, ctx), HoldAdapter)
        ctx.extra.pop("fallback_reason")
        # 相邻车和场景一起旋转 90° 后，实际间距沿车道方向。
        spaced = (slot, replace(neighbour_a, x=22.57, y=-2.13),
                  replace(neighbour_b, x=17.31, y=-2.13))
        with mock.patch.object(scene, "_objects", return_value=spaced):
            adapter = build_adapter(spec, ctx)
        self.assertIsInstance(adapter, ParkingAdapter)
        self.assertTrue(adapter.controller.plan.collision_free)
        distance = adapter.controller.path.project(20.0, -2.13).distance_m
        self.assertGreater(distance, 4.0)
        self.assertLess(distance, 5.5)
        self.assertTrue(adapter.controller.plan.reverse)
        self.assertIn("倒车入库", adapter.controller.plan_summary())

    def test_angled_parking_waits_for_echo_and_rejects_outside_hold(self) -> None:
        adapter = self._build("异形车道泊车", math.radians(45.0), 5.5, 3.0)
        controller = adapter.controller
        vehicle_type = adapter.module.VehicleState
        x, y = controller.center
        yaw = controller.final_nose_rad
        moving = vehicle_type(x - 2.0, y, yaw, 0.30)

        # 从倒车方向切换到前进时，车仍在动则请求保留 R。
        out = controller.update(moving, 0.0, 0.05, gear_echo="reverse")
        self.assertEqual((out.gear, out.throttle), ("reverse", 0.0))
        for i in range(1, 5):
            out = controller.update(replace(moving, speed_mps=0.0), i * 0.05, 0.05, gear_echo="reverse")
            self.assertLessEqual(out.brake, 0.10)
        self.assertEqual((out.gear, out.throttle, out.brake), ("drive", 0.0, 0.0))
        out = controller.update(replace(moving, speed_mps=0.0), 0.25, 0.05, gear_echo="drive")
        self.assertEqual(out.throttle, 0.0)

        for offset, expected in ((10.0, False), (0.0, True)):
            with self.subTest(offset=offset):
                controller = self._build("异形车道泊车", math.radians(45.0), 5.5, 3.0).controller
                controller.phase = "hold"
                stopped = vehicle_type(x + offset, y, yaw, 0.0)
                for i in range(110):
                    out = controller.update(stopped, i * 0.05, 0.05, gear_echo="parking")
                    self.assertEqual(out.brake, 0.0)
                self.assertEqual(out.done, expected)

    def test_angled_obstruction_cannot_clear_for_a_single_frame(self) -> None:
        adapter = self._build("异形车道泊车", math.radians(45.0), 5.5, 3.0)
        controller = adapter.controller
        state = adapter.module.VehicleState(0.0, 0.0, 0.0, 0.0)
        conflict = "前方扫掠障碍物 #17"
        detections = [item for _ in range(8) for item in (conflict, None)] + [None] * 12
        with mock.patch.object(controller, "_motion_conflict", side_effect=detections):
            for frame in range(16):
                cmd = controller.update(state, frame * 0.05, 0.05, gear_echo="drive")
                self.assertIn("停稳复核", cmd.phase)
                self.assertEqual(cmd.throttle, 0.0)
                self.assertLessEqual(cmd.brake, 0.10)
            for frame in range(16, 28):
                cmd = controller.update(state, frame * 0.05, 0.05, gear_echo="drive")
            self.assertEqual(cmd.phase, "接近车位")
        self.assertIsNone(controller.fault)

    def _angled_logged_scene(self):
        spec = get_spec("异形车道泊车")
        module = load_module(spec, "controller")
        slots = load_module(spec, "slots")
        heading = math.radians(-21.3)
        lane = PolylinePath([(-3.7137, 30.0), (-3.7137, -75.0)])
        slot = slots.ParkingSlot(-1, -8.48, -2.04, heading, 5.50, 2.50)
        obstacles = (slots.ObservedObject(-428234, -8.48, -4.61, heading, 0.0, 0.0, 4.0, 1.69),
                     slots.ObservedObject(-426240, -8.48, 0.56, heading, 0.0, 0.0, 4.0, 1.81))
        target, = slots.orient_slots((slot,), obstacles, lane)
        return module, lane, target, obstacles

    def test_angled_dock_recovers_from_logged_pose_without_contact(self) -> None:
        module, lane, target, obstacles = self._angled_logged_scene()
        settings = module.AngledParkingSettings(ego_length_m=4.81, ego_width_m=2.18)
        for start, needs_reposition in (((-3.36, -3.23, -24.7, 0.0), False),
                                        ((-4.52, -2.54, -13.3, 0.289), True)):
            with self.subTest(start=start):
                controller = module.AngledParkingController(lane, target, settings, obstacles)
                controller.phase = "dock"
                x, y, yaw_deg, steering = start
                yaw, speed, dt = math.radians(yaw_deg), 0.0, 1 / 30
                gear = "reverse"
                gear_changes = [gear]
                for frame in range(1400):
                    state = module.VehicleState(x, y, yaw, speed, 4.81, 2.18)
                    self.assertIsNone(controller._overlap_object(x, y, yaw, 4.81, 2.18, 0.0))
                    cmd = controller.update(state, frame * dt, dt, gear_echo=gear)
                    self.assertIsNone(controller.fault, cmd.phase)
                    if speed <= 0.10:
                        self.assertLessEqual(cmd.brake, 0.10)
                    if cmd.done:
                        break
                    if cmd.gear != gear:
                        self.assertLessEqual(speed, 0.07)
                        self.assertEqual(cmd.throttle, 0.0)
                        gear = cmd.gear
                        gear_changes.append(gear)
                    drag = 0.15 if speed > 0.01 else 0.8
                    effort = 300.0 * cmd.throttle - 50.0 * cmd.brake - drag
                    speed = 0.0 if gear == "parking" else max(0.0, speed + effort * dt)
                    steering += (cmd.steering - steering) * dt / 0.50
                    distance = speed * dt * (-1.0 if gear == "reverse" else 1.0)
                    yaw += distance * math.tan(-steering * 0.70) / 2.70
                    x += distance * math.cos(yaw)
                    y += distance * math.sin(yaw)
                self.assertTrue(cmd.done)
                self.assertEqual(gear_changes[-1], "parking")
                self.assertEqual("drive" in gear_changes, needs_reposition)

    def test_angled_rear_axle_plan_presteers_and_clears_both_parked_cars(self) -> None:
        module, lane, target, obstacles = self._angled_logged_scene()
        offset, dt = 1.55, 1 / 30
        settings = module.AngledParkingSettings(ego_length_m=4.81, ego_width_m=2.18, rear_axle_offset_m=offset)
        for lag in (0.45, 0.80):
            with self.subTest(steering_lag_s=lag):
                controller = module.AngledParkingController(lane, target, settings, obstacles)
                self.assertEqual(controller.plan.lead_m, 0.0)
                self.assertGreaterEqual(controller.plan.clearance_m, 0.15)
                controller.phase = "prep"
                x, y = controller.plan.stage_point
                yaw = -math.pi / 2
                rx, ry = x - offset * math.cos(yaw), y - offset * math.sin(yaw)
                gear = requested = "drive"
                turn = speed = shift_at = 0.0
                moving_frames = 0

                for frame in range(1400):
                    elapsed = frame * dt
                    state = module.VehicleState(x, y, yaw, speed, 4.81, 2.18)
                    self.assertIsNone(controller._overlap_object(x, y, yaw, 4.81, 2.18, 0.0))
                    cmd = controller.update(state, elapsed, dt, gear_echo=gear, steering_echo=turn)
                    self.assertIsNone(controller.fault, cmd.phase)
                    if gear == "drive":
                        self.assertEqual(cmd.throttle, 0.0)
                    if cmd.gear != requested:
                        requested, shift_at = cmd.gear, elapsed
                        if requested == "reverse":
                            self.assertEqual(cmd.throttle, 0.0)
                            self.assertGreater(turn, 0.50)
                    if requested != gear and elapsed - shift_at >= 0.065:
                        gear = requested
                    if cmd.done:
                        break
                    if gear == "reverse" and speed > 0.05:
                        if moving_frames == 0:
                            self.assertGreater(turn, 0.50)
                        moving_frames += 1
                    drag = 0.15 if speed > 0.01 else 0.8
                    effort = 300.0 * cmd.throttle - 50.0 * cmd.brake - drag
                    speed = 0.0 if gear == "parking" else max(0.0, speed + effort * dt)
                    turn += (cmd.steering - turn) * dt / lag
                    distance = speed * dt * (-1.0 if gear == "reverse" else 1.0)
                    dyaw = distance * math.tan(-turn * 0.70) / 2.70
                    rx += distance * math.cos(yaw + dyaw / 2)
                    ry += distance * math.sin(yaw + dyaw / 2)
                    yaw += dyaw
                    x, y = rx + offset * math.cos(yaw), ry + offset * math.sin(yaw)
                self.assertGreater(moving_frames, 0)
                self.assertTrue(cmd.done)
                self.assertEqual(gear, "parking")

    def test_angled_parking_failure_holds_instead_of_route_following(self) -> None:
        spec = get_spec("异形车道泊车")
        ctx = AdapterContext(
            element=Element("异形车道泊车", (0.0, 0.0), (20.0, -2.0)),
            static_data=SimpleNamespace(route=(), roads=(), sub_scenes=()),
            car=SimpleNamespace(length=4.81, width=2.0),
            message=SimpleNamespace(obstacles=()),
            extra={"heading_rad": 0.0, "ego_id": 1},
        )
        with mock.patch("aic_algo.core.adapters.ParkingAdapter",
                        side_effect=ValueError("模拟车位规划失败")):
            adapter = build_adapter(spec, ctx)
        self.assertIsInstance(adapter, HoldAdapter)

    def test_parking_aisle_starts_at_entry_pose_and_plans_reverse(self) -> None:
        adapter = self._build("垂直车道泊车", math.pi / 2.0, 5.5, 3.0,
                              start_xy=(5.0, 0.0))
        self.assertIsInstance(adapter, ParkingAdapter)
        self.assertAlmostEqual(adapter.controller.path.points[0][0], 5.0)
        self.assertEqual(adapter.controller.entry, "reverse")
        self.assertFalse(any("入库段" in note for note in adapter.controller.notes))

    def test_parallel_parking_stops_before_reverse_to_drive_shift(self) -> None:
        """倒车入库末段仍带速时不能直接挂 D 挡，否则加速度会超标。"""
        adapter = self._build("平行车道泊车", 0.0, 6.5, 2.5)
        controller = adapter.controller
        controller.phase = "align"
        controller.align_gear = "reverse"
        controller.align_elapsed_s = 0.0
        moving = VehicleState(18.5, -3.0, 0.0, 1.0, -1.0, 0.0, 4.81, 2.18)
        command = controller.update(moving, 0.0, 0.05, gear_echo="R")
        self.assertEqual(command.gear, "reverse")
        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)
        self.assertLessEqual(command.brake, 0.21)

        stopped = VehicleState(18.5, -3.0, 0.0, 0.0, 0.0, 0.0, 4.81, 2.18)
        for frame in range(1, 3):
            command = controller.update(stopped, frame * 0.05, 0.05, gear_echo="R")
            self.assertEqual(command.gear, "reverse")
            self.assertLessEqual(command.brake, 0.075)
        for frame in range(3, 8):
            command = controller.update(stopped, frame * 0.05, 0.05, gear_echo="R")
            self.assertEqual((command.gear, command.throttle, command.brake), ("drive", 0.0, 0.0))
        for frame in range(8, 18):
            command = controller.update(stopped, frame * 0.05, 0.05, gear_echo="D")
            self.assertEqual(command.gear, "drive")
            self.assertEqual(command.brake, 0.0)
            self.assertLessEqual(command.throttle, 0.003)
        self.assertGreater(command.throttle, 0.0)

    def test_parallel_parking_accepts_slightly_offset_pose_without_d(self) -> None:
        """S 形结束时已在车位容差内（略歪），直接驻车，不再挂 D 补中心。"""
        adapter = self._build("平行车道泊车", 0.0, 5.5, 2.5)
        controller = adapter.controller
        outside = VehicleState(20.5, -3.0, 0.0, 0.0, 0.0, 0.0, 4.81, 1.9)
        self.assertFalse(controller._slot_pose_acceptable(outside)[0])
        state = replace(outside, x=20.22)
        command = controller._start_align(state, 0.0, 0.05)
        self.assertEqual(command.gear, "parking")
        self.assertEqual(command.throttle, 0.0)
        self.assertTrue(any("不再换 D 挡" in note for note in controller.notes))

    def test_parallel_parking_same_gear_creep_never_brakes_at_zero(self) -> None:
        """D 挡内同向蠕行不能在低速回显抖动时踩刹车。"""
        adapter = self._build("平行车道泊车", 0.0, 5.5, 2.5)
        controller = adapter.controller
        controller.phase = "align"
        controller.align_gear = "drive"
        controller.align_elapsed_s = 0.0
        # 车位中心在前方 1.5 m（超出直接驻车容差），挡位已经是 D，
        # 速度只有 0.1 m/s。
        state = VehicleState(18.5, -3.0, 0.0, 0.1, 0.1, 0.0, 4.81, 1.9)
        command = controller.update(state, 0.0, 0.05)
        self.assertEqual(command.gear, "drive")
        self.assertLessEqual(command.throttle, 0.01)
        self.assertEqual(command.brake, 0.0)
        self.assertEqual(command.phase, "对正车位")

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


class ContinuousParkingApproachTest(unittest.TestCase):
    def test_parallel_restart_when_applied_seven_per_mille_cannot_move_car(self):
        tracker = load_module(get_spec("平行泊车"), "drive").ParallelApproachTracker()
        tracker.prepare_handoff(0.61, 0.)
        dt, x, speed = 1 / 30, 0., 0.24
        pending = deque([0.] * 3)
        peak, first_seven, first_extra = 0., None, None
        for i in range(300):
            echo = pending.popleft()
            throttle, brake = tracker.drive(4., _state(x, speed=speed), i * dt, dt, "D", 0., echo)
            pending.append(round(throttle, 3))
            if speed == 0.:
                peak = max(throttle, peak)
                if echo == 0.007 and first_seven is None:
                    first_seven = i
                if throttle > 0.007 and first_extra is None:
                    first_extra = i
            # 人为提高静摩擦阈值，移动后仍需要克服滚阻。
            drag = 0.64 if speed > 0.18 else (0.52 if speed > 0.01 else 0.68)
            speed = max(0., speed + dt * (80 * echo - drag - 24 * brake))
            x += speed * dt
        self.assertIsNotNone(first_seven)
        self.assertIsNotNone(first_extra)
        self.assertGreaterEqual((first_extra - first_seven) * dt, 0.60)
        self.assertLessEqual(peak, 0.0088)
        self.assertGreater(speed, 0.8)
        self.assertGreater(x, 1.5)

    def test_parallel_preview_wide_approach_uses_live_obstacles(self):
        # 场景 4 的车位、邻车和道路边沿，平台进场段用折线近似。
        start, end = (-2154.79, -1453.07), (-2154., -1380.69)
        route = (start, (-2154.27, -1452.35), (-2154.3, -1450.6), (-2161.6, -1429.),
                 (-2161.6, -1404.), (-2160.94, -1400.7), (-2157., -1388.), (-2156.59, -1380.69), end)
        ctx = _context("平行车道泊车", start, end, route)
        ctx.element.index = 11
        ctx.extra.update(heading_rad=math.radians(87.1), start_xy=start, cruise_speed_kmh=55.)
        edge = SimpleNamespace(type=SimpleNamespace(name="SIDE_LINE"),
                               path_points=(_point(-2152.5, -1415), _point(-2152.5, -1362)))
        ctx.static_data.roads = (SimpleNamespace(lanes=(SimpleNamespace(right_border=edge),)),)
        ctx.message = SimpleNamespace(main_vehicle=SimpleNamespace(id=1, gear="DRIVE"), obstacles=(object(),))
        spec = get_spec(ctx.element.name)
        scene = load_module(spec, "scene")
        obj = scene.ObservedObject
        objects = (obj(-1, *end, math.pi / 2, 0., 0., 5.5, 2.5, "slot"),
                   obj(-711744, -2154., -1386.97, math.pi / 2, 0., 0., 4., 1.81),
                   obj(-712754, -2154., -1374.60, math.pi / 2, 0., 0., 4., 1.69))
        with mock.patch.object(scene, "_objects", return_value=()) as observe:
            adapter = build_adapter(spec, ctx)
            path = adapter.path
            state = _state(*path.point_at(path.length_m - 18.), speed=3.6)
            adapter.update(state, 0., 1 / 30, ctx.message)
            self.assertIsNone(adapter.parallel_preview)
            observe.return_value = objects
            adapter.update(state, 1 / 30, 1 / 30, ctx.message)
            self.assertIsNone(adapter.native)
            # 仅测试端等待，实际控制帧只检查完成状态。
            preview = adapter.parallel_preview
            native = preview.result(timeout=10.)
            state = _state(*path.point_at(adapter.preview_station), speed=3.6)
            other = build_adapter(spec, ctx)
            other.parallel_preview, other.preview_station = preview, adapter.preview_station
            observe.return_value = (*objects, obj(30, -2156.6, -1388., math.pi / 2, 0., 0., 4., 2.))
            other.update(state, 1.65, 1 / 30, ctx.message)
            self.assertIsNone(other.native)
            self.assertIsNone(other.parallel_preview)
            observe.return_value = objects
            command = adapter.update(state, 1.65, 1 / 30, ctx.message)
            self.assertIs(adapter.native, native)
            self.assertGreater(command.remaining_m, 35.)
            self.assertLess(abs(command.steering), 0.12)
            self.assertGreater(command.target_speed_mps, 3.5)
            self.assertLess(native.path.curvature_ahead(0., 26.), 0.055)

    def test_parallel_restart_after_braking_with_rounded_pedal_feedback(self):
        tracker = load_module(get_spec("平行泊车"), "drive").ParallelApproachTracker()
        tracker.prepare_handoff(0.64, 0.)
        # 连续场景 4 在滚动交接时，旧制动仍执行约 0.8 s，随后平台按千分位回显。
        dt, x, speed = 1 / 30, 0., 0.64
        pending = deque([0.] * 3)
        peak = 0.
        for i in range(180):
            echo = pending.popleft()
            brake_echo = 0.016 if i < 24 else 0.
            throttle, brake = tracker.drive(min(15 / 3.6, 0.67 + i * dt),
                                            _state(x, speed=speed), 14.5 + i * dt, dt,
                                            "D", brake_echo, echo)
            pending.append(round(throttle, 3))
            self.assertEqual(brake, 0.)
            if brake_echo:
                self.assertEqual(throttle, 0.)
            if speed == 0.:
                peak = max(peak, throttle)
            # 静止时 0.006 不足以起步，移动后阻力下降。
            speed = max(0., speed + dt * (80 * echo - (0.52 if speed == 0. else 0.20) - 50 * brake_echo))
            x += speed * dt
        self.assertAlmostEqual(round(peak, 3), 0.007)
        self.assertLessEqual(peak, tracker.MAX_START_THROTTLE)
        self.assertGreater(x, 0.70)
        self.assertIsNone(tracker.standing_start)

    def test_parallel_approach_does_not_boost_without_matching_feedback(self):
        tracker = load_module(get_spec("平行泊车"), "drive").ParallelApproachTracker()
        for i in range(90):
            echo = 0.0 if i < 45 else 0.003
            throttle, brake = tracker.drive(4., _state(), i / 30, 1 / 30, "D", 0., echo)
            self.assertLessEqual(throttle, tracker.START_THROTTLE)
        self.assertEqual(tracker.drive(0., _state(), 3., 1 / 30, "D", 0., 0.005)[0], 0.)

    def test_parallel_preview_keeps_driving_and_drops_unobserved_slot(self):
        ctx, spec, scene, objects = self._scene("平行车道泊车")
        pending = mock.Mock()
        pending.done.return_value = False
        pending.cancel.return_value = False
        pending.result.side_effect = AssertionError("不能让行驶线程等待搜索或接入过期路线")
        with mock.patch.object(scene, "_objects", return_value=objects), \
                mock.patch("aic_algo.core.adapters.ThreadPoolExecutor") as pool:
            pool.return_value.submit.return_value = pending
            adapter = build_adapter(spec, ctx)
            path = adapter.path
            for i in range(100):
                state = _state(*path.point_at(path.length_m - 12. + 0.1 * i), speed=3.)
                command = adapter.update(state, i / 30, 1 / 30, ctx.message)
                self.assertIsNone(adapter.native)
                self.assertIn("泊车进场", command.phase)
            pool.return_value.submit.assert_called_once()
            self.assertGreater(path.length_m - 2.1, adapter.preview_station)
            self.assertGreater(command.brake, 0.)
            pending.done.return_value = True
            ctx.message.obstacles = ()
            adapter.update(state, 100 / 30, 1 / 30, ctx.message)
            self.assertIsNone(adapter.native)
            self.assertIsNone(adapter.parallel_preview)
            pending.result.assert_not_called()

    def test_parallel_no_rolling_search_with_brake_applied(self):
        ctx, spec, scene, objects = self._scene("平行车道泊车")
        with mock.patch.object(scene, "_objects", return_value=objects), \
                mock.patch.object(ParkingApproachAdapter, "_parking_adapter") as planner:
            adapter = build_adapter(spec, ctx)
            x, y, yaw = adapter.path.point_at(adapter.path.length_m - 0.34)
            for i, (sent, echo) in enumerate(((0.016, 0.), (0., 0.021), (0., 0.))):
                adapter.brake = sent
                ctx.message.main_vehicle.brake = echo
                ctx.message.main_vehicle.throttle = 0.005 if i == 2 else 0.
                command = adapter.update(_state(x, y, yaw, 0.64), i / 30, 1 / 30, ctx.message)
                self.assertEqual((command.throttle, command.brake), (0., 0.))
                planner.assert_not_called()
            adapter.brake = ctx.message.main_vehicle.brake = 0.
            ctx.message.main_vehicle.throttle = 0.
            adapter.update(_state(x, y, yaw, 0.64), 3 / 30, 1 / 30, ctx.message)
            adapter.parallel_preview.result(timeout=10.)
            planner.assert_called_once()

    def test_parallel_obstacle_overrides_pedal_release(self):
        ctx, spec, scene, objects = self._scene("平行车道泊车")
        with mock.patch.object(scene, "_objects", return_value=objects) as observe:
            adapter = build_adapter(spec, ctx)
            x, y, yaw = adapter.path.point_at(adapter.path.length_m - 0.34)
            state = _state(x, y, yaw, 0.64)
            ctx.message.main_vehicle.brake = 0.016
            command = adapter.update(state, 0., 1 / 30, ctx.message)
            self.assertEqual(command.phase, "泊车交接等待松踏板")
            observe.return_value = (*objects, scene.ObservedObject(3, x + 4.4, y, yaw, 0., 0., 4., 2., "vehicle"))
            command = adapter.update(state, 1 / 30, 1 / 30, ctx.message)
            self.assertEqual((command.phase, command.throttle), ("泊车进场让行", 0.))
            self.assertGreater(command.brake, 0.)
            self.assertIsNone(adapter.native)

    def test_parallel_entry_recovers_with_quantized_echo(self):
        tracker = load_module(get_spec("平行泊车"), "drive").ParallelIngressTracker()
        throttle = 0.0
        for i in range(100):
            throttle, brake = tracker.drive(4.0, _state(), i / 30, 1 / 30, "D", 0., round(throttle, 3))
            self.assertEqual(brake, 0.0)
        self.assertAlmostEqual(throttle, 0.007)
        self.assertEqual(tracker.drive(0., _state(), 3.4, 1 / 30, "D", 0., 0.007)[0], 0.)

    def test_cutout_to_parallel_returns_steering_before_checkpoint(self):
        from aic_algo.core.adapters import _prepare_task_road_curve
        edge = SimpleNamespace(type=SimpleNamespace(name="SIDE_LINE"),
                               path_points=(_point(-2152.5, -1510), _point(-2152.5, -1390)))
        roads = (SimpleNamespace(lanes=(SimpleNamespace(right_border=edge),)),)
        spec = get_spec("车辆切出")
        module = load_module(spec, "controller")
        path, plan = _prepare_task_road_curve(
            spec, module.PolylinePath(((-2158, -1500), (-2158, -1467), (-2154.27, -1452.35))),
            module.CutOutSettings(), roads, 2.18, 4.81, parking_heading=math.pi / 2,
        )
        self.assertAlmostEqual(path.point_at(path.length_m)[2], math.pi / 2, delta=0.02)
        start, end = (-2154.44, -1453.14), (-2154., -1380.69)
        # 日志的检查点、交接点和车位，用合成路段连接。可用短直段落在默认采样点之间。
        ctx = _context("平行车道泊车", start, end, (start, (-2154.27, -1452.35),
                       (-2154.3, -1450.6), (-2161.6, -1429), (-2161.6, -1404),
                       (-2160.94, -1400.70), (-2157., -1388), (-2156.59, -1380.69), end))
        ctx.element.index = 11
        ctx.extra.update(heading_rad=math.radians(88), start_xy=start, cruise_speed_kmh=55.)
        ctx.static_data.roads = roads
        ctx.message = SimpleNamespace(main_vehicle=SimpleNamespace(id=1, gear="DRIVE"), obstacles=(object(),))
        spec = get_spec(ctx.element.name)
        scene = load_module(spec, "scene")
        slot = scene.ObservedObject(-1, *end, math.pi / 2, 0., 0., 5.5, 2.5, "slot")
        with mock.patch.object(scene, "_objects", return_value=(slot,)), \
                mock.patch.object(ParkingApproachAdapter, "_parking_adapter") as planner:
            adapter = build_adapter(spec, ctx)
            cmd = adapter.update(_state(*start, math.radians(88), 4.15), 0., 1 / 30, ctx.message)
            planner.assert_not_called()
        self.assertIsInstance(adapter, ParkingApproachAdapter)
        self.assertLess(math.dist(adapter.path.points[-1], (-2160.94, -1400.70)), 0.5)
        self.assertLessEqual(cmd.brake, 0.05)
        self.assertLess(abs(cmd.steering), 0.1)
        for p in (plan.path, adapter.path):
            for i in range(int(2 * p.length_m)):
                x, _, yaw = p.point_at(i / 2)
                self.assertLess(x + abs(math.cos(yaw)) * 2.405 + abs(math.sin(yaw)) * 1.09, -2152.62)

    def test_parallel_rolling_approach_recovers_and_releases_before_staging(self):
        from aic_algo.tasks.parallel_parking.drive import ParallelApproachTracker

        tracker = ParallelApproachTracker()
        tracker.prepare_handoff(2.4, 0.010)
        state = _state(0, speed=2.4)
        echo = [0.010] * 3
        for frame in range(90):
            throttle, brake = tracker.drive(15 / 3.6, state, frame / 30, 1 / 30, "D", 0.0, echo.pop(0))
            echo.append(throttle)
            self.assertEqual(brake, 0.0)
            self.assertLessEqual(throttle, 0.045)
        self.assertGreater(throttle, 0.035)
        throttle, brake = tracker.drive(1.0, state, 3.0, 1 / 30, "D", 0.0, echo[0])
        self.assertEqual(throttle, 0.0)
        self.assertGreater(brake, 0.0)

    def test_parallel_approach_recovers_under_drag(self) -> None:
        from aic_algo.tasks.parallel_parking.drive import ParallelApproachTracker

        for initial in (0.0, 5.8 / 3.6):
            with self.subTest(initial=initial):
                tracker = ParallelApproachTracker()
                tracker.prepare_handoff(initial, 0.004)
                speed, distance, echo = initial, 0.0, 0.004 if initial else 0.0
                dt = 1 / 30
                pending = [echo] * 3
                for frame in range(600):
                    throttle, brake = tracker.drive(15 / 3.6, _state(distance, speed=speed),
                                                    frame * dt, dt, "D", 0.0, echo)
                    pending.append(throttle)
                    echo = pending.pop(0)
                    drag = (0.30 if speed > 0 else 0.36) + 0.12 * speed
                    speed = max(0.0, speed + dt * (55 * echo - drag - 24 * brake))
                    distance += speed * dt
                    if initial:
                        self.assertGreater(speed, 1.0)
                self.assertGreater(distance, 24.62 if initial else 5.0)
                self.assertGreater(speed, initial + 0.5)

    def test_scene_two_parallel_parking_stages_close_and_finishes_inside_slot(self) -> None:
        from aic_algo.tasks.slope_parking.planner import Pose, clear

        start, end = (1567.64, 0.72), (1585.0, -3.80)
        yaw = math.radians(2.3)
        ctx = _context("平行车道泊车", start, end)
        ctx.element.index = 6
        ctx.extra.update(heading_rad=yaw, start_xy=start, cruise_speed_kmh=18.0)
        ctx.message = SimpleNamespace(main_vehicle=SimpleNamespace(id=100, gear="DRIVE"), obstacles=(object(),))

        def edge(y):
            return SimpleNamespace(type=SimpleNamespace(name="SIDE_LINE"),
                                   path_points=(_point(1564.0, y), _point(1602.0, y)))

        # 障碍物和交接位姿取自实跑，边沿使用单独构造的测试几何。
        ctx.static_data.roads = (SimpleNamespace(lanes=(
            SimpleNamespace(left_border=edge(2.55), right_border=edge(-5.32)),)),)
        spec = get_spec(ctx.element.name)
        scene = load_module(spec, "scene")
        objects = (scene.ObservedObject(1, *end, 0.0, 0.0, 0.0, 5.5, 2.5, "slot"),
                   scene.ObservedObject(2, 1591.0, -3.80, 0.0, 0.0, 0.0, 4.0, 1.81),
                   scene.ObservedObject(3, 1579.0, -3.80, 0.0, 0.0, 0.0, 4.0, 1.81))
        with mock.patch.object(scene, "_objects", return_value=objects):
            adapter = build_adapter(spec, ctx)
            self.assertIsInstance(adapter, ParkingAdapter)
            controller = adapter.controller
            self.assertLess(controller.h, 3.25)
            self.assertEqual(len(controller.road_edges), 2)
            sweep = max(abs(math.remainder(p.heading - math.pi, math.tau))
                        for p in controller.reverse_track.points)
            self.assertLess(math.degrees(sweep), 55.0)

            speed = 0.0
            dt = 0.05
            x, y = start
            axle_x, axle_y = x - 1.50 * math.cos(yaw), y - 1.50 * math.sin(yaw)
            gear = requested = "D"
            request_frame = 0
            gears = [gear]
            echoes = {"D": "DRIVE", "R": "REVERSE", "P": "PARKING"}
            for frame in range(850):
                pose = Pose(x, y, yaw)
                self.assertTrue(clear(pose, controller.reverse_car, controller._reverse_obstacles(), ()))
                state = replace(_state(x, y, yaw, abs(speed)), signed_speed_mps=speed)
                ctx.message.main_vehicle.gear = echoes[gear]
                command = adapter.update(state, frame * dt, dt, ctx.message)
                if command.done:
                    break
                if command.gear != requested:
                    if requested == "R" and command.gear == "D":
                        self.assertFalse(controller._slot_pose_acceptable(state)[0])
                        self.assertLessEqual(abs(speed), 0.08)
                        self.assertEqual((command.throttle, command.brake), (0.0, 0.0))
                    requested, request_frame = command.gear, frame
                if requested != gear and frame - request_frame >= 2:
                    gear = requested
                    gears.append(gear)
                if gear == "P":
                    speed = 0.0
                    self.assertEqual(command.brake, 0.0)
                else:
                    effort = 205.0 * command.throttle - 24.0 * command.brake
                    effort -= 0.14 if abs(speed) > 0.015 else 0.20
                    speed = math.copysign(max(0.0, abs(speed) + effort * dt), 1.0 if gear == "D" else -1.0)
                yaw += speed * math.tan(-0.70 * command.steering) / 2.70 * dt
                axle_x += speed * math.cos(yaw) * dt
                axle_y += speed * math.sin(yaw) * dt
                x = axle_x + 1.50 * math.cos(yaw)
                y = axle_y + 1.50 * math.sin(yaw)
            self.assertTrue(command.done)
            self.assertIn(gears, (["D", "R", "P"], ["D", "R", "D", "P"]))
            self.assertLess(math.dist((x, y), end), 0.30)

    def test_continuous_parallel_parking_with_curb_close_to_slot(self) -> None:
        from aic_algo.tasks.slope_parking.planner import Pose, clear, fits

        # 实跑的车位、邻车和边沿坐标。将共线的短边沿合并用于离线闭环。
        start, end = (1512.21, 0.0), (1585.0, -3.80)
        route = (start, (1530.70, 0.0), (1543.82, 0.45), (1567.71, 0.72), (1578.0, 1.10), end)

        def edge(x0, x1, y):
            return SimpleNamespace(type=SimpleNamespace(name="SIDE_LINE"),
                                   path_points=(_point(x0, y), _point(x1, y)))

        for visible_at_entry, steering_lag in ((True, 0.18), (False, 0.35)):
            with self.subTest(visible_at_entry=visible_at_entry):
                ctx = _context("平行车道泊车", start, end, route)
                ctx.element.index = 6
                ctx.static_data.sub_scenes = (object(),) * 7
                ctx.static_data.roads = (SimpleNamespace(lanes=(
                    SimpleNamespace(left_border=edge(1548.44, 1563.46, -1.56),
                                    right_border=edge(1568.03, 1604.23, -4.94)),)),)
                ctx.extra.update(start_xy=start, cruise_speed_kmh=18.0)
                ctx.message = SimpleNamespace(main_vehicle=SimpleNamespace(id=100, gear="DRIVE"),
                                              obstacles=(object(),))
                spec = get_spec(ctx.element.name)
                scene = load_module(spec, "scene")
                objects = (scene.ObservedObject(-1, *end, 0.0, 0.0, 0.0, 5.50, 2.50, "slot"),
                           scene.ObservedObject(-547740, 1591.0, -3.80, 0.0, 0.0, 0.0, 4.0, 1.81),
                           scene.ObservedObject(-547740, 1579.0, -3.80, 0.0, 0.0, 0.0, 4.0, 1.81))
                seen_at_entry = objects if visible_at_entry else ()
                with mock.patch.object(scene, "_objects", return_value=seen_at_entry) as observe:
                    adapter = build_adapter(spec, ctx)
                    self.assertIsInstance(adapter, ParkingApproachAdapter)
                    self.assertIsNone(adapter.native)
                    x, y = start
                    dt, yaw, steering, speed = 1 / 30, 0.0, 0.0, 17.2 / 3.6
                    axle_x, axle_y = x - 1.50, y
                    gear = requested = "D"
                    gears = [gear]
                    echoes = {"D": "DRIVE", "R": "REVERSE", "P": "PARKING"}
                    for frame in range(65 * 30):
                        if x > 1564.0:
                            observe.return_value = objects
                        pose = Pose(x, y, yaw)
                        state = replace(_state(x, y, yaw, abs(speed)), signed_speed_mps=speed)
                        ctx.message.main_vehicle.gear = echoes[gear]
                        command = adapter.update(state, frame * dt, dt, ctx.message)
                        self.assertIsNone(adapter.failure)
                        # 离线循环无帧间隔，在测试端等待后台计算，控制器不阻塞仿真帧。
                        if adapter.parallel_preview is not None:
                            adapter.parallel_preview.result(timeout=10.)
                        if adapter.native is not None:
                            controller = adapter.native.controller
                            obstacles = controller._reverse_obstacles()
                            car = controller.reverse_car
                            self.assertTrue(clear(pose, car, obstacles, ()))
                        if speed == 0.0:
                            self.assertLessEqual(command.brake, 0.10)
                        if command.done:
                            break
                        if command.gear != requested:
                            if requested == "R" and command.gear == "D":
                                self.assertLessEqual(abs(speed), 0.08)
                                self.assertEqual((command.throttle, command.brake), (0.0, 0.0))
                            requested, request_frame = command.gear, frame
                            if requested == "R":
                                self.assertLessEqual(abs(speed), 0.05)
                                track = controller.reverse_track
                                self.assertTrue(controller.using_curb_reverse)
                                for i in range(math.ceil(track.length / 0.01)):
                                    pose_at_i = track.body_pose(track.at(i * 0.01), car, True)
                                    self.assertTrue(clear(pose_at_i, car, obstacles, (), 0.065))
                                self.assertEqual(controller.reverse_clearance_m, 0.065)
                                self.assertTrue(all(clear(track.body_pose(p, car, True), car, obstacles, (), 0.065)
                                                    for p in track.points))
                            elif requested == "P":
                                self.assertEqual(command.brake, 0.0)
                        if requested != gear and frame - request_frame >= 3:
                            gear = requested
                            gears.append(gear)
                        drag = 0.14 if abs(speed) > 0.015 else 0.20
                        effort = 205.0 * command.throttle - 24.0 * command.brake - drag
                        speed = math.copysign(max(0.0, abs(speed) + effort * dt), -1.0 if gear == "R" else 1.0)
                        if gear == "P":
                            speed = 0.0
                        steering += (command.steering - steering) * dt / steering_lag
                        delta = speed * math.tan(-0.67 * steering) / 2.70 * dt
                        axle_x += speed * math.cos(yaw + delta / 2) * dt
                        axle_y += speed * math.sin(yaw + delta / 2) * dt
                        yaw += delta
                        x, y = axle_x + 1.50 * math.cos(yaw), axle_y + 1.50 * math.sin(yaw)

                self.assertTrue(command.done, command.phase)
                self.assertEqual(gears, ["D", "R", "P"])
                self.assertTrue(fits(pose, car, controller._rear_axle_slot(), 0.02))

    def _scene(self, name):
        start, end = (0.0, 4.0), (181.0, 3.8)
        route = (start, (18.0, 7.6), (55.0, 3.0), (105.0, 0.0), (177.0, 0.0),
                 end, (190.0, 10.0), (220.0, 17.0))

        def road(key, points, predecessor=(), successor=()):
            path = tuple(_point(*point) for point in points)
            lane = SimpleNamespace(id=key, path_points=path, left_border=None, right_border=None)
            return SimpleNamespace(
                id=key, driving_type=SimpleNamespace(value=1),
                begin_pos=path[0], end_pos=path[-1], lanes=(lane,),
                predecessor_ids=predecessor, successor_ids=successor, stop_line=(),
            )

        ctx = _context(name, start, end, route)
        ctx.element.index = 2
        ctx.element.end_z = 2.0
        ctx.static_data.route = tuple(_point(*xy) for xy in route)
        ctx.static_data.sub_scenes = (object(), object(), object())
        ctx.static_data.roads = (
            road("near", ((125.0, 0.0, 0.0), (174.5, 0.0, 2.0)), successor=("park",)),
            road("park", ((176.0, 0.0, 2.1), (211.0, 0.0, 3.5)), predecessor=("near",)),
        )
        ctx.extra.update(heading_rad=0.20, start_xy=start, cruise_speed_kmh=18.0)
        ctx.message = SimpleNamespace(main_vehicle=SimpleNamespace(id=1, gear="DRIVE"),
                                     obstacles=(object(),))
        spec = get_spec(name)
        scene = load_module(spec, "scene")
        if spec.kind == "slope":
            planner = load_module(spec, "planner")
            objects = ((planner.Box(2, *end, 0.0, 5.8, 3.0, 2.0),), ())
        else:
            angled = spec.package == "angled_parking"
            heading = math.atan2(3.8, 4.0) if angled else 0.0
            objects = (scene.ObservedObject(2, *end, heading, 0.0, 0.0,
                                            5.5 if angled else 6.5, 2.7, "slot"),)
        return ctx, spec, scene, objects

    def test_long_approach_hands_off_to_all_three_parking_controllers(self) -> None:
        for name in ("平行车道泊车", "异形车道泊车", "斜坡泊车"):
            with self.subTest(name=name):
                ctx, spec, scene, objects = self._scene(name)
                with mock.patch.object(scene, "_objects", return_value=objects):
                    adapter = build_adapter(spec, ctx)
                    self.assertIsInstance(adapter, ParkingApproachAdapter)
                    self.assertGreater(adapter.path.length_m, 135.0)
                    x, y = ctx.element.start
                    yaw, speed, step = 0.20, 16.9 / 3.6, 0.05
                    for frame in range(1400):
                        elapsed = frame * step
                        state = replace(_state(x, y, yaw, speed), z=max(0.0, x - 125.0) * 0.04)
                        command = adapter.update(state, elapsed, step, ctx.message)
                        self.assertIsNone(adapter.failure)
                        if adapter.parallel_preview is not None:
                            adapter.parallel_preview.result(timeout=10.)
                        if adapter.native is not None:
                            break
                        self.assertEqual(command.gear, "D")
                        effort = 220.0 * command.throttle
                        if speed > 0.02:
                            effort -= 0.15 + 35.0 * command.brake
                        if spec.kind == "slope" and x >= 125.0:
                            effort -= 9.81 * 0.04
                        speed = max(0.0, speed + effort * step)
                        yaw += speed * math.tan(-0.7 * command.steering) / 2.7 * step
                        x += speed * math.cos(yaw) * step
                        y += speed * math.sin(yaw) * step

                    expected = SlopeParkingAdapter if spec.kind == "slope" else ParkingAdapter
                    self.assertIsInstance(adapter.native, expected)
                    if spec.package == "parallel_parking":
                        self.assertGreater(state.speed_mps, 0.2)
                        self.assertEqual(command.gear, "D")
                        self.assertEqual(command.phase, "接近车位")
                        self.assertGreater(command.target_speed_mps, 0)
                        self.assertLessEqual(command.target_speed_mps - state.speed_mps, 2.0 * step)
                    else:
                        self.assertLessEqual(state.speed_mps, 0.05)
                        self.assertEqual(command.phase, "泊车进场停稳")
                    if spec.package == "angled_parking":
                        # 平台路线还包含下一个元素，交接后使用当前车位的端点。
                        self.assertEqual(type(adapter.native.controller).__name__, "RouteParkingController")
                    if spec.kind == "slope":
                        self.assertEqual(adapter.native.controller.plan.lane.path.points[-1], (211.0, 0.0))
                    followup = adapter.update(state, elapsed + step, step, ctx.message)
                    self.assertEqual(followup.gear, "D")
                    self.assertNotIn("泊车进场", followup.phase)

    def test_angled_approach_checks_another_stage_when_first_is_unplannable(self) -> None:
        ctx, spec, scene, objects = self._scene("异形车道泊车")
        checked = []
        original = ParkingApproachAdapter._parking_adapter

        def reject_first(adapter, state, message, route, station):
            checked.append(station)
            if len(checked) == 1:
                raise ValueError("模拟首个交接点不能泊车")
            return original(adapter, state, message, route, station)

        with (mock.patch.object(scene, "_objects", return_value=objects),
              mock.patch.object(ParkingApproachAdapter, "_parking_adapter", reject_first)):
            adapter = build_adapter(spec, ctx)
        self.assertIsInstance(adapter, ParkingApproachAdapter)
        self.assertGreaterEqual(len(checked), 2)
        self.assertNotEqual(adapter.stage_station_m, checked[0])

    def test_angled_approach_retries_while_stopped_when_live_plan_is_temporarily_blocked(self) -> None:
        ctx, spec, scene, objects = self._scene("异形车道泊车")
        with mock.patch.object(scene, "_objects", return_value=objects):
            adapter = build_adapter(spec, ctx)
            x, y, yaw = adapter.path.point_at(adapter.path.length_m)
            state = _state(x, y, yaw, 0.0)
            with mock.patch.object(adapter, "_parking_adapter", side_effect=[ValueError("临时阻挡"), mock.Mock()]) as plan:
                adapter.update(state, 20.0, 0.05, ctx.message)
                stopped = adapter.update(state, 20.2, 0.05, ctx.message)
                self.assertEqual(stopped.phase, "泊车交接等待重试")
                self.assertEqual(stopped.throttle, 0.0)
                adapter.update(state, 20.5, 0.05, ctx.message)
                self.assertEqual(plan.call_count, 1)
                adapter.update(state, 21.0, 0.05, ctx.message)
                self.assertEqual(plan.call_count, 2)
                self.assertIsNotNone(adapter.native)
                self.assertIsNone(adapter.failure)

    def test_approach_brakes_for_new_obstacle_and_does_not_handoff(self) -> None:
        ctx, spec, scene, objects = self._scene("平行车道泊车")
        crossing = scene.ObservedObject(3, 5.0, 5.0, 0.2, 0.0, 0.0, 2.0, 2.0, "vehicle")
        with mock.patch.object(scene, "_objects", return_value=objects):
            adapter = build_adapter(spec, ctx)
            moving = _state(*ctx.element.start, yaw=0.20, speed=4.5)
            adapter.update(moving, 0.0, 0.05, ctx.message)
        with mock.patch.object(scene, "_objects", return_value=(*objects, crossing)):
            command = adapter.update(moving, 0.05, 0.05, ctx.message)
        self.assertEqual((command.phase, command.throttle, command.gear),
                         ("泊车进场让行", 0.0, "D"))
        self.assertGreater(command.brake, 0.0)
        self.assertIsNone(adapter.native)

    def test_uses_recommended_curve_if_global_route_misses_parking_element(self) -> None:
        ctx, spec, scene, objects = self._scene("平行车道泊车")
        ctx.message.trajectory = ctx.static_data.route
        ctx.static_data.route = (_point(0.0, 4.0), _point(80.0, 10.0), _point(90.0, 20.0))
        with mock.patch.object(scene, "_objects", return_value=objects):
            adapter = build_adapter(spec, ctx)
        self.assertIsInstance(adapter, ParkingApproachAdapter)
        self.assertGreater(adapter.path.length_m, 135.0)

    def test_waits_for_reverse_motion_to_stop_before_shifting_to_drive(self) -> None:
        ctx, spec, scene, objects = self._scene("平行车道泊车")
        with mock.patch.object(scene, "_objects", return_value=objects):
            adapter = build_adapter(spec, ctx)
        ctx.message.main_vehicle.gear = "REVERSE"
        x, y = ctx.element.start
        moving = adapter.update(_state(x, y, yaw=0.20, speed=0.4), 0.0, 0.05, ctx.message)
        self.assertEqual((moving.gear, moving.throttle), ("R", 0.0))
        self.assertGreater(moving.brake, 0.0)
        still = _state(x, y, yaw=0.20, speed=0.0)
        stopped = adapter.update(still, 0.05, 0.05, ctx.message)
        self.assertEqual((stopped.gear, stopped.throttle, stopped.brake), ("D", 0.0, 0.0))


class SlopeParkingAdapterTest(unittest.TestCase):
    def test_slope_adapter_flips_steering_to_platform_convention(self) -> None:
        """任务 24 控制器按“正=左”实现，MetaCar 的正转向实际是右转。"""
        from aic_algo.tasks.slope_parking import longitudinal as slope_drive

        adapter = object.__new__(SlopeParkingAdapter)
        adapter.longitudinal = slope_drive
        adapter.scene = SimpleNamespace(_objects=lambda message: ((), ()))
        adapter.remaining_m = 0.0
        adapter.controller = SimpleNamespace(
            update=lambda sample, obstacles: SimpleNamespace(
                pedals=SimpleNamespace(
                    throttle=0.1, brake=0.0, gear=slope_drive.Gear.D,
                ),
                steering=0.25, phase="驶向停位点",
                remaining_m=10.0, target_mps=3.0,
            ),
        )
        state = VehicleState(0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 4.81, 2.18)
        command = adapter.update(state, 0.0, 0.05,
                                 message=SimpleNamespace())
        self.assertAlmostEqual(command.steering, -0.25)
        self.assertEqual(SlopeParkingAdapter.STEERING_SIGN, -1.0)

    def test_slope_adapter_uses_platform_gear_echo(self) -> None:
        """GNSS 投影符号抖动不能把 D 挡误判成 R 挡。"""
        from aic_algo.tasks.slope_parking import longitudinal as slope_drive

        adapter = object.__new__(SlopeParkingAdapter)
        adapter.longitudinal = slope_drive
        noisy = VehicleState(0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 4.81, 2.18)
        drive = SimpleNamespace(
            main_vehicle=SimpleNamespace(gear=SimpleNamespace(name="DRIVE")),
        )
        reverse = SimpleNamespace(
            main_vehicle=SimpleNamespace(gear=SimpleNamespace(name="REVERSE")),
        )
        self.assertIs(adapter.module_gear(noisy, drive), slope_drive.Gear.D)
        clean = VehicleState(0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 4.81, 2.18)
        self.assertIs(adapter.module_gear(clean, reverse), slope_drive.Gear.R)


class SlopeShiftGateTest(unittest.TestCase):
    def test_reverse_shift_waits_for_platform_speed_to_reach_zero(self) -> None:
        """换挡前接近静止，换挡指令发出后服务制动归零。"""
        drive_module = load_module(get_spec("斜坡泊车"), "longitudinal")
        drive = drive_module.SlopeDrive((0.0, 0.0))
        gear = drive_module.Gear
        t = 0.0

        def sample(speed, current_gear):
            return drive_module.Sample(
                t, 0.0, 0.0, 0.0, 0.0, speed, speed, current_gear,
            )

        state = sample(0.0, gear.D)
        for _ in range(20):
            t += 0.05
            state = sample(0.0, gear.D)
            drive.update(state, 0.0, gear.D)

        # 控制器已请求 R，但平台速度回显仍有 0.18 m/s：必须继续 D 挡制动。
        t += 0.05
        state = sample(0.18, gear.D)
        command = drive.update(state, 0.4, gear.R)
        self.assertIs(command.gear, gear.D)
        self.assertGreater(command.brake, 0.0)

        # 速度回显和定位都安静后，直接挂 R。
        switched = False
        for _ in range(40):
            t += 0.05
            state = sample(0.0, gear.D)
            command = drive.update(state, 0.4, gear.R)
            if command.gear is gear.R:
                switched = True
                break
        self.assertTrue(switched)
        self.assertEqual(drive.direction, -1)
        self.assertIs(drive.fault, None)
        # 换挡指令发出时服务制动必须为 0：平台会把静止制动判成
        # “加速度低于允许下限”。换挡回显期间允许车辆少量移动。
        self.assertEqual(command.brake, 0.0)
        self.assertEqual(command.throttle, 0.0)

        # 平台仍回显 D 时继续等待确认，制动保持 0，不提前给油。
        for _ in range(3):
            t += 0.05
            command = drive.update(sample(0.0, gear.D), 0.4, gear.R)
            self.assertIs(command.gear, gear.R)
            self.assertEqual(command.throttle, 0.0)
            self.assertEqual(command.brake, 0.0)
            self.assertIsNone(drive.fault)

        # R 回显稳定并确认后，直接进入新挡位，不再回到静止保持。
        for _ in range(60):
            t += 0.05
            command = drive.update(sample(0.0, gear.R), 0.4, gear.R)
            self.assertEqual(command.brake, 0.0)
            if not drive.shift_active:
                break
        self.assertFalse(drive.shift_active)
        self.assertTrue(drive.started)
        self.assertEqual(command.brake, 0.0)

        # 完成换挡后，低速行驶策略继续生效。
        t += 0.05
        state = sample(0.61, gear.R)
        command = drive.update(state, 0.39, gear.R)
        self.assertIs(command.gear, gear.R)
        self.assertEqual(command.brake, 0.0)

    def test_park_shift_waits_for_speed_and_motion_and_releases_brake(self) -> None:
        drive_module = load_module(get_spec("斜坡泊车"), "longitudinal")
        gear = drive_module.Gear
        for gradient in (-0.18, 0.18):
            with self.subTest(gradient=gradient):
                drive = drive_module.SlopeDrive((gradient, 0.0))
                t = x = 0.0

                def sample(speed):
                    return drive_module.Sample(t, x, 0.0, 0.0, 0.0, -speed, speed, gear.R)

                for _ in range(20):
                    t += 0.05
                    drive.update(sample(0.0), 0.0, gear.R)

                # 回显低于门限，但位姿仍在持续移动，不能先挂 P 或松刹。
                for _ in range(20):
                    t += 0.05
                    x -= 0.02
                    command = drive.update(sample(0.10), 0.0, gear.P)
                    self.assertIs(command.gear, gear.R)
                    self.assertGreater(command.brake, 0.0)

                # 位姿和回显都安静后才请求 P；请求前先把制动按合规速率
                # 降到 0（换挡前松刹），请求当帧服务制动为 0。
                for _ in range(80):
                    t += 0.05
                    command = drive.update(sample(0.0), 0.0, gear.P)
                    if command.gear is gear.P:
                        break
                    self.assertGreaterEqual(command.brake, 0.0)
                self.assertIs(command.gear, gear.P)
                self.assertEqual(command.brake, 0.0)
                self.assertEqual(command.throttle, 0.0)
                for _ in range(3):
                    t += 0.05
                    command = drive.update(sample(0.0), 0.0, gear.P)
                    self.assertEqual(command.brake, 0.0)
                    self.assertFalse(drive.park_latched)

                # P 回显确认后进入驻车保持，制动始终为 0，由齿锁保持。
                for _ in range(60):
                    t += 0.05
                    confirmed = drive_module.Sample(t, x, 0.0, 0.0, 0.0, 0.0, 0.0, gear.P)
                    command = drive.update(confirmed, 0.0, gear.P)
                    self.assertEqual(command.brake, 0.0)
                    if not drive.shift_active:
                        break
                self.assertFalse(drive.shift_active)
                self.assertTrue(drive.park_latched)
                self.assertEqual(command.brake, 0.0)

    def test_final_reverse_brake_stays_light_and_park_rechecks_speed_after_release(self) -> None:
        module = load_module(get_spec("斜坡泊车"), "longitudinal")
        gear = module.Gear
        drive = module.SlopeDrive((math.tan(math.radians(10.32)), 0.0))
        step = 1 / 30
        t = x = 0.0
        drive.update(module.Sample(t, x, 0.0, 0.0, 0.0, -0.09, 0.09, gear.R), 0.0, gear.R)
        # 接近静止时，短距离移动和回显抖动不应让普通保持制动持续补压。
        for frame in range(1, 31):
            t = frame * step
            x -= 0.0007
            speed = (0.004, 0.067, 0.020)[frame % 3]
            state = module.Sample(t, x, 0.0, 0.0, 0.0, -speed, speed, gear.R)
            command = drive.update(state, 0.0, gear.R)
            self.assertLessEqual(command.brake, drive.PARK_BRAKE_LIMIT)
            self.assertEqual((command.gear, command.throttle), (gear.R, 0.0))

        # 第一次松刹后，若下一帧车速超过 P 挡门限，继续用 R 挡刹车。
        state = replace(state, t=t + step, signed_speed=-0.025, speed=0.025)
        command = drive.update(state, 0.0, gear.P)
        self.assertEqual(command.phase, "驻车前松刹")
        self.assertGreater(command.brake, 0.0)
        state = replace(state, t=state.t + step, signed_speed=-0.105, speed=0.105)
        command = drive.update(state, 0.0, gear.P)
        self.assertEqual((command.gear, command.phase), (gear.R, "停车制动"))

        for frame in range(1, 10):
            next_state = replace(state, t=state.t + step * frame, signed_speed=0.0, speed=0.0)
            command = drive.update(next_state, 0.0, gear.P)
            if command.gear is gear.P:
                break
            self.assertGreater(command.brake, 0.0)
        self.assertEqual((command.gear, command.throttle, command.brake), (gear.P, 0.0, 0.0))

    def test_downhill_park_keeps_deceleration_bounded_with_gear_echo_delay(self) -> None:
        module = load_module(get_spec("斜坡泊车"), "longitudinal")
        gear = module.Gear
        step, delay_frames, brake_gain = 1 / 30, 3, 40.0
        grade = math.tan(math.radians(15.0))
        gravity = 9.81 * math.sin(math.radians(15.0))
        drive = module.SlopeDrive((grade, 0.0), brake_gain=brake_gain)
        speed, distance = 0.37, 0.0
        brake = gravity / brake_gain
        drive.requested_gear, drive.direction, drive.pedal = gear.R, -1, -brake
        request_frame = None
        ask_park = False
        for frame in range(300):
            confirmed = request_frame is not None and frame >= request_frame + delay_frames
            t = frame * step
            noise = 0.025 * math.sin(47 * t) if not confirmed and speed < 0.10 else 0.0
            echo = abs(speed + noise)
            state = module.Sample(t, -distance, 0.0, -grade * distance, 0.0, -echo, echo,
                                  gear.P if confirmed else gear.R)
            ask_park = ask_park or drive.park_quiet_s >= drive.PARK_QUIET_S
            command = drive.update(state, 0.0, gear.P if ask_park else gear.R)
            if command.gear is gear.P and request_frame is None:
                request_frame = frame
            if request_frame is not None:
                self.assertEqual((command.gear, command.brake, command.throttle), (gear.P, 0.0, 0.0))
            # 一阶踏板滞后和坡度重力。首次 P 挡回显按当帧完全停住计算冲击。
            brake += -math.expm1(-step / 0.07) * (command.brake - brake)
            next_speed = 0.0 if confirmed else max(0.0, speed + step * (gravity - brake_gain * brake - 0.18))
            self.assertLessEqual((speed - next_speed) / step, 5.0)
            distance += (speed + next_speed) * step / 2
            speed = next_speed
            if command.held_s >= 5.0:
                break
        self.assertGreaterEqual(command.held_s, 5.0)
        self.assertIsNone(drive.fault)


class SlopeReverseSpeedTest(unittest.TestCase):
    def test_downhill_reverse_tracks_slow_target_without_brake_cycling(self) -> None:
        """简化重力/阻力/踏板滞后模型，验证低于旧禁刹阈值的匀速能力。"""
        module = load_module(get_spec("斜坡泊车"), "longitudinal")
        target = 1.2 / 3.6
        for slope_deg in (5.0, 10.28, 15.0):
            for dt, lag, gain in ((1 / 30, 0.10, 40.0), (0.02, 0.20, 35.0),
                                  (0.05, 0.30, 60.0)):
                with self.subTest(slope=slope_deg, dt=dt, lag=lag, gain=gain):
                    grade = math.tan(math.radians(slope_deg))
                    gravity = 9.81 * math.sin(math.radians(slope_deg))
                    drive = module.SlopeDrive((grade, 0.0))
                    speed = distance = throttle = peak = 0.0
                    brake = 0.10
                    speeds, brakes = [], []
                    for frame in range(round(20.0 / dt)):
                        t = frame * dt
                        noise = 0.025 * math.sin(31 * t) if speed > 0.075 else 0.0
                        echo = max(0.0, speed + noise)
                        state = module.Sample(t, -distance, 0.0, -grade * distance,
                                              0.0, -echo, echo, module.Gear.R)
                        command = drive.update(state, target, module.Gear.R)
                        self.assertIsNone(drive.fault)
                        self.assertEqual(command.throttle * command.brake, 0.0)
                        response = -math.expm1(-dt / lag)
                        brake += response * (command.brake - brake)
                        throttle += response * (command.throttle - throttle)
                        drag = 0.26 if speed == 0.0 else 0.15 + 0.065 * speed
                        next_speed = max(0.0, speed + dt * (
                            gravity + 160 * throttle - gain * brake - drag))
                        peak = max(peak, abs(next_speed - speed) / dt)
                        distance += 0.5 * (speed + next_speed) * dt
                        speed = next_speed
                        if t >= 12.0:
                            speeds.append(speed)
                            brakes.append(command.brake)
                    self.assertLess(abs(sum(speeds) / len(speeds) - target), 0.06)
                    self.assertLess(max(speeds) - min(speeds), 0.06)
                    self.assertGreater(min(brakes), 0.0)
                    self.assertLess(peak, 3.0)


class SlopeUphillLaunchTest(unittest.TestCase):
    """上坡 D 挡起步：制动保持→油门叠加以压住重力→平缓松刹。"""

    def test_confirmed_drive_starts_at_grade_throttle_even_with_zero_dt(self):
        module = load_module(get_spec("斜坡泊车"), "longitudinal")
        for grade, expected in ((.08, .0103), (.14, .0139), (.181, .0164), (.23, .0180)):
            with self.subTest(grade=grade):
                # 沿 y 轴上坡，横坡不能被算入起步油门。
                drive = module.SlopeDrive((.04, grade))
                sample = module.Sample(0., 0., 0., 0., math.pi/2, 0., 0., module.Gear.D, 0.)
                first = drive.update(sample, 4.3, module.Gear.D, assist_uphill=True)
                self.assertAlmostEqual(first.throttle, expected, delta=.00006)
                self.assertGreaterEqual(first.brake, .08)
                self.assertLessEqual(first.brake, .10)
                waiting = drive.update(replace(sample, t=.05), 4.3, module.Gear.D, assist_uphill=True)
                self.assertEqual(waiting.throttle, first.throttle)
                self.assertEqual(waiting.brake, first.brake)
        for grade, target, speed in ((0., 4.3, 0.), (-.181, 4.3, 0.), (.181, 0., 0.), (.181, 4.3, .5)):
            drive = module.SlopeDrive((0., grade))
            state = replace(sample, speed=speed, signed_speed=speed)
            self.assertEqual(drive.update(state, target, module.Gear.D, assist_uphill=True).throttle, 0.)

    def test_slow_drift_keeps_confirmed_torque_but_persistent_rollback_locks(self):
        module = load_module(get_spec("斜坡泊车"), "longitudinal")
        drive = module.SlopeDrive((.181, 0.))
        # 强制重放持续后退的轨迹。即使给了动力仍在后溜时，最终保护不能被绕过。
        echo, previous_brake = 0., .08
        reinforced = False
        for i in range(45):
            x = -.0245 * i / 30
            sample = module.Sample(i/30, x, 0., .181*x, 0., -.0245, .0245, module.Gear.D, echo)
            cmd = drive.update(sample, 4.3, module.Gear.D, assist_uphill=True)
            self.assertLessEqual(cmd.brake, .10)
            if drive.fault:
                self.assertGreaterEqual(-x, .035)
                self.assertEqual(cmd.throttle, 0.)
                self.assertEqual(cmd.gear, module.Gear.P)
                break
            self.assertGreater(cmd.throttle, 0.)
            if cmd.phase == "坡道起步防溜补压":
                self.assertLessEqual(cmd.throttle, echo)
                self.assertGreater(cmd.brake, previous_brake)
                reinforced = True
            echo, previous_brake = cmd.throttle, cmd.brake
        self.assertTrue(reinforced)
        self.assertTrue(drive.park_latched)

    def test_waits_for_throttle_echo_and_actual_forward_travel(self):
        module = load_module(get_spec("斜坡泊车"), "longitudinal")
        drive = module.SlopeDrive((.181, 0.))

        def step(i, echo, x=0., speed=.09):
            sample = module.Sample(i*.04, x, 0., .181*x, 0., speed, speed, module.Gear.D, echo)
            return drive.update(sample, 4.3, module.Gear.D, assist_uphill=True)

        # 原地速度回显略高于 0.08，仍须走带刹坡起；零回显不能触发计时松刹。
        for i in range(40):
            cmd = step(i, 0.)
            self.assertGreaterEqual(cmd.brake, .079)
            self.assertLessEqual(cmd.brake, .10)
        self.assertAlmostEqual(cmd.throttle, .0164, delta=.00006)
        for i in range(40, 60):
            previous = cmd
            cmd = step(i, previous.throttle)
            self.assertLessEqual(previous.brake - cmd.brake, .00601)
            self.assertGreaterEqual(cmd.brake, .018)
        self.assertAlmostEqual(cmd.brake, .018)
        self.assertGreaterEqual(step(60, None).brake, .08)
        for i in range(61, 82):
            cmd = step(i, cmd.throttle)
        self.assertAlmostEqual(cmd.brake, .018)
        self.assertFalse(drive.motion_established)
        for i in range(82, 100):
            cmd = step(i, cmd.throttle, (i-81)*.012, .30)
            self.assertGreater(cmd.throttle, 0.)
        self.assertTrue(drive.motion_established)
        self.assertFalse(drive.hill_active)
        self.assertEqual(cmd.brake, 0.)
        self.assertIsNone(drive.fault)

    def test_uphill_launch_holds_brake_then_overlaps_throttle(self) -> None:
        module = load_module(get_spec("斜坡泊车"), "longitudinal")
        grade = math.tan(math.radians(10.3))
        drive = module.SlopeDrive((grade, 0.0))
        t = 0.0
        held = overlapped = False
        for _ in range(120):
            t += 0.05
            state = module.Sample(t, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, module.Gear.D)
            command = drive.update(state, 0.5, module.Gear.D, assist_uphill=True)
            if command.phase == "制动确认挡位" and command.brake > 0.0:
                held = True
            if command.throttle > 0.0 and command.brake > 0.0:
                overlapped = True
        # 低速禁刹规则不得在上坡起步窗口里把保持制动清掉。
        self.assertTrue(held)
        self.assertTrue(overlapped)
        self.assertIsNone(drive.fault)

    def test_controller_enables_uphill_assist_only_for_forward_drive(self) -> None:
        controller_module = load_module(get_spec("斜坡泊车"), "controller")
        longitudinal = load_module(get_spec("斜坡泊车"), "longitudinal")
        controller = object.__new__(controller_module.ParkingController)
        seen = []

        def fake_update(state, target, gear, assist_uphill=False, full_hold=False):
            seen.append(assist_uphill)
            return longitudinal.Pedals(gear)

        controller.drive = SimpleNamespace(update=fake_update, fault=None)
        controller.steering = 0.0
        controller.remaining = 1.0
        controller.phase = "驶向停位点"
        controller.command = None
        controller.fault = None

        controller._send(None, 0.05, 0.5, longitudinal.Gear.D, 0.0)
        controller._send(None, 0.05, 0.0, longitudinal.Gear.D, 0.0)
        controller._send(None, 0.05, 0.5, longitudinal.Gear.R, 0.0)
        self.assertEqual(seen, [True, False, False])


class SlopeUphillStopTest(unittest.TestCase):
    """上坡停车末段：D 挡残余扭矩/蠕行让车继续加速时必须闭环补压。"""

    def test_stop_cuts_throttle_and_brakes_against_uphill_creep(self) -> None:
        module = load_module(get_spec("斜坡泊车"), "longitudinal")
        grade = math.tan(math.radians(10.0))
        drive = module.SlopeDrive((grade, 0.0))
        t = x = v = 0.0

        def step(target):
            nonlocal t, x
            t += 0.05
            state = module.Sample(t, x, 0.0, grade * x, 0.0, v, v, module.Gear.D)
            command = drive.update(state, target, module.Gear.D,
                                   assist_uphill=target > 0.0)
            x += v * 0.05
            return command

        for _ in range(12):
            step(0.0)
        for _ in range(80):
            v = min(0.6, v + 0.02)
            step(0.6)
        self.assertGreater(drive.pedal, 0.0)  # 已有正向油门

        # 目标切 0 后模拟平台蠕行使车速继续上升。
        first = step(0.0)
        self.assertEqual(first.throttle, 0.0)  # 油门必须当帧归零
        self.assertEqual(first.brake, 0.0)     # 不与油门同帧叠加
        for _ in range(6):
            v += 0.05
            command = step(0.0)
        self.assertEqual(command.throttle, 0.0)
        # 旧实现只有随速度衰减的上坡前馈，车速升高后制动只剩约 0.002。
        self.assertGreater(command.brake, 0.03)
        self.assertGreater(drive.stop_brake_trim, 0.0)


class RunnerStateTest(unittest.TestCase):
    def test_crossroad_ramp_preview_does_not_block_first_moving_frame(self) -> None:
        from aic_algo.core import runner

        route = tuple(_point(x, 0.) for x in (0., 284., 285., 440.))
        static = SimpleNamespace(route=route, roads=(SimpleNamespace(lanes=()),), sub_scenes=(
            SimpleNamespace(name="十字路口通行", start_point=route[0], end_point=route[1]),
            SimpleNamespace(name="匝道行驶", start_point=route[2], end_point=route[3]),
        ))
        message = self._message(10.75)
        message.main_vehicle.length = 4.814
        message.scene_status = _message("十字路口通行", 0.0).scene_status
        message.obstacles = message.traffic_light_groups = ()
        sent, builds = [], []
        from aic_algo.core import dispatcher
        prepare = dispatcher._prepare_task_road_curve

        def record(spec, *args, **kwargs):
            builds.append(spec.package)
            return prepare(spec, *args, **kwargs)

        def frames():
            self.assertEqual(builds, ["ramp_drive"])
            yield message, None

        api = SimpleNamespace(connect=lambda: None, get_scene_static_data=lambda: static,
                              main_loop=frames, set_vehicle_control=sent.append)
        gears = SimpleNamespace(DRIVE="D", PARKING="P", REVERSE="R", NEUTRAL="N")
        sdk = SimpleNamespace(GearMode=gears, SceneAPI=lambda: api, VehicleControl=SimpleNamespace)
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, {"metacar": sdk}), \
                mock.patch.object(runner, "LOG_DIR", Path(directory)), \
                mock.patch.object(dispatcher, "_prepare_task_road_curve", record):
            self.assertEqual(runner.run_metacar(cruise_speed_kmh=55.), 0)
        self.assertEqual(builds, ["ramp_drive"])
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0].brake, 0.0)

    def test_runner_plans_opening_bend_before_ready_and_checks_vehicle_size(self) -> None:
        from aic_algo.core import runner

        route = tuple(_point(x, 0.0) for x in range(160))
        static = SimpleNamespace(
            route=route, roads=(SimpleNamespace(lanes=()),),
            sub_scenes=tuple(SimpleNamespace(name=name, start_point=route[a], end_point=route[b])
                             for name, a, b in (("连续转弯", 0, 80), ("车辆直行", 81, 110),
                                                ("环岛驶入、驶出", 111, 159))),
        )
        for length in (4.814, 4.95):
            with self.subTest(length=length), tempfile.TemporaryDirectory() as directory:
                message = self._message(0.0)
                message.main_vehicle.length = length
                message.scene_status = _message("连续转弯", 0.0).scene_status
                sent = []
                planned = []
                prepare = ContinuousDispatcher.prepare_opening_bend

                def record(dispatcher, scene):
                    prepare(dispatcher, scene)
                    planned.append(dispatcher)

                def frames():
                    self.assertEqual(len(planned), 1)
                    self.assertIsNone(planned[0].session)
                    self.assertEqual({key[0] for key in planned[0].prepared_curves},
                                     {"continuous_turn", "roundabout"})
                    yield message, None

                api = SimpleNamespace(connect=lambda: None, get_scene_static_data=lambda: static,
                                      main_loop=frames, set_vehicle_control=sent.append)
                gears = SimpleNamespace(DRIVE="D", PARKING="P", REVERSE="R", NEUTRAL="N")
                sdk = SimpleNamespace(GearMode=gears, SceneAPI=lambda: api, VehicleControl=SimpleNamespace)
                with mock.patch.dict(sys.modules, {"metacar": sdk}), \
                        mock.patch.object(runner, "LOG_DIR", Path(directory)), \
                        mock.patch.object(ContinuousDispatcher, "prepare_opening_bend", record):
                    self.assertEqual(runner.run_metacar(cruise_speed_kmh=55.0), 0)
                self.assertEqual(len(sent), 1)
                self.assertAlmostEqual(sent[0].throttle, 0.0050)
                self.assertEqual(sent[0].brake, 0.0)
                if length == 4.814:
                    plan = planned[0].prepared_curves[("continuous_turn", (0., 0.), (80., 0.))]
                    self.assertIs(planned[0].session.adapter.controller.plan, plan)
                else:
                    self.assertIsNone(planned[0].session)

    def test_runner_limits_error_brake_while_stopped(self) -> None:
        from aic_algo.core import runner

        sent = []
        gear_mode = SimpleNamespace(DRIVE="DRIVE", PARKING="PARKING")
        frames = (
            SimpleNamespace(scene_status=SimpleNamespace(used_time=math.nan),
                            main_vehicle=SimpleNamespace(speed=0.0, gear=gear_mode.DRIVE)),
            SimpleNamespace(scene_status=SimpleNamespace(used_time=0.05),
                            main_vehicle=SimpleNamespace(speed=0.0, gear=gear_mode.DRIVE)),
            SimpleNamespace(scene_status=SimpleNamespace(used_time=0.10),
                            main_vehicle=SimpleNamespace(speed=0.0, gear=gear_mode.PARKING)),
        )

        def loop():
            yield from ((frame, None) for frame in frames)

        api = SimpleNamespace(connect=lambda: None, get_scene_static_data=lambda: _static(()),
                              main_loop=loop, set_vehicle_control=sent.append)
        sdk = SimpleNamespace(GearMode=gear_mode, SceneAPI=lambda: api, VehicleControl=SimpleNamespace)
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.dict(sys.modules, {"metacar": sdk}), mock.patch.object(runner, "LOG_DIR", Path(directory)):
                self.assertEqual(runner.run_metacar(), 0)
        self.assertEqual([control.brake for control in sent], [0.10, 0.10, 0.0])

    """平台状态解析：车速幅值取主车回显，位姿速度只用于判方向。"""

    def _message(self, speed, vel_x=0.0, vel_y=0.0, yaw_deg=0.0,
                 gear_name="DRIVE"):
        return SimpleNamespace(
            pose_gnss=SimpleNamespace(
                pos_x=0.0, pos_y=0.0, pos_z=0.0, ori_z=-yaw_deg,
                vel_x=vel_x, vel_y=vel_y, vel_z=0.0,
            ),
            main_vehicle=SimpleNamespace(
                speed=speed, length=4.81, width=2.18,
                gear=SimpleNamespace(name=gear_name),
            ),
        )

    def test_speed_magnitude_uses_vehicle_echo_not_noisy_pose_velocity(self) -> None:
        # 倒车时 GNSS 位姿速度可能与实际车速不一致；幅值必须以主车速度
        # 为准，否则泊车控制器会误以为车已停稳并带速换挡。
        state = runner_state(self._message(-1.8, vel_x=0.1, vel_y=0.0))
        self.assertAlmostEqual(state.speed_mps, 1.8)
        self.assertAlmostEqual(abs(state.signed_speed_mps), 1.8)

    def test_reverse_gear_sets_sign_when_pose_velocity_is_zero(self) -> None:
        state = runner_state(self._message(-1.2, gear_name="REVERSE"))
        self.assertAlmostEqual(state.signed_speed_mps, -1.2)

    def test_pose_velocity_is_only_a_fallback_for_zero_vehicle_speed(self) -> None:
        state = runner_state(self._message(0.0, vel_x=0.8, vel_y=0.0))
        self.assertAlmostEqual(state.speed_mps, 0.8)
        self.assertAlmostEqual(state.signed_speed_mps, 0.8)


class ParkingLaunchTest(unittest.TestCase):
    def test_parking_creep_target_enters_launch_limiter(self) -> None:
        """泊车蠕行目标低于普通起步阈值，也必须受起步限幅。"""
        for name in ("平行车道泊车", "异形车道泊车"):
            with self.subTest(task=name):
                drive = load_module(get_spec(name), "drive")
                tracker = drive.PedalTracker()
                throttle, brake = tracker.update(0.28, 0.0, 0.05)
                self.assertEqual(throttle, 0.0)
                self.assertEqual(brake, 0.0)
                self.assertEqual(tracker.phase, "起步")
                for _ in range(40):
                    throttle, brake = tracker.update(0.28, 0.0, 0.05)
                self.assertLessEqual(throttle, 0.03)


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


class HillTransitionTest(unittest.TestCase):
    def test_junction_counts_connection_distance_before_nominal_start(self):
        from aic_algo.tasks.junction.controller import ObservedVehicle

        name = "丁字路口通行"
        dispatcher = self.parked(name, gap=80.)
        msg = _message(name, 0.)
        msg.obstacles = ()
        dispatcher.update(replace(_state(20.), z=5.), msg, 0.)
        controller = dispatcher.session.adapter.controller
        self.assertAlmostEqual(dispatcher.session.element.start[0], 100.)
        self.assertIs(dispatcher.session.hill_transition.plan, controller.curve_plan)
        # 自车还在接续路段。名义起点后 10 m 的车辆不应被误算成仅距自车 10 m。
        distant = ObservedVehicle(2, 110., 0., 0., 0., 0., 4.6, 1.8)
        state = _state(45., speed=5.)
        cmd = controller.update(state, 1., 1/30, (distant,), gear_echo="D")
        self.assertAlmostEqual(controller.last_station, 25., delta=.05)
        self.assertGreater(cmd.target_speed_mps, 0.)
        near = replace(distant, x=55.)
        cmd = controller.update(state, 1.04, .04, (near,), gear_echo="D")
        self.assertEqual(cmd.throttle, 0.)
        self.assertGreater(cmd.brake, 0.)
        self.assertEqual(cmd.target_speed_mps, 0.)

    def test_junction_rolling_turn_keeps_torque_across_low_speed_threshold(self):
        from aic_algo.tasks.junction.drive import PedalTracker

        tracker = PedalTracker()
        tracker.resync(.0244, 2.406)
        tracker.standing_start = None
        tracker.previous_rolling_speed = 2.406
        tracker.accel_filtered = -1.
        tracker.last_target = 2.9
        tracker.low_speed_control_active = False
        previous = .0244
        for v in (2.373, 2.340, 2.295, 2.252):
            tracker.prepare_turn(.75, -.18, v, 3., False)
            throttle, brake = tracker.update(3., v, 1/30)
            self.assertEqual(brake, 0.)
            self.assertGreaterEqual(throttle, previous)
            self.assertLessEqual(throttle - previous, .040/30 + 1e-9)
            previous = throttle
        tracker.stop_or_yield = True
        tracker.prepare_turn(.75, -.18, v, 0., True)
        throttle, brake = tracker.update(0., v, 1/30, 4.5, brake_only=True)
        self.assertFalse(tracker.rolling_turn)
        self.assertEqual(throttle, 0.)
        self.assertGreater(brake, 0.)

    def test_junction_turn_restart_requires_throttle_echo_and_stops_for_conflict(self):
        from aic_algo.tasks.junction.drive import PedalTracker

        tracker = PedalTracker()
        tracker.resync(.0044, 0.)
        tracker.standing_start = None
        tracker.stall_time = .30
        echo = 0.
        for i in range(230):
            tracker.prepare_turn(.21, -.05, 0., 3., False)
            cmd = tracker.start_from_rest(progress_m=10., speed=0., target_speed=3.,
                                          elapsed_s=i/30, gear_echo="D", brake_echo=0.,
                                          throttle_echo=echo)
            self.assertIsNotNone(cmd)
            if i < 50:
                self.assertLessEqual(cmd[0], .0045)
            else:
                echo = round(cmd[0], 3)
            self.assertLessEqual(cmd[0], .012)
        self.assertGreater(cmd[0], .007)
        tracker.prepare_turn(.21, -.05, 0., 0., True)
        self.assertIsNone(tracker.start_from_rest(progress_m=10., speed=0., target_speed=0.,
                                                 elapsed_s=8., gear_echo="D", brake_echo=0.,
                                                 throttle_echo=echo))

    def test_junction_parallel_traffic_cut_in_and_clear_while_rolling(self):
        from aic_algo.tasks.junction.controller import ObservedVehicle

        name = "丁字路口通行"
        controller = build_adapter(get_spec(name), _context(name, end=(150., 0.))).controller
        state = _state(10., speed=5.)
        other = ObservedVehicle(2, 12., 3.4, 0., 1., 0., 4.6, 1.9)
        dt = 1/30
        cmd = controller.update(state, 0., dt, (other,), gear_echo="D")
        self.assertGreater(cmd.target_speed_mps, 0.)
        self.assertEqual(cmd.brake, 0.)
        for i in range(1, 8):
            cmd = controller.update(state, i*dt, dt, (replace(other, vy_mps=-2.),),
                                    gear_echo="D", brake_echo=cmd.brake)
            self.assertEqual(cmd.throttle, 0.)
            self.assertGreater(cmd.brake, 0.)
            self.assertLessEqual(cmd.brake, .08)
        cmd = controller.update(state, 8*dt, dt, (), gear_echo="D", brake_echo=cmd.brake)
        self.assertEqual((cmd.throttle, cmd.brake), (0., 0.))
        self.assertGreaterEqual(cmd.target_speed_mps, state.speed_mps)
        cmd = controller.update(state, 9*dt, dt, (), gear_echo="D", brake_echo=0.)
        self.assertGreater(cmd.throttle, 0.)
        # 持续危险且车速没有降低，不能一直限在接触制动时的力度。
        for i in range(10, 24):
            cmd = controller.update(state, i*dt, dt, (replace(other, y=0.),), gear_echo="D")
        self.assertGreater(cmd.brake, .08)

    def test_junction_restarts_after_rolling_pedal_stalls_with_rounded_echo(self):
        from aic_algo.tasks.junction.controller import ObservedVehicle

        name = "丁字路口通行"
        controller = build_adapter(get_spec(name), _context(name, end=(150., 0.))).controller
        tracker = controller.tracker
        tracker.standing_start = None
        tracker.resync(.0044, .002)
        tracker.stall_time = .30
        dt, echo, x, v = 1/30, .004, 10., 0.
        for i in range(240):
            cmd = controller.update(_state(x, speed=max(v, .002)), i*dt, dt,
                                    gear_echo="D", brake_echo=0., throttle_echo=echo)
            self.assertLessEqual(cmd.throttle, .007)
            echo = round(cmd.throttle, 3)
            if echo >= .006 or v > 0.:
                v += .55 * dt
                x += v * dt
            if x > 10.1 and tracker.standing_start is None:
                break
        self.assertGreater(x, 10.1)
        self.assertIsNone(tracker.standing_start)
        obstacle = ObservedVehicle(2, x+4., 0., 0., 0., 0., 4.6, 1.9)
        cmd = controller.update(_state(x, speed=v), (i+1)*dt, dt, (obstacle,), gear_echo="D")
        self.assertEqual(cmd.throttle, 0.)
        self.assertGreater(cmd.brake, 0.)

    def test_gear_loss_rearms_hill_start_and_frame_gap_keeps_rollback_lock(self):
        dispatcher = self.parked()
        msg = _message("车辆直行", 0.)
        state = replace(_state(20.), z=5.)
        ego = msg.main_vehicle
        ego.brake, ego.throttle = .08, 0.
        for i in range(28):
            cmd = dispatcher.update(state, msg, i*.05)
            ego.brake, ego.throttle = cmd.brake, cmd.throttle
        self.assertGreater(cmd.throttle, .01)
        ego.gear, ego.brake, ego.throttle = "PARKING", 1., 0.
        self.assertEqual(dispatcher.update(state, msg, 1.40).throttle, 0.)
        ego.gear = "DRIVE"
        self.assertEqual(dispatcher.update(state, msg, 1.45).throttle, 0.)
        ego.brake = .08
        cmd = dispatcher.update(state, msg, 1.50)
        # 驻车制动释放后立即给油，不能因踏板回显迟到而重新施加制动。
        self.assertAlmostEqual(cmd.throttle, .01649, delta=.00001)
        self.assertEqual(cmd.brake, 0.)
        transition = dispatcher.session.hill_transition
        for i in range(1, 10):
            previous = cmd.throttle
            cmd = dispatcher.update(state, msg, 1.50 + .05*i)
            self.assertEqual(cmd.throttle, previous)
            self.assertEqual(cmd.brake, 0.)
        transition.drive.fault = "检测到反向溜车，锁定制动"
        cmd = dispatcher.update(state, msg, 2.75)
        self.assertEqual(cmd.throttle, 0.)
        self.assertIn("溜车", cmd.phase)
        self.assertTrue(transition.drive.fault)

    def test_uphill_cruise_brake_cannot_interrupt_launch_but_stops_can(self):
        for reason in ("停车", "紧急制动", "让行", "障碍物", "强制动", "无目标制动"):
            with self.subTest(reason=reason):
                dispatcher = self.parked()
                msg = _message("车辆直行", 0.)
                state = replace(_state(20.), z=5.)
                ego = msg.main_vehicle
                ego.throttle, ego.brake = 0., .08
                dispatcher.update(state, msg, 0.)
                transition = dispatcher.session.hill_transition
                tracker = SimpleNamespace(emergency_braking=False, stop_or_yield=False)
                cruise = Command(brake=0., target_speed_mps=4.3, phase="巡航")
                for i in range(1, 32):
                    cmd = transition.apply(cruise, state, .05*i, "D", ego, tracker)
                    ego.throttle, ego.brake = cmd.throttle, cmd.brake
                self.assertAlmostEqual(cmd.brake, .018)
                for i, brake in enumerate((.045, 0., .017), start=32):
                    cmd = transition.apply(replace(cruise, brake=brake), state, .05*i, "D", ego, tracker)
                    self.assertGreater(cmd.throttle, 0.)
                    self.assertAlmostEqual(cmd.brake, .018)
                    ego.throttle, ego.brake = cmd.throttle, cmd.brake
                tracker.emergency_braking = reason == "紧急制动"
                tracker.stop_or_yield = reason == "让行"
                transition.obstacle_limited = reason == "障碍物"
                target = {"停车": 0., "无目标制动": None}.get(reason, 4.3)
                priority = Command(brake=.09 if reason == "强制动" else .045, target_speed_mps=target)
                cmd = transition.apply(priority, state, 1.75, "D", ego, tracker)
                self.assertEqual(cmd.throttle, 0.)
                self.assertGreaterEqual(cmd.brake, priority.brake)
                self.assertFalse(transition.drive.hill_active)

    def test_crest_preview_requires_valid_local_elevations(self):
        dispatcher = self.parked()
        dispatcher.update(replace(_state(20.), z=5.), _message("车辆直行", 0.), 0.)
        transition = dispatcher.session.hill_transition
        transition.route = tuple(_point(x, 0., 5. + .18 * min(10., x-20.)) for x in range(20, 36))
        transition.grade_index = 0
        self.assertAlmostEqual(transition._preview_gradient(_state(26., speed=4.)), .18)
        self.assertLess(transition._preview_gradient(_state(29.9, speed=4.)), .06)
        self.assertAlmostEqual(transition._preview_gradient(_state(31., speed=4.)), 0.)
        self.assertIsNone(transition._preview_gradient(_state(31., y=7., speed=4.)))
        transition.route[11].z = None
        self.assertIsNone(transition._preview_gradient(_state(31., speed=4.)))
        self.assertAlmostEqual(math.tan(transition.drive.grade_rad), .18)

    def test_slope_release_with_gravity_and_delayed_pedals(self):
        dt = 1 / 30
        for grade in (-.18, .18):
            with self.subTest(grade=grade):
                dispatcher = self.parked(grade=grade)
                pending = deque([(0., .08)] * 3)
                x, speed = 20., 0.
                for i in range(500):
                    throttle, brake = pending.popleft()
                    z = 5. + min(x - 20., 10.) * grade
                    state = replace(_state(x, speed=abs(speed)), signed_speed_mps=speed, z=z)
                    msg = _message("车辆直行", i*dt)
                    msg.main_vehicle.gear = "PARKING" if i < 18 else "DRIVE"
                    msg.main_vehicle.brake = 1. if i < 18 else brake
                    msg.main_vehicle.throttle = throttle
                    cmd = dispatcher.update(state, msg, i*dt)
                    if dispatcher.session.hill_transition.released_at is not None:
                        break
                    pending.append((cmd.throttle, cmd.brake))
                    gravity = 9.81 * math.sin(math.atan(grade)) if x < 30. else 0.
                    v = speed + (throttle * 160. - gravity) * dt
                    drag = .15 + .065 * abs(speed)
                    new_speed = math.copysign(max(0., abs(v) - (brake * 40. + drag) * dt), v)
                    self.assertLess(abs(new_speed - speed) / dt, 5.)
                    if grade > 0 and x < 29.:
                        self.assertGreaterEqual(new_speed, 0.)
                        if speed > .1:
                            self.assertGreater(cmd.throttle, 0.)
                    speed = new_speed
                    x += speed * dt
                    self.assertGreaterEqual(x, 19.98)
                self.assertGreater(x, 30.)
                self.assertIsNotNone(dispatcher.session.hill_transition.released_at)

    def test_rollback_is_detected_from_position_even_if_reported_speed_is_positive(self):
        dispatcher = self.parked()
        message = _message("车辆直行", 0.)
        for i in range(10):
            state = replace(_state(20. - .012*i, speed=.24), z=5.-.012*i*.18)
            cmd = dispatcher.update(state, message, i*.05)
            self.assertEqual((cmd.throttle, cmd.steering), (0., 0.))
            self.assertGreater(cmd.brake, 0.)
        drive = dispatcher.session.hill_transition.drive
        self.assertLess(drive.position_speed, 0.)
        self.assertGreater(drive.rollback_m, .09)

    def parked(self, name="车辆直行", gap=45., grade=0.18):
        a, b = _point(0, 0), _point(20, 0, 5)
        c, d = _point(20 + gap, 0, 5 + 10 * grade), _point(240, 0, 5 + 10 * grade)
        scenes = (SimpleNamespace(name="上下坡驻车", start_point=a, end_point=b),
                  SimpleNamespace(name=name, start_point=c, end_point=d))
        route = (a, b, _point(25, 0, 5 + 5 * grade), _point(30, 0, 5 + 10 * grade), d)
        dispatcher = ContinuousDispatcher(SimpleNamespace(roads=(), route=route, sub_scenes=scenes),
                                          SimpleNamespace(length=4.81, width=2.18), cruise_speed_kmh=30.)
        for i in range(5):
            cmd = dispatcher.update(replace(_state(20), z=5.), _message("上下坡驻车", i*.05), i*.05)
        self.assertEqual(cmd.gear, "P")
        return dispatcher

    def test_delayed_park_echo_and_crest_transfer(self):
        for name in ("车辆直行", "连续转弯", "车辆跟随"):
            with self.subTest(name=name):
                dispatcher = self.parked(name)
                throttles = []
                for i in range(350):
                    t = i * .05
                    message = _message(name, t)
                    message.obstacles = ()
                    message.main_vehicle.gear = "PARKING" if i < 14 else "DRIVE"
                    message.main_vehicle.brake = 1.0 if i < 16 else 0.0
                    advance = max(0., t - 2.0)
                    speed = min(4., advance)
                    x = 20. + .5 * speed**2 + max(0., advance - 4.) * 4.
                    state = replace(_state(x, speed=speed), z=5. + min(x-20., 10.) * .18)
                    cmd = dispatcher.update(state, message, t)
                    if i < 16:
                        self.assertEqual((cmd.gear, cmd.throttle, cmd.steering), ("D", 0., 0.))
                        self.assertGreaterEqual(cmd.brake, .05)
                    if not speed:
                        self.assertLessEqual(cmd.brake, .10)
                        throttles.append(cmd.throttle)
                    if 23 < x < 29:
                        self.assertIsNone(dispatcher.session.hill_transition.released_at)
                    if 45 < x < 60:
                        self.assertIsNotNone(dispatcher.session.hill_transition.released_at)
                    self.assertLess(abs(cmd.steering), .1)
                self.assertGreater(max(throttles), .01)
                self.assertIsNone(dispatcher.session.hill_transition)

    def test_slope_stop_request_wins_and_teleport_skips_transition(self):
        dispatcher = self.parked()
        message = _message("车辆直行", 0.)
        state = replace(_state(20), z=5.)
        dispatcher.update(state, message, 0.)
        with mock.patch.object(dispatcher.session.adapter, "update",
                               return_value=Command(brake=.35, target_speed_mps=0.)):
            for i in range(1, 25):
                cmd = dispatcher.update(state, message, i*.05)
                self.assertEqual((cmd.throttle, cmd.brake), (0., .10))
        dispatcher = self.parked()
        dispatcher.update(_state(65), message, 0.)
        self.assertIsNone(dispatcher.session.hill_transition)

    def test_gap_lead_blocks_release(self):
        dispatcher = self.parked()
        message = _message("车辆直行", 0.)
        message.obstacles = (SimpleNamespace(id=2, pos_x=28., pos_y=0., ori_z=0.,
                                            vel_x=0., vel_y=0., length=4.8, width=2.),)
        for i in range(30):
            cmd = dispatcher.update(replace(_state(20), z=5.), message, i*.05)
            self.assertEqual(cmd.throttle, 0.)
            self.assertGreater(cmd.brake, 0.)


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
    def test_road_travel_heading_detects_inward_velocity_at_the_roundabout(self) -> None:
        dispatcher = ContinuousDispatcher(SimpleNamespace(), SimpleNamespace())
        dispatcher.previous_xy = (0.0, 0.0)
        dispatcher.previous_yaw = -0.30
        course, speed, dt = -0.42, 5.6, 1.0 / 30
        state = _state(speed * dt * math.cos(course), speed * dt * math.sin(course),
                       -0.32, speed)
        filtered = dispatcher._road_travel_heading(state, dt, "DRIVE")
        self.assertAlmostEqual(filtered.travel_yaw_rad, -0.32 + (dt / 0.10) * -0.11)
        self.assertIsNone(dispatcher._road_travel_heading(state, dt, "REVERSE").travel_yaw_rad)
    def test_platform_clock_reset_keeps_rolling_throttle_and_plans_from_entry_speed(self) -> None:
        route = tuple(_point(x, 0.0) for x in (0.0, 100.0, 200.0))
        static = SimpleNamespace(route=route, roads=(), sub_scenes=(
            SimpleNamespace(name="车辆变道", start_point=route[0], end_point=route[1]),
            SimpleNamespace(name="车辆直行", start_point=route[1], end_point=route[2]),
        ))
        dispatcher = ContinuousDispatcher(
            static, SimpleNamespace(length=4.81, width=2.18), cruise_speed_kmh=45.0,
        )
        speed = 8.3
        for frame in range(48):
            t = 20.0 + frame / 30
            x = 99.8 - (47 - frame) * speed / 30
            previous = dispatcher.update(_state(x, speed=speed), _message("车辆变道", t), t)
        self.assertGreater(previous.throttle, 0.03)
        message = _message("车辆直行", 0.0)
        message.main_vehicle.throttle = previous.throttle
        message.main_vehicle.brake = 0.0
        first = dispatcher.update(_state(100.08, speed=speed), message, 0.0)
        self.assertIn("带速接管", first.phase)
        self.assertAlmostEqual(first.target_speed_mps, speed + 0.45)
        self.assertGreater(first.throttle, 0.03)
        self.assertEqual(first.brake, 0.0)
        continued = dispatcher.update(_state(100.91, speed=speed), _message("车辆直行", 0.1), 0.1)
        self.assertAlmostEqual(continued.target_speed_mps,
                               first.target_speed_mps + 0.1 * ROAD_ROLLING_ACCEL_MPS2)

    def test_running_handoff_seeds_new_controller_and_respects_lower_target(self) -> None:
        names = ("车辆变道", "车辆直行", "车辆停止")
        ends = (100., 200., 210.)
        route = tuple(_point(x, 0.0) for x in (0., *ends))
        static = SimpleNamespace(
            route=route, roads=(),
            sub_scenes=tuple(
                SimpleNamespace(name=name, start_point=start, end_point=end)
                for name, start, end in zip(names, route, route[1:])
            ),
        )
        dispatcher = ContinuousDispatcher(
            static, SimpleNamespace(length=4.81, width=2.18), cruise_speed_kmh=45.0,
        )

        def update(name, x, t, throttle_echo=0.0):
            message = _message(name, t)
            message.main_vehicle.gear = "DRIVE"
            message.main_vehicle.speed = 8.0
            message.main_vehicle.throttle = throttle_echo
            message.main_vehicle.brake = 0.0
            return dispatcher.update(_state(x, speed=8.0), message, t)

        for frame in range(49):
            previous = update(names[0], 87.0 + frame * 8 / 30, frame / 30)
        self.assertGreater(previous.throttle, 0.025)
        handed = update(names[1], 100.0, 49 / 30, previous.throttle)
        self.assertGreater(handed.throttle, 0.025)
        self.assertEqual(handed.brake, 0.0)

        approach = update(names[1], 199.8, 2.0)
        self.assertLess(approach.target_speed_mps, 6.0)
        self.assertEqual(approach.throttle, 0.0)
        self.assertGreater(approach.brake, 0.0)
        stop = update(names[2], 200.2, 2.03, handed.throttle)
        self.assertEqual(stop.throttle, 0.0)
        self.assertGreater(stop.brake, 0.0)

    def test_dispatcher_previews_curve_beyond_current_straight_checkpoint(self) -> None:
        route = tuple(_point(x, y) for x, y in ((0, 0), (100, 0), (110, 0), (110, -60)))
        static = SimpleNamespace(route=route, roads=(), sub_scenes=(
            SimpleNamespace(name="车辆直行", start_point=route[0], end_point=route[1]),
            SimpleNamespace(name="直角转弯", start_point=route[1], end_point=route[-1]),
        ))
        dispatcher = ContinuousDispatcher(
            static, SimpleNamespace(length=4.81, width=2.18), cruise_speed_kmh=45.0,
        )
        far = dispatcher.update(_state(10.0, speed=11.0), _message("车辆直行", 0.0), 0.0)
        near = dispatcher.update(_state(95.0, speed=11.0), _message("车辆直行", 0.05), 0.05)
        self.assertAlmostEqual(far.target_speed_mps, 45 / 3.6)
        self.assertLess(near.target_speed_mps, 7.0)
        self.assertEqual(near.throttle, 0.0)
        self.assertGreater(near.brake, 0.0)

    def test_downstream_bend_is_ready_before_the_straight_checkpoint(self) -> None:
        route = tuple(_point(x, y) for x, y in ((0, 0), (90, 0), (110, 0), (130, 12), (134, 30)))
        static = SimpleNamespace(
            route=route, roads=(SimpleNamespace(lanes=()),),
            sub_scenes=(SimpleNamespace(name="车辆直行", start_point=route[0], end_point=route[1]),
                        SimpleNamespace(name="连续转弯", start_point=route[1], end_point=route[-1])),
        )
        dispatcher = ContinuousDispatcher(static, SimpleNamespace(length=4.81, width=2.18))
        dispatcher.prepare_downstream_bends("车辆直行")
        plan = dispatcher.prepared_curves[("continuous_turn", (90., 0.), (134., 30.))]
        dispatcher.update(_state(89., speed=8.), _message("车辆直行", 0.), 0.)
        dispatcher.update(_state(90., speed=8.), _message("连续转弯", 0.1), 0.1)
        self.assertIs(dispatcher.session.adapter.controller.plan, plan)

    def test_straight_to_bend_has_no_live_roundabout_build_or_abrupt_correction(self) -> None:
        from aic_algo.core.geometry import STEERING_SPEED_LOSS

        # 检查点间隔 1 m，新参考线最初约 10 m 横移至车道中心。
        route = tuple(_point(x, 0.0 if x < 0 else min(0.37, 0.042 * x - 0.04))
                      for x in range(-52, 521))
        scenes = tuple(SimpleNamespace(name=name, start_point=_point(a, 0.), end_point=_point(b, 0.))
                       for name, a, b in (("车辆直行", -52, -1), ("连续转弯", 0, 300),
                                          ("环岛驶入、驶出", 301, 520)))
        static = SimpleNamespace(route=route, roads=(SimpleNamespace(lanes=()),), sub_scenes=scenes)
        dispatcher = ContinuousDispatcher(static, SimpleNamespace(length=4.814, width=2.18),
                                          cruise_speed_kmh=55.)
        dispatcher.prepare_downstream_bends("车辆直行")
        self.assertIn(("roundabout", (301., 0.), (520., 0.)), dispatcher.prepared_curves)
        path = dispatcher.prepared_curves[("continuous_turn", (0., 0.), (300., 0.))].path
        self.assertAlmostEqual(path.point_at(0.)[1], 0., places=4)
        self.assertAlmostEqual(path.point_at(0.)[2], 0., places=4)
        self.assertAlmostEqual(path.point_at(45.)[1], 0.37, places=3)
        dispatcher.update(_state(-1.85, speed=48.2 / 3.6), _message("车辆直行", 13.06), 13.06)
        x, y, yaw = -1.41, 0., 0.
        delay = deque([0.] * 3)  # 30 Hz，模拟 0.1 s 执行延迟
        with mock.patch.object(dispatcher, "_exit_speed", side_effect=AssertionError("切换帧重复建路")):
            for i in range(140):
                t = i / 30.
                speed = min(55 / 3.6, 48.2 / 3.6 + 1.6 * t)
                message = _message("连续转弯", t)
                message.main_vehicle.steering = delay[0]
                command = dispatcher.update(_state(x, y, yaw, speed), message, t)
                self.assertLess(abs(command.steering), 0.035)
                self.assertLess(abs(path.project(x, y).lateral_m), 0.025)
                self.assertEqual(command.brake, 0.)
                delay.append(command.steering)
                yaw += speed / 30 * math.tan(-0.70 * delay.popleft()) / (2.7 * (1 + STEERING_SPEED_LOSS * speed**2))
                x += speed / 30 * math.cos(yaw)
                y += speed / 30 * math.sin(yaw)
        self.assertIs(dispatcher.session.adapter.controller.plan.path, path)
        self.assertAlmostEqual(y, 0.37, delta=0.01)

    def test_straight_to_bend_preserves_immediate_turn_and_lane_clearance(self) -> None:
        from aic_algo.core.lane_reference import straight_to_bend

        turn = PolylinePath(((0., 0.), (8., 0.), (20., 10.), (20., 70.)))
        self.assertIs(straight_to_bend(turn, (), 2.18, 4.81, (-1., 0., 0.), 15.), turn)
        offset = PolylinePath(((0., 0.37), (70., 0.37)))
        border = SimpleNamespace(path_points=[(0., -1.15), (50., -1.15)])
        roads = (SimpleNamespace(lanes=(SimpleNamespace(right_border=border),)),)
        self.assertIs(straight_to_bend(offset, roads, 2.18, 4.81, (-1., 0., 0.), 15.), offset)

    def test_dispatcher_reuses_mapped_ramp_curve_after_handoff(self) -> None:
        arc = [(104.0 + 12.0 * math.sin(i * math.pi / 24.0),
                -12.0 * (1.0 - math.cos(i * math.pi / 24.0))) for i in range(13)]
        route = tuple(_point(x, y) for x, y in ((0.0, 0.0), (100.0, 0.0), *arc, (116.0, -70.0)))
        border = SimpleNamespace(path_points=[(0.0, 2.0), (104.0, 2.0)])
        roads = (SimpleNamespace(lanes=(SimpleNamespace(left_border=border),)),)
        static = SimpleNamespace(route=route, roads=roads, sub_scenes=(
            SimpleNamespace(name="车辆直行", start_point=route[0], end_point=route[1]),
            SimpleNamespace(name="匝道行驶", start_point=route[1], end_point=route[-1]),
        ))
        dispatcher = ContinuousDispatcher(
            static, SimpleNamespace(length=4.81, width=2.18), cruise_speed_kmh=45.0,
        )
        command = dispatcher.update(_state(99.0, speed=8.0), _message("车辆直行", 0.0), 0.0)
        self.assertLess(command.target_speed_mps, 8.0)
        plan = dispatcher.prepared_curves[("ramp_drive", (100.0, 0.0), (116.0, -70.0))]
        dispatcher.update(_state(100.0, speed=5.0), _message("匝道行驶", 0.05), 0.05)
        self.assertIs(dispatcher.session.adapter.controller.curve_plan, plan)

    def test_turn_lateral_limit_reaches_planner_and_entry_preview(self) -> None:
        route = tuple(_point(x, y) for x, y in ((0, 0), (100, 0), (112, 0), (112, -60)))
        for name in ("直角转弯", "连续转弯"):
            with self.subTest(name=name):
                static = SimpleNamespace(route=route, roads=(), sub_scenes=(
                    SimpleNamespace(name="车辆直行", start_point=route[0], end_point=route[1]),
                    SimpleNamespace(name=name, start_point=route[1], end_point=route[-1]),
                ))
                entry_limits = []
                for limit in (1.2, 1.8):
                    dispatcher = ContinuousDispatcher(
                        static, SimpleNamespace(length=4.81, width=2.18),
                        cruise_speed_kmh=45.0, curve_lateral_accel_mps2=limit,
                    )
                    dispatcher.update(_state(98.0, speed=5.0), _message("车辆直行", 0.0), 0.0)
                    entry_limits.append(dispatcher.session.exit_speed.entry_speed_mps)
                    dispatcher.update(_state(100.0, speed=5.0), _message(name, 0.05), 0.05)
                    self.assertEqual(dispatcher.session.adapter.controller.plan.settings.curve_lateral_accel_mps2,
                                     limit)
                self.assertGreater(entry_limits[1], entry_limits[0])

    def test_dispatcher_prepares_perpendicular_parking_entry_speed(self) -> None:
        route = tuple(_point(x, 0.0) for x in (0.0, 100.0, 101.0, 210.0))
        static = SimpleNamespace(route=route, roads=(), sub_scenes=(
            SimpleNamespace(name="连续转弯", start_point=route[0], end_point=route[1]),
            SimpleNamespace(name="垂直泊车", start_point=route[2], end_point=route[3]),
        ))
        dispatcher = ContinuousDispatcher(
            static, SimpleNamespace(length=4.81, width=2.18), cruise_speed_kmh=45.0,
        )
        dispatcher.update(_state(98.0, speed=5.0), _message("连续转弯", 0.0), 0.0)
        self.assertAlmostEqual(dispatcher.session.exit_speed.entry_speed_mps, 18.0 / 3.6)

    def test_short_lane_change_aligns_before_left_pass_with_delayed_steering(self) -> None:
        from aic_algo.core.geometry import STEERING_SPEED_LOSS

        # 连续场景 2 的变道段，原点移到起点，平台路线先直行再斜接检查点。
        route = tuple(_point(x, y) for x, y in (
            (-5, 4.09), (0, 4.09), (4, 4.09), (24, 0), (25, 0), (84, 0)))
        static = SimpleNamespace(route=route, roads=(), sub_scenes=(
            SimpleNamespace(name="车辆变道", start_point=_point(0, 4), end_point=route[3]),
            SimpleNamespace(name="左侧车道超车", start_point=route[4], end_point=route[5]),
        ))
        for delay in (2, 4):
            with self.subTest(delay=delay):
                dispatcher = ContinuousDispatcher(
                    static, SimpleNamespace(length=4.814, width=2.18),
                    cruise_speed_kmh=55.0, curve_lateral_accel_mps2=3.5,
                )
                dispatcher.speed_cap_run.sent = True
                x, y, yaw = -1.83, 4.21, math.radians(-1.9)
                speed, dt = 11.9 / 3.6, 1 / 30
                previous = 0.012
                pending = deque([previous] * delay)
                for frame in range(210):
                    message = _message("车辆变道", frame * dt)
                    angle = message.main_vehicle.steering = pending.popleft()
                    cmd = dispatcher.update(_state(x, y, yaw, speed), message, frame * dt)
                    self.assertLess(abs(cmd.steering - previous), 0.04)
                    self.assertLess(abs(cmd.steering), 0.38)
                    previous = cmd.steering
                    pending.append(previous)
                    # 用提速中的车速序列单独检验转向延迟与出口姿态。
                    yaw -= speed * dt * math.tan(0.7 * angle) / (2.7 * (1 + STEERING_SPEED_LOSS * speed**2))
                    x += speed * dt * math.cos(yaw)
                    y += speed * dt * math.sin(yaw)
                    speed = min(8.5, speed + dt * min(1.6, frame * dt * 0.55))
                    if x >= 23.4:
                        break
                self.assertGreaterEqual(x, 23.4)
                self.assertLess(abs(y), 0.15)
                self.assertLess(abs(math.degrees(yaw)), 2.0)
                self.assertLess(abs(previous), 0.10)
                message = _message("左侧车道超车", 0.0)
                message.obstacles = ()
                message.main_vehicle.steering = pending.popleft()
                first = dispatcher.update(_state(x, y, yaw, speed), message, 0.0)
                self.assertLess(abs(first.steering - previous), 0.10)

    def test_dispatcher_previews_bend_beyond_a_short_element(self) -> None:
        route = tuple(_point(x, y) for x, y in ((0, 0), (100, 0), (105, 0), (110, 0), (110, -60)))
        static = SimpleNamespace(route=route, roads=(), sub_scenes=(
            SimpleNamespace(name="车辆直行", start_point=route[0], end_point=route[1]),
            SimpleNamespace(name="车辆变道", start_point=route[1], end_point=route[2]),
            SimpleNamespace(name="直角转弯", start_point=route[2], end_point=route[-1]),
        ))
        dispatcher = ContinuousDispatcher(
            static, SimpleNamespace(length=4.81, width=2.18), cruise_speed_kmh=45.0,
        )
        command = dispatcher.update(_state(95.0, speed=11.0), _message("车辆直行", 0.0), 0.0)
        self.assertLess(command.target_speed_mps, 7.0)
        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)

    def test_fast_gear_mismatch_holds_current_direction_and_brakes(self) -> None:
        adapter = mock.Mock(path=None)
        adapter.update.return_value = Command(throttle=0.08, brake=0.0, gear="D")
        dispatcher = ContinuousDispatcher(
            _static(("车辆直行",)), SimpleNamespace(length=4.81, width=2.18),
            adapter_factory=lambda spec, ctx: adapter,
        )
        message = _message("车辆直行", 0.0)
        message.main_vehicle.gear = "REVERSE"
        message.main_vehicle.speed = 1.5
        command = dispatcher.update(_state(speed=1.5), message, 0.0)
        self.assertEqual((command.gear, command.throttle), ("R", 0.0))
        self.assertGreater(command.brake, 0.0)

    def test_speed_cap_shares_one_pulse_then_rearms_after_confirmed_stop_or_park(self) -> None:
        names = ("车辆直行", "匝道行驶", "辅路驶入、驶出")
        dt, pinned = 0.05, 17.2 / 3.6
        for stop_gear in ("DRIVE", "PARKING"):
            with self.subTest(stop_gear=stop_gear):
                static = SimpleNamespace(
                    route=(_point(0.0, 0.0), _point(600.0, 0.0)), roads=(),
                    sub_scenes=tuple(
                        SimpleNamespace(name=name, start_point=_point(i * 200.0, 0.0),
                                        end_point=_point((i + 1) * 200.0, 0.0))
                        for i, name in enumerate(names)
                    ),
                )
                dispatcher = ContinuousDispatcher(
                    static, SimpleNamespace(length=4.81, width=2.18), cruise_speed_kmh=28.0,
                )
                tick = 0

                def update(name, x, speed=pinned, gear="DRIVE"):
                    nonlocal tick
                    elapsed = tick * dt
                    tick += 1
                    message = _message(name, elapsed)
                    message.main_vehicle.gear = gear
                    message.main_vehicle.speed = speed
                    return dispatcher.update(_state(x, speed=speed), message, elapsed)

                first = [update(names[0], 8.0 + f * dt * pinned) for f in range(35)]
                self.assertTrue(any(c.throttle == 1.0 for c in first))
                for f in range(100):
                    command = update(names[1], 208.0 + f * dt * pinned)
                    self.assertLess(command.throttle, 1.0)

                for f in range(12):
                    update(names[1], 234.0 + f * 0.035, speed=0.0)
                self.assertTrue(dispatcher.speed_cap_run.sent)  # 零速回显但位姿仍在变化

                for _ in range(12):
                    update(names[1], 234.4, speed=0.0, gear=stop_gear)
                self.assertFalse(dispatcher.speed_cap_run.sent)

                third = [update(names[2], 408.0 + f * dt * pinned) for f in range(60)]
                self.assertTrue(any(c.throttle == 1.0 for c in third))

    def test_platform_brake_limit_uses_speed_echo_and_preserves_moving_brake(self) -> None:
        adapter = mock.Mock(path=None)
        dispatcher = ContinuousDispatcher(_static(("车辆直行",)),
                                          SimpleNamespace(length=4.81, width=2.18),
                                          adapter_factory=lambda spec, ctx: adapter)
        message = _message("车辆直行", 0.0)
        message.main_vehicle.gear = "DRIVE"
        for i, (ego_speed, gear, echo, expected) in enumerate((
            (0.0, "D", "DRIVE", 0.10), (0.08, "R", "REVERSE", 0.10),
            (1.2, "D", "DRIVE", 0.75), (0.0, "P", "PARKING", 0.0),
        )):
            with self.subTest(ego_speed=ego_speed, gear=gear):
                message.main_vehicle.speed = ego_speed
                message.main_vehicle.gear = echo
                adapter.update.return_value = Command(brake=0.75, gear=gear)
                # 即使 GNSS 或内部估计有速度，平台回显零速时上限仍须生效。
                command = dispatcher.update(_state(speed=1.2), message, i * 0.05)
                self.assertEqual(command.brake, expected)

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
        for speed in (5.0, math.inf, math.nan):
            with self.subTest(speed=speed):
                with self.assertRaises(ValueError):
                    ContinuousDispatcher(
                        _static(("车辆直行",)),
                        SimpleNamespace(length=4.81, width=2.18),
                        [(0.0, 0.0), (10.0, 0.0)], cruise_speed_kmh=speed,
                    )

    def test_road_tasks_accept_high_cruise_and_disable_fixed_lateral_limit(self) -> None:
        for name in ("车辆直行", "直角转弯", "连续转弯", "环形转弯", "匝道行驶", "环岛驶入、驶出"):
            with self.subTest(task=name):
                route = ((0.0, 0.0), (1000.0, 0.0))
                static = SimpleNamespace(
                    roads=(), route=(), sub_scenes=(SimpleNamespace(
                        name=name, start_point=_point(*route[0]), end_point=_point(*route[1]),
                    ),),
                )
                dispatcher = ContinuousDispatcher(
                    static, SimpleNamespace(length=4.81, width=2.18), route,
                    cruise_speed_kmh=72.0, curve_lateral_accel_mps2=0.0,
                )
                command = dispatcher.update(_state(30.0, speed=16.0), _message(name, 0.0), 0.0)
                settings = dispatcher.session.adapter.settings
                self.assertAlmostEqual(command.target_speed_mps, 20.0)
                if hasattr(settings, "curve_lateral_accel_mps2"):
                    self.assertTrue(math.isinf(settings.curve_lateral_accel_mps2))

    def test_straight_drive_breaks_a_speed_plateau_immediately(self) -> None:
        ctx = _context("车辆直行", end=(400.0, 0.0))
        ctx.extra["cruise_speed_kmh"] = 35.0
        adapter = build_adapter(get_spec(ctx.element.name), ctx)
        dt = 1.0 / 30.0
        speed = 17.2 / 3.6
        commands = [adapter.update(_state(20.0 + frame * dt * speed, speed=speed),
                                   frame * dt, dt) for frame in range(20)]
        pulse = next(frame for frame, command in enumerate(commands) if command.throttle == 1.0)
        self.assertEqual(pulse, 0)  # 升档只由当前速度+规划目标决定，立即触发，不等稳定窗
        self.assertEqual(sum(command.throttle == 1.0 for command in commands), 3)

    def test_straight_drive_does_not_pulse_while_clearly_gaining_speed(self) -> None:
        ctx = _context("车辆直行", end=(400.0, 0.0))
        ctx.extra["cruise_speed_kmh"] = 35.0
        adapter = build_adapter(get_spec(ctx.element.name), ctx)
        dt = 1.0 / 30.0
        for frame in range(30):
            speed = 4.68 + frame * dt * 2.0  # 明显加速，超过极简防抖阈值 0.5 m/s²
            command = adapter.update(_state(20.0 + frame * dt * speed, speed=speed),
                                     frame * dt, dt)
            self.assertLess(command.throttle, 1.0)
        self.assertEqual(adapter.speed_breaker.pulse_count, 0)

    def test_speed_cap_waits_for_throttle_echo_before_resuming(self) -> None:
        from aic_algo.core.longitudinal import PedalTracker
        from aic_algo.core.speed_cap import SpeedCapBreaker, SpeedCapSettings

        breaker = SpeedCapBreaker(PedalTracker(), SpeedCapSettings(), context="回显测试")
        dt = 1.0 / 30.0
        # 立即触发：3 帧脉冲后进入观察；观察末帧若满油门回显未消退则一直等待。
        for frame in range(8):
            command = breaker.apply(
                target_speed_mps=10.0, speed=4.78, elapsed_s=frame * dt, step_s=dt,
                throttle=0.02, brake=0.0, in_drive=True, throttle_echo=1.0,
            )
        self.assertEqual(command.phase, "限速突破后观察")
        for frame in (8, 9):
            command = breaker.apply(
                target_speed_mps=10.0, speed=4.78, elapsed_s=frame * dt, step_s=dt,
                throttle=0.02, brake=0.0, in_drive=True, throttle_echo=0.02,
            )
        self.assertIsNone(command)
        self.assertEqual(breaker.pulse_count, 1)
        for _ in range(20):
            breaker.run.observe((5.0, 0.0), 0.0, dt, parked=False)
        for frame in range(10, 26):
            breaker.apply(target_speed_mps=10.0, speed=4.78, elapsed_s=frame * dt, step_s=dt,
                          throttle=0.02, brake=0.0, in_drive=True, throttle_echo=0.02)
        self.assertEqual(breaker.pulse_count, 2)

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
        from aic_algo.core.demo import _elements
        elements = _elements()
        self.assertEqual([name for name, *_ in elements],
                         ["车辆直行", "直角转弯", "车辆变道"])
        for previous, following in zip(elements, elements[1:]):
            self.assertAlmostEqual(previous[2][0], following[1][0], places=6)
            self.assertAlmostEqual(previous[2][1], following[1][1], places=6)

    def test_demo_route_ends_at_last_element(self) -> None:
        from aic_algo.core.demo import _elements, _route
        route = _route()
        self.assertEqual(route[0], (0.0, 0.0))
        self.assertAlmostEqual(route[-1][0], _elements()[-1][2][0], places=6)
        self.assertAlmostEqual(route[-1][1], _elements()[-1][2][1], places=6)

    def test_demo_runs_all_elements_within_acceleration_limit(self) -> None:
        self.assertEqual(run_demo(), 0)


if __name__ == "__main__":
    unittest.main()
