"""十字路口信号倒计时、越线保持与放行。对照 13:14 日志及不同车辆尺寸。"""

import math
import unittest
from types import SimpleNamespace

from . import test_library as fixtures
from aic_algo import build_adapter, get_spec
from aic_algo.core.adapters import _road_curve_settings
from aic_algo.tasks.crossroad.controller import (
    CrossroadController, CrossroadSettings, ObservedVehicle, PolylinePath, SignalState, VehicleState,
)
from aic_algo.tasks.crossroad.timing import GreenCountdown


class CrossroadSignalTest(unittest.TestCase):
    def driver(self):
        settings = _road_curve_settings(get_spec("十字路口通行"), CrossroadSettings(), 55., 3.5)
        return CrossroadController(PolylinePath([(0., 0.), (250., 0.)]), settings, 150.)

    def frame(self, driver, t, gap, speed, color, remaining=None, *, cars=(), length=4.814):
        ego = VehicleState(150. - gap - length / 2, 0., 0., speed, length, 2.18)
        return driver.update(ego, t, 1/30, cars, SignalState(color, remaining),
                             throttle_echo=0., brake_echo=0., gear_echo="D")

    def test_green_end_brakes_while_long_green_goes_through(self):
        # 同位置、同车速，改变可通行时间和主车长度，停车依据均以车头计算。
        for length in (3.9, 4.814, 5.5):
            slow = self.frame(self.driver(), 0., 10.85, 5.177, "green", 2.62, length=length)
            go = self.frame(self.driver(), 0., 10.85, 5.177, "green", 12., length=length)
            self.assertTrue(slow.red_stop)
            self.assertFalse(go.red_stop)
            self.assertGreater(slow.brake, 0.)
            self.assertLess(slow.target_speed_mps, go.target_speed_mps)
            self.assertAlmostEqual(slow.stop_line_distance_m, 10.85)
        last = self.frame(self.driver(), 0., .64, 2.42, "green", .8)
        self.assertFalse(last.red_stop)

    def test_frozen_missing_and_increasing_countdown(self):
        clock = GreenCountdown()
        for value in (None, math.nan, -1., 0.):
            self.assertIsNone(clock.observe(SignalState("green", value), 0.))
        self.assertAlmostEqual(clock.observe(SignalState("green", 2.), .1), 2.)
        self.assertAlmostEqual(clock.observe(SignalState("green"), .25), 1.85)
        self.assertAlmostEqual(clock.observe(SignalState("green", 2.), .9), 1.2)
        self.assertAlmostEqual(clock.observe(SignalState("green", 15.), .95), 1.15)
        self.assertIsNone(clock.observe(SignalState("green", 2.), 1.45))
        self.assertIsNone(clock.observe(SignalState("red", 10.), 1.5))
        self.assertAlmostEqual(clock.observe(SignalState("green", 9.), 2.), 9.)
        self.assertIsNone(clock.observe(SignalState("green", None, light_id="other"), 2.1))

    def test_malformed_timer_does_not_hide_real_red(self):
        adapter, msg, signal = fixtures.IntersectionStopTest()._adapter("十字路口通行")
        for i, v in enumerate(("?", None, math.inf, -10.)):
            msg.traffic_light_groups[0].traffic_lights[0].straight_remaining_time = v
            cmd = adapter.update(fixtures._state(21., speed=.4), i/30, 1/30, msg)
            self.assertEqual(cmd.throttle, 0.)
            self.assertGreater(cmd.brake, 0.)
            self.assertTrue(adapter.controller.red_stop)

    def test_short_green_does_not_start_then_brake(self):
        driver = self.driver()
        self.frame(driver, 0., 2.1, 0., "red", .03)
        for i in range(1, 31):
            cmd = self.frame(driver, i/30, 2.1, 0., "green", 2. - i/30)
            self.assertTrue(cmd.red_stop)
            self.assertEqual((cmd.throttle, cmd.target_speed_mps), (0., 0.))
        self.frame(driver, 1.1, 2.1, 0., "red", .03)
        for i in range(1, 17):
            cmd = self.frame(driver, 1.1 + i/30, 2.1, 0., "green", 12. - i/30)
        self.assertGreater(cmd.throttle, 0.)
        self.assertFalse(cmd.red_stop)

    def test_red_overshoot_preserves_stop_across_noise_and_light_dropout(self):
        driver = self.driver()
        # 从实跑最后几帧的车头距离和速度重建，已无法在线前停下时仍不允许二次给油。
        samples = [(1.10 - i * 1.03/11, 3.16 - .70*i/11, "red") for i in range(12)]
        # 过线后补入每帧约 2.5 m/s² 的连续制动和信号短暂丢失。
        for i in range(29):
            speed = 2.343 * (1. - i/28)
            samples.append((-.01 - (2.343 + speed)*i/60, speed, "unknown" if i == 8 else "red"))
        samples.append((-1.10, .001, "red"))
        for i, (gap, speed, color) in enumerate(samples):
            cmd = self.frame(driver, i/30, gap, speed, color)
            self.assertTrue(cmd.red_stop)
            self.assertEqual((cmd.target_speed_mps, cmd.throttle), (0., 0.))
            # 降到保持制动阈值前可短暂松刹来抑制顿挫。越线时与停稳后都必须有制动。
            if gap == -.01 or speed <= driver.settings.hold_speed_mps:
                self.assertGreater(cmd.brake, 0.)
            self.assertFalse(cmd.park)
        self.assertTrue(cmd.red_violation)
        for i in range(20):
            cmd = self.frame(driver, (len(samples) + i)/30, -1.10, 0., "green", 15. - i/30)
        self.assertFalse(cmd.red_stop)
        self.assertGreater(cmd.throttle, 0.)

    def test_overrun_does_not_restart_into_cross_traffic(self):
        driver = self.driver()
        self.frame(driver, 0., -3.81, 0., "red", .03)
        crossing = ObservedVehicle(1, 155., 4., -math.pi/2, 0., -1., 4., 1.8)
        for i in range(1, 61):
            cmd = self.frame(driver, i/30, -3.81, 0., "green", 15. - i/30, cars=(crossing,))
            self.assertEqual((cmd.throttle, cmd.target_speed_mps), (0., 0.))
            self.assertFalse(cmd.park)
        for i in range(61, 100):
            cmd = self.frame(driver, i/30, -3.81, 0., "green", 15. - i/30)
        self.assertGreater(cmd.throttle, 0.)

    def test_near_line_plateau_never_requests_full_throttle(self):
        _, msg, light = fixtures.IntersectionStopTest()._adapter("十字路口通行", stop_line_x=60.)
        ctx = fixtures._context("十字路口通行", end=(220., 0.))
        line = fixtures._point(60., -3.), fixtures._point(60., 3.)
        ctx.static_data.roads = (SimpleNamespace(id="R1", stop_line=line, lanes=()),)
        ctx.message = msg
        ctx.extra["cruise_speed_kmh"] = 55.
        adapter = build_adapter(get_spec("十字路口通行"), ctx)
        light.name = "GREEN"
        msg.main_vehicle.throttle = .03
        msg.main_vehicle.brake = 0.
        for i in range(15):
            cmd = adapter.update(fixtures._state(32.+4.78*i/30, speed=4.78), i/30, 1/30, msg)
            self.assertLess(cmd.throttle, 1.)
        self.assertEqual(adapter.speed_breaker.pulse_count, 0)
        # 驶离路口后仍可确认稳定的低挡速度平台。
        for i in range(15):
            adapter.update(fixtures._state(85.+4.78*i/30, speed=4.78), 53/4.78+i/30, 1/30, msg)
        self.assertEqual(adapter.speed_breaker.pulse_count, 1)
