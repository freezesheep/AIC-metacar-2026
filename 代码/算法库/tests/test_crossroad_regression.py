"""十字路口排队跟车和近距离避碰的离线回归。"""

import math
import unittest
from collections import deque
from dataclasses import replace

from aic_algo import get_spec
from aic_algo.core.adapters import _road_curve_settings
from aic_algo.tasks.crossroad.controller import (
    CrossroadController, CrossroadSettings, ObservedVehicle, PolylinePath, SignalState, VehicleState,
)


class CrossroadQueueTest(unittest.TestCase):
    def setUp(self):
        self.settings = _road_curve_settings(get_spec("十字路口通行"), CrossroadSettings(), 55., 3.5)
        self.path = PolylinePath([(0., 0.), (280., 0.)])

    def test_queue_braking_across_signal_change(self):
        # 日志 20261214_120024 的位置、GNSS 速率、灯色抽样。前车取日志中反复记录的位姿。
        path = PolylinePath([(2995., -33.), (2995., -550.)])
        driver = CrossroadController(path, self.settings, 447.)
        lead = ObservedVehicle(-4417404, 2994.01, -470.08, math.radians(-85.9), 4792.45, 0., 4., 1.81)
        samples = (
            (29.20, -427.18, 12.294), (29.40, -429.57, 11.615), (29.50, -430.72, 11.488),
            (29.70, -433.01, 11.131), (29.80, -434.15, 10.678), (30.00, -436.25, 10.458),
            (30.20, -438.27, 9.654), (30.30, -439.20, 9.121), (30.50, -441.02, 9.063),
            (30.60, -441.93, 9.036), (30.70, -442.83, 8.997), (30.91, -444.59, 7.874),
            (31.02, -445.41, 7.337),
        )
        previous = 29.17
        for t, y, speed in samples:
            ego = VehicleState(2995., y, -math.pi / 2, speed, 4.81, 2.18)
            signal = SignalState("red" if t < 30.30 else "green")
            cmd = driver.update(ego, t, t - previous, (lead,), signal)
            previous = t
            self.assertEqual(cmd.lead_speed_mps, 0.)
            self.assertEqual(cmd.throttle, 0.)
            self.assertLess(cmd.brake, 0.12)
            if t < 31.02:
                self.assertEqual(cmd.phase, "紧急制动")
        self.assertEqual(cmd.phase, "跟随前车")
        self.assertGreater(cmd.target_speed_mps, 0.)

    def test_queue_stop_and_release_with_delayed_pedals(self):
        # 与红灯停车回归使用同一 30 Hz 简化模型。改变可见距离、制动响应、前车放行时机。
        cases = ((90., 55. / 3.6, None), (50.07, 14.22, None), (50.07, 14.22, 2.),
                 (18., 8., None), (27., 11., None))
        for delay in (2, 4, 6):
            for gain in (30., 36., 44.):
                for gap, speed, release in cases:
                    with self.subTest(delay=delay, gain=gain, gap=gap, release=release):
                        self._check_approach(delay, gain, gap, speed, release)

    def _check_approach(self, delay, gain, initial_gap, speed, release):
        x = accel = 0.
        lead_x = initial_gap + (4.81 + 4.) / 2
        driver = CrossroadController(self.path, self.settings, lead_x + 10.)
        pedals = deque([(0., 0.)] * delay)
        emergencies = 0
        braking = False
        for frame in range(500):
            t = frame / 30
            gas, brake = pedals.popleft()
            lead = ObservedVehicle(44, lead_x, 0., 0., 4792.45, 0., 4., 1.81)
            ego = VehicleState(x, 0., 0., speed, 4.81, 2.18)
            signal = SignalState("red" if release is None or t < release else "green")
            cmd = driver.update(ego, t, 1 / 30, (lead,), signal, brake, throttle_echo=gas, gear_echo="D")
            pedals.append((cmd.throttle, cmd.brake))
            self.assertEqual(cmd.throttle * cmd.brake, 0.)
            self.assertGreater(lead_x - x - (ego.length_m + lead.length_m) / 2, self.settings.follow_min_gap_m)
            emergencies += int(not braking and cmd.phase == "紧急制动")
            braking = cmd.phase == "紧急制动"
            accel += (475. * gas - gain * brake - 0.20 - accel) / (30 * 0.095)
            new_speed = max(0., speed + accel / 30)
            self.assertLess(abs(new_speed - speed) * 30, 5.)
            speed = new_speed
            x += speed / 30
            if release is not None:
                lead_x += min(6., max(0., t - release - 0.5) * 2.) / 30
                if x > driver.stop_line_station:
                    self.assertEqual(signal.state, "green")
                    break
            elif speed < 0.01:
                self.assertLess(cmd.lead_gap_m, self.settings.follow_desired_gap_m + 1.)
                break
        else:
            self.fail("未按前车状态完成停车或通过")
        self.assertLessEqual(emergencies, 0 if initial_gap == 90. else 1)

    def test_same_id_estimates_do_not_mix_adjacent_traffic_or_resume_stale_motion(self):
        driver = CrossroadController(self.path, self.settings)
        ego = VehicleState(0., 0., 0., 7.)
        for frame in range(10):
            t = frame / 30
            # 速度回显方向错误，同一编号的邻车按相反方向运动，且观测顺序轮换。
            lead = ObservedVehicle(3, 36. + 5. * t, 0., 0., 0., 5., 4., 1.8)
            other = ObservedVehicle(3, 36. - 7. * t, 3.5, math.pi, 0., 0., 4., 1.8)
            vehicles = (lead, other) if frame % 2 else (other, lead)
            cmd = driver.update(ego, t, 1 / 30, vehicles)
        self.assertAlmostEqual(cmd.lead_speed_mps, 5.)
        invalid = replace(lead, vx_mps=math.nan)
        cmd = driver.update(ego, 1., 0.7, (invalid,))
        self.assertEqual(cmd.lead_speed_mps, 0.)

    def test_cross_traffic_starting_after_a_standstill_still_brakes_immediately(self):
        driver = CrossroadController(self.path, self.settings)
        neighbour = ObservedVehicle(9, 4., 3.8, -math.pi / 2, 0., 0., 4., 1.8)
        ego = VehicleState(0., 0., 0., 5.)
        for frame in range(8):
            cmd = driver.update(ego, frame / 30, 1 / 30, (neighbour,))
            self.assertEqual(cmd.brake, 0.)
        cmd = driver.update(ego, 8 / 30, 1 / 30, (replace(neighbour, vy_mps=-5.),))
        self.assertEqual((cmd.phase, cmd.throttle, cmd.target_speed_mps), ("紧急制动", 0., 0.))
        self.assertEqual(driver.tracker_emergency_decel, 4.5)
        self.assertGreater(cmd.brake, 0.)
