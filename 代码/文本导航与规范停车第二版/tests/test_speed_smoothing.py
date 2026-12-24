"""用场景四记录的踏板回显、速度与剩余净距检查纵向指令。"""

import math
import unittest
from types import SimpleNamespace

from metacar import GearMode

from unittest.mock import patch

import config
from control.speed import DriveLimits, Longitudinal, obstacle_stop, stop_control


class LongitudinalTests(unittest.TestCase):
    def setUp(self):
        self.limits = DriveLimits(30, 5)
        self.car = SimpleNamespace(gear=GearMode.DRIVE, speed=0., throttle=0., brake=0.)
        self.motor = Longitudinal(self.limits)
        self.motor.release = self.motor.launch = self.motor.motion = 0.

    def test_one_acceleration_pulse_does_not_cut_power_repeatedly(self):
        # 同一轮油门在反馈端连续出现三个高加速度读数。旧版油门降到约 0.0011。
        self.motor.pedal = 0.0094
        for t, dt, v, a in ((5.56, .066, 1.11, 3.54), (5.62, .066, 1.34, 3.40),
                            (5.66, .034, 1.44, 2.88)):
            self.car.speed = v
            cmd = self.motor.update(self.car, t, dt, a, 3.06, 90., 0.46)
            self.assertEqual(cmd.brake, 0.)
            self.assertLess(cmd.throttle, self.limits.launch_cap)
            self.assertGreater(cmd.throttle, 0.003)
        self.assertEqual(self.motor.update(self.car, 5.72, .06, 4.4, 3.06, 90., 0.).throttle, 0.)

    def test_small_cruise_error_trims_instead_of_cutting_power(self):
        self.motor.pedal = .0028
        self.car.speed = 4.20  # 15 km/h 巡航略超时的回收
        with patch.object(config, "RESIDENTIAL_CRUISE_KMH", 15.0):
            cmd = self.motor.update(self.car, 13.69, .066, .09, self.limits.cruise, 100., 0.)
        self.assertGreater(cmd.throttle, .002)
        self.assertLess(cmd.throttle, .0028)
        self.assertEqual(cmd.brake, 0.)

    def test_lower_speed_cap_is_immediate_but_recovery_is_rate_limited(self):
        self.car.speed = 2.48
        self.motor.ref = self.limits.cruise
        slow = self.motor.update(self.car, 33.4, .05, .3, 1.94, 45., 0.)
        self.assertEqual(self.motor.ref, 1.94)
        self.assertGreater(slow.brake, 0.)
        self.assertEqual(slow.throttle, 0.)
        self.car.speed, self.car.brake = 1.9, slow.brake
        release = self.motor.update(self.car, 33.5, .1, -.3, self.limits.cruise, 45., 0.)
        self.assertEqual(release.throttle, 0.)
        self.assertAlmostEqual(self.motor.ref, 1.94 + self.limits.accel * .1)

    def test_early_braking_and_low_speed_taper(self):
        self.car.speed = 4.17
        normal = stop_control(self.car, decel=self.limits.decel)
        first = obstacle_stop(self.car, self.limits, 7.24)
        closer = obstacle_stop(self.car, self.limits, 5.85)
        self.assertGreater(first.brake, normal.brake)
        self.assertGreater(closer.brake, first.brake)
        self.assertLess(closer.brake, .08)
        self.assertEqual(obstacle_stop(self.car, self.limits, math.inf).brake, normal.brake)
        self.car.speed = 1.4
        self.assertAlmostEqual(obstacle_stop(self.car, self.limits, 2.4).brake, normal.brake)

    def test_emergency_braking_still_has_priority(self):
        self.car.speed = 3.2
        expected = stop_control(self.car, emergency=True)
        for gap, urgent in ((0., False), (1., False), (8., True), (math.inf, True)):
            cmd = obstacle_stop(self.car, self.limits, gap, emergency=urgent)
            self.assertEqual(cmd.brake, expected.brake)
            self.assertEqual(cmd.throttle, 0.)

    def test_near_wall_single_frame_slows_while_confirmed_contact_brakes_hard(self):
        # 14:02 这轮 22.399 秒，楼角误检把净距投为 0，原控制直接制动 0.25。
        self.car.speed = 4.159
        check = obstacle_stop(self.car, self.limits, 0., tentative=True, accel=-.01)
        self.assertEqual(check.throttle, 0.)
        self.assertGreater(check.brake, .04)
        self.assertLess(check.brake, .075)
        hard = stop_control(self.car, emergency=True).brake
        self.assertEqual(obstacle_stop(self.car, self.limits, 0.).brake, hard)
        self.assertEqual(obstacle_stop(self.car, self.limits, 0., tentative=True, emergency=True).brake, hard)
        self.car.speed = 0.01
        held = obstacle_stop(self.car, self.limits, 0., tentative=True)
        self.assertEqual(held.gear, GearMode.DRIVE)
        self.assertGreater(held.brake, 0.)
        self.assertEqual(held.throttle, 0.)

    def test_cone_crossing_old_emergency_distance_keeps_brake_progressive(self):
        # 13:32 这轮 53.968 秒，预留距离刚低于 2.5 m/s² 所需距离。
        self.car.speed, self.car.brake = 2.797, .034
        cmd = obstacle_stop(self.car, self.limits, 3.02, accel=-1.14)
        self.assertGreater(cmd.brake, self.car.brake)
        self.assertLess(cmd.brake, .10)
        self.assertEqual(cmd.throttle, 0.)
        severe = obstacle_stop(self.car, self.limits, 1.3, accel=-1.14)
        self.assertEqual(severe.brake, stop_control(self.car, emergency=True).brake)

    def test_braking_feedback_tapers_but_never_opens_throttle(self):
        self.car.speed, self.car.brake = 4.1, .069
        rising = obstacle_stop(self.car, self.limits, 6.2, accel=1.0)
        stable = obstacle_stop(self.car, self.limits, 6.2, accel=0.0)
        falling = obstacle_stop(self.car, self.limits, 6.2, accel=-4.4)
        self.assertGreater(rising.brake, stable.brake)
        self.assertGreater(stable.brake, falling.brake)
        self.assertGreater(falling.brake, 0.)
        self.assertEqual(falling.throttle, 0.)
        mild = obstacle_stop(self.car, DriveLimits(30, 2), 0., tentative=True)
        self.assertLess(mild.brake, obstacle_stop(self.car, self.limits, 0., tentative=True).brake)
