"""园区入口的速度、转向和门前制动回归。"""

import math
import unittest
from types import SimpleNamespace

from metacar import GearMode

import config
from control.speed import DriveLimits, Longitudinal
from control.steering import Tracker
from navigation.planner import Path, sample_segments


class CampusControlTests(unittest.TestCase):
    def test_cruise_caps_and_bend_braking(self):
        normal = DriveLimits(30, 5)
        limits = DriveLimits(30, 5, campus_entrance=True)
        self.assertAlmostEqual(normal.cruise * 3.6, config.RESIDENTIAL_CRUISE_KMH)
        self.assertAlmostEqual(limits.cruise * 3.6, config.CAMPUS_CRUISE_KMH)
        self.assertLess(limits.with_sign(12).cruise * 3.6, 12)
        radius = config.TURN_RADIUS_M
        rows = sample_segments((0, 0, 0), [(40, 0), (math.pi * radius / 2, 1 / radius)])
        tracker = Tracker(Path(rows, 2, 0))
        self.assertEqual(tracker.turn_limit(limits), limits.cruise)
        tracker.s = 30
        self.assertLess(tracker.turn_limit(limits), limits.cruise)
        tracker.s = 40
        self.assertAlmostEqual(tracker.turn_limit(limits) * 3.6, config.TURN_90_SPEED_KMH)

    def test_offset_changes_steering_but_not_vehicle_position(self):
        for direction in (1, -1):
            rows = sample_segments((0, 0, 0), [(12, direction / 6.5)])
            path = Path(rows, 2, 0)
            old = Tracker(path)
            new = Tracker(path, pursuit_offset=config.CAMPUS_PURSUIT_OFFSET_M)
            pose = (0, 0, -direction * math.radians(11))
            for tracker in (old, new):
                tracker.update(pose)
            self.assertEqual(new.cross, old.cross)
            self.assertEqual(new.s, old.s)
            self.assertLess(abs(new.steer(pose, 2.5)), abs(old.steer(pose, 2.5)))

    def test_brake_on_actual_distance_instead_of_fixed_30cm(self):
        limits = DriveLimits(30, 5, campus_entrance=True)
        self.assertLess(limits.entrance_stop_distance(0.291), 0.10)
        self.assertGreater(limits.entrance_stop_distance(1.25), 0.4)
        car = SimpleNamespace(speed=0.291, gear=GearMode.DRIVE, brake=0.0)
        motor = Longitudinal(limits)
        motor.release = motor.launch = motor.motion = 0
        # 本轮 69.797 s 曾在距目标 28.1 cm 就进入停稳，最终欠停 23.1 cm。
        command = motor.update(car, 69.797, 0.066, 0, 0.6, 0.281, 0, precision=True)
        self.assertEqual(command.brake, 0)
        self.assertGreater(motor.update(car, 69.86, 0.066, 0, 0.6, 0.06, 0, precision=True).brake, 0)
        self.assertGreater(motor.update(car, 69.92, 0.066, 0, 0.6, 0.281, 0).brake, 0)

    def test_low_speed_throttle_is_capped_after_launch(self):
        limits = DriveLimits(30, 5, campus_entrance=True)
        motor = Longitudinal(limits)
        motor.release = motor.launch = motor.motion = 0
        car = SimpleNamespace(speed=1.4, gear=GearMode.DRIVE, brake=0.0)
        for i in range(40):
            cmd = motor.update(car, 2 + i * 0.06, 0.06, 0, limits.cruise, 50, 0)
            self.assertLessEqual(cmd.throttle, limits.launch_cap)
            self.assertEqual(cmd.brake, 0)


class CruiseVariableTests(unittest.TestCase):
    def test_cruise_target_follows_config_variables(self):
        from unittest.mock import patch

        with patch.object(config, "RESIDENTIAL_CRUISE_KMH", 22.0), \
                patch.object(config, "CAMPUS_CRUISE_KMH", 24.0):
            self.assertAlmostEqual(DriveLimits(30, 5).cruise * 3.6, 22.0)
            self.assertAlmostEqual(DriveLimits(30, 5, campus_entrance=True).cruise * 3.6, 24.0)
            # 设定值仍受任务限速 92% 的封顶约束。
            self.assertAlmostEqual(DriveLimits(20, 5).cruise * 3.6, 0.92 * 20)
            self.assertAlmostEqual(DriveLimits(30, 5).with_sign(12).cruise * 3.6, 0.92 * 12)
