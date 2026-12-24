"""门前收速和避障制动。只核对期望指令，实车响应仍需平台复测。"""

import unittest
from collections import deque
from types import SimpleNamespace

from metacar import GearMode

import config
from control.speed import DriveLimits, Longitudinal, obstacle_stop, stop_control


class GentleBrakeTests(unittest.TestCase):
    def setUp(self):
        self.limits = DriveLimits(30, 5)
        self.car = SimpleNamespace(gear=GearMode.DRIVE, speed=1.855, throttle=0., brake=.022)

    def test_review_while_door_brake_is_already_active(self):
        # 14:40 这轮 50.516 s 的车速和踏板回显。这里只模拟上层仍需复核的框。
        cmd = obstacle_stop(self.car, self.limits, 0., tentative=True, accel=-1.125)
        self.assertEqual(cmd.throttle, 0.)
        self.assertGreater(cmd.brake, .02)
        self.assertLess(cmd.brake, .03)
        self.car.brake = .045
        delayed = obstacle_stop(self.car, self.limits, 0., tentative=True, accel=-1.125)
        self.assertGreater(delayed.brake, 0.)
        self.assertLess(delayed.brake, cmd.brake)
        self.car.speed = .65
        self.car.brake = cmd.brake
        end = obstacle_stop(self.car, self.limits, 0., tentative=True, accel=-1.45)
        self.assertTrue(0 < end.brake < cmd.brake)

    def test_physical_contact_or_camera_fault_keeps_emergency_brake(self):
        self.car.brake = .12
        expected = stop_control(self.car, emergency=True)
        for flags in ({}, {"tentative": True, "emergency": True}):
            cmd = obstacle_stop(self.car, self.limits, 0., accel=-3.6, **flags)
            self.assertEqual(cmd.brake, expected.brake)
            self.assertEqual(cmd.throttle, 0.)

    def test_delayed_echo_does_not_stack_braking_pressure(self):
        # 模拟 15 Hz 下 1～4 帧的响应延迟。净距已扣除整车长度及安全余量。
        for delay in range(1, 5):
            for gain in (27., 36., 48., 55.):
                for distance in (4.4, 4.8, 5.5, 6.5, 7.5):
                    with self.subTest(delay=delay, gain=gain, distance=distance):
                        commands = deque([0.] * delay)
                        self.car.speed, self.car.brake, accel = 4.17, 0., 0.
                        for _ in range(90):
                            cmd = obstacle_stop(self.car, self.limits, distance, accel=accel)
                            self.assertEqual(cmd.throttle, 0)
                            commands.append(cmd.brake)
                            self.car.brake = commands.popleft()
                            accel = max(-self.car.speed * 15, -.2 - self.car.brake * gain)
                            self.assertLessEqual(abs(accel), self.limits.accel_mps2)
                            self.car.speed += accel / 15
                            distance -= self.car.speed / 15
                            if self.car.speed < .02:
                                break
                        self.assertLess(self.car.speed, .02)
                        self.assertGreater(distance, 0.)

    def test_moving_door_preview_only_reduces_approach_limit(self):
        # 弯后 2.5 m/s，提前收速，5 m 内仍沿既定低速段接近。
        limit = self.limits.door_approach_limit
        self.assertLess(limit(8., speed=2.5), limit(8.))
        self.assertEqual(limit(50., speed=4.), self.limits.cruise)
        for distance in (config.DOOR_APPROACH_M, 1., .30):
            self.assertEqual(limit(distance, speed=1.6), config.DOOR_APPROACH_KMH / 3.6)
        self.car.speed, self.car.brake = 2.5, 0.
        motor = Longitudinal(self.limits)
        motor.release = motor.launch = motor.motion = 1.
        cap = limit(8., speed=self.car.speed)
        cmd = motor.update(self.car, 49., .066, 0., cap, 8., 0.)
        self.assertEqual(cmd.throttle, 0.)
        self.assertTrue(0 < cmd.brake < .02)
        self.car.speed = .8
        cmd = motor.update(self.car, 52., .066, -.7, limit(.30, speed=.8), .30, 0.)
        self.assertGreater(cmd.brake, 0.)
        self.assertEqual(cmd.throttle, 0.)
