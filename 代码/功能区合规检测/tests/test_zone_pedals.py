"""直行近拍踏板的简化动力学回归，参数为离线假设。"""

import math
import unittest

from zone_pedals import Pedals


class PedalTests(unittest.TestCase):
    def test_creep_probe_and_stop(self):
        p = Pedals()
        self.assertEqual(p.update(0, 0.9, 0), (0, 0))
        for _ in range(4):
            self.assertEqual(p.update(-0.04, 0.9, 0.067), (0, 0))
        self.assertEqual(p.update(0, 0.9, 0.067), (0.004, 0))
        for _ in range(10):
            self.assertEqual(p.update(0, 0.9, 0), (0.004, 0))
        p.update(0, 0.9, 0.067)
        self.assertAlmostEqual(p.update(0, 0.9, 0.067)[0], 0.0042)
        self.assertGreater(p.update(0, 0, 0)[1], 0)

    def test_overshoot_and_signed_speed(self):
        p = Pedals()
        self.assertEqual(p.update(-0.4, 0.3, 0), (0, 0))
        self.assertGreater(p.update(0.6, 0.3, 0.067)[1], 0)
        for value in (-0.08, 0, 0.08, 0.3):
            throttle, brake = p.update(value, 0, 0.067)
            self.assertEqual(throttle, 0)
            self.assertTrue(0 < brake <= 0.1)

    def test_delayed_launch_and_coast(self):
        # 首次实采的起步回显。收油后还有几帧在加速，不能追着速度差连续补油。
        p = Pedals()
        for _ in range(28):
            p.update(0., .85, .067)
        for v in (.028, .124):
            p.update(v, .85, .067)
        for v in (.273, .469, .541, .586, .577, .558, .541, .522, .502):
            self.assertEqual(p.update(v, .85, .067), (0, 0))
        self.assertGreater(p.launch_pedal, 0)
        pulses = [p.update(.48, .85, .067)[0] for _ in range(12)]
        self.assertGreater(max(pulses), 0)
        self.assertLessEqual(max(pulses), .0064)
        self.assertTrue(all(x > 0 for x in pulses[1:7]))
        self.assertIn(0., pulses[3:])
        self.assertEqual(p.update(.57, .85, .067), (0, 0))
        self.assertGreater(p.update(.99, .85, .067)[1], 0)
        self.assertGreater(p.update(.4, 0., .067)[1], 0)

    def test_invalid_input(self):
        for args in [(math.nan, 0.5, 0), (0, math.inf, 0), (0, 0.5, -1), (0, 0.5, 2)]:
            with self.assertRaises(ValueError):
                Pedals().update(*args)

    def test_tracking(self):
        # 油门增益、制动增益、起步静摩擦门限、测量扰动、是否延迟一帧执行。
        cases = [(40, 18, 0.005, 0, False), (110, 30, 0.006, 0, False),
                 (350, 50, 0, 0, False), (1100, 68, 0, 0, False),
                 (60, 50, 0, 0.065, True), (1000, 68, 0, 0.025, True)]
        for case in cases:
            with self.subTest(case=case):
                self._drive(*case)

    def _drive(self, drive, brake, threshold, noise, lag):
        p = Pedals()
        dt = 0.067
        speed = peak = braking_distance = 0.0
        previous = (0, 0)
        targets = [0.90] * 100 + [0.30] * 60 + [0.0] * 30
        for i, target in enumerate(targets):
            measured = speed + noise * math.sin(62 * dt * i)
            cmd = p.update(measured, target, dt if i else 0)
            self.assertEqual(cmd[0] * cmd[1], 0)
            self.assertTrue(0 <= cmd[0] <= 0.04 and 0 <= cmd[1] <= 0.10)
            if target == 0:
                self.assertEqual(cmd[0], 0)
            u, b = previous if lag else cmd
            previous = cmd
            change = (drive * u - brake * b - 0.15) * dt
            new = 0 if speed == 0 and u < threshold else max(0, speed + change)
            peak = max(peak, abs(new - speed) / dt)
            if target == 0:
                braking_distance += (speed + new) * dt / 2
            speed = new
            self.assertLess(speed, 1.02)
            if 90 <= i < 100 or 150 <= i < 160:
                self.assertAlmostEqual(speed, target, delta=0.08)
            if target == 0 and speed < 0.15:
                break
        self.assertLess(speed, 0.15)
        self.assertLess(braking_distance, 0.25)
        self.assertLess(peak, 5.0)


if __name__ == "__main__":
    unittest.main()
