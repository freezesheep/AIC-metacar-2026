"""升档（限速突破）逻辑回归：持续停在 17 km/h 平台且目标更高时触发，不满足条件时不触发。"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from metacar import GearMode

import config
from control.speed import DriveLimits, Longitudinal

DT = 1.0 / 30.0


def _run(cruise_kmh, segments, *, distance=100.0, accel=0.0):
    """按 [(speed_mps, frame_count)] 依次模拟 Longitudinal.update，返回逐帧 (t, command, phase)。"""
    with patch.object(config, "RESIDENTIAL_CRUISE_KMH", cruise_kmh):
        limits = DriveLimits(30.0, 5.0)
        motor = Longitudinal(limits)
        car = SimpleNamespace(speed=0.0, gear=GearMode.DRIVE, brake=0.0, throttle=0.0)
        out, t = [], 0.0
        for speed, frames in segments:
            car.speed = speed
            for _ in range(frames):
                cmd = motor.update(car, t, DT, accel, limits.cruise, distance, 0.0)
                out.append((t, cmd, motor.upshift.phase_name))
                t += DT
    return motor, out


class UpshiftTests(unittest.TestCase):
    def test_pulse_then_observe_when_plateau_held_and_target_higher(self):
        # 实测车速稳定在 17.2 km/h（4.78 m/s），巡航目标 25 km/h。
        motor, out = _run(25.0, [(4.78, 150)])
        pulses = [(t, cmd) for t, cmd, phase in out if cmd.throttle >= 0.99]
        self.assertEqual(len(pulses), 3)                 # 约 0.10 s 满油门脉冲
        self.assertTrue(all(cmd.brake == 0.0 for _, cmd in pulses))
        self.assertEqual(motor.upshift.pulse_count, 1)
        phases = [phase for _, _, phase in out]
        first = phases.index("升档脉冲")
        self.assertIn("升档后观察", phases[first:])
        observe = [cmd.throttle for t, cmd, phase in out if phase == "升档后观察"]
        self.assertTrue(observe and all(abs(v - motor.upshift._resume_throttle) < 1e-9 for v in observe))
        # 观察段结束后交回常规小油门闭环。
        last = [cmd.throttle for _, cmd, phase in out[-10:] if phase is None]
        self.assertTrue(last and all(v < 0.5 for v in last))

    def test_no_pulse_when_target_not_higher(self):
        motor, out = _run(17.0, [(4.78, 150)])            # 目标 17 km/h ≤ 实测，不升档
        self.assertEqual(motor.upshift.pulse_count, 0)
        self.assertTrue(all(cmd.throttle < 0.5 for _, cmd, _ in out))

    def test_no_pulse_when_accelerating_through_or_stopping_soon(self):
        motor, out = _run(25.0, [(4.78, 150)], accel=1.2)  # 仍在明显加速
        self.assertEqual(motor.upshift.pulse_count, 0)
        motor, out = _run(25.0, [(4.78, 150)], distance=8.0)  # 距终点太近，目标被停车曲线压低
        self.assertEqual(motor.upshift.pulse_count, 0)
        self.assertTrue(all(cmd.throttle < 0.5 for _, cmd, _ in out))

    def test_rearms_after_speed_drops_below_threshold(self):
        # 先升档一次，再降到 13 km/h 以下（解除平台），再次回到 17 km/h 平台且目标更高时应能再次升档。
        motor, out = _run(25.0, [(4.78, 140), (3.6, 40), (4.78, 140)])
        self.assertEqual(motor.upshift.pulse_count, 2)
        self.assertEqual(sum(1 for _, cmd, _ in out if cmd.throttle >= 0.99), 6)


if __name__ == "__main__":
    unittest.main()
