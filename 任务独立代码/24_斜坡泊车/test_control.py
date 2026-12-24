"""先运行本文件，独立验证纵向闭环，不依赖路线规划或 MetaCar。"""

import math
import unittest
from dataclasses import replace

from longitudinal import Gear, GradeEstimator, Sample, SlopeDrive, speed_envelope
from simulation import Plant


def straight_run(grade, gear, dt=0.02, lag=0.12, noise=0.025, gains=(160.0, 40.0)):
    geometry = (math.tan(math.radians(grade)), 0.0)
    drive = SlopeDrive(geometry)
    plant = Plant(geometry, pedal_lag_s=lag, noise_mps=noise,
                  throttle_gain=gains[0], brake_gain=gains[1])
    direction = 1 if gear is Gear.D else -1
    stop = False
    last_position = peak = rollback = ahead = still_s = 0.0
    changes = []
    last_mode = None
    holding_switches = 0
    for index in range(math.ceil(45.0 / dt)):
        t = index * dt
        position = direction * plant.x
        ahead = max(ahead, position)
        rollback = max(rollback, ahead - position, -position)
        remaining = 8.0 - position
        stop = stop or remaining <= 0.075
        cap = 0.60 if 1.0 <= t < 5.5 else 1.4
        command = drive.update(plant.report(t), 0.0 if stop else speed_envelope(remaining, cap),
                               Gear.P if stop else gear)
        assert command.throttle * command.brake == 0 or command.phase == "坡道起步叠加"
        if command.gear is not plant.gear:
            assert abs(plant.speed) < drive.SHIFT_SPEED_MPS
        mode = 1 if command.throttle > 1e-7 else -1 if command.brake > 1e-7 else 0
        if mode and mode != last_mode:
            changes.append(t)
            if 2.5 < t < 5.5:
                holding_switches += 1
            last_mode = mode
        plant.step(command, dt)
        peak = max(peak, abs(plant.accel))
        still_s = still_s + dt if plant.speed == plant.accel == 0.0 else 0.0
        last_position = direction * plant.x
        if command.held_s >= 5.0 or drive.fault:
            break
    return dict(t=t, peak=peak, rollback=rollback, still=still_s, held=command.held_s,
                error=abs(8.0 - last_position), switches=holding_switches,
                times=changes, fault=drive.fault)


class ControlTest(unittest.TestCase):
    def test_straight_slope_matrix(self):
        profiles = (
            (0.02, 0.00, 0.000, (160.0, 40.0)),
            (0.02, 0.12, 0.025, (160.0, 40.0)),
            (0.05, 0.20, 0.035, (145.0, 35.0)),
            (0.02, 0.11, 0.030, (185.0, 48.0)),
        )
        for grade in (-15, 15):
            for gear in (Gear.D, Gear.R):
                for profile in profiles:
                    with self.subTest(grade=grade, gear=gear, profile=profile):
                        result = straight_run(grade, gear, *profile)
                        self.assertIsNone(result["fault"], result)
                        self.assertGreaterEqual(result["held"], 5.0, result)
                        self.assertGreaterEqual(result["still"], 5.0, result)
                        self.assertLessEqual(result["rollback"], 0.05, result)
                        self.assertLessEqual(result["peak"], 5.0, result)
                        self.assertLessEqual(result["error"], 0.25, result)
                        self.assertEqual(result["switches"], 0, result)

    def test_park_hold_restarts_on_motion_and_duplicate_frames_do_not_count(self):
        drive = SlopeDrive((0.0, 0.0))
        state = Sample(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, Gear.D)
        drive.update(state, 0.0, Gear.P)
        for index in range(1, 12):
            t = 0.1 * index
            state = replace(state, t=t, gear=Gear.P if t > 0.4 else Gear.D)
            command = drive.update(state, 0.0, Gear.P)
        self.assertGreater(command.held_s, 0.0)
        self.assertIs(drive.update(state, 0.0, Gear.P), command)
        command = drive.update(replace(state, t=1.2, x=0.025, speed=0.02), 0.0, Gear.P)
        self.assertEqual(command.held_s, 0.0)
        self.assertIs(command.gear, Gear.P)
        with self.assertRaises(ValueError):
            drive.update(replace(state, t=2.0), 0.0, Gear.P)

    def test_creeping_on_grade_builds_pressure_without_requesting_park(self):
        drive = SlopeDrive((0.18, 0.0))
        dt, previous_brake = 0.04, 0.10
        for index in range(30):
            t = index * dt
            x = -0.045 * t
            state = Sample(t, x, 0.0, 0.18 * x, 0.0, -0.045, 0.045, Gear.R)
            command = drive.update(state, 0.0, Gear.P, full_hold=True)
            self.assertIs(command.gear, Gear.R)
            self.assertEqual(command.throttle, 0.0)
            self.assertLessEqual(command.brake - previous_brake, 0.55 * dt + 1e-8)
            previous_brake = command.brake
        self.assertLess(command.brake, 0.45)

    def test_grade_uses_distance_and_changes_sign_in_reverse(self):
        estimator = GradeEstimator((0.0, 0.0))
        state = Sample(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, Gear.D)
        self.assertEqual(estimator.update(state, 1), 0.0)
        self.assertEqual(estimator.update(replace(state, x=0.01, z=0.02), 1), 0.0)
        for index in range(1, 20):
            state = replace(state, x=-index, z=-index * math.tan(math.radians(15)))
            grade = estimator.update(state, -1)
        self.assertAlmostEqual(math.degrees(grade), -15.0, places=1)

    def test_breakaway_probe_advances_when_nominal_throttle_cannot_start(self):
        # 旧控制器的平路起步上限约 0.0066，在约 0.009 的模拟静摩擦门限起不来。
        drive = SlopeDrive((0.0, 0.0))
        plant = Plant((0.0, 0.0), pedal_lag_s=0.09, noise_mps=0.03,
                      breakaway_effort_mps2=1.45)
        peak, did_probe = 0.0, False
        for frame in range(300):
            cmd = drive.update(plant.report(frame * 0.02), 0.65, Gear.D)
            self.assertTrue(cmd.throttle * cmd.brake == 0.0 or cmd.phase == "坡道起步叠加")
            did_probe |= cmd.phase == "起步油门探测"
            plant.step(cmd, 0.02)
            peak = max(peak, abs(plant.accel))
            self.assertIsNone(drive.fault)
        self.assertTrue(did_probe)
        self.assertGreater(plant.x, 0.75)
        self.assertGreater(plant.speed, 0.40)
        self.assertLess(peak, 5.0)

    def test_direction_change_interlock_and_rollback_fault(self):
        drive = SlopeDrive((0.26, 0.0))
        state = Sample(0.0, 0.0, 0.0, 0.0, 0.0, 0.55, 0.55, Gear.D)
        self.assertIs(drive.update(state, 0.45, Gear.R).gear, Gear.D)
        for index in range(1, 9):
            t = index * 0.1
            state = replace(state, t=t, gear=Gear.D if index <= 3 else Gear.R,
                            signed_speed=0.0, speed=0.0)
            command = drive.update(state, 0.45, Gear.R)
            if index < 3:
                self.assertIs(command.gear, Gear.D)
        self.assertIs(command.gear, Gear.R)
        # R 挡时接口回显仍显示正常倒车，但实际定位向车头方向溜动了 4 cm。
        command = drive.update(replace(state, t=0.9, x=0.040, speed=0.18, signed_speed=-0.18),
                               0.45, Gear.R)
        self.assertIn("溜车", drive.fault)
        self.assertEqual(command.throttle, 0.0)

    def test_reverse_readiness_uses_position_with_noisy_speed_echo(self):
        drive = SlopeDrive((0.18, 0.0))
        state = Sample(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, Gear.D)
        for t in (0.0, 0.10, 0.20):
            command = drive.update(replace(state, t=t, speed=0.08), 0.4, Gear.R)
            self.assertIs(command.gear, Gear.D)
        command = drive.update(replace(state, t=0.30, speed=0.08), 0.4, Gear.R)
        self.assertIs(command.gear, Gear.R)
        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)

    def test_forward_position_prevents_false_rollback_when_speed_sign_is_inverted(self):
        drive = SlopeDrive((0.0, 0.0))
        state = Sample(0.0, -6.35, 35.0, -0.041, -math.pi / 2, 0.0, 0.0, Gear.D)
        for index in range(64):
            drive.update(replace(state, t=index / 30), 3.333, Gear.D)
        # 逐步前进约 0.15 m，复现 2.10–2.30 s 日志的速度和路程量级。
        y = state.y
        for index in range(7):
            speed = 0.327 + index * (1.087 - 0.327) / 6
            y -= speed / 30
            output = drive.update(replace(state, t=2.10 + (index + 1) / 30,
                                          y=y, signed_speed=-speed, speed=speed), 3.333, Gear.D)
            self.assertIsNone(drive.fault)
            self.assertEqual(output.brake, 0.0)
            self.assertGreater(drive.body_speed, 0.0)
        self.assertEqual(drive.max_rollback_m, 0.0)


if __name__ == "__main__":
    unittest.main()
