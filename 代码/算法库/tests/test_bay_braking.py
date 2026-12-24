"""垂直泊车制动回归。简化踏板模型只用于离线检查，不代表平台结果。"""

import math
import unittest
from collections import deque

from aic_algo.tasks.perpendicular_parking.controller import (
    ParkingController, ParkingSettings, VehicleState,
)
from aic_algo.tasks.perpendicular_parking.geometry import PolylinePath
from aic_algo.tasks.perpendicular_parking.slots import ObservedObject, ParkingSlot, orient_slots


def _blocked_controller():
    lane = PolylinePath([(-28.0, 0.0), (12.0, 0.0)])
    slot = ParkingSlot(1, 0.0, 5.5, math.pi / 2, 5.5, 2.5)
    target = orient_slots((slot,), (), lane)[0]
    controller = ParkingController(lane, target, ParkingSettings())
    controller.phase = "maneuver"
    controller.block_reason = "入库路径不可用"
    return controller


def _object(x, y, kind="static"):
    return ObservedObject(2, x, y, 0.0, 0.0, 0.0, 1.0, 1.0, kind)


class BayBrakingTest(unittest.TestCase):
    def _simulate_stop(self, initial_speed, gain, delay, gap=None):
        controller = _blocked_controller()
        speed, position = abs(initial_speed), 0.0
        direction = math.copysign(1.0, initial_speed)
        echo, gear = ("D", "drive") if direction > 0 else ("R", "reverse")
        obstacles = () if gap is None else (
            _object(direction * (gap + controller.settings.ego_length_m / 2 + 0.5), 0.0),
        )
        pending = deque([0.0] * delay)
        peak, dt = 0.0, 1 / 30
        for frame in range(150):
            state = VehicleState(direction * position, 0.0, 0.0, direction * speed)
            command = controller.update(state, frame * dt, dt, gear_echo=echo, objects=obstacles)
            self.assertEqual(command.throttle, 0.0)
            if command.gear == "parking":
                self.assertLessEqual(speed, 0.05)
                return position, peak
            self.assertEqual(command.gear, gear)
            self.assertGreater(command.brake, 0.0)
            pending.append(command.brake)
            # 30 Hz 控制周期内位置/速度按 30、30、40 ms 更新，检查单帧峰值。
            tick = (0.03, 0.03, 0.04)[frame % 3]
            next_speed = max(0.0, speed - (0.20 + gain * pending.popleft()) * tick)
            peak = max(peak, (speed - next_speed) / dt)
            position += (speed + next_speed) / 2 * tick
            speed = next_speed
        self.fail("制动 5 s 后仍未停稳")

    def test_normal_stop_with_delay_and_different_brake_gains(self):
        for speed in (8.863, -0.7):
            for gain in (35.0, 45.0, 55.0):
                for delay in (1, 5, 7):
                    with self.subTest(speed=speed, gain=gain, delay=delay):
                        distance, peak = self._simulate_stop(speed, gain, delay)
                        self.assertLess(peak, 5.0)
                        self.assertLess(distance, 21.0 if speed > 0 else 0.5)

    def test_limited_clearance_stops_before_obstacle(self):
        for speed in (3.0, -3.0):
            with self.subTest(speed=speed):
                distance, peak = self._simulate_stop(speed, gain=35.0, delay=7, gap=2.5)
                self.assertLess(distance, 2.5)
                self.assertLess(peak, 5.0)

    def test_immediate_threat_follows_signed_motion_even_outside_slot_area(self):
        # 车位远在身后，实际运动方向与挡位可能因溜车不一致。
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                controller = _blocked_controller()
                state = VehicleState(25.0, 0.0, math.pi / 2, direction * 3.0)
                other = (_object(25.0, -direction * 3.2), _object(27.0, direction * 3.2),
                         _object(25.0, direction * 3.2, "slot"))
                normal = controller.update(state, 0.0, 0.03, gear_echo="D", objects=other)
                self.assertLess(normal.brake, 0.065)
                hazard = (_object(25.0, direction * 3.2),)
                urgent = controller.update(state, 0.03, 0.03, gear_echo="D", objects=hazard)
                self.assertEqual(urgent.gear, "drive")
                self.assertGreater(urgent.brake, 0.10)

    def test_temporary_approach_wait_keeps_drive_only_until_recovery(self):
        controller = _blocked_controller()
        controller.phase = "approach"
        controller.approach_waiting = True
        for echo in ("D", None):
            controller.gear_echo = echo
            hold = controller._blocked_output(0.0, 0.03)
            self.assertEqual((hold.gear, hold.throttle), ("drive", 0.0))
            self.assertGreater(hold.brake, 0.0)
        controller.approach_waiting = False
        self.assertEqual(controller._blocked_output(0.0, 0.03).gear, "parking")

    def test_straightening_timeout_cannot_park_at_speed(self):
        controller = _blocked_controller()
        controller.block_reason = None
        controller.phase = "straighten"
        controller.straighten_gear = "reverse"
        controller.straighten_elapsed_s = controller.settings.straighten_time_s
        controller.tracker.pedal = 0.2
        moving = controller.update(VehicleState(0.0, 5.5, 0.0, -0.35), 1.6, 0.03, gear_echo="R")
        self.assertEqual((moving.gear, moving.throttle), ("reverse", 0.0))
        self.assertGreater(moving.brake, 0.0)
        stopped = controller.update(VehicleState(0.0, 5.5, 0.0, 0.0), 1.9, 0.03, gear_echo="R")
        self.assertEqual(stopped.gear, "parking")

    def test_forward_alignment_creep_cannot_park_at_speed(self):
        controller = _blocked_controller()
        controller.block_reason = None
        controller.phase = "prep"
        controller.staging = None
        controller.entry = "forward"
        controller.prep_elapsed_s = 3.1
        creeping = controller.update(VehicleState(0.0, 0.0, 0.0, 0.20), 3.2, 0.03, gear_echo="D")
        self.assertEqual((creeping.gear, creeping.throttle), ("drive", 0.0))
        self.assertGreater(creeping.brake, 0.0)
        self.assertLessEqual(creeping.brake, 0.065)
        stopped = controller.update(VehicleState(0.0, 0.0, 0.0, 0.01), 3.4, 0.03, gear_echo="D")
        self.assertEqual((stopped.gear, stopped.brake), ("parking", 0.0))


if __name__ == "__main__":
    unittest.main()
