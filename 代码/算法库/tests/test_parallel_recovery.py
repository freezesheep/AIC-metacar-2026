"""平行泊车进场与紧凑车位回归。等效阻力、动力增益和延迟为离线测试假设。"""

import math
import unittest
from collections import deque
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

from aic_algo.tasks.parallel_parking import planner, scene
from aic_algo.tasks.parallel_parking.controller import ParallelParkingSettings, VehicleState
from aic_algo.tasks.parallel_parking.drive import ParallelApproachTracker, PedalTracker
from aic_algo.tasks.slope_parking import planner as geo


DT = 1 / 30


def state(x=0., speed=0.):
    return SimpleNamespace(x=x, y=0., speed_mps=speed, yaw_rad=0.)


def forward_effort(speed, oil, gain, load):
    """用随车速下降的等效踏板死区模拟由静摩擦切换到滚动阻力。"""
    deadband = load * (1. if speed < .04 else .8) * max(0., 1. - speed / 2.)
    return gain * max(0., oil - deadband)


def run_approach(initial, gain, load, delay, extra):
    tracker = ParallelApproachTracker()
    if initial:
        tracker.prepare_handoff(initial, 0.)
    pedals = deque([(0., 0.)] * delay)
    torque = deque([0.] * extra)
    x, speed, peak = 0., initial, 0.
    for i in range(48 * 30):
        oil, brake = pedals.popleft()
        target = min(4.16, initial + (i + 1) * DT) if initial else 4.16
        gas, stop = tracker.drive(target, state(x, speed), i * DT, DT, "D", brake, oil)
        pedals.append((round(gas, 3), round(stop, 3)))
        torque.append(oil)
        effort = forward_effort(speed, torque.popleft(), gain, load)
        drag = .18 + .06 * speed + 40. * brake
        new_speed = max(0., speed + DT * (effort - drag))
        peak = max(peak, abs(new_speed - speed) / DT)
        speed = new_speed
        x += speed * DT
        if x >= 20.:
            break
    return x, peak


class ParallelRecoveryTest(unittest.TestCase):
    def launch_and_coast(self, opening=.0068):
        """重现单项首动及首次掉速，不依赖本机日志文件。"""
        tracker = ParallelApproachTracker()
        oil = x = 0.
        for i in range(300):
            oil, brake = tracker.drive(4., state(), i * DT, DT, "D", 0., round(oil, 3))
            self.assertEqual(brake, 0.)
            if oil >= opening - 1e-8:
                break
        self.assertGreaterEqual(oil, opening - 1e-8)
        for speed in (.023, .052, .117, .186, .262, .364, .432, .485, .531, .548, .553, .546):
            i += 1
            x += speed * DT
            oil, brake = tracker.drive(4., state(x, speed), i * DT, DT, "D", 0., round(oil, 3))
        self.assertIsNone(tracker.standing_start)
        self.assertGreater(oil, 0.)
        return tracker, i, x, oil

    def test_static_launch_observes_speed_drop_and_eases_before_surge(self):
        tracker, i, x, oil = self.launch_and_coast()
        # 17:46:34 附近，旧控制器 0.47 s 内已从 0.0034 提到 0.0099。
        commands = [oil]
        for v in (.538, .530, .518, .510, .501, .490, .482, .474, .462, .454,
                  .446, .435, .428, .424, .428, .443, .494, .568, .677):
            i += 1
            x += v * DT
            oil, brake = tracker.drive(4., state(x, v), i * DT, DT, "D", 0., round(oil, 3))
            self.assertEqual(brake, 0.)
            commands.append(oil)
        self.assertEqual(commands[1], commands[0])
        self.assertGreater(max(commands), commands[0])
        self.assertLess(max(commands), .006)
        self.assertLess(commands[-4], commands[-5])  # 加速刚开始变快，提前收油
        self.assertEqual(commands[-1], 0.)           # 预计冲击达到上限，松开油门

    def test_post_launch_does_not_stack_throttle_ahead_of_echo(self):
        tracker, i, x, oil = self.launch_and_coast()
        echo = round(oil, 3)
        for frame in range(i + 1, i + 24):
            x += .5 * DT
            oil, _ = tracker.drive(4., state(x, .5), frame * DT, DT, "D", 0., echo)
            self.assertLessEqual(oil, echo + tracker.LAUNCH_ECHO_LEAD)
        oil, brake = tracker.drive(0., state(x, .5), (i + 24) * DT, DT, "D", 0., echo)
        self.assertEqual(oil, 0.)
        self.assertGreater(brake, 0.)

    def test_loaded_launch_keeps_recovery_even_after_initial_trim(self):
        tracker, i, x, oil = self.launch_and_coast(.0092)
        self.assertLess(oil, tracker.MAX_START_THROTTLE)
        self.assertTrue(tracker.approach_at_speed)
        follow, _ = tracker.drive(4., state(x + .017, .53), (i + 1) * DT, DT, "D", 0., round(oil, 3))
        self.assertGreater(follow, oil)

    def test_falling_through_rolling_entry_does_not_dump_throttle(self):
        tracker = ParallelApproachTracker()
        tracker.prepare_handoff(.628, 0.)
        # 实跑交接后前 16 帧油门回显为零，随后速度从 0.183 降至 0.173 m/s。
        oil = x = 0.
        for i in range(60):
            speed = .628 - (.628 - .183) * i / 59
            echo = 0. if i < 16 else round(oil, 3)
            oil, brake = tracker.drive(.66 + i * DT, state(x, speed), i * DT, DT, "D", 0., echo)
            self.assertEqual(brake, 0.)
            if i < 16:
                self.assertLessEqual(oil, .002)
            x += speed * DT
        self.assertGreater(oil, .012)
        after, _ = tracker.drive(2.66, state(x, .173), 60 * DT, DT, "D", 0., round(oil, 3))
        self.assertGreaterEqual(after, oil)
        self.assertLessEqual(after - oil, tracker.ROLLING_RISE_PER_S * DT)

    def test_probe_requires_drive_clear_brake_and_matching_echo(self):
        tracker = ParallelApproachTracker()
        oil = 0.
        for i in range(450):
            echo = min(.009, round(oil, 3))
            oil, brake = tracker.drive(4., state(), i * DT, DT, "D", 0., echo)
            self.assertLessEqual(oil, .0096 + 1e-8)
            self.assertEqual(brake, 0.)
        self.assertGreater(oil, tracker.RESTART_PROBE_MAX)
        for i, (gear, brake, target) in enumerate((("R", 0., 4.), ("P", 0., 4.),
                                                    ("D", .001, 4.), ("D", 0., 0.)), 450):
            oil, _ = tracker.drive(target, state(), i * DT, DT, gear, brake, .010)
            self.assertEqual(oil, 0.)

    def test_stuck_at_limit_releases_and_rearms_from_small_throttle(self):
        tracker = ParallelApproachTracker()
        oil = peak = 0.
        for i in range(1200):
            oil, _ = tracker.drive(4., state(), i * DT, DT, "D", 0., round(oil, 3))
            peak = max(peak, oil)
            if tracker.release_until is not None:
                break
        self.assertEqual(peak, tracker.LOADED_START_MAX)
        self.assertEqual(oil, 0.)
        self.assertIsNotNone(tracker.release_until)
        for j in range(i + 1, i + 32):
            echo = None if j == i + 31 else (.030 if j >= i + 14 else 0.)
            self.assertEqual(tracker.drive(4., state(), j * DT, DT, "D", 0., echo)[0], 0.)
        restart, _ = tracker.drive(4., state(), (i + 32) * DT, DT, "D", 0., 0.)
        self.assertEqual(restart, tracker.START_THROTTLE)

    def test_start_and_handoff_under_drag_and_delay(self):
        cases = product((0., .628), (85, 155, 205, 240, 300, 360),
                        (0., .006, .014, .020, .023, .026), (2, 3, 5, 6), (0, 2))
        for initial, gain, load, delay, extra in cases:
            with self.subTest(initial=initial, gain=gain, load=load, delay=delay, extra=extra):
                distance, peak = run_approach(initial, gain, load, delay, extra)
                self.assertGreaterEqual(distance, 20.)
                self.assertLess(peak, 5.)


class TightParallelParkingTest(unittest.TestCase):
    # 连续场景 4 实跑车位坐标系，纵向正方向为车头方向。
    slot = geo.Box(-1, 0., 0., 0., 5.5, 2.5)
    car = geo.Car(4.814, 2.18, 2.7, .6365, 1.5)
    settings = ParallelParkingSettings(ego_length_m=car.length, ego_width_m=car.width,
                                       max_turn_deg=58., maneuver_margin_m=.025, maneuver_finish_m=.065)

    def plan(self, front=5.49, rear=-5.68, side=1):
        obstacles = (geo.Box(1, rear, 0., 0., 4., 1.81), geo.Box(2, front, 0., 0., 4., 1.69),
                     geo.Box(3, 0., -1.44 * side, 0., 50., .08))
        stage = geo.Pose(7.5, 2.89 * side, 0.)
        return planner.best_reverse(stage, self.slot, self.car, replace(self.car, wheel_angle=.665),
                                    obstacles, self.settings, .065)

    def test_tight_slot_on_either_side_and_wider_gap(self):
        for side in (1, -1):
            with self.subTest(side=side):
                plan = self.plan(side=side)
                self.assertTrue(plan.pull_up)
                end = plan.track.body_pose(plan.track.points[-1], self.car, True)
                self.assertFalse(geo.fits(end, self.car, self.slot))
                self.assertGreater(self.car.rear_pose(end).x, -self.slot.length / 2)
                self.assertFalse(self.plan(front=6.09, side=side).pull_up)

    def test_rear_car_limits_pull_up_and_can_rule_it_out(self):
        normal, closer = self.plan(), self.plan(rear=-5.10)
        self.assertGreater(closer.track.points[-1].x, normal.track.points[-1].x)
        self.assertIsNone(self.plan(rear=-4.95))

    def test_pull_up_corrects_measured_heading_in_both_directions(self):
        # 21:44:17，直行至纵向中心会使前角越过车位侧线。
        for side in (-1, 1):
            pose = geo.Pose(-.70, side * .09, side * math.radians(1.6))
            self.assertFalse(planner.pull_up_clear(pose, self.slot, self.car, (), .025))
            steer = planner.pull_up_steering(pose, self.slot, self.car, (), .025, .95)
            self.assertGreater(side * steer, 0.)
            self.assertLessEqual(abs(steer), .52)
            blocker = geo.Box(3, 2.10, 0., 0., .12, .12)
            self.assertIsNone(planner.pull_up_steering(pose, self.slot, self.car, (blocker,), .025, .95))

    def tight_controller(self):
        obj = scene.ObservedObject
        objects = (obj(-1, 0., 0., 0., 0., 0., 5.5, 2.5, "slot"),
                   obj(1, -5.68, 0., 0., 0., 0., 4., 1.81),
                   obj(2, 5.49, 0., 0., 0., 0., 4., 1.69))
        control, _ = scene._plan_parking(SimpleNamespace(), (-22., 3.), 0., (0., 0.),
                                         self.settings, objects, preview=True)
        self.assertTrue(control.pull_up)
        return control, objects

    def test_pull_up_waits_for_stillness_and_unwinding_before_drive_and_park(self):
        control, _ = self.tight_controller()
        control.phase, control.align_gear, control.steering = "align", "reverse", -.95
        stopped = VehicleState(-.70, .09, math.radians(1.6), 0., self.car.length, self.car.width)
        for i in range(9):
            cmd = control.update(replace(stopped, speed_mps=-.02), i * DT, DT, gear_echo="R")
            self.assertEqual(cmd.gear, "reverse")
        for i in range(9, 26):
            cmd = control.update(stopped, i * DT, DT, gear_echo="R")
            self.assertEqual(cmd.throttle, 0.)
            if cmd.gear == "drive":
                self.assertLessEqual(abs(cmd.steering), .02)
                break
        self.assertEqual(cmd.gear, "drive")
        for j in range(i + 1, i + 10):
            cmd = control.update(stopped, j * DT, DT, gear_echo="D", throttle_echo=0., brake_echo=0.)
        self.assertEqual(control.phase, "align")
        self.assertGreater(cmd.steering, 0.)
        parked = replace(stopped, x=-.08, y=.04, yaw_rad=0.)
        for i in range(12):
            cmd = control.update(replace(parked, speed_mps=.025), 1.5 + i * DT, DT, gear_echo="D")
            self.assertEqual(cmd.gear, "drive")
            self.assertLessEqual(cmd.brake, .05)
        for i in range(7):
            cmd = control.update(parked, 2. + i * DT, DT, gear_echo="D")
        self.assertEqual(cmd.gear, "parking")

    def test_live_obstacle_in_pull_up_sweep_stops_motion(self):
        control, objects = self.tight_controller()
        control.phase, control.align_gear = "align", "drive"
        # 车头当前在 1.66 m，沿直线补行时才会触及新增障碍。
        state_now = VehicleState(-.75, 0., 0., .10, self.car.length, self.car.width)
        new_obstacle = scene.ObservedObject(3, 2.1, 0., 0., 0., 0., .12, .12, "static")
        cmd = control.update(state_now, 1., DT, gear_echo="D", objects=(*objects, new_obstacle))
        self.assertEqual(control.phase, "blocked")
        self.assertEqual(cmd.throttle, 0.)
        self.assertGreater(cmd.brake, 0.)

    def test_pull_up_waits_for_pedal_feedback(self):
        pedals = PedalTracker()
        for _ in range(90):
            oil, brake = pedals.pull_up(.16, 0., DT, .75, 0., 0.)
            self.assertLessEqual(oil, .002)
            self.assertEqual(brake, 0.)
        for _ in range(300):
            oil, _ = pedals.pull_up(.16, 0., DT, .75, round(oil, 3), 0.)
        self.assertGreater(oil, .010)
        self.assertEqual(pedals.pull_up(.16, 0., DT, .75, oil, .001), (0., 0.))

    def test_delayed_pull_up_reaches_slot_after_breaking_static_friction(self):
        for delay, gain, load, distance in ((6, 240, .023, .47), (4, 205, .026, .77)):
            with self.subTest(delay=delay, load=load):
                pedals = PedalTracker()
                pending = deque([(0., 0.)] * delay)
                x = v = 0.
                for _ in range(int((self.settings.pull_up_timeout_s - 1.) / DT)):
                    oil, brake = pending.popleft()
                    gas, stop = pedals.pull_up(.16, v, DT, distance + .32 - x, oil, brake)
                    self.assertFalse(gas and stop)
                    pending.append((round(gas, 3), round(stop, 3)))
                    accel = forward_effort(v, oil, gain, load) - .18 - .06 * v - 55. * brake
                    new_v = max(0., v + accel * DT)
                    self.assertLess(abs(new_v - v) / DT, 5.)
                    v = new_v
                    x += v * DT
                    if x >= distance:
                        break
                self.assertGreaterEqual(x, distance)


if __name__ == "__main__":
    unittest.main()
