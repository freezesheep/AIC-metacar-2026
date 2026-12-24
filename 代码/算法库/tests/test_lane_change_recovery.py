"""车辆变道低速回归。路线相对场景 4 起点平移，踏板、阻力和转向延迟为模拟值。"""

import math
import unittest
from collections import deque
from types import SimpleNamespace

from aic_algo import ContinuousDispatcher, VehicleState
from aic_algo.core.geometry import STEERING_SPEED_LOSS
from aic_algo.tasks.lane_change.drive import PedalTracker


DT = 1 / 30


def dispatcher(side):
    def point(x, y):
        return SimpleNamespace(x=side * x, y=y, z=0.)

    route = tuple(point(x, y) for x, y in (
        (-.01, -3.9), (-.05, -1.91), (-.10, .08), (-.17, 3.25), (-.10, 4.24),
        (.20, 5.15), (2.08, 10.80), (3.84, 16.11), (4.06, 17.02), (4.06, 30.), (4., 90.)))
    scenes = (SimpleNamespace(name="车辆变道", start_point=point(0., 0.), end_point=point(4., 16.)),
              SimpleNamespace(name="车辆切出", start_point=point(4., 17.), end_point=point(4., 90.)))
    static = SimpleNamespace(route=route, roads=(), sub_scenes=scenes)
    driver = ContinuousDispatcher(static, SimpleNamespace(length=4.814, width=2.18),
                                  cruise_speed_kmh=55., curve_lateral_accel_mps2=3.5)
    driver.speed_cap_run.sent = True
    return driver


class LaneChangeRecoveryTest(unittest.TestCase):
    def test_coasting_entry_through_checkpoint_and_cutout(self):
        for side in (-1, 1):
            for delay in (1, 3, 6):
                with self.subTest(side=side, delay=delay):
                    self.run_change(side, delay, gain=12.)

    def test_sliding_stop_and_delayed_restart(self):
        for gain, load, delay in ((90., .002, 1), (155., .004, 3), (240., .006, 6), (210., .022, 3)):
            with self.subTest(gain=gain, load=load, delay=delay):
                self.run_change(1, delay, gain, load, sliding=True)

    def run_change(self, side, delay, gain, load=0., sliding=False):
        driver = dispatcher(side)
        # 日志中进场为零油门，完全滑停前的航向仍离目标车道约 12°。
        if sliding:
            x, y, heading, speed = 3.67 * side, 12.22, 90. - 11.7 * side, .09
        else:
            x, y, heading, speed = -.06 * side, -1.85, 90. + 1.2 * side, 3.023
        yaw = math.radians(heading)
        pedals = deque([(0., 0., 0.)] * delay)
        min_speed, peak, max_oil = speed, 0., 0.
        crossed = None
        for frame in range(1200):
            oil, brake, steer = pedals.popleft()
            if y >= 15. and crossed is None:
                crossed = frame
                self.assertAlmostEqual(x, 4. * side, delta=.45)
            name = "车辆变道" if crossed is None else "车辆切出"
            elapsed = (frame - (crossed or 0)) * DT
            status = SimpleNamespace(sub_scene_name=name, used_time=elapsed, time_limit=200.)
            ego = SimpleNamespace(id=1, gear="DRIVE", throttle=oil, brake=brake, steering=steer)
            message = SimpleNamespace(scene_status=status, main_vehicle=ego, obstacles=())
            state = VehicleState(x, y, yaw, speed, speed, 0., 4.814, 2.18, longitudinal_speed_mps=speed)
            cmd = driver.update(state, message, elapsed)
            self.assertEqual(cmd.gear, "D")
            self.assertEqual(cmd.throttle * cmd.brake, 0.)
            pedals.append((round(cmd.throttle, 3), round(cmd.brake, 3), cmd.steering))
            max_oil = max(max_oil, cmd.throttle)
            deadband = load if speed < .04 else load * .65 * max(0., 1. - speed / 2.)
            drag = .27 + .04 * speed + .45 * speed * steer**2 + 40. * brake
            next_speed = max(0., speed + DT * (gain * max(0., oil - deadband) - drag))
            peak = max(peak, abs(next_speed - speed) / DT)
            speed = next_speed
            min_speed = min(min_speed, speed)
            old = yaw
            yaw -= speed * DT * math.tan(.70 * steer) / (2.7 * (1. + STEERING_SPEED_LOSS * speed**2))
            x += speed * DT * math.cos((old + yaw) / 2.) + 1.50 * (math.cos(yaw) - math.cos(old))
            y += speed * DT * math.sin((old + yaw) / 2.) + 1.50 * (math.sin(yaw) - math.sin(old))
            if y >= 21.:
                break
        self.assertIsNotNone(crossed)
        self.assertGreaterEqual(y, 21.)
        self.assertLess(peak, 5.)
        self.assertAlmostEqual(x, 4. * side, delta=.5)
        if sliding:
            self.assertEqual(min_speed, 0.)
            self.assertGreater(max_oil, .0042)
        else:
            self.assertGreater(min_speed, 1.8)
            self.assertLess(crossed * DT, 9.)

    def test_probe_waits_for_echo_and_releases_after_saturation(self):
        tracker = PedalTracker()
        tracker.standing_start = None
        tracker.stall_time, tracker.pedal = .3, .0042

        def step(frame, echo, gear="D", brake=0., target=5.8):
            return tracker.start_from_rest(progress_m=0., speed=.002, elapsed_s=frame * DT,
                                           target_speed=target, gear_echo=gear, brake_echo=brake,
                                           throttle_echo=echo)

        for i in range(100):
            # 0.004 能确认 0.0044，不能继续确认 0.0048。
            oil, _ = step(i, .004)
            self.assertLessEqual(oil, .0048 + 1e-8)
        self.assertEqual(step(100, .004, brake=.04)[0], 0.)
        self.assertEqual(step(101, .004, gear="R")[0], 0.)
        oil = 0.
        for i in range(102, 1200):
            oil, phase = step(i, round(oil, 3))
            self.assertLessEqual(oil, tracker.RESTART_MAX)
            if oil == 0.:
                break
        self.assertEqual(phase, "变道重启等待松油")
        self.assertEqual(step(i + 20, .030)[0], 0.)
        self.assertEqual(step(i + 21, 0.)[0], tracker.START_THROTTLE)
        self.assertIsNone(step(i + 22, .004, target=0.))


if __name__ == "__main__":
    unittest.main()
