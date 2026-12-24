"""十字路口绿灯起步。动力增益、静摩擦阈值和执行延迟均为离线假设。"""

import itertools
import unittest
from collections import deque

from . import test_library as fixtures
from aic_algo.tasks.crossroad.drive import PedalTracker


class CrossroadLaunchTest(unittest.TestCase):
    def test_restart_either_side_of_line_with_delayed_pedals(self):
        cases = itertools.product((True, False), (1, 3, 5), (475., 620.), (.0072, .0078), (True, False))
        for before, lag, gain, threshold, timer in cases:
            with self.subTest(before=before, lag=lag, gain=gain, threshold=threshold, timer=timer):
                adapter, msg, signal = fixtures.IntersectionStopTest()._adapter("十字路口通行")
                signal.name = "GREEN"
                ego = msg.main_vehicle
                pending = deque([(0., 0.)] * lag)
                # 停止线 x=25 m。线后案例车头约越线 3.8 m，和 13:14 的日志一致。
                start = x = 20.44 if before else 26.4
                speed = accel = 0.
                gears = ["D"]
                moved = False
                for i in range(30 * 15):
                    if timer:
                        msg.traffic_light_groups[0].traffic_lights[0].straight_remaining_time = 15. - i / 30
                    gas, brake = pending.popleft()
                    ego.brake = 1. if ego.gear == "PARKING" else brake
                    ego.throttle = round(gas, 3)
                    cmd = adapter.update(fixtures._state(x=x, speed=speed), i / 30, 1 / 30, msg)
                    if gears[-1] != cmd.gear:
                        self.assertEqual((cmd.throttle, ego.throttle), (0., 0.))
                        gears.append(cmd.gear)
                    self.assertLessEqual(cmd.throttle, .008)
                    self.assertFalse(cmd.throttle and cmd.brake)
                    if before and cmd.throttle > .007:
                        self.assertEqual(gears, ["D", "P", "D"])
                    if not moved and speed > .01:
                        self.assertLessEqual(cmd.throttle, .0048)
                        moved = True
                    ego.gear = "PARKING" if cmd.gear == "P" else "DRIVE"
                    pending.append((cmd.throttle, cmd.brake))
                    if speed < .01 and gas < threshold:
                        accel = 0.
                    else:
                        accel += (gain * gas - 36 * brake - .20 - accel) / (30 * .095)
                    self.assertLess(abs(accel), 5.)
                    speed = max(0., speed + accel / 30)
                    x += speed / 30
                    if x - start >= 1.:
                        break
                self.assertTrue(moved)
                self.assertGreaterEqual(x - start, 1.)
                self.assertEqual(gears, ["D", "P", "D"] if before else ["D"])

    @staticmethod
    def _probe(tracker, i, **kwargs):
        frame = dict(allowed=True, red_stop=False, position=(0., 0.), speed=0., elapsed_s=i/30,
                     throttle_echo=.007, brake_echo=0., gear_echo="D")
        frame.update(kwargs)
        return tracker.green_retry(**frame)

    def test_stall_confirmation_requires_echo_and_no_motion(self):
        for invalid in (dict(throttle_echo=None), dict(throttle_echo=.005), dict(brake_echo=.1),
                        dict(gear_echo="P"), dict(speed=.02), dict(allowed=False)):
            tracker = PedalTracker()
            tracker.standing_start.throttle = .007
            for i in range(60):
                self.assertIsNone(self._probe(tracker, i, **invalid))
            self.assertLessEqual(tracker.standing_start.throttle, .007)
        tracker = PedalTracker()
        tracker.standing_start.throttle = .007
        for i in range(90):
            self.assertIsNone(self._probe(tracker, i, position=(i*.0005, 0.)))
        self.assertEqual(tracker.standing_start.throttle, .007)

    def test_probe_aborts_on_red_obstruction_or_reverse_gear(self):
        for event in (dict(red_stop=True), dict(allowed=False), dict(gear_echo="R")):
            tracker = PedalTracker()
            tracker.standing_start.throttle = .007
            for i in range(24):
                self.assertIsNone(self._probe(tracker, i))
            self.assertGreater(tracker.standing_start.throttle, .007)
            self.assertIsNone(self._probe(tracker, 24, **event))
            self.assertLessEqual(tracker.standing_start.throttle, .0048)

    def test_unresponsive_or_excessive_throttle_cancels_until_next_release(self):
        for mode in ("stuck", "rounded", "excess"):
            tracker = PedalTracker()
            tracker.standing_start.throttle = .007
            for i in range(100):
                echo = {"stuck": .007, "rounded": round(tracker.standing_start.throttle, 3),
                        "excess": .02}[mode]
                phase = self._probe(tracker, i, throttle_echo=echo)
                if phase:
                    break
            self.assertEqual(phase, "起步探测终止")
            self.assertIsNone(tracker.standing_start)
            self.assertEqual(self._probe(tracker, i+1), phase)
            self.assertIsNone(self._probe(tracker, i+2, red_stop=True))
            self.assertIsNone(self._probe(tracker, i+3))
