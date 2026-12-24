"""第二版控制器专项回归。使用合成轨迹和独立执行器模型，不启动平台。"""
from itertools import product
import json
import math
import unittest

from patrol.control import Controller, DRIVE, PARKING
from patrol.plant import Plant


def path(speed, target=3.8, k=0., *, status="drive", park=False):
    points = []
    for j in range(7):
        delta = min(1.45*j*.2, max(-1.9*j*.2, target-speed))
        points.append(dict(t_s=j*.2, speed_mps=speed+delta, curvature=k))
    return dict(path=points, status=status, park_allowed=park)


def sample(t, speed=0., gear=DRIVE, x=0., brake=0.):
    return dict(scene_status=dict(used_time=t), pose_gnss=dict(pos_x=x, pos_y=0.),
                main_vehicle=dict(speed=speed, gear=gear, brake=brake))


class TestControl(unittest.TestCase):
    def setUp(self):
        self.control = Controller()

    def test_signed_and_duplicate(self):
        plan = path(0.)
        begin = self.control.update(sample(0., -.10), plan)
        self.assertIsNone(begin["accel_mps2"])
        out = self.control.update(sample(.1, .02), plan)
        self.assertAlmostEqual(out["accel_mps2"], 1.20)
        self.assertEqual(out, self.control.update(sample(.1, .02), plan))
        self.assertIsNone(self.control.update(sample(0.), plan)["accel_mps2"])
        json.dumps(out, allow_nan=False)

    def test_gear_release_rollback_and_peak(self):
        plan = path(0.)
        for frame in [sample(0., gear=PARKING), sample(.2, brake=.02), sample(.3)]:
            cmd = self.control.update(frame, plan)["command"]
            self.assertEqual(cmd["gear"], DRIVE)
            self.assertEqual(cmd["throttle"], 0.)
        self.assertGreater(self.control.update(sample(.5), plan)["command"]["throttle"], 0.)
        peak = self.control.update(sample(.6, .6), plan)
        self.assertAlmostEqual(peak["accel_mps2"], 6.)  # 不得隐藏已发生的超限
        self.assertEqual(peak["command"]["throttle"], 0.)
        rollback = self.control.update(sample(.9, -.18), plan)["command"]
        self.assertEqual(rollback["gear"], DRIVE)
        self.assertGreater(rollback["brake"], 0.)

    def test_park_confirmation_and_veto(self):
        hold = path(0., 0., status="hold", park=True)
        for frame in [sample(0., .12), sample(.1), sample(.3, x=.02)]:
            self.assertEqual(self.control.update(frame, hold)["command"]["gear"], DRIVE)
        out = self.control.update(sample(.55, x=.02), hold)
        self.assertEqual(out["command"]["gear"], PARKING)
        self.assertFalse(out["parked"])
        echo = sample(.65, gear=PARKING, x=.02)
        self.assertTrue(self.control.update(echo, hold)["parked"])
        veto = self.control.update(echo, path(0., status="reposition"))
        self.assertEqual(veto["command"]["gear"], DRIVE)
        self.assertFalse(veto["parked"])

    def test_turn_and_limit(self):
        for k in (-.18, .18):
            plan = path(3.9, 3.9, k)
            plan["speed_limit_mps"] = 2.2
            for i in range(6):
                out = self.control.update(sample(i*.1, 3.9), plan)
            self.assertLess(out["command"]["steering"]*k, 0.)
            self.assertLessEqual(abs(out["curvature"])*3.9**2, 1.85)
            self.assertLessEqual(out["target_mps"], 2.2)
            self.assertGreater(out["command"]["brake"], 0.)

    def test_blocked_and_inconsistent_path(self):
        out = self.control.update(sample(0., 2.), path(2.))
        self.assertGreater(out["command"]["throttle"], 0.)
        for t, plan in [(0., dict(path=[], status="blocked")), (.2, path(2., k=float("nan")))]:
            safe = self.control.update(sample(t, 2.), plan)
            self.assertEqual(safe["phase"], "blocked")
            self.assertGreater(safe["command"]["brake"], 0.)
            self.assertEqual(safe["command"]["throttle"], 0.)
            json.dumps(safe, allow_nan=False)

    def test_delayed_drive_yield_restart_park(self):
        for gain, delay, k in [(1., .12, 0.), (.75, .23, .18), (1.30, .23, -.18)]:
            with self.subTest(gain=gain, delay=delay, curvature=k):
                c = Controller()
                car = Plant(delay_s=delay, gain=gain, startup_s=1.)
                for i in range(260):
                    if i < 100 or 140 <= i < 220:
                        plan = path(car.speed, k=k)
                    elif i < 140:
                        plan = dict(path=[], status="blocked")
                    else:
                        ready = car.speed < .05
                        plan = path(car.speed, 0., status="hold" if ready else "yield", park=ready)
                    out = c.update(car.sample(), plan)
                    cmd = out["command"]
                    self.assertEqual(cmd["throttle"]*cmd["brake"], 0.)
                    self.assertLessEqual(abs(out["target_accel_mps2"]), 3.)
                    if i < 220:
                        self.assertEqual(cmd["gear"], DRIVE)
                    car.step(cmd, .10)
                    if i in (99, 219):
                        self.assertGreater(car.speed, 2.7 if k else 3.5)
                    if i == 139:
                        self.assertAlmostEqual(car.speed, 0.)
                self.assertLess(car.peak_accel, 5.)
                self.assertTrue(out["parked"])

    def test_cruise_and_stop_envelope(self):
        # 216 组工况。恒定曲率巡航 11 s，再按轨迹降至零。停距用车速积分独立计算。
        scenarios = product((.75, 1., 1.3, 1.4), (.05, .10, .17), (.08, .15, .23),
                            (0., .12, .18), (0., 3.))
        for gain, dt, delay, k, startup in scenarios:
            with self.subTest(gain=gain, dt=dt, delay=delay, k=k, startup=startup):
                actor = Plant(gain=gain, delay_s=delay, startup_s=startup)
                control = Controller()
                peak_lateral = distance = 0.
                ideal = None
                while actor.t < 17.:
                    v = actor.speed
                    if actor.t < 11.:
                        plan = path(v, 3.8, k)
                    else:
                        if ideal is None:
                            self.assertGreater(v, 2.8 if k else 3.5)
                            ideal = v*v/(2*1.9)
                        plan = path(v, 0., k, status="yield")
                    cmd = control.update(actor.sample(), plan)["command"]
                    actor.step(cmd, dt)
                    peak_lateral = max(peak_lateral, actor.speed**2*abs(actor._curvature()))
                    if ideal is not None:
                        distance += .5*(actor.speed+v)*dt
                self.assertAlmostEqual(actor.speed, 0.)
                self.assertLess(actor.peak_accel, 5.)
                self.assertLessEqual(peak_lateral, 1.85)
                self.assertLess(distance-ideal, 1.)


if __name__ == "__main__":
    unittest.main()
