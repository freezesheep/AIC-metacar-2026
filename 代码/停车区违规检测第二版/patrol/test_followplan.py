"""异步控制复用时空轨迹时的时间对齐与失效检查。"""
from copy import deepcopy
import math
import unittest

from patrol.control import Controller, DRIVE, LATERAL, PARKING
from patrol.plant import Plant
from patrol.test_control import path, sample


class FollowPlanTests(unittest.TestCase):
    def test_shifted_preview_and_steering(self):
        plan = path(1.)
        for i, p in enumerate(plan["path"]):
            p["curvature"] = .02 * (i-1)
        original = deepcopy(plan)
        c = Controller()
        for age in (0., .05, .10, .2, .33, .5):
            out = c.update(sample(7.+age, 1.), plan, age_s=age)
            self.assertAlmostEqual(out["target_mps"], 1.+1.45*(.6+age))
            self.assertAlmostEqual(out["curvature"], .1*age)
            self.assertAlmostEqual(out["command"]["steering"], -math.atan(2.7*.1*age)/.68)
        self.assertEqual(original, plan)

    def test_brake_before_turn_and_ignore_passed_curve(self):
        plan = path(3.9, 3.9)
        plan["path"][4]["curvature"] = .18
        c = Controller()
        for age in (0., .2, .4):
            out = c.update(sample(age, 3.9), plan, age_s=age)
            self.assertAlmostEqual(out["target_mps"], math.sqrt(LATERAL/.18)+1.55*(.4-age))
        self.assertGreater(out["command"]["brake"], 0.)
        self.assertEqual(c.update(sample(.9, 3.9), plan, age_s=.9)["target_mps"], 3.9)

    def test_wait_until_planned_departure(self):
        plan = path(0., status="yield")
        for i, p in enumerate(plan["path"]):
            p["speed_mps"] = max(0., (i-2)*.29)
        c = Controller()
        for age in (0., .2, .399):
            out = c.update(sample(age), plan, age_s=age)
            self.assertEqual(out["target_mps"], 0.)
            self.assertGreater(out["command"]["brake"], 0.)
        self.assertEqual(c.update(sample(.4), plan, age_s=.4)["phase"], "release")
        self.assertEqual(c.update(sample(.6), plan, age_s=.6)["phase"], "launch")

    def test_bad_age_and_missing_solution_stop_even_on_duplicate(self):
        for age in (-.01, math.nan, math.inf, 1.2, 2.):
            c = Controller()
            plan = path(2.)
            self.assertGreater(c.update(sample(3., 2.), plan)["command"]["throttle"], 0.)
            for t in (3., 3.1):
                out = c.update(sample(t, 2.), plan, age_s=age)
                self.assertEqual(out["phase"], "blocked")
                self.assertEqual(out["command"]["throttle"], 0.)
                self.assertGreater(out["command"]["brake"], 0.)
        self.assertEqual(Controller().update(sample(1., 2.), dict(status="blocked"),
                                             age_s=.08)["phase"], "blocked")

    def test_expired_parking_authorization(self):
        c = Controller()
        plan = path(0., 0., status="hold", park=True)
        c.update(sample(1.), plan)
        self.assertEqual(c.update(sample(1.25), plan, age_s=.25)["command"]["gear"], PARKING)
        self.assertTrue(c.update(sample(1.3, gear=PARKING), plan, age_s=.3)["parked"])
        expired = c.update(sample(1.4, gear=PARKING), plan, age_s=1.3)
        self.assertFalse(expired["parked"])
        self.assertEqual(expired["command"]["gear"], PARKING)

    def test_faster_controller_than_planner(self):
        # 20 Hz 遥测、5 Hz 重规划、100 ms 感知规划耗时，保留额外执行器迟滞。
        for gain, delay in ((.75, .08), (1., .12), (1.3, .23)):
            actor = Plant(gear=DRIVE, gain=gain, delay_s=delay)
            c = Controller()
            plan = dict(status="blocked")
            source = 0.
            for i in range(240):
                if i % 4 == 0:
                    pending = (actor.t, path(actor.speed, 3.7 if i < 160 else 0.))
                if i % 4 == 2:
                    source, plan = pending
                cmd = c.update(actor.sample(), plan, age_s=actor.t-source)["command"]
                actor.step(cmd, .05)
                if i == 159:
                    self.assertGreater(actor.speed, 3.4)
            self.assertLess(actor.peak_accel, 5.)
            self.assertAlmostEqual(actor.speed, 0.)
