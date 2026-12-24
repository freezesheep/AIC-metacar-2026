"""运动估计器的独立边界测试，不依赖录像或指定车道。"""
import math
import unittest

import numpy as np

from .forecast import Kinematics, MotionHistory
from .geometry import Observation


def measure(xy):
    return Observation(np.asarray(xy, dtype=float), "vehicle", .9, .78, {"0"}, False)


def distant_history(rate):
    """真实纵深存在较大抖动，卡尔曼速度滞后半秒。"""
    history = MotionHistory()
    for i in range(15):
        t = .17*i
        a = rate*t
        xy = np.array([2.8*math.sin(a)/rate, 2.8*(1.-math.cos(a))/rate]
                      if rate else [2.8*t, 0.])
        xy += np.array([.20*math.sin(21.*t), .03*math.cos(11.*t)])
        lag = rate*(t-.50)
        v = 2.8*np.array([math.cos(lag), math.sin(lag)])
        history.append(t, measure(xy), v, .45)
    return history, t


class MotionChanges(unittest.TestCase):
    def test_fast_camera_retains_time_span_and_latest_measurement(self):
        history = MotionHistory()
        for i in range(181):
            t = i / 60
            a = .4*t
            history.append(t, measure([7.*math.sin(a), 7.*(1-math.cos(a))]),
                           2.8*np.array([math.cos(a),math.sin(a)]), .2)
        self.assertEqual(history.samples[-1][0], 3.)
        self.assertGreater(3.-history.samples[0][0], 2.)
        self.assertAlmostEqual(history.estimate.yaw_rate, .4, delta=.10)

    def test_distant_turn_and_straight(self):
        for rate in (-.42, 0., .42):
            model = distant_history(rate)[0].estimate
            self.assertAlmostEqual(model.yaw_rate, rate, delta=.10)
            self.assertAlmostEqual(model.acceleration, 0., delta=.05)
            if rate:
                self.assertGreater(model.turn_hold, .8)

    def test_stale_forecast_and_reappearance(self):
        history, t = distant_history(-.42)
        xy = np.asarray(history.samples[-1][1:3])
        a = history.forecast(t, xy, .3, "moving", False)
        b = history.forecast(t+.4, xy, .3, "moving", True)
        c = history.forecast(t+.9, xy, .3, "moving", True)
        self.assertGreater(b["velocity_sigma_mps"], a["velocity_sigma_mps"])
        self.assertEqual(c["prediction_model"], "unknown")
        self.assertEqual(c["vxy_mps"], [0., 0.])
        history.append(t+1.15, measure(xy), np.zeros(2), .8)
        self.assertEqual(len(history.samples), 1)
        self.assertEqual(history.estimate.yaw_rate, 0.)
        self.assertEqual(history.estimate.acceleration, 0.)

    def test_turn_not_applied_twice_during_gap(self):
        history, t = distant_history(.42)
        model = history.estimate
        base = np.asarray(history.samples[-1][1:3])
        current = base+model.advance(.4)[0]
        result = history.forecast(t+.4, current, .4, "moving", False)
        for item in result["predictions"]:
            np.testing.assert_allclose(item["xy_m"], base+model.advance(.4+item["dt_s"])[0],
                                       atol=.001)

    def test_positive_acceleration_fades(self):
        model = Kinematics(np.array([1., 0.]), .2, acceleration=1.)
        _, half = model.advance(.5)
        _, one = model.advance(1.)
        _, two = model.advance(2.)
        self.assertGreater(one[0], half[0])
        self.assertGreater(two[0], one[0])
        self.assertLess(two[0]-one[0], one[0]-1.)
        self.assertLess(two[0], 2.)

    def test_duplicate_time_cannot_start_or_steer(self):
        history, t = distant_history(0.)
        previous = history.estimate
        for dt in (0., -.3):
            history.append(t+dt, measure([50., 50.]), np.ones(2), .1)
        self.assertIs(history.estimate, previous)
