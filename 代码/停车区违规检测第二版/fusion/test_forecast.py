"""独立时序和障碍物占用测试，不需要真实记录或网络权重。"""
import json
import math
import unittest

import numpy as np

from . import Fusion
from .forecast import Kinematics
from .geometry import Observation, barrier_radius
from .tracking import Tracker
from .test_fusion import box, sample


def observation(point, partial=False, confidence=.92):
    return Observation(np.asarray(point, float),"vehicle",confidence,1.35 if partial else .15,{"0"},partial)


class MotionTests(unittest.TestCase):
    def test_early_crossing_keeps_motion_unknown_until_confirmed(self):
        for distance,expected in ((.88,True),(.1,False)):
            tracker=Tracker()
            tracker.update([observation((7.,15.))],0.)
            obj=tracker.update([observation((7.,15.-distance))],.24)[0]
            self.assertEqual(obj["motion"],"unknown")
            self.assertEqual(obj["vxy_mps"],[0.,0.])
            self.assertEqual("tentative_vxy_mps" in obj,expected)
            if expected:
                self.assertLess(obj["tentative_vxy_mps"][1],-3.)
                self.assertEqual(tracker.update([], .37)[0]["tentative_vxy_mps"],
                                 obj["tentative_vxy_mps"])
                self.assertNotIn("tentative_vxy_mps",tracker.update([], .55)[0])

    def trace(self, position, n=18):
        tracker=Tracker()
        for i in range(n):
            r=tracker.update([observation(position(.2*i))], .2*i)[0]
        json.dumps(r,allow_nan=False)
        return tracker,r

    def test_turn_direction_and_ade(self):
        for sign in (-1,1):
            def arc(t):
                return np.array([5.4*math.sin(.5*t),sign*5.4*(1.-math.cos(.5*t))])
            _,r=self.trace(arc)
            self.assertEqual(r["prediction_model"],"turn")
            self.assertGreater(sign*r["yaw_rate_rad_s"],.35)
            forecast=r["predictions"][-1]["xy_m"]
            tangent=np.array(r["xy_m"])+2.*np.array(r["vxy_mps"])
            self.assertLess(math.dist(forecast,arc(5.4)),math.dist(tangent,arc(5.4))*.50)

    def test_braking_never_predicts_spontaneous_reverse(self):
        kine=Kinematics(np.array([1.,0.]),.2,-2.,0.)
        offset,v=kine.advance(2.)
        self.assertGreater(offset[0],0.)
        self.assertLess(offset[0],.40)
        self.assertEqual(math.hypot(*v),0.)

    def test_deceleration(self):
        _,r=self.trace(lambda t:[4.2*t-.5*t*t, 0.])
        self.assertLess(r["acceleration_mps2"],-.60)
        self.assertLess(r["predictions"][2]["xy_m"][0]-r["xy_m"][0],.9)

    def test_reverse_and_restart(self):
        _,r=self.trace(lambda t:[2.-abs(t-1.4), 0.],n=22)
        self.assertLess(r["vxy_mps"][0],-.70)
        _,r=self.trace(lambda t:[max(0.,t-1.4)*1.8,0.])
        self.assertEqual(r["motion"],"moving")
        self.assertGreater(r["vxy_mps"][0],1.)

    def test_stopped_and_noise(self):
        _,r=self.trace(lambda t:[3.2+.04*math.sin(t*18),.04*math.cos(t*17)])
        self.assertEqual(r["motion"],"stationary")
        self.assertEqual(r["predictions"][2]["xy_m"],r["xy_m"])

    def test_missing_and_truncated_do_not_accelerate(self):
        tracker,r=self.trace(lambda t:[2.*t,0.])
        missing=tracker.update([],3.65)[0]
        cut=tracker.update([observation([8.5,1.3],True)],3.9)[0]
        self.assertEqual(cut["full_hits"],r["full_hits"])
        self.assertEqual(missing["prediction_model"],"linear")
        self.assertLess(abs(cut["vxy_mps"][0]-2.),.2)
        self.assertGreater(cut["predictions"][-1]["sigma_m"],r["predictions"][-1]["sigma_m"])
        self.assertEqual(tracker.update([],4.4)[0]["motion"],"unknown")
        self.assertEqual(tracker.update([],5.2),[])

    def test_ego_moves_past_parked_car(self):
        fusion=Fusion()
        for i in range(10):
            displacement=i*.22
            depth=8.-displacement
            half=120./depth
            bbox=dict(label="vehicle",xyxy=[320-half,243.,320+half,240.+240./depth],confidence=.95)
            r=fusion.update(sample(i*.2,ego_x=displacement),{"0":[bbox]})
        self.assertEqual(r["tracks"][0]["motion"],"stationary")

    def test_barrier_type_and_extent(self):
        radii={}
        for kind in ("water_barrier","guardrail","fence","warning_board",None):
            f=Fusion()
            det=dict(box(label="barrier"),subtype=kind)
            r=f.update(sample(.1),{"0":[det]})["tracks"][0]
            self.assertEqual(r["subtype"],kind)
            radii[kind]=r["occupancy_radius_m"]
            self.assertGreater(radii[kind],.75)
        self.assertGreater(radii["guardrail"],radii["fence"])
        self.assertGreater(radii["fence"],radii["water_barrier"])
        self.assertGreater(barrier_radius("water_barrier",2.),radii["water_barrier"])
        self.assertLessEqual(barrier_radius("guardrail",99.),2.35)

    def test_barrier_subtype_jitter(self):
        f=Fusion()
        for i,kind in enumerate(["guardrail"]*4+["fence"]):
            det=dict(box(label="barrier"),subtype=kind)
            r=f.update(sample(.2*i),{"0":[det]})["tracks"][0]
        self.assertEqual(r["subtype"],"guardrail")
        self.assertGreater(r["occupancy_radius_m"],1.95)
