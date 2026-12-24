"""时空规划安全边界和输入检查，使用独立合成场景。"""
import json
import math
import unittest

import numpy as np

from . import Planner, Tuning
from .evaluate_scenarios import Actor, Case, World, scenes, run
from .field import DT, RESOLUTION, TIMES, Traffic, pixels


class PlanningTests(unittest.TestCase):
    def test_cross_traffic_yields_early_and_turns_behind(self):
        for side in (-1,1):
            for early in (False,True):
                actor=Actor(8.,14.*side,0.,-3.*side) if early else Actor(14.,6.*side,0.,-2.5*side)
                w=World(Case("cross",(actor,),speed=3.5,half_road=150.),61)
                s,o,g=w.inputs(0.)
                track=o["tracks"][0]
                if early:
                    track.update(motion="unknown",tentative_vxy_mps=track["vxy_mps"],vxy_mps=[0.,0.])
                cfg=Tuning(realtime=True,brake_delay_s=.45,axle_offset_m=1.45,
                           max_speed_mps=3.9,cruise_mps=3.3)
                line=[w.xy(x,0.) for x in (0.,6.,12.,18.,24.)]
                plan=Planner(cfg).plan(s,o,g,goal_xy=line[3],route_xy=line)
                self.assertTrue(plan["path"])
                if early:
                    self.assertEqual(plan["debug"]["provisional"],1)
                    self.assertGreater(plan["debug"]["crossing_reject"],0)
                    self.assertLess(plan["path"][2]["speed_mps"],2.8)
                else:
                    self.assertEqual(plan["debug"]["turn_branches"],2)
                    self.assertGreater(side*plan["path"][2]["curvature"],.1)

    def test_camera_switch_retains_previous_occupancy_then_expires(self):
        traffic=Traffic()
        car=dict(label="vehicle",id=1,motion="moving",xy_m=[0.,0.],vxy_mps=[2.5,0.],
                 partial=True,cameras=["0"],sigma_m=.5,predictions=[])
        traffic.split([car],1.)
        changed=dict(car,xy_m=[.7,.3],vxy_mps=[2.,2.],cameras=["1"],partial=False)
        _,active=traffic.split([changed],1.04)
        self.assertEqual(len(active),2)
        old=next(o for o in active if o.get("continuation"))
        np.testing.assert_allclose(old["xy_m"],[.1,0.])
        self.assertAlmostEqual(old["predictions"][0]["xy_m"][0],1.35)
        self.assertEqual(len(traffic.split([changed],1.90)[1]),1)
        self.assertFalse(traffic.split([],3.60)[1])

    def test_empty_scene_and_limits(self):
        world=World(Case("open",speed=.5),401)
        p=Planner()
        inputs=world.inputs(0.)
        before=inputs[2].copy()
        r=p.plan(*inputs,goal_xy=world.xy(24,2))
        self.assertIn(r["status"],("drive","avoid"))
        self.assertEqual(p.field.layers.shape,(51,200,200))
        self.assertFalse(r["park_allowed"])
        self.assertFalse(r["hazards"])
        np.testing.assert_array_equal(inputs[2],before)
        json.dumps(r,allow_nan=False)
        path=r["path"]
        for a,b in zip(path,path[1:]):
            self.assertAlmostEqual(b["t_s"]-a["t_s"],DT)
            self.assertGreaterEqual(b["speed_mps"],0.)
            self.assertLessEqual(b["speed_mps"],p.config.max_speed_mps+.001)
            acc=(b["speed_mps"]-a["speed_mps"])/DT
            self.assertLessEqual(acc,p.config.accel_mps2+.001)
            self.assertGreaterEqual(acc,-p.config.brake_mps2-.001)
            self.assertLessEqual(abs(b["curvature"]),1./p.config.radius_m+.001)
            self.assertLessEqual(abs(b["curvature"]-a["curvature"]),p.config.curvature_rate*DT+.001)
            self.assertLessEqual(abs(b["curvature"])*b["speed_mps"]**2,p.config.max_lateral_mps2+.01)
        self.assertEqual(path[-1]["speed_mps"],0.)

    def test_future_and_error_envelope(self):
        world=World(Case("rear",(Actor(-16.,0.,4.),),speed=1.),44)
        p=Planner()
        r=p.plan(*world.inputs(0.),park=True)
        self.assertTrue(r["debug"]["stop_exposed"])
        self.assertEqual(r["status"],"reposition")
        self.assertFalse(r["park_allowed"])
        self.assertEqual(p.field.layers[0,100,100],0)
        self.assertIn(2,p.field.layers[:,100,100])
        np.testing.assert_array_equal(p.field.future,
                                      np.maximum.accumulate(p.field.envelope[::-1],axis=0)[::-1])
        h=r["hazards"][0]
        self.assertEqual(h["points"][-1]["t_s"],TIMES[-1])
        z=h["zones"][0]
        def side(poly):
            return math.dist(poly[0],poly[3])
        self.assertGreater(side(z["hard"][10]),side(z["hard"][0]))
        self.assertGreater(side(z["soft"][10]),side(z["hard"][10]))
        self.assertGreater(r["path"][3]["speed_mps"],.2)

    def test_crossing_can_yield_before_arrival(self):
        world=World(scenes(-1)[3],778)
        p=Planner()
        r=p.plan(*world.inputs(0.),goal_xy=world.xy(30,0))
        self.assertNotEqual(r["status"],"blocked")
        self.assertTrue(r["debug"]["collision_reject"])
        for pt in r["path"]:
            f=p.field.frame
            angle=pt["yaw_rad"]-f.yaw
            poses=f.local(pt["xy_m"])+f.axial[:,None]*[math.cos(angle),math.sin(angle)]
            u,v=pixels(poses).T
            i=round(pt["t_s"]/DT)
            self.assertLess(p.field.envelope[i,v,u].max(),3)
            if pt["speed_mps"]<.18:
                self.assertLess(p.field.future[i,v,u].max(),2)

    def test_coast_then_remember_observed_passage(self):
        w=World(Case("cross",(Actor(0.,-1.,0.,3.),),speed=0.),12)
        p=Planner()
        p.plan(*w.inputs(0.))
        p.plan(*w.inputs(.4))
        for t,coast in ((.8,True),(2.4,False)):
            s,r,g=w.inputs(t)
            r["tracks"]=[]
            g.fill(1)
            result=p.plan(s,r,g,park=True)
            self.assertEqual(bool(result["hazards"]),coast)
            self.assertTrue(result["debug"]["stop_exposed"])
            self.assertFalse(result["park_allowed"])
            self.assertNotEqual(result["status"],"hold")
        # 回放回跳不可沿用后续帧的轨迹和驻车依据。
        s,r,g=w.inputs(.1)
        r["tracks"]=[]
        g.fill(1)
        self.assertFalse(p.plan(s,r,g,park=True)["debug"]["stop_exposed"])

    def test_park_must_be_observed_and_still(self):
        w=World(Case("empty",speed=0.),100)
        p=Planner()
        for t in (0.,.3,.6,.9,1.2):
            a=p.plan(*w.inputs(t),park=True)
            self.assertEqual(a["park_allowed"],t>=1.)
            self.assertEqual(a["status"],"hold")
        s,r,g=w.inputs(1.4)
        r["warnings"]=["missing_camera_3"]
        self.assertFalse(p.plan(s,r,g,park=True)["park_allowed"])
        for t in (1.6,1.9,2.4):
            s,r,g=w.inputs(t)
            r["fresh_cameras"]=["0","1","2"]
            self.assertFalse(p.plan(s,r,g,park=True)["park_allowed"])

    def test_tentative_approach_revokes_park_without_creating_a_lane(self):
        w=World(Case("empty",speed=0.),100)
        p=Planner()
        for t in (0.,.4,.8,1.2):
            plan=p.plan(*w.inputs(t),park=True)
        self.assertTrue(plan["park_allowed"])
        f=p.field.frame
        car=dict(id=5,label="vehicle",confirmed=True,full_hits=4,sigma_m=.3,
                 motion="unknown",xy_m=w.xy(-8.,0.),vxy_mps=[0.,0.],
                 tentative_vxy_mps=([2.,0.]@f.rot.T).tolist())
        for t,other in ((1.3,dict(car,motion="stationary")),
                        (1.4,dict(car,xy_m=w.xy(-8.,4.))),
                        (1.5,dict(car,xy_m=w.xy(8.,0.))),
                        (1.6,dict(car,full_hits=1)),(1.7,car)):
            sample,obs,grid=w.inputs(t)
            obs["tracks"]=[other]
            plan=p.plan(sample,obs,grid,park=True)
            self.assertEqual(plan["park_allowed"],t<1.7)
        self.assertTrue(plan["debug"]["pending_approach"])
        self.assertFalse(p.traffic.passages)
        for t in (1.8,2.2,2.6,3.0):
            self.assertEqual(p.plan(*w.inputs(t),park=True)["park_allowed"],t>=2.8)

    def test_unknown_space_and_infeasible_road(self):
        w=World(Case("empty",speed=0.),290)
        s,r,g=w.inputs(0.)
        g.fill(0)
        self.assertEqual(Planner().plan(s,r,g)["status"],"blocked")
        s,r,g=World(scenes(1)[9],1339).inputs(0.)
        a=Planner().plan(s,r,g)
        self.assertEqual((a["status"],a["path"],a["park_allowed"]),("blocked",[],False))

    def test_park_denied_when_only_ego_visible_or_sensor_fault(self):
        w=World(Case("empty",speed=0.),561)
        p=Planner()
        for t in (0.,.4,.8,1.2):
            s,r,g=w.inputs(t)
            g[g!=6]=0
            self.assertFalse(p.plan(s,r,g,park=True)["park_allowed"])
        for t in (2.,3.2):
            self.assertFalse(p.plan(*w.inputs(t),park=True)["park_allowed"])
        for t in (3.6,4.,4.4):
            s,r,g=w.inputs(t)
            plan=p.plan(s,r,g,park=True)
        self.assertTrue(plan["park_allowed"])
        r["warnings"]=["no_calibration"]
        self.assertFalse(p.plan(s,r,g,park=True)["park_allowed"])

    def test_irregular_inputs(self):
        w=World(Case("empty"),45)
        s,r,g=w.inputs(.2)
        r["time_s"]=.4
        with self.assertRaises(ValueError):
            Planner().plan(s,r,g)
        with self.assertRaises(ValueError):
            Tuning(radius_m=0.)
        with self.assertRaises(ValueError):
            Planner().plan(*w.inputs(0.),goal_xy=(math.nan,1.))

    def test_realtime_keeps_limits_and_stopping_horizon(self):
        counts=[]
        for v,mode in ((0.,"launch"),(2.,"cruise")):
            w=World(Case("open",speed=v),81)
            route=[w.xy(0.,0.),w.xy(20.,0.)]
            for realtime in (True,False):
                cfg=Tuning(realtime=realtime,axle_offset_m=1.45,brake_delay_s=.45)
                r=Planner(cfg).plan(*w.inputs(0.),route_xy=route)
                self.assertEqual(r["debug"]["search_mode"],mode if realtime else "full")
                self.assertTrue(r["debug"]["following_route"])
                self.assertEqual(r["path"][-1]["t_s"],6.)
                self.assertEqual(r["path"][-1]["speed_mps"],0.)
                for a,b in zip(r["path"],r["path"][1:]):
                    accel=(b["speed_mps"]-a["speed_mps"])/DT
                    self.assertLessEqual(accel,cfg.accel_mps2+.001)
                    self.assertGreaterEqual(accel,-cfg.brake_mps2-.001)
                counts.append(r["debug"]["candidates"])
        self.assertLess(counts[0],counts[2])
        self.assertLess(counts[2],counts[3])

    def test_realtime_complex_scenes_use_full_lattice(self):
        for side in (-1,1):
            for i in (1,2,3,5,7,8,9):
                case=scenes(side)[i]
                with self.subTest(side=side,case=case.name):
                    w=World(case,42)
                    data=w.inputs(0.)
                    route=[w.xy(0.,0.),w.xy(25.,0.)]
                    def solve(realtime):
                        cfg=Tuning(realtime=realtime,axle_offset_m=1.45,brake_delay_s=.45)
                        return Planner(cfg).plan(*data,park=case.park,route_xy=route)
                    a,b=solve(True),solve(False)
                    self.assertIn(a["debug"]["search_mode"],("full","fallback"))
                    self.assertEqual(a["path"],b["path"])
                    self.assertEqual(a["status"],b["status"])
                    self.assertEqual(a["debug"]["delay_reject"],b["debug"]["delay_reject"])

    def test_realtime_never_relaxes_to_escape_on_sparse_lattice(self):
        w=World(Case("unknown",speed=0.),92)
        s,r,g=w.inputs(0.)
        g.fill(0)
        route=[w.xy(0.,0.),w.xy(20.,0.)]
        a=Planner(Tuning(realtime=True)).plan(s,r,g,route_xy=route)
        b=Planner().plan(s,r,g,route_xy=route)
        self.assertEqual(a["debug"]["search_mode"],"fallback")
        self.assertEqual(a["debug"]["candidates"],b["debug"]["candidates"])
        self.assertEqual((a["status"],a["path"]),("blocked",[]))


if __name__=="__main__":
    unittest.main()
