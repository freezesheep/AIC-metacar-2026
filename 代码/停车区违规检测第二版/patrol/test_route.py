"""全局覆盖与执行链的接口回归。无相机、模型和平台依赖。"""
from copy import deepcopy
import math
import unittest

import numpy as np

from planning import Frame
from . import Patrol, Options
from .plant import Plant
from .route import Inspector, targets


def area(x=26.,y=16.,l=36.,w=32.,angle=0.):
    return [dict(type=1,pos_x=x,pos_y=y,length=l,width=w,ori_z=-math.degrees(angle))]


def obs(car,tracks=(),fresh="0123"):
    return dict(time_s=car.t,ego_xy_m=[car.x,car.y],tracks=list(tracks),warnings=[],
                fresh_cameras=list(fresh))


class RouteTest(unittest.TestCase):
    def setUp(self):
        self.car=Plant()
        self.road=np.ones((200,200),np.uint8)

    def test_validation_and_rotation(self):
        for r in ([],area(l=-4),area(y=float("nan"))):
            with self.assertRaises(ValueError):
                Patrol(r)
        for v in (0.,-1.,4.,math.nan):
            with self.assertRaises(ValueError):
                Options(cruise_mps=v)
        cfg=Options()
        self.assertEqual(len(targets(area()*2,cfg)),len(targets(area(),cfg)))
        a=.73
        ca=Plant(17.,-21.,a)
        f=Frame(ca.sample())
        q=f.world([26.,16.])
        first=Inspector(area())
        second=Inspector(area(*q,angle=a))
        for inspector,car in ((first,self.car),(second,ca)):
            route=inspector.update(Frame(car.sample()),obs(car))
            self.assertEqual(route["revision"],1)
            self.assertGreater(len(inspector.path),50)
            self.assertFalse(route["complete"])
            self.assertEqual(route["covered"],0)
        np.testing.assert_allclose(f.local(second.path)[:46],first.path[:46],atol=.002)

    def test_only_actual_view_counts(self):
        car=self.car
        inspector=Inspector(area(6.,0.,3.,3.))
        frame=Frame(car.sample())
        for cams in ("","123"):
            self.assertFalse(inspector.update(frame,obs(car,fresh=cams))["complete"])
        missing=obs(car)
        missing["warnings"]=["missing_camera_3"]
        self.assertFalse(inspector.update(frame,missing)["complete"])
        self.assertTrue(inspector.update(frame,obs(car))["complete"])

    def test_abandoned_obstacle_and_rerouting(self):
        car=self.car
        inspector=Inspector(area())
        inspector.update(Frame(car.sample()),obs(car))
        old=inspector.path.copy()
        vehicle=dict(label="vehicle",id=8,xy_m=old[26].tolist(),sigma_m=.15,motion="stationary")
        car.t=1.2
        new=inspector.update(Frame(car.sample()),obs(car,[vehicle]))
        self.assertEqual(new["reason"],"obstacle")
        self.assertGreater(np.linalg.norm(inspector.path[26]-old[26]),2.)
        self.assertEqual(new["memory"],1)
        car.t+=.15
        self.assertEqual(inspector.update(Frame(car.sample()),obs(car))["memory"],1)
        moving=dict(vehicle,motion="moving",vxy_mps=[2.,1.])
        self.assertEqual(inspector.update(Frame(car.sample()),obs(car,[moving]))["memory"],0)
        car.t+=1.
        inspector.update(Frame(car.sample()),obs(car,[vehicle]))
        car.t+=15.
        self.assertEqual(inspector.update(Frame(car.sample()),obs(car))["memory"],0)

    def test_blocked_road_reopens(self):
        car=self.car
        car.gear=1
        engine=Patrol(area())
        wall=self.road.copy()
        wall[:85,:]=7
        wall[:, :92]=wall[:,109:]=7
        for i in range(15):
            car.t=i*.16
            out=engine.drive(car.sample(),obs(car),wall)
            self.assertEqual(out["command"]["throttle"],0.)
            self.assertEqual(out["command"]["gear"],1)
            self.assertFalse(out["parked"])
        for i in range(15,23):
            car.t=i*.16
            out=engine.drive(car.sample(),obs(car),self.road)
        self.assertGreater(out["command"]["throttle"],0.)

    def test_scene_and_pose_reset(self):
        car=self.car
        engine=Patrol(area())
        a=engine.drive(car.sample(),obs(car),self.road)
        b=engine.drive(car.sample(),obs(car),self.road)
        self.assertEqual(a,b)
        invalid=deepcopy(obs(car))
        invalid["time_s"]=100.
        with self.assertRaises(ValueError):
            engine.drive(car.sample(),invalid,self.road)
        car.t=.2
        car.x=20.
        engine.drive(car.sample(),obs(car),self.road)
        self.assertGreater(engine.inspector.seen.sum(),0)
        car.x=0.
        car.t=0.
        out=engine.drive(car.sample(),obs(car),self.road)
        self.assertEqual(out["route"]["covered"],0)
        self.assertIsNone(out["accel_mps2"])

    def test_long_pause_keeps_inspection_but_requires_new_parking_evidence(self):
        engine=Patrol(area())
        engine.prepare(self.car.sample(),obs(self.car),self.road)
        engine.inspector.seen[-1]=True
        engine.local.clear_since=0.
        previous=engine.local
        self.car.t=2.
        out=engine.prepare(self.car.sample(),obs(self.car,fresh=""),self.road)
        self.assertTrue(engine.inspector.seen[-1])
        self.assertIsNot(engine.local,previous)
        self.assertFalse(out["plan"]["park_allowed"])
        self.assertIsNone(engine.local.clear_since)

    def test_unseen_is_not_approval(self):
        engine=Patrol(area())
        car=self.car
        out=engine.drive(car.sample(),obs(car),np.zeros_like(self.road))
        self.assertFalse(out["parked"])
        self.assertFalse(out["plan"]["park_allowed"])
        self.assertEqual(out["command"]["gear"],3)
        self.assertEqual(out["command"]["throttle"],0.)
        self.assertEqual(out["plan"]["status"],"blocked")


if __name__=="__main__":
    unittest.main()
