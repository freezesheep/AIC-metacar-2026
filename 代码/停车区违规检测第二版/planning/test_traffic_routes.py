"""路线模型的投影、切镜头、撤销与避障回归。用合成输入，无需历史照片或平台。"""
from copy import deepcopy
import json
import math
import unittest

import numpy as np

from planning.traffic_routes import TrafficRoutes
from planning.field import Frame, crossing_paths
from patrol import Patrol
from patrol.plant import Plant
from patrol.realtime import Timing

REGIONS=[dict(type=0,pos_x=26.2,pos_y=0.,width=6.,length=30.),
         dict(type=1,pos_x=26.2,pos_y=26.1,width=40.,length=40.)]


def vehicle(x=11.1,y=31.2,vx=-1.52,vy=1.87,**kwargs):
    return dict(dict(label='vehicle',id=131,xy_m=[x,y],vxy_mps=[vx,vy],sigma_m=1.,
                motion='moving',confirmed=True,partial=False,missed_s=0.),**kwargs)


def example(x=35.3,y=32.,angle=135.,speed=3.4,t=37.,obj=None):
    car=Plant(x,y,math.radians(angle),speed=speed,gear=1)
    car.t=t
    sample=car.sample()
    obs=dict(time_s=t,ego_xy_m=[x,y],tracks=[obj or vehicle()],fresh_cameras=list("0123"))
    grid=np.ones((200,200),np.uint8)
    return sample,obs,grid


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.routes=TrafficRoutes(REGIONS)
        self.scene="sub-vla_IllegalParkingDetection_03-1"

    def match(self, t, *objs):
        return self.routes.update(self.scene,t,dict(tracks=objs))

    def test_loop_wrap_and_tangents(self):
        self.assertEqual(len(self.routes.paths),2)
        for loop,s,xy,tangent in self.routes.paths:
            np.testing.assert_allclose(loop.point(s-loop.length),xy,atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(tangent,axis=1),1.,atol=.001)
            np.testing.assert_allclose(tangent[0],[0.,1.],atol=.01)
            np.testing.assert_allclose(loop.point(loop.length/2),[loop.x+loop.width,
                                                                  loop.y+loop.height-loop.radius])

    def test_camera_turn_and_reacquisition(self):
        obj=vehicle()
        m,=self.match(37.,obj)
        path,sigma=m.predict(37.)
        np.testing.assert_allclose(path[0],obj["xy_m"])
        self.assertEqual(m.loop.name,"inner")
        self.assertGreater(path[15,0],15.)
        self.assertAlmostEqual(path[15,1],37.3,delta=.5)
        self.assertTrue(np.all(np.diff(sigma)>0.))
        coast,=self.match(37.6,dict(obj,partial=True))
        np.testing.assert_allclose(coast.predict(37.6)[0][0],path[3])
        self.assertGreater(coast.predict(37.6)[1][0],sigma[3])
        m,=self.match(37.8,dict(obj,missed_s=.8),vehicle(11.6,33.9,.3,2.65,id=141))
        self.assertEqual(m.track_id,141)
        self.assertEqual(m.encounter,131)
        self.assertFalse(self.match(39.1))

    def test_no_unseen_car_and_no_clock_lock(self):
        self.assertFalse(self.match(37.))
        m,=self.match(52.,vehicle())
        path,_=m.predict(52.)
        self.assertLess(path[0,0],12.)
        self.assertGreater(path[15,0],15.)
        self.assertFalse(self.match(52.1,vehicle(motion="stationary")))
        self.assertFalse(self.match(53.,vehicle(vy=-2.8),vehicle(x=24.,y=24.,id=2),
                                    vehicle(id=3,confirmed=False),vehicle(id=4,sigma_m=3.),
                                    vehicle(id=5,label="cone"),vehicle(id=6,vx=0.,vy=.3)))
        self.assertFalse(self.routes.update("elsewhere",54.,dict(tracks=[vehicle()])))
        moved=TrafficRoutes([REGIONS[0],dict(REGIONS[1],pos_x=27.)])
        self.assertFalse(moved.update(self.scene,54.,dict(tracks=[vehicle()])))

    def test_two_routes_and_distinct_cars(self):
        matches=self.match(37.,vehicle(),vehicle(6.6,20.,0.,2.9,id=2),
                           vehicle(37.2,25.,0.,-2.95,id=3))
        self.assertCountEqual([m.loop.name for m in matches],["inner","inner","outer"])
        self.assertEqual(len(set(m.encounter for m in matches)),3)
        self.assertFalse(self.routes.update(self.scene,37.1,dict(tracks=[],warnings=["gap"])))
        self.assertFalse(self.match(37.2))

    def warm(self, speed=2.82):
        # 西侧持续北行，遮挡后应从弯道而非直线接近东侧。
        for i in range(14):
            t=i*.2
            self.match(t,vehicle(6.5,13.6+speed*t,0.,speed,id=3,sigma_m=.43))

    def test_long_occlusion_fades_expires_and_never_creates_solid_car(self):
        self.warm()
        first,=self.match(4.)
        after,=self.match(20.)
        self.assertEqual(after.source,"memory")
        self.assertEqual(first.stamp,after.stamp)
        self.assertLess(after.confidence(20.),first.confidence(4.))
        self.assertGreater(after.predict(20.)[1][0],first.predict(4.)[1][0])
        self.assertGreater(after.predict(20.)[0][0,0],33.)
        sample,obs,grid=example(t=20.)
        obs.update(tracks=[],traffic_matches=(after,))
        plan=Patrol(REGIONS).local.plan(sample,obs,grid)
        self.assertFalse(plan["hazards"])
        self.assertFalse(plan["debug"]["must_leave"])
        self.assertTrue(plan["path"])
        self.assertFalse(self.match(27.))

    def test_memory_is_calibrated_and_cancelled_by_real_evidence(self):
        self.warm(3.4)
        m,=self.match(5.)
        self.assertGreater(m.speed,3.15)
        pos=m.predict(6.)[0][0]
        self.assertFalse(self.match(6.,vehicle(*pos,0.,0.,id=3,motion="stationary")))
        self.assertFalse(self.match(7.))
        self.warm()
        self.assertFalse(self.match(3.,vehicle(6.5,21.,0.,-2.5,id=3)))
        self.assertFalse(self.match(6.))

    def test_early_evidence_reassociates_without_promoting_to_hard_check(self):
        self.warm()
        self.assertEqual(self.match(23.)[0].source,"memory")
        target=vehicle(45.12,32.08,0.,0.,id=61,motion="unknown",age_s=.2,full_hits=2,
                       tentative_vxy_mps=[.64,-4.04],sigma_m=1.21)
        m,=self.match(24.43,target)
        self.assertEqual((m.encounter,m.track_id,m.source),(3,61,"approach"))
        self.assertFalse(self.match(24.6,dict(target,motion="stationary")))
        self.assertFalse(self.match(24.8))

    def test_displacement_without_tentative_velocity_and_stationary_noise(self):
        for i in range(5):
            t=25.+.25*i
            uncertain=vehicle(46.,35.-1.5*(t-25.),0.,0.,motion="unknown",sigma_m=.5)
            stationary=vehicle(46.,30.+.08*(-1)**i,0.,0.,id=79,motion="unknown",sigma_m=.3)
            matches=self.match(t,uncertain,stationary)
            self.assertNotIn(79,[m.track_id for m in matches])
        self.assertEqual([m.source for m in matches],["approach"])
        self.assertFalse(self.match(27.4))

    def test_history_does_not_leak_across_restarts_or_scene_changes(self):
        self.warm()
        self.assertTrue(self.match(10.))
        self.assertFalse(self.match(1.))
        self.assertFalse(self.routes.parking_loops)
        self.warm()
        self.assertFalse(self.routes.update("other",10.,dict(tracks=[])))
        self.assertFalse(self.match(11.))
        self.assertFalse(self.routes.parking_loops)

    def test_parking_route_survives_missing_frames_without_creating_traffic(self):
        for i in range(5):
            self.match(i*.2,vehicle(6.5,13.6+i*.56,0.,2.8,id=3,sigma_m=.4))
        self.assertFalse(self.routes.parking_loops)
        self.warm()
        self.assertEqual(set(self.routes.parking_loops),{"outer"})
        self.assertFalse(self.routes.update(self.scene,3.,dict(tracks=[],warnings=["gap"])))
        self.assertFalse(self.match(3.2))
        self.assertFalse(self.match(64.))
        self.assertEqual(set(self.routes.parking_loops),{"outer"})
        self.routes.update(self.scene,.1,dict(tracks=[],warnings=["gap"]))
        self.assertFalse(self.routes.parking_loops)

    def test_parking_route_is_not_a_driving_obstacle(self):
        self.warm()
        loops=tuple(self.routes.parking_loops.values())
        # 车心距外环约 2.35 米，未压到中心通道，但加上自车覆盖圆后不足以驻车。
        sample,obs,grid=example(28.,5.9,180.,0.,62.)
        obs["tracks"]=[]
        local=Patrol(REGIONS,timing=Timing()).local
        drive=local.plan(sample,obs,grid,parking_loops=loops)
        self.assertEqual(drive["status"],"drive")
        self.assertFalse(local.field.no_park.any())
        self.assertEqual(local.plan(sample,obs,grid,park=True)["status"],"hold")
        park=local.plan(sample,obs,grid,park=True,parking_loops=loops)
        self.assertFalse(local.field.no_park[100,100])
        self.assertTrue(local.field.park_lane[100,100])
        self.assertTrue(park["debug"]["must_leave"])
        self.assertFalse(park["park_allowed"])
        self.assertFalse(park["hazards"])
        self.assertEqual(park["status"],"reposition")

    def test_same_scene_pause_preserves_escape_and_safe_nearby_parking(self):
        self.warm()
        engine=Patrol(REGIONS,timing=Timing())
        self.addCleanup(engine.close)
        engine.traffic_routes=self.routes
        engine.inspector.seen[:]=True
        for t,y in ((62.,3.55),(64.,3.55),(66.,7.2),(66.4,7.2),(66.8,7.2),(67.2,7.2)):
            sample,obs,grid=example(28.,y,180.,0.,t)
            obs["tracks"]=[]
            plan=engine.prepare(sample,obs,grid)["plan"]
            self.assertEqual(plan["debug"]["parking_loops"],"outer")
            if y<4.:
                self.assertEqual(plan["status"],"reposition")
            self.assertEqual(plan["park_allowed"],t>=67.)

    def test_unmapped_approach_only_scores_closing_paths(self):
        sample,_,_=example(0.,0.,0.)
        car=vehicle(21.,.8,0.,0.,motion="unknown",full_hits=4,tentative_vxy_mps=[-2.6,0.])
        f=Frame(sample)
        self.assertEqual(crossing_paths(f,[car]).provisional,1)
        for other in (dict(car,full_hits=1),dict(car,tentative_vxy_mps=[2.6,0.]),
                      dict(car,xy_m=[21.,7.]),dict(car,motion="stationary")):
            self.assertFalse(crossing_paths(f,[other]).paths)

    def test_imprecise_frame_does_not_erase_memory_but_leaving_loop_does(self):
        self.warm()
        m,=self.match(2.9,vehicle(6.4,21.7,0.,2.8,id=3,sigma_m=1.8))
        self.assertEqual(m.source,"memory")
        self.assertFalse(self.match(3.1,vehicle(20.,21.,0.,2.8,id=3)))

    def test_turn_changes_survey_without_changing_tracks(self):
        sample,obs,grid=example()
        original=deepcopy(obs)
        engine=Patrol(REGIONS,timing=Timing())
        engine.inspector.path=np.column_stack([np.linspace(35.3,3.,80),np.linspace(32.,37.3,80)])
        engine.inspector.last_progress=37.
        result=engine.prepare(sample,obs,grid)
        self.assertEqual(obs,original)
        self.assertEqual(result["route"]["reason"],"traffic")
        plan=result["plan"]
        self.assertEqual(len(plan["hazards"]),2)
        self.assertTrue(plan["path"])
        self.assertGreater(plan["debug"]["route_gap_m"],4.)
        self.assertEqual(plan["debug"]["route_matches"][0]["id"],131)
        json.dumps(plan,allow_nan=False)

    def test_do_not_park_in_upcoming_turn(self):
        engine=Patrol(REGIONS,timing=Timing())
        engine.inspector.seen[:]=True
        plan=engine.prepare(*example(26.,37.3,180.,0.))["plan"]
        self.assertFalse(plan["park_allowed"])
        self.assertEqual(plan["status"],"reposition")
        self.assertTrue(plan["debug"]["must_leave"])

    def test_escape_instead_of_waiting_in_path(self):
        obj=vehicle(16.7,37.45,2.57,1.23)
        sample,obs,grid=example(30.6,38.6,117.,1.85,39.9,obj)
        f=Frame(sample)
        self.assertTrue(crossing_paths(f,[obj]).lines)
        other=dict(obj,id=202)
        self.assertTrue(crossing_paths(f,[obj,other],{131}).lines)
        plan=Patrol(REGIONS,timing=Timing()).prepare(sample,obs,grid)["plan"]
        self.assertEqual(plan["debug"]["crossing_reject"],0)
        self.assertTrue(plan["path"])
        self.assertGreater(plan["path"][5]["xy_m"][1],40.)
        self.assertFalse(plan["park_allowed"])
