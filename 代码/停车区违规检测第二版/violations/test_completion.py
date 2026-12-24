"""缩短巡检不能降低逐车核验、动态避让和一次提交的要求。"""
from types import SimpleNamespace
import unittest

import numpy as np

from patrol import Patrol
from patrol.plant import Plant
from patrol.route import Inspector
from patrol.test_route import area, obs
from planning import Frame
from .completion import inventory
from .mission import Mission
from .report import Submission
from .test_mission import EmptyReader, track


POOL = ("A-21", "A-29", "A-37")


def fleet():
    return [dict(mark=str(i), center=[10.+i*6., 16.], violation=i!=1, report_id=k,
                 static_hits=20, first_s=0., last_s=2., sigma_m=.3)
            for i,k in enumerate(POOL)]


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.v = Plant()
        self.i = Inspector(area())
        self.i.seen[:-2] = True
        self.i.distant[-2:] = True
        self.m = Mission(area(), reader=EmptyReader(), pool=POOL, synchronous=True)
        self.addCleanup(self.m.close)
        self.m.cars = fleet()

    def update(self, t, **kwargs):
        self.v.t = t
        return self.i.update(Frame(self.v.sample()), obs(self.v, **kwargs), mission=self.m)

    def test_all_direct_or_unique_remainder(self):
        cars = self.m.cars
        self.assertEqual(inventory(cars,POOL)[1],"direct")
        self.assertIsNone(inventory(cars[:-1],POOL)[0])
        self.assertIsNone(inventory(cars+cars[:1],POOL)[0])
        for bad in (dict(report_id=POOL[0]),dict(conflict=True),dict(report_id="A-10"),
                    dict(mark="0"),dict(report_id=None,votes={POOL[0]:.4,POOL[-1]:.7})):
            with self.subTest(bad=bad):
                self.assertIsNone(inventory(cars[:2]+[dict(cars[2],**bad)],POOL)[0])
        cars[-1].update(report_id=None)
        route = self.update(2.)
        out = self.m.decision(route,dict(parked=True))
        self.assertTrue(out["inspection"]["safe_to_send"])
        self.assertEqual(out["report"]["inferred_ids"],[POOL[-1]])
        self.assertEqual(out["inspection"]["completion"]["source"],"exclusion")
        self.assertIsNone(cars[-1]["report_id"])
        cars[0].update(report_id=None)
        self.assertFalse(self.update(2.1)["complete"])

    def test_immediate_even_when_geometry_or_coverage_incomplete(self):
        self.i.seen[:] = False
        self.i.distant[:] = False
        self.m.cars[1].update(violation=None,reason="车身多视角不足",static_hits=5)
        self.m.cars[0].update(static_hits=7,sigma_m=.8)
        route = self.update(2.)
        self.assertEqual(route["reason"],"identified")
        self.assertEqual(route["covered"],0)
        state = self.m.decision(route,dict(parked=False))
        self.assertEqual(state["inspection"]["undecided_marks"],["1"])
        self.assertEqual(state["report"]["ids"],[POOL[0],POOL[2]])
        self.assertFalse(state["inspection"]["safe_to_send"])
        self.m.cars[1]["violation"] = True
        state = self.m.decision(self.update(2.1),dict(parked=True))
        self.assertEqual(state["report"]["ids"],list(POOL))
        self.assertTrue(state["inspection"]["safe_to_send"])

    def test_no_positive_without_full_coverage(self):
        for car in self.m.cars:
            car["violation"] = False
        out = self.m.decision(self.update(1.),dict(parked=True))
        self.assertEqual(out["report"]["ids"],[])
        self.assertTrue(out["inspection"]["safe_to_send"])
        self.m.cars[0]["violation"] = None
        out = self.m.decision(self.update(1.1),dict(parked=True))
        self.assertTrue(out["inspection"]["safe_to_send"])
        self.assertEqual(out["inspection"]["undecided_marks"],["0"])

    def test_no_submission_until_fresh_and_no_new_vehicle(self):
        for t in (1.,1.2):
            route = self.update(t,fresh="0")
            self.assertTrue(route["complete"])
            self.assertFalse(self.m.decision(route,dict(parked=True))["report"]["ready"])
        self.assertTrue(self.m.decision(self.update(1.3),dict(parked=True))["report"]["ready"])
        stale = self.update(2.1,fresh="")
        self.assertFalse(self.m.decision(stale,dict(parked=True))["report"]["ready"])
        check = self.update(2.2,tracks=[track(33,12.,6.)])
        self.assertTrue(check["complete"])
        self.assertFalse(self.m.decision(check,dict(parked=True))["inspection"]["safe_to_send"])
        self.m.cars.append(dict(mark="new",center=[12.,6.],report_id=None,violation=None))
        restart = self.update(2.3)
        self.assertFalse(restart["complete"])
        self.assertTrue(restart["path_xy"])

    def test_final_read_disagrees(self):
        self.m.reader.finish = lambda cars: {"0":dict(report_id=None,conflict=True)}
        route = self.update(3.8)
        self.assertEqual(route["reason"],"identified")
        out = self.m.decision(route,dict(parked=True))
        self.assertFalse(out["report"]["ready"])
        self.assertFalse(out["inspection"]["safe_to_send"])
        self.assertFalse(self.update(4.)["complete"])

    def test_stop_review_collects_new_evidence_only_once(self):
        calls = []
        def finish(cars):
            calls.append(1)
            return {} if len(calls)==1 else {"0":dict(report_id=None,conflict=True)}
        self.m.reader.finish = finish
        route = self.update(3.8)
        self.assertTrue(self.m.decision(route,dict(parked=False))["report"]["ready"])
        for parked in (False,True):
            state = self.m.decision(route,dict(parked=parked,park_allowed=True))
            self.assertFalse(state["inspection"]["safe_to_send"])
            self.assertFalse(state["report"]["ready"])
        self.assertEqual(len(calls),2)

    def test_low_coverage_and_only_two_reads_for_six_cars(self):
        self.m.pool = self.m.completion.pool = POOL+("A-41","A-49","A-50")
        self.m.cars.pop()
        self.assertFalse(self.update(2.)["complete"])

    def test_distance_on_old_path_does_not_count_as_inspection_progress(self):
        self.m.cars = fleet()[:1]
        self.v.speed = 2.
        self.update(1.)
        # 沿旧线一直前进，未来二十米始终不会靠近任何未巡检点。
        self.i.path = np.column_stack((np.zeros(100), -np.arange(100)*.5))
        self.v.y = -4.
        route = self.update(3.2)
        self.assertEqual(route["reason"],"no_gain")
        self.assertGreater(self.i.path[:,0].max(),10.)
        self.assertNotEqual(self.update(3.3)["reason"],"no_gain")

    def test_new_sticker_opportunity_only_in_front(self):
        self.v.speed = 2.
        self.m.cars = fleet()[:1]
        self.update(1.)
        self.i.path = np.column_stack((np.zeros(100), np.arange(100)*.5))
        self.m.cars.append(dict(mark="ahead",center=[13.,2.],report_id=None,violation=True))
        self.m.cars.append(dict(mark="behind",center=[-14.,2.],report_id=None,violation=True))
        xy = self.i._read_targets(Frame(self.v.sample()),self.m.cars,obs(self.v))
        np.testing.assert_allclose(xy,[[13.,2.]])
        self.assertEqual(self.update(3.1)["reason"],"sticker")
        self.assertLess(np.linalg.norm(self.i.path[:50]-xy[0],axis=1).min(),8.2)

    def test_large_zone_does_not_hide_a_separate_area(self):
        self.i = Inspector(area()+area(60.,50.,4.,4.))
        isolated = self.i.points[:,0]>55.
        self.i.seen[:] = ~isolated
        self.i.distant[:] = isolated
        self.assertFalse(self.i.deferrable().any())
        self.m.cars.pop()
        self.assertFalse(self.update(2.)["complete"])

    def test_far_view_requires_real_visible_ground_and_motion(self):
        road = np.ones((200,200),np.uint8)
        for kind,mask,fresh,move in ((1,1,"0",1.),(0,1,"0",1.),(1,0,"0",1.),
                                      (1,7,"0",1.),(1,1,"1",1.),(1,1,"0",0.)):
            region = dict(area(14.,0.,3.,3.)[0],type=kind)
            i = Inspector([region])
            for j in range(5):
                v = Plant(j*move,0.)
                v.t = .3*j
                i._observations(Frame(v.sample()),obs(v,fresh=fresh),road*mask)
            self.assertFalse(i.seen.any())
            self.assertEqual(bool(i.distant[0]),kind==1 and mask==1 and fresh=="0" and move>0)
            blocked = road.copy()
            blocked[50:53,98:103] = 4
            v.t += .3
            i._observations(Frame(v.sample()),obs(v),blocked)
            self.assertFalse(i.distant.any())


class EarlyStopTests(unittest.TestCase):
    def test_moving_car_stops_and_sends_once(self):
        from metacar import GearMode, VehicleControl
        from .evaluate import FakeApi
        api = FakeApi()
        sender = Submission(pool=POOL)
        def mission(regions):
            m = Mission(regions,reader=EmptyReader(),pool=POOL,synchronous=True)
            m.fleet.cars = {c["mark"]:c for c in fleet()}
            return m
        engine = Patrol(area(),mission_factory=mission)
        self.addCleanup(engine.close)
        vehicle = Plant(speed=3.5,gear=1,delay_s=.16)
        road = np.ones((200,200),np.uint8)
        requested = None
        for j in range(100):
            sample = vehicle.sample()
            result = engine.drive(sample,obs(vehicle),road)
            if result["route"]["complete"]:
                self.assertEqual(result["route"]["reason"],"identified")
                if requested is None:
                    requested = vehicle.t
                    self.assertGreater(vehicle.speed,1.)
            msg = SimpleNamespace(scene_status=SimpleNamespace(**sample["scene_status"]),
                                  main_vehicle=SimpleNamespace(gear=GearMode(vehicle.gear),
                                                               id=16162,speed=vehicle.speed))
            approved = result["inspection"]["safe_to_send"]
            if approved:
                self.assertTrue(result["plan"]["park_allowed"])
                self.assertAlmostEqual(vehicle.speed,0.,delta=.05)
                self.assertEqual(vehicle.gear,3)
            sender.send(api,msg,VehicleControl(**result["command"]),result["report"],parked=approved)
            if sender.attempted and vehicle.t > sender.record["time_s"]+.6:
                break
            vehicle.step(result["command"],.12)
        self.assertEqual(len(api.packets),1)
        self.assertEqual(sender.record["ids"],sorted(POOL))
        self.assertLess(vehicle.peak_accel,5.)
        self.assertLess(sender.record["time_s"]-requested,8.)
        self.assertLess(result["route"]["coverage"],1.)
