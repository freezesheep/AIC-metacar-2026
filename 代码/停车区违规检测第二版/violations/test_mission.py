"""世界坐标车档、单轮巡检和实际 SDK 消息格式的离线联调。"""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from patrol.plant import Plant
from patrol.route import Inspector
from patrol.test_route import area, obs
from planning import Frame
from .fleet import Fleet
from .report import build_report
from .mission import Mission


def track(key,x,y=0.,motion="stationary",sigma=.3):
    return dict(id=key,label="vehicle",xy_m=[x,y],sigma_m=sigma,confirmed=True,
                motion=motion,partial=False,missed_s=0.,cameras=["0"])


class FleetTests(unittest.TestCase):
    def test_fragment_and_dynamic(self):
        f=Fleet()
        car=Plant()
        for i in range(10):
            f.update(.16*i,obs(car,[track(1,14.),track(2,14.,2.4),track(3,i/2.,motion="moving")]))
        self.assertEqual(len(f.cars),2)
        first=f.links[1]
        for i in range(10,20):
            f.update(.16*i,obs(car,[track(8,14.3)]))
        self.assertEqual(f.links[8],first)
        self.assertEqual(len(f.cars),2)
        for i in range(20,27):
            f.update(.16*i,obs(car,[track(8,14.3+.5*(i-20),motion="moving")]))
        self.assertNotIn(first,f.cars)
        self.assertEqual(len(f.cars),1)

    def test_partial_and_repeat(self):
        f=Fleet()
        car=Plant()
        for i in range(20):
            f.update(.12*i,obs(car,[dict(track(1,9.),partial=True),track(2,15.,sigma=1.)]))
            f.update(.12*i,obs(car,[track(3,7.)],fresh="12"))
            f.update(.1,obs(car,[track(4,7.)]))
        self.assertFalse(f.cars)

    def test_moving_then_stops_briefly(self):
        f=Fleet()
        car=Plant()
        f.update(0.,obs(car,[track(1,8.,motion="moving")]))
        for i in range(1,20):
            f.update(.16*i,obs(car,[track(1,9.)]))
        self.assertFalse(f.cars)


class EmptyReader:
    def update(self,*args):
        return {}
    def finish(self,cars):
        return {}
    def close(self):
        pass


class SinglePassTests(unittest.TestCase):
    def test_unresolved_cars_never_override_coverage_or_reopen_route(self):
        v=Plant()
        f=Frame(v.sample())
        i=Inspector(area())
        m=Mission(area(),reader=EmptyReader(),synchronous=True)
        self.addCleanup(m.close)
        m.cars=[dict(mark="V1",center=[14.,5.],violation=True,report_id=None),
                dict(mark="V2",center=[16.,1.],violation=None,report_id="B-02"),
                dict(mark="V3",center=[20.,5.],violation=True,report_id="B-03"),
                dict(mark="V4",center=[23.,5.],violation=True,report_id="B-03")]
        start=i.update(f,obs(v),mission=m)
        self.assertFalse(start["complete"])
        self.assertEqual(start["reason"],"initial")
        self.assertFalse(m.decision(start,{"parked":True})["report"]["ready"])
        revision=i.revision
        i.seen[:]=True
        for remaining in (50.,30.,7.):
            m.remaining=remaining
            route=i.update(f,obs(v),mission=m)
            self.assertTrue(route["complete"])
            self.assertEqual(route["reason"],"complete")
            self.assertEqual(route["path_xy"],[])
            self.assertEqual(route["revision"],revision)
            state=m.decision(route,{"parked":False})["inspection"]
            self.assertEqual(state["pending"],["V1","V2","V3","V4"])
            self.assertEqual(state["undecided_marks"],["V2"])
            self.assertEqual(state["attempts"],{})
            self.assertIsNone(state["last_event"])
            self.assertFalse(state["safe_to_send"])
        self.assertEqual(m.snapshot()["events"],[])
        self.assertEqual(m.snapshot()["undecided_marks"],["V2"])

    def test_last_unread_sticker_resolved_after_single_final_read(self):
        class Reader(EmptyReader):
            finished=0
            def finish(self,cars):
                self.finished+=1
                return {"V5":dict(report_id="B-05")}
        reader=Reader()
        m=Mission(area(),reader=reader,synchronous=True)
        self.addCleanup(m.close)
        m.cars=[dict(mark=f"V{j}",center=[5.*j,0.],violation=j==6,
                     report_id=f"B-{j:02}" if j<5 else None) for j in range(1,7)]
        route=dict(complete=True,coverage=1.)
        moving=m.decision(route,{"parked":False})
        self.assertFalse(moving["inspection"]["safe_to_send"])
        stopped=m.decision(route,{"parked":True})
        self.assertTrue(stopped["inspection"]["safe_to_send"])
        self.assertEqual(stopped["report"]["ids"],["B-06"])
        self.assertEqual(stopped["report"]["inferred_ids"],["B-06"])
        self.assertIsNone(stopped["inspection"]["cars"][-1]["report_id"])
        self.assertEqual(reader.finished,1)

    def test_unknown_empty_deadline(self):
        m=Mission(area(),reader=EmptyReader(),synchronous=True)
        v=Plant()
        v.t=114.
        m.observe(v.sample(),obs(v),np.ones((200,200),np.uint8),{})
        r=Inspector(area()).update(Frame(v.sample()),obs(v),mission=m)
        self.assertEqual(r["reason"],"time_reserve")
        self.assertFalse(m.decision(r,{"parked":True})["report"]["ready"])
        m.close()


class SendingTests(unittest.TestCase):
    def test_live_gate_record_and_single_control(self):
        import live_patrol
        from test_live_patrol import FakeAPI,FakeEngine,metacar,message
        if metacar is None:
            self.skipTest("需 metacar SDK")
        class Recorder(FakeAPI):
            def __init__(self,*messages):
                super().__init__(*messages)
                self.answers=[]
            def set_vehicle_control(self,command,vla_extension=None):
                self.sent.append(command)
                if vla_extension is not None:
                    self.answers.append(vla_extension.parking_result.violating_sticker_ids)
        class Engine(FakeEngine):
            def step(self,sample,frames):
                result=super().step(sample,frames)
                result["plan"]["park_allowed"]=sample["scene_status"]["used_time"]>.2
                result["inspection"]={"safe_to_send":True}
                result["report"]=build_report([dict(mark="a",center=[1.,2.],violation=True,
                                                    report_id="B-03")])
                return result
        for enabled in (True,False):
            api=Recorder(*(message(j/5,gear=3 if j else 1,speed=0.,
                                    scene="sub-vla_IllegalParkingDetection_02-1") for j in range(5)))
            stream=io.StringIO()
            with TemporaryDirectory() as d:
                path=Path(d)/"result.json"
                live_patrol.run(api,Engine,stream,submit=enabled,record_path=path)
                record=json.loads(path.read_text(encoding="utf8"))["delivery"]
            self.assertEqual(record["state"],"sent" if enabled else "preview_only")
            self.assertEqual(len(api.sent),5)
            self.assertEqual(api.answers,[["B-03"]] if enabled else [])
            if enabled:
                self.assertEqual(record["time_s"],.4)


if __name__=="__main__":
    unittest.main()
