"""编号证据、视线归属、异步和实拍回归。没有平台连接。"""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from .reader import NumberReader, View, associate, resolve
from .ocr.recognition import decode, weights
from .report import DEFAULT_IDS


def view(t,code="B-03",score=.94,cam="0",clipped=False):
    return View(t,cam,"door",(22,25,35,11),(0.,0.,1.73),(1.,0.,-.1),clipped,1.,
                (np.zeros((48,160),np.uint8),),[(code,score)])


def supported_views():
    return [view(.1,"8-03",.82,"2"),view(.6,"8-03",.93,"0"),view(1.2,"B-03",.99,"3")]


class ReaderTests(unittest.TestCase):
    def test_ctc(self):
        chars=["","b","-","０","１"]
        line=np.eye(len(chars))[[0,1,1,0,2,3,0,3]]
        self.assertEqual(decode(line,chars),("B-00",1.))

    def test_distinct_times_and_camera_corroboration(self):
        a=view(0)
        b=view(0,cam="2")
        self.assertIsNone(resolve([a,b],DEFAULT_IDS)["report_id"])
        b.time=.3
        b.reads=[("B-03",.69)]
        self.assertTrue(resolve([a,b],DEFAULT_IDS)["corroborated"])
        b.camera="0"
        self.assertIsNone(resolve([a,b],DEFAULT_IDS)["report_id"])
        b.clipped=True
        b.reads=[("B-03",.98)]
        self.assertIsNone(resolve([a,b],DEFAULT_IDS)["report_id"])
        b.clipped=False
        self.assertEqual(resolve([a,b],DEFAULT_IDS)["report_id"],"B-03")

    def test_conflicts_and_custom_pool(self):
        v=[view(t,"A-13") for t in range(2)]
        self.assertIsNone(resolve(v,DEFAULT_IDS)["report_id"])
        self.assertEqual(resolve(v,("A-13",))["report_id"],"A-13")
        votes=resolve([view(1),view(2,"B-05")],DEFAULT_IDS)
        self.assertTrue(votes["conflict"])
        self.assertIsNone(votes["report_id"])
        self.assertIsNone(resolve([view(1,"8-03"),view(2,"-03")],DEFAULT_IDS)["report_id"])

    def test_early_id_requires_a_full_read_and_two_distinct_supports(self):
        data=supported_views()
        vote=resolve(data,DEFAULT_IDS)
        self.assertEqual(vote["report_id"],"B-03")
        self.assertTrue(vote["suffix_confirmed"])
        self.assertEqual(vote["counts"],{"B-03":1})
        self.assertIsNone(resolve(data,("A-03","B-03"))["report_id"])
        self.assertEqual(resolve(data[:2]+[view(1.2,"A-03",.99)],("A-03",))["report_id"],"A-03")
        for reads in (data[:2],data[1:],data[2:],data+[view(2,"8-05")],
                      data[1:]+[view(.6,"8-03",.95,"1")],data[1:]+[view(.1,"8-03",.98,"0")],
                      data[1:]+[view(.1,"-03",.99)],data[1:]+[view(.1,"8-03",.95,"1",True)],
                      data[1:]+[view(1.15,"8-03",.99,"1")],data[:2]+[view(1.2,"B-03",.96)],
                      data[:2]+[view(1.2,"B-03",.99,"3",True)]):
            with self.subTest(reads=[v.reads for v in reads]):
                self.assertIsNone(resolve(reads,DEFAULT_IDS)["report_id"])
        data[0].quality=.35
        self.assertIsNone(resolve(data,DEFAULT_IDS)["report_id"])

    def test_early_id_can_be_retracted_and_replaced(self):
        data=supported_views()+[view(2,"B-05")]
        vote=resolve(data,DEFAULT_IDS)
        self.assertTrue(vote["conflict"])
        self.assertIsNone(vote["report_id"])
        vote=resolve(data+[view(3,"B-05")],DEFAULT_IDS)
        self.assertEqual(vote["report_id"],"B-05")
        self.assertFalse(vote["suffix_confirmed"])

    def test_early_exclusion_requires_unclipped_support(self):
        for text,clipped in (("8-03",True),("-03",False),("X-03",False)):
            vote=resolve([view(1.,text,.99,clipped=clipped)],DEFAULT_IDS)
            self.assertTrue(vote["votes"])
            self.assertEqual(vote["exclusion_support"],[])
        self.assertEqual(resolve([view(1.,"8-03",.85)],DEFAULT_IDS)["exclusion_support"],["B-03"])

    def test_early_support_retained_and_duplicate_withdrawn(self):
        reader=NumberReader(synchronous=True,recognizer=lambda patches:[])
        reader.views=supported_views()+[view(t,"?") for t in range(2,330)]
        reader._trim()
        self.assertEqual(len(reader.views),320)
        self.assertTrue(resolve(reader.views,DEFAULT_IDS)["suffix_confirmed"])
        groups={"A":reader.views,"B":[view(3),view(4)]}
        vote=reader._result(groups,[dict(mark=k) for k in groups])
        for item in vote.values():
            self.assertTrue(item["conflict"])
            self.assertIsNone(item["report_id"])
            self.assertFalse(item["suffix_confirmed"])
        reader.close()

    def test_early_id_rechecked_without_starving_missing_number(self):
        data=supported_views()+[view(1.3,"?"),view(1.4,"?"),view(2)]
        other=view(3)
        data[-1].reads=other.reads=None
        other.quality=.1
        reader=NumberReader(synchronous=True,recognizer=lambda patches:[("B-03",.96)])
        cars=[dict(mark="A",center=[10.,0.]),dict(mark="B",center=[0.,10.])]
        groups={"A":data,"B":[other]}
        vote=reader._result(groups,cars)
        self.assertTrue(vote["A"]["suffix_confirmed"])
        self.assertIs(reader._next(cars,groups,vote),other)
        self.assertIs(reader._next(cars[:1],groups,vote),data[-1])
        reader.views=data
        result=reader.finish(cars[:1])["A"]
        self.assertEqual(result["counts"],{"B-03":2})
        self.assertFalse(result["suffix_confirmed"])
        reader.close()

    def test_association(self):
        car=dict(center=[10.,.2],mark="A")
        other=dict(center=[10.,-.1],mark="B")
        self.assertIsNone(associate(view(1),[car,other]))
        other["center"]=[10.,-2.4]
        self.assertEqual(associate(view(1),[car,other]),"A")
        self.assertIsNone(associate(view(1),[dict(center=[-10.,0.],mark="other")]))

    def test_duplicate_withdrawal(self):
        engine=NumberReader(synchronous=True,recognizer=lambda patches:[])
        groups={"A":[view(0),view(1)],"B":[view(3),view(4)]}
        result=engine._result(groups,[dict(mark=k) for k in groups])
        for car in result.values():
            self.assertIsNone(car["report_id"])
            self.assertTrue(car["conflict"])
            self.assertIn("B-03",car["votes"])

    def test_deferred_car_and_repeat(self):
        def detect(pose,calibration,frames,t):
            item=view(t)
            item.reads=None
            return [item]
        car=dict(mark="A",center=[10.,0.],violation=True)
        frames={"0":np.zeros((2,2,3),np.uint8)}
        sample=dict(scene_status=dict(used_time=1.),pose_gnss={})
        with patch("violations.reader._locate",side_effect=detect) as spy:
            reader=NumberReader(recognizer=lambda patches:[("B-03",.99)])
            try:
                reader.update(sample,frames,[],["0"])
                self.assertIsNone(reader.finish([car])["A"]["report_id"])
                reader.update(sample,frames,[car],["0"])
                sample["scene_status"]["used_time"]=1.2
                reader.update(sample,frames,[car],[])
                self.assertIsNone(reader.finish([car])["A"]["report_id"])
                sample["scene_status"]["used_time"]=1.4
                reader.update(sample,frames,[car],["0"])
                out=reader.finish([car])
                self.assertEqual(spy.call_count,2)
                self.assertEqual(out["A"]["report_id"],"B-03")
                json.dumps(out,allow_nan=False)
            finally:
                reader.close()

    def test_demo_two_views(self):
        root=Path(__file__).parents[1]/"demo"
        try:
            weights()
        except FileNotFoundError:
            self.skipTest("本解释器未安装本地 PP-OCRv6 权重")
        if not (root/"samples"/"00106.json").exists():
            self.skipTest("未附带 demo 图像")
        # 用冻结的车辆中心单测视觉归属。核对的是两张图上的读数，不能推断违停名单。
        cars=[dict(mark="demo",center=[15.23,24.61],violation=True)]
        reader=NumberReader(synchronous=True)
        try:
            for frame,camera in ((106,"2"),(112,"0")):
                sample=json.loads((root/"samples"/f"{frame:05}.json").read_bytes())
                source=next(i["file"] for i in sample["images"] if str(i["id"])==camera)
                image=cv2.imdecode(np.fromfile(root/source,dtype=np.uint8),cv2.IMREAD_COLOR)
                reader.update(sample,{camera:image},cars,[camera])
            out=reader.finish(cars)["demo"]
            self.assertEqual(out["report_id"],"B-01")
            self.assertEqual({v["camera"] for v in out["observations"]},{"0","2"})
        finally:
            reader.close()

    def test_final_reads_rotate_among_unresolved_cars(self):
        reader=NumberReader(synchronous=True,recognizer=lambda patches:[("",0.)])
        first=[view(t) for t in range(8)]
        final=view(9)
        final.ray=(0.,1.,-.1)
        final.quality=.05
        reader.views=first+[final]
        for item in reader.views:
            item.reads=None
        cars=[dict(mark="X",center=[10.,0.]),dict(mark="Y",center=[0.,10.])]
        reader.finish(cars)
        self.assertIsNotNone(final.reads)
        self.assertEqual(sum(v.reads is not None for v in reader.views),6)
        reader.close()


if __name__=="__main__":
    unittest.main()
