import hashlib
import json
import unittest
from collections import defaultdict

import numpy as np

from corpus import ROOT, DATA, read, image
from evaluate import compare
from pipeline import Perception


class TestData(unittest.TestCase):
    def test_splits(self):
        inv = read(DATA/"inventory.json")
        index = {r["image"]:r for r in inv}
        self.assertEqual(len(inv),len({r["sha256"] for r in inv}))
        seen=defaultdict(set)
        for row in read(DATA/"manifest.json"):
            src=index[row["source"]]
            self.assertEqual((row["split"],row["sha256"]),(src["split"],src["sha256"]))
            self.assertNotEqual(src["split"],"test")
            seen[row["split"]].update(row["sprites"])
        self.assertFalse(seen["train"] & seen["val"])
        for row in read(DATA/"augmentation.json"):
            for path in [row["source"],*row["foreground"]]:
                self.assertEqual(index[path]["split"],"train")
        test={r["sha256"] for r in inv if r["split"]=="test"}
        for row in read(ROOT/"audit"/"boxes.json"):
            path=ROOT/"audit"/"images"/row["image"]
            self.assertIn(hashlib.sha256(path.read_bytes()).hexdigest(),test)

    def test_blind(self):
        path=ROOT/"audit"
        seen={hashlib.sha256((path/"images"/r["image"]).read_bytes()).hexdigest()
              for r in read(path/"boxes.json")}
        seen.update(hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/"demo"/"frames").glob("*.png"))
        seen.update(r["image_sha256"] for r in read(ROOT/"surface"/"dataset"/"manifest.json"))
        for r in read(path/"blind.json"):
            sha=hashlib.sha256((path/"images"/r["image"]).read_bytes()).hexdigest()
            self.assertNotIn(sha,seen)
            seen.add(sha)

    def test_duplicate_prediction(self):
        item=dict(label="vehicle",confidence=.8,xyxy=[0,0,50,25])
        comp=compare([item],[item,item])
        self.assertEqual((len(comp["matches"]),len(comp["false_positives"])),(1,1))


class TestVision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline=Perception()
        cls.meta=read(ROOT/"demo"/"samples"/"00117.json")
        cls.frames={r["id"]:image(ROOT/"demo"/r["file"]) for r in cls.meta["images"]}

    def test_deployment(self):
        output=self.pipeline.process(self.meta,self.frames)
        self.assertEqual(len(output["fresh_cameras"]),4)
        self.assertFalse(output["warnings"])
        json.dumps(output,allow_nan=False)
        self.assertTrue(any(d["label"]=="vehicle" for d in output["detections"]["0"]))
        for key,objects in output["detections"].items():
            for obj in objects:
                x,y,r,b=np.rint(obj["xyxy"]).astype(int)
                self.assertTrue(0<=x<r<=640 and 0<=y<b<=480)
                self.assertFalse(self.pipeline.surfaces[key][y:b,x:r].any())
        self.assertEqual(self.pipeline.render(self.frames,output).shape,(760,1632,3))
        meta={**self.meta,"scene_status":{**self.meta["scene_status"],"used_time":27.}}
        repeated=self.pipeline.process(meta,self.frames)
        self.assertEqual(len(repeated["duplicate_cameras"]),4)
        self.assertFalse(repeated["fresh_cameras"])
        meta["scene_status"]["used_time"]=27.1
        subset=self.pipeline.process(meta,{"0":self.frames["0"]})
        self.assertIn("missing_camera_1",subset["warnings"])
        self.assertEqual(list(subset["detections"]),["0"])

    def test_reject_wrong_shape(self):
        with self.assertRaises(ValueError):
            self.pipeline.process(self.meta,{"0":self.frames["0"][:50]})


if __name__=="__main__":
    unittest.main()
