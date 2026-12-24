"""车辆后处理的合成几何测试和冻结结果回归。"""
from copy import deepcopy
import sys
import unittest

import numpy as np

from vehicle_filter import filter_vehicles


def car(box, score=.5, **extras):
    x, y, r, b = box
    return {"label":"vehicle", "xyxy":list(box), "confidence":score,
            "polygon":[[x,y],[r-1,y],[r-1,b-1],[x,b-1]], **extras}


class TestVehicleFilter(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((480,640,3),128,np.uint8)

    def test_repeated_fragments_and_nonvehicles(self):
        full = car((110,240,208,273),.88,source="full")
        objects = [car((110,242,160,272),.38), {"label":"cone"}, full,
                   car((169,241,208,271),.35), {"label":"barrier"}]
        original = deepcopy(objects)
        self.assertEqual(filter_vehicles(self.frame,objects),[full,objects[1],objects[4]])
        self.assertEqual(objects,original)

    def test_occluded_distant_vehicle_inside_truncated_one(self):
        objects = [car((0,235,410,480),.86), car((258,247,281,256),.42)]
        self.assertEqual(filter_vehicles(self.frame,objects),objects)

    def test_missing_overlap_of_visible_surfaces(self):
        back,front = car((20,242,120,270)),car((44,243,133,270))
        back["polygon"] = [[20,243],[41,243],[41,268],[20,268]]
        self.assertEqual(filter_vehicles(self.frame,[front,back]),[front,back])

    def test_two_independent_detections_under_weak_box(self):
        a,b = car((121,241,151,259),.88),car((152,241,185,259),.83)
        objects = [a,car((120,240,186,260),.35),b]
        self.assertEqual(filter_vehicles(self.frame,objects),[a,b])

    def test_high_confidence_adjacent_vehicles(self):
        objects = [car((80,250,160,286),.8),car((104,248,184,286),.82)]
        self.assertEqual(filter_vehicles(self.frame,objects),objects)

    def test_near_clipped_wide_vehicle(self):
        a,b = car((0,251,420,479),.81), car((205,251,640,480),.84)
        fused = filter_vehicles(self.frame,[a,b])
        self.assertEqual(len(fused),1)
        self.assertEqual(fused[0]["xyxy"],[0,251,640,480])
        self.assertEqual(fused[0]["confidence"],.84)
        self.assertEqual(filter_vehicles(self.frame,[b,a]),fused)

    def test_small_yellow_plate_and_vehicles(self):
        self.frame[:]=(0,185,230)
        plate=car((160,238,193,248),.31)
        true_objects=[car((220,237,250,246),.84),car((0,248,36,258),.32),
                      car((310,245,443,288),.32)]
        self.assertEqual(filter_vehicles(self.frame,[plate,*true_objects]),true_objects)

    def test_missing_masks_are_not_automatic_duplicates(self):
        objects = [car((20,250,110,280),polygon=[]),car((21,252,85,276),polygon=[])]
        self.assertEqual(filter_vehicles(self.frame,objects),objects)


def report():
    """比较同一网络的缓存预测，排除训练改变与计算设备差异。"""
    from corpus import ART, ROOT, image, read
    from evaluate import compare, metrics

    for stem in ("audit","blind"):
        rows = read(ART/"baseline_v2"/(stem+"_details.json"))
        outputs = []
        for row in rows:
            bgr = image(ROOT/"audit"/"images"/row["image"])
            objects = [m["prediction"] for m in row["matches"]] + row["false_positives"] + row["ignored"]
            filtered = filter_vehicles(bgr,objects)
            outputs.append({**row, **compare(row["objects"],filtered)})
        for title,group in (("baseline",rows),("filtered",outputs)):
            result = metrics(group)
            print(stem,title,result["vehicle"],result["silver"])


if __name__=="__main__":
    if sys.argv[1:]==["--baseline"]:
        report()
    else:
        unittest.main()
