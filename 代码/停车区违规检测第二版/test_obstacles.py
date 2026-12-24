"""专项模块与车辆模型的交叉检查。"""
import unittest
import numpy as np

from obstacles import consolidate, supported
from tiny_cones import supplement
from evaluate_obstacles import check_partitions


def box(kind,xyxy,confidence=.8):
    return dict(label="cone" if kind=="cone" else "barrier",subtype=kind,xyxy=xyxy,
                confidence=confidence,polygon=[])


class RoadObjects(unittest.TestCase):
    def setUp(self):
        self.im=np.zeros((480,640,3),np.uint8)
        self.car=dict(label="vehicle",confidence=.97,xyxy=[120,240,320,330],
                      polygon=[[120,240],[320,240],[320,330],[120,330]])

    def test_split(self):
        check_partitions()

    def test_tiny_rejects_roof_and_car_interior(self):
        candidates = [box("cone", [148, 229, 156, 239]),
                      box("cone", [164, 252, 172, 263]),
                      box("cone", [103, 243, 111, 254])]
        self.assertEqual(supplement([self.car], candidates), [self.car, candidates[-1]])

    def test_tiny_merges_duplicate_windows_keeps_neighbor(self):
        a = box("cone", [24, 245, 32, 255])
        b = box("cone", [33, 245, 41, 255])
        duplicate = box("cone", [26, 244, 34, 256])
        self.assertEqual(supplement([], [a, duplicate, b]), [a, b])
        self.assertEqual(supplement([a], [duplicate, b]), [a, b])

    def test_grouped_cones(self):
        items=[box("cone",[70,250,80,270]),box("cone",[77,250,87,270]),
               box("cone",[70,250,82,269],.4)]
        self.assertEqual(len(consolidate([],items,self.im)),2)

    def test_overlapping_different_types(self):
        items=[box("cone",[12,265,38,300]),box("fence",[6,245,155,298])]
        self.assertEqual(len(consolidate([],items,self.im)),2)

    def test_roof_plate_vs_ground_board(self):
        plate=box("warning_board",[168,221,222,240],.91)
        self.im[221:240,168:222]=(32,190,228)
        self.assertFalse(supported(self.im,plate,[self.car]))
        self.assertTrue(supported(self.im,plate,[]))
        self.assertTrue(supported(self.im,box("warning_board",[168,240,222,350]),[self.car]))

    def test_low_score_needs_evidence(self):
        cone=box("cone",[50,250,64,263],.12)
        self.assertFalse(supported(self.im,cone,[]))
        self.im[251:262,53:60]=(12,115,232)
        self.im[254:257,53:60]=245
        self.assertTrue(supported(self.im,cone,[]))

    def test_vehicle_in_front_of_fence(self):
        fence=box("fence",[0,229,328,312])
        self.assertTrue(supported(self.im,fence,[self.car]))

    def test_obstacle_overlay(self):
        rail=box("guardrail",[120,300,325,335],.75)
        self.assertTrue(supported(self.im,rail,[self.car]))
        self.assertFalse(supported(self.im,box("guardrail",[120,240,319,330],.60),[self.car]))


if __name__=="__main__":
    unittest.main()
