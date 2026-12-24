"""按相机实测参数及黄网格暗块尺寸构造回归图，不依赖本地实采目录。"""

import unittest

import numpy as np

from detection.positions import PositionMap
from perception.camera import Camera


class GridRejectionTest(unittest.TestCase):
    def setUp(self):
        self.sensor = dict(id="2", position=dict(x=0, y=0, z=1.91),
                           orientation=dict(ori_z=0),
                           intrinsic_matrix=[124., 0., 320., 0., 124., 240., 0., 0., 1.])
        self.regions = [dict(id="grid", type=1, pos_x=10, pos_y=0, ori_z=0, length=20, width=20)]
        self.positions = PositionMap(self.regions)
        self.image = np.full((480, 640, 3), 180, dtype=np.uint8)
        # 相邻黄线间的暗块约高 1.18 m，曾在连续多帧中被当成车辆。
        self.image[288:400, 312:442] = (25, 210, 240)
        self.image[298:390, 322:432] = (84, 77, 72)

    def observe(self):
        for i in range(4):
            pose = dict(pos_x=0, pos_y=0.05*i, ori_z=0)
            camera = Camera(self.sensor, pose, self.image.shape)
            self.positions.observe(self.image, camera, f"{i}.png", i)

    def test_same_height_check_in_parking_area(self):
        self.positions = PositionMap([dict(self.regions[0], id="parking", type=0)])
        # 约 1.27 m 的轮廓仍保留，较低的路面暗块仍过滤。
        self.image[251:271, 294:346] = (45, 45, 45)
        self.observe()
        self.assertEqual(self.positions.stats["rejected_low"], 4)
        car, = self.positions.vehicles()
        self.assertEqual(car["zone"], "停车区")
        self.assertTrue(all(v["box"] == [294, 251, 52, 20] for v in car["views"]))

    def test_repeated_grid_patch_does_not_guide_or_report(self):
        self.observe()
        self.assertEqual(self.positions.stats["rejected_low"], 4)
        self.assertEqual(self.positions.guidance(), ())
        self.assertEqual(self.positions.vehicles(), [])

    def test_dark_car_kept_above_grid(self):
        # 同帧保留投影高度约 1.43 m 的深色车，不依赖车漆颜色或贴纸。
        self.image[248:269, 294:346] = (45, 45, 45)
        self.observe()
        self.assertEqual(self.positions.stats["rejected_low"], 4)
        self.assertEqual(len(self.positions.guidance()), 1)
        car, = self.positions.vehicles()
        self.assertEqual(car["sightings"], 4)
        self.assertEqual(car["zone"], "禁停区")
        self.assertTrue(all(v["box"] == [294, 248, 52, 21] for v in car["views"]))
