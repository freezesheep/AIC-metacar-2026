"""网格边缘必须有相连的地面纹理，轮胎和车身仍应触发保护。"""
import json
from pathlib import Path
import unittest

import cv2
import numpy as np
import shapely

from config import SURVEY_GROUND_MIN
from navigation.site import region_shape
from perception.camera import Camera
from perception.surface import inspection_ground
from test_surface import crosshatch


class SurfaceEdgeTests(unittest.TestCase):
    def setUp(self):
        info = dict(id="0", position=dict(x=1.67, y=0., z=1.91), orientation=dict(ori_z=0.),
                    intrinsic_matrix=[123., 0., 320., 0., 123., 240., 0., 0., 1.])
        self.front = Camera(info, dict(pos_x=0., pos_y=0., ori_z=0.), (480, 640))
        self.site = shapely.box(4.2, -10., 30., 10.)

    def test_grid_must_connect_across_projection_edge(self):
        image = crosshatch()
        self.assertGreater(inspection_ground(image, self.front, self.site), SURVEY_GROUND_MIN)
        # 近处同色图案与区内网格被普通路面完全隔开，不能借用远处的黄线。
        image[344:360] = (120, 137, 147)
        self.assertLess(inspection_ground(image, self.front, self.site), SURVEY_GROUND_MIN)

    def test_grid_at_bottom_after_projected_area_leaves_view(self):
        image = crosshatch()
        image[:360] = (120, 137, 147)
        # 裁剪区最下行投影在前方约 2.96 m，仍能看到地图边缘附近的格底和黄线。
        near = shapely.box(0., -10., 2.8, 10.)
        far = shapely.box(0., -10., 2., 10.)
        self.assertGreater(inspection_ground(image, self.front, near), SURVEY_GROUND_MIN)
        self.assertLess(inspection_ground(image, self.front, far), SURVEY_GROUND_MIN)

    def test_does_not_fill_objects_cutting_across_grid(self):
        for color in [(50, 50, 50), (75, 75, 75), (160, 160, 160), (7, 85, 245),
                      (22, 210, 245), (92, 74, 72)]:
            with self.subTest(color=color):
                image = crosshatch()
                image[270:390, 230:410] = color
                self.assertLess(inspection_ground(image, self.front, self.site), SURVEY_GROUND_MIN)

    def check_recorded(self, run, clear, occupied=()):
        folder = Path(__file__).resolve().parents[1]/"runs"/run
        if not (folder/"static.json").is_file():
            self.skipTest("该轮实拍未保留")
        regions = json.loads((folder/"static.json").read_text("utf8"))["vla_extension"]["regions"]
        zones = shapely.union_all([region_shape(r) for r in regions])
        for number in (*occupied, *clear):
            path = folder/"samples"/f"{number:05}.json"
            if not path.is_file():
                self.skipTest("该轮采集索引缺失")
            sample = json.loads(path.read_text("utf8"))
            source = next(p for p in sample["images"] if p["id"] == "0")
            if not source["file"] or not (folder/source["file"]).is_file():
                self.skipTest("该轮采集图像缺失")
            frame = cv2.imdecode(np.fromfile(folder/source["file"], np.uint8), 1)
            cam = next(c for c in sample["sensor"]["ego_rgb_cams"] if c["id"] == source["id"])
            model = Camera(cam, sample["pose_gnss"], frame.shape)
            with self.subTest(frame=number):
                self.assertEqual(inspection_ground(frame, model, zones) >= SURVEY_GROUND_MIN,
                                 number not in occupied)

    def test_recorded_grid_exit_and_crossing_vehicle_if_available(self):
        self.check_recorded("20261222_133513_562852", range(513, 549), (337, 338, 339))

    def test_recorded_straight_exit_and_low_saturation_grid_if_available(self):
        self.check_recorded("20261222_140413_482719", (*range(500, 508), *range(671, 676)))
