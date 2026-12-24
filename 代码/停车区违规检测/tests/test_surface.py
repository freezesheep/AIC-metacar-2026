"""只读检查实拍相机视野；缺少旧照片时仍保留几何与遮挡回归。"""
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
from survey_drive import ground_score


def crosshatch():
    frame = np.full((480, 640, 3), (92, 74, 72), np.uint8)
    for x in range(-160, 800, 96):
        for direction in (1, -1):
            cv2.line(frame, (x, 240), (x+direction*210, 450), (18, 220, 245), 13)
    return frame


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        info = dict(id="0", position=dict(x=1.67, y=0., z=1.91), orientation=dict(ori_z=0.),
                    intrinsic_matrix=[123., 0., 320., 0., 123., 240., 0., 0., 1.])
        self.front = Camera(info, dict(pos_x=0., pos_y=0., ori_z=0.), (480, 640))
        self.site = shapely.box(1., -10., 30., 10.)

    def test_only_projected_grid(self):
        grid = crosshatch()
        self.assertLess(ground_score(grid), SURVEY_GROUND_MIN)
        self.assertGreater(inspection_ground(grid, self.front, self.site), SURVEY_GROUND_MIN)
        outside = shapely.box(-10., -8., 0., 8.)
        for zone in (None, shapely.GeometryCollection(), outside):
            self.assertEqual(inspection_ground(grid, self.front, zone), ground_score(grid))

    def test_occlusion_cannot_be_removed_by_grid(self):
        for color in [(0, 0, 0), (50, 50, 50), (5, 90, 245), (125, 27, 5), (255, 255, 255)]:
            image = crosshatch()
            image[270:390, 230:410] = color
            self.assertLess(inspection_ground(image, self.front, self.site), SURVEY_GROUND_MIN)
        for color in [(0, 0, 0), (22, 210, 245), (92, 74, 72)]:
            image = crosshatch()
            image[:] = color
            self.assertLess(inspection_ground(image, self.front, self.site), SURVEY_GROUND_MIN)

    def test_thin_bright_stripe_only_in_site(self):
        image = np.full((480, 640, 3), 159, np.uint8)
        image[304:316] = 255
        self.assertLess(ground_score(image), SURVEY_GROUND_MIN)
        self.assertGreater(inspection_ground(image, self.front, self.site), SURVEY_GROUND_MIN)
        self.assertEqual(inspection_ground(image, self.front, shapely.box(-5., -5., 0., 0.)),
                         ground_score(image))
        image[300:350] = 255
        self.assertLess(inspection_ground(image, self.front, self.site), SURVEY_GROUND_MIN)

    def test_recorded_grid_and_obstruction_if_available(self):
        folder = Path(__file__).resolve().parents[1]/"runs"/"20261220_190801_973128"
        clear, occupied = [310, 432, 485, 529, 545, 620, 652], [250, 460]
        if not (folder/"static.json").is_file():
            self.skipTest("该轮实拍未保留")
        regions = json.loads((folder/"static.json").read_text("utf8"))["vla_extension"]["regions"]
        zones = shapely.union_all([region_shape(r) for r in regions])
        for number in clear+occupied:
            path = folder/"samples"/f"{number:05}.json"
            if not path.is_file():
                self.skipTest("该轮采集索引缺失")
            sample = json.loads(path.read_text("utf8"))
            source = next(p for p in sample["images"] if p["id"] == "2")
            if not source["file"] or not (folder/source["file"]).is_file():
                self.skipTest("该轮采集图像缺失")
            frame = cv2.imdecode(np.fromfile(folder/source["file"], np.uint8), 1)
            cam = next(c for c in sample["sensor"]["ego_rgb_cams"] if c["id"] == source["id"])
            model = Camera(cam, sample["pose_gnss"], frame.shape)
            with self.subTest(frame=number):
                self.assertLess(ground_score(frame), SURVEY_GROUND_MIN)
                self.assertEqual(inspection_ground(frame, model, zones) >= SURVEY_GROUND_MIN,
                                 number in clear)
