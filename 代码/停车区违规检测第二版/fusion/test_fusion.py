"""从第二版目录执行 python -m unittest fusion.test_fusion。只依赖 NumPy 和 OpenCV。"""
import json
import math
import unittest

import numpy as np

from fusion import Fusion
from fusion.geometry import Camera, Observation
from fusion.tracking import Tracker


def sample(t, *, ego_x=0., yaw=0., sha=None):
    cams = []
    for key, heading in enumerate([0., 90., 270., 180.]):
        cams.append(dict(id=str(key), orientation=dict(ori_z=heading),
                         position=dict(x=0., y=0., z=2.), image_width=640, image_height=480,
                         intrinsic_matrix=[120., 0., 320., 0., 120., 240., 0., 0., 1.]))
    return dict(sensor=dict(ego_rgb_cams=cams), pose_gnss=dict(pos_x=ego_x, pos_y=0., ori_z=yaw),
                scene_status=dict(used_time=t), images=[dict(id="0", sha256=sha)])


def box(left=315., bottom=280., label="cone"):
    return dict(label=label, xyxy=[left, bottom-15, left+10, bottom], confidence=.90)


def observed(x, y, label="vehicle"):
    return Observation(np.array([x, y], float), label, .9, .32, {"0"}, False)


class FusionTests(unittest.TestCase):
    def test_projection_and_serialization(self):
        fusion = Fusion()
        result = fusion.update(sample(0.), {str(i): [box()] for i in range(4)})
        points = [t["xy_m"] for t in result["tracks"]]
        np.testing.assert_allclose(points, [[6., 0.], [0., -6.], [0., 6.], [-6., 0.]], atol=.001)
        self.assertEqual(fusion.render().shape, (600, 600, 3))
        json.dumps(result, allow_nan=False)

    def test_ego_compensation_and_static_evidence(self):
        fusion = Fusion()
        for i in range(8):
            dx = .2*i
            record = fusion.update(sample(i*.2, ego_x=dx, yaw=180.),
                                   {"3": [box(bottom=240.+240./(6.-dx))]})
        self.assertEqual(len(record["tracks"]), 1)
        track = record["tracks"][0]
        np.testing.assert_allclose(track["xy_m"], [6., 0.], atol=.001)
        self.assertEqual(track["motion"], "stationary")

    def test_overlapping_cameras_and_close_cones(self):
        fusion = Fusion()
        # 同一锥桶 (6, -6) 同时出现在前、右视角。另一锥桶只相隔 .2 m。
        result = fusion.update(sample(0.), {"0": [box(435.), box(439.)], "1": [box(195.)]})
        self.assertEqual(len(result["tracks"]), 2)
        self.assertEqual(result["tracks"][0]["cameras"], ["0", "1"])
        self.assertEqual(result["tracks"][0]["full_hits"], 1)

    def test_duplicate_and_seek(self):
        f = Fusion()
        a = f.update(sample(.1, sha="x"), {"0": [box()]})
        b = f.update(sample(.3, ego_x=1., sha="x"), {"0": [box()]})
        self.assertEqual(b["duplicate_cameras"], ["0"])
        self.assertEqual(a["tracks"][0]["xy_m"], b["tracks"][0]["xy_m"])
        self.assertFalse(b["tracks"][0]["confirmed"])
        c = f.update(sample(.3, sha="y"), {"0": [box()]})
        self.assertEqual(c, b)
        self.assertEqual(f.update(sample(.2), {})["tracks"], [])

    def test_invalid_geometry_and_truncation(self):
        f = Fusion()
        result = f.update(sample(0.), {"0": [box(bottom=230.), box(left=math.nan),
                                               box(0., 480., "vehicle")]})
        self.assertEqual(len(result["tracks"]), 1)
        self.assertTrue(result["tracks"][0]["partial"])
        self.assertGreater(result["tracks"][0]["sigma_m"], 1.)
        self.assertFalse(result["tracks"][0]["confirmed"])
        self.assertIn("camera_0_invalid_box", result["warnings"])
        self.assertNotIn(4, f.grid)
        with self.assertRaises(ValueError):
            f.update(sample(math.nan), {})

    def test_duplicate_ground_compensated_then_expired(self):
        f = Fusion()
        road = np.zeros((480, 640), np.uint8)
        road[279:282, 319:322] = 3
        f.update(sample(0., sha="s"), {}, {"0": road})
        self.assertEqual(f.grid[70, 100], 3)
        out = f.update(sample(.2, ego_x=1., sha="s"), {}, {"0": road})
        self.assertEqual(out["carried_surface_cameras"], ["0"])
        self.assertEqual(f.grid[75, 100], 3)
        self.assertEqual(f.grid[70, 100], 0)
        f.update(sample(.4, ego_x=1., sha="s"), {}, {"0": road})
        self.assertNotIn(3, f.grid)

    def test_near_vehicle_clipped_despite_detector_inset(self):
        # 右视实录的 SUV 车轮被裁掉，检测框离下沿仍有 2.25 像素。
        info = sample(0.)["sensor"]["ego_rgb_cams"][1]
        for scale in (.5, 1., 2.):
            camera = Camera(info, np.zeros(2), np.eye(3),
                            dict(width=640*scale, height=480*scale))
            for coords in ([35.9, 246.07, 352.83, 477.75],
                           [2.27, 245.07, 297.52, 477.71],
                           [2., 241., 219., 410.], [421., 241., 638., 410.]):
                with self.subTest(scale=scale, coords=coords):
                    obs = camera.project_box(dict(label="vehicle", confidence=.83,
                                                  xyxy=np.array(coords)*scale))
                    self.assertTrue(obs.partial)
                    self.assertGreater(obs.sigma, 1.3)

    def test_edge_margin_keeps_full_boxes_and_nonvehicles(self):
        camera = Camera(sample(0.)["sensor"]["ego_rgb_cams"][0], np.zeros(2), np.eye(3), {})
        for label, coords in (("vehicle", [35., 246., 353., 473.]),
                              ("vehicle", [1.2, 246., 75., 281.]),
                              ("cone", [2., 241., 58., 478.]),
                              ("barrier", [33., 246., 353., 477.75])):
            with self.subTest(label=label, coords=coords):
                obs = camera.project_box(dict(label=label, confidence=.89, xyxy=coords))
                self.assertFalse(obs.partial)

    def test_ground_visible_only_and_masked_by_bbox(self):
        f = Fusion()
        road = np.full((480, 640), 2, np.uint8)
        f.update(sample(0.), {"0": [box()]}, {"0": road})
        self.assertEqual(f.grid[70, 100], 5)
        self.assertEqual(f.grid[40, 100], 2)
        self.assertEqual(f.grid[130, 100], 0)
        self.assertEqual(f.grid[100, 100], 6)
        f.update(sample(.2), {"0": [box()]}, {"0": road})
        self.assertEqual(f.grid[70, 100], 4)

    def test_vehicle_side_and_end_on(self):
        f = Fusion()
        # 9.0 m 前车，分别取车身近似宽度 2 m 与侧面长度 4 m。
        for half_width, nearest_wheel in [(1., 7.4), (2., 8.1)]:
            width = 120. * half_width / nearest_wheel
            result = f.update(sample(nearest_wheel), {"0": [
                dict(label="vehicle", xyxy=[320.-width, 243., 320.+width, 240.+240./nearest_wheel],
                     confidence=.92)]})
            self.assertAlmostEqual(result["tracks"][0]["xy_m"][0], 9., delta=.8)

    def test_velocity_stop_outlier_and_age(self):
        tracker = Tracker()
        for i in range(12):
            record = tracker.update([observed(13.-.5*i, -3.)], i*.2)[0]
        self.assertEqual(record["motion"], "moving")
        self.assertAlmostEqual(record["vxy_mps"][0], -2.5, delta=.3)
        self.assertLess(record["predictions"][1]["xy_m"][0], record["xy_m"][0])
        # 135 ms 内突跳 1.7 m，应限制速度与状态的单次修正。
        new = tracker.update([observed(5.8, -3.)], 2.335)[0]
        self.assertEqual(new["id"], record["id"])
        self.assertLess(abs(new["xy_m"][0] - record["xy_m"][0]), 1.2)
        self.assertEqual(tracker.update([], 2.7)[0]["id"], record["id"])
        self.assertFalse(tracker.update([], 4.))
        for i in range(20):
            record = tracker.update([observed(7.5, -3.)], 4.+i*.2)[0]
        self.assertEqual(record["motion"], "stationary")
