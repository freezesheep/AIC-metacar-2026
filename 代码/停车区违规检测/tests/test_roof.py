"""合成黄牌与替身 OCR。无需本地采集目录或模型权重。"""
import unittest

import cv2
import numpy as np

from perception.camera import Camera
from perception.roof import find_roofs, reco_roof


def lens(pitch=0):
    cam = dict(id="0", position=dict(x=0, y=0, z=1.9),
               orientation=dict(ori_y=pitch, ori_z=0),
               intrinsic_matrix=[130, 0, 320, 0, 130, 240, 0, 0, 1])
    return Camera(cam, dict(pos_x=0, pos_y=0, ori_z=0), (480, 640))


class RoofTest(unittest.TestCase):
    def setUp(self):
        self.im = np.full((480, 640, 3), 181, np.uint8)

    def add_plate(self, x, y, w, h):
        self.im[y+h+1:y+4*h, max(0, x-w):x+2*w] = (38, 25, 79)
        face = self.im[y:y+h, x:x+w]
        face[:] = (15, 182, 226)
        face[1:-1, 2:-2:4] = 18

    def test_edge_car_and_small_distant_plate(self):
        self.add_plate(2, 245, 48, 14)
        self.add_plate(408, 242, 11, 5)
        big, small = find_roofs(self.im, lens())
        self.assertEqual(big["box"], [2, 245, 48, 14])
        self.assertEqual(small["box"], [408, 242, 11, 5])
        self.assertTrue(0 < small["quality"] < big["quality"] <= 1)

    def test_markings_clipped_and_missing_body(self):
        self.add_plate(0, 245, 25, 10)
        self.add_plate(590, 244, 50, 15)
        self.add_plate(204, 320, 30, 10)
        self.im[332:] = 45
        cv2.line(self.im, (15, 354), (580, 410), (18, 185, 222), 9)
        self.im[243:254, 408:448] = (15, 182, 226)
        self.im[245:252, 410:444:4] = 8
        self.assertEqual(find_roofs(self.im, lens()), [])

    def test_horizon_tracks_pitch(self):
        self.add_plate(302, 200, 29, 9)
        self.assertEqual(find_roofs(self.im, lens()), [])
        hit, = find_roofs(self.im, lens(18))
        self.assertEqual(hit["box"], [302, 200, 29, 9])

    def test_keep_both_original_readings_and_image(self):
        class Reader:
            def __init__(self):
                self.calls = []

            def _text(self, view, detect):
                self.calls.append((view, detect))
                return [("原始?", 0.32)] if len(self.calls) == 1 else [("翻转", 0.99)]

        reader = Reader()
        self.add_plate(510, 246, 41, 10)
        raw = self.im.copy()
        hit, = find_roofs(self.im, lens())
        self.assertEqual(reco_roof(self.im, hit["box"], reader), [
            dict(text="原始?", score=0.32, mirrored=False),
            dict(text="翻转", score=0.99, mirrored=True)])
        self.assertFalse(any(detect for image, detect in reader.calls))
        np.testing.assert_array_equal(reader.calls[0][0][:, ::-1], reader.calls[1][0])
        np.testing.assert_array_equal(self.im, raw)

    def test_invalid_image_or_box(self):
        for bad in (None, self.im[:, :-1], self.im[:, :, 0]):
            with self.assertRaises(ValueError):
                find_roofs(bad, lens())
        for bad in ([-1, 0, 9, 4], [600, 240, 50, 12], [300, 241, 12, 0]):
            with self.assertRaises(ValueError):
                reco_roof(self.im, bad, None)


if __name__ == "__main__":
    unittest.main()
