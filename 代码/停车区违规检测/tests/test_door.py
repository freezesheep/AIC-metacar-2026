"""浅色车门编号定位。合成不同倾角、清晰度、背景色，不依赖实采记录。"""
import unittest

import cv2
import numpy as np

from perception.camera import Camera
from perception.door import find_doors


def camera(image):
    h, w = image.shape[:2]
    meta = dict(id="left", position=dict(x=0., y=1., z=1.9), orientation=dict(ori_z=270.),
                intrinsic_matrix=[160, 0, w/2, 0, 160, h/2, 0, 0, 1])
    return Camera(meta, dict(pos_x=0., pos_y=0., ori_z=0.), image.shape)


def stamp(image, x, y, size, slope):
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.putText(mask, "K-17", (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, 255, 1, cv2.LINE_8)
    h, w = mask.shape
    mask = cv2.warpAffine(mask, np.float32([[1, 0, 0], [slope, 1, -x*slope]]),
                          (w, h), flags=cv2.INTER_NEAREST)
    image[mask > 0] = (206, 210, 224)
    return list(cv2.boundingRect(mask))


class DoorTest(unittest.TestCase):
    def test_tight_boxes_with_tilt_and_clipping(self):
        for color in [(100, 47, 10), (35, 80, 27), (23, 20, 60), (40, 45, 60)]:
            with self.subTest(color=color):
                image = np.full((420, 500, 3), color, np.uint8)
                edge = stamp(image, 0, 245, .30, .36)
                large = stamp(image, 340, 290, .50, -.24)
                # 模拟远处融成两个白色连通块的字行。
                image[226:229, 170:172] = 208
                image[226:229, 174:179] = 208
                original = image.copy()
                rows = find_doors(image, camera(image))
                self.assertEqual([r["box"] for r in rows], [large, edge, [170, 226, 9, 3]])
                self.assertGreater(rows[0]["quality"], rows[-1]["quality"])
                np.testing.assert_array_equal(image, original)

    def test_reject_sky_grid_and_lines(self):
        image = np.full((420, 500, 3), 48, np.uint8)
        stamp(image, 14, 145, .3, 0)
        for x in range(-240, 500, 34):
            cv2.line(image, (x, 280), (x+200, 420), (106, 196, 203), 5)
            cv2.line(image, (x, 420), (x+200, 280), (106, 196, 203), 5)
        cv2.line(image, (12, 240), (185, 275), (240, 240, 240), 5)
        self.assertFalse(find_doors(image, camera(image)))

    def test_mismatched_image(self):
        image = np.zeros((420, 500, 3), np.uint8)
        cam = camera(image)
        self.assertFalse(find_doors(image, cam))
        for bad in (None, image[:-1], image[:, :, 0], image.astype(np.float32)):
            with self.assertRaises(ValueError):
                find_doors(bad, cam)


if __name__ == "__main__":
    unittest.main()
