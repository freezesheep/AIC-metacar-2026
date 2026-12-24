"""合成地面投影验证动态位置融合，无实采场景或识别结果依赖。"""

import unittest

import numpy as np

from detection.positions import PositionMap
from perception.camera import Camera


def camera(x, y, yaw=0, key="0"):
    sensor = dict(id=key, position=dict(x=0, y=0, z=1.875), orientation=dict(ori_z=yaw),
                  intrinsic_matrix=[128., 0., 320., 0., 128., 240., 0., 0., 1.])
    return Camera(sensor, dict(pos_x=x, pos_y=y, ori_z=0), (480, 640))


def scene(*rectangles):
    image = np.full((480, 640, 3), 176, np.uint8)
    for x, y, w, h in rectangles:
        image[y:y+h, x:x+w] = (85, 32, 20)
    return image


class PositionTest(unittest.TestCase):
    def setUp(self):
        self.region = dict(id="r", type=1, pos_x=12, pos_y=-6, ori_z=52, length=8, width=5)
        self.front = camera(2, -6)
        self.side = camera(12, -16, 270, "2")
        # 同一辆车从两垂直方向拍摄。底边深度 10 m，框中心视线交于 (12, -6)。
        self.near = scene((295, 245, 50, 20))
        self.far = scene((308, 243, 24, 10))

    def test_intersection_and_zone(self):
        m = PositionMap([self.region])
        m.observe(self.near, self.front, "a.png", 1)
        m.observe(self.near, self.side, "b.png", 2)
        m.observe(self.far, camera(-8, -6), "c.png", 3)
        car, = m.vehicles()
        self.assertEqual((car["zone"], car["region_id"]), ("禁停区", "r"))
        np.testing.assert_allclose(car["center"], [12, -6], atol=.1)
        self.assertEqual(car["sightings"], 3)
        self.assertEqual({d["file"] for d in car["views"]}, {"a.png", "b.png", "c.png"})
        self.assertEqual(m.stats["far"], 1)
        self.assertEqual(m.stats["assigned"], 3)
        self.assertEqual(m.vehicles(), [car])

    def test_single_instant_or_far_only_not_counted(self):
        m = PositionMap([self.region])
        m.observe(self.near, self.front, "a.png", 1)
        m.observe(self.near, self.side, "b.png", 1)
        self.assertEqual(m.vehicles(), [])
        other = PositionMap([self.region])
        other.observe(self.far, camera(-8, -6), "c.png", 2)
        other.observe(self.far, camera(-8, -5.9), "d.png", 3)
        self.assertEqual(other.vehicles(), [])

    def test_far_guidance_needs_parallax_and_cannot_create_a_report(self):
        m = PositionMap([self.region])
        for i in range(8):
            m.observe(self.far, camera(-8, -6+i*.01), f"front{i}.png", i)
        self.assertEqual(m.guidance(), ())
        for i in range(8):
            m.observe(self.far, camera(12+i*.01, -26, 270, "2"), f"side{i}.png", i+8)
        point, = m.guidance()
        np.testing.assert_allclose(point, [12, -6], atol=.1)
        self.assertEqual(m.vehicles(), [])
        self.assertEqual(m.stats["vehicles"], 0)

    def test_region_edge_and_overlaps(self):
        edge = dict(self.region, pos_x=8, ori_z=0)
        for regions in [[edge], [self.region, dict(self.region, id="overlap", type=0)], []]:
            m = PositionMap(regions)
            m.observe(self.near, self.front, "front.png", 1)
            m.observe(self.near, self.side, "side.png", 2)
            car, = m.vehicles()
            self.assertEqual((car["zone"], car["region_id"]), ("待确认", None))

    def test_low_grid_patch_is_not_a_car(self):
        m = PositionMap([self.region])
        image = scene((275, 298, 90, 43))
        image[286:298, 260:390] = (25, 210, 240)
        for i in range(2):
            m.observe(image, camera(0, i/10), f"{i}.png", i)
        self.assertEqual(m.vehicles(), [])
        self.assertEqual(m.stats["rejected_low"], 2)

    def test_two_parallel_cars_in_same_view(self):
        m = PositionMap([dict(self.region, type=0, ori_z=0, width=9)])
        image = scene((294, 245, 22, 20), (324, 245, 22, 20))
        for i in range(3):
            m.observe(image, camera(2+i/10, -6), f"{i}.png", i)
        first, second = m.vehicles()
        self.assertEqual((first["zone"], second["zone"]), ("停车区", "停车区"))
        self.assertGreater(abs(first["center"][1]-second["center"][1]), 2.0)
        self.assertEqual([first["sightings"], second["sightings"]], [3, 3])

