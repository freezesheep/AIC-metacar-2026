"""车辆落地点与楼体视线的几何回归，不依赖模型或训练平台。"""

import math
import unittest

from navigation.vehicle_gate import VehicleGate
from perception.obstacle_vision import Detection
from tests.test_obstacle_vision import _camera


def _building(x, y, length=4.0, width=8.0, yaw=0.0):
    return dict(pos_x=x, pos_y=y, length=length, width=width, ori_z=yaw)


def _contact(forward, right=0.0, sigma=0.1, kind="parked_car"):
    return Detection(kind, forward, right, 0.41, sigma, 0.86, (0, 242, 17, 63))


class VehicleGateTests(unittest.TestCase):
    def test_roadblock_at_wall_survives_but_hidden_one_does_not(self):
        gate = VehicleGate([_building(10, 0)])
        near = _contact(8.1, kind="cone")
        behind = _contact(10, sigma=1.5, kind="barrier")
        visible, rejected = gate.filter((0, 0, 0), _camera(), [near, behind], roadblocks=True)
        self.assertEqual((visible, rejected), ([near], 1))

    def test_visibility_preserves_order_and_other_kinds(self):
        gate = VehicleGate([_building(10, 0), _building(16, 0)])
        near = _contact(5)
        cone, barrier = _contact(8, kind="cone"), _contact(9, kind="barrier")
        items = [cone, _contact(8), near, _contact(10), _contact(21), barrier]
        visible, rejected = gate.filter((0, 0, 0), _camera(), items)
        self.assertEqual(visible, [cone, near, barrier])
        self.assertEqual(rejected, 3)

    def test_uses_lens_offset_and_preserves_parallel_vehicles(self):
        camera = _camera()
        camera["position"]["y"] = 2.0
        gate = VehicleGate([_building(5, 1, length=1, width=0.8)])
        # 车心至接地点的连线经过 y=0，只有镜头至接地点的视线穿楼。
        car = _contact(10)
        self.assertEqual(gate.filter((0, 0, 0), camera, [car]), ([], 1))
        self.assertEqual(gate.filter((0, 0, 0), _camera(), [car]), ([car], 0))

    def test_rotated_building_and_virtual_side_camera(self):
        camera = _camera()
        camera["position"]["x"] = 1.09
        gate = VehicleGate([_building(12, 10, length=4, width=8, yaw=90)])
        # 朝南的虚拟镜头，画面右侧为西。楼旋转后横跨 x=8..16，挡住第一条视线。
        clear = _contact(10, 6)
        visible, rejected = gate.filter((12, 20, -math.pi / 2), camera, [_contact(10, 4.4), clear])
        self.assertEqual((visible, rejected), ([clear], 1))

    def test_window_in_recorded_straight_keeps_real_foreground(self):
        # 场景四 40.03856 s，画面最左侧的窗台曾投到外墙前约 0.9 m。
        gate = VehicleGate([_building(578.7, 35.66, length=49.4, width=18.23)])
        pose = (578.515, 54.387, -math.radians(186.37))
        window = _contact(5.37474, -9.36953, 0.1744)
        foreground = _contact(4.45, -7.03, 0.1744)
        self.assertEqual(gate.filter(pose, _camera(), [window, foreground]), ([foreground], 1))

    def test_large_depth_error_cannot_erase_car_in_front_of_wall(self):
        gate = VehicleGate([_building(10, 0)])
        car = _contact(6.5, sigma=3.0)
        self.assertEqual(gate.filter((0, 0, 0), _camera(), [car]), ([car], 0))

    def test_incomplete_buildings_are_not_occlusion_evidence(self):
        gate = VehicleGate([{}, _building(10, 0, length=0), _building(12, 0, yaw=float("nan"))])
        car = _contact(12)
        self.assertEqual(gate.filter((0, 0, 0), _camera(), [car]), ([car], 0))
