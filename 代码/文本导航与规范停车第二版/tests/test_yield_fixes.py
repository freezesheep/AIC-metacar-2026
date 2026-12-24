"""动态让行相关修复的离线回归：停放车投影漂移误判、让行制动限幅、前视摩托车补充。"""

import unittest
from types import SimpleNamespace

import numpy as np
from metacar import GearMode

import config
from control.motion_prediction import _targets
from control.speed import DriveLimits, _brake_gain, obstacle_stop
from navigation.campus import Frame
from navigation.obstacle_map import Track, _Filter, _Reading
from navigation.vehicle_gate import VehicleGate
from perception.multiview import _Frame, _infer
from perception.yolo import VehicleBox
from tests.test_obstacle_vision import _camera


def _track(id_, kind, x, y, *, vx=0.0, vy=0.0, subtype="vehicle", confirmed=True, last_seen=10.0):
    return Track(id_, kind, x, y, 0.36, 0.4, 10, confirmed, last_seen, vx, vy, 0.1, 0.0, 0.0,
                 subtype=subtype)


class ShadowTests(unittest.TestCase):
    def setUp(self):
        self.site = SimpleNamespace(frame=Frame(0.0, 0.0, 0.0))
        self.msg = SimpleNamespace(obstacles=[], scene_status=SimpleNamespace(used_time=10.0),
                                   main_vehicle=SimpleNamespace(id=1))

    def test_moving_parked_car_shadowed_by_static_neighbor(self):
        moving = _track(1, "parked_car", 682.9, 56.9, vx=2.4, vy=0.8)
        static = _track(2, "parked_car", 682.6, 57.5)          # 左视对同一辆车的静止确认
        self.assertEqual(len(list(_targets(self.site, self.msg, [moving], None))), 1)
        self.assertEqual(list(_targets(self.site, self.msg, [moving, static], None)), [])
        far = _track(3, "parked_car", 690.0, 59.0)              # 3 m 以外的另一辆静止车不遮蔽
        self.assertEqual(len(list(_targets(self.site, self.msg, [moving, far], None))), 1)

    def test_provisional_hint_shadowed_by_static_neighbor(self):
        class History:
            def hint(self, key):
                return (5.9, 0.7) if key == 1 else None

        candidate = _track(1, "parked_car", 681.0, 57.8)        # 后视新轨迹，尚未形成正式速度
        static = _track(2, "parked_car", 682.7, 58.2)
        self.assertEqual(len(list(_targets(self.site, self.msg, [candidate], History()))), 1)
        self.assertEqual(list(_targets(self.site, self.msg, [candidate, static], History())), [])


class VelocityGateTests(unittest.TestCase):
    def _run(self, subtype, steps):
        def reading(x):
            return _Reading("parked_car", 0.36, np.array([x, 5.0]), np.eye(2) * 0.35**2,
                            0.0, (0.0, 0.5), False, False, False, subtype)

        flt = _Filter(1, 0.0, reading(10.0))
        t = 0.0
        seen = None
        for k in range(1, steps + 1):
            t = round(k * 0.1, 2)
            flt.correct(t, reading(10.0 + 2.5 * t), flt.predict(t), 0.1)
            if seen is None and flt.velocity() != (0.0, 0.0):
                seen = (flt.hits, round(t - flt.first_seen, 2))
        return seen, flt.velocity()

    def test_model_vehicle_needs_longer_evidence_than_legacy(self):
        legacy_seen, legacy_v = self._run("", 12)
        vehicle_seen, vehicle_v = self._run("vehicle", 12)
        self.assertIsNotNone(legacy_seen)
        self.assertLess(legacy_seen[1], 0.8)
        self.assertIsNotNone(vehicle_seen)
        self.assertGreaterEqual(vehicle_seen[0], 6)
        self.assertGreaterEqual(vehicle_seen[1], 0.8)
        self.assertGreater(vehicle_v[0], 2.0)


class BoundedBrakeTests(unittest.TestCase):
    def test_dynamic_yield_brake_is_capped(self):
        car = SimpleNamespace(speed=2.9, gear=GearMode.DRIVE, brake=0.0)
        limits = DriveLimits(30.0, 5.0)
        plain = obstacle_stop(car, limits, 0.0)
        capped = obstacle_stop(car, limits, 0.0, max_decel_mps2=config.YIELD_MAX_DECEL_MPS2)
        expected = (config.YIELD_MAX_DECEL_MPS2 - 0.25) / _brake_gain(2.9)
        self.assertLess(capped.brake, plain.brake)
        self.assertAlmostEqual(capped.brake, expected, places=4)
        # 真实静态障碍（未指定上限）仍保持原紧急制动强度。
        self.assertGreater(plain.brake, 0.18)
        # 静止时不使用动态让行的限幅分支。
        stopped = SimpleNamespace(speed=0.02, gear=GearMode.DRIVE, brake=0.0)
        self.assertEqual(obstacle_stop(stopped, limits, 0.0, max_decel_mps2=4.0).brake, 0.02)


class RoadUserTests(unittest.TestCase):
    def test_front_view_adds_motorcycle_from_road_user_provider(self):
        class Detector:
            backend = "multiview"
            model_name = "fake"

            def predict_image(self, image):
                return []

            def road_users(self, image):
                return [VehicleBox(240, 300, 80, 90, 0.8, "motorcycle")]

        camera = _camera()
        camera["frame_shape"] = [480, 640, 3]
        pixels = np.zeros((480, 640, 3), np.uint8)
        gate = VehicleGate([])
        frame = _Frame(0.0, 0.0, (0.0, 0.0, 0.0), camera, pixels, True, (4.8, 2.0))
        _, visible, _, _, _, _ = _infer(Detector(), gate, frame)
        self.assertTrue(any(d.kind == "motorcycle" for d in visible))
        # 非前视不调用旧 YOLOX 补充，避免拖慢侧视节拍。
        side = _Frame(0.0, 0.0, (0.0, 0.0, 0.0), camera, pixels, False, None)
        _, visible_side, _, _, _, _ = _infer(Detector(), gate, side)
        self.assertFalse(any(d.kind == "motorcycle" for d in visible_side))


if __name__ == "__main__":
    unittest.main()
