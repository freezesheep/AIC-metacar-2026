"""四路多视角视觉后端、二维占用地图与净距代价规划的离线单元测试。"""

import math
import unittest

import numpy as np
from shapely import box

import config
from navigation.campus import Campus
from navigation.planner import Planner, _Grid
from navigation.vehicle_gate import VehicleGate
from navigation.world_map import FREE, PLATFORM, STATIC, VISUAL, WorldMap
from perception.camera import GroundProjection
from perception.multiview import barrier_radius, project_object
from perception.obstacle_vision import Detection
from tests.test_obstacle_vision import _camera
from tests.test_planning import synthetic


def _model():
    return GroundProjection.from_camera(_camera(), (480, 640, 3))


def _ground_box(model, forward, width_m, height_m, lateral=0.0):
    h, w = 480, 640
    fx, fy = model.fx * w, model.fy * h
    cx, cy = model.cx * w, model.cy * h
    depth = forward - model.x
    base = cy + fy * model.z / depth
    bw, bh = width_m * fx / depth, height_m * fy / depth
    u = cx + fx * (lateral + model.y) / depth
    return [round(u - bw / 2, 2), round(base - bh, 2), round(u + bw / 2, 2), round(base, 2)]


class ProjectionGateTests(unittest.TestCase):
    def test_barrier_gates_reject_facade_and_accept_close_barriers(self):
        model = _model()
        # 小区远景楼体立面：落地点在地平线附近（深度 > 22 m）或换算尺寸异常。
        for box_ in ([374, 224, 422, 246], [279, 224, 413, 253], [0, 224, 198, 266], [232, 160, 420, 251]):
            obj = {"label": "barrier", "subtype": "fence", "confidence": 0.7, "xyxy": box_, "polygon": []}
            self.assertIsNone(project_object(obj, model, (480, 640, 3), front=True, ego_size=(4.8, 2.0))[0])
        # 镜头前 8 m 的橙色挡板（水马）应通过并给出地面坐标。
        rect = _ground_box(model, 8.0, 1.5, 0.7, lateral=0.3)
        obj = {"label": "barrier", "subtype": "water_barrier", "confidence": 0.9, "xyxy": rect, "polygon": []}
        item, hood = project_object(obj, model, (480, 640, 3), front=True, ego_size=(4.8, 2.0))
        self.assertFalse(hood)
        self.assertEqual((item.kind, item.subtype), ("barrier", "water_barrier"))
        self.assertAlmostEqual(item.forward, 8.0, delta=0.3)
        self.assertAlmostEqual(item.right, 0.3, delta=0.2)
        self.assertEqual(item.radius, barrier_radius("water_barrier", 1.5))
        self.assertGreaterEqual(item.confidence, config.BARRIER_MIN_SCORE)

    def test_cone_and_vehicle_projection_with_mask_footprint(self):
        model = _model()
        cone = {"label": "cone", "subtype": "cone", "confidence": 0.7,
                "xyxy": _ground_box(model, 12.0, 0.35, 0.7, lateral=0.2), "polygon": []}
        item, hood = project_object(cone, model, (480, 640, 3), front=True, ego_size=(4.8, 2.0))
        self.assertEqual(item.kind, "cone")
        self.assertAlmostEqual(item.forward, 12.0, delta=0.6)
        self.assertFalse(hood)

        rect = _ground_box(model, 6.0, 1.9, 1.5, lateral=-0.5)
        car = {"label": "vehicle", "confidence": 0.9, "xyxy": rect, "polygon": []}
        item, hood = project_object(car, model, (480, 640, 3), front=True, ego_size=(4.8, 2.0))
        self.assertEqual(item.kind, "parked_car")
        self.assertEqual(item.subtype, "vehicle")
        self.assertFalse(hood)
        self.assertAlmostEqual(item.forward, 6.0, delta=0.3)
        self.assertAlmostEqual(item.right, -0.5, delta=0.15)
        depth = 6.0 - model.x
        box_width = (rect[2] - rect[0]) * depth / (model.fx * 640)
        self.assertAlmostEqual(item.half_edge[1] + item.radius, box_width / 2, delta=0.05)

        # 近距离贴画面左边缘：掩码最低几行只剩一个车轮，不能因此缩小车宽。
        cut = dict(car, xyxy=[0, 245, 301, 404],
                   polygon=[[5, 395], [82, 404], [300, 380], [300, 250], [10, 250]])
        item, _ = project_object(cut, model, (480, 640, 3), front=True, ego_size=(4.8, 2.0))
        self.assertEqual(item.kind, "parked_car")
        self.assertGreater(item.half_edge[1], 1.0)

        # 画面底部中央的扁平引擎盖框不计入车辆。
        hood_box = {"label": "vehicle", "confidence": 0.8, "xyxy": [250, 440, 400, 476], "polygon": []}
        self.assertEqual(project_object(hood_box, model, (480, 640, 3), front=True, ego_size=(4.8, 2.0)),
                         (None, True))

    def test_vehicle_gates_reject_crop_top_facade_and_thin_strip(self):
        model = _model()
        # 左侧楼体暗色玻璃立面：框顶贴到网络输入裁剪上沿 y=160。
        facade = {"label": "vehicle", "confidence": 0.87, "xyxy": [0, 160, 299, 373], "polygon": []}
        self.assertIsNone(project_object(facade, model, (480, 640, 3), front=True, ego_size=(4.8, 2.0))[0])
        # 门口台阶/地面细条（约 0.14 m 高）不具备车辆尺寸。
        strip = {"label": "vehicle", "confidence": 0.84, "xyxy": [330, 234, 640, 469], "polygon": []}
        # 该框实际高度足够，但若仅 7 像素高则必须被剔除。
        thin = {"label": "vehicle", "confidence": 0.84, "xyxy": [330, 455, 640, 462], "polygon": []}
        self.assertIsNone(project_object(thin, model, (480, 640, 3), front=True, ego_size=(4.8, 2.0))[0])
        self.assertEqual(project_object(strip, model, (480, 640, 3), front=True, ego_size=(4.8, 2.0))[0].kind,
                         "parked_car")

    def test_model_barrier_attached_to_building_is_rejected(self):
        building = {"name": "楼", "pos_x": 0.0, "pos_y": 0.0, "ori_z": 0.0, "length": 20.0, "width": 10.0}
        gate = VehicleGate([building])
        camera = _camera()
        camera["frame_shape"] = [480, 640, 3]
        pose = (0.0, -15.0, math.pi / 2)  # 朝向 +Y，楼体南墙在 y=-5
        cases = (
            ("barrier", "fence", 11.0, 0.0, 0),      # y=-4：在楼内，射线被楼体遮挡 → 剔除
            ("barrier", "fence", 9.0, 0.0, 0),       # y=-6：距墙 1.0 m < 2.2 m → 贴墙附着物剔除
            ("barrier", "warning_board", 9.3, 0.0, 0),  # y=-5.7：距墙 0.7 m → 剔除
            ("barrier", "fence", 6.0, 0.0, 1),        # y=-9：距墙 4 m → 保留
            ("cone", "cone", 6.0, 0.0, 1),            # 锥桶不受贴墙规则影响
            ("barrier", "", 6.0, 0.0, 1),             # 旧颜色检测 subtype 为空 → 不受影响
        )
        for kind, subtype, forward, right, expected in cases:
            det = Detection(kind, forward, right, 0.8, 0.2, 0.8, (0, 0, 10, 10), subtype=subtype)
            visible, rejected = gate.filter(pose, camera, [det], roadblocks=True)
            with self.subTest(kind=kind, subtype=subtype, forward=forward):
                self.assertEqual(len(visible), expected)
                self.assertEqual(rejected, 1 - expected)
        # 分割模型车辆（subtype="vehicle"）贴着楼体立面时剔除；旧 YOLOX 车辆（subtype 为空）不受影响。
        model_car = Detection("parked_car", 8.0, 0.0, 0.36, 0.2, 0.8, (0, 0, 10, 10), (0.0, 0.5), subtype="vehicle")
        legacy_car = Detection("parked_car", 8.0, 0.0, 0.36, 0.2, 0.8, (0, 0, 10, 10), (0.0, 0.5))
        far_car = Detection("parked_car", 4.0, 0.0, 0.36, 0.2, 0.8, (0, 0, 10, 10), (0.0, 0.5), subtype="vehicle")
        self.assertEqual(gate.filter(pose, camera, [model_car])[0], [])      # y=-7：距墙 2.0 m < 2.2 m
        self.assertEqual(len(gate.filter(pose, camera, [legacy_car])[0]), 1)
        self.assertEqual(len(gate.filter(pose, camera, [far_car])[0]), 1)    # y=-11：距墙 6 m


class WorldMapTests(unittest.TestCase):
    def test_layers_clearance_and_penalty(self):
        campus = synthetic()
        point = campus.geometry.representative_point()
        pose = (point.x, point.y, 0.0)
        base = WorldMap(campus, pose)
        self.assertEqual(base.grid.shape, (base.size, base.size))
        cells = base.summary()["cells"]
        self.assertGreater(cells["free"], 0)
        self.assertGreater(cells["static"], 0)
        self.assertEqual(cells["visual"], 0)
        # 在自由格上放置一个视觉障碍，该格变为 VISUAL 且邻近净距下降。
        free = np.argwhere(base.grid == FREE)
        j, i = free[len(free) // 2]
        x = base.origin[0] + (i + 0.5) * base.resolution
        y = base.origin[1] + (j + 0.5) * base.resolution
        visual = box(x - 0.5, y - 0.5, x + 0.5, y + 0.5)
        platform = box(x + 6.0, y - 0.4, x + 7.0, y + 0.4)
        before = float(base.clearance_at([(x + 6.5, y + 0.5)])[0])
        mapped = WorldMap(campus, pose, visual=[visual], platform=[platform])
        self.assertEqual(mapped.grid[j, i], VISUAL)
        self.assertIn(PLATFORM, set(mapped.grid.ravel().tolist()))
        self.assertIn(STATIC, set(mapped.grid.ravel().tolist()))
        self.assertLess(float(mapped.clearance_at([(x + 1.0, y)])[0]), float(base.clearance_at([(x + 1.0, y)])[0]))
        self.assertLessEqual(float(mapped.penalty.min()), float(mapped.penalty.max()))
        self.assertTrue(0.0 <= float(mapped.penalty.min()) <= float(mapped.penalty.max()) <= 1.0)
        self.assertGreaterEqual(before, 0.0)
        self.assertTrue(mapped.render(pose).shape == (mapped.size, mapped.size, 3))


class RearViewStreamTests(unittest.TestCase):
    def test_rear_view_enters_multiview_stream_and_confirms(self):
        import time
        from concurrent.futures import ThreadPoolExecutor

        from perception.multiview import MultiViewStream

        class FakeDetector:
            backend = "multiview"
            model_name = "fake"
            calls = 0

            def predict_image(self, image):
                FakeDetector.calls += 1
                return [{"label": "vehicle", "confidence": 0.9, "xyxy": [240, 300, 400, 360], "polygon": []}]

        camera = _camera()
        camera["id"] = "3"
        camera["frame_shape"] = [480, 640, 3]
        image = np.zeros((480, 640, 3), np.uint8)
        with ThreadPoolExecutor(max_workers=2) as pool:
            stream = MultiViewStream(FakeDetector(), pool, [])
            tracks = []
            for t in (0.0, 0.2, 0.4):
                before = stream.processed
                stream.offer(2, t, (0.0, 0.0, 0.0), camera, image)
                deadline = time.perf_counter() + 1.0
                while time.perf_counter() < deadline and stream.processed == before:
                    tracks = stream.poll(t, (0.0, 0.0, 0.0))
                    time.sleep(0.002)
                tracks = stream.poll(t, (0.0, 0.0, 0.0))
            cars = [tr for tr in tracks if tr.kind == "parked_car"]
            self.assertTrue(cars)
            self.assertTrue(cars[0].confirmed)
            self.assertEqual(stream.track_views[cars[0].id], 2)
            self.assertEqual(cars[0].subtype, "vehicle")
            stream.close()


class ClearancePlanningTests(unittest.TestCase):
    def test_grid_penalty_and_weighted_route(self):
        campus = synthetic()
        grid = _Grid(campus.geometry, campus.radius, clearance_weight=config.PLANNER_CLEARANCE_WEIGHT)
        self.assertIsNotNone(grid.penalty)
        self.assertTrue(0.0 <= float(grid.penalty.min()) <= float(grid.penalty.max()) <= 1.0)
        self.assertIsNone(_Grid(campus.geometry, campus.radius, clearance_weight=0.0).penalty)
        car = {"type": 1, "id": 50, "pos_x": 48, "pos_y": 61.5, "length": 5, "width": 2.2, "ori_z": 25}
        with_car = synthetic(obstacles=[car])
        path = Planner(with_car, hypothesis=True, clearance_weight=config.PLANNER_CLEARANCE_WEIGHT).route((98, 61.5))
        self.assertGreater(path.clearance, config.BODY_MARGIN_M)
        self.assertAlmostEqual(path.points[-1, 0], 98.0, delta=0.01)
        self.assertAlmostEqual(path.points[-1, 1], 61.5, delta=0.01)


if __name__ == "__main__":
    unittest.main()
