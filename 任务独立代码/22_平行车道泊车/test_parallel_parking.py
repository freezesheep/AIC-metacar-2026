"""平行车道泊车：车位识别、S 形路径、闭环与平台接入测试。"""

import math
import unittest
from types import SimpleNamespace

from parallel_parking.controller import (
    ParallelParkingController,
    ParallelParkingSettings,
    VehicleState,
)
from parallel_parking.demo import (
    EGO_LENGTH_M,
    EGO_WIDTH_M,
    LANE_START_X_M,
    SLOT_CENTER_Y_M,
    _scene,
    _simulate,
)
from parallel_parking.geometry import (
    PolylinePath,
    obb_overlap,
    point_in_obb,
)
from parallel_parking.metacar_runner import (
    _best_road_lane,
    _build_lane_path,
    _select_target,
)
from parallel_parking.slots import (
    ObservedObject,
    orient_slots,
    select_target_slot,
    slot_objects,
    synthetic_slot,
)


def _demo_slots():
    lane, target, parked = _scene()
    return lane, target, parked


def _scene_objects():
    slots = [
        ObservedObject(
            id=index + 1, x=x, y=SLOT_CENTER_Y_M, yaw_rad=0.0,
            vx_mps=0.0, vy_mps=0.0,
            length_m=6.5, width_m=2.6, kind="slot",
        )
        for index, x in enumerate((-6.5, 0.0, 6.5))
    ]
    parked = [
        ObservedObject(
            id=100 + index, x=x, y=SLOT_CENTER_Y_M, yaw_rad=0.0,
            vx_mps=0.0, vy_mps=0.0,
            length_m=EGO_LENGTH_M, width_m=EGO_WIDTH_M, kind="vehicle",
        )
        for index, x in enumerate((-6.5, 6.5))
    ]
    return slots, parked


class SettingsTest(unittest.TestCase):
    def test_defaults_are_valid(self) -> None:
        settings = ParallelParkingSettings()
        self.assertGreater(settings.park_speed_mps, 0.0)

    def test_time_limit(self) -> None:
        ParallelParkingSettings(time_limit_s=200.0)
        with self.assertRaises(ValueError):
            ParallelParkingSettings(time_limit_s=201.0)

    def test_hold_time(self) -> None:
        with self.assertRaises(ValueError):
            ParallelParkingSettings(hold_time_s=4.9)

    def test_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            ParallelParkingSettings(park_speed_kmh=20.0)
        with self.assertRaises(ValueError):
            ParallelParkingSettings(arc_radius_m=1.0)
        with self.assertRaises(ValueError):
            ParallelParkingSettings(dock_align_gain=0.5)


class GeometryTest(unittest.TestCase):
    def test_projection(self) -> None:
        path = PolylinePath([(0.0, 0.0), (10.0, 0.0)])
        projection = path.project(3.0, 1.0)
        self.assertAlmostEqual(projection.station_m, 3.0, places=6)
        self.assertAlmostEqual(projection.lateral_m, 1.0, places=6)

    def test_obb(self) -> None:
        self.assertTrue(obb_overlap(0.0, 0.0, 0.0, 4.6, 1.8,
                                    0.0, 1.0, 0.0, 4.6, 1.8))
        self.assertFalse(obb_overlap(0.0, 0.0, 0.0, 4.6, 1.8,
                                     0.0, 3.0, 0.0, 4.6, 1.8))


class SlotTest(unittest.TestCase):
    def test_orient_parallel_slot(self) -> None:
        lane, _, _ = _demo_slots()
        slots, parked, = _scene_objects()
        objects = parked + slots
        oriented = orient_slots(slot_objects(objects), objects, lane)
        self.assertEqual(len(oriented), 3)
        by_id = {slot.slot.id: slot for slot in oriented}
        self.assertFalse(by_id[2].occupied)
        self.assertTrue(by_id[1].occupied)
        self.assertTrue(by_id[3].occupied)
        self.assertAlmostEqual(by_id[2].lateral_m, SLOT_CENTER_Y_M, places=6)
        self.assertAlmostEqual(by_id[2].long_m, 6.5, places=6)
        self.assertAlmostEqual(by_id[2].short_m, 2.6, places=6)
        self.assertAlmostEqual(by_id[2].along[0], 1.0, places=6)
        self.assertAlmostEqual(by_id[2].inward[1], 1.0, places=6)

    def test_select_target(self) -> None:
        lane, target, _ = _demo_slots()
        slots, parked, = _scene_objects()
        objects = parked + slots
        oriented = orient_slots(slot_objects(objects), objects, lane)
        chosen = select_target_slot(
            oriented, (0.0, SLOT_CENTER_Y_M), (LANE_START_X_M, 0.0), 0.0
        )
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.slot.id, 2)

    def test_synthetic_slot(self) -> None:
        lane, _, _ = _demo_slots()
        slot = synthetic_slot((0.0, SLOT_CENTER_Y_M), lane)
        self.assertIsNotNone(slot)
        self.assertAlmostEqual(slot.lateral_m, SLOT_CENTER_Y_M, places=6)


class PlanTest(unittest.TestCase):
    def _controller(self, settings=None):
        lane, target, parked = _demo_slots()
        return ParallelParkingController(
            lane, target, settings or ParallelParkingSettings(),
            objects=tuple(parked),
        )

    def test_s_path_endpoints_and_tangents(self) -> None:
        settings = ParallelParkingSettings()
        controller = self._controller(settings)
        points = controller._maneuver_points(
            controller.radius, controller.turn_rad, settings
        )
        path = PolylinePath(points)
        start_x, start_y, start_heading = path.point_at(0.0)
        end_x, end_y, end_heading = path.point_at(path.length_m)
        self.assertAlmostEqual(
            start_x, controller.plan.start_point[0], places=3
        )
        self.assertAlmostEqual(
            start_y, controller.plan.start_point[1], places=3
        )
        # S 形倒车：起点行进方向 = -u（朝西），终点仍为 -u
        self.assertAlmostEqual(abs(math.remainder(start_heading - math.pi,
                                                  math.tau)), 0.0, delta=0.03)
        self.assertAlmostEqual(abs(math.remainder(end_heading - math.pi,
                                                  math.tau)), 0.0, delta=0.03)
        # 终点按纵向/横向余量停得略靠后、略靠车道一侧
        self.assertAlmostEqual(
            end_x, -settings.longitudinal_margin_m, places=2
        )
        self.assertAlmostEqual(
            end_y, SLOT_CENTER_Y_M - controller.lat_margin, places=2
        )
        # 圆弧几何：两段弧的横向位移应等于 h
        self.assertAlmostEqual(
            controller.shift, controller.h, places=6
        )

    def test_planned_path_is_collision_free(self) -> None:
        settings = ParallelParkingSettings()
        lane, target, parked = _demo_slots()
        controller = ParallelParkingController(
            lane, target, settings, objects=tuple(parked)
        )
        points = controller._maneuver_points(
            controller.radius, controller.turn_rad, settings
        )
        path = PolylinePath(points)
        station = 0.0
        while station <= path.length_m:
            x, y, tangent = path.point_at(station)
            yaw = tangent + math.pi
            for car in parked:
                self.assertFalse(obb_overlap(
                    x, y, yaw, EGO_LENGTH_M, EGO_WIDTH_M,
                    car.x, car.y, car.yaw_rad,
                    car.length_m, car.width_m,
                ))
            station += 0.1

    def test_final_nose_is_lane_direction(self) -> None:
        controller = self._controller()
        self.assertAlmostEqual(controller.final_nose_rad, 0.0, places=6)


class ClosedLoopTest(unittest.TestCase):
    def test_parallel_parking_demo_passes(self) -> None:
        result = _simulate(ParallelParkingSettings())
        self.assertIsNotNone(result)
        self.assertIsNotNone(result["finish_s"])
        self.assertLessEqual(result["final_distance_m"], 0.7)
        self.assertLessEqual(abs(result["final_heading_error_deg"]), 8.0)
        self.assertTrue(result["inside_slot"])
        self.assertFalse(result["collision"])
        self.assertLessEqual(result["peak_accel_mps2"], 5.0)
        self.assertIn("maneuver", result["stages"])
        self.assertIn("align", result["stages"])
        self.assertLessEqual(abs(result["controller"].steering), 0.03)


class RunnerTest(unittest.TestCase):
    def test_route_entering_slot_uses_straight_line(self) -> None:
        route = [
            SimpleNamespace(x=LANE_START_X_M, y=0.0),
            SimpleNamespace(x=0.0, y=0.0),
            SimpleNamespace(x=0.0, y=SLOT_CENTER_Y_M),
        ]
        static = SimpleNamespace(route=route, roads=[])
        path, source = _build_lane_path(
            static, (LANE_START_X_M, 0.0), 0.0,
            (0.0, SLOT_CENTER_Y_M), 6.0, 1.2,
        )
        self.assertEqual(source, "起点航向直线（忽略路线入库段）")
        self.assertAlmostEqual(path.project(0.0, SLOT_CENTER_Y_M).distance_m,
                               SLOT_CENTER_Y_M, places=2)

    def test_best_road_lane(self) -> None:
        lane = SimpleNamespace(path_points=[
            SimpleNamespace(x=-40.0, y=-0.5),
            SimpleNamespace(x=40.0, y=-0.5),
        ])
        road = SimpleNamespace(lanes=[lane])
        static = SimpleNamespace(route=[], roads=[road])
        path = _best_road_lane(
            static, (LANE_START_X_M, 0.0), 0.0,
            (0.0, SLOT_CENTER_Y_M), 1.2, 6.0,
        )
        self.assertIsNotNone(path)

    def test_select_target_uses_end_point(self) -> None:
        lane, _, _ = _demo_slots()
        slots, parked, = _scene_objects()
        target, source = _select_target(
            ParallelParkingSettings(), tuple(parked + slots), lane,
            (0.0, SLOT_CENTER_Y_M), (LANE_START_X_M, 0.0),
        )
        self.assertEqual(source, "车位障碍物")
        self.assertEqual(target.slot.id, 2)


if __name__ == "__main__":
    unittest.main()
