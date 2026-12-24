"""垂直车道泊车：车位识别、几何、状态机与离线闭环测试。"""

import math
import unittest
from types import SimpleNamespace

from perpendicular_parking.controller import (
    ParkingController,
    ParkingSettings,
    VehicleState,
)
from perpendicular_parking.demo import (
    EGO_LENGTH_M,
    EGO_WIDTH_M,
    LANE_START_X_M,
    MAX_WHEEL_ANGLE_RAD,
    SLOT_CENTER_Y_M,
    STEP_S,
    WHEELBASE_M,
    _integrate,
    _scene,
    _simulate,
)
from perpendicular_parking.geometry import (
    PolylinePath,
    obb_overlap,
    point_in_obb,
)
from perpendicular_parking.metacar_runner import (
    _best_road_lane,
    _build_lane_path,
    _objects,
    _select_target,
)
from perpendicular_parking.slots import (
    ObservedObject,
    orient_slots,
    select_target_slot,
    slot_objects,
    synthetic_slot,
)


def _demo_slots():
    lane, target, parked = _scene()
    return lane, target, parked


def _objects_for(lane, end_point=(0.0, SLOT_CENTER_Y_M)):
    slots = [
        ObservedObject(
            id=index + 1, x=x, y=SLOT_CENTER_Y_M, yaw_rad=math.pi / 2.0,
            vx_mps=0.0, vy_mps=0.0,
            length_m=5.3, width_m=2.7, kind="slot",
        )
        for index, x in enumerate((-3.0, 0.0, 3.0))
    ]
    parked = [
        ObservedObject(
            id=100 + index, x=x, y=SLOT_CENTER_Y_M, yaw_rad=math.pi / 2.0,
            vx_mps=0.0, vy_mps=0.0,
            length_m=EGO_LENGTH_M, width_m=EGO_WIDTH_M, kind="vehicle",
        )
        for index, x in enumerate((-3.0, 3.0))
    ]
    return slots, parked, end_point


class SettingsTest(unittest.TestCase):
    def test_default_is_valid(self) -> None:
        settings = ParkingSettings()
        self.assertGreater(settings.park_speed_mps, 0.0)
        self.assertLess(settings.park_speed_mps, settings.cruise_speed_mps)

    def test_time_limit_is_at_most_200(self) -> None:
        ParkingSettings(time_limit_s=200.0)
        with self.assertRaises(ValueError):
            ParkingSettings(time_limit_s=200.5)

    def test_hold_time_is_at_least_5(self) -> None:
        ParkingSettings(hold_time_s=5.0)
        with self.assertRaises(ValueError):
            ParkingSettings(hold_time_s=4.9)

    def test_invalid_parameters_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ParkingSettings(entry_mode="sideways")
        with self.assertRaises(ValueError):
            ParkingSettings(park_speed_kmh=20.0)
        with self.assertRaises(ValueError):
            ParkingSettings(cruise_speed_kmh=60.0)
        with self.assertRaises(ValueError):
            ParkingSettings(hold_brake=0.1)


class GeometryTest(unittest.TestCase):
    def test_projection(self) -> None:
        path = PolylinePath([(0.0, 0.0), (10.0, 0.0)])
        projection = path.project(3.0, 1.0)
        self.assertAlmostEqual(projection.station_m, 3.0, places=6)
        self.assertAlmostEqual(projection.lateral_m, 1.0, places=6)

    def test_extend_straight(self) -> None:
        path = PolylinePath([(0.0, 0.0), (10.0, 0.0)])
        extended = path.extend_straight(5.0)
        self.assertAlmostEqual(extended.length_m, 15.0, places=6)
        self.assertAlmostEqual(extended.points[-1][0], 15.0, places=6)

    def test_obb_overlap(self) -> None:
        self.assertTrue(obb_overlap(
            0.0, 0.0, 0.0, 4.6, 1.8, 0.0, 1.0, 0.0, 4.6, 1.8,
        ))
        self.assertFalse(obb_overlap(
            0.0, 0.0, 0.0, 4.6, 1.8, 0.0, 3.0, 0.0, 4.6, 1.8,
        ))
        # 垂直车身与水平车身交叉仍应判定重叠。
        self.assertTrue(obb_overlap(
            0.0, 0.0, 0.0, 4.6, 1.8, 0.0, 0.0, math.pi / 2.0, 4.6, 1.8,
        ))

    def test_point_in_obb(self) -> None:
        axis = ((0.0, 1.0), (1.0, 0.0))
        self.assertTrue(point_in_obb(0.3, 2.0, 0.0, 0.0, axis, (2.0, 1.0)))
        self.assertFalse(point_in_obb(0.3, 2.5, 0.0, 0.0, axis, (2.0, 1.0)))


class SlotTest(unittest.TestCase):
    def test_orient_and_occupancy(self) -> None:
        lane, _, _ = _demo_slots()
        slots, parked, _ = _objects_for(lane)
        oriented = orient_slots(slot_objects(slots + parked), slots + parked, lane)
        self.assertEqual(len(oriented), 3)
        by_id = {slot.slot.id: slot for slot in oriented}
        self.assertFalse(by_id[2].occupied)
        self.assertTrue(by_id[1].occupied)
        self.assertTrue(by_id[3].occupied)
        self.assertAlmostEqual(by_id[2].lateral_m, SLOT_CENTER_Y_M, places=6)
        self.assertAlmostEqual(by_id[2].depth_m, 5.3, places=6)
        self.assertAlmostEqual(by_id[2].cross_m, 2.7, places=6)
        self.assertAlmostEqual(by_id[2].inward[1], 1.0, places=6)

    def test_select_empty_slot(self) -> None:
        lane, target, _ = _demo_slots()
        slots, parked, end_point = _objects_for(lane)
        oriented = orient_slots(slot_objects(slots + parked), slots + parked, lane)
        chosen = select_target_slot(
            oriented, end_point, (LANE_START_X_M, 0.0), ego_station_m=0.0
        )
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.slot.id, 2)
        self.assertEqual(chosen.slot.id, target.slot.id)

    def test_no_empty_slot_returns_none(self) -> None:
        lane, _, _ = _demo_slots()
        slots, parked, end_point = _objects_for(lane)
        extra = ObservedObject(
            id=200, x=0.0, y=SLOT_CENTER_Y_M, yaw_rad=math.pi / 2.0,
            vx_mps=0.0, vy_mps=0.0,
            length_m=EGO_LENGTH_M, width_m=EGO_WIDTH_M, kind="vehicle",
        )
        all_objects = slots + parked + [extra]
        oriented = orient_slots(
            slot_objects(all_objects), all_objects, lane
        )
        self.assertIsNone(select_target_slot(oriented, end_point, (0.0, 0.0)))

    def test_synthetic_slot_from_end_point(self) -> None:
        lane, _, _ = _demo_slots()
        slot = synthetic_slot((0.0, SLOT_CENTER_Y_M), lane)
        self.assertIsNotNone(slot)
        self.assertAlmostEqual(slot.lateral_m, SLOT_CENTER_Y_M, places=6)
        self.assertIsNone(synthetic_slot((0.0, 0.0), lane))


class PlanTest(unittest.TestCase):
    def _controller(self, settings=None, end_point=(0.0, SLOT_CENTER_Y_M)):
        lane, target, _ = _demo_slots()
        return ParkingController(lane, target, settings or ParkingSettings())

    def test_reverse_plan_geometry(self) -> None:
        controller = self._controller()
        self.assertFalse(controller.route_guided)
        self.assertEqual(controller.entry, "reverse")
        self.assertAlmostEqual(controller.final_nose_rad, -math.pi / 2.0)
        self.assertAlmostEqual(controller.stage_station_m, 34.9, places=6)
        self.assertAlmostEqual(controller.stage_point[0], 4.9, places=6)

        error = controller._build_maneuver_path(
            VehicleState(4.9, 0.0, 0.0, 0.0)
        )
        self.assertIsNone(error)
        path = controller.maneuver_path
        self.assertIsNotNone(path)
        self.assertAlmostEqual(path.length_m, 0.5 + 0.5 * math.pi * 4.4,
                               places=2)
        end_x, end_y, end_heading = path.point_at(path.length_m)
        self.assertAlmostEqual(end_x, 0.0, places=3)
        self.assertAlmostEqual(end_y, SLOT_CENTER_Y_M, places=3)
        # 折线末段的弦方向与理想切向相差约 1°，由离散化造成。
        self.assertAlmostEqual(end_heading, math.pi / 2.0, delta=0.03)
        start_x, start_y, start_heading = path.point_at(0.0)
        self.assertAlmostEqual(start_x, 4.9, places=3)
        self.assertAlmostEqual(start_y, 0.0, places=3)
        self.assertAlmostEqual(start_heading, math.pi, places=3)

    def test_forward_plan_geometry(self) -> None:
        controller = self._controller(ParkingSettings(entry_mode="forward"))
        self.assertAlmostEqual(controller.final_nose_rad, math.pi / 2.0)
        self.assertAlmostEqual(controller.stage_station_m, 25.1, places=6)
        self.assertAlmostEqual(controller.stage_point[0], -4.9, places=6)

        error = controller._build_maneuver_path(
            VehicleState(-4.9, 0.0, 0.0, 0.0)
        )
        self.assertIsNone(error)
        path = controller.maneuver_path
        end_x, end_y, end_heading = path.point_at(path.length_m)
        self.assertAlmostEqual(end_x, 0.0, places=3)
        self.assertAlmostEqual(end_y, SLOT_CENTER_Y_M, places=3)
        self.assertAlmostEqual(end_heading, math.pi / 2.0, delta=0.03)

    def test_route_guided_detection(self) -> None:
        _, target, _ = _demo_slots()
        path = PolylinePath(
            [(LANE_START_X_M, 0.0), (0.0, 0.0), (0.0, SLOT_CENTER_Y_M)],
            "入库路线",
        )
        controller = ParkingController(path, target, ParkingSettings())
        self.assertTrue(controller.route_guided)
        self.assertEqual(controller.phase, "route")
        self.assertAlmostEqual(controller.stage_station_m, path.length_m)

    def test_slot_on_route_uses_route_guided(self) -> None:
        slot_obj = ObservedObject(
            id=2, x=0.0, y=SLOT_CENTER_Y_M, yaw_rad=math.pi / 2.0,
            vx_mps=0.0, vy_mps=0.0,
            length_m=5.3, width_m=2.7, kind="slot",
        )
        route = PolylinePath(
            [(LANE_START_X_M, 0.0), (0.0, 0.0), (0.0, SLOT_CENTER_Y_M),
             (0.0, 10.0)],
            "穿过车位的路线",
        )
        oriented = orient_slots(
            slot_objects([slot_obj]), [slot_obj], route
        )
        self.assertEqual(len(oriented), 1)
        self.assertTrue(oriented[0].on_path)
        self.assertLess(oriented[0].lateral_m, 0.5)
        controller = ParkingController(route, oriented[0], ParkingSettings())
        self.assertTrue(controller.route_guided)
        self.assertEqual(controller.phase, "route")
        expected = route.project(0.0, SLOT_CENTER_Y_M).station_m
        self.assertAlmostEqual(controller.stage_station_m, expected, places=3)
        self.assertAlmostEqual(controller.final_nose_rad, math.pi / 2.0,
                               delta=0.05)

    def test_short_start_beyond_stage_still_builds(self) -> None:
        controller = self._controller()
        error = controller._build_maneuver_path(
            VehicleState(6.0, 0.0, 0.0, 0.0)
        )
        self.assertIsNone(error)
        start = controller.maneuver_path.point_at(0.0)
        self.assertAlmostEqual(start[0], 6.0, places=3)

    def test_time_limit_triggers_timeout(self) -> None:
        controller = self._controller(ParkingSettings(time_limit_s=0.1))
        command = controller.update(VehicleState(-30.0, 0.0, 0.0, 0.0),
                                    0.2, 0.05)
        self.assertTrue(command.timeout)
        self.assertEqual(command.stage, "timeout")


class ClosedLoopTest(unittest.TestCase):
    def test_reverse_parking_demo_passes(self) -> None:
        result = _simulate(ParkingSettings())
        self.assertIsNotNone(result)
        self.assertIsNotNone(result["finish_s"])
        self.assertLessEqual(result["final_distance_m"], 0.5)
        self.assertLessEqual(abs(result["final_heading_error_deg"]), 15.0)
        self.assertTrue(result["inside_slot"])
        self.assertFalse(result["collision"])
        self.assertLessEqual(result["peak_accel_mps2"], 5.0)
        self.assertLess(result["finish_s"], 200.0)
        self.assertIn("dock", result["stages"])
        self.assertIn("straighten", result["stages"])
        self.assertLessEqual(abs(result["controller"].steering), 0.03)

    def test_forward_parking_demo_passes(self) -> None:
        result = _simulate(ParkingSettings(entry_mode="forward"))
        self.assertIsNotNone(result)
        self.assertIsNotNone(result["finish_s"])
        self.assertLessEqual(result["final_distance_m"], 0.5)
        self.assertLessEqual(abs(result["final_heading_error_deg"]), 15.0)
        self.assertTrue(result["inside_slot"])
        self.assertFalse(result["collision"])

    def test_right_side_slot_passes(self) -> None:
        result = _simulate(ParkingSettings(), side=-1.0)
        self.assertIsNotNone(result)
        self.assertIsNotNone(result["finish_s"])
        self.assertLessEqual(result["final_distance_m"], 0.5)
        self.assertTrue(result["inside_slot"])
        self.assertFalse(result["collision"])

    def test_start_beyond_stage(self) -> None:
        result = _simulate(ParkingSettings(), start=(6.0, 0.0))
        self.assertIsNotNone(result)
        self.assertIsNotNone(result["finish_s"])
        self.assertLessEqual(result["final_distance_m"], 0.6)
        self.assertFalse(result["collision"])

    def test_route_guided_stops_at_slot_center_when_route_continues(self) -> None:
        slot_obj = ObservedObject(
            id=2, x=0.0, y=SLOT_CENTER_Y_M, yaw_rad=math.pi / 2.0,
            vx_mps=0.0, vy_mps=0.0,
            length_m=5.3, width_m=2.7, kind="slot",
        )
        points = [(LANE_START_X_M, 0.0), (-4.4, 0.0)]
        for index in range(1, 61):
            angle = -math.pi / 2.0 + 0.5 * math.pi * index / 60
            points.append((
                -4.4 + 4.4 * math.cos(angle),
                SLOT_CENTER_Y_M + 4.4 * math.sin(angle),
            ))
        points.append((0.0, 10.0))
        route = PolylinePath(points, "穿过车位并继续的路线")
        oriented = orient_slots(slot_objects([slot_obj]), [slot_obj], route)
        controller = ParkingController(route, oriented[0], ParkingSettings())
        self.assertTrue(controller.route_guided)
        x, y, yaw, v = LANE_START_X_M, 0.0, 0.0, 0.0
        command = None
        for tick in range(int(200.0 / STEP_S)):
            elapsed = tick * STEP_S
            command = controller.update(
                VehicleState(x, y, yaw, v, EGO_LENGTH_M, EGO_WIDTH_M),
                elapsed, STEP_S,
            )
            if command.done:
                break
            v = _integrate(v, command, STEP_S)
            front_angle = -MAX_WHEEL_ANGLE_RAD * command.steering
            yaw += v * math.tan(front_angle) / WHEELBASE_M * STEP_S
            x += v * math.cos(yaw) * STEP_S
            y += v * math.sin(yaw) * STEP_S
        self.assertIsNotNone(command)
        self.assertTrue(command.done)
        self.assertAlmostEqual(x, 0.0, delta=0.4)
        self.assertAlmostEqual(y, SLOT_CENTER_Y_M, delta=0.4)

    def test_route_guided_closed_loop(self) -> None:
        _, target, _ = _demo_slots()
        points = [(LANE_START_X_M, 0.0), (-4.4, 0.0)]
        center_x, radius = -4.4, 4.4
        for index in range(1, 61):
            angle = -math.pi / 2.0 + 0.5 * math.pi * index / 60
            points.append((
                center_x + radius * math.cos(angle),
                SLOT_CENTER_Y_M + radius * math.sin(angle),
            ))
        path = PolylinePath(points, "入库路线")
        controller = ParkingController(path, target, ParkingSettings())
        self.assertTrue(controller.route_guided)
        x, y, yaw, v = LANE_START_X_M, 0.0, 0.0, 0.0
        command = None
        for tick in range(int(200.0 / STEP_S)):
            elapsed = tick * STEP_S
            command = controller.update(
                VehicleState(x, y, yaw, v, EGO_LENGTH_M, EGO_WIDTH_M),
                elapsed, STEP_S,
            )
            if command.done:
                break
            v = _integrate(v, command, STEP_S)
            front_angle = -MAX_WHEEL_ANGLE_RAD * command.steering
            yaw += v * math.tan(front_angle) / WHEELBASE_M * STEP_S
            x += v * math.cos(yaw) * STEP_S
            y += v * math.sin(yaw) * STEP_S
        self.assertIsNotNone(command)
        self.assertTrue(command.done)
        self.assertAlmostEqual(x, 0.0, delta=0.4)
        self.assertAlmostEqual(y, SLOT_CENTER_Y_M, delta=0.4)


try:
    from metacar.models import ObstacleType
except ImportError:  # 无 SDK 的环境跳过解析测试
    ObstacleType = None


@unittest.skipUnless(ObstacleType is not None, "未安装 metacar SDK")
class ObjectParsingTest(unittest.TestCase):
    @staticmethod
    def _obstacle(obstacle_id, kind, x, y, ori_z=0.0):
        return SimpleNamespace(
            id=obstacle_id, type=kind, pos_x=x, pos_y=y, pos_z=0.0,
            vel_x=0.0, vel_y=0.0, vel_z=0.0, ori_z=ori_z,
            length=4.6, width=1.8,
        )

    def test_parses_slot_vehicle_and_ego(self) -> None:
        message = SimpleNamespace(obstacles=[
            self._obstacle(1, ObstacleType.CAR, -30.0, 0.0),
            self._obstacle(2, ObstacleType.PARKING_SLOT, 0.0, 4.4),
            self._obstacle(3, ObstacleType.CAR, 3.0, 4.4),
        ])
        objects = _objects(message, ego_id=1)
        kinds = {obj.id: obj.kind for obj in objects}
        self.assertEqual(kinds, {2: "slot", 3: "vehicle"})

    def test_accepts_numeric_obstacle_types(self) -> None:
        message = SimpleNamespace(obstacles=[
            self._obstacle(7, 30, 0.0, 4.4),
            self._obstacle(8, 6, 3.0, 4.4),
            self._obstacle(9, 0, 9.0, 9.0),
        ])
        objects = _objects(message, ego_id=-1)
        kinds = {obj.id: obj.kind for obj in objects}
        self.assertEqual(kinds, {7: "slot", 8: "vehicle"})


class PlatformSceneTest(unittest.TestCase):
    """按平台实跑数据复算：路线斜插进车位时应改为车道直线 + 倒车入库。"""

    LANE_X = -2.16
    SLOT = (-7.80, -0.12)

    def _scene(self):
        slot = ObservedObject(
            id=-1, x=self.SLOT[0], y=self.SLOT[1], yaw_rad=0.0,
            vx_mps=0.0, vy_mps=0.0, length_m=5.5, width_m=2.5, kind="slot",
        )
        cars = [
            ObservedObject(
                id=101, x=self.SLOT[0], y=self.SLOT[1] + 2.5, yaw_rad=0.0,
                vx_mps=0.0, vy_mps=0.0, length_m=EGO_LENGTH_M,
                width_m=EGO_WIDTH_M, kind="vehicle",
            ),
            ObservedObject(
                id=102, x=self.SLOT[0], y=self.SLOT[1] - 2.5, yaw_rad=0.0,
                vx_mps=0.0, vy_mps=0.0, length_m=EGO_LENGTH_M,
                width_m=EGO_WIDTH_M, kind="vehicle",
            ),
        ]
        return slot, cars

    def test_diagonal_route_uses_start_heading_line(self) -> None:
        route = [
            SimpleNamespace(x=self.LANE_X, y=30.0),
            SimpleNamespace(x=self.LANE_X, y=self.SLOT[1]),
            SimpleNamespace(x=self.SLOT[0], y=self.SLOT[1]),
        ]
        static = SimpleNamespace(route=route, roads=[])
        path, source = _build_lane_path(
            static, (self.LANE_X, 30.0), -math.pi / 2.0, self.SLOT, 15.0
        )
        self.assertEqual(source, "起点航向直线（忽略路线入库段）")
        projection = path.project(*self.SLOT)
        self.assertAlmostEqual(projection.distance_m, 5.64, places=2)

    def test_best_road_lane_selection(self) -> None:
        lane = SimpleNamespace(path_points=[
            SimpleNamespace(x=-1.0, y=30.0),
            SimpleNamespace(x=-1.0, y=-40.0),
        ])
        road = SimpleNamespace(lanes=[lane])
        static = SimpleNamespace(route=[], roads=[road])
        path = _best_road_lane(
            static, (self.LANE_X, 30.0), -math.pi / 2.0, self.SLOT, 2.0, 15.0
        )
        self.assertIsNotNone(path)
        projection = path.project(-1.0, 10.0)
        self.assertAlmostEqual(projection.distance_m, 0.0, places=3)

    def test_road_lane_offset_reverse_parking(self) -> None:
        """主车起点不在车道中心线时，应沿道路中心线接近再倒车入库。"""
        slot, cars = self._scene()
        objects = cars + [slot]
        lane = PolylinePath(
            [(-1.0, 30.0), (-1.0, -80.0)], "道路车道中心线"
        )
        oriented = orient_slots(slot_objects(objects), objects, lane)
        self.assertEqual(len(oriented), 1)
        self.assertAlmostEqual(oriented[0].lateral_m, 6.8, places=2)
        target = select_target_slot(
            oriented, self.SLOT, (self.LANE_X, 30.0), ego_station_m=0.0
        )
        controller = ParkingController(lane, target, ParkingSettings())
        x, y, yaw, v = self.LANE_X, 30.0, -math.pi / 2.0, 0.0
        collision = False
        command = None
        for tick in range(int(200.0 / STEP_S)):
            elapsed = tick * STEP_S
            command = controller.update(
                VehicleState(x, y, yaw, v, EGO_LENGTH_M, EGO_WIDTH_M),
                elapsed, STEP_S,
            )
            for car in cars:
                if obb_overlap(x, y, yaw, EGO_LENGTH_M, EGO_WIDTH_M,
                               car.x, car.y, car.yaw_rad,
                               car.length_m, car.width_m):
                    collision = True
            if command.done or command.timeout:
                break
            v = _integrate(v, command, STEP_S)
            front_angle = -MAX_WHEEL_ANGLE_RAD * command.steering
            yaw += v * math.tan(front_angle) / WHEELBASE_M * STEP_S
            x += v * math.cos(yaw) * STEP_S
            y += v * math.sin(yaw) * STEP_S

        self.assertIsNotNone(command)
        self.assertTrue(command.done)
        self.assertLessEqual(math.hypot(x - self.SLOT[0], y - self.SLOT[1]),
                             0.35)
        self.assertFalse(collision)
        self.assertLessEqual(abs(controller.steering), 0.03)

    def test_reverse_parking_into_platform_slot(self) -> None:
        slot, cars = self._scene()
        objects = cars + [slot]
        lane = PolylinePath(
            [(self.LANE_X, 30.0), (self.LANE_X, -80.0)], "平台车道"
        )
        oriented = orient_slots(slot_objects(objects), objects, lane)
        self.assertEqual(len(oriented), 1)
        self.assertAlmostEqual(oriented[0].lateral_m, 5.64, places=2)
        self.assertFalse(oriented[0].on_path)
        target = select_target_slot(
            oriented, self.SLOT, (self.LANE_X, 30.0), ego_station_m=0.0
        )
        self.assertIsNotNone(target)
        controller = ParkingController(lane, target, ParkingSettings())
        self.assertFalse(controller.route_guided)

        x, y = self.LANE_X, 30.0
        yaw, v = -math.pi / 2.0, 0.0
        collision = False
        command = None
        for tick in range(int(200.0 / STEP_S)):
            elapsed = tick * STEP_S
            command = controller.update(
                VehicleState(x, y, yaw, v, EGO_LENGTH_M, EGO_WIDTH_M),
                elapsed, STEP_S,
            )
            for car in cars:
                if obb_overlap(x, y, yaw, EGO_LENGTH_M, EGO_WIDTH_M,
                               car.x, car.y, car.yaw_rad,
                               car.length_m, car.width_m):
                    collision = True
            if command.done or command.timeout:
                break
            v = _integrate(v, command, STEP_S)
            front_angle = -MAX_WHEEL_ANGLE_RAD * command.steering
            yaw += v * math.tan(front_angle) / WHEELBASE_M * STEP_S
            x += v * math.cos(yaw) * STEP_S
            y += v * math.sin(yaw) * STEP_S

        self.assertIsNotNone(command)
        self.assertTrue(command.done)
        self.assertLessEqual(math.hypot(x - self.SLOT[0], y - self.SLOT[1]),
                             0.3)
        heading_error = math.degrees(
            math.remainder(controller.final_nose_rad - yaw, math.tau)
        )
        self.assertLessEqual(abs(heading_error), 5.0)
        # 到位后应先回正方向盘，再进入 5 s 驻车保持。
        self.assertEqual(controller.phase, "hold")
        self.assertLessEqual(abs(controller.steering), 0.03)
        self.assertFalse(collision)


class RunnerTest(unittest.TestCase):
    def test_build_lane_path_from_route_and_reverse_it(self) -> None:
        route = [SimpleNamespace(x=25.0, y=0.0),
                 SimpleNamespace(x=-30.0, y=0.0)]
        static = SimpleNamespace(route=route, roads=[])
        path, source = _build_lane_path(
            static, (-30.0, 0.0), 0.0, (0.0, SLOT_CENTER_Y_M)
        )
        self.assertEqual(source, "平台路线")
        self.assertAlmostEqual(path.points[0][0], -30.0, places=3)
        self.assertGreater(path.length_m, 50.0)

    def test_build_lane_path_falls_back_to_roads(self) -> None:
        lane = SimpleNamespace(path_points=[
            SimpleNamespace(x=-30.0, y=0.0),
            SimpleNamespace(x=25.0, y=0.0),
        ])
        road = SimpleNamespace(lanes=[lane])
        static = SimpleNamespace(route=[], roads=[road])
        path, source = _build_lane_path(
            static, (-30.0, 0.0), 0.0, (0.0, SLOT_CENTER_Y_M)
        )
        self.assertEqual(source, "道路车道中心线")
        self.assertGreater(path.length_m, 50.0)

    def test_build_lane_path_falls_back_to_heading_line(self) -> None:
        static = SimpleNamespace(route=[], roads=[])
        path, source = _build_lane_path(
            static, (-30.0, 0.0), 0.0, (0.0, SLOT_CENTER_Y_M)
        )
        self.assertEqual(source, "起点航向直线兜底")
        self.assertAlmostEqual(path.points[0][0], -30.0, places=6)
        self.assertGreater(path.length_m, 30.0)

    def test_build_lane_path_without_usable_inputs_fails(self) -> None:
        static = SimpleNamespace(route=[], roads=[])
        with self.assertRaises(ValueError):
            # 车位在起点正侧方 40 m，起点航向直线也无法覆盖。
            _build_lane_path(static, (-30.0, 0.0), 0.0, (0.0, 40.0))

    def test_route_far_from_parking_area_is_rejected(self) -> None:
        route = [SimpleNamespace(x=0.0, y=100.0),
                 SimpleNamespace(x=100.0, y=100.0)]
        static = SimpleNamespace(route=route, roads=[])
        path, source = _build_lane_path(
            static, (-30.0, 0.0), 0.0, (0.0, SLOT_CENTER_Y_M)
        )
        self.assertEqual(source, "起点航向直线兜底")

    def test_select_target_uses_end_point(self) -> None:
        lane, _, _ = _demo_slots()
        slots, parked, _ = _objects_for(lane)
        objects = tuple(parked + slots)
        target, source = _select_target(
            ParkingSettings(), objects, lane, (0.0, SLOT_CENTER_Y_M),
            (LANE_START_X_M, 0.0),
        )
        self.assertEqual(target.slot.id, 2)
        self.assertEqual(source, "车位障碍物")

    def test_select_target_synthetic_fallback(self) -> None:
        lane, _, _ = _demo_slots()
        target, source = _select_target(
            ParkingSettings(), (), lane, (0.0, SLOT_CENTER_Y_M),
            (LANE_START_X_M, 0.0),
        )
        self.assertEqual(source, "平台终点兜底")
        self.assertAlmostEqual(target.slot.x, 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
