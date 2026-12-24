"""异形车道泊车：车位朝向、解析路径、闭环与平台接入测试。"""

import math
import unittest
from types import SimpleNamespace

from angled_parking.controller import (
    AngledParkingController,
    AngledParkingSettings,
    VehicleState,
)
from angled_parking.demo import (
    EGO_LENGTH_M,
    EGO_WIDTH_M,
    LANE_START_X_M,
    MAX_WHEEL_ANGLE_RAD,
    SLOT_LONG_M,
    SLOT_SHORT_M,
    STEP_S,
    WHEELBASE_M,
    _integrate,
    _scene,
    _simulate,
    _slot_contains,
)
from angled_parking.geometry import (
    PolylinePath,
    obb_overlap,
)
from angled_parking.metacar_runner import (
    _best_road_lane,
    _build_lane_path,
    _platform_parking_route,
    _select_target,
)
from angled_parking.route_controller import RouteParkingController
from angled_parking.slots import (
    ObservedObject,
    orient_slots,
    slot_objects,
    synthetic_slot,
)


def _angled_slots(beta_deg: float = 60.0, side: float = 1.0):
    """构造与演示场景一致的障碍物列表。"""
    beta = math.radians(beta_deg)
    d = (math.cos(beta), side * math.sin(beta))
    spacing = SLOT_SHORT_M / abs(math.sin(beta))
    centers = [(x + 0.5 * SLOT_LONG_M * d[0],
                side * 1.75 + 0.5 * SLOT_LONG_M * d[1])
               for x in (-spacing, 0.0, spacing)]
    yaw = side * beta
    slots = [
        ObservedObject(
            id=index + 1, x=center[0], y=center[1], yaw_rad=yaw,
            vx_mps=0.0, vy_mps=0.0,
            length_m=SLOT_LONG_M, width_m=SLOT_SHORT_M, kind="slot",
        )
        for index, center in enumerate(centers)
    ]
    parked = [
        ObservedObject(
            id=100 + index, x=centers[index][0], y=centers[index][1],
            yaw_rad=yaw, vx_mps=0.0, vy_mps=0.0,
            length_m=EGO_LENGTH_M, width_m=EGO_WIDTH_M, kind="vehicle",
        )
        for index in (0, 2)
    ]
    return centers, slots, parked


def _controller(beta_deg: float = 60.0, side: float = 1.0,
                settings: AngledParkingSettings | None = None):
    lane, target, parked, _ = _scene(beta_deg, side)
    return AngledParkingController(
        lane, target, settings or AngledParkingSettings(),
        objects=tuple(parked),
    )


class SettingsTest(unittest.TestCase):
    def test_defaults_are_valid(self) -> None:
        settings = AngledParkingSettings()
        self.assertGreater(settings.park_speed_mps, 0.0)
        self.assertGreater(settings.radius_min_m, 3.0)

    def test_time_limit(self) -> None:
        AngledParkingSettings(time_limit_s=200.0)
        with self.assertRaises(ValueError):
            AngledParkingSettings(time_limit_s=201.0)

    def test_hold_time(self) -> None:
        with self.assertRaises(ValueError):
            AngledParkingSettings(hold_time_s=4.9)

    def test_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            AngledParkingSettings(park_speed_kmh=20.0)
        with self.assertRaises(ValueError):
            AngledParkingSettings(entry_mode="sideways")
        with self.assertRaises(ValueError):
            AngledParkingSettings(min_angle_deg=100.0, max_angle_deg=80.0)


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
    def test_orient_angled_slot(self) -> None:
        lane, target, _, _ = _scene(60.0, 1.0)
        centers, slots, parked = _angled_slots(60.0, 1.0)
        oriented = orient_slots(slot_objects(parked + slots),
                                parked + slots, lane)
        self.assertEqual(len(oriented), 3)
        by_id = {slot.slot.id: slot for slot in oriented}
        self.assertFalse(by_id[2].occupied)
        self.assertTrue(by_id[1].occupied)
        self.assertTrue(by_id[3].occupied)
        middle = by_id[2]
        self.assertAlmostEqual(middle.angle_deg, 60.0, places=3)
        self.assertAlmostEqual(middle.long_m, SLOT_LONG_M, places=6)
        self.assertAlmostEqual(middle.short_m, SLOT_SHORT_M, places=6)
        toward = (middle.slot.x - middle.lane_point[0],
                  middle.slot.y - middle.lane_point[1])
        self.assertGreater(
            middle.axis[0] * toward[0] + middle.axis[1] * toward[1], 0.0
        )
        self.assertAlmostEqual(middle.entry_point[0], -1.01, delta=0.05)
        self.assertAlmostEqual(middle.entry_point[1], 0.0, places=6)

    def test_orient_angled_slot_mirror(self) -> None:
        lane, _, _, _ = _scene(60.0, -1.0)
        centers, slots, parked = _angled_slots(60.0, -1.0)
        oriented = orient_slots(slot_objects(parked + slots),
                                parked + slots, lane)
        middle = next(slot for slot in oriented if slot.slot.id == 2)
        self.assertAlmostEqual(middle.angle_deg, -60.0, places=3)
        self.assertLess(middle.slot.y, 0.0)
        self.assertAlmostEqual(middle.entry_point[0], -1.01, delta=0.05)
        self.assertAlmostEqual(middle.entry_point[1], 0.0, places=6)

    def test_angle_falls_back_to_parked_vehicles(self) -> None:
        lane, _, _, _ = _scene(60.0, 1.0)
        centers, slots, parked = _angled_slots(60.0, 1.0)
        # 模拟平台把斜列车位朝向写成 0（沿车道）。
        wrong_slots = [
            ObservedObject(id=slot.id, x=slot.x, y=slot.y, yaw_rad=0.0,
                           vx_mps=0.0, vy_mps=0.0,
                           length_m=slot.length_m, width_m=slot.width_m,
                           kind="slot")
            for slot in slots
        ]
        oriented = orient_slots(slot_objects(parked + wrong_slots),
                                parked + wrong_slots, lane)
        middle = next(slot for slot in oriented if slot.slot.id == 2)
        self.assertAlmostEqual(abs(middle.angle_deg), 60.0, delta=1.0)
        self.assertEqual(middle.angle_source, "vehicles")

    def test_select_target(self) -> None:
        lane, target, _, centers = _scene(60.0, 1.0)
        self.assertIsNotNone(target)
        self.assertEqual(target.slot.id, 2)
        self.assertAlmostEqual(target.slot.x, centers[1][0], places=6)

    def test_synthetic_slot_uses_axis_hint(self) -> None:
        lane = PolylinePath([(-30.0, 0.0), (30.0, 0.0)])
        slot = synthetic_slot(
            (1.375, 4.132), lane, SLOT_LONG_M, SLOT_SHORT_M,
            axis_heading_rad=math.radians(60.0),
        )
        self.assertIsNotNone(slot)
        self.assertAlmostEqual(slot.angle_deg, 60.0, places=3)
        self.assertGreater(slot.axis[1], 0.0)


class PlanTest(unittest.TestCase):
    def test_forward_plan_geometry(self) -> None:
        controller = _controller(60.0, 1.0)
        plan = controller.plan
        self.assertFalse(plan.reverse)
        self.assertAlmostEqual(plan.radius_m, 4.5, places=6)
        self.assertAlmostEqual(abs(math.degrees(plan.turn_rad)), 60.0,
                               delta=0.1)
        self.assertAlmostEqual(plan.final_point[0], controller.center[0],
                               places=6)
        self.assertAlmostEqual(plan.final_point[1], controller.center[1],
                               places=6)
        self.assertAlmostEqual(plan.final_nose_rad,
                               controller.axis_heading, places=6)
        # 转弯起点在车位中心投影之前，圆弧终点在车位中心线前 q 米。
        self.assertLess(plan.stage_station_m,
                        controller.slot.lane_station_m)
        self.assertAlmostEqual(
            plan.straight_m,
            math.hypot(plan.arc_end[0] - plan.final_point[0],
                       plan.arc_end[1] - plan.final_point[1]),
            places=6,
        )
        self.assertTrue(plan.collision_free)
        self.assertTrue(plan.final_inside)
        self.assertEqual(len(controller.reverse_plans), 0)
        self.assertIn("倒车方案不可行", controller._reverse_reason())
        self.assertIn("2.75", controller._reverse_reason())

    def test_forward_path_tangents(self) -> None:
        controller = _controller(60.0, 1.0)
        path = PolylinePath(list(controller.plan.points))
        _, _, start_heading = path.point_at(0.0)
        _, _, end_heading = path.point_at(path.length_m)
        self.assertAlmostEqual(
            math.remainder(start_heading - controller.lane_heading, math.tau),
            0.0, delta=0.02,
        )
        self.assertAlmostEqual(
            math.remainder(end_heading - controller.axis_heading, math.tau),
            0.0, delta=0.02,
        )

    def test_forward_path_is_collision_free(self) -> None:
        import angled_parking.demo as demo
        lane, target, parked, _ = demo._scene(60.0, 1.0)
        path = PolylinePath(list(_controller(60.0, 1.0).plan.points))
        station = 0.0
        while station <= path.length_m:
            x, y, tangent = path.point_at(station)
            for car in parked:
                self.assertFalse(obb_overlap(
                    x, y, tangent, EGO_LENGTH_M, EGO_WIDTH_M,
                    car.x, car.y, car.yaw_rad,
                    car.length_m, car.width_m,
                ))
            station += 0.1

    def test_perpendicular_reverse_plan(self) -> None:
        settings = AngledParkingSettings(entry_mode="reverse")
        controller = _controller(90.0, 1.0, settings)
        plan = controller.plan
        self.assertTrue(plan.reverse)
        self.assertAlmostEqual(abs(math.degrees(plan.turn_rad)), 90.0,
                               delta=0.1)
        self.assertGreater(plan.stage_station_m,
                           controller.slot.lane_station_m)
        self.assertAlmostEqual(
            math.remainder(plan.final_nose_rad
                           - (controller.axis_heading + math.pi), math.tau),
            0.0, delta=1e-6,
        )
        self.assertTrue(plan.collision_free)
        self.assertTrue(plan.final_inside)

    def test_auto_chooses_reverse_for_backward_slot(self) -> None:
        controller = _controller(120.0, 1.0)
        self.assertTrue(controller.plan.reverse)
        self.assertGreater(controller.plan.stage_station_m,
                           controller.slot.lane_station_m)
        self.assertGreater(controller.plan.final_point[1], 0.0)

    def test_auto_prefers_forward_for_angled_slot(self) -> None:
        controller = _controller(60.0, 1.0)
        self.assertFalse(controller.plan.reverse)
        self.assertLess(controller.plan.stage_station_m,
                        controller.slot.lane_station_m)


class ClosedLoopTest(unittest.TestCase):
    def test_angled_parking_demo_passes(self) -> None:
        result = _simulate(AngledParkingSettings())
        self.assertIsNotNone(result["finish_s"])
        self.assertLessEqual(result["final_distance_m"], 0.12)
        self.assertLessEqual(abs(result["final_heading_error_deg"]), 2.0)
        self.assertTrue(result["inside_slot"])
        self.assertFalse(result["collision"])
        self.assertLessEqual(result["peak_accel_mps2"], 5.0)
        self.assertIn("approach", result["stages"])
        self.assertIn("maneuver", result["stages"])
        self.assertIn("hold", result["stages"])
        self.assertLessEqual(abs(result["controller"].steering), 0.03)

    def test_mirror_scene_passes(self) -> None:
        result = _simulate(AngledParkingSettings(), 60.0, -1.0)
        self.assertIsNotNone(result["finish_s"])
        self.assertLessEqual(result["final_distance_m"], 0.12)
        self.assertLessEqual(abs(result["final_heading_error_deg"]), 2.0)
        self.assertTrue(result["inside_slot"])
        self.assertFalse(result["collision"])

    def test_slow_steering_lag_passes(self) -> None:
        result = _simulate(AngledParkingSettings(), 60.0, 1.0,
                           steering_lag_s=0.8)
        self.assertIsNotNone(result["finish_s"])
        self.assertLessEqual(result["final_distance_m"], 0.15)
        self.assertLessEqual(abs(result["final_heading_error_deg"]), 3.0)
        self.assertTrue(result["inside_slot"])
        self.assertFalse(result["collision"])

    def test_wide_ego_passes(self) -> None:
        result = _simulate(AngledParkingSettings(), 60.0, 1.0,
                           ego_length_m=4.82, ego_width_m=2.15)
        self.assertIsNotNone(result["finish_s"])
        self.assertLessEqual(result["final_distance_m"], 0.12)
        self.assertTrue(result["inside_slot"])
        self.assertFalse(result["collision"])

    def test_reverse_entry_perpendicular_passes(self) -> None:
        settings = AngledParkingSettings(entry_mode="reverse")
        result = _simulate(settings, 90.0, 1.0)
        self.assertIsNotNone(result["finish_s"])
        self.assertLessEqual(result["final_distance_m"], 0.15)
        self.assertLessEqual(abs(result["final_heading_error_deg"]), 3.0)
        self.assertTrue(result["inside_slot"])
        self.assertFalse(result["collision"])
        self.assertIn("prep", result["stages"])
        self.assertTrue(result["controller"].plan.reverse)

    def test_reverse_entry_backward_slot_passes(self) -> None:
        result = _simulate(AngledParkingSettings(), 120.0, 1.0)
        self.assertIsNotNone(result["finish_s"])
        self.assertLessEqual(result["final_distance_m"], 0.15)
        self.assertTrue(result["inside_slot"])
        self.assertFalse(result["collision"])
        self.assertTrue(result["controller"].plan.reverse)


class DockPathTest(unittest.TestCase):
    """检查点终段：等半径 S 形轨迹与前进重规划条件。"""

    def _state(self, controller, along_m: float, lateral_m: float):
        center = controller.center
        axis, cross = controller.axis, controller.cross
        return VehicleState(
            center[0] - along_m * axis[0] + lateral_m * cross[0],
            center[1] - along_m * axis[1] + lateral_m * cross[1],
            controller.final_nose_rad, 0.0,
        )

    def test_axis_s_path_ends_at_slot_center(self) -> None:
        controller = _controller(
            90.0, 1.0, AngledParkingSettings(entry_mode="reverse")
        )
        state = self._state(controller, 4.0, -0.8)
        path = controller._plan_axis_s_path(state)
        self.assertIsNotNone(path)
        end_x, end_y, end_heading = path.point_at(path.length_m)
        self.assertAlmostEqual(end_x, controller.center[0], delta=0.05)
        self.assertAlmostEqual(end_y, controller.center[1], delta=0.05)
        self.assertAlmostEqual(
            math.remainder(end_heading - controller.axis_heading,
                           math.tau),
            0.0, delta=0.02,
        )
        # 4 m 外横向偏 0.8 m：S 形可行但第一段弧仍偏紧，检查点应选择
        # 先驶出车位口 1.2 m，把纵向余量拉长。
        self.assertTrue(controller._needs_reposition(state))

    def test_small_lateral_does_not_need_reposition(self) -> None:
        controller = _controller(
            90.0, 1.0, AngledParkingSettings(entry_mode="reverse")
        )
        state = self._state(controller, 4.0, -0.15)
        path = controller._plan_axis_s_path(state)
        self.assertIsNotNone(path)
        self.assertFalse(controller._needs_reposition(state))

    def test_infeasible_s_radius_waits_for_reposition(self) -> None:
        controller = _controller(
            90.0, 1.0, AngledParkingSettings(entry_mode="reverse")
        )
        # 3 m 外横向偏 1.3 m：S 形半径 2.4 m，小于最小转弯半径。
        state = self._state(controller, 3.0, -1.3)
        self.assertIsNone(controller._plan_axis_s_path(state))
        self.assertTrue(controller._needs_reposition(state))


class RunnerTest(unittest.TestCase):
    def test_route_entering_slot_uses_straight_line(self) -> None:
        _, target, _, centers = _scene(60.0, 1.0)
        route = [
            SimpleNamespace(x=LANE_START_X_M, y=0.0),
            SimpleNamespace(x=0.0, y=0.0),
            SimpleNamespace(x=centers[1][0], y=centers[1][1]),
        ]
        static = SimpleNamespace(route=route, roads=[])
        path, source = _build_lane_path(
            static, (LANE_START_X_M, 0.0), 0.0, centers[1], 12.0, 1.0,
        )
        self.assertEqual(source, "起点航向直线（忽略路线入库段）")
        self.assertAlmostEqual(
            path.project(*centers[1]).distance_m, centers[1][1], places=2
        )

    def test_best_road_lane(self) -> None:
        lane = SimpleNamespace(path_points=[
            SimpleNamespace(x=-40.0, y=-0.5),
            SimpleNamespace(x=40.0, y=-0.5),
        ])
        road = SimpleNamespace(lanes=[lane])
        static = SimpleNamespace(route=[], roads=[road])
        path = _best_road_lane(
            static, (LANE_START_X_M, 0.0), 0.0, (1.375, 4.132), 1.0, 12.0,
        )
        self.assertIsNotNone(path)

    def test_select_target_uses_end_point(self) -> None:
        lane, target, parked, centers = _scene(60.0, 1.0)
        _, slots, _ = _angled_slots(60.0, 1.0)
        chosen, source = _select_target(
            AngledParkingSettings(), tuple(parked + slots), lane,
            centers[1], (LANE_START_X_M, 0.0),
        )
        self.assertEqual(source, "车位障碍物")
        self.assertEqual(chosen.slot.id, 2)


class RouteControllerTest(unittest.TestCase):
    def _route_case(self):
        """构造与平台 21:29 场景一致的合成参考路线。"""
        beta = math.radians(-21.3)
        slot = ObservedObject(
            id=-1, x=-8.48, y=-2.04, yaw_rad=beta,
            vx_mps=0.0, vy_mps=0.0,
            length_m=5.5, width_m=2.5, kind="slot",
        )
        car1 = ObservedObject(
            id=1, x=-8.48, y=-4.61, yaw_rad=beta,
            vx_mps=0.0, vy_mps=0.0,
            length_m=4.0, width_m=1.69, kind="vehicle",
        )
        car2 = ObservedObject(
            id=2, x=-8.48, y=0.56, yaw_rad=beta,
            vx_mps=0.0, vy_mps=0.0,
            length_m=4.0, width_m=1.81, kind="vehicle",
        )
        start = (-6.35, 30.0)
        ego_heading = math.radians(-90.0)
        route_points = [
            (-6.35, 30.0), (-6.35, 10.0), (-6.35, 5.0),
            (-3.71, 2.0), (-3.71, -2.0), (-8.48, -2.04),
        ]
        route = [SimpleNamespace(x=x, y=y) for x, y in route_points]

        def lane(x):
            return SimpleNamespace(path_points=[
                SimpleNamespace(x=x, y=40.0),
                SimpleNamespace(x=x, y=-30.0),
            ])

        static = SimpleNamespace(
            route=route,
            roads=[SimpleNamespace(lanes=[lane(-3.71)]),
                   SimpleNamespace(lanes=[lane(-6.35)])],
        )
        lane_path, _ = _build_lane_path(
            static, start, ego_heading, (slot.x, slot.y), 12.0, 1.0,
            target_slot=slot, lane_width_m=3.5,
        )
        target, _ = _select_target(
            AngledParkingSettings(), (car1, car2, slot), lane_path,
            (slot.x, slot.y), start,
        )
        settings = AngledParkingSettings(
            ego_length_m=4.81, ego_width_m=2.18
        )
        analytic = AngledParkingController(
            lane_path, target, settings, objects=(car1, car2)
        )
        stage = analytic.plan.stage_point
        stage_station = lane_path.project(*stage).station_m
        prefix = list(lane_path.slice_stations_raw(
            0.0, max(1.0, stage_station)
        ).points)
        route_path = PolylinePath(
            prefix + list(analytic.plan.points)[1:], "测试参考路线"
        )
        return route_path, target, (car1, car2), settings, start, ego_heading

    def test_route_plan_detects_cusp(self) -> None:
        route_path, target, cars, settings, _, _ = self._route_case()
        controller = RouteParkingController(
            route_path, target, settings, objects=cars
        )
        self.assertEqual(len(controller.plan.cusp_stations), 1)
        self.assertEqual(controller.plan.final_gear, "reverse")
        self.assertAlmostEqual(
            math.remainder(
                controller.plan.final_nose_rad
                - (target.axis_heading_rad + math.pi), math.tau
            ),
            0.0, delta=0.02,
        )
        limit = math.tan(settings.max_steering
                         * settings.wheel_angle_per_steer_rad)             / settings.wheelbase_m
        self.assertLessEqual(controller.plan.max_curvature, limit * 1.05)

    def test_route_controller_closed_loop(self) -> None:
        route_path, target, cars, settings, start, ego_heading =             self._route_case()
        controller = RouteParkingController(
            route_path, target, settings, objects=cars
        )
        x, y = start
        yaw = ego_heading
        v = 0.0
        steer_actual = 0.0
        collision = False
        peak_accel = 0.0
        finish_s = None
        for tick in range(int(50.0 / STEP_S)):
            elapsed = tick * STEP_S
            command = controller.update(
                VehicleState(x, y, yaw, v, 4.81, 2.18), elapsed, STEP_S
            )
            for car in cars:
                if obb_overlap(x, y, yaw, 4.81, 2.18,
                               car.x, car.y, car.yaw_rad,
                               car.length_m, car.width_m):
                    collision = True
            if command.done:
                finish_s = elapsed
                break
            new_v = _integrate(v, command, STEP_S)
            peak_accel = max(peak_accel, abs(new_v - v) / STEP_S)
            steer_actual += (command.steering - steer_actual)                 * min(1.0, STEP_S / 0.5)
            front = -MAX_WHEEL_ANGLE_RAD * steer_actual
            yaw += new_v * math.tan(front) / WHEELBASE_M * STEP_S
            x += new_v * math.cos(yaw) * STEP_S
            y += new_v * math.sin(yaw) * STEP_S
            v = new_v
        self.assertIsNotNone(finish_s)
        self.assertLessEqual(
            math.hypot(x - target.slot.x, y - target.slot.y), 0.15
        )
        self.assertTrue(_slot_contains(target, x, y, yaw, 4.81, 2.18))
        self.assertFalse(collision)
        self.assertLessEqual(peak_accel, 5.0)

    def test_rejects_straight_goal_line_route(self) -> None:
        """平台实际路线是起点到车位的直线（终点航向南），不能当泊车轨迹。"""
        _, target, cars, settings, start, ego_heading = self._route_case()
        points = [
            (-6.35, 30.0), (-6.9, 20.0), (-7.5, 10.0), (-8.2, 2.0),
            (-8.98, -1.88),
        ]
        route = PolylinePath(points, "直线到车位")
        static = SimpleNamespace(
            route=[SimpleNamespace(x=x, y=y) for x, y in points],
            roads=[],
        )
        self.assertIsNone(_platform_parking_route(
            static, start, ego_heading, target
        ))
        with self.assertRaises(ValueError):
            RouteParkingController(route, target, settings, objects=cars)

    def test_platform_route_helper(self) -> None:
        route_path, target, _, _, start, ego_heading = self._route_case()
        route_points = [
            SimpleNamespace(x=x, y=y) for x, y in route_path.points
        ]
        static = SimpleNamespace(route=route_points, roads=[])
        found = _platform_parking_route(
            static, start, ego_heading, target
        )
        self.assertIsNotNone(found)
        end_x, end_y, _ = found.point_at(found.length_m)
        self.assertLessEqual(
            math.hypot(end_x - target.slot.x, end_y - target.slot.y), 1.2
        )


if __name__ == "__main__":
    unittest.main()
