"""用二维简化车辆模型演示丁字路口通行，不连接平台。

场景是一条南北向支路从南侧接入东西向主路，主车在支路右车道向北
行驶，到路口右转进入主路东向车道。主路有东西向车流；主车需要在
让行线前等待与东向车辆错开，再完成右转并到达终点。
"""

import logging
import math

from .controller import (
    JunctionController,
    JunctionSettings,
    ObservedVehicle,
    PolylinePath,
    VehicleState,
)

logger = logging.getLogger(__name__)

STEP_S = 0.05
WHEELBASE_M = 2.7
MAX_WHEEL_ANGLE_RAD = 0.70
THROTTLE_ACCEL_MPS2 = 300.0
BRAKE_DECEL_MPS2 = 20.0
ROLLING_DRAG_MPS2 = 0.15
SPEED_DRAG_PER_MPS = 0.01
SPEED_CAP_MPS = 17.2 / 3.6

EGO_LENGTH_M = 4.6
EGO_WIDTH_M = 1.8
SIDE_LANE_X = 1.75
MAIN_LANE_Y = -1.75
TURN_RADIUS_M = 8.0
TURN_START_Y = -9.75
ROAD_END_X = 140.0
VEHICLE_LENGTH_M = 4.5
VEHICLE_WIDTH_M = 1.8

# (id, 初始 x, 初始 y, 速度 km/h, 航向 rad)
TRAFFIC = (
    (2, -44.0, MAIN_LANE_Y, 10.0, 0.0),     # 与主车大致同时到路口
    (3, -65.0, MAIN_LANE_Y, 12.0, 0.0),     # 紧跟着来的东向车
    (4, 60.0, -MAIN_LANE_Y, 12.0, math.pi), # 主路西向，不冲突
    (5, 55.0, MAIN_LANE_Y, 9.0, 0.0),       # 路口东侧同车道前车
)


def _junction_path() -> PolylinePath:
    points: list[tuple[float, float]] = [
        (SIDE_LANE_X, -80.0),
        (SIDE_LANE_X, TURN_START_Y),
    ]
    center_x = SIDE_LANE_X + TURN_RADIUS_M
    center_y = TURN_START_Y
    steps = 24
    for index in range(1, steps + 1):
        angle = math.pi - 0.5 * math.pi * index / steps
        points.append((
            center_x + TURN_RADIUS_M * math.cos(angle),
            center_y + TURN_RADIUS_M * math.sin(angle),
        ))
    points.append((ROAD_END_X, MAIN_LANE_Y))
    return PolylinePath(points, "离线丁字路口")


def run_demo(settings: JunctionSettings) -> int:
    path = _junction_path()
    logger.info(
        "离线演示：支路 %.1f m + R%.1f m 右转 + 主路 %.1f m；主路东向车辆 "
        "以 10~12 km/h 接近路口，主车需要在让行线前等待。",
        TURN_START_Y + 80.0, TURN_RADIUS_M, ROAD_END_X - TURN_RADIUS_M,
    )
    result = _simulate(settings, path)
    if result is None:
        return 1
    passed = (
        result["peak_accel_mps2"] <= 5.0
        and not result["collision"]
        and result["finish_s"] <= settings.time_limit_s
        and result["final_offset_m"] <= 1.0
        and result["yield_events"] >= 1
        and result["junction_passed"]
    )
    logger.info(
        "丁字路口通行演示：%.2f s 到达终点，让行 %d 次，路口是否通过 %s，"
        "终点横向偏移 %.3f m，最小中心距离 %.2f m（车辆 %s），碰撞车辆 %s，"
        "峰值 |a| %.2f m/s² -> %s",
        result["finish_s"], result["yield_events"],
        "是" if result["junction_passed"] else "否",
        result["final_offset_m"], result["min_center_distance_m"],
        result["min_center_vehicle"],
        "无" if result["collision_vehicle"] is None
        else result["collision_vehicle"],
        result["peak_accel_mps2"], "通过" if passed else "未通过",
    )
    return 0 if passed else 1


def _rect_overlap(x1, y1, yaw1, length1, width1,
                  x2, y2, yaw2, length2, width2) -> bool:
    """在自车坐标系里用投影半长/半宽做一次 OBB 相交近似判断。"""
    dx, dy = x2 - x1, y2 - y1
    cosine, sine = math.cos(yaw1), math.sin(yaw1)
    local_x = cosine * dx + sine * dy
    local_y = -sine * dx + cosine * dy
    relative = yaw2 - yaw1
    other_x = 0.5 * (length2 * abs(math.cos(relative))
                     + width2 * abs(math.sin(relative)))
    other_y = 0.5 * (length2 * abs(math.sin(relative))
                     + width2 * abs(math.cos(relative)))
    return abs(local_x) < 0.5 * length1 + other_x \
        and abs(local_y) < 0.5 * width1 + other_y


def _simulate(settings: JunctionSettings,
              path: PolylinePath) -> dict | None:
    controller = JunctionController(path, settings)
    x, y = path.points[0]
    yaw = math.pi / 2.0
    speed = 0.0
    last_speed = 0.0
    peak_accel = 0.0
    finish_s = None
    min_center_distance = math.inf
    min_center_vehicle: int | None = None
    collision = False
    collision_vehicle: int | None = None
    yield_events = 0
    was_yielding = False
    max_station = 0.0

    vehicles = [
        {"id": vid, "x": vx, "y": vy, "speed": speed_kmh / 3.6,
         "yaw": heading, "length": VEHICLE_LENGTH_M,
         "width": VEHICLE_WIDTH_M}
        for vid, vx, vy, speed_kmh, heading in TRAFFIC
    ]
    max_ticks = int((settings.time_limit_s + 10.0) / STEP_S)

    for tick in range(max_ticks + 1):
        elapsed = tick * STEP_S
        obstacles = tuple(
            ObservedVehicle(
                id=vehicle["id"], x=vehicle["x"], y=vehicle["y"],
                yaw_rad=vehicle["yaw"],
                vx_mps=vehicle["speed"] * math.cos(vehicle["yaw"]),
                vy_mps=vehicle["speed"] * math.sin(vehicle["yaw"]),
                length_m=vehicle["length"], width_m=vehicle["width"],
            )
            for vehicle in vehicles
        )
        command = controller.update(
            VehicleState(x, y, yaw, speed, EGO_LENGTH_M, EGO_WIDTH_M),
            elapsed, STEP_S, obstacles,
        )
        max_station = max(max_station, controller.last_station or 0.0)

        if command.yielding and not was_yielding:
            yield_events += 1
            logger.info(
                "t=%5.2f s 在让行线前停车，冲突车辆 %s，预计 %.2f s 相遇。",
                elapsed, command.conflict_id, command.conflict_time_s or 0.0,
            )
        if was_yielding and not command.yielding:
            logger.info("t=%5.2f s 冲突消失，开始通过路口。", elapsed)
        was_yielding = command.yielding

        for vehicle in vehicles:
            distance = math.hypot(vehicle["x"] - x, vehicle["y"] - y)
            if distance < min_center_distance:
                min_center_distance = distance
                min_center_vehicle = vehicle["id"]
            if _rect_overlap(
                x, y, yaw, EGO_LENGTH_M, EGO_WIDTH_M,
                vehicle["x"], vehicle["y"], vehicle["yaw"],
                vehicle["length"], vehicle["width"],
            ):
                if not collision:
                    logger.warning(
                        "t=%.2f s 与车辆 %d 相交：自车 (%.2f, %.2f, %.1f°)，"
                        "对方 (%.2f, %.2f, %.1f°)，中心距 %.2f m。",
                        elapsed, vehicle["id"], x, y, math.degrees(yaw),
                        vehicle["x"], vehicle["y"],
                        math.degrees(vehicle["yaw"]), distance,
                    )
                collision = True
                collision_vehicle = vehicle["id"]

        if command.remaining_m <= 0.0:
            finish_s = elapsed
            break
        if command.phase == "超时":
            break

        drag = ROLLING_DRAG_MPS2 + SPEED_DRAG_PER_MPS * speed
        if speed < 1e-6 and command.throttle * THROTTLE_ACCEL_MPS2 <= drag:
            drag = command.throttle * THROTTLE_ACCEL_MPS2
        acceleration = (
            THROTTLE_ACCEL_MPS2 * command.throttle
            - BRAKE_DECEL_MPS2 * command.brake
            - drag
        )
        new_speed = max(0.0, min(SPEED_CAP_MPS,
                                speed + acceleration * STEP_S))
        peak_accel = max(peak_accel, abs(new_speed - last_speed) / STEP_S)
        last_speed = new_speed

        front_angle = -MAX_WHEEL_ANGLE_RAD * command.steering
        yaw += new_speed * math.tan(front_angle) / WHEELBASE_M * STEP_S
        x += new_speed * math.cos(yaw) * STEP_S
        y += new_speed * math.sin(yaw) * STEP_S
        speed = new_speed
        for vehicle in vehicles:
            vehicle["x"] += vehicle["speed"] * math.cos(vehicle["yaw"]) * STEP_S
            vehicle["y"] += vehicle["speed"] * math.sin(vehicle["yaw"]) * STEP_S

        if tick % int(5.0 / STEP_S) == 0:
            logger.info(
                "t=%5.1f s | %-4s | %4.1f km/h | 剩余 %6.1f m | 横偏 %+5.2f m | "
                "路口 %6.1f m | 让行 %s | 冲突 %s | 目标 %4.1f km/h",
                elapsed, command.phase, speed * 3.6, command.remaining_m,
                command.lateral_m,
                math.inf if command.junction_remaining_m is None
                else command.junction_remaining_m,
                "是" if command.yielding else "否",
                "—" if command.conflict_id is None else command.conflict_id,
                command.target_speed_mps * 3.6,
            )

    if finish_s is None:
        logger.error("未在 %.1f s 内到达终点。", settings.time_limit_s)
        return None
    final_projection = path.project(x, y)
    junction_passed = controller.junction_station is not None \
        and max_station > controller.junction_station + 5.0
    return {
        "finish_s": finish_s,
        "yield_events": yield_events,
        "junction_passed": junction_passed,
        "final_offset_m": abs(final_projection.lateral_m),
        "min_center_distance_m": min_center_distance,
        "min_center_vehicle": min_center_vehicle,
        "collision_vehicle": collision_vehicle,
        "peak_accel_mps2": peak_accel,
        "collision": collision,
        "max_station_m": max_station,
    }
