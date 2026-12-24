"""用二维简化车辆模型演示无保护左转，不连接平台。

场景是一条南北向进口道，主车在北向车道行驶，前方红灯和停止线；
路口为十字路口，主车绿灯后左转进入西向出口。对向两条南向直行车
在绿灯期间通过路口，主车必须在停止线前等待安全间隙再左转。演示
检查红灯停车位置、绿灯让行、左转通过、碰撞和加速度峰值。
"""

import logging
import math

from .controller import (
    LeftTurnController,
    LeftTurnSettings,
    ObservedVehicle,
    PolylinePath,
    SignalState,
    VehicleState,
)

logger = logging.getLogger(__name__)

STEP_S = 0.05
LOG_INTERVAL_S = 5.0
WHEELBASE_M = 2.7
MAX_WHEEL_ANGLE_RAD = 0.70
THROTTLE_ACCEL_MPS2 = 300.0
BRAKE_DECEL_MPS2 = 20.0
ROLLING_DRAG_MPS2 = 0.15
SPEED_DRAG_PER_MPS = 0.01
SPEED_CAP_MPS = 17.2 / 3.6

EGO_LENGTH_M = 4.6
EGO_WIDTH_M = 1.8
APPROACH_X_M = 1.75
ROAD_START_Y_M = -80.0
ROAD_END_X_M = -80.0
ARC_RADIUS_M = 8.0
STOP_LINE_STATION_M = 70.0     # 对应停止线 y=-10
RED_UNTIL_S = 22.0
VEHICLE_LENGTH_M = 4.5
VEHICLE_WIDTH_M = 1.8

# (id, 初始 x, 初始 y, 速度 m/s, 航向 rad)：南向直行车，与左转轨迹冲突
TRAFFIC = (
    (2, -APPROACH_X_M, 120.0, 5.0, -math.pi / 2.0),
    (3, -APPROACH_X_M, 150.0, 5.0, -math.pi / 2.0),
)


def _left_turn_path() -> PolylinePath:
    """北向进口道 → 半径 8 m 的左转弧 → 西向出口道。"""
    points = [(APPROACH_X_M, ROAD_START_Y_M),
              (APPROACH_X_M, -6.25)]
    center_x, center_y = -6.25, -6.25
    steps = 32
    for step in range(1, steps + 1):
        angle = 0.5 * math.pi * step / steps
        points.append((
            center_x + ARC_RADIUS_M * math.cos(angle),
            center_y + ARC_RADIUS_M * math.sin(angle),
        ))
    points.append((ROAD_END_X_M, 1.75))
    return PolylinePath(points, "离线无保护左转")


def run_demo(settings: LeftTurnSettings) -> int:
    path = _left_turn_path()
    logger.info(
        "离线演示：北向进口道 → 左转 → 西向出口，全长 %.1f m；停止线 %.1f m "
        "处，红灯到 %.1f s；对向有 2 辆 18 km/h 直行车。",
        path.length_m, STOP_LINE_STATION_M, RED_UNTIL_S,
    )
    result = _simulate(settings, path)
    if result is None:
        return 1
    stopped_front = result["stopped_front_m"]
    passed = (
        result["turn_left"]
        and result["peak_accel_mps2"] <= 5.0
        and not result["collision"]
        and result["finish_s"] <= settings.time_limit_s
        and not result["red_violation"]
        and result["red_stop_seen"]
        and result["yield_seen"]
        and result["left_blinker_seen"]
        and stopped_front is not None
        and 0.0 <= stopped_front <= 3.0
    )
    logger.info(
        "无保护左转演示：%.2f s 到达终点，红灯停车时车头距停止线 %s m，"
        "红灯违规 %s，绿灯让行 %s，左转灯 %s，最小中心距离 %.2f m，"
        "峰值 |a| %.2f m/s² -> %s",
        result["finish_s"],
        "—" if stopped_front is None else f"{stopped_front:.2f}",
        "是" if result["red_violation"] else "否",
        "是" if result["yield_seen"] else "否",
        "是" if result["left_blinker_seen"] else "否",
        result["min_center_distance_m"], result["peak_accel_mps2"],
        "通过" if passed else "未通过",
    )
    return 0 if passed else 1


def _rect_overlap(x1, y1, yaw1, length1, width1,
                  x2, y2, yaw2, length2, width2) -> bool:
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


def _signal_at(elapsed_s: float) -> SignalState:
    if elapsed_s < RED_UNTIL_S:
        return SignalState("red", max(0.0, RED_UNTIL_S - elapsed_s), "demo")
    return SignalState("green", 20.0, "demo")


def _simulate(settings: LeftTurnSettings,
              path: PolylinePath) -> dict | None:
    controller = LeftTurnController(
        path, settings, stop_line_station=STOP_LINE_STATION_M
    )
    x, y = path.points[0]
    yaw = math.pi / 2.0
    speed = 0.0
    last_speed = 0.0
    peak_accel = 0.0
    finish_s = None
    min_center_distance = math.inf
    collision = False
    red_violation = False
    red_stop_seen = False
    yield_seen = False
    left_blinker_seen = False
    stopped_front: float | None = None
    stages: set[str] = set()

    vehicles = [
        {"id": vid, "x": vx, "y": vy, "speed": vx_speed,
         "yaw": heading, "length": VEHICLE_LENGTH_M,
         "width": VEHICLE_WIDTH_M}
        for vid, vx, vy, vx_speed, heading in TRAFFIC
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
        signal = _signal_at(elapsed)
        command = controller.update(
            VehicleState(x, y, yaw, speed, EGO_LENGTH_M, EGO_WIDTH_M),
            elapsed, STEP_S, obstacles, signal,
        )
        stages.add(command.stage)
        if command.red_stop and speed <= 0.2:
            red_stop_seen = True
            stopped_front = command.stopped_front_m
        if command.red_violation:
            red_violation = True
        if command.yielding:
            yield_seen = True
        if command.left_blinker:
            left_blinker_seen = True

        for vehicle in vehicles:
            distance = math.hypot(vehicle["x"] - x, vehicle["y"] - y)
            min_center_distance = min(min_center_distance, distance)
            if _rect_overlap(
                x, y, yaw, EGO_LENGTH_M, EGO_WIDTH_M,
                vehicle["x"], vehicle["y"], vehicle["yaw"],
                vehicle["length"], vehicle["width"],
            ):
                collision = True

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

        if tick % int(LOG_INTERVAL_S / STEP_S) == 0:
            front = "—" if command.stop_line_distance_m is None \
                else f"{command.stop_line_distance_m:5.2f}"
            logger.info(
                "t=%5.1f s | %-4s | %-6s | %4.1f km/h | 剩余 %6.1f m | "
                "横偏 %+5.2f m | 停止线前 %s m | 信号 %s | 左转灯 %s | "
                "让行 %s | 目标 %4.1f km/h",
                elapsed, command.stage, command.phase, speed * 3.6,
                command.remaining_m, command.lateral_m, front,
                command.signal_state,
                "是" if command.left_blinker else "否",
                "是" if command.yielding else "否",
                command.target_speed_mps * 3.6,
            )

    if finish_s is None:
        logger.error("未在 %.1f s 内到达终点。", settings.time_limit_s)
        return None
    return {
        "finish_s": finish_s,
        "turn_left": controller.turn_left,
        "red_stop_seen": red_stop_seen,
        "stopped_front_m": stopped_front,
        "red_violation": red_violation,
        "yield_seen": yield_seen,
        "left_blinker_seen": left_blinker_seen,
        "min_center_distance_m": min_center_distance,
        "peak_accel_mps2": peak_accel,
        "collision": collision,
        "stages": stages,
    }
