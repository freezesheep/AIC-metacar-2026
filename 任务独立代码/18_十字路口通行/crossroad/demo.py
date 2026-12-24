"""用二维简化车辆模型演示十字路口通行，不连接平台。

场景是一条南北向直路，主车在北向车道行驶，前方有红灯和停止线；
东西向有横向车流。主车在红灯时把车头停在停止线前 0~3 m，绿灯后
通过路口并到达北侧终点。
"""

import logging
import math

from .controller import (
    CrossroadController,
    CrossroadSettings,
    ObservedVehicle,
    PolylinePath,
    SignalState,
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
LANE_X = 1.75
ROAD_START_Y = -80.0
ROAD_END_Y = 80.0
STOP_LINE_STATION_M = 70.0     # 对应 y=-10
RED_UNTIL_S = 22.0
VEHICLE_LENGTH_M = 4.5
VEHICLE_WIDTH_M = 1.8

# (id, 初始 x, 初始 y, 速度 km/h, 航向 rad)
TRAFFIC = (
    (2, -40.0, 0.0, 8.0, 0.0),        # 东西向横穿车
    (3, 55.0, 0.0, 9.0, math.pi),     # 对向横穿车
    (4, LANE_X, 30.0, 8.0, math.pi / 2.0),  # 路口北侧同车道前车
)


def _straight_path() -> PolylinePath:
    return PolylinePath(
        [(LANE_X, ROAD_START_Y), (LANE_X, ROAD_END_Y)],
        "离线十字路口",
    )


def run_demo(settings: CrossroadSettings) -> int:
    path = _straight_path()
    logger.info(
        "离线演示：南北直路 %.1f m，停止线 %.1f m 处；红灯到 %.1f s，"
        "东西向有 8~9 km/h 横穿车。",
        path.length_m, STOP_LINE_STATION_M, RED_UNTIL_S,
    )
    result = _simulate(settings, path)
    if result is None:
        return 1
    stopped_front = result["stopped_front_m"]
    passed = (
        result["peak_accel_mps2"] <= 5.0
        and not result["collision"]
        and result["finish_s"] <= settings.time_limit_s
        and not result["red_violation"]
        and result["red_stop_seen"]
        and stopped_front is not None
        and 0.0 <= stopped_front <= 3.0
    )
    logger.info(
        "十字路口通行演示：%.2f s 到达终点，红灯停车时车头距停止线 %s m，"
        "红灯违规 %s，最小中心距离 %.2f m，峰值 |a| %.2f m/s² -> %s",
        result["finish_s"],
        "—" if stopped_front is None else f"{stopped_front:.2f}",
        "是" if result["red_violation"] else "否",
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


def _simulate(settings: CrossroadSettings,
              path: PolylinePath) -> dict | None:
    controller = CrossroadController(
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
    stopped_front: float | None = None
    stages: set[str] = set()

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

        if tick % int(5.0 / STEP_S) == 0:
            front = "—" if command.stop_line_distance_m is None \
                else f"{command.stop_line_distance_m:5.2f}"
            logger.info(
                "t=%5.1f s | %-4s | %-6s | %4.1f km/h | 剩余 %6.1f m | "
                "横偏 %+5.2f m | 停止线前 %s m | 信号 %s | 目标 %4.1f km/h",
                elapsed, command.stage, command.phase, speed * 3.6,
                command.remaining_m, command.lateral_m, front,
                command.signal_state, command.target_speed_mps * 3.6,
            )

    if finish_s is None:
        logger.error("未在 %.1f s 内到达终点。", settings.time_limit_s)
        return None
    return {
        "finish_s": finish_s,
        "red_stop_seen": red_stop_seen,
        "stopped_front_m": stopped_front,
        "red_violation": red_violation,
        "min_center_distance_m": min_center_distance,
        "peak_accel_mps2": peak_accel,
        "collision": collision,
        "stages": stages,
    }
