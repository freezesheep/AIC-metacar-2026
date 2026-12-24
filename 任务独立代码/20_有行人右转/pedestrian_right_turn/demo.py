"""用二维简化车辆模型演示有行人右转，不连接平台。

场景是一条南北向进口道，主车在北向车道行驶，前方红灯和停止线；
绿灯后右转进入东向出口。出口人行横道上有行人由南向北通过，主车
必须先在停止线前让行，等行人离开右转轨迹后再通过。路侧另有一名
沿人行道平行行走的行人，用于确认程序不会对不横穿道路的行人误停车。
演示检查红灯停车位置、行人让行、右转通过、碰撞和加速度峰值。
"""

import logging
import math

from .controller import (
    ObservedVehicle,
    PolylinePath,
    RightTurnController,
    RightTurnSettings,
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
ARC_RADIUS_M = 8.0
EXIT_Y_M = 3.0
ROAD_END_X_M = 80.0
STOP_LINE_STATION_M = 70.0     # 对应停止线 y=-10
RED_UNTIL_S = 20.0
PEDESTRIAN_LENGTH_M = 0.5
PEDESTRIAN_WIDTH_M = 0.5

# (id, 初始 x, 初始 y, vx, vy, 航向, 延迟 s)
# 10 号行人从 18 s 开始由南向北横穿东向出口，正好在绿灯起步时进入轨迹；
# 11 号行人在北侧人行道上向东平行行走，不应触发让行。
PEDESTRIANS = (
    (10, 18.0, -2.0, 0.0, 1.2, math.pi / 2.0, 18.0),
    (11, 28.0, 6.2, 0.8, 0.0, 0.0, 0.0),
)


def _right_turn_path() -> PolylinePath:
    """北向进口道 → 半径 8 m 的右转弧 → 东向出口道。"""
    points = [(APPROACH_X_M, ROAD_START_Y_M),
              (APPROACH_X_M, -5.0)]
    center_x, center_y = APPROACH_X_M + ARC_RADIUS_M, -5.0
    steps = 32
    for step in range(1, steps + 1):
        angle = math.pi - 0.5 * math.pi * step / steps
        points.append((
            center_x + ARC_RADIUS_M * math.cos(angle),
            center_y + ARC_RADIUS_M * math.sin(angle),
        ))
    points.append((ROAD_END_X_M, EXIT_Y_M))
    return PolylinePath(points, "离线有行人右转")


def run_demo(settings: RightTurnSettings) -> int:
    path = _right_turn_path()
    logger.info(
        "离线演示：北向进口道 → 右转 → 东向出口，全长 %.1f m；停止线 %.1f m "
        "处，红灯到 %.1f s；出口人行横道有行人 18 s 起横穿，另有一名"
        "沿人行道平行行走。",
        path.length_m, STOP_LINE_STATION_M, RED_UNTIL_S,
    )
    result = _simulate(settings, path)
    if result is None:
        return 1
    stopped_front = result["stopped_front_m"]
    passed = (
        result["turn_right"]
        and result["peak_accel_mps2"] <= 5.0
        and not result["collision"]
        and result["finish_s"] <= settings.time_limit_s
        and not result["red_violation"]
        and result["red_stop_seen"]
        and result["pedestrian_yield_seen"]
        and result["right_blinker_seen"]
        and stopped_front is not None
        and 0.0 <= stopped_front <= 3.0
    )
    logger.info(
        "有行人右转演示：%.2f s 到达终点，红灯停车时车头距停止线 %s m，"
        "红灯违规 %s，行人让行 %s(%.1f s)，右转灯 %s，最小中心距离 %.2f m，"
        "峰值 |a| %.2f m/s² -> %s",
        result["finish_s"],
        "—" if stopped_front is None else f"{stopped_front:.2f}",
        "是" if result["red_violation"] else "否",
        "是" if result["pedestrian_yield_seen"] else "否",
        result["pedestrian_wait_s"],
        "是" if result["right_blinker_seen"] else "否",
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


def _simulate(settings: RightTurnSettings,
              path: PolylinePath) -> dict | None:
    controller = RightTurnController(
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
    pedestrian_yield_seen = False
    pedestrian_wait_s = 0.0
    right_blinker_seen = False
    stopped_front: float | None = None
    stages: set[str] = set()

    pedestrians = [
        {"id": pid, "x": px, "y": py, "vx": vx, "vy": vy,
         "yaw": heading, "delay": delay}
        for pid, px, py, vx, vy, heading, delay in PEDESTRIANS
    ]
    max_ticks = int((settings.time_limit_s + 10.0) / STEP_S)

    for tick in range(max_ticks + 1):
        elapsed = tick * STEP_S
        obstacles = tuple(
            ObservedVehicle(
                id=pedestrian["id"], x=pedestrian["x"], y=pedestrian["y"],
                yaw_rad=pedestrian["yaw"],
                vx_mps=pedestrian["vx"]
                if elapsed >= pedestrian["delay"] else 0.0,
                vy_mps=pedestrian["vy"]
                if elapsed >= pedestrian["delay"] else 0.0,
                length_m=PEDESTRIAN_LENGTH_M, width_m=PEDESTRIAN_WIDTH_M,
                kind="pedestrian",
            )
            for pedestrian in pedestrians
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
        if command.pedestrian_yield:
            pedestrian_yield_seen = True
            pedestrian_wait_s = max(pedestrian_wait_s,
                                    command.pedestrian_wait_s)
        if command.right_blinker:
            right_blinker_seen = True

        for pedestrian in pedestrians:
            distance = math.hypot(pedestrian["x"] - x, pedestrian["y"] - y)
            min_center_distance = min(min_center_distance, distance)
            if _rect_overlap(
                x, y, yaw, EGO_LENGTH_M, EGO_WIDTH_M,
                pedestrian["x"], pedestrian["y"], pedestrian["yaw"],
                PEDESTRIAN_LENGTH_M, PEDESTRIAN_WIDTH_M,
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
        for pedestrian in pedestrians:
            if elapsed + STEP_S >= pedestrian["delay"]:
                pedestrian["x"] += pedestrian["vx"] * STEP_S
                pedestrian["y"] += pedestrian["vy"] * STEP_S

        if tick % int(LOG_INTERVAL_S / STEP_S) == 0:
            front = "—" if command.stop_line_distance_m is None \
                else f"{command.stop_line_distance_m:5.2f}"
            pedestrian_info = "—" if command.pedestrian_id is None \
                else f"{command.pedestrian_id}" \
                     f"({command.pedestrian_gap_m:.1f} m)"
            logger.info(
                "t=%5.1f s | %-4s | %-6s | %4.1f km/h | 剩余 %6.1f m | "
                "横偏 %+5.2f m | 停止线前 %s m | 信号 %s | 行人 %s | "
                "右转灯 %s | 目标 %4.1f km/h",
                elapsed, command.stage, command.phase, speed * 3.6,
                command.remaining_m, command.lateral_m, front,
                command.signal_state, pedestrian_info,
                "是" if command.right_blinker else "否",
                command.target_speed_mps * 3.6,
            )

    if finish_s is None:
        logger.error("未在 %.1f s 内到达终点。", settings.time_limit_s)
        return None
    return {
        "finish_s": finish_s,
        "turn_right": controller.turn_right,
        "red_stop_seen": red_stop_seen,
        "stopped_front_m": stopped_front,
        "red_violation": red_violation,
        "pedestrian_yield_seen": pedestrian_yield_seen,
        "pedestrian_wait_s": pedestrian_wait_s,
        "right_blinker_seen": right_blinker_seen,
        "min_center_distance_m": min_center_distance,
        "peak_accel_mps2": peak_accel,
        "collision": collision,
        "stages": stages,
    }
