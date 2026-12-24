"""用二维简化车辆模型演示复杂路况超车，不连接平台。

场景是一条 320 m 的三车道直路：主车在右侧低速车道，左侧依次为
普通车道和最左侧高速车道，三条车道上都有匀速慢车。主车先在低速
车道跟车，再横移到高速车道超越所有慢车，最后回到低速车道通过终点。
演示同时检查「是否在低速车道超车」和是否压到最外侧实线。
"""

import logging
import math

from .controller import (
    ComplexOvertakeController,
    ComplexOvertakeSettings,
    ObservedVehicle,
    PolylinePath,
    VehicleState,
)

logger = logging.getLogger(__name__)

STEP_S = 0.05
WHEELBASE_M = 2.7
MAX_WHEEL_ANGLE_RAD = 0.70      # 与控制器假设的方向盘到前轮转角比例一致
THROTTLE_ACCEL_MPS2 = 300.0
BRAKE_DECEL_MPS2 = 20.0
ROLLING_DRAG_MPS2 = 0.15
SPEED_DRAG_PER_MPS = 0.01
SPEED_CAP_MPS = 17.2 / 3.6      # 训练端实测持续限速

EGO_LENGTH_M = 4.6
EGO_WIDTH_M = 1.8
LANE_WIDTH_M = 3.5
PASS_OFFSET_M = 2.0 * LANE_WIDTH_M
ROAD_END_M = 320.0

# (id, 初始纵向位置, 横向位置, 初速度 km/h)
TRAFFIC = (
    (2, 95.0, 0.0, 8.0),       # 低速车道慢车
    (3, 195.0, 0.0, 9.0),
    (4, 70.0, LANE_WIDTH_M, 13.0),   # 普通车道
    (5, 165.0, LANE_WIDTH_M, 12.0),
    (6, 35.0, PASS_OFFSET_M, 21.0),  # 高速车道，比主车快
    (7, 235.0, PASS_OFFSET_M, 19.0),
)
VEHICLE_LENGTH_M = 4.5
VEHICLE_WIDTH_M = 1.8


def _straight_path(length_m: float = ROAD_END_M) -> PolylinePath:
    return PolylinePath([(0.0, 0.0), (length_m, 0.0)], "离线三车道直路")


def run_demo(settings: ComplexOvertakeSettings) -> int:
    path = _straight_path()
    logger.info(
        "离线演示：三车道直路 %.1f m，主车在低速车道，高速车道偏移 +%.2f m；"
        "前车速度 8~21 km/h，主车限速 %.1f km/h。",
        path.length_m, PASS_OFFSET_M, SPEED_CAP_MPS * 3.6,
    )
    result = _simulate(settings, path)
    if result is None:
        return 1
    passed = (
        result["peak_accel_mps2"] <= 5.0
        and not result["collision"]
        and result["finish_s"] <= settings.time_limit_s
        and result["final_offset_m"] <= 1.0
        and result["lower_passes"] >= 1
        and not result["low_lane_pass_violations"]
        and result["min_y_m"] >= -0.75
        and result["max_y_m"] <= PASS_OFFSET_M + 0.75
    )
    logger.info(
        "复杂路况超车演示：%.2f s 到达终点，最大横偏 %.3f m，终点横向偏移 %.3f m，"
        "并排最小横向净距 %.2f m，峰值 |a| %.2f m/s²，低速车道超越 %d 辆，"
        "违规超车 %d 次，横向范围 %+.2f~%+.2f m -> %s",
        result["finish_s"], result["max_lateral_m"], result["final_offset_m"],
        result["min_lateral_clearance_m"], result["peak_accel_mps2"],
        result["lower_passes"], result["low_lane_pass_violations"],
        result["min_y_m"], result["max_y_m"],
        "通过" if passed else "未通过",
    )
    return 0 if passed else 1


def _simulate(settings: ComplexOvertakeSettings,
              path: PolylinePath,
              traffic=TRAFFIC,
              speed_cap_mps: float = SPEED_CAP_MPS) -> dict | None:
    controller = ComplexOvertakeController(
        path, settings, pass_offset_m=PASS_OFFSET_M, return_offset_m=0.0,
    )
    x, y = path.points[0]
    yaw = 0.0
    speed = 0.0
    last_speed = 0.0
    peak_accel = 0.0
    max_lateral = 0.0
    min_y = max_y = y
    min_clearance = math.inf
    collision = False
    finish_s = None
    prev_stage = None
    stages: set[str] = set()
    vehicles = [
        {"id": vid, "x": station, "y": lateral,
         "speed": speed_kmh / 3.6, "length": VEHICLE_LENGTH_M,
         "width": VEHICLE_WIDTH_M}
        for vid, station, lateral, speed_kmh in traffic
    ]
    previous_gap = {
        vehicle["id"]: vehicle["x"] - x for vehicle in vehicles
    }
    lower_passes = 0
    low_lane_pass_violations = 0
    max_ticks = int((settings.time_limit_s + 10.0) / STEP_S)

    for tick in range(max_ticks + 1):
        elapsed = tick * STEP_S
        obstacles = tuple(
            ObservedVehicle(
                id=vehicle["id"], x=vehicle["x"], y=vehicle["y"],
                yaw_rad=0.0, vx_mps=vehicle["speed"], vy_mps=0.0,
                length_m=vehicle["length"], width_m=vehicle["width"],
            )
            for vehicle in vehicles
        )
        command = controller.update(
            VehicleState(x, y, yaw, speed, EGO_LENGTH_M, EGO_WIDTH_M),
            elapsed, STEP_S, obstacles,
        )
        max_lateral = max(max_lateral, abs(y))
        stages.add(command.stage)

        for vehicle in vehicles:
            longitudinal_overlap = abs(vehicle["x"] - x) < 0.5 * (
                EGO_LENGTH_M + vehicle["length"]
            )
            lateral_clearance = abs(vehicle["y"] - y) - 0.5 * (
                EGO_WIDTH_M + vehicle["width"]
            )
            if longitudinal_overlap:
                min_clearance = min(min_clearance, lateral_clearance)
                if lateral_clearance <= 0.0:
                    collision = True

        if command.stage != prev_stage:
            logger.info(
                "t=%5.2f s 阶段切换为「%s」，偏移 %+.2f m，剩余 %.1f m。",
                elapsed, command.stage, command.offset_m, command.remaining_m,
            )
            prev_stage = command.stage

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
        new_speed = max(0.0, min(speed_cap_mps,
                                speed + acceleration * STEP_S))
        peak_accel = max(peak_accel, abs(new_speed - last_speed) / STEP_S)
        last_speed = new_speed

        front_angle = -MAX_WHEEL_ANGLE_RAD * command.steering
        yaw += new_speed * math.tan(front_angle) / WHEELBASE_M * STEP_S
        x += new_speed * math.cos(yaw) * STEP_S
        y += new_speed * math.sin(yaw) * STEP_S
        speed = new_speed
        min_y, max_y = min(min_y, y), max(max_y, y)

        for vehicle in vehicles:
            vehicle["x"] += vehicle["speed"] * STEP_S
            if vehicle["y"] < PASS_OFFSET_M - 0.5 * LANE_WIDTH_M:
                gap = vehicle["x"] - x
                if previous_gap[vehicle["id"]] > 0.0 >= gap:
                    lower_passes += 1
                    if y < PASS_OFFSET_M - 0.6 * LANE_WIDTH_M:
                        low_lane_pass_violations += 1
                        logger.warning(
                            "t=%5.2f s 在横向 %+.2f m 超越车辆 %d，属于低速车道超车。",
                            elapsed, y, vehicle["id"],
                        )
                previous_gap[vehicle["id"]] = gap

        if tick % int(5.0 / STEP_S) == 0:
            logger.info(
                "t=%5.1f s | %-4s | %4.1f km/h | 剩余 %6.2f m | 横偏 %+5.2f m | "
                "目标偏移 %+4.2f m | 前车净距 %5.2f m | 目标 %4.1f km/h",
                elapsed, command.stage, speed * 3.6, command.remaining_m,
                command.lateral_m, command.offset_m,
                math.inf if command.lead_gap_m is None else command.lead_gap_m,
                command.target_speed_mps * 3.6,
            )

    if finish_s is None:
        logger.error("未在 %.1f s 内到达终点。", settings.time_limit_s)
        return None
    return {
        "finish_s": finish_s,
        "max_lateral_m": max_lateral,
        "final_offset_m": abs(y),
        "min_lateral_clearance_m": min_clearance,
        "peak_accel_mps2": peak_accel,
        "collision": collision,
        "lower_passes": lower_passes,
        "low_lane_pass_violations": low_lane_pass_violations,
        "stages": stages,
        "min_y_m": min_y,
        "max_y_m": max_y,
        "final_x_m": x,
        "final_y_m": y,
    }
