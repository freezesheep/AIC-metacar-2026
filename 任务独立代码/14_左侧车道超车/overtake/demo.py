"""用二维简化车辆模型演示左侧车道超车，不连接平台。

场景是一条 220 m 的双车道直路：主车在右侧车道，约 40 m 前方有一辆
以 10 km/h 匀速行驶的前车。主车加速接近，在左侧车道空闲时平滑横移，
保持左道超越前车，再回到右侧车道通过终点。
"""

import logging
import math

from .controller import (
    ObservedVehicle,
    OvertakeController,
    OvertakeSettings,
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

EGO_LENGTH_M = 4.6
EGO_WIDTH_M = 1.8
LEAD_LENGTH_M = 4.5
LEAD_WIDTH_M = 1.8
LEAD_START_STATION_M = 40.0
LEAD_SPEED_MPS = 10.0 / 3.6
ROAD_END_M = 220.0


def _straight_path(length_m: float = ROAD_END_M) -> PolylinePath:
    return PolylinePath([(0.0, 0.0), (length_m, 0.0)], "离线双车道直路")


def run_demo(settings: OvertakeSettings) -> int:
    path = _straight_path()
    logger.info(
        "离线演示：双车道直路 %.1f m，前车位于 %.1f m、以 %.1f km/h 匀速行驶，"
        "车道宽 %.1f m，变道长度 %.1f m。",
        path.length_m, LEAD_START_STATION_M, LEAD_SPEED_MPS * 3.6,
        settings.lane_width_m, settings.lane_change_length_m,
    )
    result = _simulate(settings, path)
    if result is None:
        return 1
    end_x, end_y = path.points[-1]
    end_error = math.hypot(result["final_x_m"] - end_x,
                           result["final_y_m"] - end_y)
    passed = (
        result["peak_accel_mps2"] <= 5.0
        and not result["collision"]
        and result["finish_s"] <= settings.time_limit_s
        and result["final_offset_m"] <= 0.35
        and result["lead_passed"]
        and end_error <= 1.5
    )
    logger.info(
        "左侧车道超车演示：%.2f s 到达终点，最大横偏 %.3f m，终点横向偏移 %.3f m，"
        "并排最小横向净距 %.2f m，峰值 |a| %.2f m/s²，前车已超越 %s -> %s",
        result["finish_s"], result["max_lateral_m"], result["final_offset_m"],
        result["min_lateral_clearance_m"], result["peak_accel_mps2"],
        "是" if result["lead_passed"] else "否", "通过" if passed else "未通过",
    )
    return 0 if passed else 1


def _simulate(settings: OvertakeSettings, path: PolylinePath) -> dict | None:
    controller = OvertakeController(path, settings)
    x, y = path.points[0]
    yaw = 0.0
    speed = 0.0
    last_speed = 0.0
    lead_x = LEAD_START_STATION_M
    peak_accel = 0.0
    max_lateral = 0.0
    min_clearance = math.inf
    min_follow_gap = math.inf
    collision = False
    finish_s = None
    prev_stage = None
    max_ticks = int((settings.time_limit_s + 10.0) / STEP_S)

    for tick in range(max_ticks + 1):
        elapsed = tick * STEP_S
        lead = ObservedVehicle(
            id=2, x=lead_x, y=0.0, yaw_rad=0.0,
            vx_mps=LEAD_SPEED_MPS, vy_mps=0.0,
            length_m=LEAD_LENGTH_M, width_m=LEAD_WIDTH_M,
        )
        command = controller.update(
            VehicleState(x, y, yaw, speed, EGO_LENGTH_M, EGO_WIDTH_M),
            elapsed, STEP_S, (lead,),
        )
        max_lateral = max(max_lateral, abs(command.lateral_m))

        longitudinal_overlap = abs(lead_x - x) < 0.5 * (EGO_LENGTH_M + LEAD_LENGTH_M)
        lateral_clearance = abs(y) - 0.5 * (EGO_WIDTH_M + LEAD_WIDTH_M)
        if longitudinal_overlap:
            min_clearance = min(min_clearance, lateral_clearance)
            if lateral_clearance <= 0.0:
                collision = True
        if command.stage in ("跟车", "变道") and lead_x > x:
            min_follow_gap = min(
                min_follow_gap,
                lead_x - x - 0.5 * (EGO_LENGTH_M + LEAD_LENGTH_M),
            )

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
        new_speed = max(0.0, speed + acceleration * STEP_S)
        peak_accel = max(peak_accel, abs(new_speed - last_speed) / STEP_S)
        last_speed = new_speed

        front_angle = -MAX_WHEEL_ANGLE_RAD * command.steering
        yaw += new_speed * math.tan(front_angle) / WHEELBASE_M * STEP_S
        x += new_speed * math.cos(yaw) * STEP_S
        y += new_speed * math.sin(yaw) * STEP_S
        speed = new_speed
        lead_x += LEAD_SPEED_MPS * STEP_S

        if tick % int(5.0 / STEP_S) == 0:
            logger.info(
                "t=%5.1f s | %-4s | %4.1f km/h | 剩余 %6.2f m | 横偏 %+5.2f m | "
                "目标偏移 %+4.2f m | 目标 %4.1f km/h",
                elapsed, command.stage, speed * 3.6, command.remaining_m,
                command.lateral_m, command.offset_m,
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
        "min_follow_gap_m": min_follow_gap,
        "peak_accel_mps2": peak_accel,
        "collision": collision,
        "lead_passed": lead_x < x - 5.0,
        "final_x_m": x,
        "final_y_m": y,
    }
