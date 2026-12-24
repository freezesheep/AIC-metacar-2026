"""用二维简化车辆模型演示跟车后的 5 m 中心距定点停车，不连接平台。"""

import logging
import math

from .controller import (
    EmergencyStopController,
    EmergencyStopSettings,
    ObservedVehicle,
    VehicleState,
)

logger = logging.getLogger(__name__)

STEP_S = 0.05
WHEELBASE_M = 2.7
EGO_LENGTH_M = 4.6
EGO_WIDTH_M = 1.8
THROTTLE_ACCEL = 3.5
BRAKE_DECEL = 6.0
ROLLING_DRAG_MPS2 = 0.18
SPEED_DRAG_PER_MPS = 0.06
COURSE_M = 200.0


def run_demo(settings: EmergencyStopSettings) -> int:
    result = _run_course(settings)
    return 0 if result is not None else 1


def _lead_speed(t: float) -> float:
    """前车：起步 → 巡航 → 2 m/s² 减速到停止。"""
    if t < 3.0:
        return 2.0 * t
    if t < 10.0:
        return 6.0
    if t < 13.0:
        return 6.0 - 2.0 * (t - 10.0)
    return 0.0


def _run_course(settings: EmergencyStopSettings) -> dict[str, float] | None:
    controller = EmergencyStopController((0.0, 0.0), (COURSE_M, 0.0), settings)

    x, y, yaw, speed = 0.0, 0.3, math.radians(-2.0), 0.0
    lead_x, lead_speed = 30.0, 0.0
    peak_accel = 0.0
    max_lateral = 0.0
    min_center_gap = math.inf
    min_bumper_gap = math.inf
    hold_done = None
    last_speed = 0.0

    for tick in range(int((settings.time_limit_s + 10.0) / STEP_S) + 1):
        elapsed = tick * STEP_S
        lead_speed = _lead_speed(elapsed)
        lead_x += lead_speed * STEP_S

        obstacles = (ObservedVehicle(
            id=1, x=lead_x, y=0.0, yaw_rad=0.0,
            vx_mps=lead_speed, vy_mps=0.0,
            length_m=EGO_LENGTH_M, width_m=EGO_WIDTH_M,
        ),)
        state = VehicleState(x, y, yaw, speed, EGO_LENGTH_M, EGO_WIDTH_M)
        command = controller.update(state, elapsed, STEP_S, obstacles)
        max_lateral = max(max_lateral, abs(command.lateral_m))
        if command.center_gap_m is not None:
            min_center_gap = min(min_center_gap, command.center_gap_m)
            min_bumper_gap = min(min_bumper_gap, command.bumper_gap_m)

        if tick % int(5.0 / STEP_S) == 0:
            logger.info(
                "t=%5.1f s | %-14s | 本车 %4.1f km/h | 前车 %4.1f km/h | "
                "中心距 %s m | 距停车点 %5.2f m | 停车误差 %s m | 保持 %4.2f s",
                elapsed, command.phase, speed * 3.6, lead_speed * 3.6,
                "—" if command.center_gap_m is None else f"{command.center_gap_m:5.2f}",
                command.remaining_m,
                "—" if command.stop_error_m is None else f"{command.stop_error_m:5.3f}",
                command.hold_elapsed_s,
            )

        if command.hold_elapsed_s >= settings.hold_time_s - 1e-9:
            hold_done = elapsed
            break
        if command.phase == "超时":
            break

        drag = ROLLING_DRAG_MPS2 + SPEED_DRAG_PER_MPS * speed
        if speed < 1e-6 and command.throttle * THROTTLE_ACCEL <= drag:
            drag = command.throttle * THROTTLE_ACCEL
        acceleration = THROTTLE_ACCEL * command.throttle - BRAKE_DECEL * command.brake - drag
        new_speed = max(0.0, speed + acceleration * STEP_S)
        frame_accel = (new_speed - last_speed) / STEP_S
        peak_accel = max(peak_accel, abs(frame_accel))
        last_speed = new_speed

        front_angle = -0.45 * command.steering
        yaw += new_speed * math.tan(front_angle) / WHEELBASE_M * STEP_S
        x += new_speed * math.cos(yaw) * STEP_S
        y += new_speed * math.sin(yaw) * STEP_S
        speed = new_speed

    if hold_done is None:
        logger.error("未在时限内完成 5 m 定点停车。")
        return None

    error = command.stop_error_m if command.stop_error_m is not None else abs(command.remaining_m)
    collision = min_bumper_gap < 0.2
    passed = error <= 0.20 and min_center_gap >= settings.stop_center_gap_m - 0.05 \
        and peak_accel <= 5.0 and not collision
    logger.info(
        "紧急停止演示：%.2f s 完成，停车误差 %.3f m，最小中心距 %.2f m，"
        "最小净距 %.2f m，最大横偏 %.3f m，峰值 |a| %.2f m/s²，碰撞 %s -> %s",
        hold_done, error, min_center_gap, min_bumper_gap, max_lateral,
        peak_accel, "是" if collision else "否", "通过" if passed else "未通过",
    )
    return {"error": error, "peak_accel": peak_accel, "hold_done": hold_done,
            "passed": passed} if passed else None
