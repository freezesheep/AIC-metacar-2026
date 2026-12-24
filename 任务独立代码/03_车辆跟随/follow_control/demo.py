"""用二维简化车辆模型演示同车道跟随，不连接任何平台。"""

import logging
import math

from .controller import FollowController, FollowSettings, ObservedVehicle, VehicleState

logger = logging.getLogger(__name__)

STEP_S = 0.05
WHEELBASE_M = 2.7
EGO_LENGTH_M = 4.6
EGO_WIDTH_M = 1.8
THROTTLE_ACCEL = 3.5
BRAKE_DECEL = 6.0
ROLLING_DRAG_MPS2 = 0.18
SPEED_DRAG_PER_MPS = 0.06
COURSE_M = 120.0


def run_demo(settings: FollowSettings) -> int:
    result = _run_course(settings)
    if result is None:
        return 1
    return 0 if result["passed"] else 1


def _lead_speed(t: float) -> float:
    """前车速度曲线：起步、巡航、减速、再加速驶离。"""
    if t < 3.0:
        return 1.2 * t
    if t < 8.0:
        return 3.6
    if t < 12.0:
        return 3.6 - 0.4 * (t - 8.0)
    if t < 16.0:
        return 2.0
    if t < 20.0:
        return 2.0 + 0.5 * (t - 16.0)
    return 4.0


def _run_course(settings: FollowSettings) -> dict[str, float | bool] | None:
    controller = FollowController((0.0, 0.0), (COURSE_M, 0.0), settings)

    x, y, yaw, speed = 0.0, 0.3, math.radians(-2.0), 0.0
    lead_x, lead_speed = 12.0, 0.0
    peak_accel = 0.0
    max_lateral = 0.0
    min_gap = math.inf
    finish_time = None
    last_speed = 0.0
    collision = False

    for tick in range(int((settings.time_limit_s + 5.0) / STEP_S) + 1):
        elapsed = tick * STEP_S
        lead_speed = _lead_speed(elapsed)
        lead_x += lead_speed * STEP_S

        obstacles = []
        if lead_x <= COURSE_M + 10.0:
            obstacles.append(ObservedVehicle(
                id=1, x=lead_x, y=0.0, yaw_rad=0.0,
                vx_mps=lead_speed, vy_mps=0.0,
                length_m=EGO_LENGTH_M, width_m=EGO_WIDTH_M,
            ))
        # 相邻车道的静止车，用于验证同车道筛选。
        obstacles.append(ObservedVehicle(
            id=2, x=30.0, y=3.6, yaw_rad=0.0, vx_mps=0.0, vy_mps=0.0,
            length_m=EGO_LENGTH_M, width_m=EGO_WIDTH_M,
        ))

        state = VehicleState(x, y, yaw, speed, EGO_LENGTH_M, EGO_WIDTH_M)
        command = controller.update(state, elapsed, STEP_S, tuple(obstacles))
        max_lateral = max(max_lateral, abs(command.lateral_m))
        if command.bumper_gap_m is not None:
            # 起步阶段主车尚未移动，初始间距不代表跟随效果，从 2 s 后统计。
            if elapsed >= 2.0:
                min_gap = min(min_gap, command.bumper_gap_m)
            if command.bumper_gap_m < 0.2:
                collision = True

        if tick % int(5.0 / STEP_S) == 0:
            logger.info(
                "t=%5.1f s | %-12s | 本车 %4.1f km/h | 净距 %s m | 前车 %4.1f km/h | "
                "目标 %4.1f km/h | 横偏 %+.2f m",
                elapsed, command.phase, speed * 3.6,
                "—" if command.bumper_gap_m is None else f"{command.bumper_gap_m:4.2f}",
                lead_speed * 3.6, command.target_speed_mps * 3.6, command.lateral_m,
            )

        if finish_time is None and x >= COURSE_M:
            finish_time = elapsed
            logger.info(
                "过终点：%.2f s，前车 %s，当前净距 %s",
                elapsed, "已驶离" if lead_x > COURSE_M + 10.0 else "仍在场",
                "—" if command.bumper_gap_m is None else f"{command.bumper_gap_m:.2f} m",
            )
        if finish_time is not None and elapsed - finish_time >= 4.0:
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

    if finish_time is None:
        logger.error("未在 %.0f s 内到达终点，最小净距 %.2f m。",
                     settings.time_limit_s, min_gap)
        return None
    passed = min_gap >= settings.min_bumper_gap_m and peak_accel <= 5.0 and not collision
    logger.info(
        "跟随演示：%.2f s 过终点，最小净距 %.2f m，最大横偏 %.3f m，"
        "峰值 |a| %.2f m/s²，碰撞 %s -> %s",
        finish_time, min_gap, max_lateral, peak_accel, "是" if collision else "否",
        "通过" if passed else "未通过",
    )
    return {
        "finish_time": finish_time, "min_gap": min_gap,
        "peak_accel": peak_accel, "passed": passed,
    }
