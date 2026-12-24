"""用二维简化车辆模型演示限速行驶，不连接平台。

赛道为 120 m 直道，限速牌值 20 km/h。控制器尚未看到限速牌时按保守的
10 km/h 行驶，看到后把目标车速设为 19 km/h（比限速低 1 km/h），
并打印全程最大车速，检查是否越限。
"""

import logging
import math

from .controller import (
    PolylinePath,
    SpeedLimitController,
    SpeedLimitSettings,
    VehicleState,
)

logger = logging.getLogger(__name__)

STEP_S = 0.05
WHEELBASE_M = 2.7
MAX_WHEEL_ANGLE_RAD = 0.70      # 与控制器假设的方向盘到前轮转角比例一致
# 训练端踏板增益远高于普通二维模型，取平台量级让 PedalTracker 稳定。
THROTTLE_ACCEL_MPS2 = 300.0
BRAKE_DECEL_MPS2 = 20.0
ROLLING_DRAG_MPS2 = 0.15
SPEED_DRAG_PER_MPS = 0.01

PATH_LENGTH_M = 120.0
PATH_SPACING_M = 0.5
DEMO_LIMIT_KMH = 20.0


def _straight_path() -> PolylinePath:
    points = []
    steps = int(PATH_LENGTH_M / PATH_SPACING_M)
    for index in range(steps + 1):
        points.append((index * PATH_SPACING_M, 0.0))
    return PolylinePath(points, "离线直道")


def run_demo(settings: SpeedLimitSettings) -> int:
    path = _straight_path()
    logger.info("离线演示：直道长度 %.1f m，限速 %.1f km/h。",
                path.length_m, DEMO_LIMIT_KMH)
    result = _simulate(settings, path, DEMO_LIMIT_KMH)
    if result is None:
        return 1
    passed = (
        result["max_speed_kmh"] <= DEMO_LIMIT_KMH + 1e-6
        and result["peak_accel_mps2"] <= 5.0
        and result["max_lateral_m"] <= 2.0
        and result["finish_s"] <= settings.time_limit_s
    )
    logger.info(
        "限速行驶演示：%.2f s 到达终点，最大车速 %.2f km/h（限速 %.1f），"
        "最大横偏 %.3f m，峰值 |a| %.2f m/s² -> %s",
        result["finish_s"], result["max_speed_kmh"], DEMO_LIMIT_KMH,
        result["max_lateral_m"], result["peak_accel_mps2"],
        "通过" if passed else "未通过",
    )
    return 0 if passed else 1


def _simulate(settings: SpeedLimitSettings, path: PolylinePath,
              limit_kmh: float) -> dict | None:
    controller = SpeedLimitController(path, settings)
    controller.set_speed_limit(limit_kmh)

    x, y = path.points[0]
    yaw = math.atan2(
        path.points[1][1] - path.points[0][1],
        path.points[1][0] - path.points[0][0],
    )
    y += 0.30
    yaw += math.radians(2.0)
    speed = 0.0
    last_speed = 0.0
    peak_accel = 0.0
    max_lateral = 0.0
    max_speed = 0.0
    finish_s = None
    max_ticks = int((settings.time_limit_s + 10.0) / STEP_S)

    for tick in range(max_ticks + 1):
        elapsed = tick * STEP_S
        command = controller.update(
            VehicleState(x, y, yaw, speed), elapsed, STEP_S
        )
        max_lateral = max(max_lateral, abs(command.lateral_m))
        max_speed = max(max_speed, speed)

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

        if tick % int(5.0 / STEP_S) == 0:
            logger.info(
                "t=%5.1f s | %-8s | %5.2f km/h | 剩余 %6.2f m | 横偏 %+5.2f m | "
                "目标 %5.2f km/h | 限速 %.1f km/h",
                elapsed, command.phase, speed * 3.6, command.remaining_m,
                command.lateral_m, command.target_speed_mps * 3.6, limit_kmh,
            )

    if finish_s is None:
        logger.error("未在 %.1f s 内到达终点。", settings.time_limit_s)
        return None
    return {
        "finish_s": finish_s,
        "max_lateral_m": max_lateral,
        "peak_accel_mps2": peak_accel,
        "max_speed_kmh": max_speed * 3.6,
    }
