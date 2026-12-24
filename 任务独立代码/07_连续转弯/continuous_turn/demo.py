"""用二维简化车辆模型演示连续转弯，不连接平台。

赛道的真实中心线由平台路线给出。离线演示用一条幅度 22 m、波长 110 m
的蛇形中心线模拟「多个曲率较大的转弯」，打印完成时间、最大横向偏差、
峰值纵向加速度和是否在时限内到达终点。
"""

import logging
import math

from .controller import (
    ContinuousTurnController,
    ContinuousTurnSettings,
    PolylinePath,
    VehicleState,
)

logger = logging.getLogger(__name__)

STEP_S = 0.05
WHEELBASE_M = 2.7
MAX_WHEEL_ANGLE_RAD = 0.70      # 与控制器假设的方向盘到前轮转角比例一致
# 训练端踏板增益远高于普通二维模型，取平台量级让 PedalTracker 在长赛道上稳定。
THROTTLE_ACCEL_MPS2 = 300.0
BRAKE_DECEL_MPS2 = 20.0
ROLLING_DRAG_MPS2 = 0.15
SPEED_DRAG_PER_MPS = 0.01

PATH_LENGTH_M = 240.0
PATH_AMPLITUDE_M = 22.0
PATH_WAVELENGTH_M = 110.0
PATH_SPACING_M = 0.5


def _serpentine_path() -> PolylinePath:
    """生成 x = A·sin(2πy/λ) 的蛇形中心线，y 从 0 到 PATH_LENGTH_M。"""
    points = []
    steps = int(PATH_LENGTH_M / PATH_SPACING_M)
    for index in range(steps + 1):
        y = index * PATH_SPACING_M
        x = PATH_AMPLITUDE_M * math.sin(2.0 * math.pi * y / PATH_WAVELENGTH_M)
        points.append((x, y))
    return PolylinePath(points, "离线蛇形赛道")


def run_demo(settings: ContinuousTurnSettings) -> int:
    path = _serpentine_path()
    peak_curvature = max(
        (abs(path.curvature_ahead(s, 3.0))
         for s in (index * 2.0 for index in range(int(path.length_m / 2.0) + 1))),
        default=0.0,
    )
    logger.info(
        "离线演示：蛇形赛道长度 %.2f m，幅度 %.1f m，波长 %.1f m，最大曲率 %.3f 1/m。",
        path.length_m, PATH_AMPLITUDE_M, PATH_WAVELENGTH_M, peak_curvature,
    )
    result = _simulate(settings, path)
    if result is None:
        return 1
    passed = (
        result["peak_accel_mps2"] <= 5.0
        and result["max_lateral_m"] <= 2.0
        and result["finish_s"] <= settings.time_limit_s
    )
    logger.info(
        "连续转弯演示：%.2f s 到达终点，最大横偏 %.3f m，峰值 |a| %.2f m/s² -> %s",
        result["finish_s"], result["max_lateral_m"],
        result["peak_accel_mps2"], "通过" if passed else "未通过",
    )
    return 0 if passed else 1


def _simulate(settings: ContinuousTurnSettings, path: PolylinePath) -> dict | None:
    controller = ContinuousTurnController(path, settings)
    x, y = path.points[0]
    yaw = math.atan2(
        path.points[1][1] - path.points[0][1],
        path.points[1][0] - path.points[0][0],
    )
    x += 0.30
    yaw += math.radians(2.0)
    speed = 0.0
    last_speed = 0.0
    peak_accel = 0.0
    max_lateral = 0.0
    finish_s = None
    max_ticks = int((settings.time_limit_s + 10.0) / STEP_S)

    for tick in range(max_ticks + 1):
        elapsed = tick * STEP_S
        command = controller.update(
            VehicleState(x, y, yaw, speed), elapsed, STEP_S
        )
        max_lateral = max(max_lateral, abs(command.lateral_m))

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
                "t=%5.1f s | %-10s | %4.1f km/h | 剩余 %6.2f m | 横偏 %+5.2f m | "
                "曲率 %.3f 1/m | 目标 %4.1f km/h",
                elapsed, command.phase, speed * 3.6, command.remaining_m,
                command.lateral_m, command.curvature_1pm,
                command.target_speed_mps * 3.6,
            )

    if finish_s is None:
        logger.error("未在 %.1f s 内到达终点。", settings.time_limit_s)
        return None
    return {
        "finish_s": finish_s,
        "max_lateral_m": max_lateral,
        "peak_accel_mps2": peak_accel,
    }
