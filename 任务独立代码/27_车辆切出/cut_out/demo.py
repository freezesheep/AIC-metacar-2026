"""用二维简化车辆模型演示车辆切出，不连接平台。

真实道路中心线由平台路线给出。离线演示用一条「起始道路 → 90° 切出弯 →
新道路」的路线：车辆先沿起始道路直行，再经半径 30 m 的切出弯驶入另一条
道路，终点在新道路上，打印完成时间、最大横向偏差、峰值纵向加速度和是否
通过。
"""

import logging
import math

from .controller import (
    PolylinePath,
    CutOutController,
    CutOutSettings,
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

MAIN_ROAD_LENGTH_M = 100.0      # 起始道路直线段长度
EXIT_RADIUS_M = 30.0            # 90° 切出弯半径
EXIT_STRAIGHT_M = 40.0          # 切出后新道路直线段长度
SAMPLE_STEP_M = 1.0


def _cut_out_path() -> PolylinePath:
    """生成「起始道路 → 切出弯 → 新道路」的离线参考线。"""
    points: list[tuple[float, float]] = []
    x = 0.0
    while x < MAIN_ROAD_LENGTH_M - 1e-9:
        points.append((x, 0.0))
        x += SAMPLE_STEP_M
    arc_count = max(1, math.ceil(EXIT_RADIUS_M * math.pi / 2.0 / SAMPLE_STEP_M))
    for index in range(arc_count + 1):
        angle = (math.pi / 2.0) * index / arc_count
        points.append((
            MAIN_ROAD_LENGTH_M + EXIT_RADIUS_M * math.sin(angle),
            EXIT_RADIUS_M * (1.0 - math.cos(angle)),
        ))
    straight_count = max(1, math.ceil(EXIT_STRAIGHT_M / SAMPLE_STEP_M))
    for index in range(1, straight_count + 1):
        points.append((
            MAIN_ROAD_LENGTH_M + EXIT_RADIUS_M,
            EXIT_RADIUS_M + EXIT_STRAIGHT_M * index / straight_count,
        ))
    return PolylinePath(points, "离线切出")


def run_demo(settings: CutOutSettings) -> int:
    path = _cut_out_path()
    logger.info(
        "离线演示：起始道路 %.1f m → 半径 %.1f m、90° 切出弯 → 新道路 %.1f m，"
        "路径长度 %.2f m。",
        MAIN_ROAD_LENGTH_M, EXIT_RADIUS_M, EXIT_STRAIGHT_M, path.length_m,
    )
    result = _simulate(settings, path)
    if result is None:
        return 1
    end_x, end_y = path.points[-1]
    end_error = math.hypot(result["final_x_m"] - end_x,
                           result["final_y_m"] - end_y)
    passed = (
        result["peak_accel_mps2"] <= 5.0
        and result["max_lateral_m"] <= 0.8
        and result["finish_s"] <= settings.time_limit_s
        and end_error <= 1.0
    )
    logger.info(
        "车辆切出演示：%.2f s 到达终点，最大横偏 %.3f m，"
        "终点误差 %.2f m，峰值 |a| %.2f m/s² -> %s",
        result["finish_s"], result["max_lateral_m"], end_error,
        result["peak_accel_mps2"], "通过" if passed else "未通过",
    )
    return 0 if passed else 1


def _simulate(settings: CutOutSettings, path: PolylinePath) -> dict | None:
    controller = CutOutController(path, settings)
    x, y = path.points[0]
    yaw = math.atan2(
        path.points[1][1] - path.points[0][1],
        path.points[1][0] - path.points[0][0],
    )
    x += 0.30
    y += 0.10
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
        "final_x_m": x,
        "final_y_m": y,
    }
