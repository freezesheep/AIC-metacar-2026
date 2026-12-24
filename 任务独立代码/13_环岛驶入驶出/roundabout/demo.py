"""用二维简化车辆模型演示环岛驶入、驶出，不连接平台。

真实环岛中心线由平台路线给出。离线演示用一座半径 12 m 的环岛：
车辆从南侧进口道驶入，右转进入环道，逆时针绕行 270° 后从西侧出口
驶出，打印完成时间、最大横向偏差、峰值纵向加速度和是否通过。
"""

import logging
import math

from .controller import (
    PolylinePath,
    RoundaboutController,
    RoundaboutSettings,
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

CIRCLE_CENTER = (110.0, 0.0)
CIRCLE_RADIUS_M = 12.0
ENTRY_RADIUS_M = 10.0
EXIT_RADIUS_M = 10.0
SAMPLE_SPACING_M = 0.5

ENTRY_START = (100.0, -60.0)
ENTRY_ARC_START = (100.0, -22.0)
EXIT_ARC_END = (88.0, -10.0)
ROAD_END = (40.0, -10.0)


def _append_line(points: list[tuple[float, float]],
                 start: tuple[float, float],
                 end: tuple[float, float]) -> None:
    length = math.hypot(end[0] - start[0], end[1] - start[1])
    steps = max(1, int(math.ceil(length / SAMPLE_SPACING_M)))
    for step in range(steps + 1):
        ratio = step / steps
        points.append((
            start[0] + (end[0] - start[0]) * ratio,
            start[1] + (end[1] - start[1]) * ratio,
        ))


def _append_arc(points: list[tuple[float, float]],
                center: tuple[float, float], radius_m: float,
                start_angle_rad: float, end_angle_rad: float) -> None:
    sweep = end_angle_rad - start_angle_rad
    steps = max(4, int(math.ceil(abs(sweep) * radius_m / SAMPLE_SPACING_M)))
    for step in range(steps + 1):
        angle = start_angle_rad + sweep * step / steps
        points.append((
            center[0] + radius_m * math.cos(angle),
            center[1] + radius_m * math.sin(angle),
        ))


def _roundabout_path() -> PolylinePath:
    """生成「南进口 → 右转进环 → 逆时针 270° → 西出口」的离线参考线。"""
    points: list[tuple[float, float]] = []
    _append_line(points, ENTRY_START, ENTRY_ARC_START)
    # 进口右转：圆心在进口道东侧，从 180° 顺时针转到 90°。
    _append_arc(points, (110.0, -22.0), ENTRY_RADIUS_M,
                math.pi, math.pi / 2.0)
    # 环道逆时针：从南侧 -90° 转到西侧 180°，共 270°。
    _append_arc(points, CIRCLE_CENTER, CIRCLE_RADIUS_M,
                -math.pi / 2.0, math.pi)
    # 出口右转：圆心在西侧，从 0° 顺时针转到 -90°。
    _append_arc(points, (88.0, 0.0), EXIT_RADIUS_M,
                0.0, -math.pi / 2.0)
    _append_line(points, EXIT_ARC_END, ROAD_END)
    return PolylinePath(points, "离线环岛")


def run_demo(settings: RoundaboutSettings) -> int:
    path = _roundabout_path()
    logger.info(
        "离线演示：环岛半径 %.1f m，进口/出口转弯半径 %.1f m，路径长度 %.2f m。",
        CIRCLE_RADIUS_M, ENTRY_RADIUS_M, path.length_m,
    )
    result = _simulate(settings, path)
    if result is None:
        return 1
    end_x, end_y = path.points[-1]
    end_error = math.hypot(result["final_x_m"] - end_x,
                           result["final_y_m"] - end_y)
    passed = (
        result["peak_accel_mps2"] <= 5.0
        and result["max_lateral_m"] <= 1.0
        and result["finish_s"] <= settings.time_limit_s
        and end_error <= 1.5
    )
    logger.info(
        "环岛驶入驶出演示：%.2f s 到达终点，最大横偏 %.3f m，"
        "终点误差 %.2f m，峰值 |a| %.2f m/s² -> %s",
        result["finish_s"], result["max_lateral_m"], end_error,
        result["peak_accel_mps2"], "通过" if passed else "未通过",
    )
    return 0 if passed else 1


def _simulate(settings: RoundaboutSettings, path: PolylinePath) -> dict | None:
    controller = RoundaboutController(path, settings)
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
