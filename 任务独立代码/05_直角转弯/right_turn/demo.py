"""用二维简化车辆模型演示直角转弯，不连接平台。

演示同一份控制器在右转和左转两条 L 形赛道上运行，打印完成时间、最大横向
偏差、峰值纵向加速度和是否在时限内到达终点。几何路径由起点、终点和起始
航向按赛题 3 m 半径构造，因此也同时验证了几何兜底路径。
"""

import logging
import math

from .controller import PolylinePath, RightTurnController, TurnSettings, VehicleState

logger = logging.getLogger(__name__)

STEP_S = 0.05
WHEELBASE_M = 2.7
MAX_WHEEL_ANGLE_RAD = 0.80      # 方向盘 ±1 对应的前轮转角，略大于 3 m 弯所需
THROTTLE_ACCEL_MPS2 = 3.5
BRAKE_DECEL_MPS2 = 6.0
ROLLING_DRAG_MPS2 = 0.18
SPEED_DRAG_PER_MPS = 0.07

RIGHT_TURN_START = (0.0, 0.0)
RIGHT_TURN_END = (30.0, -30.0)
LEFT_TURN_START = (0.0, 0.0)
LEFT_TURN_END = (30.0, 30.0)
START_HEADING_RAD = 0.0


def run_demo(settings: TurnSettings, turn_radius_m: float) -> int:
    cases = (
        ("右转", RIGHT_TURN_START, RIGHT_TURN_END),
        ("左转", LEFT_TURN_START, LEFT_TURN_END),
    )
    all_passed = True
    for name, start, end in cases:
        path = PolylinePath.right_angle_fallback(
            start, end, START_HEADING_RAD, turn_radius_m
        )
        logger.info("离线演示：%s，路径长度 %.2f m，转弯半径 %.1f m。",
                    name, path.length_m, turn_radius_m)
        result = _simulate(settings, path)
        if result is None:
            all_passed = False
            continue
        passed = (
            result["peak_accel_mps2"] <= 5.0
            and result["max_lateral_m"] <= 2.0
            and result["finish_s"] is not None
            and result["finish_s"] <= settings.time_limit_s
        )
        all_passed = all_passed and passed
        logger.info(
            "%s演示：%.2f s 到达终点，最大横偏 %.3f m，峰值 |a| %.2f m/s² -> %s",
            name, result["finish_s"], result["max_lateral_m"],
            result["peak_accel_mps2"], "通过" if passed else "未通过",
        )
    return 0 if all_passed else 1


def _simulate(settings: TurnSettings, path: PolylinePath) -> dict | None:
    controller = RightTurnController(path, settings)
    x, y = path.points[0]
    yaw = math.atan2(
        path.points[1][1] - path.points[0][1],
        path.points[1][0] - path.points[0][0],
    )
    # 起步时给 0.3 m 横向偏差和 2° 航向偏差，检查纠偏能力。
    y += 0.30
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
