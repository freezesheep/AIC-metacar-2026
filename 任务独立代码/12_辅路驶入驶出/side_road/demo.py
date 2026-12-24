"""用二维简化车辆模型演示辅路驶入、驶出，不连接平台。

真实道路中心线由平台路线给出。离线演示用一条与主路平行的辅路：车辆
从右侧辅路出发，经平滑入口驶入主路，沿主路行驶一段后从平滑出口驶回
右侧辅路，打印完成时间、最大横向偏差、峰值纵向加速度和是否通过。
"""

import logging
import math

from .controller import (
    PolylinePath,
    SideRoadController,
    SideRoadSettings,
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

SIDE_ROAD_OFFSET_M = 8.0        # 辅路中心线相对主路中心线的横向偏移
ENTRY_START_M = 25.0            # 驶入过渡段起点
MERGE_LENGTH_M = 40.0           # 驶入/驶出过渡段的纵向长度
MAIN_START_M = ENTRY_START_M + MERGE_LENGTH_M
EXIT_START_M = 115.0
EXIT_END_M = EXIT_START_M + MERGE_LENGTH_M
ROAD_END_M = 170.0
SAMPLE_STEP_M = 1.0


def _smoothstep(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def _side_road_path() -> PolylinePath:
    """生成「辅路 → 主路 → 辅路」的离线参考线。"""
    points: list[tuple[float, float]] = []
    x = 0.0
    while x <= ROAD_END_M + 1e-9:
        if x < ENTRY_START_M:
            y = -SIDE_ROAD_OFFSET_M
        elif x < MAIN_START_M:
            blend = _smoothstep((x - ENTRY_START_M) / MERGE_LENGTH_M)
            y = -SIDE_ROAD_OFFSET_M * (1.0 - blend)
        elif x < EXIT_START_M:
            y = 0.0
        elif x < EXIT_END_M:
            blend = _smoothstep((x - EXIT_START_M) / MERGE_LENGTH_M)
            y = -SIDE_ROAD_OFFSET_M * blend
        else:
            y = -SIDE_ROAD_OFFSET_M
        points.append((x, y))
        x += SAMPLE_STEP_M
    return PolylinePath(points, "离线辅路")


def run_demo(settings: SideRoadSettings) -> int:
    path = _side_road_path()
    logger.info(
        "离线演示：辅路偏移 %.1f m，驶入段 %.1f~%.1f m，"
        "驶出段 %.1f~%.1f m，路径长度 %.2f m。",
        SIDE_ROAD_OFFSET_M, ENTRY_START_M, MAIN_START_M,
        EXIT_START_M, EXIT_END_M, path.length_m,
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
        "辅路驶入驶出演示：%.2f s 到达终点，最大横偏 %.3f m，"
        "终点误差 %.2f m，峰值 |a| %.2f m/s² -> %s",
        result["finish_s"], result["max_lateral_m"], end_error,
        result["peak_accel_mps2"], "通过" if passed else "未通过",
    )
    return 0 if passed else 1


def _simulate(settings: SideRoadSettings, path: PolylinePath) -> dict | None:
    controller = SideRoadController(path, settings)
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
