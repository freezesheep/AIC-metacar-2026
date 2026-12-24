"""用二维简化车辆模型演示车辆变道，不连接平台。

真实变道中心线由平台路线给出。离线演示用一条双车道直路：主车从
右车道起点出发，在末段平滑横移到左车道终点，打印完成时间、最大横向
偏差、峰值纵向加速度和是否在时限内到达终点。
"""

import logging
import math

from .controller import (
    PolylinePath,
    LaneChangeController,
    LaneChangeSettings,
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

ROAD_LENGTH_M = 110.0
LANE_WIDTH_M = 3.5
FINISH_STATION_M = 100.0
TRANSITION_LENGTH_M = 40.0


def _lane_change_path() -> PolylinePath:
    """生成双车道变道路径：原车道沿 +x，末段横移到左侧相邻车道。"""
    route = [(0.0, 0.0), (ROAD_LENGTH_M, 0.0)]
    start = (0.0, 0.0)
    end = (FINISH_STATION_M, LANE_WIDTH_M)
    return PolylinePath.from_lane_change(
        route, start, end, TRANSITION_LENGTH_M,
    )


def run_demo(settings: LaneChangeSettings) -> int:
    path = _lane_change_path()
    logger.info(
        "离线演示：双车道直路，车道宽 %.1f m，变道段 %.1f m，路径长度 %.2f m。",
        LANE_WIDTH_M, TRANSITION_LENGTH_M, path.length_m,
    )
    result = _simulate(settings, path)
    if result is None:
        return 1
    passed = (
        result["peak_accel_mps2"] <= 5.0
        and result["max_lateral_m"] <= 0.6
        and result["finish_s"] <= settings.time_limit_s
        and abs(result["final_lateral_offset_m"] - LANE_WIDTH_M) <= 0.3
    )
    logger.info(
        "车辆变道演示：%.2f s 到达终点，最大横偏 %.3f m，"
        "最终横向位移 %.2f m，峰值 |a| %.2f m/s² -> %s",
        result["finish_s"], result["max_lateral_m"],
        result["final_lateral_offset_m"], result["peak_accel_mps2"],
        "通过" if passed else "未通过",
    )
    return 0 if passed else 1


def _simulate(settings: LaneChangeSettings, path: PolylinePath) -> dict | None:
    controller = LaneChangeController(path, settings)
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
        "final_lateral_offset_m": y,
        "peak_accel_mps2": peak_accel,
    }
