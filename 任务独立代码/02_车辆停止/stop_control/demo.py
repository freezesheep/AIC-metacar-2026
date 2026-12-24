"""用二维简化车辆模型演示停车控制，不连接任何平台。"""

import logging
import math

from .controller import StopController, StopSettings, VehicleState

logger = logging.getLogger(__name__)

STEP_S = 0.05
WHEELBASE_M = 2.7
THROTTLE_ACCEL = 3.5      # 简化模型：1 单位油门的加速度，m/s²
BRAKE_DECEL = 6.0         # 简化模型：1 单位刹车的减速度，m/s²
ROLLING_DRAG_MPS2 = 0.18  # 滚动阻力
SPEED_DRAG_PER_MPS = 0.06 # 随速度增加的阻力系数


def run_demo(settings: StopSettings) -> int:
    all_passed = True
    for distance_m in (20.0, 50.0, 95.0):
        result = _run_course(distance_m, settings)
        if result is None:
            all_passed = False
    logger.info("离线演示完成：%s", "全部达标" if all_passed else "存在未达标项")
    return 0 if all_passed else 1


def _run_course(distance_m: float, settings: StopSettings) -> dict[str, float] | None:
    controller = StopController((0.0, 0.0), (distance_m, 0.0), settings)

    # 从中心线左侧 0.45 m、航向偏右 4° 出发，验证横向修正。
    x, y = 0.0, 0.45
    yaw = math.radians(-4.0)
    speed = 0.0
    peak_accel = 0.0
    max_cross = 0.0
    stopped_at = None
    last_speed = 0.0

    for tick in range(int((settings.time_limit_s + settings.hold_time_s) / STEP_S) + 1):
        elapsed = tick * STEP_S
        command = controller.update(VehicleState(x, y, yaw, speed), elapsed, STEP_S)
        max_cross = max(max_cross, abs(command.cross_track_m))

        if command.phase == "保持" and stopped_at is None:
            stopped_at = elapsed
        if command.hold_elapsed_s >= settings.hold_time_s - 1e-9:
            error = command.stop_error_m if command.stop_error_m is not None else abs(command.remaining_m)
            passed = error <= 0.20 and peak_accel <= 5.0
            logger.info(
                "%5.1f m 赛道：%.2f s 停稳，保持 %.2f s，停车误差 %.3f m，"
                "最大/末段横偏 %.3f/%.3f m，峰值 |a| %.2f m/s² -> %s",
                distance_m, stopped_at or elapsed, command.hold_elapsed_s, error,
                max_cross, abs(command.cross_track_m), peak_accel,
                "通过" if passed else "未通过",
            )
            return {"error": error, "peak_accel": peak_accel} if passed else None
        if command.phase == "超时":
            break

        drag = ROLLING_DRAG_MPS2 + SPEED_DRAG_PER_MPS * speed
        if speed < 1e-6 and command.throttle * THROTTLE_ACCEL <= drag:
            drag = command.throttle * THROTTLE_ACCEL  # 静止时不产生负速度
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

    logger.error("%5.1f m 赛道：未在时限内完成停车。", distance_m)
    return None
