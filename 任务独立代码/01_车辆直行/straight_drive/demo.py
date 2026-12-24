"""用二维简化车辆模型演示直行控制，不连接任何平台。"""

import logging
import math

from .controller import DriveSettings, StraightController, VehicleState

logger = logging.getLogger(__name__)


# 训练平台踏板增益远高于普通二维模型；与任务 05/11/27 的离线模型保持同一量级，
# 才能验证 PedalTracker 在未知高增益下的起步探测和加速度闭环。
THROTTLE_ACCEL_MPS2 = 300.0
BRAKE_DECEL_MPS2 = 20.0
ROLLING_DRAG_MPS2 = 0.15
SPEED_DRAG_PER_MPS = 0.01


def run_demo(settings: DriveSettings) -> int:
    step_s = 0.05
    wheelbase_m = 2.7
    course_angle = math.radians(30.0)
    end = (120.0 * math.cos(course_angle), 120.0 * math.sin(course_angle))
    controller = StraightController((0.0, 0.0), end, settings)

    # 从中心线左侧 0.45 m 出发，航向初始偏差 4°。
    x = -0.45 * math.sin(course_angle)
    y = 0.45 * math.cos(course_angle)
    yaw = course_angle + math.radians(4.0)
    speed = 0.0
    peak_accel = max_cross_track = 0.0
    logger.info("离线演示：120 m 直道，初始横向偏差 0.45 m。")

    for tick in range(int(settings.time_limit_s / step_s) + 1):
        elapsed = tick * step_s
        command = controller.update(VehicleState(x, y, yaw, speed), elapsed, step_s)
        max_cross_track = max(max_cross_track, abs(command.cross_track_m))
        if command.remaining_m <= 0.0:
            logger.info(
                "离线过线：%.2f s，过线横偏 %+.3f m，最大横偏 %.3f m，峰值加减速度 %.2f m/s²。",
                elapsed, command.cross_track_m, max_cross_track, peak_accel,
            )
            return 0
        if command.mode == "超时":
            break

        drag = ROLLING_DRAG_MPS2 + SPEED_DRAG_PER_MPS * speed
        if speed < 1e-6 and command.throttle * THROTTLE_ACCEL_MPS2 <= drag:
            drag = command.throttle * THROTTLE_ACCEL_MPS2
        acceleration = (THROTTLE_ACCEL_MPS2 * command.throttle
                        - BRAKE_DECEL_MPS2 * command.brake - drag)
        new_speed = max(0.0, speed + acceleration * step_s)
        peak_accel = max(peak_accel, abs(new_speed - speed) / step_s)
        front_angle = -0.45 * command.steering
        yaw += new_speed * math.tan(front_angle) / wheelbase_m * step_s
        x += new_speed * math.cos(yaw) * step_s
        y += new_speed * math.sin(yaw) * step_s
        speed = new_speed

    logger.error("离线模型未在 %.1f s 内过线。", settings.time_limit_s)
    return 1
