"""用带静摩擦和踏板响应延迟的简化模型演示同一个控制器。"""

import logging
import math

from launch import LaunchSettings
from task01 import RunMetrics, StraightDrive

logger = logging.getLogger(__name__)


def run_demo(cruise_mps: float, settings: LaunchSettings) -> int:
    dt = 1.0 / 30.0
    drive = StraightDrive((0.0, 0.0), (50.0, 0.0), cruise_mps, settings)
    metrics = RunMetrics()
    x, y, yaw = 0.0, 0.20, math.radians(3.0)
    speed = throttle = brake = 0.0
    logger.info("离线模型 | 50 m 直道 | 静摩擦阈值 0.0076 | 踏板响应时间常数 0.15 s")
    for tick in range(60 * 30 + 1):
        time_s = tick * dt
        control = drive.update(x, y, yaw, speed, dt if tick else 0.0)
        metrics.update(time_s, speed, control)
        if control.remaining_m <= 0.0:
            logger.info("离线过线 %.2f s，横偏 %+.3f m。", time_s, control.cross_m)
            logger.info("%s", metrics.summary())
            return 0

        pedals = control.pedals
        throttle += (pedals.throttle - throttle) * dt / (0.15 + dt)
        brake += (pedals.brake - brake) * dt / (0.10 + dt)
        # 低速纵向增益较大，滚动后随速度逐渐降低。
        gain = 170.0 + 220.0 * math.exp(-speed / 0.65)
        accel = gain * throttle - (0.26 + 0.08 * speed) - 12.0 * brake
        if speed == 0.0 and throttle < 0.0076:
            accel = 0.0
        speed = max(0.0, speed + accel * dt)
        yaw += speed * math.tan(-0.45 * control.steering) / 2.7 * dt
        x += speed * math.cos(yaw) * dt
        y += speed * math.sin(yaw) * dt

    logger.error("离线模型 60 s 未过线。%s", metrics.summary())
    return 1
