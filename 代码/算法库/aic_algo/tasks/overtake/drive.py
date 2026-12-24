"""超车时连续调节维持车速的踏板，低速仍按起步标定控制。"""

from ...core.longitudinal import CurvePedalTracker


class PedalTracker(CurvePedalTracker):
    """按本任务起步日志标定静止油门和低速上限。"""

    START_THROTTLE = 0.0044
    MAX_START_THROTTLE = 0.0056
    LOW_SPEED_THROTTLE_FLOOR = 0.0032
    LOW_SPEED_THROTTLE_MAX = 0.0042

    def _pedal_command(self, accel_des, speed, step_s, brake_only=False):
        # 接近保速目标时提前消化踏板延迟，避免先超调再刹车。
        if (not brake_only and not self.emergency_braking and speed >= self.LOW_SPEED_RELEASE_MPS
                and 0.0 < self.last_target - speed < 1.0):
            accel_des = max(0.0, accel_des - 0.8 * max(0.0, self.accel_filtered))
        return super()._pedal_command(accel_des, speed, step_s, brake_only)
