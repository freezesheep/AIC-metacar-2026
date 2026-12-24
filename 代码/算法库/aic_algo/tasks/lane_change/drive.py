"""变道起步沿用平路标定，带速接管时逐帧跟踪加速度。"""

from ...core.bend_drive import BendPedalTracker
from ...core.launch import LoadAwareStart


class PedalTracker(BendPedalTracker):
    """变道中的滚动补偿和滑停恢复共用弯道控制，保留本任务的起步标定。"""

    START_THROTTLE = 0.0044
    MAX_START_THROTTLE = 0.0056
    RESTART_MAX = 0.030  # 仅在确认踏板已执行、车辆仍未前移时按观察窗逐步探测
    ROLLING_HANDOFF_MPS = 0.35
    LOW_SPEED_THROTTLE_FLOOR = 0.0032
    LOW_SPEED_THROTTLE_MAX = 0.0042

    def __init__(self):
        super().__init__()
        self.limit_since = None
        self.retry_after = None

    @property
    def throttle_echo(self):
        return self.applied_throttle

    @throttle_echo.setter
    def throttle_echo(self, value):
        self.applied_throttle = value

    def _new_standing_start(self):
        return LoadAwareStart(self.START_THROTTLE, self.MAX_START_THROTTLE)

    _new_restart = _new_standing_start

    def start_from_rest(self, *, progress_m, speed, target_speed, elapsed_s,
                        gear_echo, brake_echo, throttle_echo=None):
        requested = min(target_speed, self.speed_ceiling_mps) > 0.05
        if self.retry_after is not None:
            if (requested and speed < 0.03 and
                    (elapsed_s < self.retry_after or throttle_echo is None or throttle_echo > 0.001)):
                return 0., "变道重启等待松油"
            self.retry_after = None
        start = super().start_from_rest(
            progress_m=progress_m, speed=speed, target_speed=target_speed, elapsed_s=elapsed_s,
            gear_echo=gear_echo, brake_echo=brake_echo, throttle_echo=throttle_echo,
        )
        if (start is None or start[0] < self.RESTART_MAX or speed >= 0.03
                or throttle_echo is None or abs(throttle_echo - self.RESTART_MAX) > 1e-7):
            self.limit_since = None
        elif self.limit_since is None:
            self.limit_since = elapsed_s
        elif elapsed_s - self.limit_since >= 1.2:
            # 已确认上限开度持续生效，仍无响应时先卸载，重新从小油门试探。
            self.resync(0., speed)
            self.standing_start = self._new_restart()
            self.limit_since = None
            self.retry_after = elapsed_s + 0.60
            return 0., "变道重启等待松油"
        return start

    def _set_start_limit(self, probe, speed, target_speed, gear_echo, brake_echo, throttle_echo):
        # 保持原首脚开度。额外补油要求当前踏板已经生效，缺少回显不能累加。
        allowed = (gear_echo == "D" and not brake_echo and not self.brake_echo
                   and min(target_speed, self.speed_ceiling_mps) >= 1.0 and throttle_echo is not None)
        if not allowed:
            probe.ceiling = self.MAX_START_THROTTLE
            probe.throttle = min(probe.throttle, probe.ceiling)
        elif speed < 0.03 and probe.throttle >= self.MAX_START_THROTTLE and throttle_echo == probe.throttle:
            probe.ceiling = self.RESTART_MAX
        else:
            probe.ceiling = max(self.MAX_START_THROTTLE, probe.throttle)

    def _in_low_speed_range(self, speed: float) -> bool:
        # 前一元素减速后常以零油门交接。车还在走，就不能随车速降低而退回静止起步上限。
        if speed >= self.ROLLING_HANDOFF_MPS:
            self.reached_cruise_speed = True
        return super()._in_low_speed_range(speed)

    def _rolling_throttle_limits(self, rolling, blend):
        ceiling, rise = super()._rolling_throttle_limits(rolling, blend)
        # 出现持续前移后承接刚刚克服阻力的油门，防止起步完成的下一帧就滑停。
        if (self.rolling_window_speed is not None and self.last_speed >= 0.025
                and self.road_target_speed_mps > self.last_speed + 0.35):
            ceiling = max(ceiling, self.RESTART_MAX)
            if self.accel_filtered < -0.08:
                rise = max(rise, 0.007)
        return ceiling, rise

    def _drive_response_blend(self, speed: float) -> float:
        # 环岛出弯后可能仍处在高挡。只有回显也证实在用较大踏板，
        # 才逐渐放开补油速度，避免按低挡静止起步的响应等车速上升。
        blend = super()._drive_response_blend(speed)
        if not self.reached_cruise_speed or self.ramp_active or self.throttle_echo is None:
            return blend
        applied = min(self.pedal, self.throttle_echo)
        return max(blend, min(1.0, (applied - 0.012) / 0.014))

    def _apply_pedal(self, target, step_s, *, slew_per_s=None):
        if (target > 0.0 and 0.055 <= self.last_speed < 1.8 and not self.emergency_braking
                and self.road_target_speed_mps > self.last_speed + 0.35
                and self.accel_filtered < -0.10 and self.rolling_frame_accel < 0.0):
            # 低速掉速时按实测反馈补偿，下一窗口从同一开度继续调整。
            target = max(target, min(self.RESTART_MAX, self.pedal + 0.012 * step_s))
            if self.throttle_echo is not None:
                target = min(target, max(self.pedal, self.throttle_echo + 0.002))
            if self.rolling_window_speed is not None:
                self.rolling_pedal = max(self.rolling_pedal, target)
        if self.throttle_echo is not None and target > max(0.0, self.pedal):
            # 低速限制未执行的增量，高速留出维持车速所需的踏板量。
            allowance = 0.012 + 0.018 * super()._drive_response_blend(self.last_speed)
            target = min(target, max(self.pedal, self.throttle_echo + allowance))
        return super()._apply_pedal(target, step_s, slew_per_s=slew_per_s)
