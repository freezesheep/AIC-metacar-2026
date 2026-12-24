"""辅路静止起步和低速滚动控制。"""

from ...core.launch import ProgressStart
from ...core.longitudinal import CalibratedForwardPedalTracker, ProgressLaunchPedalTracker


class SideRoadStart(ProgressStart):
    # 从踏板回显匹配开始观察，给驱动力留出建立时间，避免连续叠加补油。
    WINDOW_S = 0.50

    def update(self, *, progress_m, speed, target_speed, elapsed_s, drive_ready,
               throttle_echo=None):
        if self.last_time is None:
            self.origin_m = progress_m
        # 平台可能按千分位回显，例如下发 0.0044 后读到 0.0040。
        if throttle_echo and abs(throttle_echo - round(self.throttle, 3)) < 1e-7:
            throttle_echo = self.throttle
        phase = super().update(
            progress_m=progress_m, speed=speed, target_speed=target_speed,
            elapsed_s=elapsed_s, drive_ready=drive_ready, throttle_echo=throttle_echo,
        )
        # 回显滞后时不能叠加补油。若车身已持续前移，也不能一直等待回显。
        if (drive_ready and elapsed_s >= self.settle_until and speed >= 0.12
                and progress_m - self.origin_m >= 0.05):
            return None
        return phase


class PedalTracker(CalibratedForwardPedalTracker, ProgressLaunchPedalTracker):
    """带速进入沿用前进控制，静止时用车身位移确认起步并保留有效油门。"""

    START_THROTTLE = 0.0044
    MAX_START_THROTTLE = 0.0058
    LOW_SPEED_THROTTLE_FLOOR = 0.0033
    LOW_SPEED_THROTTLE_MAX = MAX_START_THROTTLE
    LOW_SPEED_RISE_PER_S = 0.0018

    def _new_standing_start(self):
        return SideRoadStart(self.START_THROTTLE, self.MAX_START_THROTTLE)

    def start_from_rest(self, *, progress_m, speed, target_speed, elapsed_s,
                        gear_echo, brake_echo, throttle_echo=None):
        if ((self.standing_start is not None or speed < 0.03)
                and min(target_speed, self.speed_ceiling_mps) > max(0.05, speed)
                and (gear_echo not in (None, "D") or max(brake_echo or 0., self.brake_echo) > 0.)):
            # 上一场景驻车或前车临时拦停后，从松刹完成的那一帧重新计时。
            self.standing_start = self._new_standing_start()
            return 0.0, "起步等待松刹"
        return super().start_from_rest(
            progress_m=progress_m, speed=speed, target_speed=target_speed, elapsed_s=elapsed_s,
            gear_echo=gear_echo, brake_echo=brake_echo, throttle_echo=throttle_echo,
        )
