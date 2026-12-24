"""车辆跟随的纵向控制，低速采用限速行驶的滚动起步预设。"""

from ...core.longitudinal import ForwardPedalTracker, LaunchPedalTracker


class PedalTracker(LaunchPedalTracker, ForwardPedalTracker):
    """先处理低速滚动提速，常规跟随和制动沿用前进控制。"""

    # 跟随场景实跑中，约 0.005 的交接油门仍产生 5.49 m/s² 峰值。
    LOW_SPEED_THROTTLE_FLOOR = 0.0032
    LOW_SPEED_THROTTLE_MAX = 0.0040
    LOW_SPEED_RISE_PER_S = 0.0018
    ROLLING_ACCEL_GUARD_MPS2 = 2.2
    ROLLING_ACCEL_HARD_GUARD_MPS2 = 2.8
    ROLLING_FRAME_ACCEL_GUARD_MPS2 = 3.4
    ROLLING_GUARD_THROTTLE = 0.0028

    def recover_cruise(self, enabled: bool) -> None:
        if not enabled and self.recovery_rise_per_s:
            # 前车重新出现时，不能把无车巡航的累积油门带入跟车。
            self._clear_rolling_response()
        self.recovery_rise_per_s = 0.020 if enabled else 0.0

    def _in_low_speed_range(self, speed: float) -> bool:
        if self.recovery_rise_per_s and not self.ramp_active and speed >= 1.8:
            return False
        return super()._in_low_speed_range(speed)

    def _pedal_command(self, accel_des: float, speed: float, step_s: float,
                       brake_only: bool = False) -> tuple[float, float]:
        return super()._pedal_command(accel_des, speed, step_s,
                                      brake_only or self.pedal < 0.0)
