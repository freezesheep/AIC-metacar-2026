"""环岛的纵向控制。"""

from ...core.bend_drive import BendPedalTracker
from ...core.longitudinal import CalibratedLaunchPedalTracker, ForwardPedalTracker


class PedalTracker(BendPedalTracker, ForwardPedalTracker):
    """按环岛实测巡航油门初始化滚动补偿。"""

    START_THROTTLE = 0.0056
    MAX_START_THROTTLE = 0.0060
    LOW_SPEED_THROTTLE_FLOOR = 0.0034
    LOW_SPEED_THROTTLE_MAX = 0.0045
    RESTART_PEDAL_MAX = MAX_START_THROTTLE
    RECOVER_SLOW_ROLL = True
    PROBE_WINDOW_DRIFT_M = 0.003

    _ROLLING_SEED = 0.025
    ROLLING_HANDOFF_MPS = 1.8
    recovery_rise_per_s = 0.022

    def __init__(self) -> None:
        super().__init__()
        self.first_pedal = True
        self.curve_feedback = False

    def _pedal_command(self, accel_des, speed, step_s, brake_only=False):
        # 首帧接续实测底油。进入巡航或大舵角后持续反馈，直到回到蠕行区，
        # 避免弯中目标小幅下调或回正时清空整份补偿。
        if speed < self.ROLLING_HANDOFF_MPS or self.ramp_active:
            self.curve_feedback = False
        elif speed >= 4.9 or self.turn_load > 0.0:
            self.curve_feedback = True
        if self.first_pedal or not self.curve_feedback:
            return CalibratedLaunchPedalTracker._pedal_command(self, accel_des, speed, step_s, brake_only)
        return super()._pedal_command(accel_des, speed, step_s, brake_only)

    def _apply_pedal(self, target, step_s, *, slew_per_s=None):
        cruising_entry = self.first_pedal and abs(self.last_target - self.last_speed) <= 0.35
        self.first_pedal = False
        if (target > 0.0 and self.reached_cruise_speed and self.last_speed >= 1.8
                and not self.ramp_active and not cruising_entry):
            # 刹车刚松开时逐帧恢复，不能一次跳到巡航底油。加速度偏大时同步撤掉累积量。
            if self.rolling_accel_prediction >= self.ROLLING_ACCEL_GUARD_MPS2:
                target = min(target, max(0.0, self.pedal - 0.04 * step_s))
                self._rolling_pedal = min(self._rolling_pedal, target)
            else:
                blend = min(1.0, max(0.0, (self.last_speed - 4.9) / 2.6))
                rise = self.recovery_rise_per_s + blend * (self._FAST_DRIVE_RISE_PER_S - self.recovery_rise_per_s)
                if (self.curve_feedback and self.last_speed < 4.9 and self.accel_filtered < -0.20
                        and self.last_target > self.last_speed and not self.emergency_braking):
                    # 大舵角下仍在失速，按实测掉速加快补偿，限制领先于回显的油门。
                    rise += 0.012 + 0.040 * self.turn_load
                    boost = min(0.060, max(0.0, self.pedal) + rise * step_s)
                    target = max(target, boost)
                    if self.applied_throttle is not None:
                        target = min(target, max(self.pedal, self.applied_throttle + 0.004))
                target = min(target, max(0.0, self.pedal) + rise * step_s)
        return super()._apply_pedal(target, step_s, slew_per_s=slew_per_s)
