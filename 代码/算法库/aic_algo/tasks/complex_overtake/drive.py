"""复用平路静止起步和低速滚动控制。"""

from ...core.longitudinal import CalibratedForwardPedalTracker


class PedalTracker(CalibratedForwardPedalTracker):
    """常规减速使用轻刹，前车净距不足时按紧急请求制动。"""

    START_THROTTLE = 0.0042
    MAX_START_THROTTLE = 0.0054
    LOW_SPEED_THROTTLE_FLOOR = 0.0031
    LOW_SPEED_THROTTLE_MAX = 0.0042

    _ROUTINE_BRAKE_MAX = 0.030
    _ROUTINE_BRAKE_RISE_PER_S = 0.20
    _EMERGENCY_BRAKE_RISE_PER_S = 0.80
    _BRAKE_RESPONSE_S = 0.30
    _BRAKE_RESPONSE_GAIN = 55.0
    EMERGENCY_TARGET_MPS2 = 4.2

    def __init__(self):
        super().__init__()
        self._emergency_elapsed = 0.0

    def _apply_pedal(self, target: float, step_s: float, *,
                     slew_per_s: float | None = None) -> tuple[float, float]:
        if self.emergency_braking:
            # 平台实测 0.12 对应约 6.6 m/s²。响应建立前不按滞后的加速度连续叠刹。
            # 持续危险且减速度不够时，允许继续增加制动力。
            self._emergency_elapsed += step_s
            if self._emergency_elapsed <= self._BRAKE_RESPONSE_S:
                target = max(target, -self.EMERGENCY_TARGET_MPS2 / self._BRAKE_RESPONSE_GAIN)
            else:
                error = self.EMERGENCY_TARGET_MPS2 + self.accel_filtered
                correction = error * min(1.0, step_s / self._BRAKE_RESPONSE_S) / self._BRAKE_RESPONSE_GAIN
                target = min(0.0, max(-self._BRAKE_COMMAND_MAX, self.pedal - correction))
            if target < min(0.0, self.pedal):
                slew_per_s = self._EMERGENCY_BRAKE_RISE_PER_S
        else:
            self._emergency_elapsed = 0.0
            self.pedal = max(-self._ROUTINE_BRAKE_MAX, self.pedal)
            target = max(-self._ROUTINE_BRAKE_MAX, target)
            if target < min(0.0, self.pedal):
                self.pedal = min(self.pedal, 0.0)
                slew_per_s = self._ROUTINE_BRAKE_RISE_PER_S
        return super()._apply_pedal(target, step_s, slew_per_s=slew_per_s)
