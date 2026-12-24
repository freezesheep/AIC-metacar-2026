"""紧急停车的纵向踏板控制。"""

from ...core.longitudinal import CalibratedLaunchPedalTracker, ForwardPedalTracker


class PedalTracker(CalibratedLaunchPedalTracker, ForwardPedalTracker):
    """随车减速先轻刹，出现碰撞风险时保留紧急制动能力。"""

    START_THROTTLE = 0.0044
    MAX_START_THROTTLE = 0.0052
    LOW_SPEED_THROTTLE_FLOOR = 0.0032
    LOW_SPEED_THROTTLE_MAX = 0.0040

    _ROUTINE_BRAKE_MAX = 0.035
    _STOP_BRAKE_MAX = 0.046
    approaching_stop = False
    _ROUTINE_BRAKE_RISE_PER_S = 0.20
    _EMERGENCY_FEEDBACK_GAIN = 0.65

    def _apply_pedal(self, target: float, step_s: float, *,
                     slew_per_s: float | None = None) -> tuple[float, float]:
        if not self.emergency_braking:
            ceiling = self._STOP_BRAKE_MAX if self.approaching_stop else self._ROUTINE_BRAKE_MAX
            self.pedal = max(-ceiling, self.pedal)
            target = max(-ceiling, target)
            if target < min(0.0, self.pedal):
                self.pedal = min(self.pedal, 0.0)
                slew_per_s = self._ROUTINE_BRAKE_RISE_PER_S
        return super()._apply_pedal(target, step_s, slew_per_s=slew_per_s)
