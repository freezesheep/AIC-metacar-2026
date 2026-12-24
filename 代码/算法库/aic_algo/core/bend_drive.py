"""非停车弯道任务共用的滚动补油和滑停恢复。"""

import math

from .launch import ProgressStart
from .longitudinal import CalibratedLaunchPedalTracker, CurvePedalTracker


class BendRecovery(CalibratedLaunchPedalTracker):
    """首次起步保留各任务标定。带速入弯后，按实测掉速补偿负载。"""

    RESTART_MAX = 0.0074
    TIGHT_TURN_RESTART_MAX = 0.0084
    ROLLING_HANDOFF_MPS = 1.8

    def __init__(self):
        super().__init__()
        self.reached_cruise_speed = False
        self.turn_load = 0.0
        self.applied_throttle = None
        self.last_position = None
        self.forward_progress_m = 0.0
        self.restart_probe = None

    def observe_turn(self, state, steering, max_steering, throttle_echo):
        # 最近投影可能跳到下一段，或在检查点外钳为零。用车头方向的实际位移验首动。
        if self.last_position is not None:
            dx, dy = state.x - self.last_position[0], state.y - self.last_position[1]
            self.forward_progress_m += dx * math.cos(state.yaw_rad) + dy * math.sin(state.yaw_rad)
        self.last_position = (state.x, state.y)
        self.turn_load = max(0.0, (abs(steering) / max_steering - 0.5) * 2)
        self.applied_throttle = throttle_echo
        return self.forward_progress_m

    def _new_restart(self):
        return ProgressStart(self.START_THROTTLE, self.RESTART_MAX, release_accel_mps2=1.2)

    def start_from_rest(self, *, progress_m, speed, target_speed, elapsed_s,
                        gear_echo, brake_echo, throttle_echo=None):
        # 弯中滑停时尚有毫米级余速。重新起步必须在完整观察窗内持续前移，
        # 避免沿用首次起步的单帧首动判据，误把滑停当成已经起步。
        if (self.standing_start is None and speed < 0.03 and self.stall_time >= 0.25
                and min(target_speed, self.speed_ceiling_mps) > 0.05):
            self.standing_start = self._new_restart()
            self.restart_probe = self.standing_start
        probe = self.standing_start
        if (probe is not None and throttle_echo and probe.throttle > 0.0
                and abs(throttle_echo - round(probe.throttle, 3)) < 1e-7):
            throttle_echo = probe.throttle
        if probe is not None:
            self._set_start_limit(probe, speed, target_speed, gear_echo, brake_echo, throttle_echo)
        return super().start_from_rest(
            progress_m=progress_m, speed=speed, target_speed=target_speed, elapsed_s=elapsed_s,
            gear_echo=gear_echo, brake_echo=brake_echo, throttle_echo=throttle_echo,
        )

    def _set_start_limit(self, probe, speed, target_speed, gear_echo, brake_echo, throttle_echo):
        if probe is self.restart_probe:
            # 仅大舵角、已确认执行常规上限且仍未前移时逐级探测，起步后收回余量。
            loaded = (self.turn_load >= 0.5 and speed < 0.03 and gear_echo == "D"
                      and not brake_echo and not self.brake_echo
                      and min(target_speed, self.speed_ceiling_mps) >= 1.0)
            if loaded and probe.throttle >= self.RESTART_MAX and throttle_echo == probe.throttle:
                probe.ceiling = self.TIGHT_TURN_RESTART_MAX
            elif not loaded:
                probe.ceiling = self.RESTART_MAX
                probe.throttle = min(probe.throttle, probe.ceiling)

    def accept_launch(self, speed, throttle):
        super().accept_launch(speed, throttle)
        self.rolling_window_speed = speed
        self.rolling_window_s = 0.0
        self.rolling_pedal = throttle

    def _in_low_speed_range(self, speed: float) -> bool:
        if speed >= self.LOW_SPEED_RELEASE_MPS:
            self.reached_cruise_speed = True
        elif speed <= 0.15:
            self.reached_cruise_speed = False
        # 入弯降速后沿用同一份巡航补油量，避免经过 3.3 m/s 时丢掉弯中扭矩。
        if self.reached_cruise_speed and speed >= self.ROLLING_HANDOFF_MPS:
            return False
        return super()._in_low_speed_range(speed)

    def _rolling_throttle_limits(self, rolling: float, blend: float) -> tuple[float, float]:
        ceiling, rise = super()._rolling_throttle_limits(rolling, blend)
        if self.reached_cruise_speed:
            # 已跑起来的车回落到低速区时，弯中实测仍需约 0.04 油门。
            # 继续用加速度反馈补油，随速度降至蠕行区平滑收回余量。
            fraction = min(1.0, max(0.0, (self.last_speed - 0.15) / (0.85 - 0.15)))
            ceiling += 0.055 * fraction
            rise += 0.014 * fraction
        elif (self.rolling_window_speed is not None and self.last_speed >= 0.05
              and self.road_target_speed_mps > self.last_speed + 0.35):
            # 真实位移确认后，低速闭环从探测踏板平滑接手，避免再次回落到 0.0045。
            ceiling = max(ceiling, min(0.016, self.RESTART_MAX + 0.006 * self.last_speed))
        return ceiling, rise


class BendPedalTracker(BendRecovery, CurvePedalTracker):
    """连续弯、环形弯和 U 型弯共用带加速度反馈的踏板控制。"""

    ROLLING_HANDOFF_MPS = 0.85

    # 高速巡航或急弯回正卸载时，计入执行延迟和剩余收油时间，提前减小扭矩。
    def _apply_pedal(self, target, step_s, *, slew_per_s=None):
        rolling = self.reached_cruise_speed and not self.ramp_active and self.last_speed >= 1.8
        if (rolling or self.last_speed >= 7.2) and self.pedal > 0.0 and target >= 0.0:
            accel = max(0.0, self.accel_filtered)
            lead = 0.35 + 0.65 * self.pedal / self._DRIVE_RELEASE_PER_S
            excess = self.last_speed + accel * lead - self.last_target
            cruising = self.last_speed >= 9.0 and accel > 0.10
            unloading = self.last_speed < 5.0 and accel > 0.35 and self.turn_load < 0.25
            if excess > 0.0 and (self.pedal > 0.060 or excess > 0.60 or cruising or unloading):
                gain = 0.15 if self.pedal < 0.060 else 0.50
                release = min(self._DRIVE_RELEASE_PER_S, gain * excess)
                target = min(target, max(0.0, self.pedal - release * step_s))
        if (self.reached_cruise_speed and not self.ramp_active
                and self.ROLLING_HANDOFF_MPS <= self.last_speed < 4.65
                and self.last_target > self.last_speed + 0.35 and self.accel_filtered < -0.25
                and target > max(0.0, self.pedal) and not self.emergency_braking
                and self.rolling_accel_prediction < self.ROLLING_ACCEL_GUARD_MPS2):
            # 已在掉速时按负载加快补油，限制未执行的油门增量，松刹后仍逐帧增加。
            rise = (0.022 + 0.012 * self.turn_load) * step_s
            target = max(target, min(0.055, max(0.0, self.pedal) + rise))
            if self.applied_throttle is not None:
                target = min(target, max(self.pedal, self.applied_throttle + 0.004))
        return super()._apply_pedal(target, step_s, slew_per_s=slew_per_s)
