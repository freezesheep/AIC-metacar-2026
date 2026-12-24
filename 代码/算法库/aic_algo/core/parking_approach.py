"""泊车接近段共用的前进踏板控制。"""

import math

from .launch import ProgressStart
from .longitudinal import CalibratedForwardPedalTracker


class ApproachPedalTracker(CalibratedForwardPedalTracker):
    """泊车前进段的静止起步、低速补油和带速接管。"""

    START_THROTTLE = 0.0048
    MAX_START_THROTTLE = 0.0070
    RESTART_PROBE_MAX = 0.0088
    RESTART_MIN_TARGET_MPS = 1.5  # 末段对正限速 1.2 m/s，保留常规起步上限
    ROLLING_ENTRY_MPS = 0.65
    ROLLING_RISE_PER_S = 0.009
    recovery_rise_per_s = 0.018
    HANDOFF_SPEED_MPS = 0.18
    PROBE_WINDOW_DRIFT_M = 0.003
    LOW_SPEED_THROTTLE_FLOOR = 0.0032
    LOW_SPEED_THROTTLE_MAX = 0.0060
    LOW_SPEED_RISE_PER_S = 0.0024
    ROLLING_THROTTLE_GAIN = 0.0012
    _DECEL_COMMAND_MAX = 1.8
    _PEDAL_SLEW_PER_S = 0.40
    _DRIVE_PEDAL_MAX = 0.045

    def __init__(self) -> None:
        super().__init__()
        self.launch_heading = 0.0
        self.approach_at_speed = False
        self.rolling_entry = False
        self.stuck_since = None
        self.stuck_position = 0.0
        self.restarting = False
        self.launch_phase = ""
        self.applied_throttle = None

    def prepare_handoff(self, speed_mps, throttle):
        super().prepare_handoff(speed_mps, throttle)
        # 上一段收油过弯也属于带速交接，不能靠继承的油门大小判断。
        self.rolling_entry = abs(speed_mps) >= self.ROLLING_ENTRY_MPS
        self.approach_at_speed = self.rolling_entry

    def _new_restart(self):
        return ProgressStart(self.START_THROTTLE, self.MAX_START_THROTTLE, release_accel_mps2=0.9)

    def _stalled_limit(self, probe, seconds):
        if (self.restarting or self.rolling_entry) and seconds >= 0.60:
            return self.RESTART_PROBE_MAX
        return probe.ceiling

    def start_from_rest(self, *, progress_m, speed, target_speed, elapsed_s, gear_echo,
                        brake_echo, throttle_echo=None):
        probe = self.standing_start
        # 平台按千分位回显，如 0.0056 → 0.006。只接受对应的量化值，不能把
        # 仍在执行的 0.005 或零油门算作新一级已生效。
        if (probe is not None and throttle_echo and probe.throttle > 0.0
                and abs(throttle_echo - round(probe.throttle, 3)) < 1e-7):
            throttle_echo = probe.throttle
        if isinstance(probe, ProgressStart):
            allowed = (min(target_speed, self.speed_ceiling_mps) >= self.RESTART_MIN_TARGET_MPS
                       and gear_echo == "D" and not brake_echo and not self.brake_echo
                       and throttle_echo is not None)
            # 常规上限已实际执行且车身仍无前移，才允许按原窗口继续小步探测。
            if (allowed and speed < 0.03 and probe.throttle >= self.MAX_START_THROTTLE
                    and throttle_echo == probe.throttle):
                if self.stuck_since is None or abs(progress_m - self.stuck_position) > 0.003:
                    self.stuck_since, self.stuck_position = elapsed_s, progress_m
                probe.ceiling = self._stalled_limit(probe, elapsed_s - self.stuck_since)
            else:
                self.stuck_since = None
            if not allowed:
                probe.ceiling = self.MAX_START_THROTTLE
                probe.throttle = min(probe.throttle, probe.ceiling)
            elif speed >= 0.03:
                # 已有首动时只维持刚刚能起步的量，等待位移确认或加速度保护收油。
                probe.ceiling = max(self.MAX_START_THROTTLE, probe.throttle)
        return super().start_from_rest(progress_m=progress_m, speed=speed, target_speed=target_speed,
                                       elapsed_s=elapsed_s, gear_echo=gear_echo, brake_echo=brake_echo,
                                       throttle_echo=throttle_echo)

    def accept_launch(self, speed, throttle):
        super().accept_launch(speed, throttle)
        # 位移已证实起步，从刚刚生效的踏板继续闭环，避免交接时丢失维持扭矩。
        self.rolling_window_speed = speed
        self.rolling_window_s = 0.0
        self.rolling_pedal = self.pedal

    def _rolling_throttle_limits(self, rolling, blend):
        ceiling, rise = super()._rolling_throttle_limits(rolling, blend)
        if self.road_target_speed_mps <= self.last_speed + 0.35:
            return ceiling, rise
        if self.last_speed >= 0.05:
            ceiling = max(ceiling, min(0.014, 0.008 + 0.010 * self.last_speed))
        elif self.rolling_window_speed is not None and self.last_speed >= 0.025:
            # ProgressStart 在 0.025 m/s 即可能交接，这时不能把踏板退回 0.006。
            ceiling = max(ceiling, min(self.pedal, self.RESTART_PROBE_MAX))
        return ceiling, rise

    def _in_low_speed_range(self, speed: float) -> bool:
        # 经巡航减速后仍在滚动，使用原前进速度环补偿阻力。
        if self.approach_at_speed and speed >= self.HANDOFF_SPEED_MPS:
            return False
        return super()._in_low_speed_range(speed)

    def _apply_pedal(self, target, step_s, *, slew_per_s=None):
        if (self.approach_at_speed and self.HANDOFF_SPEED_MPS <= self.last_speed < self.LOW_SPEED_RELEASE_MPS
                and target > 0.0):
            # 对正段历史实跑的滚动油门在 0.01～0.025。只让已执行的踏板逐步增长。
            recovering = (self.recovery_rise_per_s > 0.0 and self.last_speed >= 1.8
                          and not self.ramp_active and self.last_target > self.last_speed + 0.45)
            limit = self._DRIVE_PEDAL_MAX if recovering else 0.030
            rise = self.recovery_rise_per_s if recovering else self.ROLLING_RISE_PER_S
            ceiling = min(limit, max(0.0, self.pedal) + rise * step_s)
            if self.applied_throttle is not None:
                ceiling = min(ceiling, self.applied_throttle + 0.002)
            if self.accel_filtered > 1.2 or self.rolling_frame_accel > 2.2:
                ceiling = min(ceiling, max(0.0, self.pedal - 0.020 * step_s))
            target = min(target, ceiling)
        return super()._apply_pedal(target, step_s, slew_per_s=slew_per_s)

    def drive(self, target, state, elapsed_s, step_s, gear_echo, brake_echo, throttle_echo):
        speed = abs(state.speed_mps)
        self.applied_throttle = throttle_echo
        self.launch_phase = ""
        if speed >= self.LOW_SPEED_RELEASE_MPS or (not self._has_sample and speed >= self.ROLLING_ENTRY_MPS):
            self.approach_at_speed = True
        elif speed < self.HANDOFF_SPEED_MPS:
            self.approach_at_speed = False
        # 与父类使用同一个低速计时。无论滑停前是否还有油门，重启都按真实位移判断。
        if (self.standing_start is None and speed < 0.03 and self.stall_time >= 0.25
                and min(target, self.speed_ceiling_mps) > 0.05):
            self.resync(0.0, speed)
            self.standing_start = self._new_restart()
            self.stuck_since = None
            self.restarting = True
            return 0.0, 0.0

        if self.standing_start is None or self.standing_start.throttle == 0.0:
            self.launch_heading = state.yaw_rad
        # 后轴在路线起点外时，投影里程会卡在零。用车身沿起步方向的真实位移。
        progress = state.x * math.cos(self.launch_heading) + state.y * math.sin(self.launch_heading)
        start = self.start_from_rest(
            progress_m=progress, speed=speed, target_speed=target, elapsed_s=elapsed_s,
            gear_echo=gear_echo, brake_echo=brake_echo, throttle_echo=throttle_echo,
        )
        if start is not None:
            if self.restarting:
                phase = "负载补油" if start[0] > self.MAX_START_THROTTLE and self.standing_start else start[1]
                self.launch_phase = "重新起步/" + phase
            return start[0], 0.0
        self.restarting = False
        return self.update(target, speed, step_s, brake_only=gear_echo not in (None, "D"),
                           brake_echo=brake_echo, throttle_echo=throttle_echo)
