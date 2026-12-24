"""直行阶段的踏板标定。控制器不依赖 MetaCar，便于离线验证。"""

import math
from dataclasses import dataclass

from launch import LaunchSettings, SmoothLaunch, clip


@dataclass(frozen=True)
class Settings:
    baseline_kmh: float = 17.2
    target_kmh: float = 20.0
    speed_ceiling_kmh: float = 22.0
    throttle_step: float = 0.001
    throttle_cap: float = 0.012
    dwell_s: float = 0.40
    stable_s: float = 0.65
    accel_cutoff_mps2: float = 4.0
    full_throttle_s: float | None = None

    def __post_init__(self) -> None:
        if not (0.0 < self.throttle_step <= self.throttle_cap <= 1.0
                and 0.0 < self.baseline_kmh < self.target_kmh < self.speed_ceiling_kmh < 60.0
                and 0.20 <= self.dwell_s <= 3.0 and 0.30 <= self.stable_s <= 3.0
                and 0.0 < self.accel_cutoff_mps2 <= 5.0
                and (self.full_throttle_s is None or 0.03 <= self.full_throttle_s <= 0.40)):
            raise ValueError("请检查油门阶梯、车速、等待时间和加速度参数。")


@dataclass(frozen=True)
class Sample:
    time_s: float
    x: float
    y: float
    yaw_rad: float
    speed_mps: float
    gear: str
    throttle_echo: float
    brake_echo: float
    length_m: float
    width_m: float


@dataclass(frozen=True)
class Command:
    throttle: float
    brake: float
    steering: float
    gear: str = "DRIVE"


class StraightProbe:
    """一轮只扫描一次。观察量由公开 SDK 提供，换挡由车辆模型自行决定。"""

    PULSE_COAST_S = 0.20
    PULSE_OBSERVE_S = 1.35

    def __init__(self, start, end, settings):
        dx, dy = end[0] - start[0], end[1] - start[1]
        self.length_m = math.hypot(dx, dy)
        if not math.isfinite(self.length_m) or self.length_m < 1.0:
            raise ValueError("直行起终点无效。")
        self.start = start
        self.ux, self.uy = dx / self.length_m, dy / self.length_m
        self.yaw = math.atan2(dy, dx)
        self.settings = settings
        self.launch = SmoothLaunch(LaunchSettings())
        self.phase = "驶向基线"
        self.result = None
        self.command = Command(0.0, 0.0, 0.0)
        self.last = None
        self.dt_s = 0.0
        self.along_m = self.cross_m = 0.0
        self.remaining_m = self.length_m
        self.position_speed_mps = self.raw_accel_mps2 = None
        self.filtered_accel_mps2 = 0.0
        self.probe_started = False
        self.peak_speed_mps = self.peak_accel_mps2 = self.peak_throttle = 0.0
        self.level = 0.0
        self.level_since = self.echo_since = self.stable_since = None
        self.coast_until = 0.0
        self.quiet_since = None
        self.pulse_start_s = self.pulse_end_s = None
        self.pulse_stop_reason = None
        self.full_echo_seen = False
        self.pulse_base_throttle = 0.0
        self.post_pulse_peak_mps = None

    def coordinates(self, x, y):
        dx, dy = x - self.start[0], y - self.start[1]
        return self.ux * dx + self.uy * dy, self.ux * dy - self.uy * dx

    @staticmethod
    def stopping_distance(speed):
        return 0.45 * speed + speed**2 / (2.0 * 2.0) + 2.0

    def update(self, sample, blocked=False):
        values = (sample.time_s, sample.x, sample.y, sample.yaw_rad, sample.speed_mps,
                  sample.throttle_echo, sample.brake_echo, sample.length_m, sample.width_m)
        if not all(map(math.isfinite, values)) or min(sample.time_s, sample.speed_mps) < 0.0:
            raise ValueError("平台返回无效的时间、位姿或踏板回显。")
        self.dt_s = 0.0 if self.last is None else sample.time_s - self.last.time_s
        if self.dt_s < 0.0:
            raise ValueError("平台已重开场景，本轮记录结束。")
        if self.pulse_start_s is not None and sample.throttle_echo >= 0.99:
            self.full_echo_seen = True
        if self.dt_s == 0.0 and self.last is not None and not blocked:
            if self.phase == "满油门脉冲":
                self._release_pulse(sample, "平台计时未推进")
                self.command = Command(0.0, 0.0, self.command.steering)
            return self.command

        speed = sample.speed_mps
        along, cross = self.coordinates(sample.x, sample.y)
        self.raw_accel_mps2 = self.position_speed_mps = None
        if 0.0 < self.dt_s <= SmoothLaunch.MAX_STEP_S:
            self.raw_accel_mps2 = (speed - self.last.speed_mps) / self.dt_s
            self.position_speed_mps = (along - self.along_m) / self.dt_s
            weight = self.dt_s / (0.18 + self.dt_s)
            self.filtered_accel_mps2 += weight * (self.raw_accel_mps2 - self.filtered_accel_mps2)
        if self.probe_started and (self.result is None or sample.time_s <= self.coast_until):
            self.peak_speed_mps = max(self.peak_speed_mps, speed)
            if self.raw_accel_mps2 is not None:
                self.peak_accel_mps2 = max(self.peak_accel_mps2, abs(self.raw_accel_mps2))
        self.last = sample
        self.along_m, self.cross_m = along, cross
        self.remaining_m = self.length_m - along
        steering = clip(-1.3 * math.remainder(
            self.yaw + math.atan2(-cross, max(4.5, 0.65 * speed)) - sample.yaw_rad, math.tau,
        ), -0.42, 0.42)

        hazard = None
        if blocked:
            hazard = "前方行驶走廊有障碍"
        elif abs(cross) > 0.60 or abs(math.remainder(sample.yaw_rad - self.yaw, math.tau)) > math.radians(15):
            hazard = "车辆偏离直线"
        elif self.remaining_m < -3.0:
            hazard = "已过终点，平台尚未结束任务"
        elif self.launch.rolling_pedal is not None and sample.gear != "DRIVE":
            hazard = "行驶中失去 D 挡回显"
        elif speed * 3.6 > self.settings.speed_ceiling_kmh + 3.0:
            hazard = "车速明显超过试验上界"
        if hazard is not None or self.phase == "保护制动":
            if hazard is not None and self.phase != "保护制动":
                if self.phase == "满油门脉冲":
                    self._release_pulse(sample, hazard)
                if self.result is not None:
                    self.result += f"，随后{hazard}"
                self._finish(sample, hazard)
            self.phase = "保护制动"
            return self._stop(sample)

        runway = max(11.0, self.stopping_distance(speed) + 1.5)
        if self.result is None:
            if self.remaining_m <= runway:
                if self.pulse_start_s is not None:
                    if self.phase == "满油门脉冲":
                        self._release_pulse(sample, "剩余距离不足")
                    self._finish(sample, self._pulse_result() + "，剩余跑道不足")
                else:
                    outcome = "剩余距离不足" if self.probe_started else "跑道不足，未建立稳定基线"
                    self._finish(sample, outcome)
            elif self.phase != "收油后观察":
                limit = self._speed_increase_limit(sample)
                if limit is not None:
                    if self.phase == "满油门脉冲":
                        self._release_pulse(sample, limit)
                    else:
                        self._finish(sample, limit)

        if self.phase == "驶向基线":
            near_speed = abs(speed * 3.6 - self.settings.baseline_kmh) <= 0.35
            settled = (near_speed and abs(self.filtered_accel_mps2) <= 0.5
                       and sample.gear == "DRIVE" and sample.brake_echo <= 0.01 and self.command.brake == 0.0)
            if self._stable(sample.time_s, settled, 0.5):
                base = max(0.0, sample.throttle_echo)
                if self.settings.full_throttle_s is not None:
                    target_mps = self.settings.target_kmh / 3.6
                    need_m = max(runway, self.stopping_distance(target_mps)) + target_mps * self.PULSE_OBSERVE_S
                    if self.remaining_m < need_m:
                        self._finish(sample, "剩余跑道不足以完成满油门及收油观测")
                    else:
                        self.phase = "满油门脉冲"
                        self.pulse_start_s = sample.time_s
                        self.pulse_base_throttle = base
                        self.probe_started = True
                        self.peak_speed_mps = speed
                        self.stable_since = None
                elif base >= self.settings.throttle_cap:
                    self._finish(sample, "基线油门已达到本轮油门上限")
                else:
                    self.phase = "阶梯加油"
                    self.probe_started = True
                    self.peak_speed_mps = speed
                    self.stable_since = None
                    self._new_level(sample.time_s, base)

        if self.phase == "满油门脉冲":
            elapsed = sample.time_s - self.pulse_start_s
            limit_s = self.settings.full_throttle_s
            next_frame_too_late = elapsed > 0.0 and elapsed + self.dt_s > limit_s + 0.002
            if elapsed >= limit_s - 0.002 or next_frame_too_late:
                self._release_pulse(sample, "达到脉冲时间")
            else:
                self.level = self.peak_throttle = 1.0
                self.command = Command(1.0, 0.0, steering)
                return self.command

        if self.phase == "收油后观察":
            self._observe_pulse(sample, steering)
            if self.result is None:
                return self.command

        if self.phase == "阶梯加油":
            if speed * 3.6 >= self.settings.target_kmh - 0.40:
                self.phase = "保持目标车速"
            else:
                self._check_level(sample)
                if self.result is None:
                    self.peak_throttle = max(self.peak_throttle, self.level)
                    self.command = Command(self.level, 0.0, steering)
                    self.launch.pedal = self.level
                    self.launch.previous_speed = speed
                    self.launch.accel = self.filtered_accel_mps2
                    return self.command

        if self.phase == "保持目标车速":
            settled = (abs(speed * 3.6 - self.settings.target_kmh) <= 0.45
                       and abs(self.filtered_accel_mps2) <= 0.45)
            if self._stable(sample.time_s, settled, self.settings.stable_s):
                self._finish(sample, "达到并稳定保持目标车速")

        if self.result is not None and sample.time_s < self.coast_until:
            self.launch.pedal = 0.0
            self.launch.previous_speed = speed
            self.command = Command(0.0, 0.0, steering)
            return self.command

        target = (self.settings.target_kmh if self.phase == "保持目标车速"
                  else self.settings.baseline_kmh + 0.8) / 3.6
        if self.result is not None:
            target = min(self.settings.baseline_kmh / 3.6,
                         math.sqrt(2.5**2 + 2.0 * 0.65 * max(0.0, self.remaining_m)))
        dt = self.dt_s if self.raw_accel_mps2 is not None else 0.0
        pedals = self.launch.update(speed, along, target, dt, in_drive=sample.gear == "DRIVE",
                                    brake_released=sample.brake_echo <= 0.01)
        throttle = min(pedals.throttle, self.settings.throttle_cap) if self.phase == "保持目标车速" else pedals.throttle
        if self.phase == "保持目标车速":
            self.peak_throttle = max(self.peak_throttle, throttle)
            if pedals.brake == 0.0:
                self.launch.pedal = throttle
        self.command = Command(throttle, pedals.brake, steering)
        return self.command

    def _stable(self, now, settled, duration):
        if not settled:
            self.stable_since = None
            return False
        if self.stable_since is None:
            self.stable_since = now
        return now - self.stable_since >= duration

    def _speed_increase_limit(self, sample):
        if sample.speed_mps * 3.6 >= self.settings.speed_ceiling_kmh:
            return "达到试验车速上界"
        if self.probe_started:
            if self.raw_accel_mps2 is not None and abs(self.raw_accel_mps2) >= self.settings.accel_cutoff_mps2:
                return "检测到加速度变化，提前收油"
            if self.dt_s > SmoothLaunch.MAX_STEP_S:
                return "仿真帧间隔过长"
            if sample.brake_echo > 0.015:
                return "检测到刹车回显，终止加油"
        return None

    def _release_pulse(self, sample, reason):
        self.phase = "收油后观察"
        self.pulse_end_s = sample.time_s
        self.pulse_stop_reason = reason

    def _observe_pulse(self, sample, steering):
        since_release = sample.time_s - self.pulse_end_s
        speed_kmh = sample.speed_mps * 3.6
        low_throttle = sample.throttle_echo <= self.pulse_base_throttle + 0.001
        observing = since_release >= self.PULSE_COAST_S and low_throttle
        coast = (not observing or speed_kmh >= self.settings.speed_ceiling_kmh
                 or sample.brake_echo > 0.015 or self.raw_accel_mps2 is None
                 or abs(self.raw_accel_mps2) >= self.settings.accel_cutoff_mps2)
        maintenance = min(self.pulse_base_throttle, 0.012)
        self.command = Command(0.0 if coast else maintenance, 0.0, steering)
        if observing:
            self.post_pulse_peak_mps = max(sample.speed_mps, self.post_pulse_peak_mps or 0.0)
        settled = (observing and self.full_echo_seen and not coast
                   and abs(speed_kmh - self.settings.target_kmh) <= 0.45
                   and abs(self.filtered_accel_mps2) <= 0.45)
        if self._stable(sample.time_s, settled, self.settings.stable_s):
            self._finish(sample, "收到满油门回显，收油后稳定保持目标车速")
        elif since_release >= self.PULSE_OBSERVE_S:
            self._finish(sample, self._pulse_result())

    def _pulse_result(self):
        if not self.full_echo_seen:
            return "本轮未收到满油门回显"
        if self.post_pulse_peak_mps is None:
            return "收到满油门回显，收油后观测不足"
        if self.peak_speed_mps * 3.6 >= self.settings.baseline_kmh + 0.6:
            return "收到满油门回显，出现升速，未验证稳定保持目标车速"
        return "收到满油门回显，本次脉冲未测到明显升速"

    def _new_level(self, now, previous):
        self.level = min(previous + self.settings.throttle_step, self.settings.throttle_cap)
        self.level_since, self.echo_since = now, None

    def _check_level(self, sample):
        now = sample.time_s
        if abs(sample.throttle_echo - self.level) <= 0.0006:
            if self.echo_since is None:
                self.echo_since = now
        else:
            self.echo_since = None
        if self.echo_since is None:
            if now - self.level_since > 1.2:
                self._finish(sample, "当前油门阶梯未得到平台回显")
        elif now - self.echo_since >= self.settings.dwell_s and self.filtered_accel_mps2 <= 0.60:
            if self.level >= self.settings.throttle_cap - 1e-9:
                self._finish(sample, "已测到本轮油门上限，未稳定达到目标车速")
            else:
                self._new_level(now, self.level)

    def _finish(self, sample, reason):
        self.result = self.result or reason
        self.phase = "结束采样，准备过线"
        self.coast_until = sample.time_s + 0.30
        self.launch.pedal = self.launch.target_accel = 0.0

    def _stop(self, sample):
        if sample.gear == "PARKING":
            self.command = Command(0.0, 0.0, 0.0, "PARKING")
        else:
            speed = sample.speed_mps
            if speed <= 0.05 and abs(self.position_speed_mps or 0.0) <= 0.06:
                self.quiet_since = sample.time_s if self.quiet_since is None else self.quiet_since
            else:
                self.quiet_since = None
            if self.quiet_since is not None and sample.time_s - self.quiet_since >= 0.25:
                self.command = Command(0.0, 0.0, 0.0, "PARKING")
            else:
                cap = 0.06 if speed <= 0.10 else 0.18
                brake = min(cap, max(0.035, self.command.brake + 0.75 * min(self.dt_s, 0.10)))
                self.command = Command(0.0, brake, 0.0, sample.gear)
        return self.command
