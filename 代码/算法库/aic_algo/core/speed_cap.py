"""速度上限突破脉冲。

平台在正常油门下的有效速度上限约 17.2 km/h；油门 1.0 可以突破该上限。
突破后可以跨元素维持较高速度。只有确认停稳、P 挡或平台重开后才重新开放。
平台回显提供行驶模式，内部挡位未公开。

速度规划先产生当前目标，突破模块按实测车速、踏板和行驶模式判断是否
需要发脉冲。调度器在连续行驶期间共享一次发送机会。
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from .longitudinal import PedalTracker

log = logging.getLogger(__name__)
SPEED_CAP_HOLD_S = 0.10
SPEED_CAP_TOLERANCE_MPS = 0.035
SPEED_CAP_SETTLE_S = 0.10


@dataclass(frozen=True)
class SpeedCapSettings:
    """突破脉冲参数；默认值来自连续转弯的平台实测。"""

    enabled: bool = True
    target_margin_mps: float = 0.30     # 目标比实测高出多少才触发, m/s
    hold_s: float = SPEED_CAP_HOLD_S    # 车速需稳定保持的时间, s
    speed_tolerance_mps: float = SPEED_CAP_TOLERANCE_MPS
    throttle_limit: float = 0.10        # 触发时允许的最大常规油门
    pulse_s: float = 0.10               # 油门 1.0 脉冲时长, s
    pulse_throttle: float = 1.00        # 脉冲油门
    cooldown_s: float = 3.00            # 兼容旧配置，重新开放由车辆停稳决定
    resume_pedal: float = 0.008         # 脉冲后观察用的常规油门
    settle_s: float = SPEED_CAP_SETTLE_S  # 等油门回显回到常规范围后接回闭环
    min_speed_mps: float = 4.70         # 临界区间下限, m/s
    max_speed_mps: float = 4.90         # 临界区间上限, m/s
    min_remaining_m: float = 40.0       # 兼容旧配置，终点减速由速度规划决定
    max_pulses: int = 1                 # 兼容旧配置，0 用于关闭
    max_pinned_accel_mps2: float | None = 0.5   # 极简防抖：相邻帧原始加速度超过该值才视为仍在明显加速（低于正常滚动加速 ~1.0）
    confirm_plateau: bool = False
    # 仅适用于明确有加速空间的出路口、坡前接近段。普通任务保持原减速否决。
    allow_falling_ceiling: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.target_margin_mps < 2.0:
            raise ValueError("突破目标速度差应在 [0, 2) m/s 内。")
        if not 0.0 <= self.hold_s <= 5.0:
            raise ValueError("突破稳定窗口应在 [0, 5] s 内。")
        if not 0.0 < self.speed_tolerance_mps <= 1.0:
            raise ValueError("突破车速容差应在 (0, 1] m/s 内。")
        if not 0.0 <= self.throttle_limit <= 0.5:
            raise ValueError("突破触发油门上限应在 [0, 0.5] 内。")
        if not 0.0 < self.pulse_s <= 0.5:
            raise ValueError("突破脉冲时长应在 (0, 0.5] s 内。")
        if not 0.5 <= self.pulse_throttle <= 1.0:
            raise ValueError("突破脉冲油门应在 [0.5, 1] 内。")
        if not 0.0 < self.cooldown_s <= 30.0:
            raise ValueError("突破冷却时间应在 (0, 30] s 内。")
        if not 0.0 <= self.resume_pedal <= 0.1:
            raise ValueError("突破恢复油门应在 [0, 0.1] 内。")
        if not 0.0 <= self.settle_s <= 3.0:
            raise ValueError("突破后观察时间应在 [0, 3] s 内。")
        if not 0.0 < self.min_speed_mps < self.max_speed_mps <= 60.0:
            raise ValueError("突破车速区间应满足 0 < 下限 < 上限 ≤ 60 m/s。")
        if self.min_remaining_m < 0.0:
            raise ValueError("突破最小剩余距离不能为负。")
        if not 0 <= self.max_pulses <= 100:
            raise ValueError("突破脉冲次数上限应在 [0, 100] 内。")
        if self.max_pinned_accel_mps2 is not None and not 0.0 < self.max_pinned_accel_mps2 <= 2.0:
            raise ValueError("突破稳定加速度阈值应在 (0, 2] m/s² 内。")


@dataclass(frozen=True)
class SpeedCapCommand:
    """突破脉冲/观察期间覆盖速度环的控制量。"""

    throttle: float
    brake: float
    phase: str


class SpeedCapRun:
    """整轮场景共享脉冲记录，车辆确认停稳或平台重开时重新开放。"""

    _STOP_SPEED_MPS = 0.05
    _STOP_DISPLACEMENT_M = 0.015
    _STOP_HOLD_S = 0.50

    def __init__(self) -> None:
        self.sent = False
        self._stop_anchor: tuple[float, float] | None = None
        self._still_s = 0.0

    def reset(self, reason: str) -> None:
        if self.sent:
            log.info("限速突破记录复位：%s", reason)
        self.sent = False
        self._stop_anchor = None
        self._still_s = 0.0

    def observe(self, position: tuple[float, float], speed: float,
                step_s: float, *, parked: bool) -> None:
        if not self.sent:
            return
        if parked:
            self.reset("P 挡回显")
        elif abs(speed) > self._STOP_SPEED_MPS or step_s <= 0.0 or step_s > 0.20:
            self._stop_anchor = None
            self._still_s = 0.0
        elif (self._stop_anchor is None
              or math.dist(position, self._stop_anchor) > self._STOP_DISPLACEMENT_M):
            self._stop_anchor = position
            self._still_s = 0.0
        else:
            self._still_s += min(step_s, 0.10)
            if self._still_s >= self._STOP_HOLD_S:
                self.reset("连续零速且位移稳定")


class SpeedCapBreaker:
    """识别平台速度上限并输出油门 1.0 突破脉冲。

    ``tracker`` 是负责常规控制的踏板跟踪器。每帧先计算常规指令，再调用
    ``apply``，让降速、制动和挡位变化能立即终止正在进行的脉冲。
    """

    def __init__(self, tracker: PedalTracker, settings: SpeedCapSettings,
                 *, context: str, label: str = "限速突破") -> None:
        self.tracker = tracker
        self.settings = settings
        self.context = context
        self.label = label
        self.run = SpeedCapRun()
        self._pulse_active = False
        self._pulse_remaining_s = 0.0
        self._pulse_count = 0
        self._resume_pedal = settings.resume_pedal
        self._settle_remaining_s = 0.0
        self._previous_speed: float | None = None
        self._previous_target_mps: float | None = None
        self._plateau_min = math.inf
        self._plateau_max = -math.inf
        self._plateau_s = 0.0

    @property
    def pulse_count(self) -> int:
        return self._pulse_count

    @property
    def active(self) -> bool:
        return self._pulse_active or self._settle_remaining_s > 1e-9

    def cancel(self) -> None:
        """行驶环境已不适合突破时，取消脉冲。"""
        self._plateau_s = 0.0
        self._plateau_min, self._plateau_max = math.inf, -math.inf
        if self.active:
            log.info("%s%s取消：当前速度目标或踏板状态已变化", self.context, self.label)
            self._pulse_active = False
            self._pulse_remaining_s = 0.0
            self._settle_remaining_s = 0.0

    def apply(self, *, target_speed_mps: float | None, speed: float,
              elapsed_s: float, step_s: float, throttle: float, brake: float,
              in_drive: bool, brake_echo: float | None = None,
              throttle_echo: float | None = None) -> SpeedCapCommand | None:
        """用规划目标和实际回显仲裁，保留常规制动指令。"""
        speed = abs(speed)
        raw_accel = 0.0 if self._previous_speed is None else (speed - self._previous_speed) / step_s
        self._previous_speed = speed
        if target_speed_mps is not None:
            target_speed_mps = min(target_speed_mps, self.tracker.speed_ceiling_mps)
        previous_target = self._previous_target_mps
        self._previous_target_mps = target_speed_mps
        slowing = (previous_target is not None and target_speed_mps is not None
                   and target_speed_mps < previous_target - 1e-4)
        if (slowing and self.settings.allow_falling_ceiling and throttle > 0.0
                and target_speed_mps - speed >= 2.0
                and previous_target - target_speed_mps <= 1.5 * step_s):
            # 下降的是远端制动包络，车辆仍在低挡平台，且有足够的提速余量。
            slowing = False
        if (not in_drive or target_speed_mps is None or not math.isfinite(target_speed_mps)
                or target_speed_mps - speed < self.settings.target_margin_mps
                or brake > 0.001 or (brake_echo or 0.0) > 0.02
                or slowing or self.tracker.emergency_braking
                or self.tracker.phase == "起步" or step_s > 0.10):
            self.cancel()
            return None
        override = self._step(speed, step_s, throttle_echo)
        if override is None and self._should_trigger(speed, raw_accel, throttle, step_s):
            self._begin_pulse(throttle, speed, target_speed_mps, step_s)
            override = SpeedCapCommand(self.settings.pulse_throttle, 0.0, f"{self.label}脉冲")
        if override is not None:
            # 平台还在响应满油门时不根据常规踏板指令学习增益。
            # 观察末帧以实际发出的恢复油门接回闭环。
            pedal = (override.throttle if self._settle_remaining_s <= 1e-9
                     and not self._pulse_active else 0.0)
            self.tracker.resync(pedal, speed, keep_accel=True)
        return override

    def _step(self, speed: float, step_s: float,
              throttle_echo: float | None) -> SpeedCapCommand | None:
        """处理正在进行的脉冲/观察段；没有覆盖时返回 ``None``。"""
        if self._pulse_active:
            if self._pulse_remaining_s <= 1e-9:
                self._finish_pulse(speed)
            else:
                self._pulse_remaining_s -= step_s
                return SpeedCapCommand(
                    self.settings.pulse_throttle, 0.0,
                    f"{self.label}脉冲",
                )
        if self._settle_remaining_s > 1e-9:
            # 有回显时等到平台处理完满油门。慢一拍的连接也能安全接回。
            if self._settle_remaining_s <= step_s + 1e-9 and (throttle_echo or 0.0) >= 0.5:
                return SpeedCapCommand(self._resume_pedal, 0.0, f"{self.label}后观察")
            self._settle_remaining_s -= step_s
            return SpeedCapCommand(
                self._resume_pedal, 0.0, f"{self.label}后观察",
            )
        return None

    def _should_trigger(self, speed: float, raw_accel: float, throttle: float, step_s: float) -> bool:
        """升档只由「当前速度 + 规划目标」决定。

        规划目标高于实速的判定在 ``apply`` 里（``target - speed >= margin``），
        单帧速度差用于排除明显加速。信号路口还需确认常规油门持续请求加速，
        且车速在短窗内确实稳定，避免把出弯提速中的短暂回落当成低挡限速。
        """
        settings = self.settings
        if not settings.enabled:
            return False
        if self.run.sent or settings.max_pulses == 0:
            return False
        if not settings.min_speed_mps <= speed <= settings.max_speed_mps:
            self.cancel()
            return False
        if settings.confirm_plateau:
            if throttle <= 0.0:
                self.cancel()
                return False
            self._plateau_min = min(self._plateau_min, speed)
            self._plateau_max = max(self._plateau_max, speed)
            if self._plateau_max - self._plateau_min > settings.speed_tolerance_mps:
                self._plateau_min = self._plateau_max = speed
                self._plateau_s = 0.0
            self._plateau_s += step_s
            if self._plateau_s < settings.hold_s:
                return False
        if (settings.max_pinned_accel_mps2 is not None
                and raw_accel > settings.max_pinned_accel_mps2):
            return False
        return True

    def _begin_pulse(self, throttle: float, speed: float,
                     target_speed_mps: float, step_s: float) -> None:
        settings = self.settings
        self._pulse_active = True
        # 触发帧本身算第一个脉冲帧；按剩余时长计数，30 Hz 下约 3 帧。
        self._pulse_remaining_s = max(0.0, settings.pulse_s - step_s)
        self._pulse_count += 1
        self.run.sent = True
        # 恢复油门不低于实测验证的 0.008：脉冲前常规油门可能只有 0.004，
        # 但突破后的滚动需要更大的持续油门才能把车速抬起来。
        self._resume_pedal = max(
            settings.resume_pedal, min(0.02, float(throttle)))
        log.info(
            "%s%s：车速 %.1f km/h，目标 %.1f km/h，常规油门 %.3f；"
            "第 %d 次满油门脉冲 %.2f s",
            self.context, self.label, speed * 3.6, target_speed_mps * 3.6,
            throttle, self._pulse_count, settings.pulse_s,
        )

    def _finish_pulse(self, speed: float) -> None:
        settings = self.settings
        # 保留观察段的速度历史；突破后的加速度样本交给下一次 update
        # 的增益学习，避免继续用旧速度段学到的偏大油门增益。
        self._pulse_active = False
        self._settle_remaining_s = settings.settle_s
        log.info(
            "%s%s脉冲结束：车速 %.1f km/h，恢复常规油门 %.3f，"
            "观察 %.2f s",
            self.context, self.label, speed * 3.6, self._resume_pedal,
            settings.settle_s,
        )
