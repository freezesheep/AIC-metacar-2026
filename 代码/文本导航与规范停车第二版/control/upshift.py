"""升档（速度上限突破）逻辑：车辆持续停在约 17.2 km/h 平台且目标更高时发一次满油门短脉冲。

平台在正常小油门下有效速度上限约 17.2 km/h（无真实挡位，内部传动状态未公开），
约 0.10 s 的油门 1.0 脉冲可以突破该上限；之后同样的常规小油门即可继续提速到目标速度。
脉冲后先用恢复油门观察一小段时间再交回速度闭环；车速降回临界值以下后重新开放下一次升档。
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import config

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class UpshiftCommand:
    throttle: float
    brake: float
    phase: str


class UpshiftController:
    """由 Longitudinal 每帧调用：先算常规指令，再由本模块决定是否覆盖为升档脉冲/观察。"""

    def __init__(self):
        self.pulse_count = 0
        self.phase_name: str | None = None
        self._pulse_active = False
        self._pulse_remaining = 0.0
        self._settle_remaining = 0.0
        self._resume_throttle = config.UPSHIFT_RESUME_THROTTLE
        self._sent = False              # 当前高位段是否已升档；降到重新开放阈值以下后清零
        self._plateau_s = 0.0
        self._plateau_min = math.inf
        self._plateau_max = -math.inf

    @property
    def active(self) -> bool:
        return self._pulse_active or self._settle_remaining > 1e-9

    def cancel(self, reason: str = "") -> None:
        if self.phase_name is not None and reason:
            log.info("升档中止：%s", reason)
        self._pulse_active = False
        self._pulse_remaining = 0.0
        self._settle_remaining = 0.0
        self.phase_name = None
        self._reset_plateau()

    def _reset_plateau(self):
        self._plateau_s = 0.0
        self._plateau_min = math.inf
        self._plateau_max = -math.inf

    def step(self, *, target_mps: float | None, speed_mps: float, accel: float, throttle: float,
             brake: float, in_drive: bool, car_brake: float, dt: float, moving: bool,
             remaining: float, precision: bool) -> UpshiftCommand | None:
        """target_mps 为当前规划目标（剖面限速与巡航/终点约束的较小值），dt 为仿真步长。"""
        v = abs(speed_mps)
        if not config.UPSHIFT_ENABLED:
            self.cancel()
            return None
        if dt <= 0.0 or dt > 0.15:
            self.cancel("控制步长异常")
            return None
        # 车速跌破重新开放阈值（默认 15 km/h）后，下一次到达平台可以再次升档。
        if not self._pulse_active and v < config.UPSHIFT_REARM_KMH / 3.6:
            self._sent = False
            self._reset_plateau()
        target_ok = (target_mps is not None and math.isfinite(target_mps))
        margin = config.UPSHIFT_TARGET_MARGIN_KMH / 3.6
        abort = (not in_drive or brake > 0.001 or car_brake > 0.02 or precision or not target_ok
                 or target_mps - v < 0.5 * margin)

        if self._pulse_active:
            if abort:
                self.cancel("目标速度、制动或挡位变化")
                return None
            if self._pulse_remaining > 1e-9:
                self._pulse_remaining -= dt
                self.phase_name = "升档脉冲"
                return UpshiftCommand(config.UPSHIFT_PULSE_THROTTLE, 0.0, "升档脉冲")
            # 脉冲时长用完：本帧起进入恢复油门观察段。
            self._pulse_active = False
            self._settle_remaining = config.UPSHIFT_SETTLE_S
            log.info("升档脉冲结束：车速 %.1f km/h，恢复常规油门 %.4f，观察 %.2f s",
                     v * 3.6, self._resume_throttle, config.UPSHIFT_SETTLE_S)

        if self._settle_remaining > 1e-9:
            if abort:
                self.cancel("观察段目标速度、制动或挡位变化")
                return None
            self._settle_remaining -= dt
            if self._settle_remaining > 1e-9:
                self.phase_name = "升档后观察"
                return UpshiftCommand(self._resume_throttle, 0.0, "升档后观察")
            self.phase_name = None
            self._reset_plateau()
            return UpshiftCommand(self._resume_throttle, 0.0, "升档后观察")

        # 待机：识别"目标明显更高、常规油门持续给油、车速稳定停在 17 km/h 附近平台"。
        speed_kmh = v * 3.6
        low, high = config.UPSHIFT_SPEED_BAND_KMH
        if (self._sent or not in_drive or precision or not moving or not target_ok
                or remaining <= config.UPSHIFT_MIN_REMAINING_M
                or not (0.0 < throttle <= config.UPSHIFT_THROTTLE_LIMIT)
                or brake > 0.001 or car_brake > 0.02
                or target_mps - v < margin
                or not (low <= speed_kmh <= high)
                or abs(accel) > config.UPSHIFT_MAX_ACCEL_MPS2):
            self._reset_plateau()
            self.phase_name = None
            return None
        if self._plateau_s <= 0.0:
            self._plateau_min = self._plateau_max = speed_kmh
        else:
            self._plateau_min = min(self._plateau_min, speed_kmh)
            self._plateau_max = max(self._plateau_max, speed_kmh)
        self._plateau_s += dt
        if self._plateau_max - self._plateau_min > config.UPSHIFT_TOLERANCE_KMH:
            # 窗口内波动过大（仍在加速或抖动），重新计时。
            self._plateau_s = 0.0
            self._plateau_min = self._plateau_max = speed_kmh
            return None
        if self._plateau_s + 1e-9 < config.UPSHIFT_HOLD_S:
            return None
        # 触发升档：本帧即第一个满油门脉冲帧。
        self._pulse_active = True
        self.pulse_count += 1
        self._sent = True
        self._pulse_remaining = max(0.0, config.UPSHIFT_PULSE_S - dt)
        self._resume_throttle = max(config.UPSHIFT_RESUME_THROTTLE, min(0.02, float(throttle)))
        self.phase_name = "升档脉冲"
        log.info("升档脉冲：车速 %.1f km/h 已稳定 %.2f s，目标 %.1f km/h，常规油门 %.4f；"
                 "第 %d 次满油门脉冲 %.2f s",
                 speed_kmh, self._plateau_s, target_mps * 3.6, throttle,
                 self.pulse_count, config.UPSHIFT_PULSE_S)
        return UpshiftCommand(config.UPSHIFT_PULSE_THROTTLE, 0.0, "升档脉冲")
