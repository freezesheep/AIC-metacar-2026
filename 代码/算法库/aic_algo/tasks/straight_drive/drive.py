"""兼容层：复用统一纵向踏板控制（launch 预设，平路起步 + 低速滚动提速）。"""

from ...core.longitudinal import LaunchPedalTracker


class PedalTracker(LaunchPedalTracker):
    """高速正向加油同时受上帧指令和平台踏板回显约束。"""

    throttle_echo: float | None = None

    def _apply_pedal(self, target, step_s, *, slew_per_s=None):
        if self.last_speed >= self.LOW_SPEED_RELEASE_MPS and target > max(0.0, self.pedal):
            # 平台积压帧可能回显同一脚踏板，未生效的指令不能重复累加。
            rise_per_s = 0.12
            target = min(target, max(self.pedal, 0.0) + rise_per_s * step_s)
            if self.throttle_echo is not None:
                target = min(target, max(0.0, self.throttle_echo) + rise_per_s * 0.15)
        return super()._apply_pedal(target, step_s, slew_per_s=slew_per_s)
