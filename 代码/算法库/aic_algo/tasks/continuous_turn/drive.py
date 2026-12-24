"""连续转弯的静止起步和低速踏板控制。"""

import math

from ...core.launch import ProgressStart
from ...core.bend_drive import BendPedalTracker
from ...core.longitudinal import ProgressLaunchPedalTracker


class PedalTracker(BendPedalTracker):
    START_THROTTLE = 0.0036
    MAX_START_THROTTLE = 0.0052
    LOW_SPEED_THROTTLE_FLOOR = 0.0030
    LOW_SPEED_THROTTLE_MAX = 0.0042


class SceneStartPedalTracker(PedalTracker, ProgressLaunchPedalTracker):
    """以连续转弯开场时，按前移距离交接到滚动控制，继续用弯道速度环。"""

    START_THROTTLE = 0.0050
    MAX_START_THROTTLE = 0.0070
    LOW_SPEED_THROTTLE_MAX = 0.0052

    def _new_standing_start(self):
        return OpeningBendStart(self.START_THROTTLE, self.MAX_START_THROTTLE)


class OpeningBendStart(ProgressStart):
    """首动后用车速差分闭环提速，到弯道目标前逐步交接。"""

    # 已回显当前踏板且仍未前移时，约 5 帧后允许下一小步探测。
    WINDOW_S = 0.16
    TARGET_ACCEL_MPS2 = 4.0

    def __init__(self, initial, ceiling):
        super().__init__(initial, ceiling)
        self.origin = None
        self.accelerating = False
        self.filtered_accel = 0.0
        self.still_time = 0.0

    def update(self, *, progress_m, speed, target_speed, elapsed_s, drive_ready, throttle_echo=None):
        dt = elapsed_s - self.last_time if self.last_time is not None else 0.0
        if self.origin is None:
            self.origin = progress_m
        if not drive_ready:
            self.origin = None
            self.accelerating = False
            self.still_time = self.filtered_accel = 0.0
        elif self.throttle > 0 and speed >= 0.025 and progress_m - self.origin >= 0.006:
            self.accelerating = True
        if not self.accelerating:
            return super().update(progress_m=progress_m, speed=speed, target_speed=target_speed,
                                  elapsed_s=elapsed_s, drive_ready=drive_ready, throttle_echo=throttle_echo)

        previous = self.last_speed
        self.last_time, self.last_speed = elapsed_s, speed
        if not 0.0 < dt <= 0.2:
            return "起步提速"
        accel = (speed - previous) / dt
        self.filtered_accel += -math.expm1(-dt / 0.09) * (accel - self.filtered_accel)
        self.still_time = self.still_time + dt if speed < 0.025 else 0.0
        if self.still_time >= 0.32:
            self.origin = progress_m
            self.accelerating = False
            self.still_time = self.window_time = self.filtered_accel = 0.0
            self.settle_until = elapsed_s + 0.24
            self.throttle = self.initial
            return "静止起步"
        exit_speed = min(4.2, target_speed)
        if speed >= exit_speed - 0.15:
            return None
        desired = min(self.TARGET_ACCEL_MPS2, (exit_speed - speed) / 0.35)
        # 踏板仍在生效时，用本帧差分领先滤波值的部分预留响应余量。
        predicted = self.filtered_accel + 1.6 * max(0.0, accel - self.filtered_accel)
        # 速度上升时维持同一加速度也需要逐步增扭，临近交接时一并撤下。
        feedforward = 0.00032 * desired
        # 刚脱离静摩擦时，踏板已有回显，车速仍可能在原值停留数帧。
        # 按已实现的车速逐渐开放补油，避免在这段延迟中堆积油门。
        rolling_speed = max(0.0, speed - 0.10)
        ceiling = min(0.012, self.ceiling + 0.002 * rolling_speed)
        rise_rate = min(0.007, 0.0035 + 0.0025 * rolling_speed)
        rate = max(-0.016, min(rise_rate, feedforward + 0.006 * (desired - predicted)))
        if accel >= 4.5:
            rate = -0.016
        requested = self.throttle + rate * dt
        if throttle_echo is not None and rate > 0:
            requested = min(requested, max(self.throttle, throttle_echo + 0.0008))
        self.throttle = max(0.0, min(ceiling, requested))
        return "起步提速"
