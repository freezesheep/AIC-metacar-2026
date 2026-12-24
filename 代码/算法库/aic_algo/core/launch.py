"""平路 D 挡从静止出发的踏板控制。

任务 1（车辆直行）实测标定：0.0070 和 0.0074 能起步，0.0094 已出现超过
5 m/s² 的峰值。该类只负责推动静止车辆，首轮加速度回落后交回车速控制。

用于平路、D 挡前进的静止起步。调用方先处理车距、限速和制动条件，再传入
允许的目标车速。坡道、倒车和泊车蠕行各有单独的起步条件和参数。
"""

# 实跑标定中 0.0070 和 0.0074 能起步，0.0094 已出现超过 5 m/s² 的峰值。
START_THROTTLE = 0.0070
MAX_START_THROTTLE = 0.0074
BOOST_AFTER_S = 1.65
BOOST_STEP = 0.0004
MIN_ROLL_THROTTLE = 0.0048
ACCEL_GUARD_MPS2 = 3.0
# 首动深压：车一动就立即把油门压到破静摩擦踏板的一定比例并保持一小段，
# 靠滞后驱动力越过摩擦过渡区，避免驱动力建立滞后的二次冲击。
FIRST_MOVE_RATIO = 0.5
FIRST_MOVE_HOLD_S = 0.30


class ProgressStart:
    """按已执行踏板下的前移距离判定起步，允许车速在蠕行时短暂回落。"""

    WINDOW_S = 0.32
    MIN_TRAVEL_M = 0.012

    def __init__(self, initial: float, ceiling: float, *, release_accel_mps2: float = 2.2) -> None:
        self.initial = initial
        self.ceiling = ceiling
        self.release_accel_mps2 = release_accel_mps2
        self.throttle = 0.0
        self.last_time = None
        self.last_speed = 0.0
        self.window_time = 0.0
        self.window_station = 0.0
        self.settle_until = 0.0

    def _ease_throttle(self, accel, elapsed_s):
        self.throttle = min(self.throttle, self.initial * 0.70)

    def update(self, *, progress_m, speed, target_speed, elapsed_s, drive_ready,
               throttle_echo=None):
        if not drive_ready:
            self.throttle = self.window_time = 0.0
            self.last_time = None
            self.settle_until = 0.0
            return "起步等待松刹"
        if self.last_time is None:
            if speed >= 0.03:
                return None
            self.throttle = self.initial
        dt = elapsed_s - self.last_time if self.last_time is not None else 0.0
        self.last_time = elapsed_s
        accel = (speed - self.last_speed) / dt if 0.0 < dt <= 0.2 else 0.0
        self.last_speed = speed

        if accel >= self.release_accel_mps2:
            self._ease_throttle(accel, elapsed_s)
            self.settle_until = elapsed_s + 0.24
        matched = throttle_echo is None or abs(throttle_echo - self.throttle) <= 0.00021
        if not matched or elapsed_s < self.settle_until or not 0.0 < dt <= 0.2:
            self.window_time = 0.0
        else:
            if self.window_time == 0.0:
                self.window_station = progress_m
            self.window_time += dt
            if self.window_time >= self.WINDOW_S:
                travel = progress_m - self.window_station
                self.window_time = 0.0
                if travel >= self.MIN_TRAVEL_M and speed >= 0.025 and abs(accel) < self.release_accel_mps2:
                    return None
                if travel < self.MIN_TRAVEL_M and speed < min(0.12, target_speed) and accel < 0.4:
                    self.throttle = min(self.ceiling, self.throttle + BOOST_STEP)
        return "静止起步"


class LoadAwareStart(ProgressStart):
    """大阻力起步后，在动力已经建立时收油，掉速时及时交还速度环。"""

    LOAD_THRESHOLD = 0.0088

    def update(self, *, progress_m, speed, target_speed, elapsed_s, drive_ready, throttle_echo=None):
        if self.last_time is None:
            self.origin_m = progress_m
            self.sent_at = elapsed_s
            self.echo_delay = None
        elif self.echo_delay is None and throttle_echo == self.throttle:
            self.echo_delay = elapsed_s - self.sent_at
        falling = speed < self.last_speed
        loaded = self.throttle > self.LOAD_THRESHOLD and speed >= 0.025
        # 首次油门回显较慢时，收油也会晚到，已有首动就提早卸掉破静摩擦的余量。
        soft_limit = 0.25 if self.echo_delay is not None and self.echo_delay >= 0.15 else 0.30
        self.release_accel_mps2 = soft_limit if loaded else 0.90
        phase = super().update(progress_m=progress_m, speed=speed, target_speed=target_speed,
                               elapsed_s=elapsed_s, drive_ready=drive_ready, throttle_echo=throttle_echo)
        # 踏板已经推动了车身，掉速时不必等收油窗口和下一个完整观察窗都结束。
        if drive_ready and falling and speed >= 0.20 and progress_m - self.origin_m >= self.MIN_TRAVEL_M:
            return None
        return phase

    def _ease_throttle(self, accel, elapsed_s):
        # 破静摩擦时先卸掉一部分力，等待回显。动力快速增长时直接退回小油门。
        if (self.throttle <= self.LOAD_THRESHOLD or accel >= 3.0
                or (self.last_speed > 0.38 and accel >= 1.5)):
            super()._ease_throttle(accel, elapsed_s)
        elif elapsed_s >= self.settle_until:
            reduction = max(0.22 if self.last_speed < 0.08 else 0.15, 0.15 * accel)
            self.throttle *= 1.0 - reduction


class StandingStart:
    """负责推动静止车辆，首轮加速度回落后交回车速控制。"""

    echo_tolerance = BOOST_STEP / 2

    def __init__(self, *, start_throttle: float = START_THROTTLE,
                 max_start_throttle: float = MAX_START_THROTTLE,
                 boost_after_s: float = BOOST_AFTER_S,
                 rolling_throttle: float = MIN_ROLL_THROTTLE,
                 probe_stationary_speed_mps: float = 0.015,
                 handoff_speed_mps: float = 0.35,
                 probe_window_drift_m: float = 0.0,
                 recover_slow_roll: bool = False) -> None:
        self.start_throttle = start_throttle
        self.max_start_throttle = max_start_throttle
        self.boost_after_s = boost_after_s
        self.rolling_throttle = rolling_throttle
        self.probe_stationary_speed_mps = probe_stationary_speed_mps
        self.handoff_speed_mps = handoff_speed_mps
        self.probe_window_drift_m = probe_window_drift_m
        self.recover_slow_roll = recover_slow_roll
        self.probe_origin_m = 0.0
        self.throttle = 0.0
        self.origin_m: float | None = None
        self.previous_time: float | None = None
        self.previous_speed = 0.0
        self.previous_accel = 0.0
        self.drive_time_s = 0.0
        self.settled_s = 0.0
        self.moving = False
        self.first_move_done = False
        self.first_move_hold_s = 0.0

    def update(self, *, progress_m: float, speed: float, target_speed: float,
               elapsed_s: float, drive_ready: bool,
               throttle_echo: float | None = None) -> str | None:
        if self.origin_m is None and speed >= 0.03:
            return None  # 进入元素时已有车速，直接交给车速控制。
        if target_speed <= 0.03 or (self.throttle == 0.0 and target_speed <= speed):
            return None

        dt = 0.0 if self.previous_time is None else elapsed_s - self.previous_time
        if not 0.0 < dt <= 0.2:
            dt = 0.0
        accel = (speed - self.previous_speed) / dt if dt else 0.0
        predicted_accel = accel + 2.0 * max(0.0, accel - self.previous_accel)
        self.previous_time = elapsed_s
        self.previous_speed = speed
        self.previous_accel = accel

        if not drive_ready:
            self.origin_m = None
            self.throttle = 0.0
            self.drive_time_s = self.settled_s = 0.0
            self.moving = False
            self.first_move_done = False
            self.first_move_hold_s = 0.0
            return "起步等待松刹"

        if self.throttle == 0.0:
            self.origin_m = progress_m
            self.throttle = self.start_throttle
            return "静止起步"

        # 可读到油门回显时，只累计当前探测踏板已实际接入的观察时间。
        # 否则首帧积压会使多次补油都发生在车辆对第一脚作出响应之前。
        if throttle_echo is None or abs(throttle_echo - self.throttle) <= self.echo_tolerance + 1e-9:
            if self.drive_time_s == 0.0:
                self.probe_origin_m = progress_m
            self.drive_time_s += dt
        else:
            self.drive_time_s = 0.0
        advance = progress_m - self.origin_m
        # 踏板回显和车轮响应有延迟。速度、前移和加速度的迹象都用来阻止补油。
        if advance >= 0.0008 and speed >= 0.015:
            self.moving = True
        if self.moving and not self.first_move_done:
            self.first_move_done = True
            self.first_move_hold_s = FIRST_MOVE_HOLD_S
            self.throttle *= FIRST_MOVE_RATIO
        if self.first_move_hold_s > 0.0:
            # 深压期间保持低油门，不再按加速度 guard 补油/降压。
            self.first_move_hold_s -= dt
            self.drive_time_s = 0.0
            if self.first_move_hold_s <= 0.0:
                self.throttle = max(self.throttle, self.rolling_throttle)
        elif self.moving and dt and accel > 0.6 and predicted_accel >= ACCEL_GUARD_MPS2:
            self.throttle = min(self.throttle, max(
                self.rolling_throttle,
                self.throttle * (ACCEL_GUARD_MPS2 / predicted_accel),
            ))
        elif (self.recover_slow_roll and self.moving and self.drive_time_s >= self.boost_after_s
              and target_speed > speed + 0.35 and speed < self.handoff_speed_mps and accel < 0.20):
            # 一次首动不能证明车辆仍在走。按已生效踏板窗口内的真实位移区分再起步和蠕行。
            distance = abs(progress_m - self.probe_origin_m)
            if speed < 0.01 and distance <= self.probe_window_drift_m:
                self.origin_m = progress_m
                self.moving = self.first_move_done = False
                self.settled_s = 0.0
                self.throttle = self.start_throttle
            elif distance < self.handoff_speed_mps * self.drive_time_s:
                self.throttle = min(self.max_start_throttle, self.throttle + BOOST_STEP)
        elif (not self.moving and self.start_throttle <= self.throttle < self.max_start_throttle and
              self.drive_time_s >= self.boost_after_s and
              speed < self.probe_stationary_speed_mps and accel < 0.20 and
              (abs(advance) < 0.0008 or
               (speed < 0.01 and self.probe_window_drift_m > 0.0 and
                abs(progress_m - self.probe_origin_m) <= self.probe_window_drift_m))):
            self.throttle = min(self.max_start_throttle, self.throttle + BOOST_STEP)
            self.drive_time_s = 0.0

        if (self.probe_window_drift_m or self.recover_slow_roll) and self.drive_time_s >= self.boost_after_s:
            # 对正段会有毫米级蠕动。下一次探测观察最近一个完整回显窗口。
            self.drive_time_s = 0.0

        handoff_speed = min(0.35, 0.8 * target_speed)
        if self.first_move_done and self.first_move_hold_s <= 0.0:
            handoff_speed = min(handoff_speed, self.handoff_speed_mps)
        if self.moving and advance >= 0.015 and speed >= handoff_speed and abs(accel) <= 2.4:
            self.settled_s += dt
            if self.settled_s >= 0.12:
                return None
        else:
            self.settled_s = 0.0
        return "起步稳定滚动" if self.moving else "静止起步"
