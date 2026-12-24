"""功能区入口直行近拍。仅在 D 挡已确认后调用，每次起步新建 Pedals。"""

import math


class Pedals:
    """输入带符号纵速和目标速度（m/s）、仿真步长（s），返回互斥油门和刹车。"""

    CREEP_S = 0.30
    PROBE_S = 0.12
    PROBE_START = 0.004
    PROBE_STEP = 0.0002
    MAX_DRIVE = 0.04
    RAMP = 0.60  # m/s²
    RESPONSE_S = 0.36  # 油门回显约滞后 1～2 帧，车速响应还会继续滞后
    MAX_FEED_S = 0.60  # 低速时实采多次经过 0.4 s 才开始提速
    FEED_LIMIT = 0.0064

    def __init__(self):
        self.last_speed = self.last_target = None
        self.accel = self.pedal = self.timer = 0.0
        self.reference = 0.30
        self.window_speed = 0.0
        self.moving = False
        self.drive_gain, self.brake_gain = 240.0, 50.0
        self.launch_pedal = 0.0
        self.coast_s = self.feed_s = 0.0

    @staticmethod
    def _learn(gain, sample):
        return 0.75 * gain + 0.25 * min(2 * gain, max(0.5 * gain, sample))

    def _observe(self, speed, dt):
        rate = 0.0
        if self.last_speed is not None and dt > 0:
            rate = max(-6.0, min(6.0, (speed - self.last_speed) / dt))
            self.accel += 0.25 * (rate - self.accel)
            if self.pedal >= 0.004 and self.accel >= 0.3 and rate > 0:
                self.drive_gain = self._learn(self.drive_gain, (self.accel + 0.15) / self.pedal)
            elif self.pedal <= -0.004 and rate <= -0.3:
                self.brake_gain = min(100, max(12, self._learn(self.brake_gain, rate / self.pedal)))
        self.last_speed = speed
        return rate

    def _start(self, dt):
        # 零油门蠕行。静摩擦未解除才逐级试探，前进不使用大油门脉冲。
        self.timer += dt
        wait = self.PROBE_S if self.pedal > 0 else self.CREEP_S
        if self.timer < wait:
            return max(0.0, self.pedal)
        self.timer = 0.0
        return self.pedal + self.PROBE_STEP if self.pedal > 0 else self.PROBE_START

    def _delayed_drive(self, speed, target, dt, rate):
        """静摩擦解除后突然提速的场景。用起步油门定上限，留出收油后的响应时间。"""
        self.coast_s = max(0., self.coast_s-dt)
        if speed > target + .12:
            self.feed_s = 0.
            self.coast_s = self.RESPONSE_S
            return -min(.028, (speed-target)*2.6/self.brake_gain)
        # 滑行的自然降速约为 0.27 m/s²。车速已回升时及时收油，不追着瞬时误差加油。
        margin = min(.22, .40*target)
        if rate > .18 or speed >= target-margin or self.feed_s >= self.MAX_FEED_S:
            if self.pedal > 0 or rate > .18:
                self.coast_s = self.RESPONSE_S
            self.feed_s = 0.
            return 0.
        if self.coast_s > 0:
            return 0.
        self.feed_s += dt
        return min(self.FEED_LIMIT, self.launch_pedal)

    def _command(self, speed, target, dt, rate):
        if target <= 0:
            # 收油并持续行车制动，接近静止后由上层接管。
            return -min(1.35, max(0.5, 2.5 * abs(speed))) / self.brake_gain
        if not self.moving:
            if speed < 0.15:
                return self._start(dt)
            self.moving, self.timer = True, 0.0
            if self.pedal > 0:
                # 高增益起步时，首个有效响应比滞后的低通值更能提示过冲。
                launch = max(0.12, self.accel, rate if rate > 1.0 else 0.0)
                self.drive_gain = max(12.0, (launch + 0.15) / self.pedal)
                # 同时检查滤波后的加速度，避免单帧测速噪声误触发长时间滑行。
                if self.pedal >= .005 and launch > 1.0 and self.accel >= .48:
                    self.launch_pedal = self.pedal
                    self.coast_s = self.RESPONSE_S
                    return 0.
                if speed < target - 0.06 and launch < 1.25:
                    return self.pedal * 0.65
        if self.launch_pedal:
            return self._delayed_drive(speed, target, dt, rate)
        # 低速回显抖动可能提前结束静摩擦探测。持续停滞才降低增益估计、缓慢补油。
        self.timer += dt
        if self.timer >= 0.5:
            if speed < target - 0.06 and speed - self.window_speed < 0.04:
                self.drive_gain = max(12.0, self.drive_gain * 0.75)
            self.timer, self.window_speed = 0.0, speed
        self.reference = min(target, max(speed, self.reference + self.RAMP * dt))
        error = self.reference - speed
        desired = min(0.95, max(-1.4, 3.5 * error))
        effort = desired + 0.35 * (desired - self.accel)
        if speed > target + 0.04 or self.accel > 4.0:
            return min(0.0, effort) / self.brake_gain
        if speed >= target:
            return 0.0
        return max(0.0, effort + 0.15) / self.drive_gain

    def update(self, speed: float, target: float, dt: float) -> tuple[float, float]:
        if not all(map(math.isfinite, (speed, target, dt))) or not 0 <= dt <= 1:
            raise ValueError("踏板输入无效")
        if dt == 0 and self.last_target == target:
            return max(self.pedal, 0.0), max(-self.pedal, 0.0)
        self.last_target = target
        rate = self._observe(speed, dt)
        requested = self._command(speed, target, dt, rate)
        # 增油缓变，收油和行车制动不等待。
        limit = max(self.PROBE_START, self.pedal + 0.04 * dt)
        self.pedal = min(self.MAX_DRIVE, limit, max(-0.10, requested))
        return max(self.pedal, 0.0), max(-self.pedal, 0.0)
