"""直行灯倒计时的有效期和车头到达停止线的时间估计。"""

import math


class GreenCountdown:
    """只在同一盏灯的同一段绿灯中短时推算，兼容按整秒更新的回显。"""

    _MAX_AGE_S = 1.25

    def __init__(self):
        self.key = None
        self.value = None
        self.sample_time = 0.0
        self.pending = None

    def observe(self, signal, now):
        key = (signal.road_id, signal.light_id) if signal.state == "green" else None
        if self.key != key or now < self.sample_time:
            self.key = key
            self.value = None
            self.pending = None
        if key is None:
            return None
        value = signal.remaining_s
        # 有些接口以固定 0 表示无倒计时。只有先见过正数，0 才可解释为即将切灯。
        valid = (isinstance(value, (int, float)) and math.isfinite(value)
                 and (value > 0 or (value == 0 and self.value is not None)))
        if valid and self.value is not None and value > self.value + 0.5:
            # 同一灯相位的剩余时间突然增加时，再看一帧能否印证。忽略单帧错误放行。
            if self.pending is None or abs(value - self.pending) > 1.0:
                self.pending = value
                valid = False
        else:
            self.pending = None
        if valid and (self.value is None or abs(value - self.value) > 1e-4):
            self.value = value
            self.sample_time = now
            self.pending = None
        if self.value is None:
            return None
        age = now - self.sample_time
        # 冻结或丢失后不能一直使用旧时长，也不能每帧把同一旧值当成新绿灯。
        if age > self._MAX_AGE_S:
            return None
        return max(0.0, self.value - age)


def arrival_time(distance, speed, crossing_speed, acceleration, braking):
    """先按当前速度加减速至路口限速，再估算剩余时间。距离按车头计算。"""
    if distance <= 0:
        return 0.0
    rate = acceleration if speed <= crossing_speed else -braking
    ramp_distance = (crossing_speed**2 - speed**2) / (2 * rate)
    if distance <= ramp_distance:
        end = math.sqrt(max(0.0, speed**2 + 2 * rate * distance))
        return 2 * distance / (speed + end)
    return (crossing_speed - speed) / rate + (distance - ramp_distance) / crossing_speed
