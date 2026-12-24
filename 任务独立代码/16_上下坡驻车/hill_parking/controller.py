"""规则 2.16。坐标单位 m，速度 m/s，时间取自仿真时钟。"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Command:
    phase: str
    throttle: float = 0.0
    brake: float = 1.0
    steering: float = 0.0
    park: bool = False
    held_s: float = 0.0


class HillParking:
    def __init__(self, start, end, cruise_kmh):
        if not all(math.isfinite(v) for v in (*start, *end)):
            raise ValueError("起终点坐标无效")
        dx, dy, dz = (b - a for a, b in zip(start, end))
        horizontal = math.hypot(dx, dy)
        if horizontal < 0.1 or not 0 < cruise_kmh < 60:
            raise ValueError("参考直线过短或巡航速度不在 (0, 60) km/h 内")
        self.end = end
        self.ux, self.uy = dx / horizontal, dy / horizontal
        self.heading = math.atan2(dy, dx)
        self.grade = math.atan2(dz, horizontal)
        self.local_grade = self.grade
        self.grade_sample = None
        self.cruise = cruise_kmh / 3.6
        self.speed_integral = 0.0
        self.previous_time = None
        self.previous_speed = 0.0
        self.quiet_since = None
        self.quiet_position = None
        self.finished = False
        self.stopping = False
        self.park_latched = False
        self.command = Command("等待首帧")

    def update(self, t, x, y, yaw, signed_speed, speed, z=None):
        """signed_speed 沿行进方向有符号，speed 为车速大小，独立用于驻车确认。"""
        if not all(math.isfinite(v) for v in (t, x, y, yaw, signed_speed, speed)):
            raise ValueError("定位、车速或时间包含无效值")
        if z is not None and not math.isfinite(z):
            raise ValueError("定位高程无效")
        if t < 0 or speed < 0:
            raise ValueError("仿真时间和车速大小必须非负")
        dt = None if self.previous_time is None else t - self.previous_time
        if dt is not None and (dt < 0 or dt > 0.5):
            raise ValueError("仿真帧不连续，无法确认车辆状态")
        if dt == 0:
            return self.command
        accel = None if dt is None else (signed_speed - self.previous_speed) / dt
        self.previous_time, self.previous_speed = t, signed_speed

        dx, dy = self.end[0] - x, self.end[1] - y
        if z is not None:
            # 用行驶一段距离的高差估算脚下的坡度，停车时避免放大定位噪声。
            if self.grade_sample is None:
                self.grade_sample = (x, y, z)
            px, py, pz = self.grade_sample
            advance = (x - px) * self.ux + (y - py) * self.uy
            if advance >= 0.6:
                self.local_grade = math.atan2(z - pz, advance)
                self.grade_sample = (x, y, z)
        remaining = (dx * self.ux + dy * self.uy) / math.cos(self.grade)
        cross = self.uy * dx - self.ux * dy
        self.error_m = math.hypot(remaining, cross)
        # 进入停车区后锁住制动，避免几厘米的回摆就重新补油。
        stop_distance = 0.19 if signed_speed >= 0.7 else 0.16
        if self.local_grade < 0 and signed_speed > 0:
            # 下坡踏板有响应延迟，车速偏高时须在目标区前就建立制动力。
            stop_distance = max(stop_distance, min(0.6, 0.06 + signed_speed**2 / (2 * 2.2)))
        if remaining <= stop_distance:
            self.stopping = True
        elif self.stopping and remaining > 0.24 and speed <= 0.02:
            self.stopping = False
            self.park_latched = False
            self.speed_integral = 0.0
        if t > 200 and not self.finished:
            self.command = Command("超时", park=speed <= 0.05)
        elif self.finished:
            self.command = Command("完成", brake=self.command.brake, park=True, held_s=5.0)
        elif self.stopping:
            self.command = self._stop(t, x, y, speed, accel, remaining, dt or 0.0)
        else:
            self.quiet_since = None
            self.command = self._approach(remaining, cross, yaw, signed_speed, dt or 0.0)
        return self.command

    def _approach(self, remaining, cross, yaw, speed, dt):
        # 末段按制动距离连续降速。停车区前保留进场速度，避免坡上提前停住再起步。
        decel = 0.75
        envelope = math.sqrt(2 * decel * max(0.0, remaining - 0.06))
        target = min(self.cruise, max(0.85, envelope))
        error = target - speed
        # 减速时保留巡航学到的坡道维持力，避免沿途的负速度误差耗尽爬坡油门。
        # 明显掉速时仍可向上修正，覆盖从平路驶入局部陡坡的情况。
        if target == self.cruise or error > 0.15:
            correction = max(-0.6, min(0.6, error)) * dt
            self.speed_integral = max(-9.0, min(9.0, self.speed_integral + correction))
        planned_decel = min(decel, max(0.0, 2 * (speed - 0.75))) if envelope < self.cruise else 0.0
        accel = max(-2.5, min(1.2, 2.2 * error - planned_decel)) + 0.55 * self.speed_integral
        # 重力沿坡分量提供基础踏板，速度反馈修正局部坡度与阻力的偏差。
        effort = accel + 9.81 * math.sin(self.local_grade)
        throttle = min(1.0, max(0.0, effort / 160.0))
        brake = min(1.0, max(0.0, -effort / 45.0))
        target_heading = self.heading + math.atan2(-cross, max(4.5, 0.65 * abs(speed)))
        heading_error = math.remainder(target_heading - yaw, math.tau)
        steering = max(-0.42, min(0.42, -1.3 * heading_error))
        return Command("巡航" if target == self.cruise else "减速", throttle, brake, steering)

    def _stop(self, t, x, y, speed, accel, remaining, dt):
        # 换 P 的速度随帧间隔收紧，限制锁止瞬间的速度阶跃。P 挡在一次停车内保持。
        if speed <= min(0.035, 1.5 * dt):
            self.park_latched = True
        quiet = (self.error_m <= 0.2 and speed <= 0.005
                 and accel is not None and abs(accel) <= 0.03)
        if not quiet:
            self.quiet_since = None
        elif (self.quiet_since is None
              or math.dist((x, y), self.quiet_position) > 0.005):
            self.quiet_since, self.quiet_position = t, (x, y)
        held = 0.0 if self.quiet_since is None else t - self.quiet_since
        self.finished = held >= 5.0
        if self.finished:
            phase = "完成"
        elif self.error_m > 0.2:
            phase = "目标区外制动"
        else:
            phase = "驻车" if self.park_latched else "制动"
        # 正向停车按可用距离分配制动力。接近零速时平滑转为克服坡向重力的保持力。
        gravity = 9.81 * math.sin(self.local_grade)
        required = speed**2 / (2 * max(0.02, remaining - 0.04))
        decel = max(1.4, min(2.8, required))
        braking = max(0.3, decel - gravity) / 45.0
        holding = (abs(gravity) + 1.0) / 35.0
        blend = max(0.0, min(1.0, 1.0 - speed / 0.18))
        target = braking + blend * (holding - braking)
        previous_brake = self.command.brake if self.command.phase != "等待首帧" else 0.0
        if self.park_latched or self.previous_speed < 0:
            target = holding
            if not self.park_latched:
                phase = "防溜制动"
        elif accel is not None and accel < -3.0:
            # 上一帧已减速过快时释放部分踏板，给平台的 -5 m/s² 下限留余量。
            target = min(target, max(0.0, self.command.brake + (accel + 3.0) / 45.0))
        elif accel is not None and speed > 0.18 and accel > -decel + 0.3:
            # 弱制动模型需要持续补偿踏板增益误差，补偿只在车速仍明显偏高时生效。
            target = max(target, min(0.25, previous_brake + 0.08 * (accel + decel) * dt))
        brake = min(target, previous_brake + 0.65 * dt)
        return Command(phase, brake=brake, park=self.park_latched, held_s=held)
