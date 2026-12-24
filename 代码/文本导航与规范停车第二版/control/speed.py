"""速度包络、带符号纵向反馈与小油门起步。单位 m、s、m/s。"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from metacar import GearMode, VehicleControl

import config
from control.upshift import UpshiftController


@dataclass(frozen=True)
class DriveLimits:
    speed_kmh: float
    accel_mps2: float
    campus_entrance: bool = False

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in (self.speed_kmh, self.accel_mps2)):
            raise ValueError("驾驶上限必须是有限正数")

    def with_sign(self, speed_kmh):
        return (
            replace(self, speed_kmh=min(self.speed_kmh, speed_kmh))
            if speed_kmh is not None
            else self
        )

    @property
    def speed(self):
        return self.speed_kmh / 3.6

    @property
    def cruise(self):
        # 目标巡航速度由 config.py 的变量设定；仍受任务限速的 92% 封顶。
        kmh = config.CAMPUS_CRUISE_KMH if self.campus_entrance else config.RESIDENTIAL_CRUISE_KMH
        return min(kmh / 3.6, 0.92 * self.speed)

    def entrance_stop_distance(self, speed):
        v = max(0.0, speed)
        return max(config.CAMPUS_STOP_FLOOR_M, v * config.CAMPUS_STOP_DELAY_S + v * v / (2 * self.decel))

    @property
    def accel(self):
        return min(1.7, 0.7 * self.accel_mps2)

    @property
    def decel(self):
        return min(1.8, 0.70 * self.accel_mps2)

    def door_approach_limit(self, remaining_m, *, speed=0.0):
        """从门前低速段起点向前推算限速，最终刹停仍由实时车速和距离控制。"""
        decel = min(self.decel, config.DOOR_PREVIEW_DECEL_MPS2)
        # 给速度环留出收油和建立制动力的时间。只预判降速段，不挪动最终停车点。
        preview = config.DOOR_PREVIEW_S * max(0.0, speed)
        distance = max(0.0, remaining_m - config.DOOR_APPROACH_M - preview)
        slow = config.DOOR_APPROACH_KMH / 3.6
        return min(self.cruise, math.sqrt(slow**2 + 2 * decel * distance))

    @property
    def launch_cap(self):
        return 0.0074 * min(1.0, self.accel_mps2 / 4.5, self.speed / 0.85)


def stop_control(car, *, emergency=False, decel=1.6):
    """保持当前挡位停车。只有单独的停稳确认逻辑可以发 P 挡。"""
    v = abs(car.speed)
    if car.gear == GearMode.PARKING:
        return VehicleControl(gear=car.gear)
    if not math.isfinite(v):
        brake = 0.10
    elif v <= 0.15:
        brake = 0.02
    elif emergency:
        brake = min(0.25, 0.045 + 0.06 * v)
    else:
        brake = max(0.004, (decel - 0.25) / 45)
    return VehicleControl(gear=car.gear, brake=brake)


def _brake_gain(speed):
    # 0.034 踏板在 3～4 m/s 时约减速 1.1 m/s²，低速约 1.8 m/s²。
    return 45.0 - 18.0 * min(1.0, max(0.0, (speed - 1.6) / 1.2))


def _bounded_stop(car, max_decel_mps2):
    """紧急制动但按目标减速度上限给踏板：用于动态让行，避免踏板阶跃造成 |a| 超限。"""
    v = abs(car.speed)
    if max_decel_mps2 is None or car.gear != GearMode.DRIVE or not math.isfinite(v) or v <= config.QUIET_SPEED_MPS:
        return stop_control(car, emergency=True)
    brake = max(0.004, min(0.25, (max_decel_mps2 - 0.25) / _brake_gain(v)))
    return VehicleControl(gear=car.gear, brake=brake)


def obstacle_stop(car, limits: DriveLimits, gap: float, *, emergency=False,
                  accel: float = 0.0, tentative: bool = False, reaction_s=None,
                  max_decel_mps2=None):
    """D 挡避障。gap 已扣车身及净空。emergency 仅用于前视失效等强制停车。

    tentative 只用于感知复核中的可疑框，确认的障碍和车身直接冲突保留紧急制动。
    max_decel_mps2 为动态让行时的目标减速度上限（None 表示沿用原来的紧急制动强度）。
    """
    v = abs(car.speed)
    if emergency:
        return stop_control(car, emergency=True)
    if not math.isfinite(v) or not math.isfinite(accel) or math.isnan(gap) or gap < 0:
        return _bounded_stop(car, max_decel_mps2)
    if v <= config.QUIET_SPEED_MPS or gap == math.inf or car.gear != GearMode.DRIVE:
        return stop_control(car, decel=limits.decel)

    # 实采踏板回显早于车速响应，约 0.2 s 才出现主要减速。只计入半数已生效的
    # 减速度，避免单帧波动高估剩余制动能力。仍在加速时把延迟内的增速算足。
    reaction = config.OBSTACLE_REACTION_S if reaction_s is None else reaction_s
    response = min(0.22, reaction)
    measured = max(0.0, -accel) if car.brake > 0.005 else 0.0
    projected = max(0.0, v + response * (max(0.0, accel) - 0.5 * min(measured, limits.accel_mps2)))
    room = gap - 0.5 * (v + projected) * response
    if tentative:
        # 疑似误检可能把净距投成零。复核期间持续收油减速，越接近静止越轻。
        minimum = 0.0
        target = min(limits.decel, 0.90 + 0.25 * v)
    else:
        if room <= 0.05:
            return _bounded_stop(car, max_decel_mps2)
        minimum = projected**2 / (2 * (room - 0.05))
        # 常规制动额外预留感知时间和 20 cm。进入这段余量时仍按需加力。
        normal_room = room - projected * (reaction - response) - 0.20
        target = max(limits.decel, projected**2 / (2 * max(0.01, normal_room)))

    # 按预期降速后的较高制动增益限制踏板，在即将进入低速区前先回收。
    gain = _brake_gain(v)
    budget = 0.82 * limits.accel_mps2
    soon = v - response * max(measured, min(budget, target))
    # 高速时仍有高增益车辆，不能用低增益标定推算踏板上界。必要制动力
    # 超过舒适上限时先吃掉余量，只有真实剩余距离不足才使用紧急制动。
    peak_gain = 55.0 - 2.0 * min(1.0, max(0.0, (soon - 1.6) / 1.2))
    cap = max(0.004, (budget - 0.25) / peak_gain)
    reserve = max(cap, (0.94 * limits.accel_mps2 - 0.25) / peak_gain)
    available = 0.25 + gain * cap
    if minimum > 0.94 * limits.accel_mps2:
        return _bounded_stop(car, max_decel_mps2)
    target = min(target, max(available, minimum))
    # 踏板已回显而减速度尚未完全建立时，避免连续加压。预估值只用于缓释，
    # 不用于抵扣刹停距离，实物所需最低制动力仍按当前车速和净距兜底。
    upcoming_gain = _brake_gain(soon)
    expected = 0.25 + upcoming_gain * car.brake
    excess = max(0.0, measured - target, expected - target)
    decel = max(minimum, target - 0.45 * excess)
    brake = max(0.004, (decel - 0.25) / (upcoming_gain if tentative else gain))
    if max_decel_mps2 is not None:
        # 动态让行限幅：油门踏板对应的减速度不超过目标上限；实际减速度已偏大时先松踏板。
        cap = max(0.004, (max_decel_mps2 - 0.25) / gain)
        brake = min(brake, cap)
        if measured > max_decel_mps2:
            brake = max(0.004, brake - 0.5 * (measured - max_decel_mps2) / gain)
    if brake > reserve and (car.brake <= .005 or measured + .15 >= minimum):
        # 回显前不因同一脚制动尚未生效而连续加压。收到回显后若减速不足，
        # 允许补足最低制动力。上面的紧急制动判断始终优先。
        brake = reserve
    return VehicleControl(gear=car.gear, brake=brake)


class Longitudinal:
    def __init__(self, limits: DriveLimits):
        self.limits = limits
        self.release = self.launch = self.motion = None
        self.pedal = 0.0
        self.ref: float = 0.0
        self.probe_since = None
        self.probe = limits.launch_cap
        self.upshift = UpshiftController()

    def _breakaway(self, car, t, accel, clear_start):
        """只在首段确实静止且路径畅通时试探静摩擦，实际前移后交还速度环。"""
        lim = self.limits
        normal = min(lim.launch_cap, 0.0070 if t - self.launch < 1.8 else 0.0074)
        if not clear_start or lim.launch_cap >= 0.0070 or lim.speed < 0.85:
            self.probe_since = None
            self.probe = lim.launch_cap
            return normal
        if abs(car.speed) > 0.045 or accel >= 0.55 * lim.accel_mps2:
            self.probe_since = None
            return min(normal, self.probe / 2)
        if car.brake > 0.005 or abs(car.throttle - self.probe) > 0.00055:
            self.probe_since = None
        elif self.probe_since is None:
            self.probe_since = t
        elif t - self.probe_since >= 0.42:
            self.probe = min(0.0070, self.probe + 0.00055)
            self.probe_since = None
        return self.probe

    def update(self, car, t: float, dt: float, accel: float, ceiling: float, distance: float,
               steer: float, *, precision=False, clear_start=False):
        v = car.speed
        lim = self.limits
        # 先回显 D，再给出独立的松刹帧。等待挡位期间不能累积给油量。
        if car.gear != GearMode.DRIVE:
            self.release = None
            self.probe_since = None
            self.probe = lim.launch_cap
            self.upshift.cancel("非 D 挡")
            return VehicleControl(gear=GearMode.DRIVE, brake=0.02)
        if self.release is None:
            self.release = t
        if t - self.release < 0.15 or (self.launch is None and car.brake > 0.005):
            self.upshift.cancel("松刹换挡等待")
            return VehicleControl(gear=GearMode.DRIVE)
        if self.launch is None:
            self.launch = t
        if self.motion is None and v > 0.12:
            self.motion = t
        moving = 0 if self.motion is None else t - self.motion
        # 园区门前最后直段按当前轴向距离制动，避免与上层停车判定重复预留 25 cm。
        reserve, delay = (0.03, config.CAMPUS_STOP_DELAY_S) if precision else (0.15, 0.25)
        stop_speed = math.sqrt(2 * lim.decel * max(0, distance - reserve - delay * max(0, v)))
        target = min(lim.cruise, ceiling, 0.9 + lim.accel * moving, stop_speed)
        # 限速下降立即生效。障碍移开或出弯时只按时间爬升，避免单帧跳回巡航速度。
        self.ref = min(target, self.ref + lim.accel * dt) if self.ref > 0 else target
        predicted = v + max(0, accel) * 0.18
        error = self.ref - v
        brake = 0.0
        threshold = (lim.entrance_stop_distance(v) if precision else
                     0.25 + max(0, v) * 0.25 + v * v / (2 * lim.decel))
        stopping = distance <= threshold
        if self.pedal <= 0 or car.brake > 0.005:
            self.probe_since = None
        if stopping or v > lim.speed or error < -0.12:
            self.pedal = 0
            required = v * v / (2 * max(0.15, distance - 0.12 - 0.12 * max(0, v)))
            decel = min(lim.decel, max(required if stopping else 0, -1.9 * error))
            brake = max(0.004, (decel - 0.25) / 45)
        elif (car.brake > 0.005 or predicted >= lim.speed * 0.97 or accel >= lim.accel_mps2 * 0.84
              or predicted >= min(stop_speed, ceiling) + (0.04 if precision else 0.12)):
            self.pedal = 0
        elif self.motion is None:
            self.pedal = self._breakaway(car, t, accel, clear_start and ceiling >= 0.7)
        elif moving < 0.20:
            self.pedal = min(0.68 * lim.launch_cap, 0.005)
        else:
            # 以响应延迟后的预估速度收油。巡航附近允许小幅修正，不反复清零再爬升。
            desired = max(-lim.decel, min(lim.accel, 1.8 * (self.ref - predicted)))
            soft_start = lim.campus_entrance and v < 2.2
            rise = 0.006 if soft_start else 0.010
            if v < 2.2 and self.pedal >= lim.launch_cap:
                rise = min(rise, 0.0045)
            change = max(-0.018, min(rise, 0.006 * (desired - accel))) * dt
            self.pedal = min(0.075, max(0.0, self.pedal + change))
            if accel > min(2.0, 0.65 * lim.accel_mps2):
                # 同一脚油门的加速回显可持续数帧。用绝对上限，避免对每帧连续折半。
                self.pedal = min(self.pedal, 0.68 * lim.launch_cap)
            if moving < 1.1 or v < 0.12:
                self.pedal = min(self.pedal, lim.launch_cap)
            elif soft_start:
                self.pedal = min(self.pedal, lim.launch_cap + 0.01 * max(0.0, v - 1.6))
        override = self.upshift.step(
            target_mps=self.ref, speed_mps=v, accel=accel, throttle=self.pedal, brake=brake,
            in_drive=True, car_brake=car.brake, dt=dt, moving=self.motion is not None and moving > 1.0,
            remaining=distance, precision=precision,
        )
        if override is not None:
            return VehicleControl(gear=GearMode.DRIVE, throttle=override.throttle,
                                  brake=override.brake, steering=steer)
        return VehicleControl(gear=GearMode.DRIVE, throttle=self.pedal, brake=brake, steering=steer)
