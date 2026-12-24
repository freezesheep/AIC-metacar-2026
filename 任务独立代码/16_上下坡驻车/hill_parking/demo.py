"""带坡向重力、行车制动和驻车挡的简化闭环模型。"""

import math
from dataclasses import dataclass

from .controller import HillParking


@dataclass
class Result:
    phase: str
    time_s: float
    error_m: float
    still_s: float
    max_cross_m: float
    peak_accel_mps2: float
    final_speed_rebound_mps: float
    min_final_accel_mps2: float


def simulate(grade_deg, cruise_kmh=14, length=55.0, dt=0.02, flat_entry_m=0.0,
             pedal_lag_s=0.0, brake_gain=39.0):
    grade = math.radians(grade_deg)
    slope_length = length - flat_entry_m
    end = (flat_entry_m + slope_length * math.cos(grade), 0, slope_length * math.sin(grade))
    controller = HillParking((0, 0, 0), end, cruise_kmh)
    x, y, yaw, speed = 0.0, 0.18, 0.02, 0.0
    max_cross = abs(y)
    peak_accel = 0.0
    slowest_final_speed = math.inf
    final_speed_rebound = 0.0
    min_final_accel = 0.0
    throttle = brake = 0.0
    response = -math.expm1(-dt / pedal_lag_s) if pedal_lag_s else 1.0
    still_frames = 0
    for frame in range(math.ceil(201 / dt) + 1):
        t = frame * dt
        z = max(0.0, x - flat_entry_m) * math.tan(grade)
        cmd = controller.update(t, x, y, yaw, speed, abs(speed), z=z)
        local_grade = grade if x >= flat_entry_m else 0.0
        distance = (end[0] - x) / math.cos(local_grade)
        if distance <= 1.0:
            slowest_final_speed = min(slowest_final_speed, speed)
            final_speed_rebound = max(final_speed_rebound, speed - slowest_final_speed)
        if cmd.phase in ("完成", "超时"):
            return Result(cmd.phase, t, math.hypot(distance, y), still_frames * dt, max_cross, peak_accel,
                          final_speed_rebound, min_final_accel)
        throttle += response * (cmd.throttle - throttle)
        brake += response * (cmd.brake - brake)
        drive = min(6.0, 130.0 * throttle)
        free_speed = speed + (drive - 9.81 * math.sin(local_grade) - 0.12 * speed) * dt
        # 刹车消耗动量；驻车挡锁止。松开刹车时允许上坡倒溜。
        braking = (min(9.0, brake_gain * brake) + 0.14) * dt
        new_speed = math.copysign(max(0.0, abs(free_speed) - braking), free_speed)
        if cmd.park:
            new_speed = 0.0
        if distance <= 1.0:
            min_final_accel = min(min_final_accel, (abs(new_speed) - abs(speed)) / dt)
        peak_accel = max(peak_accel, abs(new_speed - speed) / dt)
        still_frames = still_frames + 1 if new_speed == speed == 0 else 0
        travel = (new_speed + speed) * 0.5 * dt
        yaw -= travel * math.tan(0.70 * cmd.steering) / 2.7
        x += travel * math.cos(local_grade) * math.cos(yaw)
        y += travel * math.sin(yaw)
        speed = new_speed
        max_cross = max(max_cross, abs(y))
    raise RuntimeError("仿真超过时限但未收到超时指令")


def run_demo(cruise_kmh):
    passed = True
    for grade in (15, -15):
        result = simulate(grade, cruise_kmh)
        ok = (result.phase == "完成" and result.time_s <= 200 and result.error_m <= 0.2
              and result.still_s >= 5 and result.max_cross_m < 0.75
              and result.peak_accel_mps2 <= 5)
        print(f"{grade:+d}° | {result.phase} | 用时 {result.time_s:.2f} s | "
              f"停车误差 {result.error_m:.3f} m | 连续静止 {result.still_s:.2f} s | "
              f"最大横偏 {result.max_cross_m:.3f} m | 峰值加速度 {result.peak_accel_mps2:.2f} m/s²"
              f" | 末米最低加速度 {result.min_final_accel_mps2:.2f} m/s²"
              f" | 末米最大车速回升 {result.final_speed_rebound_mps:.3f} m/s"
              f" | {'通过' if ok else '失败'}")
        passed = passed and ok
    return 0 if passed else 1
