"""可复现的离线车辆模型，包含坡向重力、踏板/转向延迟和换挡回显。"""

import math
from dataclasses import dataclass

from longitudinal import Gear, Sample, clamp


@dataclass
class Plant:
    gradient: tuple[float, float]
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    pedal_lag_s: float = 0.12
    steering_lag_s: float = 0.30
    throttle_gain: float = 160.0
    brake_gain: float = 40.0
    wheelbase_m: float = 2.85
    max_wheel_angle_rad: float = 0.62
    rear_axle_offset_m: float = 0.0
    throttle_lag_s: float | None = None
    noise_mps: float = 0.0
    breakaway_effort_mps2: float = 0.26
    speed: float = 0.0
    gear: Gear = Gear.D
    throttle: float = 0.0
    brake: float = 0.10
    steering: float = 0.0
    accel: float = 0.0
    waiting_gear: Gear = Gear.D
    wait_s: float = 0.0

    def report(self, t):
        noise_amplitude = self.noise_mps if abs(self.speed) > 0.075 else min(0.00015, self.noise_mps)
        signed = self.speed + noise_amplitude * math.sin(31.0 * t)
        z = self.gradient[0] * self.x + self.gradient[1] * self.y
        return Sample(t, self.x, self.y, z, self.yaw, signed, abs(signed), self.gear)

    def step(self, command, dt, steering=0.0):
        old_speed = self.speed
        if command.gear is not self.waiting_gear:
            self.wait_s = 0.0
            self.waiting_gear = command.gear
        if self.gear is not self.waiting_gear:
            self.wait_s += dt
            if self.wait_s >= 0.10:
                self.gear = self.waiting_gear
        pedal_response = -math.expm1(-dt / self.pedal_lag_s) if self.pedal_lag_s else 1.0
        throttle_lag = self.pedal_lag_s if self.throttle_lag_s is None else self.throttle_lag_s
        throttle_response = -math.expm1(-dt / throttle_lag) if throttle_lag else 1.0
        steering_response = -math.expm1(-dt / self.steering_lag_s) if self.steering_lag_s else 1.0
        self.throttle += throttle_response * (command.throttle - self.throttle)
        self.brake += pedal_response * (command.brake - self.brake)
        self.steering += steering_response * (steering - self.steering)
        grade = math.atan(self.gradient[0] * math.cos(self.yaw) + self.gradient[1] * math.sin(self.yaw))
        gravity = 9.81 * math.sin(grade)
        direction = {Gear.D: 1, Gear.R: -1}.get(self.gear, 0)
        effort = direction * min(9.0, self.throttle_gain * self.throttle) - gravity
        resistance = self.breakaway_effort_mps2 if old_speed == 0.0 else 0.15 + 0.065 * abs(old_speed)
        opposing = (resistance + self.brake_gain * self.brake) * dt
        free_speed = old_speed + effort * dt
        self.speed = math.copysign(max(0.0, abs(free_speed) - opposing), free_speed)
        if self.gear is Gear.P:
            self.speed = 0.0
        self.accel = (self.speed - old_speed) / dt
        travel = 0.5 * (self.speed + old_speed) * dt * math.cos(grade)
        turn = travel * math.tan(self.max_wheel_angle_rad * clamp(self.steering, -1.0, 1.0)) / self.wheelbase_m
        next_yaw = self.yaw + turn
        middle_yaw = self.yaw + 0.5 * turn
        offset_x = self.rear_axle_offset_m * (math.cos(next_yaw) - math.cos(self.yaw))
        offset_y = self.rear_axle_offset_m * (math.sin(next_yaw) - math.sin(self.yaw))
        self.x += travel * math.cos(middle_yaw) + offset_x
        self.y += travel * math.sin(middle_yaw) + offset_y
        self.yaw = math.remainder(next_yaw, math.tau)
