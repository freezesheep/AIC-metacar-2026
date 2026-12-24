"""简化车辆闭环。验证出口排队、红灯停稳和驶离路口。"""

import logging
import math
from collections import deque
from dataclasses import dataclass

from controller import Car, Gear, IntersectionController, Settings, Signal, Traffic
from geometry import PolylinePath, obb_overlap

logger = logging.getLogger(__name__)
STEP_S = 0.05
STOP_LINE_M = 28.0
EXIT_LINE_M = 46.0


@dataclass(frozen=True)
class Result:
    finish_s: float | None
    entry_s: float | None
    green_wait_front_m: float | None
    red_wait_front_m: float | None
    peak_accel: float
    collision: bool
    blocked_entry: bool
    signal_violation: bool
    parked: bool


def simulate(settings: Settings, red_until: float, queue_release: float,
             braking_gain: float = 20.0) -> Result:
    path = PolylinePath(((0.0, 0.0), (103.0, 0.0)))
    controller = IntersectionController(path, STOP_LINE_M, EXIT_LINE_M, settings)
    x = y = speed = yaw = 0.0
    finish = entry = green_wait = red_wait = None
    peak_accel = 0.0
    collision = parked = False
    feedback = deque([(Gear.DRIVE, 0.0)] * 2)
    previous_phase = None
    for tick in range(int(settings.time_limit_s / STEP_S) + 1):
        t = tick * STEP_S
        queue_time = max(0.0, t - queue_release)
        move = 0.6 * queue_time ** 2 if queue_time < 4.0 else 9.6 + 4.8 * (queue_time - 4.0)
        queue_speed = min(4.8, 1.2 * queue_time)
        traffic = (
            Traffic(11, 50.0 + move, 0.0, 0.0, queue_speed, 0.0, 4.6, 1.85),
            Traffic(12, 58.0 + move, 0.0, 0.0, queue_speed, 0.0, 4.6, 1.85),
        )
        green = t >= red_until
        signal = Signal("green" if green else "red")
        gear, brake_feedback = feedback.popleft()
        parked |= gear is Gear.PARK
        car = Car(x, y, yaw, speed, 4.8, 1.95, gear, brake_feedback)
        command = controller.update(car, traffic, signal, t, STEP_S)
        feedback.append((command.gear, 1.0 if command.gear is Gear.PARK else command.brake))
        if command.entered and entry is None:
            entry = t
        stopped = 0.0 < command.front_distance_m <= 3.0 and speed <= 0.08
        if stopped and command.phase == "出口阻塞":
            green_wait = command.front_distance_m
        if stopped and command.phase == "红灯停车":
            red_wait = command.front_distance_m
        collision |= any(obb_overlap(
            x, y, yaw, car.length, car.width, obj.x, obj.y, obj.yaw, obj.length, obj.width
        ) for obj in traffic)
        if command.phase != previous_phase:
            logger.debug("%.2f s | %s | 车头距线 %.2f m | 出口净空 %s",
                         t, command.phase, command.front_distance_m, command.exit_gap_m)
            previous_phase = command.phase
        if command.finished:
            finish = t
            break

        acceleration = 280.0 * command.throttle - braking_gain * command.brake - 0.15 - 0.012 * speed
        new_speed = 0.0 if gear is Gear.PARK else max(0.0, speed + acceleration * STEP_S)
        peak_accel = max(peak_accel, abs(new_speed - speed) / STEP_S)
        wheel_angle = -settings.max_wheel_angle_rad * command.steering
        yaw += new_speed * math.tan(wheel_angle) / settings.wheelbase_m * STEP_S
        x += new_speed * math.cos(yaw) * STEP_S
        y += new_speed * math.sin(yaw) * STEP_S
        speed = new_speed
    return Result(finish, entry, green_wait, red_wait, peak_accel, collision,
                  controller.blocked_entry, controller.signal_violation, parked)


def run_demo(settings: Settings) -> int:
    scenarios = (
        ("全程绿灯，出口先堵后通", 0.0, 19.0, 20.0),
        ("红灯停车，转绿后仍需等出口", 19.0, 26.0, 13.0),
    )
    passed = True
    for name, red_until, release, brake_gain in scenarios:
        observed = simulate(settings, red_until, release, brake_gain)
        ok = (observed.finish_s is not None and observed.entry_s is not None
              and observed.entry_s >= max(red_until, release)
              and observed.green_wait_front_m is not None
              and (not red_until or observed.red_wait_front_m is not None)
              and observed.parked
              and not (observed.collision or observed.blocked_entry or observed.signal_violation))
        def show(value, unit):
            return "—" if value is None else f"{value:.2f} {unit}"

        logger.info("%s | 红灯停车距线 %s | 绿灯等待距线 %s | P 挡 %s | 进路口 %s | 完成 %s | 峰值 |a| %.2f m/s² | %s",
                    name, show(observed.red_wait_front_m, "m"), show(observed.green_wait_front_m, "m"),
                    "已确认" if observed.parked else "未确认",
                    show(observed.entry_s, "s"), show(observed.finish_s, "s"), observed.peak_accel,
                    "通过" if ok else "未通过")
        passed &= ok
    return 0 if passed else 1
