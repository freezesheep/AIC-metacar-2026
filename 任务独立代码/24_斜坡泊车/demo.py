"""同一入口运行四组完整坡道泊车闭环。"""

import math
from dataclasses import dataclass

from controller import ParkingController
from geometry import PolylinePath
from longitudinal import Gear
from planner import Box, Car, Lane, Pose, clear, fits, make_plan
from simulation import Plant


@dataclass(frozen=True)
class Result:
    t: float
    peak_accel: float
    still_s: float
    rollback: float
    parked: bool
    inside: bool
    collision: bool
    crossed_line: bool
    phases: tuple
    gears: tuple
    slot_id: int
    center_error: float
    fault: str | None

    @property
    def passed(self):
        return (self.parked and self.inside and not self.collision and not self.crossed_line
                and self.still_s >= 5.0 and self.rollback <= 0.05 and self.peak_accel <= 5.0)


def scene(grade, side, stop_line=True):
    gradient = (math.tan(math.radians(grade)), 0.0)
    slots = tuple(Box(i + 1, x, side * 3.02, 0.0, 6.10, 2.66, gradient[0] * x)
                  for i, x in enumerate((-6.25, 0.0, 6.25)))
    parked = tuple(Box(11 + i, x, side * 3.08, 0.0, 4.18, 1.82, gradient[0] * x)
                   for i, x in enumerate((-6.25, 6.25)))
    borders = (
        ("MIDDLE_LINE", ((-30.0, -side * 1.77), (21.0, -side * 1.77))),
        ("SIDE_LINE", ((-30.0, side * 1.75), (21.0, side * 1.75))),
        ("SOLID_LINE", ((-10.0, side * 4.55), (10.0, side * 4.55))),
    )
    lines = (((12.90, -1.77), (12.90, 1.77)),) if stop_line else ()
    lane = Lane(PolylinePath(((-30.0, 0.0), (21.0, 0.0)), "离线坡道"),
                borders, lines, gradient, "离线道路高程")
    return Car(4.81, 2.18, 2.70, 0.70), lane, slots, parked


def simulate(settings, grade, side, stop_line=True, dt=0.04, steer_lag=0.32, start=(-18.0, 0.07, 0.012)):
    car, lane, slots, parked = scene(grade, side, stop_line)
    plant = Plant(lane.gradient, *start, steering_lag_s=steer_lag, noise_mps=0.019,
                  wheelbase_m=car.wheelbase, max_wheel_angle_rad=car.wheel_angle)
    plan = make_plan(Pose(*start), car, (lane,), slots, parked, end=slots[1].xy)
    controller = ParkingController(plan, car, settings)
    peak = still_s = 0.0
    collision = crossed = False
    phases, gears = [], []
    for frame in range(math.ceil(settings.time_limit_s / dt) + 1):
        t = frame * dt
        command = controller.update(plant.report(t), parked)
        if not phases or phases[-1] != command.phase:
            phases.append(command.phase)
        if not gears or gears[-1] != plant.gear:
            gears.append(plant.gear)
        assert (command.pedals.throttle * command.pedals.brake == 0.0
                or command.pedals.phase == "坡道起步叠加")
        if command.pedals.gear is not plant.gear:
            assert abs(plant.speed) < controller.drive.SHIFT_SPEED_MPS
        plant.step(command.pedals, dt, command.steering)
        peak = max(peak, abs(plant.accel))
        still_s = still_s + dt if plant.speed == plant.accel == 0.0 else 0.0
        pose = Pose(plant.x, plant.y, plant.yaw)
        collision = collision or not clear(pose, car, parked, ())
        crossed = crossed or not clear(pose, car, (), plan.borders)
        if stop_line and plant.gear is Gear.D:
            front_x = plant.x + car.length / 2 * math.cos(plant.yaw) + car.width / 2 * abs(math.sin(plant.yaw))
            crossed = crossed or front_x > 12.90
        if controller.completed or controller.fault:
            break
    return Result(t, peak, still_s, controller.drive.max_rollback_m, controller.completed,
                  fits(pose, car, plan.slot), collision, crossed, tuple(phases), tuple(gears),
                  plan.slot.id, math.dist(pose.xy, plan.slot.xy), controller.fault)


def run_demo(settings):
    passed = True
    for grade in (-15, 15):
        for side in (-1, 1):
            result = simulate(settings, grade, side)
            print(f"{grade:+}° {'左' if side > 0 else '右'}侧 | "
                  f"{result.t:.2f} s | 峰值 |a| {result.peak_accel:.2f} m/s² | "
                  f"溜车 {result.rollback * 100:.2f} cm | 车位中心差 {result.center_error:.2f} m | "
                  f"静止 {result.still_s:.2f} s | {result.fault or ('通过' if result.passed else '失败')}")
            passed &= result.passed
    return 0 if passed else 1
