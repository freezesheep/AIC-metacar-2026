"""使用简化车辆模型验证汇入、避开路缘和通过终点。"""

import logging
import math
from dataclasses import dataclass
from enum import Enum
from types import SimpleNamespace

from controller import Car, MergeController, Obstacle, Settings
from geometry import obb_overlap
from planning import MergePlan, build_plan, touches_border

logger = logging.getLogger(__name__)
STEP_S = 0.05
CAR_LENGTH = 4.814
CAR_WIDTH = 2.18


def example_map(mirror: float = 1.0):
    motor_vehicle = Enum("DrivingType", {"MOTOR": 1}).MOTOR
    border_type = Enum("LineType", {"SIDE": 2, "DASH": 6})
    start, end = (0.0, 0.0), (32.0, mirror * 3.65)

    def lane(lane_id, x0, x1, center_y):
        center = [(x0, center_y), (x1, center_y)]
        road_edge = center_y + mirror * (-1.75)
        dashed_edge = center_y + mirror * 1.75
        edge = SimpleNamespace(type=border_type.SIDE,
                               path_points=[(x0, road_edge), (x1, road_edge)])
        dash = SimpleNamespace(type=border_type.DASH,
                               path_points=[(x0, dashed_edge), (x1, dashed_edge)])
        left, right = (dash, edge) if mirror > 0.0 else (edge, dash)
        return SimpleNamespace(id=lane_id, width=3.5, path_points=center,
                               left_border=left, right_border=right)

    roads = (
        SimpleNamespace(id="入口", driving_type=motor_vehicle,
                        lanes=(lane("匝道", -4.0, 14.0, 0.0),)),
        SimpleNamespace(id="主路", driving_type=motor_vehicle,
                        lanes=(lane("主车道", 24.0, 60.0, end[1]),)),
    )
    return roads, start, end


@dataclass(frozen=True)
class Result:
    finish_s: float | None
    peak_accel: float
    lateral_peak: float
    touched: bool
    collision: bool
    ended_stationary: bool
    yielded: bool


def simulate(plan: MergePlan, settings: Settings,
             start: tuple[float, float, float], *, temporarily_blocked: bool = False) -> Result:
    controller = MergeController(plan, settings)
    x, y, yaw = start
    speed = peak = lateral_peak = 0.0
    touched = collision = yielded = ended_stationary = False
    finish = None
    for tick in range(round(settings.time_limit_s / STEP_S)):
        t = tick * STEP_S
        traffic = ()
        if temporarily_blocked and t < 12.0:
            ox, oy, heading = plan.path.point_at(plan.merge_end_m + 1.8)
            traffic = (Obstacle(1, ox, oy, heading, 0.0, 0.0, 4.6, 1.8),)
        car = Car(x, y, yaw, speed, CAR_LENGTH, CAR_WIDTH)
        command = controller.update(car, traffic, t, STEP_S)
        lateral_peak = max(lateral_peak, abs(command.lateral_m))
        touched |= touches_border(x, y, yaw, CAR_LENGTH, CAR_WIDTH, plan.borders)
        yielded |= command.blocker is not None and t >= 3.0 and speed < 0.2
        collision |= any(obb_overlap(
            x, y, yaw, CAR_LENGTH, CAR_WIDTH, obj.x, obj.y, obj.yaw, obj.length, obj.width,
        ) for obj in traffic)
        if controller.finished and finish is None:
            finish = t
        if finish is not None and speed <= 0.05:
            ended_stationary = True
            break
        acceleration = 280.0 * command.throttle - 20.0 * command.brake - 0.15 - 0.012 * speed
        next_speed = max(0.0, speed + acceleration * STEP_S)
        peak = max(peak, abs(next_speed - speed) / STEP_S)
        wheel_angle = -settings.max_wheel_angle_rad * command.steering
        yaw += next_speed * math.tan(wheel_angle) / settings.wheelbase_m * STEP_S
        x += next_speed * math.cos(yaw) * STEP_S
        y += next_speed * math.sin(yaw) * STEP_S
        speed = next_speed
    return Result(finish, peak, lateral_peak, touched, collision, ended_stationary, yielded)


def run_demo(settings: Settings) -> int:
    passed = True
    for label, mirror, blocked in (("左侧汇入", 1.0, False), ("右侧汇入并等待前车", -1.0, True)):
        roads, start, end = example_map(mirror)
        plan = build_plan(roads, (), (), start, end, CAR_LENGTH, CAR_WIDTH)
        result = simulate(plan, settings, (*start, 0.0), temporarily_blocked=blocked)
        success = (result.finish_s is not None and result.peak_accel <= 5.0
                   and result.ended_stationary and not (result.touched or result.collision)
                   and (not blocked or result.yielded))
        logger.info("%s | 用时 %s | 最大横偏 %.3f m | 峰值 |a| %.2f m/s² | %s",
                    label, "—" if result.finish_s is None else f"{result.finish_s:.2f} s",
                    result.lateral_peak, result.peak_accel, "通过" if success else "未通过")
        passed &= success
    return 0 if passed else 1
