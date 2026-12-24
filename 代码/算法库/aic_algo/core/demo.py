"""离线连续场景演示：车辆直行 → 直角转弯 → 车辆变道。

用同一辆简化车辆模型走完整条连续路线，在每个元素终点切换
``sub_scene_name``，由 :class:`ContinuousDispatcher` 调用各任务目录里
已经验证过的 controller。
"""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace

from .dispatcher import ContinuousDispatcher
from .model import VehicleState

log = logging.getLogger(__name__)

STEP_S = 0.05
WHEELBASE_M = 2.70
MAX_WHEEL_ANGLE_RAD = 0.70
THROTTLE_ACCEL_MPS2 = 300.0
BRAKE_DECEL_MPS2 = 20.0
ROLLING_DRAG_MPS2 = 0.15
SPEED_DRAG_PER_MPS = 0.01
LENGTH_M = 4.81
WIDTH_M = 2.18
ROAD_HALF_WIDTH_M = 3.5
LANE_CHANGE_M = 3.5


def _point(x, y, z=0.0):
    return SimpleNamespace(x=x, y=y, z=z)


def _smoothstep(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def _route():
    """直行 60 m → 半径 30 m 右转（转向 -y）→ 55 m 沿 -y 右移 3.5 m 变道。"""
    points: list[tuple[float, float]] = []
    x = 0.0
    while x < 60.0 - 1e-9:
        points.append((x, 0.0))
        x += 1.0
    count = 30
    for index in range(count + 1):
        angle = math.pi / 2.0 * index / count
        points.append((90.0 - 30.0 * math.cos(angle),
                       -30.0 * math.sin(angle)))
    count = 55
    for index in range(1, count + 1):
        ratio = index / count
        points.append((
            90.0 - LANE_CHANGE_M * _smoothstep(ratio),
            -30.0 - 55.0 * ratio,
        ))
    return tuple(points)


def _elements():
    return (
        ("车辆直行", (0.0, 0.0), (60.0, 0.0), 0.0, 0.0),
        ("直角转弯", (60.0, 0.0), (90.0, -30.0), 0.0, 0.0),
        ("车辆变道", (90.0, -30.0), (86.5, -85.0), 0.0, 0.0),
    )


def _static_data(route):
    elements = _elements()
    subscenes = [
        SimpleNamespace(
            name=name,
            start_point=_point(start[0], start[1], start_z),
            end_point=_point(end[0], end[1], end_z),
        )
        for name, start, end, start_z, end_z in elements
    ]
    return SimpleNamespace(
        route=tuple(_point(x, y) for x, y in route),
        roads=(),
        sub_scenes=tuple(subscenes),
        map_path="",
    )


class _Plant:
    def __init__(self, x: float, y: float, yaw: float) -> None:
        self.x, self.y, self.yaw = x, y, yaw
        self.speed = 0.0
        self.accel = 0.0

    def step(self, command, dt: float) -> None:
        old = self.speed
        drag = ROLLING_DRAG_MPS2 + SPEED_DRAG_PER_MPS * old
        if old < 1e-6 and command.throttle * THROTTLE_ACCEL_MPS2 <= drag:
            drag = command.throttle * THROTTLE_ACCEL_MPS2
        accel = (THROTTLE_ACCEL_MPS2 * command.throttle
                 - BRAKE_DECEL_MPS2 * command.brake - drag)
        self.speed = max(0.0, old + accel * dt)
        self.accel = (self.speed - old) / dt
        front_angle = -MAX_WHEEL_ANGLE_RAD * command.steering
        self.yaw += self.speed * math.tan(front_angle) / WHEELBASE_M * dt
        self.x += self.speed * math.cos(self.yaw) * dt
        self.y += self.speed * math.sin(self.yaw) * dt


def _message(name, element, elapsed, plant):
    status = SimpleNamespace(
        sub_scene_name=name,
        used_time=elapsed,
        time_limit=200.0,
        end_point=_point(element[2][0], element[2][1]),
    )
    pose = SimpleNamespace(
        pos_x=plant.x, pos_y=plant.y, pos_z=0.0,
        ori_z=-math.degrees(plant.yaw),
        vel_x=plant.speed * math.cos(plant.yaw),
        vel_y=plant.speed * math.sin(plant.yaw),
        vel_z=0.0,
    )
    ego = SimpleNamespace(
        id=1, speed=plant.speed, length=LENGTH_M, width=WIDTH_M,
        gear=SimpleNamespace(name="DRIVE"),
    )
    return SimpleNamespace(
        pose_gnss=pose, main_vehicle=ego, scene_status=status,
        obstacles=(), traffic_light_groups=(),
    )


def run_demo(cruise_speed_kmh: float | None = None, *,
             curve_lateral_accel_mps2: float | None = None, hill_start=None) -> int:
    route = _route()
    static = _static_data(route)
    car = SimpleNamespace(length=LENGTH_M, width=WIDTH_M)
    log.info("连续场景巡航速度：%s",
             "各任务默认" if cruise_speed_kmh is None else f"{cruise_speed_kmh:.0f} km/h")
    dispatcher = ContinuousDispatcher(static, car, route, cruise_speed_kmh=cruise_speed_kmh,
                                      curve_lateral_accel_mps2=curve_lateral_accel_mps2,
                                      hill_start=hill_start)
    elements = _elements()
    current = 0
    plant = _Plant(0.0, 0.0, 0.0)
    peak = 0.0
    t = 0.0
    next_log = 0.0
    max_ticks = int(200.0 / STEP_S)

    for _ in range(max_ticks):
        element = elements[current]
        message = _message(element[0], element, t, plant)
        state = VehicleState(
            plant.x, plant.y, plant.yaw, plant.speed, plant.speed, 0.0,
            LENGTH_M, WIDTH_M,
        )
        command = dispatcher.update(state, message, t)
        peak = max(peak, abs(plant.accel))
        if t >= next_log:
            log.info(
                "t=%6.2f s | 元素 %-8s | %-10s | %5.1f km/h | 剩余 %6.2f m | "
                "横偏 %+5.2f m",
                t, element[0], command.phase, plant.speed * 3.6,
                command.remaining_m,
                getattr(dispatcher.session.adapter.controller, "lateral_m", 0.0)
                if dispatcher.session is not None else 0.0,
            )
            next_log = t + 5.0

        if command.remaining_m <= 0.25:
            if current + 1 < len(elements):
                current += 1
                t += STEP_S
                continue
            break
        plant.step(command, STEP_S)
        t += STEP_S

    last_end = elements[-1][2]
    end_error = math.hypot(plant.x - last_end[0], plant.y - last_end[1])
    expected = [name for name, *_ in elements]
    passed = (dispatcher.elements_started == expected
              and end_error <= 1.5 and peak <= 5.0)
    log.info(
        "连续场景演示：元素 %s | 用时 %.2f s | 终点误差 %.2f m | "
        "峰值 |a| %.2f m/s² -> %s",
        " → ".join(dispatcher.elements_started),
        t, end_error, peak, "通过" if passed else "未通过",
    )
    return 0 if passed else 1
