"""直线路径上的横向与纵向控制，只使用 Python 标准库。"""

import math
from dataclasses import dataclass

from .drive import PedalTracker


@dataclass(frozen=True)
class DriveSettings:
    target_speed_kmh: float = 28.8
    time_limit_s: float = 100.0

    def __post_init__(self) -> None:
        if not 0.0 < self.target_speed_kmh < 60.0:
            raise ValueError("目标速度应大于 0 且低于 60 km/h。")
        if not 0.0 < self.time_limit_s <= 100.0:
            raise ValueError("直行时限应大于 0 且不超过 100 s。")

    @property
    def target_speed_mps(self) -> float:
        return self.target_speed_kmh / 3.6


@dataclass(frozen=True)
class VehicleState:
    x: float
    y: float
    yaw_rad: float
    speed_mps: float


@dataclass(frozen=True)
class Control:
    throttle: float
    brake: float
    steering: float                 # MetaCar 约定：负数向左、正数向右
    remaining_m: float
    cross_track_m: float
    mode: str
    target_speed_mps: float = 0.0


class StraightController:
    """沿起点至终点的直线修正横向偏差，并维持受限的目标速度。"""

    def __init__(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        settings: DriveSettings,
    ) -> None:
        dx, dy = end[0] - start[0], end[1] - start[1]
        self.length = math.hypot(dx, dy)
        if not math.isfinite(self.length) or self.length < 0.25:
            raise ValueError("起点和终点无效，请检查直行场景的坐标。")
        self.start = start
        self.direction_x = dx / self.length
        self.direction_y = dy / self.length
        self.heading = math.atan2(dy, dx)
        self.settings = settings
        self.tracker = PedalTracker()

    def update(self, state: VehicleState, elapsed_s: float, step_s: float) -> Control:
        if not all(math.isfinite(v) for v in (
            state.x, state.y, state.yaw_rad, state.speed_mps, elapsed_s, step_s
        )):
            raise ValueError("收到无效的车辆位置、航向、速度或仿真时间。")
        dx = state.x - self.start[0]
        dy = state.y - self.start[1]
        along_track = self.direction_x * dx + self.direction_y * dy
        cross_track = self.direction_x * dy - self.direction_y * dx
        remaining = self.length - along_track

        if elapsed_s >= self.settings.time_limit_s:
            return Control(0.0, 0.45, 0.0, remaining, cross_track, "超时", 0.0)
        # 终点由平台判定。维持低速驶过终点附近，避免车停在线前。
        if remaining <= -2.0:
            return Control(0.0, 0.45, 0.0, remaining, cross_track, "已越过终点", 0.0)

        speed = abs(state.speed_mps)
        lookahead = max(4.5, 0.65 * speed)
        target_heading = self.heading + math.atan2(-cross_track, lookahead)
        heading_error = math.remainder(target_heading - state.yaw_rad, math.tau)
        steering = max(-0.42, min(0.42, -1.3 * heading_error))

        cruise_speed = self.settings.target_speed_mps
        approach_speed = math.sqrt(2.5 ** 2 + 2.0 * 1.5 * max(0.0, remaining))
        target_speed = min(cruise_speed, approach_speed)
        mode = "巡航" if target_speed == cruise_speed else "接近终点"
        if abs(heading_error) > math.radians(25):
            target_speed = min(target_speed, 2.5)
            mode = "调整航向"

        # 平台踏板增益未知且低速段非线性，统一交给自适应 PedalTracker；
        # 它用上一帧踏板与实测加速度在线估计增益，并把加速度限制在 1.2 m/s²。
        throttle, brake = self.tracker.update(target_speed, speed, step_s)
        return Control(
            throttle=throttle,
            brake=brake,
            steering=steering,
            remaining_m=remaining,
            cross_track_m=cross_track,
            mode=mode,
            target_speed_mps=target_speed,
        )
