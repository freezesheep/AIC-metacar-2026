"""直线路径上的横向与纵向控制，只使用 Python 标准库。"""

import math
import os
from dataclasses import dataclass

from .drive import PedalTracker
from .launch import StandingStart


@dataclass(frozen=True)
class DriveSettings:
    target_speed_kmh: float = 28.8
    # 终点通过速度。单项场景在终点前减速到 2.5 m/s；连续场景的检查点
    # 不需要减速，适配器会把它提高到巡航速度。
    finish_speed_mps: float = 2.5

    def __post_init__(self) -> None:
        if not (math.isfinite(self.target_speed_kmh) and self.target_speed_kmh > 0.0):
            raise ValueError("目标速度应为正的有限数值。")
        if not 0.0 <= self.finish_speed_mps <= self.target_speed_mps + 1e-9:
            raise ValueError("终点通过速度应在 [0, 目标速度] 内。")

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
    target_speed_mps: float | None = 0.0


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
        self.launch: StandingStart | None = StandingStart()
        self.fixed_throttle_test = os.environ.get("AIC_TASK1_FIXED_THROTTLE_TEST") == "1"

    def update(self, state: VehicleState, elapsed_s: float, step_s: float, *,
               gear_echo: str | None = None, brake_echo: float | None = None,
               throttle_echo: float | None = None) -> Control:
        if not all(math.isfinite(v) for v in (
            state.x, state.y, state.yaw_rad, state.speed_mps, elapsed_s, step_s
        )):
            raise ValueError("收到无效的车辆位置、航向、速度或仿真时间。")
        dx = state.x - self.start[0]
        dy = state.y - self.start[1]
        along_track = self.direction_x * dx + self.direction_y * dy
        cross_track = self.direction_x * dy - self.direction_y * dx
        remaining = self.length - along_track

        if self.fixed_throttle_test:
            waiting = elapsed_s < 3.0
            return Control(
                throttle=0.0 if waiting else 0.01,
                brake=0.0,
                steering=0.0,
                remaining_m=remaining,
                cross_track_m=cross_track,
                mode="原地静置" if waiting else "固定油门测试",
                target_speed_mps=None,
            )

        # 终点由平台判定。维持低速驶过终点附近，避免车停在线前。
        if remaining <= -2.0:
            return Control(0.0, 0.45, 0.0, remaining, cross_track, "已越过终点", 0.0)

        speed = abs(state.speed_mps)
        lookahead = max(4.5, 0.65 * speed)
        target_heading = self.heading + math.atan2(-cross_track, lookahead)
        heading_error = math.remainder(target_heading - state.yaw_rad, math.tau)
        steering = max(-0.42, min(0.42, -1.3 * heading_error))

        cruise_speed = self.settings.target_speed_mps
        finish_speed = self.settings.finish_speed_mps
        approach_speed = math.sqrt(finish_speed ** 2
                                   + 2.0 * 1.5 * max(0.0, remaining))
        target_speed = min(cruise_speed, approach_speed)
        mode = "巡航" if target_speed == cruise_speed else "接近终点"
        if abs(heading_error) > math.radians(25):
            target_speed = min(target_speed, 2.5)
            mode = "调整航向"

        if self.launch is not None:
            launch_mode = self.launch.update(
                progress_m=along_track,
                speed=speed,
                target_speed=target_speed,
                elapsed_s=elapsed_s,
                drive_ready=gear_echo in (None, "D") and (brake_echo or 0.0) <= 0.01,
            )
            if launch_mode is not None:
                return Control(self.launch.throttle, 0.0, steering, remaining, cross_track,
                               launch_mode, target_speed)
            if self.launch.throttle > 0.0:
                self.tracker.accept_launch(speed, self.launch.throttle)
                self.launch = None
                return Control(self.tracker.pedal, 0.0, steering, remaining, cross_track,
                               "交接低速控制", target_speed)
            self.launch = None

        self.tracker.throttle_echo = throttle_echo
        throttle, brake = self.tracker.update(target_speed, speed, step_s)
        if mode == "巡航" and speed < self.tracker.LOW_SPEED_RELEASE_MPS:
            mode = "低速跟踪"
        return Control(
            throttle=throttle,
            brake=brake,
            steering=steering,
            remaining_m=remaining,
            cross_track_m=cross_track,
            mode=mode,
            target_speed_mps=target_speed,
        )
