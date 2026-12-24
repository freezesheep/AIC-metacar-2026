"""任务 1 的直线循迹与起步观测。"""

from dataclasses import dataclass
import math

from launch import LaunchSettings, Pedals, SmoothLaunch, clip


@dataclass(frozen=True)
class Command:
    pedals: Pedals
    steering: float
    along_m: float
    cross_m: float
    remaining_m: float
    target_speed_mps: float


class StraightDrive:
    def __init__(self, start: tuple[float, float], end: tuple[float, float],
                 cruise_mps: float, launch_settings: LaunchSettings) -> None:
        dx, dy = end[0] - start[0], end[1] - start[1]
        self.length_m = math.hypot(dx, dy)
        if not math.isfinite(self.length_m) or self.length_m < 0.25:
            raise ValueError("任务 1 的起终点坐标无效。")
        self.start = start
        self.course_x = dx / self.length_m
        self.course_y = dy / self.length_m
        self.heading = math.atan2(dy, dx)
        self.cruise_mps = cruise_mps
        self.launch = SmoothLaunch(launch_settings)

    def update(self, x: float, y: float, yaw: float, speed: float, dt: float,
               *, in_drive: bool = True, brake_released: bool = True) -> Command:
        if not all(map(math.isfinite, (x, y, yaw, speed))):
            raise ValueError("车辆位置、航向或车速无效。")
        dx, dy = x - self.start[0], y - self.start[1]
        along = self.course_x * dx + self.course_y * dy
        cross = self.course_x * dy - self.course_y * dx
        remaining = self.length_m - along
        if remaining < -4.0:
            raise ValueError("已驶过终点坐标 4 m，平台尚未结束任务。")

        lookahead = max(4.5, 0.65 * speed)
        heading_error = math.remainder(
            self.heading + math.atan2(-cross, lookahead) - yaw, math.tau)
        # MetaCar 的方向盘正值向右，数学航向正值逆时针。
        steering = clip(-1.3 * heading_error, -0.42, 0.42)
        # 到达终点时保持前进，让平台完成过线判定。
        approach_mps = math.sqrt(2.5 ** 2 + 2.0 * 0.65 * max(0.0, remaining))
        target_speed = min(self.cruise_mps, approach_mps)
        if abs(heading_error) > math.radians(25.0):
            target_speed = min(target_speed, 2.5)
        return Command(self.launch.update(speed, along, target_speed, dt, in_drive=in_drive,
                                         brake_released=brake_released),
                       steering, along, cross, remaining, target_speed)


@dataclass
class RunMetrics:
    first_move_s: float | None = None
    reach_low_speed_s: float | None = None
    launch_max_accel: float = 0.0
    launch_min_accel: float = 0.0
    launch_jerk_peak: float = 0.0
    launch_speed_peak: float = 0.0
    launch_speed_drop: float = 0.0
    total_accel_peak: float = 0.0
    max_cross_m: float = 0.0

    def update(self, elapsed: float, speed: float, command: Command) -> None:
        pedals = command.pedals
        if self.first_move_s is None and pedals.motion_confirmed:
            self.first_move_s = elapsed
        self.max_cross_m = max(self.max_cross_m, abs(command.cross_m))
        if pedals.motion_confirmed and self.reach_low_speed_s is None:
            self.launch_speed_peak = max(self.launch_speed_peak, speed)
            self.launch_speed_drop = max(self.launch_speed_drop, self.launch_speed_peak - speed)
        if pedals.frame_accel is not None:
            self.total_accel_peak = max(self.total_accel_peak, abs(pedals.frame_accel))
            if self.reach_low_speed_s is None:
                self.launch_max_accel = max(self.launch_max_accel, pedals.frame_accel)
                self.launch_min_accel = min(self.launch_min_accel, pedals.frame_accel)
                self.launch_jerk_peak = max(self.launch_jerk_peak, abs(pedals.filtered_jerk))
        if (self.first_move_s is not None and self.reach_low_speed_s is None
                and speed >= SmoothLaunch.LOW_SPEED_MPS):
            self.reach_low_speed_s = elapsed

    def summary(self) -> str:
        move = "未确认" if self.first_move_s is None else f"{self.first_move_s:.2f} s"
        threshold = ("未达到" if self.reach_low_speed_s is None
                     else f"{self.reach_low_speed_s:.2f} s")
        return (f"确认起步 {move} | 达到 {SmoothLaunch.LOW_SPEED_MPS:g} m/s {threshold} | "
                f"起步逐帧加速度 {self.launch_min_accel:+.2f} ～ {self.launch_max_accel:+.2f} m/s² | "
                f"起步最大掉速 {self.launch_speed_drop:.3f} m/s | "
                f"起步滤波后 |jerk| 峰值 {self.launch_jerk_peak:.2f} m/s³ | "
                f"全程逐帧 |a| 峰值 {self.total_accel_peak:.2f} m/s² | "
                f"最大横偏 {self.max_cross_m:.3f} m")
