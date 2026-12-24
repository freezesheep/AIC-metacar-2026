"""沿汇入轨迹跟踪，弯前限速，并按实际终点位置判断完成。"""

import math
from dataclasses import dataclass

from ...core.curve_planning import CurvePlan, CurveSpeedSettings, SteeringResponse
from ...core.longitudinal import ROAD_ROLLING_ACCEL_MPS2
from .drive import PedalTracker
from .planning import MergePlan


@dataclass(frozen=True)
class Settings:
    cruise_kmh: float = 14.0
    lateral_accel_mps2: float = 0.85
    finish_speed_mps: float = 1.0
    finish_brake: float = 0.05
    wheelbase_m: float = 2.90
    max_wheel_angle_rad: float = 0.55
    approach_kmh: float = 14.0


@dataclass(frozen=True)
class Car:
    x: float
    y: float
    yaw: float
    speed: float
    length: float
    width: float
    drive_confirmed: bool = True
    brake_feedback: float = 0.0
    throttle_feedback: float | None = None


@dataclass(frozen=True)
class Obstacle:
    id: int
    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    length: float
    width: float


@dataclass(frozen=True)
class Command:
    phase: str
    throttle: float
    brake: float
    steering: float
    station_m: float
    lateral_m: float
    target_mps: float
    blinker: str | None
    blocker: int | None


class MergeController:
    def __init__(self, plan: MergePlan, settings: Settings) -> None:
        self.plan = plan
        self.path = plan.path
        self.settings = settings
        curve_settings = CurveSpeedSettings(
            cruise_speed_mps=settings.cruise_kmh / 3.6,
            curve_lateral_accel_mps2=settings.lateral_accel_mps2,
            target_drop_rate_mps2=0.65,
            target_rise_rate_mps2=ROAD_ROLLING_ACCEL_MPS2,
            wheelbase_m=settings.wheelbase_m,
            wheel_angle_per_steer_rad=settings.max_wheel_angle_rad,
            max_steering=0.85,
            smooth_curve_control=True,
        )
        self.curve_plan = CurvePlan(
            self.path, curve_settings, steering=SteeringResponse(curve_settings), include_finish=False,
        )
        self.pedals = PedalTracker()
        self.steering = 0.0
        self.station = None
        self.finished = False

    def update(self, car: Car, obstacles: tuple[Obstacle, ...], elapsed: float,
               dt: float) -> Command:
        if not (math.isfinite(elapsed) and elapsed >= 0.0 and 0.0 < dt <= 1.0):
            raise ValueError("无效的仿真时间或步长。")
        if not all(map(math.isfinite, (car.x, car.y, car.yaw, car.speed, car.length, car.width))):
            raise ValueError("车辆状态包含非有限数值。")
        if min(car.length, car.width) <= 0.0 or car.speed < 0.0:
            raise ValueError("车辆尺寸或车速无效。")

        projection = self.path.project(car.x, car.y, self.station)
        self.station = projection.station_m
        remaining = self.path.length_m - self.station
        end_x, end_y, heading = self.path.point_at(self.path.length_m)
        dx, dy = car.x - end_x, car.y - end_y
        beyond = dx * math.cos(heading) + dy * math.sin(heading)
        across = -dx * math.sin(heading) + dy * math.cos(heading)
        goal_x, goal_y = self.plan.goal
        goal_across = -(car.x - goal_x) * math.sin(heading) + (car.y - goal_y) * math.cos(heading)
        aligned = abs(math.remainder(heading - car.yaw, math.tau)) < 0.30
        self.finished |= (remaining < 0.2 and beyond >= -0.10 and abs(across) < 0.45
                          and abs(goal_across) <= 0.85 and aligned)

        phase = "接近汇入口" if self.station < self.plan.merge_start_m else (
            "汇入中" if self.station < self.plan.merge_end_m else "主路行驶"
        )
        blinker = None
        if self.plan.merge_start_m - 5.0 <= self.station < self.plan.merge_end_m:
            blinker = "left" if self.plan.left else "right"

        velocity, _, _ = self.curve_plan.speed_at(self.station, remaining, car.speed)
        merging = self.station < self.plan.merge_end_m or not aligned or abs(across) >= 0.45
        finish_speed = self.settings.finish_speed_mps
        velocity = min(velocity, math.sqrt(finish_speed**2 + 2 * 0.65 * max(0.0, remaining)))
        if remaining < 3.0:
            phase = "通过终点"
        blocker, safe_speed, obstacle_gap = self._traffic_limit(car, obstacles, velocity)
        velocity = min(velocity, safe_speed)
        if merging or blocker is not None:
            velocity = min(velocity, max(car.speed, self.settings.approach_kmh / 3.6))
        if blocker is not None:
            phase = "前方让行"

        # 连续场景检查点只需通过；finish_speed 被适配器提高到巡航速度后，
        # 越过终点不再立即制动，等平台切换到下一元素。
        checkpoint = (self.settings.finish_speed_mps
                      >= 0.9 * self.settings.cruise_kmh / 3.6)
        stopped = (self.finished and beyond >= 0.10 and not checkpoint) or beyond > 1.0
        if stopped:
            phase = "终点制动" if self.finished else "终点偏离制动"
            velocity, blinker = 0.0, None
        emergency = 4.0 if obstacle_gap is not None and obstacle_gap < car.speed * 0.55 else None
        if emergency is not None:
            velocity = 0.0
        self.pedals.brake_echo = car.brake_feedback
        start = self.pedals.start_from_rest(
            progress_m=self.station, speed=car.speed, target_speed=velocity,
            elapsed_s=elapsed, gear_echo="D" if car.drive_confirmed else "?",
            brake_echo=car.brake_feedback, throttle_echo=car.throttle_feedback,
        )
        steering = self._steering(car, dt)
        if not car.drive_confirmed or (velocity < 0.15 and car.speed < 0.35):
            throttle, brake = self.pedals.hold(self.settings.finish_brake, car.speed, dt, fixed=True)
        elif start is not None:
            throttle, phase = start
            brake = 0.0
        else:
            throttle, brake = self.pedals.update(velocity, car.speed, dt, emergency,
                                                 brake_only=velocity < 0.15)
        return Command(phase, throttle, brake, steering, self.station, projection.lateral_m,
                       velocity, blinker, blocker)

    def _steering(self, car: Car, dt: float) -> float:
        lookahead = min(3.8, 2.25 + 0.35 * car.speed)
        target_station = self.station + lookahead
        x, y, heading = self.path.point_at(target_station)
        extra = max(0.0, target_station - self.path.length_m)
        dx, dy = x + extra * math.cos(heading) - car.x, y + extra * math.sin(heading) - car.y
        alpha = math.remainder(math.atan2(dy, dx) - car.yaw, math.tau)
        curvature = 2.0 * math.sin(alpha) / max(0.75, math.hypot(dx, dy))
        target = -math.atan(self.settings.wheelbase_m * curvature) / self.settings.max_wheel_angle_rad
        self.steering = self.curve_plan.steering.smooth_command(target, self.steering, dt)
        return self.steering

    def _traffic_limit(self, car: Car, obstacles: tuple[Obstacle, ...],
                       target: float) -> tuple[int | None, float, float | None]:
        """对当前和短时预测占用计算纵向余量，同时考虑并入车道的来车。"""
        nearest_id, nearest_gap = None, None
        limit = target
        for obj in obstacles:
            if math.hypot(obj.x - car.x, obj.y - car.y) > 32.0:
                continue
            for t in (0.0, 0.6, 1.2, 1.8, 2.4):
                x, y = obj.x + t * obj.vx, obj.y + t * obj.vy
                projection = self.path.project(x, y)
                relative = obj.yaw - projection.heading_rad
                side = (abs(math.sin(relative)) * obj.length
                        + abs(math.cos(relative)) * obj.width) / 2
                along = (abs(math.cos(relative)) * obj.length
                         + abs(math.sin(relative)) * obj.width) / 2
                if (projection.distance_m > max(side, along) + car.width / 2 + 0.25
                        or abs(projection.lateral_m) > side + car.width / 2 + 0.25):
                    continue
                center_gap = projection.station_m - self.station
                if center_gap < -car.length / 2 - along:
                    continue
                predicted_ego = t * max(car.speed, target * 0.6)
                gap = center_gap - (car.length / 2 + along) - predicted_ego
                if t > 0.0 and gap < -2.0 * along - car.length:
                    continue
                speed_along = obj.vx * math.cos(projection.heading_rad) + obj.vy * math.sin(projection.heading_rad)
                # 仅当前帧中已经在前方同向运动的车可提供跟随车速。
                lead_speed = max(0.0, speed_along) if t == 0.0 and center_gap > 0.0 else 0.0
                cap = math.sqrt(lead_speed**2 + 2 * 1.2 * max(0.0, gap - 1.3))
                if cap < limit:
                    nearest_id, nearest_gap, limit = obj.id, gap, cap
        return nearest_id, limit, nearest_gap
