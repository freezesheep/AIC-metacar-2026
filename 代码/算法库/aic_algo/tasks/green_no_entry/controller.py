"""在出口有足够净空时通过信号路口。车身尺寸、距离和速度均采用 SI 单位。"""

import math
from dataclasses import dataclass
from enum import Enum

from ...core.curve_planning import CurvePlan, CurveSpeedSettings, SteeringResponse
from ...core.longitudinal import ROAD_ROLLING_ACCEL_MPS2
from .drive import PedalTracker
from .geometry import PolylinePath, Projection, obb_overlap


class Gear(Enum):
    DRIVE = "D"
    PARK = "P"
    OTHER = "?"


@dataclass(frozen=True)
class Settings:
    cruise_kmh: float = 16.0
    intersection_kmh: float = 12.0
    stop_front_m: float = 1.4
    exit_buffer_m: float = 2.0
    clear_time_s: float = 0.6
    wheelbase_m: float = 2.7
    max_wheel_angle_rad: float = 0.70
    final_stop_brake: float = 0.05
    crossing_kmh: float = 17.2
    signal_guard_distance_m: float = 35.0
    # 驶出路口后的终点通过速度。连续场景检查点无需减速时由适配器提高到
    # 巡航速度；单项场景默认 1.2 m/s。
    finish_speed_mps: float = 1.2
    curve_lateral_accel_mps2: float = 1.2

    def __post_init__(self) -> None:
        if (not math.isfinite(self.cruise_kmh) or not 0.0 < self.intersection_kmh <= self.cruise_kmh
                or not 0.5 <= self.stop_front_m <= 2.2
                or not 1.0 <= self.exit_buffer_m <= 6.0
                or not 0.2 <= self.clear_time_s <= 3.0
                or not 1.0 <= self.wheelbase_m <= 8.0
                or not 0.2 <= self.max_wheel_angle_rad <= 1.3
                or not 0.02 <= self.final_stop_brake <= 0.16
                or not self.intersection_kmh <= self.crossing_kmh <= 35.0
                or not 10.0 <= self.signal_guard_distance_m <= 65.0
                or not 0.0 <= self.finish_speed_mps
                <= self.cruise_kmh / 3.6 + 1e-9):
            raise ValueError("控制参数超出合理范围。")


@dataclass(frozen=True)
class Car:
    x: float
    y: float
    yaw: float
    speed: float
    length: float
    width: float
    gear: Gear = Gear.DRIVE
    brake_feedback: float = 0.0


@dataclass(frozen=True)
class Traffic:
    id: int
    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    length: float
    width: float


@dataclass(frozen=True)
class Signal:
    color: str = "unknown"
    remaining_s: float | None = None
    light_id: str = ""
    road_id: str = ""


@dataclass(frozen=True)
class Command:
    throttle: float
    brake: float
    steering: float
    target_mps: float
    phase: str
    front_distance_m: float
    exit_gap_m: float | None
    exit_blocker: Traffic | None
    conflict_id: int | None
    entered: bool
    blocked_entry: bool
    signal_violation: bool
    finished: bool
    holding: bool
    position_speed_mps: float
    gear: Gear
    fixed_stop: bool
    signal_crossing_time_s: float


def _half_extents(length: float, width: float, yaw_delta: float) -> tuple[float, float]:
    cosine, sine = abs(math.cos(yaw_delta)), abs(math.sin(yaw_delta))
    return (length * cosine + width * sine) / 2, (length * sine + width * cosine) / 2


class IntersectionController:
    APPROACH_M = 25.0
    CONFLICT_CHECK_M = 14.0
    STOP_DECEL_MPS2 = 1.0
    FOLLOW_GAP_M = 1.8
    FINAL_STOP_SPEED_MPS = 0.38
    HOLD_BRAKE = 0.22
    PARK_QUIET_S = 0.35
    PARK_POSITION_SPEED_MPS = 0.025
    PARK_FEEDBACK_SPEED_MPS = 0.05
    DRIVE_CONFIRM_S = 0.16
    PREPARE_DRIVE_S = 1.0
    CROSSING_ACCEL_MPS2 = 1.65
    # 从静止/ P 挡重新起步时，纵向踏板需要先探测 breakaway；这段时间
    # 也要计入绿灯需求，否则会在短绿灯末尾才起步而闯红灯。
    LAUNCH_PROBE_ALLOWANCE_S = 1.5

    def __init__(self, path: PolylinePath, stop_line: float, exit_line: float,
                 settings: Settings) -> None:
        if not 0.0 < stop_line < exit_line < path.length_m:
            raise ValueError("停止线或路口出口不在有效行驶区间。")
        self.path = path
        self.stop_line = stop_line
        self.exit_line = exit_line
        self.settings = settings
        curve_settings = CurveSpeedSettings(
            cruise_speed_mps=max(settings.cruise_kmh, settings.crossing_kmh) / 3.6,
            curve_lateral_accel_mps2=settings.curve_lateral_accel_mps2,
            target_drop_rate_mps2=self.STOP_DECEL_MPS2,
            target_rise_rate_mps2=ROAD_ROLLING_ACCEL_MPS2,
            wheelbase_m=settings.wheelbase_m,
            wheel_angle_per_steer_rad=settings.max_wheel_angle_rad,
            max_steering=0.75,
            smooth_curve_control=True,
        )
        self.curve_plan = CurvePlan(
            path, curve_settings, steering=SteeringResponse(curve_settings), include_finish=False,
        )
        self.drive = PedalTracker()
        self.confirmed_s = 0.0
        self.station = None
        self.steering = 0.0
        self.entered = False
        self.blocked_entry = False
        self.signal_violation = False
        self.finished = False
        self.holding = False
        self.fixed_stop = False
        self.motion_anchor: tuple[float, float, float] | None = None
        self.position_speed_mps = 0.0
        self.gear_request = Gear.DRIVE
        self.park_brake = self.HOLD_BRAKE
        self.park_quiet_s = 0.0
        self.resuming = False
        self.drive_confirm_s = 0.0

    def update(self, car: Car, traffic: tuple[Traffic, ...], signal: Signal,
               elapsed: float, dt: float) -> Command:
        if (not all(map(math.isfinite, (
                car.x, car.y, car.yaw, car.speed, car.length, car.width, car.brake_feedback, elapsed, dt)))
                or min(car.length, car.width) <= 0.0 or car.speed < 0.0
                or elapsed < 0.0 or not 0.0 < dt <= 0.25):
            raise ValueError("主车状态或仿真步长无效。")

        self._observe_position_speed(car, elapsed)
        projection = self.path.project(car.x, car.y, self.station)
        station = projection.station_m
        if station == self.path.length_m:
            x, y, heading = self.path.point_at(station)
            station += max(0.0, (car.x - x) * math.cos(heading) + (car.y - y) * math.sin(heading))
        self.station = station
        half_length, half_width = _half_extents(
            car.length, car.width, car.yaw - projection.heading_rad)
        front = station + half_length
        front_distance = self.stop_line - front
        receiving_gap = math.inf
        exit_blocker = None
        lead_gap, lead_speed = math.inf, 0.0

        for obj in traffic:
            obj_pos = self.path.project(obj.x, obj.y)
            obj_half_length, obj_half_width = _half_extents(
                obj.length, obj.width, obj.yaw - obj_pos.heading_rad)
            if abs(obj_pos.lateral_m) > obj_half_width + half_width + 0.30:
                continue
            # 路线被裁至目标点。投影被夹在端点时仍计入端点外车辆的实际纵向位置。
            obj_station = obj_pos.station_m
            if obj_station in (0.0, self.path.length_m):
                px, py, heading = self.path.point_at(obj_station)
                obj_station += (obj.x - px) * math.cos(heading) + (obj.y - py) * math.sin(heading)
            rear = obj_station - obj_half_length
            nose = obj_station + obj_half_length
            exit_gap = max(0.0, rear - self.exit_line)
            if nose >= self.exit_line and exit_gap < receiving_gap:
                receiving_gap = exit_gap
                exit_blocker = obj
            if nose > station and rear - front < lead_gap:
                lead_gap = rear - front
                lead_speed = obj.vx * math.cos(obj_pos.heading_rad) + obj.vy * math.sin(obj_pos.heading_rad)

        exit_clear = receiving_gap >= car.length + self.settings.exit_buffer_m
        conflict = None
        vmax = self.settings.intersection_kmh / 3.6
        crossing_speed = self.settings.crossing_kmh / 3.6
        green = signal.color == "green"
        if not self.entered and green and exit_clear and front_distance <= self.CONFLICT_CHECK_M:
            conflict = self._crossing_conflict(car, traffic, station, vmax)
            if conflict is None and crossing_speed > vmax:
                conflict = self._crossing_conflict(car, traffic, station, crossing_speed,
                                                   accel=self.CROSSING_ACCEL_MPS2)
        # 闯红灯判定看车头是否在绿灯期间越过停止线。原先把
        # ``stop_line + signal_guard_distance_m`` 当作“信号区终点”，将路口
        # 内 35 m 的通行时间也计入；10 s 绿灯下停车线前就需要 9.4 s，稍有
        # 延迟便一直判“剩余绿灯时间不足”。改为按车头到停止线的实际距离
        # 估算，guard 距离只作为远距离预判的上限；出口净空仍由 exit_clear
        # 单独保证，不会驶入前方阻塞的路口。
        check_distance = min(max(0.0, front_distance),
                             self.settings.signal_guard_distance_m)
        remaining = max(0.0, self.path.length_m - station)
        curve_speed, _, _ = self.curve_plan.speed_at(station, remaining, car.speed)
        line_station = station + check_distance
        line_speed, _, _ = self.curve_plan.speed_at(line_station, remaining - check_distance, car.speed)
        signal_speed = min(crossing_speed, curve_speed, line_speed)
        crossing_time = self._signal_crossing_time(check_distance, car, signal_speed)
        green_time_ok = (
            (signal.remaining_s is None and not signal.light_id)
            or (signal.remaining_s is not None and signal.remaining_s >= crossing_time)
        )
        ready = exit_clear and conflict is None
        self.confirmed_s = self.confirmed_s + dt if ready else 0.0
        can_cross = green and green_time_ok and self.confirmed_s >= self.settings.clear_time_s
        if front_distance <= 0.0 and not self.entered:
            self.entered = True
            self.blocked_entry = not exit_clear
            self.signal_violation = not green

        cleared = station - half_length >= self.exit_line
        self.finished |= cleared and remaining <= 0.08
        before_line = not self.entered
        phase = "驶向路口" if before_line else "通过路口" if not cleared else "驶向终点"
        target = self.settings.cruise_kmh / 3.6
        if (self.entered and not cleared) or (before_line and can_cross and front_distance <= self.CONFLICT_CHECK_M):
            target = crossing_speed
        elif before_line and front_distance <= self.APPROACH_M:
            target = vmax
        target = min(target, curve_speed)
        if cleared:
            target = min(target, math.sqrt(
                self.settings.finish_speed_mps ** 2 + 1.4 * remaining
            ))

        waiting_at_line = before_line and not can_cross
        if waiting_at_line:
            if not green:
                phase = {"red": "红灯停车", "yellow": "黄灯停车"}.get(signal.color, "等待信号")
            elif not exit_clear:
                phase = "出口阻塞"
            elif conflict is not None:
                phase = "等待横向车流"
            elif not green_time_ok:
                phase = "绿灯剩余时间不足"
            else:
                phase = "确认放行"
            available = front_distance - self.settings.stop_front_m - 0.12 - 0.20 * car.speed
            target = min(target, math.sqrt(2.0 * self.STOP_DECEL_MPS2 * max(0.0, available)))
            if car.speed <= 0.12 and front_distance <= self.settings.stop_front_m + 0.25:
                target = 0.0

        emergency = None
        if lead_gap < 18.0:
            clearance = max(0.0, lead_gap - self.FOLLOW_GAP_M)
            target = min(target, max(0.0, lead_speed) +
                         min(0.65 * clearance, math.sqrt(2.6 * clearance)))
            closing = max(0.0, car.speed - lead_speed)
            if lead_gap <= 0.9 + closing * 0.30 + closing ** 2 / 5.0:
                target, emergency = 0.0, 4.0
                phase = "前方制动"
        if self.entered and not cleared and emergency is None:
            conflict = self._crossing_conflict(car, traffic, station, crossing_speed, horizon_s=1.25)
            if conflict is not None:
                target, emergency = 0.0, 4.0
                phase = "路口紧急制动"

        # 连续场景的终点是检查点：finish_speed 提高到巡航速度后，越过终点
        # 不再立即制动，由平台切换到下一元素。
        checkpoint = (self.settings.finish_speed_mps
                      >= 0.9 * self.settings.cruise_kmh / 3.6)
        terminal_stop = self.finished and not checkpoint
        if terminal_stop:
            target = 0.0
            phase = "终点停车"

        # 停车最后一段锁定同一个踏板值；低速回显跳动不再触发重算。
        self.fixed_stop = waiting_at_line and (self.fixed_stop or (
            target <= 0.42 and front_distance <= self.settings.stop_front_m + 0.42
            and max(car.speed, self.position_speed_mps) <= self.FINAL_STOP_SPEED_MPS
        ))
        fixed_braking = self.fixed_stop and emergency is None
        brake_only = fixed_braking or terminal_stop or target <= 0.0
        low_motion = self.position_speed_mps <= 0.10 and car.speed < 0.28
        self.holding = brake_only and (self.holding or low_motion)
        park_stop = self.holding and (fixed_braking or self.finished)
        stop_brake = self.settings.final_stop_brake if fixed_braking else self.HOLD_BRAKE
        steering = self._steer(car, projection, dt,
                               center=park_stop or self.gear_request is Gear.PARK or self.resuming)
        prepare_drive = (self.fixed_stop and exit_clear and signal.color == "red"
                         and signal.remaining_s is not None
                         and 0.0 < signal.remaining_s <= self.PREPARE_DRIVE_S)
        shift_pedals = self._park_pedals(car, dt, park_stop, brake_only, stop_brake, prepare_drive)
        if shift_pedals is not None:
            target = 0.0
            throttle, brake = shift_pedals
        elif fixed_braking or self.holding:
            target = 0.0
            throttle, brake = self.drive.hold(stop_brake, self.position_speed_mps, dt,
                                             fixed=fixed_braking)
        else:
            speed = car.speed
            if brake_only and max(speed, self.position_speed_mps) < 0.42:
                speed = self.position_speed_mps
            throttle, brake = self.drive.update(target, speed, dt, emergency, brake_only=brake_only,
                                                crossing=not cleared and (can_cross or self.entered))
        return Command(throttle, brake, steering, target, phase, front_distance,
                       None if math.isinf(receiving_gap) else receiving_gap, exit_blocker, conflict,
                       self.entered, self.blocked_entry, self.signal_violation, self.finished,
                       self.holding or self.gear_request is Gear.PARK or self.resuming,
                       self.position_speed_mps, self.gear_request, fixed_braking, crossing_time)

    def _signal_crossing_time(self, distance: float, car: Car, target: float) -> float:
        """估算驶过信号判定范围所需时间，计入换挡、松刹与加速。"""
        speed = min(max(self.position_speed_mps, car.speed), target)
        accel = self.CROSSING_ACCEL_MPS2
        ramp_distance = (target ** 2 - speed ** 2) / (2.0 * accel)
        if distance <= ramp_distance:
            travel_time = 2.0 * distance / max(0.01, speed + math.sqrt(speed ** 2 + 2.0 * accel * distance))
        else:
            travel_time = (target - speed) / accel + (distance - ramp_distance) / target
        delay = 0.45 if car.gear is not Gear.DRIVE else 0.15 if car.brake_feedback > 0.02 else 0.0
        if car.speed < 0.12:
            delay += self.LAUNCH_PROBE_ALLOWANCE_S
        return travel_time + delay + 0.20

    def _park_pedals(self, car: Car, dt: float, park_stop: bool,
                     stop_requested: bool, stop_brake: float, prepare_drive: bool) -> tuple[float, float] | None:
        """参照任务 02 的停稳锁止，放行后在制动下恢复 D 挡。"""
        if self.gear_request is Gear.PARK:
            if (stop_requested and not prepare_drive) or car.gear is not Gear.PARK:
                return self.drive.hold(self.park_brake, self.position_speed_mps, dt)
            self.gear_request = Gear.DRIVE
            self.resuming = True
            self.drive_confirm_s = 0.0
        elif car.gear is not Gear.DRIVE:
            self.resuming = True
            self.drive_confirm_s = 0.0

        if self.resuming:
            if car.gear is Gear.DRIVE:
                self.drive_confirm_s += dt
            if self.drive_confirm_s < self.DRIVE_CONFIRM_S:
                return self.drive.hold(self.park_brake, self.position_speed_mps, dt)
            if prepare_drive:
                return self.drive.hold(self.park_brake, self.position_speed_mps, dt)
            if not stop_requested:
                pedals = self.drive.hold(0.0, self.position_speed_mps, dt)
                if pedals[1] <= 1e-6 and car.brake_feedback <= 0.02:
                    self.resuming = False
                return pedals
            self.resuming = False

        quiet = park_stop and self.position_speed_mps <= self.PARK_POSITION_SPEED_MPS
        self.park_quiet_s = self.park_quiet_s + dt if quiet else 0.0
        if (self.park_quiet_s >= self.PARK_QUIET_S
                and car.speed <= self.PARK_FEEDBACK_SPEED_MPS
                and abs(self.steering) <= 0.04
                and car.brake_feedback >= 0.8 * stop_brake
                and self.drive.pedal <= -0.9 * stop_brake):
            self.gear_request = Gear.PARK
            self.park_quiet_s = 0.0
            self.park_brake = stop_brake
            return self.drive.hold(self.park_brake, self.position_speed_mps, dt)
        return None

    def _observe_position_speed(self, car: Car, elapsed: float) -> None:
        if self.motion_anchor is None:
            self.motion_anchor = car.x, car.y, elapsed
            self.position_speed_mps = car.speed
            return
        x, y, t = self.motion_anchor
        span = elapsed - t
        if span >= 0.12:
            self.position_speed_mps = math.hypot(car.x - x, car.y - y) / span
            self.motion_anchor = car.x, car.y, elapsed

    def _crossing_conflict(self, car: Car, traffic: tuple[Traffic, ...],
                           station: float, vmax: float, horizon_s: float = 10.0,
                           accel: float = 0.85) -> int | None:
        """沿主车穿越路线检查车身包络与其他目标的短时匀速轨迹。"""
        section_end = min(self.path.length_m, self.exit_line + car.length / 2.0)
        start = max(station, self.stop_line - car.length / 2.0)
        reach = section_end - station + car.length
        nearby = [obj for obj in traffic if math.hypot(obj.x - car.x, obj.y - car.y) <=
                  reach + obj.length + (horizon_s + 0.35) * math.hypot(obj.vx, obj.vy)]
        if not nearby:
            return None
        # 把即将驶入与已经驶入交叉区的目标都计入，给相对到达时刻留 0.35 s 裕度。
        speed = min(car.speed, vmax)
        ramp_s = (vmax - speed) / accel
        for index in range(int(horizon_s / 0.25) + 1):
            future = index * 0.25
            ramp = min(ramp_s, future)
            advance = speed * ramp + 0.5 * accel * ramp ** 2 + vmax * (future - ramp)
            ego_station = station + advance
            if ego_station < start:
                continue
            if ego_station > section_end:
                break
            x, y, heading = self.path.point_at(ego_station)
            for obj in nearby:
                for offset in (-0.35, 0.0, 0.35):
                    t = max(0.0, future + offset)
                    ox, oy = obj.x + t * obj.vx, obj.y + t * obj.vy
                    if math.hypot(ox - x, oy - y) > car.length + obj.length + 1.0:
                        continue
                    if obb_overlap(x, y, heading, car.length, car.width,
                                   ox, oy, obj.yaw, obj.length, obj.width, 0.32):
                        return obj.id
        return None

    def _steer(self, car: Car, projection: Projection, dt: float, *, center: bool) -> float:
        desired = 0.0
        if not center:
            lookahead = min(5.0, 2.8 + 0.45 * car.speed)
            s = projection.station_m + lookahead
            x, y, heading = self.path.point_at(s)
            beyond = max(0.0, s - self.path.length_m)
            x += beyond * math.cos(heading)
            y += beyond * math.sin(heading)
            alpha = math.remainder(math.atan2(y - car.y, x - car.x) - car.yaw, math.tau)
            curvature = 2.0 * math.sin(alpha) / max(0.5, math.hypot(x - car.x, y - car.y))
            # 平台方向盘右转为正，数学坐标中的正曲率表示左转。
            desired = -math.atan(self.settings.wheelbase_m * curvature) / self.settings.max_wheel_angle_rad
        self.steering = self.curve_plan.steering.smooth_command(desired, self.steering, dt)
        return self.steering
