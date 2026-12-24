"""泊车阶段、路径跟踪及对纵向控制器的调用。"""

import math
from dataclasses import dataclass, replace

from .longitudinal import Gear, Pedals, SlopeDrive, clamp, speed_envelope
from .planner import (PARK_HEADING_TOL_RAD, Box, Pose, build_reverse,
                     clear, local, obstruction, parked_pose)


@dataclass(frozen=True)
class Settings:
    cruise_kmh: float = 12.0
    reverse_kmh: float = 1.2  # 倒车目标速度上限（km/h）
    throttle_gain: float = 160.0
    brake_gain: float = 40.0

    def __post_init__(self):
        if (not all(map(math.isfinite, (self.cruise_kmh, self.reverse_kmh,
                                       self.throttle_gain, self.brake_gain)))
                or not math.isfinite(self.cruise_kmh)
                or not 0.0 < self.reverse_kmh < self.cruise_kmh
                or min(self.throttle_gain, self.brake_gain) <= 0.0):
            raise ValueError("巡航/倒车速度或踏板初始增益无效")


@dataclass(frozen=True)
class Command:
    pedals: Pedals
    steering: float
    phase: str
    target_mps: float
    remaining_m: float


class ParkingController:
    EARLY_STAGE_WINDOW_M = 0.70
    EARLY_STAGE_SPEED_MPS = 0.16
    EARLY_STAGE_UPHILL_RAD = math.radians(4.0)
    #: 坡顶换挡前允许的残余速度/小幅回溜速度。坡上停稳后不再等
    #: 完全静默，否则回溜会反复重置静默计时，车在坡顶被制动按住
    #: 近 1 s，平台判成加速度低于下限。
    REVERSE_SHIFT_SPEED_MPS = 0.20

    def __init__(self, plan, car, settings, *, hill_start=None):
        self.plan, self.car, self.settings = plan, car, settings
        self.drive = SlopeDrive(plan.lane.gradient, settings.throttle_gain, settings.brake_gain,
                                hill_start=hill_start)
        self.track = plan.approach
        self.phase = "驶向停位点"
        self.station = self.remaining = self.steering = 0.0
        self.last = self.progress = self.command = None
        self.next_stage_check = 0.0
        self.reverse_pending = False
        self.fault = None
        self.completed = False

    def update(self, state, obstacles):
        if self.last is not None and state.t == self.last.t:
            return self.command
        dt = 0.0 if self.last is None else state.t - self.last.t
        self.last = state
        pose = Pose(state.x, state.y, state.yaw)
        contact = obstruction(pose, self.car, obstacles, self.plan.borders)
        if isinstance(contact, Box):
            self.fault = self.fault or f"车身与障碍 #{contact.id} 重叠"
        elif contact is not None:
            a, b = contact
            self.fault = self.fault or f"车身与受保护标线 {a}→{b} 重叠"
        if self.plan.line_station is not None and self.phase == "驶向停位点":
            projection = self.plan.lane.path.project(*pose.xy)
            yaw = pose.yaw - projection.heading_rad
            front = self.car.length / 2 * abs(math.cos(yaw)) + self.car.width / 2 * abs(math.sin(yaw))
            line_space = self.plan.line_station - projection.station_m - front
            if line_space < -0.005:
                self.fault = self.fault or "车头已越过停止线"
            elif line_space < 0.065 + 0.17 * state.speed:
                self.reverse_pending = True
        if self.phase in ("驻车保持", "完成") and not parked_pose(pose, self.car, self.plan.slot):
            self.fault = self.fault or "驻车姿态不合格：车身未完全入位或航向超差"
        if self.fault:
            self.completed = False
            return self._send(state, dt, 0.0, Gear.P, 0.0)

        if self.reverse_pending:
            return self._prepare_reverse(state, dt, pose, obstacles)
        if self.phase == "入位停稳":
            if self.drive.park_quiet_s < self.drive.PARK_QUIET_S:
                steering = self.steering if self.drive.motion_speed > 0.08 else 0.0
                return self._send(state, dt, 0.0, Gear.R, steering)
            if not parked_pose(pose, self.car, self.plan.slot):
                self.fault = "倒车停稳后车身未完全入位或航向超差"
                return self._send(state, dt, 0.0, Gear.P, 0.0)
            self.phase = "驻车保持"
        if self.phase in ("驻车保持", "完成"):
            command = self._send(state, dt, 0.0, Gear.P, 0.0)
            self.completed = command.pedals.held_s >= self.drive.HOLD_TIME_S
            self.phase = "完成" if self.completed else "驻车保持"
            self.command = replace(command, phase=self.phase)
            return self.command

        return self._track(state, dt, pose, obstacles, self.phase == "倒车入位")

    def _change_track(self, track, phase):
        self.track, self.phase = track, phase
        self.station = self.remaining = 0.0
        self.progress = None

    def _prepare_reverse(self, state, dt, pose, obstacles):
        self.reverse_pending = True
        command = self._send(state, dt, 0.0, Gear.D, 0.0)
        # 只按残余速度判定，不再要求 0.25 s 静默；坡上小幅回溜时也允许
        # 立即重建倒车轨迹并发 R，避免长时间踩住制动。
        if (self.fault or self.drive.motion_speed >= self.REVERSE_SHIFT_SPEED_MPS
                or state.speed > self.REVERSE_SHIFT_SPEED_MPS):
            return command
        try:
            reverse = build_reverse(pose, self.plan.slot, self.car, obstacles, self.plan.borders)
        except ValueError as exc:
            self.fault = str(exc)
        else:
            self.reverse_pending = False
            self._change_track(reverse, "倒车入位")
        return command

    def _track(self, state, dt, pose, obstacles, reverse):
        gear = Gear.R if reverse else Gear.D
        reverse_arcs = reverse and self.track.reverse_arcs
        narrow_reverse = reverse and self.plan.slot.width - self.car.width < 0.40
        reference = self.track.tracking_pose(pose, self.car)
        # 倒车轨迹无折返，用最近点避免连续沿用偏早的里程，尤其是 S 弯换舵时。
        projection = self.track.path.project(*reference.xy, hint_station=None if reverse_arcs else self.station)
        self.station = projection.station_m
        self.remaining = self.track.length - self.station
        if self.progress is None or self.station >= self.progress[0] + 0.15:
            self.progress = (self.station, state.t)
        distance = max(0.65, 0.30 + 0.38 * state.speed + state.speed**2 / (2 * 1.5))
        swept = self.track.ahead(self.station, distance)
        if projection.distance_m > 0.62:
            self.fault = "车辆横向偏离路线"
        elif any(not clear(self.track.body_pose(point, self.car, reverse), self.car, obstacles,
                           self.plan.borders, 0.02) for point in swept):
            self.fault = "前方制动距离内的路线被阻挡"
        elif state.t - self.progress[1] > 7.0:
            self.fault = "车身长时间未沿路线前进"
        if self.fault:
            return self._send(state, dt, 0.0, Gear.P, 0.0)

        stop_distance = (clamp(0.027 + 0.12 * state.speed, 0.052, 0.10) if reverse
                         else clamp(0.045 + 0.17 * state.speed, 0.065, 0.20))
        if narrow_reverse and self.drive.grade_rad < -self.EARLY_STAGE_UPHILL_RAD:
            # 训练端末段约 0.34 m/s 时制动后仍移动约 0.13 m。
            stop_distance = max(stop_distance, 0.075 + 0.14 * state.speed)
        stop_now = self.remaining <= stop_distance
        if stop_now and reverse and not narrow_reverse:
            heading_now = abs(math.remainder(pose.yaw - self.plan.slot.yaw, math.pi))
            if heading_now > PARK_HEADING_TOL_RAD and self.remaining > 0.01:
                stop_now = False
        if narrow_reverse and self.remaining <= 0.30 and parked_pose(pose, self.car, self.plan.slot, 0.025):
            stop_now = True
        if stop_now and not reverse:
            return self._prepare_reverse(state, dt, pose, obstacles)
        if stop_now:
            self.phase = "入位停稳"
            return self._send(state, dt, 0.0, Gear.R, self.steering)
        if self._can_reverse_early(state, pose, obstacles):
            return self._prepare_reverse(state, dt, pose, obstacles)

        arc_preview_s = 0.80 if narrow_reverse else 0.36
        preview_s = (0.16 if self.remaining < 1.0 else arc_preview_s if reverse_arcs else 0.62) if reverse else 0.32
        preview_distance = clamp(state.speed * preview_s, 0.05, 0.8)
        preview = self.track.at(self.station + preview_distance)
        tangent = self.track.at(self.station)
        travel_heading = pose.yaw + (math.pi if reverse else 0.0)
        error = math.remainder(tangent.heading - travel_heading, math.tau)
        _, cross = local(reference.xy, (tangent.x, tangent.y), tangent.heading)
        # 倒车沿行进方向跟踪，实际车轮转角符号和前进相反。
        tight_reverse = reverse_arcs and abs(preview.curvature) >= 0.16
        # 紧弯给航向更高权重，避免横移修正抵消回正所需的转角。
        heading_gain, cross_gain = (1.55, 0.57) if tight_reverse else (1.25, 1.15)
        angle = math.atan(self.car.wheelbase * preview.curvature) + heading_gain * error
        angle -= math.atan2(cross_gain * cross, 0.72 + 0.30 * state.speed)
        # 对常规车位先跟住后段圆弧，过早强制回正会少走末段的横向位移。
        terminal_align = reverse_arcs and self.remaining < (1.80 if narrow_reverse else 0.70)
        if terminal_align:
            terminal_error = math.remainder(self.track.points[-1].heading - travel_heading, math.tau)
            if abs(terminal_error) > math.radians(0.6):
                # 保留到终点还需要的回正量，避免前馈随尾段直线降为零时提前撤舵。
                correction = math.atan(self.car.wheelbase * terminal_error
                                       / max(self.remaining - stop_distance, 0.08))
                angle = math.copysign(max(abs(correction), angle * math.copysign(1.0, correction)), correction)
        steer_limit = 0.99 if tight_reverse or terminal_align else 0.95
        steering = clamp((-1.0 if reverse else 1.0) * angle / self.car.wheel_angle, -steer_limit, steer_limit)
        cap = (self.settings.reverse_kmh if reverse else self.settings.cruise_kmh) / 3.6
        cap = min(cap, math.sqrt(0.65 / max(abs(preview.curvature), 0.01)))
        if reverse and any(abs(point.curvature) > 0.16
                           for point in self.track.ahead(max(0.0, self.station - 0.22), 1.05)):
            cap = min(cap, 0.40)
        if reverse and self.remaining < 1.05:
            cap = min(cap, 0.31)
        if terminal_align and self.drive.grade_rad < -self.EARLY_STAGE_UPHILL_RAD:
            cap = min(cap, 0.21 + 0.10 * clamp((self.remaining - 0.16) / 0.70, 0.0, 1.0))
            if narrow_reverse:
                cap = min(cap, 0.16 + 0.12 * clamp((self.remaining - 0.25) / 1.25, 0.0, 1.0))
        target = speed_envelope(self.remaining, cap)
        return self._send(state, dt, target, gear, steering,
                          full_hold=(self.phase == "倒车入位" and not self.drive.started))

    def _can_reverse_early(self, state, pose, obstacles):
        if (self.phase != "驶向停位点" or self.plan.line_station is not None
                or self.remaining > self.EARLY_STAGE_WINDOW_M or state.speed > self.EARLY_STAGE_SPEED_MPS
                or self.drive.grade_rad < self.EARLY_STAGE_UPHILL_RAD or state.t < self.next_stage_check):
            return False
        self.next_stage_check = state.t + 0.35
        # 几何停位点附近先验证倒车可行，达到换挡速度后按实际位姿重建。
        try:
            build_reverse(pose, self.plan.slot, self.car, obstacles, self.plan.borders)
        except ValueError:
            return False
        return True

    def _send(self, state, dt, target, gear, steering, full_hold=False):
        self.steering += clamp(steering - self.steering, -2.6 * dt, 2.6 * dt)
        # D 挡前进起步若在坡上，先保持制动再叠加油门（坡道起步叠加）。
        # 倒车/R 挡和停车请求不受影响；平地时重力前馈为 0，行为与原来一致。
        assist_uphill = gear is Gear.D and target > 0.0
        pedals = self.drive.update(state, target, gear, assist_uphill=assist_uphill,
                                   full_hold=full_hold)
        self.fault = self.fault or self.drive.fault
        if self.fault is not None and pedals.held_s > 0.0:
            pedals = replace(pedals, held_s=0.0)
        phase = self.phase if self.fault is None else "停止：" + self.fault
        self.command = Command(pedals, self.steering, phase, target, self.remaining)
        return self.command
