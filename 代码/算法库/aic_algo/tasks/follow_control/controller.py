"""车辆跟随（附件一 2.3）的横向保持与纵向自适应巡航控制。

目标：沿起点到终点的直线行驶，识别同车道前方车辆，保持不小于 5 m 的间隔
（评分口径按车身净距留余量），前车提速、减速或消失时都能继续完成任务。
横向用纯跟踪航向修正，纵向用间隙目标速度 + 速度跟踪器。
"""

import math
from dataclasses import dataclass, replace

from ...core.launch import StandingStart
from .drive import PedalTracker


@dataclass(frozen=True)
class FollowSettings:
    """可调参数集中在此，入口通过构造该对象修改。"""

    cruise_speed_kmh: float = 16.0        # 无前车或间距很大时的巡航速度
    desired_bumper_gap_m: float = 8.0     # 目标车身净距，评分下限为 5 m
    min_bumper_gap_m: float = 5.0         # 低于该净距会扣分
    gap_gain: float = 0.8                 # 间距误差到速度补偿的增益，1/s
    lane_half_width_m: float = 2.2        # 同车道横向判定半宽
    # 终点通过速度。连续场景检查点无需减速时由适配器提高到巡航速度。
    finish_speed_mps: float = 0.5

    def __post_init__(self) -> None:
        if not (math.isfinite(self.cruise_speed_kmh) and self.cruise_speed_kmh > 0.0):
            raise ValueError("巡航速度应为正的有限数值。")
        if not 0.0 <= self.finish_speed_mps <= self.cruise_speed_mps + 1e-9:
            raise ValueError("终点通过速度应在 [0, 巡航速度] 内。")
        if not 0.0 < self.min_bumper_gap_m < self.desired_bumper_gap_m <= 15.0:
            raise ValueError("目标净距应大于 5 m 下限且不超过 15 m。")
        if not 0.0 < self.gap_gain <= 3.0:
            raise ValueError("间距增益应在 (0, 3] 内。")

    @property
    def cruise_speed_mps(self) -> float:
        return self.cruise_speed_kmh / 3.6


@dataclass(frozen=True)
class VehicleState:
    """主车状态，长度宽度用于计算车身净距。"""

    x: float
    y: float
    yaw_rad: float
    speed_mps: float
    length_m: float
    width_m: float


@dataclass(frozen=True)
class ObservedVehicle:
    """同车道候选前车，坐标和速度均为米、米每秒。"""

    id: int
    x: float
    y: float
    yaw_rad: float
    vx_mps: float
    vy_mps: float
    length_m: float
    width_m: float


@dataclass(frozen=True)
class Control:
    throttle: float
    brake: float
    steering: float
    remaining_m: float
    lateral_m: float
    center_gap_m: float | None
    bumper_gap_m: float | None
    lead_speed_mps: float | None
    target_speed_mps: float
    phase: str


@dataclass(frozen=True)
class _Lead:
    vehicle: ObservedVehicle
    station_m: float
    center_gap_m: float
    bumper_gap_m: float
    lateral_m: float
    forward_speed_mps: float


class StraightPath:
    """起点—终点直线上的投影。"""

    def __init__(self, start: tuple[float, float], end: tuple[float, float]) -> None:
        dx, dy = end[0] - start[0], end[1] - start[1]
        self.length_m = math.hypot(dx, dy)
        if not math.isfinite(self.length_m) or self.length_m < 1.0:
            raise ValueError("起点和终点距离无效，请检查场景坐标。")
        self.start_x, self.start_y = start
        self.ux, self.uy = dx / self.length_m, dy / self.length_m
        self.heading = math.atan2(dy, dx)

    def project(self, x: float, y: float) -> tuple[float, float]:
        dx, dy = x - self.start_x, y - self.start_y
        return self.ux * dx + self.uy * dy, self.ux * dy - self.uy * dx


class FollowController:
    """同车道前车跟随控制器。"""

    _FINISH_SLOW_M = 2.0       # 距终点该距离内主动降速，平稳通过检查点
    _FINISH_DONE_M = 1.0       # 越过终点这么多米后制动，等待平台结束
    _LOST_LEAD_GRACE_S = 0.5   # 前车短暂丢失时保持原目标速度的时间

    def __init__(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        settings: FollowSettings,
    ) -> None:
        self.path = StraightPath(start, end)
        self.settings = settings
        self.tracker = PedalTracker()
        self.launch: StandingStart | None = self._new_launch()
        self.last_target_speed: float | None = None
        self.lead_lost_s = 0.0
        self.emergency_decel: float | None = None
        self.previous_lead_id: int | None = None
        self.previous_lead_station: float | None = None
        self.previous_lead_time: float | None = None
        self.lead_speed_est = 0.0

    @staticmethod
    def _new_launch() -> StandingStart:
        # 跟随实测对首次踏板更敏感，沿用分段流程并减小第一档。
        return StandingStart(start_throttle=0.0044, max_start_throttle=0.0052,
                             boost_after_s=0.70,
                             rolling_throttle=PedalTracker.LOW_SPEED_THROTTLE_FLOOR)

    def update(
        self,
        state: VehicleState,
        elapsed_s: float,
        step_s: float,
        obstacles: tuple[ObservedVehicle, ...],
        *,
        gear_echo: str | None = None,
        throttle_echo: float | None = None,
        brake_echo: float | None = None,
    ) -> Control:
        if not all(math.isfinite(v) for v in (
            state.x, state.y, state.yaw_rad, state.speed_mps,
            state.length_m, state.width_m, elapsed_s, step_s,
        )):
            raise ValueError("收到无效的车辆位置、速度或仿真时间。")
        if min(state.length_m, state.width_m) <= 0.0:
            raise ValueError("主车尺寸无效。")
        if step_s <= 0.0 or step_s > 1.0:
            raise ValueError("仿真步长应在 (0, 1] s 内。")

        station, lateral = self.path.project(state.x, state.y)
        remaining = self.path.length_m - station
        speed = abs(state.speed_mps)
        lead = self._select_lead(state, station, lateral, obstacles)
        lead = self._estimate_lead_speed(lead, elapsed_s)

        steering = self._lateral_control(state, lateral, speed)

        target_speed, phase = self._target_speed(state, lead, remaining, step_s)
        launch_target = min(target_speed, self.tracker.speed_ceiling_mps)
        if self.emergency_decel is not None or launch_target <= max(0.05, speed):
            # 前车突然变慢或距离不足时，直接撤销起步余量，当帧回到制动判断。
            self.launch = None
        elif (self.launch is None and speed < 0.03 and self.tracker.stall_time >= 0.25
              and self.tracker.pedal <= 0.0):
            self.launch = self._new_launch()
        if self.launch is not None:
            launch_mode = self.launch.update(
                progress_m=station, speed=speed, target_speed=launch_target,
                elapsed_s=elapsed_s,
                drive_ready=gear_echo in (None, "D") and (brake_echo or 0.0) <= 0.01,
            )
            if launch_mode is not None:
                return self._control(self.launch.throttle, 0.0, steering,
                                     remaining, lateral, lead, target_speed, launch_mode)
            if self.launch.throttle > 0.0:
                self.tracker.accept_launch(speed, self.launch.throttle)
                self.launch = None
                return self._control(self.tracker.pedal, 0.0, steering,
                                     remaining, lateral, lead, target_speed, "交接低速控制")
            self.launch = None
        throttle, brake = self.tracker.update(
            target_speed, speed, step_s, self.emergency_decel,
            throttle_echo=throttle_echo, brake_echo=brake_echo,
        )
        return self._control(throttle, brake, steering, remaining, lateral, lead,
                             target_speed, phase)

    # -------------------------------------------------------------- 前车识别
    def _select_lead(
        self,
        state: VehicleState,
        station: float,
        lateral: float,
        obstacles: tuple[ObservedVehicle, ...],
    ) -> _Lead | None:
        nearest: _Lead | None = None
        ego_extent = self._half_extent(
            state.length_m, state.width_m, state.yaw_rad - self.path.heading
        )
        for obj in obstacles:
            if not all(math.isfinite(v) for v in (
                obj.x, obj.y, obj.yaw_rad, obj.vx_mps, obj.vy_mps,
                obj.length_m, obj.width_m,
            )):
                continue
            if min(obj.length_m, obj.width_m) <= 0.0:
                continue
            obj_station, obj_lateral = self.path.project(obj.x, obj.y)
            center_gap = obj_station - station
            if center_gap <= 0.2:
                continue
            # 同车道判定：相对横向偏差在车道半宽内。
            if abs(obj_lateral - lateral) > self.settings.lane_half_width_m:
                continue
            forward_speed = self.path.ux * obj.vx_mps + self.path.uy * obj.vy_mps
            if forward_speed < -0.5:
                continue
            lead_extent = self._half_extent(
                obj.length_m, obj.width_m, obj.yaw_rad - self.path.heading
            )
            bumper_gap = center_gap - ego_extent - lead_extent
            candidate = _Lead(
                vehicle=obj,
                station_m=obj_station,
                center_gap_m=center_gap,
                bumper_gap_m=bumper_gap,
                lateral_m=obj_lateral - lateral,
                forward_speed_mps=max(0.0, forward_speed),
            )
            if nearest is None or candidate.bumper_gap_m < nearest.bumper_gap_m:
                nearest = candidate
        return nearest

    @staticmethod
    def _half_extent(length_m: float, width_m: float, relative_yaw_rad: float) -> float:
        cosine, sine = abs(math.cos(relative_yaw_rad)), abs(math.sin(relative_yaw_rad))
        return (cosine * length_m + sine * width_m) / 2.0

    def _estimate_lead_speed(self, lead: _Lead | None, elapsed_s: float) -> _Lead | None:
        """用前车位置差分估计速度。

        平台对脚本驱动的车辆可能给出恒为 0 的速度字段，只看 vel_x/vel_y 会把
        正在驶离的前车当成静止车，导致间距目标错误。位置差分与速度字段取较大
        值，兼顾两类数据源。
        """
        if lead is None:
            self.previous_lead_id = None
            self.previous_lead_time = None
            self.lead_speed_est = 0.0
            return None
        dt = None if self.previous_lead_time is None else elapsed_s - self.previous_lead_time
        if lead.vehicle.id == self.previous_lead_id and dt is not None \
                and 0.0 < dt <= 0.5 and self.previous_lead_station is not None:
            sample = (lead.station_m - self.previous_lead_station) / dt
            sample = max(-1.0, min(20.0, sample))
            self.lead_speed_est += 0.2 * (sample - self.lead_speed_est)
        else:
            self.lead_speed_est = lead.forward_speed_mps
        self.previous_lead_id = lead.vehicle.id
        self.previous_lead_station = lead.station_m
        self.previous_lead_time = elapsed_s
        estimated = max(0.0, lead.forward_speed_mps, self.lead_speed_est)
        return replace(lead, forward_speed_mps=estimated)

    # -------------------------------------------------------------- 速度目标
    def _target_speed(
        self, state: VehicleState, lead: _Lead | None, remaining: float, step_s: float
    ) -> tuple[float, str]:
        cruise = self.settings.cruise_speed_mps
        speed = abs(state.speed_mps)
        self.emergency_decel = None

        if lead is None:
            self.lead_lost_s += step_s
            if self.last_target_speed is not None \
                    and self.lead_lost_s <= self._LOST_LEAD_GRACE_S:
                # 保持丢失前的目标车速，而不是前车实测速度：前车可能被平台
                # 脚本驱动但速度字段为 0，按速度字段保持会凭空刹车再加速。
                target = min(cruise, self.last_target_speed)
                phase = "前车短暂丢失，保持目标"
            else:
                if self.last_target_speed is not None or speed < 1.8:
                    self.tracker.recover_cruise(speed >= 1.8)
                self.last_target_speed = None
                target = cruise
                phase = "前车丢失，巡航"
        else:
            self.tracker.recover_cruise(False)
            self.lead_lost_s = 0.0
            # 按车速增加跟随余量，前车先通过检查点后仍需要保持净距。
            desired_gap = self.settings.desired_bumper_gap_m + 0.45 * speed
            gap_error = lead.bumper_gap_m - desired_gap
            target = lead.forward_speed_mps + self.settings.gap_gain * gap_error
            target = max(0.0, min(cruise, target))
            phase = "跟随前车"
            closing = max(0.0, speed - lead.forward_speed_mps)
            margin = lead.bumper_gap_m - self.settings.min_bumper_gap_m
            # 给踏板反应留 0.5 s，并在评分线外留 1 m。以相对速度计算可用制动距离。
            response_s = 0.5
            comfort_decel = 1.8
            usable = max(0.0, margin - 1.0)
            response_speed = comfort_decel * response_s
            safe_closing = math.sqrt(response_speed**2 + 2.0 * comfort_decel * usable) - response_speed
            target = min(target, lead.forward_speed_mps + safe_closing)
            braking_distance = max(0.05, usable - closing * response_s)
            needed = closing**2 / (2.0 * braking_distance)
            if margin <= 0.02:
                target, phase = 0.0, "车距不足，制动"
                self.emergency_decel = 4.5
            elif needed > 2.5:
                target, phase = 0.0, "紧跟随，紧急制动"
                self.emergency_decel = min(4.5, needed)
            self.last_target_speed = target

        finish_speed = self.settings.finish_speed_mps
        # 连续场景的检查点只需通过：finish_speed 被适配器提高到巡航速度，
        # 此时不再执行终点减速和越过终点后的制动。
        checkpoint = finish_speed >= 0.9 * self.settings.cruise_speed_mps
        if remaining <= -self._FINISH_DONE_M:
            return (target, "已越过终点") if checkpoint else (0.0, "已越过终点")
        if remaining <= 0.0:
            if checkpoint:
                return target, "通过终点"
            return (min(target, finish_speed,
                        max(0.0, remaining + finish_speed)), "越过终点")
        if remaining <= self._FINISH_SLOW_M:
            target = min(target, max(finish_speed, remaining))
            phase = "接近终点"
        return target, phase

    # -------------------------------------------------------------- 横向控制
    def _lateral_control(self, state: VehicleState, lateral_m: float, speed: float) -> float:
        lookahead = max(4.5, 0.65 * speed)
        target_heading = self.path.heading + math.atan2(-lateral_m, lookahead)
        heading_error = math.remainder(target_heading - state.yaw_rad, math.tau)
        return max(-0.42, min(0.42, -1.3 * heading_error))

    # ------------------------------------------------------------------ 输出
    def _control(
        self, throttle: float, brake: float, steering: float,
        remaining: float, lateral: float, lead: _Lead | None,
        target_speed: float, phase: str,
    ) -> Control:
        return Control(
            throttle=throttle,
            brake=brake,
            steering=steering,
            remaining_m=remaining,
            lateral_m=lateral,
            center_gap_m=None if lead is None else lead.center_gap_m,
            bumper_gap_m=None if lead is None else lead.bumper_gap_m,
            lead_speed_mps=None if lead is None else lead.forward_speed_mps,
            target_speed_mps=target_speed,
            phase=phase,
        )
