"""车辆紧急停止（附件一 2.4）的跟随、接近停车与保持控制。

目标：直线跟随前方车辆；前车停稳后，以中心点计停在距前车中心 5 m 处，
速度与加速度归零并保持 5 s。间距判定使用前车与主车中心点的纵向投影距离。
"""

import math
from dataclasses import dataclass, replace

from .drive import PedalTracker


@dataclass(frozen=True)
class EmergencyStopSettings:
    cruise_speed_kmh: float = 16.0       # 跟随巡航速度
    follow_center_gap_m: float = 12.0    # 行驶中的目标中心距，留出前车急停余量
    stop_center_gap_m: float = 5.0       # 评分要求的停车中心距
    stop_margin_m: float = 0.05          # 在 5 m 基础上再多留 5 cm，避免贴碰
    approach_decel_mps2: float = 0.8     # 接近停车点的规划减速度
    hold_time_s: float = 5.0             # 停稳保持时间
    time_limit_s: float = 100.0          # 单项时限
    lane_half_width_m: float = 2.2       # 同车道横向判定半宽
    lead_stop_speed_mps: float = 0.15    # 判定前车停稳的速度阈值
    lead_stopped_hold_s: float = 0.40    # 前车低速持续该时间才认定停稳
    hold_enter_speed_mps: float = 0.20   # 进入保持阶段的车速上限
    hold_quiet_speed_mps: float = 0.05   # 计入保持时间所需的低速阈值
    hold_quiet_accel_mps2: float = 0.30  # 计入保持时间所需的加速度阈值

    def __post_init__(self) -> None:
        if not 0.0 < self.cruise_speed_kmh < 60.0:
            raise ValueError("巡航速度应大于 0 且低于默认限速 60 km/h。")
        if not 0.0 < self.follow_center_gap_m <= 30.0:
            raise ValueError("跟随中心距应在 (0, 30] m 内。")
        if not 0.0 < self.stop_center_gap_m < self.follow_center_gap_m:
            raise ValueError("停车中心距应大于 0 且小于跟随中心距。")
        if not 0.0 <= self.stop_margin_m <= 0.5:
            raise ValueError("停车余量应在 0~0.5 m 内。")
        if not 0.0 < self.approach_decel_mps2 <= 3.0:
            raise ValueError("接近停车点的规划减速度应在 (0, 3] m/s² 内。")
        if self.hold_time_s < 5.0:
            raise ValueError("保持时间不得少于评分要求的 5 s。")
        if not 0.0 < self.time_limit_s <= 100.0:
            raise ValueError("紧急停止单项时限应大于 0 且不超过 100 s。")

    @property
    def cruise_speed_mps(self) -> float:
        return self.cruise_speed_kmh / 3.6

    @property
    def stop_target_gap_m(self) -> float:
        return self.stop_center_gap_m + self.stop_margin_m


@dataclass(frozen=True)
class VehicleState:
    x: float
    y: float
    yaw_rad: float
    speed_mps: float
    length_m: float
    width_m: float


@dataclass(frozen=True)
class ObservedVehicle:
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
    stop_error_m: float | None
    hold_elapsed_s: float
    phase: str
    parking_gear: bool = False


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


class EmergencyStopController:
    """前车跟随 + 前车停稳后 5 m 中心距定点停车。"""

    _HOLD_BRAKE = 0.75
    _HOLD_BRAKE_RAMP_PER_S = 1.5
    _PARK_SPEED_MPS = 0.05
    _PARK_TIMEOUT_SPEED_MPS = 0.12
    _PARK_AFTER_S = 1.0
    _PARK_TOL_M = 0.15
    _GAIN_LEARN_MIN_ACCEL = 0.3
    _ACCEL_FILTER_RATE = 0.25
    _LEAD_LOST_GRACE_S = 0.5

    def __init__(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        settings: EmergencyStopSettings,
    ) -> None:
        self.path = StraightPath(start, end)
        self.settings = settings
        self.tracker = PedalTracker()
        self.phase = "跟随"
        # 前车位置差分测速，兼容平台脚本车速度字段恒为 0 的情况。
        self.previous_lead_id: int | None = None
        self.previous_lead_station: float | None = None
        self.previous_lead_time: float | None = None
        self.lead_speed_est = 0.0
        # 前车停稳判定与停车目标。
        self.lead_stopped_since: float | None = None
        self.lead_resumed_since: float | None = None
        self.stop_target_station: float | None = None
        self.stop_error: float | None = None
        self.lead_lost_since: float | None = None
        self.lateral_target = 0.0
        # 保持阶段。
        self.holding = False
        self.hold_duration = 0.0
        self.hold_elapsed = 0.0
        self.hold_brake = 0.0
        self.parking = False
        # 逐帧实测加速度，用于保持计时。
        self.last_speed = 0.0
        self.accel_filtered = 0.0

    def update(
        self,
        state: VehicleState,
        elapsed_s: float,
        step_s: float,
        obstacles: tuple[ObservedVehicle, ...],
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
        speed = abs(state.speed_mps)
        raw_accel = (speed - self.last_speed) / step_s
        self.accel_filtered += self._ACCEL_FILTER_RATE * (raw_accel - self.accel_filtered)
        self.last_speed = speed

        lead = self._select_lead(state, station, lateral, obstacles)
        lead = self._estimate_lead_speed(lead, elapsed_s)
        steering = self._lateral_control(state, lateral, speed)

        if elapsed_s >= self.settings.time_limit_s:
            return self._control(0.0, 0.55, steering, station, lateral, lead,
                                 0.0, "超时")

        if self.holding:
            return self._hold(state, station, lateral, lead, speed, step_s)

        # ------------------------------------------------------ 前车停稳判定
        if lead is not None:
            if lead.forward_speed_mps < self.settings.lead_stop_speed_mps:
                if self.lead_stopped_since is None:
                    self.lead_stopped_since = elapsed_s
            else:
                self.lead_stopped_since = None

            if self.stop_target_station is not None:
                # 前车重新起步则放弃停车目标，回到跟随。
                if lead.forward_speed_mps > 0.5:
                    if self.lead_resumed_since is None:
                        self.lead_resumed_since = elapsed_s
                    elif elapsed_s - self.lead_resumed_since >= 0.3:
                        self.stop_target_station = None
                        self.lead_stopped_since = None
                        self.stop_error = None
                else:
                    self.lead_resumed_since = None
                    # 前车仍停着（允许轻微蠕行），持续把停车点锚定在它后方。
                    self.stop_target_station = lead.station_m - self.settings.stop_target_gap_m
            elif self.lead_stopped_since is not None \
                    and elapsed_s - self.lead_stopped_since >= self.settings.lead_stopped_hold_s:
                self.stop_target_station = lead.station_m - self.settings.stop_target_gap_m
                self.phase = "前车已停，接近停车点"

        # ------------------------------------------------------ 接近停车点
        if self.stop_target_station is not None:
            remaining = self.stop_target_station - station
            if lead is not None:
                # 停车点横向对准前车中心，避免纵向到了 5 m 但横向偏差仍计分。
                self.lateral_target += 0.25 * (lead.lateral_m - self.lateral_target)
            self.stop_error = self._stop_error(lead, station, lateral)
            if remaining <= 0.06 and speed <= self.settings.hold_enter_speed_mps:
                self.holding = True
                self.hold_duration = 0.0
                self.hold_elapsed = 0.0
                self.hold_brake = max(0.0, -self.tracker.pedal)
                return self._hold(state, station, lateral, lead, speed, step_s)

            if remaining <= 0.0:
                target_speed = 0.0
            else:
                target_speed = min(
                    self.settings.cruise_speed_mps,
                    math.sqrt(2.0 * self.settings.approach_decel_mps2
                              * max(remaining - 0.01, 0.0)),
                )
            throttle, brake = self.tracker.update(target_speed, speed, step_s)
            return self._control(throttle, brake, steering, station, lateral, lead,
                                 target_speed, "前车已停，接近停车点")

        # ------------------------------------------------------ 跟随前车
        if lead is None:
            if self._lead_lost_grace(elapsed_s):
                throttle, brake = self.tracker.update(
                    min(self.settings.cruise_speed_mps, speed), speed, step_s
                )
                return self._control(throttle, brake, steering, station, lateral, None,
                                     speed, "前车短暂丢失")
            return self._control(0.0, 0.55, steering, station, lateral, None,
                                 0.0, "前车观测缺失，制动")

        self.lateral_target = 0.0
        closing = max(0.0, speed - lead.forward_speed_mps)
        target_speed = lead.forward_speed_mps \
            + 0.8 * (lead.center_gap_m - self.settings.follow_center_gap_m)
        target_speed = max(0.0, min(self.settings.cruise_speed_mps, target_speed))
        emergency_decel = None
        margin = lead.center_gap_m - self.settings.stop_center_gap_m
        needed = 0.0 if closing <= 0.05 else (
            closing * closing / (2.0 * max(margin - 0.5, 0.05)) + 0.3
        )
        if lead.center_gap_m < 8.0 and closing > 0.2:
            target_speed = 0.0
            self.phase = "前车减速，制动"
        if margin <= 0.4:
            target_speed = 0.0
            emergency_decel = 4.5
            self.phase = "车距不足，紧急制动"
        elif needed > 2.5:
            target_speed = 0.0
            emergency_decel = min(4.5, needed)
            self.phase = "接近过快，紧急制动"
        else:
            self.phase = "跟随前车"
        throttle, brake = self.tracker.update(
            target_speed, speed, step_s, emergency_decel
        )
        return self._control(throttle, brake, steering, station, lateral, lead,
                             target_speed, self.phase)

    # -------------------------------------------------------------- 保持阶段
    def _hold(
        self, state: VehicleState, station: float, lateral: float,
        lead: _Lead | None, speed: float, step_s: float,
    ) -> Control:
        self.hold_duration += step_s
        if not self.parking:
            stopped = speed <= self._PARK_SPEED_MPS
            timed_out = self.hold_duration >= self._PARK_AFTER_S \
                and speed <= self._PARK_TIMEOUT_SPEED_MPS
            error_ok = self.stop_error is not None and abs(self.stop_error) <= self._PARK_TOL_M
            if error_ok and (stopped or timed_out):
                self.parking = True
        quiet = speed <= self.settings.hold_quiet_speed_mps \
            and abs(self.accel_filtered) <= self.settings.hold_quiet_accel_mps2
        self.hold_elapsed = self.hold_elapsed + step_s if quiet else 0.0
        # 前车在保持期间驶离时冻结停车误差，目标点按停车时刻的前车中心计算。
        if lead is not None and lead.forward_speed_mps < 0.3:
            self.stop_error = self._stop_error(lead, station, lateral)
        self.hold_brake = min(self._HOLD_BRAKE,
                              self.hold_brake + self._HOLD_BRAKE_RAMP_PER_S * step_s)
        return self._control(0.0, self.hold_brake, 0.0, station, lateral, lead,
                             0.0, "保持", parking_gear=self.parking)

    def _stop_error(self, lead: _Lead | None, station: float, lateral: float) -> float | None:
        if lead is not None:
            gap = lead.station_m - station
            return math.hypot(gap - self.settings.stop_center_gap_m, lateral - lead.lateral_m)
        if self.stop_target_station is None:
            return None
        return abs((self.stop_target_station + self.settings.stop_target_gap_m - station)
                   - self.settings.stop_center_gap_m)

    # -------------------------------------------------------------- 前车识别
    def _select_lead(
        self, state: VehicleState, station: float, lateral: float,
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
            if abs(obj_lateral - lateral) > self.settings.lane_half_width_m:
                continue
            forward_speed = self.path.ux * obj.vx_mps + self.path.uy * obj.vy_mps
            if forward_speed < -0.5:
                continue
            lead_extent = self._half_extent(
                obj.length_m, obj.width_m, obj.yaw_rad - self.path.heading
            )
            candidate = _Lead(
                vehicle=obj,
                station_m=obj_station,
                center_gap_m=center_gap,
                bumper_gap_m=center_gap - ego_extent - lead_extent,
                lateral_m=obj_lateral,
                forward_speed_mps=max(0.0, forward_speed),
            )
            if nearest is None or candidate.center_gap_m < nearest.center_gap_m:
                nearest = candidate
        return nearest

    @staticmethod
    def _half_extent(length_m: float, width_m: float, relative_yaw_rad: float) -> float:
        cosine, sine = abs(math.cos(relative_yaw_rad)), abs(math.sin(relative_yaw_rad))
        return (cosine * length_m + sine * width_m) / 2.0

    def _estimate_lead_speed(self, lead: _Lead | None, elapsed_s: float) -> _Lead | None:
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
        self.lead_lost_since = None
        estimated = max(0.0, lead.forward_speed_mps, self.lead_speed_est)
        return replace(lead, forward_speed_mps=estimated)

    def _lead_lost_grace(self, elapsed_s: float) -> bool:
        """前车短暂丢失时按原速度滑行 0.5 s，之后制动。"""
        if self.lead_lost_since is None:
            self.lead_lost_since = elapsed_s
        return elapsed_s - self.lead_lost_since <= self._LEAD_LOST_GRACE_S

    # -------------------------------------------------------------- 横向控制
    def _lateral_control(self, state: VehicleState, lateral_m: float, speed: float) -> float:
        lookahead = max(4.5, 0.65 * speed)
        cross_error = lateral_m - self.lateral_target
        target_heading = self.path.heading + math.atan2(-cross_error, lookahead)
        heading_error = math.remainder(target_heading - state.yaw_rad, math.tau)
        return max(-0.42, min(0.42, -1.3 * heading_error))

    # ------------------------------------------------------------------ 输出
    def _control(
        self, throttle: float, brake: float, steering: float,
        station: float, lateral: float, lead: _Lead | None,
        target_speed: float, phase: str, parking_gear: bool = False,
    ) -> Control:
        if self.stop_target_station is not None:
            remaining = self.stop_target_station - station
        else:
            remaining = self.path.length_m - station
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
            stop_error_m=self.stop_error,
            hold_elapsed_s=self.hold_elapsed,
            phase=phase,
            parking_gear=parking_gear,
        )
