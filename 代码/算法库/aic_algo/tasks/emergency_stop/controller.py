"""车辆紧急停止（附件一 2.4）的跟随、接近停车与保持控制。

目标：直线跟随前方车辆；前车停稳后，以中心点计停在距前车中心 5 m 处，
速度与加速度归零并保持 5 s。间距判定使用前车与主车中心点的纵向投影距离。
"""

import logging
import math
from dataclasses import dataclass, replace

from ...core.longitudinal import ParkHold, limit_stop_brake
from ...core.model import ObservedVehicle
from .drive import PedalTracker

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EmergencyStopSettings:
    cruise_speed_kmh: float = 16.0       # 跟随巡航速度
    follow_center_gap_m: float = 12.0    # 行驶中的目标中心距，留出前车急停余量
    stop_center_gap_m: float = 5.0       # 评分要求的停车中心距
    stop_margin_m: float = 0.05          # 在 5 m 基础上再多留 5 cm，避免贴碰
    approach_decel_mps2: float = 1.8     # 常规制动段，近停按剩余距离柔和收尾
    preferred_clearance_m: float = 0.45  # 车身净距，评分点附近另留定位误差余量
    hold_time_s: float = 5.0             # 停稳保持时间
    lane_half_width_m: float = 2.2       # 同车道横向判定半宽
    lead_stop_speed_mps: float = 0.15    # 判定前车停稳的速度阈值
    lead_stopped_hold_s: float = 0.40    # 前车低速持续该时间才认定停稳
    hold_enter_speed_mps: float = 0.20   # 进入保持阶段的车速上限
    hold_quiet_speed_mps: float = 0.05   # 计入保持时间所需的低速阈值
    hold_quiet_accel_mps2: float = 0.30  # 计入保持时间所需的加速度阈值

    def __post_init__(self) -> None:
        if not (math.isfinite(self.cruise_speed_kmh) and self.cruise_speed_kmh > 0.0):
            raise ValueError("巡航速度应为正的有限数值。")
        if not 0.0 < self.follow_center_gap_m <= 30.0:
            raise ValueError("跟随中心距应在 (0, 30] m 内。")
        if not 0.0 < self.stop_center_gap_m < self.follow_center_gap_m:
            raise ValueError("停车中心距应大于 0 且小于跟随中心距。")
        if not 0.0 <= self.stop_margin_m <= 0.5:
            raise ValueError("停车余量应在 0~0.5 m 内。")
        if not 0.0 < self.approach_decel_mps2 <= 3.0:
            raise ValueError("接近停车点的规划减速度应在 (0, 3] m/s² 内。")
        if not 0.0 < self.preferred_clearance_m <= 2.0:
            raise ValueError("停车净距应在 (0, 2] m 内。")
        if self.hold_time_s < 5.0:
            raise ValueError("保持时间不得少于评分要求的 5 s。")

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

    @property
    def gear(self) -> str:
        return "P" if self.parking_gear else "D"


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

    _PARK_TOL_M = 0.15
    _GAIN_LEARN_MIN_ACCEL = 0.3
    _ACCEL_FILTER_RATE = 0.25
    _LEAD_LOST_GRACE_S = 0.5
    _BRAKE_RESPONSE_S = 0.35
    _ENDPOINT_RESERVE_M = 0.10
    _ENDPOINT_MATCH_M = 0.75
    _MIN_PARK_CLEARANCE_M = 0.12

    def __init__(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        settings: EmergencyStopSettings,
    ) -> None:
        self.path = StraightPath(start, end)
        self.settings = settings
        self._approach_limit = None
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
        self.score_station: float | None = None
        self.previous_target_speed: float | None = None
        self.stop_error: float | None = None
        self.lead_lost_since: float | None = None
        self.lateral_target = 0.0
        # 保持阶段。
        self.holding = False
        self.hold_brake = 0.0
        self._park_logged = False
        self.park_hold = ParkHold(settings.hold_enter_speed_mps, settings.hold_quiet_speed_mps,
                                  settings.hold_quiet_accel_mps2)
        # 逐帧实测加速度，用于保持计时。
        self.last_speed = 0.0
        self.accel_filtered = 0.0

    @property
    def hold_elapsed(self) -> float:
        return self.park_hold.hold_elapsed

    def update(
        self,
        state: VehicleState,
        elapsed_s: float,
        step_s: float,
        obstacles: tuple[ObservedVehicle, ...],
        gear_echo: str | None = None,
        *,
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
        speed = abs(state.speed_mps)
        raw_accel = (speed - self.last_speed) / step_s
        self.accel_filtered += self._ACCEL_FILTER_RATE * (raw_accel - self.accel_filtered)
        self.last_speed = speed

        lead = self._select_lead(state, station, lateral, obstacles)
        lead = self._estimate_lead_speed(lead, elapsed_s)
        steering = self._lateral_control(state, lateral, speed)

        if self.holding:
            return self._hold(state, station, lateral, lead, speed, elapsed_s, step_s, gear_echo)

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
                        self.score_station = None
                        self.lead_stopped_since = None
                        self.stop_error = None
                else:
                    self.lead_resumed_since = None
                    # 前车仍停着（允许轻微蠕行），持续把停车点锚定在它后方。
                    self._update_stop_target(lead)
            elif self.lead_stopped_since is not None \
                    and elapsed_s - self.lead_stopped_since >= self.settings.lead_stopped_hold_s:
                self._update_stop_target(lead)
                self.phase = "前车已停，接近停车点"

        # ------------------------------------------------------ 接近停车点
        self.tracker.approaching_stop = self.stop_target_station is not None
        if not self.tracker.approaching_stop:
            self._approach_limit = None
        if self.stop_target_station is not None:
            remaining = self.stop_target_station - station
            steering = self._lateral_control(state, lateral, speed)
            self.stop_error = self._stop_error(station, lateral)
            if remaining <= 0.06 and speed <= self.settings.hold_enter_speed_mps:
                self.holding = True
                self.hold_brake = max(0.0, -self.tracker.pedal)
                return self._hold(state, station, lateral, lead, speed, elapsed_s, step_s, gear_echo)

            target_speed = min(self.settings.cruise_speed_mps, self._approach_speed(remaining))
            # 前车已停时，接近制动点不再为了追赶较高的速度包络而加速。
            if remaining <= 30.0:
                if self._approach_limit is None:
                    self._approach_limit = max(speed + 0.15, 5.0)
                target_speed = min(target_speed, self._approach_limit)
            emergency_decel = self._emergency_decel(lead, speed)
            if remaining <= 0.01 or emergency_decel is not None:
                target_speed = 0.0
                self.previous_target_speed = 0.0
            else:
                self.previous_target_speed = target_speed
            self.phase = "接近停车点，紧急制动" if emergency_decel is not None else "前车已停，接近停车点"
        elif lead is None:
            self.tracker.standing_start = None
            if self._lead_lost_grace(elapsed_s):
                throttle, brake = self.tracker.update(
                    min(self.settings.cruise_speed_mps, speed), speed, step_s,
                    brake_only=True, brake_echo=brake_echo,
                )
                return self._control(throttle, brake, steering, station, lateral, None,
                                     speed, "前车短暂丢失")
            self.tracker.rolling_window_speed = None
            throttle, brake = self.tracker.hold(limit_stop_brake(0.55, speed), speed, step_s, fixed=True)
            return self._control(throttle, brake, steering, station, lateral, None,
                                 0.0, "前车观测缺失，制动")
        else:
            self.lateral_target = 0.0
            target_speed = lead.forward_speed_mps \
                + 0.8 * (lead.center_gap_m - self.settings.follow_center_gap_m)
            approach_station = self._stop_stations(lead)[0]
            # 前车尚在行驶时先按场景停车线降速，并保持跟车净距。
            target_speed = max(0.0, min(
                self.settings.cruise_speed_mps, target_speed,
                self._approach_speed(self.path.length_m - station),
                lead.forward_speed_mps + self._approach_speed(approach_station - station),
            ))
            emergency_decel = self._emergency_decel(lead, speed)
            if emergency_decel is not None:
                target_speed = 0.0
                self.previous_target_speed = 0.0
                self.phase = "接近过快，紧急制动"
            else:
                target_speed = self._slew_target(target_speed, speed, step_s)
                self.phase = "跟随前车"

        start = self.tracker.start_from_rest(
            progress_m=station, speed=speed, target_speed=target_speed, elapsed_s=elapsed_s,
            gear_echo=gear_echo, brake_echo=brake_echo,
        )
        if start is not None:
            throttle, phase = start
            return self._control(throttle, 0.0, steering, station, lateral, lead, target_speed, phase)
        throttle, brake = self.tracker.update(
            target_speed, speed, step_s, emergency_decel,
            throttle_echo=throttle_echo, brake_echo=brake_echo, brake_only=gear_echo not in (None, "D"),
        )
        return self._control(throttle, brake, steering, station, lateral, lead,
                             target_speed, self.phase)

    # -------------------------------------------------------------- 保持阶段
    def _hold(
        self, state: VehicleState, station: float, lateral: float,
        lead: _Lead | None, speed: float, elapsed_s: float, step_s: float, gear_echo: str | None,
    ) -> Control:
        # 前车驶离时仍以停稳时选定的目标核对位置。
        self.stop_error = self._stop_error(station, lateral)
        in_target = (self.stop_target_station is not None
                     and math.hypot(station - self.stop_target_station,
                                    lateral - self.lateral_target) <= self._PARK_TOL_M)
        self.hold_brake, phase = self.park_hold.update(
            position=(state.x, state.y), speed=speed, accel=self.accel_filtered,
            elapsed_s=elapsed_s, step_s=step_s, gear_echo=gear_echo,
            in_target=in_target, previous_brake=self.hold_brake,
        )
        if self.park_hold.parking and not self._park_logged:
            log.info("紧急停止停车：目标偏差 %.2f m，场景终点偏差 %.2f m，"
                     "前车中心距 %s m，车身净距 %s m",
                     self.stop_error, math.hypot(station - self.path.length_m, lateral),
                     "—" if lead is None else f"{lead.center_gap_m:.2f}",
                     "—" if lead is None else f"{lead.bumper_gap_m:.2f}")
            self._park_logged = True
        return self._control(0.0, self.hold_brake, 0.0, station, lateral, lead,
                             0.0, phase, parking_gear=self.park_hold.parking)

    def _stop_stations(self, lead: _Lead) -> tuple[float, float]:
        lead_target = lead.station_m - self.settings.stop_target_gap_m
        endpoint = self.path.length_m
        use_endpoint = (abs(lead_target - endpoint) <= self._ENDPOINT_MATCH_M
                        and endpoint < lead.station_m)
        clearance = lead.center_gap_m - lead.bumper_gap_m + self._MIN_PARK_CLEARANCE_M
        safe_station = lead.station_m - clearance
        if use_endpoint:
            # 终点误差 0.20 m 内计分，留出闭环提前停稳和定位误差，碰撞净空始终优先。
            body_extent = lead.center_gap_m - lead.bumper_gap_m
            preferred = lead.station_m - body_extent - self.settings.preferred_clearance_m
            station = max(endpoint - self._ENDPOINT_RESERVE_M, min(endpoint, preferred))
            return min(station, safe_station), endpoint
        return min(lead_target, safe_station), lead.station_m - self.settings.stop_center_gap_m

    def _update_stop_target(self, lead: _Lead) -> None:
        self.stop_target_station, self.score_station = self._stop_stations(lead)
        lateral_target = 0.0 if self.score_station == self.path.length_m else lead.lateral_m
        self.lateral_target += 0.25 * (lateral_target - self.lateral_target)

    def _stop_error(self, station: float, lateral: float) -> float | None:
        if self.score_station is None:
            return None
        return math.hypot(station - self.score_station, lateral - self.lateral_target)

    def _approach_speed(self, distance_m: float) -> float:
        decel = self.settings.approach_decel_mps2
        delay = decel * self._BRAKE_RESPONSE_S
        return math.sqrt(delay**2 + 2.0 * decel * max(0.0, distance_m - 0.01)) - delay

    def _emergency_decel(self, lead: _Lead | None, speed: float) -> float | None:
        if lead is None:
            return None
        if lead.bumper_gap_m <= self._MIN_PARK_CLEARANCE_M:
            return 4.5
        closing = speed - lead.forward_speed_mps
        if closing <= 0.2:
            return None
        urgent_distance = 0.15 + self._BRAKE_RESPONSE_S * closing + closing**2 / 9.0
        if lead.bumper_gap_m <= urgent_distance:
            return 4.5
        return None

    def _slew_target(self, target: float, speed: float, step_s: float) -> float:
        previous = speed if self.previous_target_speed is None else self.previous_target_speed
        self.previous_target_speed = max(target, previous - self.settings.approach_decel_mps2 * step_s)
        return self.previous_target_speed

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
