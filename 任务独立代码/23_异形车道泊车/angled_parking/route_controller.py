"""沿平台参考路线泊车：按路线方向行驶，在换向点停车换挡。

平台在泊车题里会下发一条从起点到车位中心的参考路线。它不是普通车道
中心线，而是**包含泊车动作的参考轨迹**：可能是一段正向轨迹，也可能在
中途有一个换向点（车先向前开过车位，再沿路线倒进车位）。上一版解析
规划把这条路线丢掉、改用单段圆弧，结果在「主车 4.81×2.18、车位 2.5 宽、
两侧 4 m 停放车」的紧凑场景里，单弧只有约 5 cm 余量、曲率已到方向盘
上限的 87%，平台实际跟踪误差约 0.3 m，必然擦车。

本模块直接执行平台路线：

1. 计算每个折线段的航向；相邻段航向差超过 100° 的位置记为**换向点**；
2. 第一段按路线方向正向行驶，每经过一个换向点停车、挂挡、反向行驶；
3. 换向点之间用「曲率前馈 + 航向误差 + 横向偏差」跟踪，倒车段方向盘
   符号取反；
4. 到路线终点后停稳、回正、挂 P 挡保持 5 s。

这样路径形状、换向位置、最终朝向都来自平台的参考解，不再由我们猜
单段圆弧；紧凑场景的余量和多段调整由平台路线本身保证。
"""

import logging
import math
from dataclasses import dataclass

from .controller import (
    AngledParkingSettings,
    Control,
    ParkingSafety,
    VehicleState,
)
from .drive import PedalTracker
from .geometry import PolylinePath, point_in_obb
from .slots import OrientedSlot

logger = logging.getLogger(__name__)

#: 相邻折线段航向差超过该值，视为换向点（车停止后换挡）。
CUSP_ANGLE_RAD = math.radians(100.0)


@dataclass(frozen=True)
class RoutePlan:
    path: PolylinePath
    cusp_stations: tuple[float, ...]
    cusp_points: tuple[tuple[float, float], ...]
    final_nose_rad: float
    final_point: tuple[float, float]
    final_gear: str                 # drive / reverse
    max_curvature: float
    notes: tuple[str, ...] = ()


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class RouteParkingController(ParkingSafety):
    """沿平台参考路线行驶，在换向点换挡，终点驻车。"""

    _ACCEL_FILTER_RATE = 0.25

    def __init__(self, route: PolylinePath, slot: OrientedSlot,
                 settings: AngledParkingSettings, objects=(), road_edges=()) -> None:
        if route.length_m < 3.0:
            raise ValueError("平台路线过短，无法作为泊车参考。")
        self.settings = settings
        self.slot = slot
        self._init_safety(objects, road_edges)
        self.center = (slot.slot.x, slot.slot.y)
        self.notes: list[str] = []
        self.route = route
        toward = (slot.slot.x - slot.lane_point[0],
                  slot.slot.y - slot.lane_point[1])
        self.blinker_left = (
            math.cos(slot.lane_heading_rad) * toward[1]
            - math.sin(slot.lane_heading_rad) * toward[0]
        ) > 0.0
        self.plan = self._build_plan()

        self.segment_index = 0
        self.segment_path: PolylinePath | None = None
        self.segment_path_index = -1
        self.gear = "drive"
        self.phase = "route"
        self.tracker = PedalTracker()
        self.steering = 0.0
        self.last_station: float | None = None
        self.last_speed = 0.0
        self.accel_filtered = 0.0
        self.stall_time = 0.0
        self.previous_target: float | None = None
        self.segment_elapsed_s = 0.0
        self.hold_elapsed = 0.0
        self.done = False
        self.timeout = False
        self.state_x = 0.0
        self.state_y = 0.0
        self.state_yaw = 0.0

    # ----------------------------------------------------------- 路线解析
    def _build_plan(self) -> RoutePlan:
        points = list(self.route.points)
        cumulative = [0.0]
        headings: list[float] = []
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            length = math.hypot(x1 - x0, y1 - y0)
            cumulative.append(cumulative[-1] + length)
            headings.append(math.atan2(y1 - y0, x1 - x0))

        cusp_stations: list[float] = []
        cusp_points: list[tuple[float, float]] = []
        for index in range(1, len(headings)):
            delta = abs(math.remainder(
                headings[index] - headings[index - 1], math.tau
            ))
            if delta > CUSP_ANGLE_RAD:
                cusp_stations.append(cumulative[index])
                cusp_points.append(points[index])

        # 分段圆滑处理，保留实际的换向点。尤其不能把换向点当成普通拐角截掉。
        limits = (0.0, *cusp_stations, self.route.length_m)
        sections = [
            self.route.slice_stations_raw(start, end).fillet_corners(
                1.20 * self.settings.radius_min_m, min_turn_rad=math.radians(15.0),
            )
            for start, end in zip(limits, limits[1:])
        ]
        points = list(sections[0].points)
        cusp_stations, length = [], sections[0].length_m
        for section in sections[1:]:
            cusp_stations.append(length)
            points.extend(section.points[1:])
            length += section.length_m
        self.route = PolylinePath(points, self.route.name)

        final_heading = sections[-1].point_at(sections[-1].length_m)[2]
        final_gear = "drive" if len(cusp_stations) % 2 == 0 else "reverse"
        final_nose = final_heading if final_gear == "drive" else math.remainder(final_heading + math.pi, math.tau)
        final_point = points[-1]
        max_curvature = 0.0
        for section in sections:
            steps = max(1, math.ceil(section.length_m / 0.20))
            for i in range(steps):
                station = i * section.length_m / steps
                ahead = min(station + 0.6, section.length_m)
                turn = math.remainder(section.point_at(ahead)[2] - section.point_at(station)[2], math.tau)
                max_curvature = max(max_curvature, abs(turn) / max(0.35, ahead - station))

        delta_final = abs(math.remainder(
            final_nose - self.slot.axis_heading_rad, math.tau
        ))
        # 车头与车位长轴同向或反向都算对齐，取到「长轴直线」的夹角。
        delta_final = min(delta_final, abs(math.pi - delta_final))
        if delta_final > math.radians(self.settings.align_heading_tol_deg):
            raise ValueError(
                f"路线终点车头 {math.degrees(final_nose):.1f}° 与车位长轴 "
                f"{math.degrees(self.slot.axis_heading_rad):.1f}° 相差 "
                f"{math.degrees(delta_final):.1f}°，不是泊车轨迹"
            )
        if not self._pose_inside(*final_point, final_nose, self.settings.ego_length_m,
                                 self.settings.ego_width_m):
            raise ValueError("参考路线终点车身未完全入位")
        if self._route_collides(cusp_stations):
            raise ValueError("平台参考路线与障碍或道路边线重叠")
        end_distance = math.hypot(final_point[0] - self.center[0],
                                  final_point[1] - self.center[1])
        if end_distance > 1.0:
            self.notes.append(
                f"路线终点距车位中心 {end_distance:.2f} m，终点按路线执行"
            )
        if cusp_stations:
            self.notes.append(
                "路线含换向点：" + "、".join(
                    f"({p[0]:.2f}, {p[1]:.2f})" for p in cusp_points
                )
            )
        else:
            self.notes.append("路线为正向轨迹，无换向点")
        limit = math.tan(
            self.settings.max_steering
            * self.settings.wheel_angle_per_steer_rad
        ) / self.settings.wheelbase_m
        if max_curvature > 1.25 * limit:
            raise ValueError(
                f"路线最大曲率 {max_curvature:.3f} 1/m 超过车辆上限 "
                f"{limit:.3f} 1/m"
            )
        return RoutePlan(
            path=self.route, cusp_stations=tuple(cusp_stations),
            cusp_points=tuple(cusp_points), final_nose_rad=final_nose,
            final_point=final_point, final_gear=final_gear,
            max_curvature=max_curvature, notes=tuple(self.notes),
        )

    def _route_collides(self, cusp_stations) -> bool:
        """按每段的正/倒车方向扫掠主车 OBB，路线必须自身无碰撞。"""
        bounds = [0.0, *cusp_stations, self.route.length_m]
        return any(self._path_collides(self.route.slice_stations_raw(start, end), i % 2 == 1)
                   for i, (start, end) in enumerate(zip(bounds, bounds[1:])) if end - start >= 0.5)

    def plan_summary(self) -> str:
        plan = self.plan
        cusp_text = "无换向点（正向轨迹）" if not plan.cusp_stations else (
            f"{len(plan.cusp_stations)} 个换向点：" + "、".join(
                f"({p[0]:.2f}, {p[1]:.2f})" for p in plan.cusp_points
            )
        )
        return (
            f"沿平台参考路线（{self.route.name}）泊车：路线长度 "
            f"{self.route.length_m:.2f} m，{cusp_text}；终点 "
            f"({plan.final_point[0]:.2f}, {plan.final_point[1]:.2f})，"
            f"终态{'倒车' if plan.final_gear == 'reverse' else '前进'}，"
            f"车头 {math.degrees(plan.final_nose_rad):.1f}°，"
            f"最大曲率 {plan.max_curvature:.3f} 1/m；"
            f"车位中心 ({self.center[0]:.2f}, {self.center[1]:.2f})；"
            + "；".join(plan.notes)
        )

    # ------------------------------------------------------------------ 主循环
    def _update(self, state: VehicleState, elapsed_s: float, step_s: float) -> Control:
        self.state_x, self.state_y, self.state_yaw = (
            state.x, state.y, state.yaw_rad
        )
        speed = abs(state.speed_mps)
        raw_accel = (speed - self.last_speed) / step_s
        self.accel_filtered += self._ACCEL_FILTER_RATE * (
            raw_accel - self.accel_filtered
        )
        self.last_speed = speed
        self.stall_time = self.stall_time + step_s if speed < 0.10 else 0.0
        self.segment_elapsed_s += step_s

        if self.phase == "prep":
            return self._prep_update(state, speed, step_s)
        if self.phase == "straighten":
            return self._straighten_update(state, speed, step_s)
        if self.phase == "hold":
            return self._park_output(state, self.plan.final_nose_rad, step_s)
        return self._route_update(state, speed, step_s)

    # ------------------------------------------------------------ 路线行驶
    def _segment_bounds(self) -> tuple[float, float, bool, bool]:
        start = 0.0 if self.segment_index == 0 \
            else self.plan.cusp_stations[self.segment_index - 1]
        if self.segment_index < len(self.plan.cusp_stations):
            end = self.plan.cusp_stations[self.segment_index]
            is_cusp = True
        else:
            end = self.route.length_m
            is_cusp = False
        reverse = self.segment_index % 2 == 1
        return start, end, is_cusp, reverse

    def _route_update(self, state: VehicleState, speed: float,
                      step_s: float) -> Control:
        start, end, is_cusp, reverse = self._segment_bounds()
        if self.segment_path is None                 or self.segment_path_index != self.segment_index:
            self.segment_path = self.route.slice_stations_raw(start, end)
            self.segment_path_index = self.segment_index
            self.last_station = None
        projection = self.segment_path.project(
            state.x, state.y, self.last_station
        )
        self.last_station = projection.station_m
        remaining = self.segment_path.length_m - projection.station_m
        if is_cusp and remaining <= 0.30 and speed <= 0.12:
            return self._start_prep(speed, step_s)
        if not is_cusp and ((remaining <= 0.35 and self._pose_acceptable(state, self.plan.final_nose_rad))
                            or (remaining <= 0.12 and speed <= 0.15)):
            return self._start_straighten(state, speed, step_s)
        if self.segment_elapsed_s >= 45.0:
            self.notes.append("路线段行驶超时，按当前位姿停稳")
            return self._start_straighten(state, speed, step_s)

        cap = self.settings.park_speed_mps if reverse \
            else self.settings.cruise_speed_mps
        if not reverse:
            # 最后一段正向入位也要在车位附近减速。
            if not is_cusp and remaining <= 10.0:
                cap = min(cap, self.settings.park_speed_mps)
        target = min(
            cap,
            self._speed_envelope(
                remaining,
                self.settings.approach_decel_mps2,
                self.settings.approach_margin_m,
                cap,
            ),
        )
        # 参考路线上的弯道按横向加速度限速，避免 15 km/h 直接切弯。
        _, _, tangent_now = self.segment_path.point_at(projection.station_m)
        probe = min(self.segment_path.length_m, projection.station_m + 0.8)
        _, _, tangent_ahead = self.segment_path.point_at(probe)
        curvature_now = abs(math.remainder(
            tangent_ahead - tangent_now, math.tau
        )) / max(probe - projection.station_m, 0.2)
        if curvature_now > 0.02:
            target = min(target, max(
                0.40, math.sqrt(1.2 / curvature_now)
            ))
        target = self._slew_target(target, step_s)
        steering = self._path_steering(
            state, self.segment_path, projection.station_m, step_s,
            reverse=reverse, lateral_m=projection.lateral_m,
        )
        throttle, brake = self.tracker.update(target, speed, step_s)
        self.gear = "reverse" if reverse else "drive"
        phase = "沿参考路线倒车" if reverse else "沿参考路线行驶"
        return self._output(
            throttle, brake, steering, self.gear, "route", phase,
            remaining, target,
        )

    def _start_prep(self, speed: float, step_s: float) -> Control:
        self.phase = "prep"
        return self._output(0.0, self._stop_brake(speed, step_s), self.steering,
                            self.gear, "prep", "换向点停车", 0.0, 0.0)

    def _prep_update(self, state: VehicleState, speed: float, step_s: float) -> Control:
        if self.quiet_time < 0.10:
            return self._start_prep(speed, step_s)
        station = self.plan.cusp_stations[self.segment_index]
        x, y = self.plan.cusp_points[self.segment_index]
        _, _, heading = self.route.point_at(min(self.route.length_m, station + 0.15))
        reverse = self.segment_index % 2 == 0
        nose = heading + (math.pi if reverse else 0.0)
        lateral = (state.y - y) * math.cos(heading) - (state.x - x) * math.sin(heading)
        if (math.dist((state.x, state.y), (x, y)) > 0.55 or abs(lateral) > 0.22
                or abs(math.remainder(state.yaw_rad - nose, math.tau)) > 0.20):
            self.fault = "换向点横向位置或航向超差，无法安全接入下一段"
            return self._output(0.0, 0.0, 0.0, "parking", "hold", self.fault, 0.0, 0.0)
        self.segment_index += 1
        self.phase = "route"
        self.segment_path = None
        self.last_station = None
        self.previous_target = None
        self.segment_elapsed_s = 0.0
        self.gear = "reverse" if self.segment_index % 2 == 1 else "drive"
        return self._output(0.0, 0.0, self.steering, self.gear, "route",
                            "换向点换挡", 0.0, 0.0)

    def _start_straighten(self, state: VehicleState, speed: float,
                          step_s: float) -> Control:
        self.phase = "straighten"
        return self._straighten_update(state, speed, step_s)

    def _straighten_update(self, state: VehicleState, speed: float,
                           step_s: float) -> Control:
        steering = self._apply_steering(0.0, step_s)
        if abs(steering) <= 0.03 and self.quiet_time >= 0.10:
            self.phase = "hold"
            return self._park_output(state, self.plan.final_nose_rad, step_s)
        return self._output(0.0, self._stop_brake(speed, step_s), steering,
                            self.gear_echo, "straighten", "停稳回正", 0.0, 0.0)

    def _pose_inside(self, x: float, y: float, yaw: float,
                     length: float, width: float) -> bool:
        cosine, sine = math.cos(yaw), math.sin(yaw)
        half = (0.5 * self.slot.long_m, 0.5 * self.slot.short_m)
        axis = (self.slot.axis, self.slot.cross)
        for dx, dy in ((length / 2, width / 2), (length / 2, -width / 2),
                       (-length / 2, -width / 2), (-length / 2, width / 2)):
            px = x + cosine * dx - sine * dy
            py = y + sine * dx + cosine * dy
            if not point_in_obb(
                px, py, self.center[0], self.center[1], axis, half, 0.0
            ):
                return False
        return True

    def _path_steering(self, state: VehicleState, path: PolylinePath,
                       station: float, step_s: float, reverse: bool,
                       lateral_m: float = 0.0) -> float:
        _, _, tangent = path.point_at(station)
        probe = min(path.length_m, station + 0.8)
        _, _, tangent_ahead = path.point_at(probe)
        curvature = math.remainder(tangent_ahead - tangent, math.tau) \
            / max(probe - station, 0.2)
        wheel_angle = math.atan(self.settings.wheelbase_m * curvature)
        travel_heading = state.yaw_rad + (math.pi if reverse else 0.0)
        heading_error = math.remainder(tangent - travel_heading, math.tau)
        sign = 1.0 if reverse else -1.0
        target = sign * wheel_angle \
            / self.settings.wheel_angle_per_steer_rad \
            + sign * self.settings.path_heading_gain * heading_error
        if reverse:
            target -= self.settings.path_lateral_gain * lateral_m
        else:
            target += self.settings.path_lateral_gain * lateral_m
        if self.stall_time >= 1.5:
            target *= 0.6
        return self._apply_steering(target, step_s)

    def _apply_steering(self, target: float, step_s: float) -> float:
        target = _clamp(target, -self.settings.max_steering,
                        self.settings.max_steering)
        max_change = self.settings.steering_slew_per_s * step_s
        self.steering += _clamp(target - self.steering, -max_change, max_change)
        return self.steering

    def _speed_envelope(self, remaining: float, decel: float,
                        margin: float, cap: float) -> float:
        usable = remaining - margin
        if usable <= 0.0:
            return 0.0
        return min(cap, math.sqrt(2.0 * decel * usable))

    def _slew_target(self, target: float, step_s: float) -> float:
        if self.previous_target is None:
            self.previous_target = target
            return target
        max_drop = self.settings.target_drop_rate_mps2 * step_s
        max_rise = self.settings.target_rise_rate_mps2 * step_s
        target = _clamp(target, self.previous_target - max_drop,
                        self.previous_target + max_rise)
        self.previous_target = target
        return target

    def _output(self, throttle: float, brake: float, steering: float,
                gear: str, stage: str, phase: str, remaining: float,
                target: float) -> Control:
        slot_distance = math.hypot(
            self.state_x - self.center[0], self.state_y - self.center[1]
        )
        heading_error = math.degrees(math.remainder(
            self.plan.final_nose_rad - self.state_yaw, math.tau
        ))
        blink = stage in ("route", "prep")
        return Control(
            throttle=throttle, brake=brake, steering=steering,
            gear=gear, stage=stage, phase=phase,
            remaining_m=remaining, target_speed_mps=target,
            slot_distance_m=slot_distance,
            slot_heading_error_deg=heading_error,
            hold_elapsed_s=self.hold_elapsed,
            done=self.done, timeout=self.timeout,
            slot_id=self.slot.slot.id,
            left_blinker=blink and self.blinker_left,
            right_blinker=blink and not self.blinker_left,
        )
