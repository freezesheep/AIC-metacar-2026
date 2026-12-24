"""平行车道泊车（附件一 2.22）的路径规划与跟踪控制。

车辆沿车道驶过目标空车位，在车位前方的车道停位点停稳，然后倒车沿
S 形路径进入平行车位。紧凑车位允许在车位中心后方停稳后前进补正，
停车时车身四角都要在车位内。

几何关系（车道坐标系：u=车道方向，n=车道指向车位一侧）：
    车位中心 C，车道中心线到车位的横向距离 h。
    选圆弧半径 R，两个圆弧转角 θ 满足 h = 2R(1 − cosθ)。
    车位中心沿 u 前移 Δ = 2R·sinθ 即为倒车起点（再留一段直线余量）。
    倒车时先向车位一侧转 θ，再反向转 θ 回正，最后直线走到 C。
"""

import logging
import math
from dataclasses import dataclass, replace

from .drive import ParallelApproachTracker, PedalTracker
from . import planner
from ..slope_parking import planner as reverse_planner
from .geometry import PolylinePath, obb_overlap
from .slots import OrientedSlot


@dataclass(frozen=True)
class ParallelParkingSettings:
    """平行泊车的可调参数，入口通过构造该对象修改。"""

    cruise_speed_kmh: float = 15.0            # 车道巡航速度
    park_speed_kmh: float = 2.5               # 倒车入库最高车速
    lane_width_m: float = 3.5                 # 车道宽度（几何兜底）
    slot_long_m: float = 6.5                  # 车位长边（平行于车道）默认值
    slot_short_m: float = 2.6                 # 车位短边（垂直车道）默认值
    arc_radius_m: float = 4.5                 # 倒车圆弧半径
    arc_radius_candidates: tuple = (5.0, 5.5, 6.0, 4.0, 3.5)
    min_turn_deg: float = 18.0                # 两次圆弧转角下限
    max_turn_deg: float = 65.0                # 两次圆弧转角上限
    straight_tail_m: float = 0.30             # 圆弧后的直线对正段
    lateral_margin_m: float = 0.15            # S 形路径向车道一侧让出的余量
    longitudinal_margin_m: float = 0.50       # S 形终点向车位后方的让量
    staging_overshoot_m: float = 0.40         # 停位点沿车道多停的距离
    stage_distance_m: float = 7.50            # 停位点距车位中心的车道距离
    maneuver_lead_m: float = 1.50             # 倒车先沿车道直退的距离
    maneuver_end_back_m: float = 0.45         # S 形终点在车位中心后方（沿车道）的距离
    maneuver_end_side_m: float = 0.00         # S 形终点向车道一侧的让量
    creep_speed_mps: float = 0.28             # 末段前进/倒车对正速度
    creep_gain: float = 3.5                   # 末段航向修正增益
    creep_timeout_s: float = 10.0
    pull_up_timeout_s: float = 55.0          # 含换挡和按踏板回显逐级克服静摩擦的时间
    approach_decel_mps2: float = 0.8
    approach_margin_m: float = 0.12
    hold_enter_speed_mps: float = 0.15
    maneuver_decel_mps2: float = 0.9
    maneuver_margin_m: float = 0.06
    maneuver_finish_m: float = 0.10
    maneuver_timeout_s: float = 30.0          # 倒车段最长时间，超时转末段对正
    max_short_m: float = 0.30                 # 倒车起点允许偏差
    lookahead_min_m: float = 2.0
    lookahead_speed_gain_s: float = 0.5
    lookahead_max_m: float = 4.0
    wheelbase_m: float = 2.7
    wheel_angle_per_steer_rad: float = 0.70
    max_steering: float = 0.95
    steering_slew_per_s: float = 2.5
    path_heading_gain: float = 2.0            # 路径切向航向误差增益
    dock_enter_m: float = 1.2                 # 距车位该距离内切到精修
    dock_speed_mps: float = 0.35
    dock_target_bias_m: float = 0.25          # 精修目标沿车位方向的前移量
    dock_end_tol_m: float = 0.03
    dock_timeout_s: float = 15.0
    dock_align_gain: float = 6.0
    dock_align_speed_mps: float = 0.20
    dock_align_max_m: float = 0.50            # 摆正阶段允许沿车位方向多走的距离
    blind_distance_m: float = 30.0            # 接近车位前多少米打开转向灯
    target_drop_rate_mps2: float = 1.2
    target_rise_rate_mps2: float = 1.0
    straighten_time_s: float = 1.5
    hold_time_s: float = 5.0
    hold_brake: float = 1.0
    quiet_speed_mps: float = 0.05
    quiet_accel_mps2: float = 0.30
    min_lateral_m: float = 1.2
    max_lateral_m: float = 6.0
    launch_accel_governor_mps2: float = 4.0    # 起步加速度限幅阈值（超过则加制动）
    ego_length_m: float = 4.6
    ego_width_m: float = 1.8
    collision_buffer_m: float = 0.05          # 规划碰撞检查的额外安全余量

    def __post_init__(self) -> None:
        if not (math.isfinite(self.cruise_speed_kmh) and self.cruise_speed_kmh > 0.0):
            raise ValueError("巡航速度应为正的有限数值。")
        if not 0.0 < self.park_speed_kmh < self.cruise_speed_kmh:
            raise ValueError("倒车速度应大于 0 且低于巡航速度。")
        if not 3.0 <= self.slot_long_m <= 12.0:
            raise ValueError("默认车位长边应在 3~12 m 内。")
        if not 2.0 <= self.slot_short_m <= 5.0:
            raise ValueError("默认车位短边应在 2~5 m 内。")
        if not 3.0 <= self.arc_radius_m <= 12.0:
            raise ValueError("倒车圆弧半径应在 3~12 m 内。")
        if not 0.0 < self.min_turn_deg < self.max_turn_deg < 80.0:
            raise ValueError("圆弧转角范围无效。")
        if not 0.0 <= self.straight_tail_m <= 1.0:
            raise ValueError("直线对正段应在 0~1 m 内。")
        if not 0.0 <= self.staging_overshoot_m <= 1.0:
            raise ValueError("停位点余量应在 0~1 m 内。")
        if not 0.05 <= self.max_short_m <= 1.0:
            raise ValueError("倒车起点允许偏差应在 0.05~1 m 内。")
        if not math.isfinite(self.pull_up_timeout_s) or self.pull_up_timeout_s <= 0.0:
            raise ValueError("前进对正超时应为正的有限数值。")
        if not 0.5 < self.lookahead_min_m < self.lookahead_max_m:
            raise ValueError("前视距离范围无效。")
        if not 0.0 < self.wheelbase_m <= 6.0:
            raise ValueError("轴距应在 (0, 6] m 内。")
        if not 0.0 < self.wheel_angle_per_steer_rad <= 1.2:
            raise ValueError("方向盘到前轮转角比例无效。")
        if not 0.0 < self.max_steering <= 1.0:
            raise ValueError("方向盘上限无效。")
        if not 0.0 < self.path_heading_gain <= 5.0:
            raise ValueError("路径航向增益应在 (0, 5] 内。")
        if not 0.3 <= self.dock_enter_m <= 3.0:
            raise ValueError("精修切换距离应在 0.3~3 m 内。")
        if not 0.1 <= self.dock_speed_mps <= 1.0:
            raise ValueError("精修速度应在 0.1~1 m/s 内。")
        if not 0.02 <= self.dock_end_tol_m <= 0.15:
            raise ValueError("精修末端容差应在 0.02~0.15 m 内。")
        if not 1.0 <= self.dock_align_gain <= 8.0:
            raise ValueError("精修摆正增益应在 1~8 内。")
        if not 0.1 <= self.dock_align_speed_mps <= 0.4:
            raise ValueError("精修摆正速度应在 0.1~0.4 m/s 内。")
        if self.hold_time_s < 5.0:
            raise ValueError("驻车保持时间不得少于 5 s。")
        if not 0.5 <= self.min_lateral_m < self.max_lateral_m <= 8.0:
            raise ValueError("车位横向距离范围无效。")

    @property
    def cruise_speed_mps(self) -> float:
        return self.cruise_speed_kmh / 3.6

    @property
    def park_speed_mps(self) -> float:
        return self.park_speed_kmh / 3.6


@dataclass(frozen=True)
class VehicleState:
    x: float
    y: float
    yaw_rad: float
    speed_mps: float
    length_m: float = 4.6
    width_m: float = 1.8


@dataclass(frozen=True)
class Control:
    throttle: float
    brake: float
    steering: float
    gear: str                     # drive / reverse / parking
    stage: str
    phase: str
    remaining_m: float
    target_speed_mps: float
    slot_distance_m: float
    slot_heading_error_deg: float
    hold_elapsed_s: float
    done: bool = False
    slot_id: int | None = None
    left_blinker: bool = False
    right_blinker: bool = False


@dataclass(frozen=True)
class ParallelPlan:
    """事先规划好的平行泊车几何。"""

    radius_m: float
    turn_deg: float
    shift_m: float                 # 两段圆弧的横向位移 = h
    start_point: tuple[float, float]
    stage_point: tuple[float, float]
    final_nose_rad: float
    notes: tuple[str, ...] = ()


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class ParallelParkingController:
    """平行泊车状态机：approach → prep → maneuver → dock → straighten → hold。"""

    _ACCEL_FILTER_RATE = 0.25
    _REVERSE_WHEEL_ANGLE_RAD = 0.67
    _REVERSE_PLAN_STEERING_RATIO = 0.94
    _REVERSE_PLAN_CLEARANCE_M = 0.08
    _COMPACT_REVERSE_CLEARANCE_M = 0.065

    def __init__(self, path: PolylinePath, slot: OrientedSlot,
                 settings: ParallelParkingSettings,
                 objects=(), *, road_edges=(), check_swept_path=False, search_only=False) -> None:
        self.settings = settings
        self.slot = slot
        self.objects = tuple(objects or ())
        self.road_edges = tuple(road_edges)
        self.check_swept_path = check_swept_path
        self.reverse_cost = math.inf
        self.using_curb_reverse = False
        self.pull_up = False
        self.reverse_track = None
        self.reverse_clearance_m = self._REVERSE_PLAN_CLEARANCE_M
        # 场景 2 的实跑位姿用横向位移与航向增量复算，定位点在后轴前约 1.5 m。
        self.reverse_car = reverse_planner.Car(
            settings.ego_length_m, settings.ego_width_m, settings.wheelbase_m,
            min(settings.wheel_angle_per_steer_rad, self._REVERSE_WHEEL_ANGLE_RAD)
            * settings.max_steering, 1.50,
        ) if check_swept_path else None
        self.notes: list[str] = []
        self.center = (slot.slot.x, slot.slot.y)
        self.h = slot.lateral_m
        self.inward = slot.inward
        self.along = slot.along
        self.ux, self.uy = slot.along
        self.nx, self.ny = slot.inward
        if not (settings.min_lateral_m <= self.h <= settings.max_lateral_m):
            raise ValueError(
                f"车位中心到车道的距离 {self.h:.2f} m 超出平行泊车范围。"
            )
        self.blinker_left = (self.ux * self.ny - self.uy * self.nx) > 0.0
        self.lane_heading = slot.along_heading_rad
        self.final_nose_rad = math.atan2(self.uy, self.ux)

        (radius, turn_rad, shift,
         lat_margin, lon_margin) = self._choose_geometry(objects)
        self.radius = radius
        self.turn_rad = turn_rad
        self.shift = shift
        self.lat_margin = lat_margin
        self.lon_margin = lon_margin
        start, stage = self._plan_points(
            radius, turn_rad, settings, lat_margin, lon_margin
        )
        self.plan = ParallelPlan(
            radius_m=radius, turn_deg=math.degrees(turn_rad),
            shift_m=shift, start_point=start, stage_point=stage,
            final_nose_rad=self.final_nose_rad,
            notes=tuple(self.notes),
        )
        self.stage_point = stage
        # 摆车距离沿进场线计量。带摆头的方案用进场线在停车点的切向作为倒车起始航向。
        slot_projection = path.project(self.center[0], self.center[1])
        self.stage_station_m = slot_projection.station_m \
            + settings.stage_distance_m
        if self.stage_station_m > path.length_m:
            path = path.extend_straight(
                self.stage_station_m - path.length_m + 2.0
            )
            self.notes.append("平台路线长度不足，已沿末端切向延伸")
        self.path = path
        self.stage_station_m = _clamp(
            self.stage_station_m, 0.0, path.length_m
        )
        self.stage_point = path.point_at(self.stage_station_m)[:2]
        if check_swept_path:
            if slot.occupied:
                raise ValueError("目标车位已占用")
            if self._path_collides_between(path, objects, 0.0, self.stage_station_m, reverse=False):
                raise ValueError("前进摆车时车身接触边沿或障碍")
            self.lane_heading = path.point_at(self.stage_station_m)[2]
            stage = reverse_planner.Pose(*self.stage_point, self.lane_heading)
            self.reverse_track = self._checked_reverse_track(stage, search_only=search_only)
            self.notes = [note for note in self.notes if "未找到无碰撞规划" not in note]
            self.notes.append("后轴倒车轨迹已通过车身扫掠检查")
        else:
            (self.maneuver_lead, self.maneuver_lon,
             self.maneuver_lat) = self._choose_maneuver(objects)

        self.phase = "approach"
        self.tracker = PedalTracker()
        self.approach_tracker = ParallelApproachTracker()
        self.steering = 0.0
        self.last_station: float | None = None
        self.last_speed = 0.0
        self.state_x = 0.0
        self.state_y = 0.0
        self.state_yaw = 0.0
        self.accel_filtered = 0.0
        self.stall_time = 0.0
        self.previous_target: float | None = None
        self.maneuver_path: PolylinePath | None = None
        self.maneuver_spec: tuple[float, float, float] | None = None
        self.maneuver_started_s: float | None = None
        self.maneuver_progress = (0.0, 0.0)
        self.align_elapsed_s = 0.0
        self.align_gear = "drive"
        self.align_changed_direction = False
        self.gear_echo = None
        self.throttle_echo = self.brake_echo = None
        self.shift_origin = None
        self.shift_still_s = self.shift_confirm_s = 0.0
        self.shift_requested = None
        self.last_park_position = None
        self.prep_elapsed_s = 0.0
        self.end_zone_elapsed_s = 0.0
        self.dock_path: PolylinePath | None = None
        self.dock_last_station: float | None = None
        self.dock_elapsed_s = 0.0
        self.dock_gear = "reverse"
        self.straighten_gear = "reverse"
        self.hold_elapsed = 0.0
        self.done = False

    # -------------------------------------------------------------- 几何规划
    def _choose_geometry(self, objects
                         ) -> tuple[float, float, float, float, float]:
        """选一个不与两侧车辆碰撞的圆弧半径、转角和纵横向余量。"""
        settings = self.settings
        min_turn = math.radians(settings.min_turn_deg)
        max_turn = math.radians(settings.max_turn_deg)
        effective_h = self.h
        candidates = [settings.arc_radius_m]
        for radius in settings.arc_radius_candidates:
            if radius not in candidates:
                candidates.append(radius)
        lat_candidates = [settings.lateral_margin_m, 0.25, 0.35]
        lat_candidates = list(dict.fromkeys(round(v, 2) for v in lat_candidates))
        max_lon = max(
            0.0, 0.5 * self.slot.long_m
            - 0.5 * settings.ego_length_m - 0.05
        )
        lon_candidates = [settings.longitudinal_margin_m, 0.35, 0.2, 0.0]
        lon_candidates = [
            v for v in dict.fromkeys(round(v, 2) for v in lon_candidates)
            if v <= max_lon + 1e-6
        ]
        last_reason = ""
        for radius in candidates:
            if effective_h > 2.0 * radius * (1.0 - math.cos(max_turn)):
                continue
            cos_turn = 1.0 - effective_h / (2.0 * radius)
            if not -1.0 <= cos_turn <= 1.0:
                continue
            turn = math.acos(_clamp(cos_turn, -1.0, 1.0))
            if not min_turn <= turn <= max_turn:
                last_reason = f"R={radius:.1f} 时转角 {math.degrees(turn):.1f} 超范围"
                continue
            for lat in lat_candidates:
                for lon in lon_candidates:
                    if self._path_collides(
                            radius, turn, objects, lat, lon):
                        last_reason = (
                            f"R={radius:.1f} 横向余量 {lat:.2f} / "
                            f"纵向余量 {lon:.2f} 与停放车辆重叠"
                        )
                        continue
                    return radius, turn, effective_h, lat, lon
        radius = settings.arc_radius_m
        turn = _clamp(
            math.acos(_clamp(1.0 - effective_h / (2.0 * radius), -1.0, 1.0)),
            min_turn, max_turn,
        )
        fallback_lon = min(settings.longitudinal_margin_m, max_lon)
        self.notes.append(
            f"未找到无碰撞规划（{last_reason}），按 R={radius:.1f}、"
            f"横向 {settings.lateral_margin_m:.2f}、"
            f"纵向 {fallback_lon:.2f} 规划"
        )
        return (radius, turn, effective_h,
                settings.lateral_margin_m, fallback_lon)

    def _plan_points(self, radius: float, turn: float,
                     settings: ParallelParkingSettings,
                     lat_margin: float | None = None,
                     lon_margin: float | None = None
                     ) -> tuple[tuple[float, float], tuple[float, float]]:
        """返回 (圆弧起点, 车道停位点)。"""
        if lat_margin is None:
            lat_margin = getattr(self, "lat_margin",
                                 settings.lateral_margin_m)
        if lon_margin is None:
            lon_margin = getattr(self, "lon_margin",
                                 settings.longitudinal_margin_m)
        cx, cy = self.center
        delta_s = 2.0 * radius * math.sin(turn)
        shift = self.h + lat_margin
        # 圆弧终点在车位中心前方 straight_tail（沿车道方向），再由短
        # 直线倒回车位中心；S 形整体向车道一侧让出 lateral_margin，
        # 避免擦到相邻停放车辆，最后一段由精修回到车位中心。
        start = (cx + self.ux * (delta_s + settings.straight_tail_m
                                 - lon_margin)
                 - self.nx * shift,
                 cy + self.uy * (delta_s + settings.straight_tail_m
                                 - lon_margin)
                 - self.ny * shift)
        stage = (start[0] + self.ux * settings.staging_overshoot_m,
                 start[1] + self.uy * settings.staging_overshoot_m)
        return start, stage

    def _maneuver_points(self, radius: float, turn: float,
                         settings: ParallelParkingSettings,
                         lat_margin: float | None = None,
                         lon_margin: float | None = None
                         ) -> list[tuple[float, float]]:
        """生成连续曲率的三次贝塞尔倒车路径。

        两段圆弧在衔接处曲率从 +1/R 突变到 −1/R，平台方向盘有滞后时
        会在衔接点反复打满。这里用一条两端切向都等于倒车行进方向
        ``−u`` 的三次贝塞尔代替：曲率连续、峰值更低，路径同样从车道
        侧平滑过渡到车位中心附近。
        """
        start, _ = self._plan_points(
            radius, turn, settings, lat_margin, lon_margin
        )
        if lat_margin is None:
            lat_margin = getattr(self, "lat_margin",
                                 settings.lateral_margin_m)
        if lon_margin is None:
            lon_margin = getattr(self, "lon_margin",
                                 settings.longitudinal_margin_m)
        cx, cy = self.center
        # 贝塞尔终点：车位中心沿车道/车位法向各留一点余量，随后由精修回到 C
        end = (cx - self.ux * lon_margin - self.nx * lat_margin,
               cy - self.uy * lon_margin - self.ny * lat_margin)
        distance = math.hypot(end[0] - start[0], end[1] - start[1])
        control = 0.5 * distance
        p0 = start
        p1 = (p0[0] - self.ux * control, p0[1] - self.uy * control)
        p3 = end
        p2 = (p3[0] + self.ux * control, p3[1] + self.uy * control)
        steps = max(24, int(math.ceil(distance / 0.15)))
        points: list[tuple[float, float]] = []
        for index in range(steps + 1):
            t = index / steps
            s = 1.0 - t
            points.append((
                s ** 3 * p0[0] + 3 * s * s * t * p1[0]
                + 3 * s * t * t * p2[0] + t ** 3 * p3[0],
                s ** 3 * p0[1] + 3 * s * s * t * p1[1]
                + 3 * s * t * t * p2[1] + t ** 3 * p3[1],
            ))
        return points

    def _maneuver_end_point(self, lon: float | None = None,
                            lat: float | None = None
                            ) -> tuple[float, float]:
        """S 形终点：车位中心沿车道后移 lon、向车道一侧让 lat。"""
        if lon is None:
            lon = self.settings.maneuver_end_back_m
        if lat is None:
            lat = self.settings.maneuver_end_side_m
        cx, cy = self.center
        return (cx - self.ux * lon - self.nx * lat,
                cy - self.uy * lon - self.ny * lat)

    def _composite_points(self, p0: tuple[float, float],
                          lead: float, lon: float, lat: float,
                          arc_steps: int = 40
                          ) -> list[tuple[float, float]] | None:
        """倒车路径：先沿车道直退 lead，再用两段相切圆弧做 S 形到终点。

        直退段把车带到更靠近车位的位置再开始转向，可显著减小车头
        扫过相邻停放车辆的角度；两段圆弧的半径与转角由剩余纵向/横向
        距离解析求出。返回 None 表示几何不可行（半径过小或转向超限）。
        """
        settings = self.settings
        end = self._maneuver_end_point(lon, lat)
        sx, sy = -self.ux, -self.uy            # 倒车行进方向
        qx, qy = self.nx, self.ny              # 车位一侧（横向）
        if lead < 0.0:
            return None
        points: list[tuple[float, float]] = [p0]
        lead_x = p0[0] + sx * lead
        lead_y = p0[1] + sy * lead
        lead_steps = max(1, int(round(lead / 0.2))) if lead > 0.0 else 0
        for index in range(1, lead_steps + 1):
            ratio = index / lead_steps
            points.append((p0[0] + sx * lead * ratio,
                           p0[1] + sy * lead * ratio))
        dx = end[0] - lead_x
        dy = end[1] - lead_y
        along = dx * sx + dy * sy
        lateral = dx * qx + dy * qy
        if along <= 0.4 or abs(lateral) <= 0.05:
            return None
        radius = (along * along + lateral * lateral) / (4.0 * lateral)
        if radius < 3.45:
            return None
        angle = 2.0 * math.atan(lateral / along)
        steer = math.atan(settings.wheelbase_m / radius) \
            / settings.wheel_angle_per_steer_rad
        if steer > settings.max_steering:
            return None
        turn = 1.0 if (sx * qy - sy * qx) > 0.0 else -1.0
        center1 = (lead_x + qx * radius, lead_y + qy * radius)
        start_angle = math.atan2(lead_y - center1[1],
                                 lead_x - center1[0])
        first: list[tuple[float, float]] = []
        for index in range(1, arc_steps + 1):
            a = start_angle + turn * angle * index / arc_steps
            first.append((center1[0] + radius * math.cos(a),
                          center1[1] + radius * math.sin(a)))
        points.extend(first)
        pivot = first[-1]
        center2 = (2.0 * pivot[0] - center1[0],
                   2.0 * pivot[1] - center1[1])
        middle_angle = math.atan2(pivot[1] - center2[1],
                                  pivot[0] - center2[0])
        for index in range(1, arc_steps + 1):
            a = middle_angle - turn * angle * index / arc_steps
            points.append((center2[0] + radius * math.cos(a),
                           center2[1] + radius * math.sin(a)))
        # 数值上终点应落在 end；偏差过大说明几何构造有误。
        if math.hypot(points[-1][0] - end[0],
                      points[-1][1] - end[1]) > 0.10:
            return None
        return points

    def _points_collide(self, points, objects) -> bool:
        path = PolylinePath(points)
        return self._path_collides_between(path, objects, 0.0, path.length_m, reverse=True)

    def _path_collides_between(self, path, objects, start, end, *, reverse):
        settings = self.settings
        buffer = settings.collision_buffer_m
        obstacles = (*tuple(objects or ()), *self.road_edges)
        samples = max(1, math.ceil((end - start) / 0.15))
        for i in range(samples + 1):
            station = start + i * (end - start) / samples
            x, y, tangent = path.point_at(station)
            yaw = tangent + math.pi if reverse else tangent
            for obj in obstacles:
                if obj.kind == "slot":
                    continue
                if min(obj.length_m, obj.width_m) <= 0.0:
                    continue
                if obb_overlap(x, y, yaw,
                               settings.ego_length_m + 2.0 * buffer,
                               settings.ego_width_m + 2.0 * buffer,
                               obj.x, obj.y, obj.yaw_rad,
                               obj.length_m, obj.width_m):
                    return True
        return False

    def _choose_maneuver(self, objects
                         ) -> tuple[float, float, float]:
        """在「直退 + 两段圆弧」候选里选与停放车辆无碰撞的一组。"""
        settings = self.settings
        candidates = (
            (settings.maneuver_lead_m, settings.maneuver_end_back_m,
             settings.maneuver_end_side_m),
            (1.5, 0.45, 0.10),
            (1.5, 0.30, 0.10),
            (2.0, 0.45, 0.10),
            (1.5, 0.45, 0.20),
            (1.0, 0.45, 0.00),
            (2.0, 0.45, 0.20),
            (0.8, 0.45, 0.10),
            (1.5, 0.30, 0.20),
        )
        best: tuple[float, float, float] | None = None
        for lead, lon, lat in candidates:
            points = self._composite_points(
                self.stage_point, lead, lon, lat
            )
            if points is None:
                continue
            if best is None:
                best = (lead, lon, lat)
            if not self._points_collide(points, objects):
                # 直退+圆弧方案可行时，旧的贝塞尔兜底提示不再有意义。
                self.notes = [
                    note for note in self.notes
                    if "未找到无碰撞规划" not in note
                ]
                self.notes.append(
                    f"倒车路径为「直退 {lead:.1f} m + 两段圆弧」，"
                    f"与相邻车辆无碰撞"
                )
                return lead, lon, lat
        if best is None:
            best = (settings.maneuver_lead_m,
                    settings.maneuver_end_back_m,
                    settings.maneuver_end_side_m)
            self.notes.append("直退+圆弧几何不可行，改用贝塞尔兜底")
        else:
            self.notes.append("所有直退+圆弧候选都与停放车辆重叠，取最接近的一组")
        return best

    def _bezier_to_point(self, p0: tuple[float, float],
                         end: tuple[float, float],
                         start_heading: float | None = None
                         ) -> list[tuple[float, float]]:
        """从当前位姿到 end 的三次贝塞尔，两端切向均为倒车行进方向。"""
        distance = math.hypot(end[0] - p0[0], end[1] - p0[1])
        control = 0.5 * distance
        if start_heading is None:
            start_heading = math.atan2(-self.uy, -self.ux)
        p1 = (p0[0] + math.cos(start_heading) * control,
              p0[1] + math.sin(start_heading) * control)
        p2 = (end[0] + self.ux * control, end[1] + self.uy * control)
        steps = max(24, int(math.ceil(distance / 0.15)))
        points: list[tuple[float, float]] = []
        for index in range(steps + 1):
            t = index / steps
            s = 1.0 - t
            points.append((
                s ** 3 * p0[0] + 3 * s * s * t * p1[0]
                + 3 * s * t * t * p2[0] + t ** 3 * end[0],
                s ** 3 * p0[1] + 3 * s * s * t * p1[1]
                + 3 * s * t * t * p2[1] + t ** 3 * end[1],
            ))
        return points

    def _build_maneuver_path(self, state: VehicleState
                             ) -> tuple[PolylinePath | None,
                                        tuple[float, float, float] | None]:
        """按实际停稳位姿重算倒车路径并复核车身扫掠。"""
        if self.check_swept_path:
            pose = reverse_planner.Pose(state.x, state.y, state.yaw_rad)
            try:
                self.reverse_track = self._checked_reverse_track(pose)
            except ValueError as exc:
                self.notes.append(str(exc))
                return None, None
            end = self.reverse_track.body_pose(self.reverse_track.points[-1], self.reverse_car, True)
            logging.getLogger(__name__).info(
                "平行泊车按实停位姿 (%.2f, %.2f, %.1f°) 重算%s，目标 (%.3f, %.3f)，净空 %.3f m",
                pose.x, pose.y, math.degrees(pose.yaw),
                "倒车后前进对正" if self.pull_up else "三段圆弧" if self.using_curb_reverse else "倒车路径",
                end.x, end.y, self.reverse_clearance_m)
            return self.reverse_track.path, None
        start = (state.x, state.y)
        spec = (self.maneuver_lead, self.maneuver_lon,
                self.maneuver_lat)
        candidates = [spec,
                      (1.5, 0.45, 0.10), (1.0, 0.45, 0.10),
                      (0.5, 0.45, 0.10), (1.5, 0.30, 0.10),
                      (1.5, 0.45, 0.20), (0.0, 0.45, 0.10)]
        seen: set[tuple[float, float, float]] = set()
        first_feasible = None
        for lead, lon, lat in candidates:
            key = (round(lead, 2), round(lon, 2), round(lat, 2))
            if key in seen:
                continue
            seen.add(key)
            points = self._composite_points(start, lead, lon, lat)
            if points is None:
                continue
            candidate = (PolylinePath(points, "平行泊车直退+圆弧路径"),
                         (lead, lon, lat))
            if first_feasible is None:
                first_feasible = candidate
            if not self._points_collide(points, self.objects):
                return candidate
        return first_feasible

    def _reverse_obstacles(self):
        return tuple(reverse_planner.Box(obj.id, obj.x, obj.y, obj.yaw_rad, obj.length_m, obj.width_m, 0.0)
                     for obj in (*self.objects, *self.road_edges) if obj.kind != "slot")

    def _rear_axle_slot(self):
        return reverse_planner.Box(self.slot.slot.id, *self.center, self.final_nose_rad,
                                   self.slot.long_m, self.slot.short_m, 0.0)

    def _checked_reverse_track(self, pose, *, search_only=False):
        self.using_curb_reverse = False
        self.pull_up = False
        travel_heading = self.final_nose_rad + math.pi
        obstacles = self._reverse_obstacles()
        slot = self._rear_axle_slot()
        wheel_limit = self.reverse_car.wheel_angle
        # 紧凑路径使用配置的转向能力上限，执行时仍按实测比例限幅并检查车身。
        compact_wheel_limit = min(self.settings.wheel_angle_per_steer_rad * self.settings.max_steering,
                                  wheel_limit + math.radians(1.65))
        car = replace(self.reverse_car, wheel_angle=compact_wheel_limit)
        candidate = planner.best_reverse(pose, slot, self.reverse_car, car, obstacles,
                                         self.settings, self._COMPACT_REVERSE_CLEARANCE_M)
        if candidate is not None:
            self.reverse_cost = candidate.cost
            self.pull_up = candidate.pull_up
            self.using_curb_reverse = True
            self.reverse_clearance_m = self._COMPACT_REVERSE_CLEARANCE_M
            return candidate.track
        if search_only:
            raise ValueError("摆车点没有通过跟踪预测的三段弧")
        if self.road_edges:
            center = reverse_planner.Pose(slot.x, slot.y, slot.yaw)
            road_edges = tuple(reverse_planner.Box(o.id, o.x, o.y, o.yaw_rad, o.length_m, o.width_m)
                               for o in self.road_edges)
            if not reverse_planner.clear(center, self.reverse_car, road_edges, (), self._COMPACT_REVERSE_CLEARANCE_M):
                track = reverse_planner.build_curb_reverse(
                    pose, slot, car, obstacles, clearance_m=self._COMPACT_REVERSE_CLEARANCE_M,
                    max_turn_rad=math.radians(self.settings.max_turn_deg),
                )
                if track is not None and planner.fallback_clear(
                        track, pose, slot, self.reverse_car, obstacles, self.settings,
                        self._COMPACT_REVERSE_CLEARANCE_M, True):
                    self.using_curb_reverse = True
                    self.reverse_clearance_m = self._COMPACT_REVERSE_CLEARANCE_M
                    return track
        options = (
            (wheel_limit * self._REVERSE_PLAN_STEERING_RATIO, 0.045, self._REVERSE_PLAN_CLEARANCE_M),
            (wheel_limit, 0.045, self._REVERSE_PLAN_CLEARANCE_M),
            (wheel_limit, 0.12, self._REVERSE_PLAN_CLEARANCE_M),
            (compact_wheel_limit, math.inf, self._COMPACT_REVERSE_CLEARANCE_M),
        )
        for wheel_angle, lateral_limit, clearance in options:
            car = replace(self.reverse_car, wheel_angle=wheel_angle)
            try:
                track = reverse_planner.build_reverse(pose, slot, car, obstacles, (),
                                                      clearance_m=clearance,
                                                      end_lateral_m=lateral_limit)
            except ValueError:
                continue
            angle = max(abs(math.remainder(point.heading - travel_heading, math.tau)) for point in track.points)
            if math.degrees(angle) <= self.settings.max_turn_deg and planner.fallback_clear(
                    track, pose, slot, self.reverse_car, obstacles, self.settings, clearance, False):
                self.reverse_clearance_m = clearance
                return track
        raise ValueError("没有同时满足转角、转向能力和车身净空的倒车路径")

    @staticmethod
    def _integrate_arc(x: float, y: float, heading: float,
                       curvature: float, sweep: float, steps: int
                       ) -> tuple[float, float, float,
                                  list[tuple[float, float]]]:
        points: list[tuple[float, float]] = []
        step_sweep = sweep / steps          # 每步的航向变化（弧度）
        for _ in range(steps):
            new_heading = heading + step_sweep
            if abs(curvature) < 1e-9:
                x += math.cos(heading) * step_sweep
                y += math.sin(heading) * step_sweep
            else:
                x += (math.sin(new_heading) - math.sin(heading)) / curvature
                y -= (math.cos(new_heading) - math.cos(heading)) / curvature
            heading = new_heading
            points.append((x, y))
        return x, y, heading, points

    def _path_collides(self, radius: float, turn: float, objects,
                       lat_margin: float | None = None,
                       lon_margin: float | None = None) -> bool:
        settings = self.settings
        points = self._maneuver_points(
            radius, turn, settings, lat_margin, lon_margin
        )
        path = PolylinePath(points)
        step = 0.15
        length = path.length_m
        station = 0.0
        while station <= length:
            x, y, tangent = path.point_at(station)
            # 倒车时车头方向 = 行进方向 + π
            yaw = tangent + math.pi
            for obj in objects or ():
                if obj.kind not in ("vehicle", "static"):
                    continue
                if min(obj.length_m, obj.width_m) <= 0.0:
                    continue
                buffer = settings.collision_buffer_m
                if obb_overlap(x, y, yaw,
                               settings.ego_length_m + 2.0 * buffer,
                               settings.ego_width_m + 2.0 * buffer,
                               obj.x, obj.y, obj.yaw_rad,
                               obj.length_m, obj.width_m):
                    return True
            station += step
        return False

    def plan_summary(self) -> str:
        slot = self.slot
        stage = self.stage_point
        if self.reverse_track:
            angle = max(abs(math.remainder(p.heading - self.final_nose_rad - math.pi, math.tau))
                        for p in self.reverse_track.points)
            return (f"目标车位 #{slot.slot.id}，倒车起点 ({stage[0]:.2f}, {stage[1]:.2f})，"
                    f"横距 {self.h:.2f} m，倒车最大夹角 {math.degrees(angle):.1f}°"
                    + ("，倒车后前进对正" if self.pull_up else ""))
        lead = self.maneuver_lead
        end = self._maneuver_end_point(self.maneuver_lon,
                                       self.maneuver_lat)
        text = (
            f"目标车位 #{slot.slot.id} 中心 ({slot.slot.x:.2f}, {slot.slot.y:.2f})，"
            f"长 {slot.long_m:.2f} m × 短 {slot.short_m:.2f} m，"
            f"距车道 {self.h:.2f} m；停位点 ({stage[0]:.2f}, {stage[1]:.2f}) "
            f"（车位中心沿车道前方 {self.settings.stage_distance_m:.2f} m）；"
            f"倒车先沿车道直退 {lead:.2f} m，再走两段相切圆弧到 "
            f"({end[0]:.2f}, {end[1]:.2f})，最后沿车道蠕行对正到车位中心；"
            f"终态车头 {math.degrees(self.final_nose_rad):.1f}°"
        )
        for note in self.notes:
            text += f"；{note}"
        return text

    def prepare_rolling_approach(self, speed, pedal, steering):
        """接续已经通过前进扫掠校验的进场路线。"""
        self.last_speed = speed
        self.previous_target = speed
        self.steering = _clamp(steering, -self.settings.max_steering, self.settings.max_steering)
        self.approach_tracker.prepare_handoff(speed, _clamp(pedal, 0.0, 0.025))

    def approach_clear(self, state, station, objects):
        """复核后台方案。规划期间出现的邻车也要检查倒车弧线。"""
        self.objects = tuple(objects)
        obstacles = self._reverse_obstacles()
        body = reverse_planner.Pose(state.x, state.y, state.yaw_rad)
        if not reverse_planner.clear(body, self.reverse_car, obstacles, (), self.settings.collision_buffer_m):
            return False
        if self._path_collides_between(self.path, objects, station, self.stage_station_m, reverse=False):
            return False
        if self.pull_up:
            end = self.reverse_track.body_pose(self.reverse_track.points[-1], self.reverse_car, True)
            if not planner.pull_up_clear(end, self._rear_axle_slot(), self.reverse_car,
                                         obstacles, self.reverse_clearance_m):
                return False
        return all(reverse_planner.clear(
            self.reverse_track.body_pose(point, self.reverse_car, True),
            self.reverse_car, obstacles, (), self.reverse_clearance_m,
        ) for point in self.reverse_track.points)

    # ------------------------------------------------------------------ 主循环
    def update(self, state: VehicleState, elapsed_s: float,
               step_s: float, *, gear_echo=None, objects=None, brake_echo=None, throttle_echo=None) -> Control:
        if not all(math.isfinite(v) for v in (
            state.x, state.y, state.yaw_rad, state.speed_mps,
            state.length_m, state.width_m, elapsed_s, step_s,
        )):
            raise ValueError("收到无效的车辆位置、航向、速度或仿真时间。")
        if min(state.length_m, state.width_m) <= 0.0:
            raise ValueError("主车尺寸无效。")
        if step_s <= 0.0 or step_s > 1.0:
            raise ValueError("仿真步长应在 (0, 1] s 内。")

        self.state_x, self.state_y, self.state_yaw = (
            state.x, state.y, state.yaw_rad
        )
        self.gear_echo = gear_echo
        self.throttle_echo, self.brake_echo = throttle_echo, brake_echo
        if objects is not None:
            self.objects = tuple(objects)
        speed = abs(state.speed_mps)
        self.stall_time = self.stall_time + step_s if speed < 0.10 else 0.0
        raw_accel = (speed - self.last_speed) / step_s
        self.accel_filtered += self._ACCEL_FILTER_RATE * (
            raw_accel - self.accel_filtered
        )
        self.last_speed = speed

        if self.done:
            return self._hold_output("已完成")
        if self.phase == "blocked":
            if self.straighten_gear == "parking" or self._still_for_shift(state, speed, step_s):
                self.straighten_gear = "parking"
                return self._output(0.0, 0.0, 0.0, "parking", "blocked", "泊车路径受阻", 0.0, 0.0)
            return self._shift_stop(speed, step_s, self.straighten_gear, "blocked", 0.0)

        if self.phase == "approach":
            return self._approach_update(state, speed, elapsed_s, step_s, brake_echo, throttle_echo)
        if self.phase == "prep":
            return self._prep_update(state, speed, step_s)
        if self.phase == "maneuver":
            return self._maneuver_update(state, speed, step_s)
        if self.phase == "align":
            return self._align_update(state, speed, step_s)
        if self.phase == "dock":
            return self._dock_update(state, speed, step_s)
        if self.phase == "straighten":
            return self._straighten_update(state, speed, step_s)
        return self._hold_update(state, speed, step_s)

    # ------------------------------------------------------------ 接近与对准
    def _approach_update(self, state: VehicleState, speed: float,
                         elapsed_s: float, step_s: float, brake_echo, throttle_echo) -> Control:
        projection = self.path.project(state.x, state.y, self.last_station)
        self.last_station = projection.station_m
        remaining = self.stage_station_m - projection.station_m
        if self.check_swept_path and remaining > 0.20:
            stop_reach = 0.55 + 0.20 * speed + speed**2 / 3.0
            end = min(self.stage_station_m, projection.station_m + stop_reach)
            if self._path_collides_between(self.path, self.objects, projection.station_m, end, reverse=False):
                return self._block_motion(speed, step_s, "drive", remaining)
        # 定位投影与制动滞后可能使车在阈值前几厘米停稳。用实停位姿复核倒车路径，
        # 已在允许偏差内时无需为补这几厘米再起步。
        settled = speed <= self.settings.quiet_speed_mps and self.stall_time >= 0.25
        if ((remaining <= self.settings.approach_margin_m and speed <= self.settings.hold_enter_speed_mps)
                or (settled and remaining <= self.settings.max_short_m)):
            self.phase = "prep"
            self.prep_elapsed_s = 0.0
            self.shift_origin = None
            self.shift_still_s = 0.0
            return self._shift_stop(speed, step_s, "drive", "prep", max(0.0, remaining))

        target = self._speed_envelope(
            remaining, self.settings.approach_decel_mps2,
            self.settings.approach_margin_m, self.settings.cruise_speed_mps,
        )
        target = self._slew_target(target, step_s)
        steering = self._forward_steering(
            state, projection.station_m, remaining, speed, step_s
        )
        throttle, brake = self.approach_tracker.drive(
            target, state, elapsed_s, step_s, self.gear_echo, brake_echo, throttle_echo,
        )
        return self._output(
            throttle, brake, steering, "drive", "approach", self.approach_tracker.launch_phase or "接近车位",
            remaining, target,
        )

    def _prep_update(self, state: VehicleState, speed: float,
                     step_s: float) -> Control:
        self.prep_elapsed_s += step_s
        if not self._still_for_shift(state, speed, step_s):
            return self._shift_stop(speed, step_s, "drive", "prep", 0.0)

        delta = ((state.x - self.stage_point[0]) * self.ux
                 + (state.y - self.stage_point[1]) * self.uy)
        if delta < -self.settings.max_short_m and self.prep_elapsed_s < 12.0:
            # 尚未到达倒车起点：继续沿车道向前补一点。
            self.phase = "approach"
            self.stage_station_m = min(
                self.path.length_m, self.stage_station_m + 0.35
            )
            self.last_station = None
            self.previous_target = None
            self.prep_elapsed_s = 0.0
            self.notes.append("未到倒车起点，停车点前移 0.35 m")
            return self._output(
                0.0, 0.0, self.steering, "drive", "approach", "重新对准",
                0.0, 0.0,
            )

        maneuver_path, spec = self._build_maneuver_path(state)
        if maneuver_path is None:
            if self.check_swept_path:
                self.phase = "blocked"
                self.straighten_gear = "parking"
                self.notes.append("实际停位未通过车身扫掠复核")
                return self._output(0.0, 0.0, 0.0, "parking", "blocked", "倒车路径不可用", 0.0, 0.0)
            # 兜底：按原贝塞尔 S 形路径从当前位姿直接规划。
            end = self._maneuver_end_point()
            points = self._bezier_to_point(
                (state.x, state.y), end
            )
            maneuver_path = PolylinePath(points, "平行泊车贝塞尔路径")
            spec = None
        self.maneuver_path = maneuver_path
        self.maneuver_spec = spec
        self.phase = "maneuver"
        self.maneuver_started_s = 0.0
        self.maneuver_progress = (0.0, 0.0)
        self.last_station = None
        self.previous_target = 0.0
        self.end_zone_elapsed_s = 0.0
        return self._request_motion_gear("reverse", "maneuver", self.maneuver_path.length_m)

    # ------------------------------------------------------------ 倒车入库
    def _maneuver_update(self, state: VehicleState, speed: float,
                         step_s: float) -> Control:
        assert self.maneuver_path is not None
        waiting = self._await_motion_gear("reverse", "maneuver", step_s)
        if waiting is not None:
            return waiting
        self.maneuver_started_s = (self.maneuver_started_s or 0.0) + step_s
        body = reverse_planner.Pose(state.x, state.y, state.yaw_rad)
        reference = self.reverse_track.tracking_pose(body, self.reverse_car) if self.reverse_track else body
        # 单次倒车弧线无自交，无需用上一帧里程消歧，避免 5 cm 投影容差造成阶跃。
        projection = self.maneuver_path.project(*reference.xy, None if self.using_curb_reverse else self.last_station)
        self.last_station = projection.station_m
        remaining = self.maneuver_path.length_m - projection.station_m
        if self.reverse_track:
            obstacles = self._reverse_obstacles()
            ahead = self.reverse_track.ahead(projection.station_m, 0.45 + speed**2)
            hit = reverse_planner.obstruction(body, self.reverse_car, obstacles, (), 0.025)
            current_hit = hit is not None
            if hit is None:
                for point in ahead:
                    pose = self.reverse_track.body_pose(point, self.reverse_car, True)
                    hit = reverse_planner.obstruction(pose, self.reverse_car, obstacles, (), 0.025)
                    if hit is not None:
                        break
            if hit is not None:
                logging.getLogger(__name__).warning(
                    "平行泊车 %s触及%s #%s (%.2f, %.2f)，后轴横偏 %+.2f m，剩余 %.2f m",
                    "当前车身" if current_hit else "前方扫掠", "道路边沿" if hit.id <= -1000 and
                    any(edge.id == hit.id for edge in self.road_edges) else "障碍",
                    hit.id, hit.x, hit.y, projection.lateral_m, remaining,
                )
                return self._block_motion(speed, step_s, "reverse", remaining)
        if remaining <= self.settings.maneuver_finish_m \
                and speed <= self.settings.hold_enter_speed_mps:
            return self._start_align(state, speed, step_s)
        if self.reverse_track:
            farthest, advanced_at = self.maneuver_progress
            if projection.station_m >= farthest + 0.12:
                self.maneuver_progress = (projection.station_m, self.maneuver_started_s)
            elif self.maneuver_started_s - advanced_at > 7.0:
                self.notes.append("倒车路径未完成且车辆没有继续沿轨迹移动")
                return self._block_motion(speed, step_s, "reverse", remaining)
        elif self.maneuver_started_s >= self.settings.maneuver_timeout_s:
            self.notes.append("倒车超时，转入末段对正")
            return self._start_align(state, speed, step_s)

        target_speed = min(
            self.settings.park_speed_mps,
            self._speed_envelope(
                remaining, self.settings.maneuver_decel_mps2,
                self.settings.maneuver_margin_m,
                self.settings.park_speed_mps,
            ),
        )
        if self.reverse_track:
            peak_curvature = max((abs(point.curvature) for point in ahead), default=0.0)
            lateral_accel = 0.036 if self.reverse_clearance_m == self._COMPACT_REVERSE_CLEARANCE_M else 0.046
            target_speed = min(target_speed, 0.58, math.sqrt(lateral_accel / max(peak_curvature, 0.01)))
            # 最后几十厘米提前降至蠕行速度，预留踏板延迟和停车距离，避免越过车位后边线。
            usable = max(0.0, remaining - self.settings.maneuver_margin_m)
            target_speed = min(target_speed, 0.12 + 0.48 * usable)
            if not reverse_planner.clear(body, self.reverse_car, obstacles, (), 0.10):
                target_speed = min(target_speed, 0.24)
        target_speed = self._slew_target(target_speed, step_s)
        # 倒车路径用「曲率前馈 + 路径切向航向误差」跟踪：前馈直接给出
        # 当前路径点需要的方向盘，航向误差再做修正；相比纯跟踪不会因为
        # 前视点落在路径另一侧而长时间打满方向、错过换向点。
        if self.reverse_track:
            request = planner.steering_request(
                self.reverse_track, projection.station_m, projection.lateral_m,
                state.yaw_rad, speed, self.final_nose_rad, self.reverse_car,
                self.settings, self.using_curb_reverse,
            )
            steering = self._apply_steering(request, step_s)
        else:
            steering = self._path_steering(state, self.maneuver_path, projection.station_m, step_s, reverse=True)
        if self.reverse_track:
            throttle, brake = self.tracker.track_reverse(target_speed, speed, step_s)
        else:
            throttle, brake = self.tracker.update(target_speed, speed, step_s, allow_kick=True)
        throttle, brake = self._govern_accel(throttle, brake, speed)
        return self._output(
            throttle, brake, steering, "reverse", "maneuver", "沿S形倒车",
            remaining, target_speed,
        )

    # ------------------------------------------------------------ 末段对正
    def _slot_pose_acceptable(self, state: VehicleState) -> tuple[bool, float, float]:
        """判断当前位姿是否已经可以直接驻车，不再做 D 挡纵向补正。

        平行车位长 5.5 m、主车长约 4.8 m 时，车位中心前后各有约 0.35 m
        余量。实测 S 形结束时常有 0.5 m 左右的纵向偏差和几度航向偏差，
        平台判定位姿已在车位范围内；此时再挂 D 挡蠕行补中心，既没有
        必要，又会在零速附近反复制动，触发平台的加速度抖动判定。
        """
        dx = state.x - self.center[0]
        dy = state.y - self.center[1]
        distance = math.hypot(dx, dy)
        along = dx * self.ux + dy * self.uy
        lateral = dx * self.nx + dy * self.ny
        heading = abs(math.degrees(math.remainder(
            self.final_nose_rad - state.yaw_rad, math.tau
        )))
        acceptable = abs(along) <= 1.0 and abs(lateral) <= 0.40 \
            and heading <= 8.0
        if acceptable and self.check_swept_path:
            pose = reverse_planner.Pose(state.x, state.y, state.yaw_rad)
            acceptable = reverse_planner.fits(pose, self.reverse_car, self._rear_axle_slot(), 0.02)
        return acceptable, distance, heading

    def _start_align(self, state: VehicleState, speed: float,
                     step_s: float) -> Control:
        self.phase = "align"
        self.align_elapsed_s = 0.0
        acceptable, distance, heading = self._slot_pose_acceptable(state)
        if acceptable:
            self.notes.append(
                f"末段位姿已在车位容差内（距中心 {distance:.2f} m，"
                f"航向 {heading:.1f}°），不再换 D 挡补正"
            )
            return self._finish_motion(state, speed, "reverse", step_s)
        self.align_gear = "reverse"
        self.shift_origin = None
        self.shift_still_s = 0.0
        return self._align_update(state, speed, step_s)

    def _align_update(self, state: VehicleState, speed: float,
                      step_s: float) -> Control:
        """短距离补正。紧凑车位从实际换向位姿复核回正和前移轨迹。"""
        self.align_elapsed_s += step_s
        waiting = self._await_motion_gear(self.align_gear, "align", step_s)
        if waiting is not None:
            return waiting
        along = ((self.center[0] - state.x) * self.ux
                 + (self.center[1] - state.y) * self.uy)
        heading_error = math.remainder(
            self.final_nose_rad - state.yaw_rad, math.tau
        )
        heading_deg = abs(math.degrees(heading_error))
        acceptable, _, _ = self._slot_pose_acceptable(state)
        pull_forward = self.pull_up and self.align_gear == "drive"
        timeout = self.settings.pull_up_timeout_s if self.pull_up else self.settings.creep_timeout_s
        if acceptable:
            # 前移到靠近中心再收油，给后车留出余量。保留制动距离，避免二次换向。
            if (not pull_forward or along <= 0.10 or (along <= 0.18 and speed <= 0.06)
                    or speed > 0.30 or self.align_elapsed_s >= timeout):
                return self._finish_motion(state, speed, self.align_gear, step_s)
            pose = reverse_planner.Pose(state.x, state.y, state.yaw_rad)
            if not planner.pull_up_clear(pose, self._rear_axle_slot(), self.reverse_car,
                                         self._reverse_obstacles(), 0.025):
                return self._finish_motion(state, speed, self.align_gear, step_s)
            if along <= 0.18 or speed >= self.settings.creep_speed_mps:
                return self._output(0., 0., self._apply_steering(0., step_s), "drive", "align",
                                    "入位收油", along, 0.)
        if not self.check_swept_path and abs(along) <= 0.05 and heading_deg <= 2.0 \
                and speed <= self.settings.hold_enter_speed_mps:
            return self._finish_motion(state, speed, self.align_gear, step_s)
        if self.align_elapsed_s >= timeout:
            self.notes.append("末段对正超时")
            if self.check_swept_path and not acceptable:
                return self._block_motion(speed, step_s, self.align_gear, abs(along))
            return self._finish_motion(state, speed, self.align_gear, step_s)

        # 按纵向误差选择补正方向。连续泊车只允许一次换向补正。
        desired = self.align_gear
        if along > 0.08:
            desired = "drive"
        elif along < -0.08:
            desired = "reverse"
        if desired != self.align_gear:
            if self.check_swept_path and self.align_changed_direction:
                return self._block_motion(speed, step_s, self.align_gear, abs(along))
            if not self._still_for_shift(state, speed, step_s):
                return self._shift_stop(speed, step_s, self.align_gear, "align", abs(along))
            self.align_changed_direction = True
            self.align_gear = desired
            return self._request_motion_gear(desired, "align", abs(along))
        self.shift_origin = None
        self.shift_still_s = 0.0
        gear = self.align_gear
        sign = -1.0 if gear == "drive" else 1.0
        if pull_forward:
            pose = reverse_planner.Pose(state.x, state.y, state.yaw_rad)
            target = planner.pull_up_steering(pose, self._rear_axle_slot(), self.reverse_car,
                                              self._reverse_obstacles(), 0.025, self.settings.max_steering)
            if target is None:
                self.notes.append("实际换向位姿或障碍物变化，直行和小弧线对正均未通过复核")
                logging.getLogger(__name__).warning("平行泊车补行受阻，纵向余量 %.2f m，航向差 %+.1f°",
                                                   along, math.degrees(heading_error))
                return self._block_motion(speed, step_s, gear, abs(along))
        else:
            if self.check_swept_path:
                direction = -sign
                cross = (self.center[1] - state.y) * self.ux - (self.center[0] - state.x) * self.uy
                heading_error += direction * math.atan2(cross, max(0.55, abs(along)))
            steer_limit = 0.52 if self.check_swept_path else 0.30
            target = _clamp(sign * self.settings.creep_gain * heading_error, -steer_limit, steer_limit)
        steering = self._apply_steering(target, step_s)
        if abs(along) <= 0.05:
            target_speed = 0.25
        else:
            target_speed = self.settings.creep_speed_mps
            if abs(along) < 0.15:
                target_speed = min(target_speed, 0.10)
        if self.check_swept_path:
            direction = 1.0 if gear == "drive" else -1.0
            target_speed = min(target_speed, 0.16)
            distance = direction * (0.10 + speed * 0.25)
            axle = self.reverse_car.rear_pose(reverse_planner.Pose(state.x, state.y, state.yaw_rad))
            yaw_change = -distance * math.tan(self.settings.wheel_angle_per_steer_rad * steering) / self.settings.wheelbase_m
            midpoint = axle.yaw + yaw_change / 2.0
            look = self.reverse_car.body_pose(reverse_planner.Pose(
                axle.x + distance * math.cos(midpoint), axle.y + distance * math.sin(midpoint),
                axle.yaw + yaw_change,
            ))
            if not reverse_planner.clear(look, self.reverse_car, self._reverse_obstacles(), (), 0.025):
                return self._block_motion(speed, step_s, gear, abs(along))
        if pull_forward and self.gear_echo == "D" and self.throttle_echo is not None:
            throttle, brake = self.tracker.pull_up(target_speed, speed, step_s, along,
                                                   self.throttle_echo, self.brake_echo)
        else:
            throttle, brake = self.tracker.creep(target_speed, speed, step_s)
        throttle, brake = self._govern_accel(throttle, brake, speed)
        return self._output(
            throttle, brake, steering, gear, "align", "对正车位",
            abs(along), target_speed,
        )

    # ------------------------------------------------------------ 精细入库
    def _plan_dock_path(self, state: VehicleState) -> PolylinePath:
        """按当前位姿规划到车位中心的贝塞尔路径，终点切向 = -u。"""
        cx, cy = self.center
        travel = state.yaw_rad + math.pi
        distance = math.hypot(cx - state.x, cy - state.y)
        control_m = _clamp(0.5 * distance, 0.6, 1.5)
        p0 = (state.x, state.y)
        p1 = (p0[0] + math.cos(travel) * control_m,
              p0[1] + math.sin(travel) * control_m)
        bias = self.settings.dock_target_bias_m
        p3 = (cx + self.ux * bias, cy + self.uy * bias)
        # 终点行进方向 -u，使倒车终态车头 = +u
        p2 = (p3[0] + self.ux * control_m, p3[1] + self.uy * control_m)
        steps = 24
        points: list[tuple[float, float]] = []
        for index in range(steps + 1):
            t = index / steps
            s = 1.0 - t
            points.append((
                s ** 3 * p0[0] + 3 * s * s * t * p1[0]
                + 3 * s * t * t * p2[0] + t ** 3 * p3[0],
                s ** 3 * p0[1] + 3 * s * s * t * p1[1]
                + 3 * s * t * t * p2[1] + t ** 3 * p3[1],
            ))
        return PolylinePath(points, "平行泊车精修路径")

    def _dock_update(self, state: VehicleState, speed: float,
                     step_s: float) -> Control:
        waiting = self._await_motion_gear(self.dock_gear, "dock", step_s)
        if waiting is not None:
            return waiting
        self.dock_elapsed_s += step_s
        gear = self.dock_gear
        if self.dock_path is None:
            self.dock_path = self._plan_dock_path(state)
            self.dock_last_station = None
            self.notes.append(f"精修路径 {self.dock_path.length_m:.2f} m")
        projection = self.dock_path.project(
            state.x, state.y, self.dock_last_station
        )
        self.dock_last_station = projection.station_m
        remaining = self.dock_path.length_m - projection.station_m
        heading_error = math.remainder(
            self.final_nose_rad - state.yaw_rad, math.tau
        )
        if self.dock_elapsed_s >= self.settings.dock_timeout_s:
            self.notes.append("精修超时，按当前位姿驻车")
            return self._finish_motion(state, speed, self.dock_gear, step_s)

        if remaining <= self.settings.dock_end_tol_m:
            along = ((self.center[0] - state.x) * self.ux
                     + (self.center[1] - state.y) * self.uy)
            if abs(along) <= 0.08 \
                    and abs(math.degrees(heading_error)) <= 2.0 \
                    and speed <= self.settings.hold_enter_speed_mps:
                return self._finish_motion(state, speed, self.dock_gear,
                                           step_s)
            if abs(along) > self.settings.dock_align_max_m or speed > 0.30:
                self.notes.append("精修摆正阶段结束，按当前位姿驻车")
                return self._finish_motion(state, speed, self.dock_gear,
                                           step_s)
            # 按纵向误差选择前进或倒车修正：车位中心在前方(+u)时前进，
            # 已经越过中心时倒车；前进与倒车的航向修正符号相反。
            target_speed = self.settings.dock_align_speed_mps
            desired = "drive" if along > 0.08 else "reverse"
            if desired != self.dock_gear:
                if not self._still_for_shift(state, speed, step_s):
                    return self._shift_stop(speed, step_s, self.dock_gear, "dock", abs(along))
                self.dock_gear = desired
                return self._request_motion_gear(desired, "dock", abs(along))
            gear = self.dock_gear
            if gear == "drive":
                target = -self.settings.dock_align_gain * heading_error
            else:
                target = self.settings.dock_align_gain * heading_error
            steering = self._apply_steering(target, step_s)
            throttle, brake = self.tracker.creep(target_speed, speed, step_s)
            return self._output(
                throttle, brake, steering, gear, "dock", "精修摆正",
                abs(along), target_speed,
            )

        target_speed = min(
            self.settings.dock_speed_mps,
            math.sqrt(2.0 * 0.6 * max(remaining - 0.03, 0.0)),
        )
        steering = self._path_steering(
            state, self.dock_path, projection.station_m, step_s,
            reverse=True,
        )
        throttle, brake = self.tracker.update(target_speed, speed, step_s)
        return self._output(
            throttle, brake, steering, gear, "dock", "精细入库",
            remaining, target_speed,
        )

    # ------------------------------------------------------------ 停稳与保持
    def _block_motion(self, speed, step_s, gear, remaining):
        self.phase = "blocked"
        self.straighten_gear = gear
        self.shift_origin = None
        self.shift_still_s = 0.0
        return self._shift_stop(speed, step_s, gear, "blocked", remaining)

    def _still_for_shift(self, state: VehicleState, speed: float, step_s: float) -> bool:
        position = (state.x, state.y)
        # 大转角倒车结束时，车速和位置已经很小，方向却可能仍接近打满。
        settling = self.pull_up and self.phase in ("align", "straighten", "blocked")
        if (self.shift_origin is None or speed > (0.015 if settling else 0.08)
                or (settling and (abs(self.steering) > 0.02 or (self.throttle_echo or 0.) > 0.001))
                or math.dist(position, self.shift_origin) > 0.012):
            self.shift_origin = position
            self.shift_still_s = 0.0
            return False
        self.shift_still_s += step_s
        return self.shift_still_s >= (0.16 if settling else 0.12)

    def _shift_stop(self, speed, step_s, gear, stage, remaining):
        limit = 0.075 if speed <= 0.20 else 0.21
        self.tracker.pedal = _clamp(self.tracker.pedal, -limit, 0.0)
        target = min(limit, 0.02 + 0.25 * speed)
        if self.pull_up and stage == "align" and speed <= 0.15:
            target = 0.012 + 0.18 * speed
        _, brake = self.tracker._apply_pedal(-target, step_s)
        keep_steering = stage == "blocked" and not (self.pull_up and speed <= 0.015)
        steering = self.steering if keep_steering else self._apply_steering(0.0, step_s)
        return self._output(0.0, brake, steering, gear, stage,
                            "泊车未完成，正在停稳" if stage == "blocked" else "换挡前停车",
                            remaining, 0.0)

    def _request_motion_gear(self, gear, stage, remaining):
        self.shift_requested = gear
        self.shift_confirm_s = 0.0
        self.shift_origin = None
        self.shift_still_s = 0.0
        self.tracker.reset()
        self.accel_filtered = 0.0
        return self._output(0.0, 0.0, self.steering, gear, stage, "等待挡位确认", remaining, 0.0)

    def _await_motion_gear(self, gear, stage, step_s):
        expected = "D" if gear == "drive" else "R"
        if self.gear_echo not in (None, expected) or (self.shift_requested == gear and self.brake_echo):
            self.shift_requested = gear
            self.shift_confirm_s = 0.0
        elif self.shift_requested != gear:
            return None
        else:
            self.shift_confirm_s += step_s
            if self.shift_confirm_s >= 0.12:
                self.shift_requested = None
                return None
        if self.pull_up and gear == "drive":
            self._apply_steering(0.0, step_s)
        return self._output(0.0, 0.0, self.steering, gear, stage, "等待挡位确认", 0.0, 0.0)

    def _finish_motion(self, state: VehicleState, speed: float, gear: str,
                       step_s: float) -> Control:
        self.straighten_gear = gear
        if self.pull_up or abs(self.steering) > 0.02 or speed > 0.06:
            self.phase = "straighten"
            return self._straighten_update(state, speed, step_s)
        self._enter_hold(state)
        return self._hold_output("驻车保持")

    def _straighten_update(self, state: VehicleState, speed: float,
                           step_s: float) -> Control:
        steering = self._apply_steering(0.0, step_s)
        if self.pull_up:
            ready = self._still_for_shift(state, speed, step_s)
            brake = min(0.05, 0.010 + 0.14 * speed)
        else:
            ready = abs(self.steering) <= 0.03 and speed <= 0.06
            brake = min(0.075, 0.02 + 0.22 * speed)
        if ready:
            if self.check_swept_path and not self._slot_pose_acceptable(state)[0]:
                return self._block_motion(speed, step_s, self.straighten_gear, 0.0)
            self._enter_hold(state)
            return self._hold_output("驻车保持")
        return self._output(
            0.0, brake, steering, self.straighten_gear, "straighten",
            "停稳回正", 0.0, 0.0,
        )

    def _enter_hold(self, state: VehicleState) -> None:
        self.phase = "hold"
        slot_distance = math.hypot(
            state.x - self.center[0], state.y - self.center[1]
        )
        heading_error = math.degrees(math.remainder(
            self.final_nose_rad - state.yaw_rad, math.tau
        ))
        self.last_park_position = (state.x, state.y)
        if slot_distance > 1.0:
            self.notes.append(f"到位后车位中心距离 {slot_distance:.2f} m 偏大")
        if abs(heading_error) > 20.0:
            self.notes.append(f"到位后航向误差 {heading_error:+.1f}° 偏大")

    def _hold_update(self, state: VehicleState, speed: float, step_s: float) -> Control:
        if self.check_swept_path and not self._slot_pose_acceptable(state)[0]:
            self.hold_elapsed = 0.0
            return self._hold_output("驻车位置未达标")
        position = (self.state_x, self.state_y)
        drift = self.last_park_position is not None and math.dist(position, self.last_park_position) > 0.015
        quiet = speed <= self.settings.quiet_speed_mps \
            and abs(self.accel_filtered) <= self.settings.quiet_accel_mps2 \
            and self.gear_echo in (None, "P") and not drift
        if not quiet:
            self.last_park_position = position
        self.hold_elapsed = self.hold_elapsed + step_s if quiet else 0.0
        if self.hold_elapsed >= self.settings.hold_time_s:
            self.done = True
        return self._hold_output("驻车保持")

    def _hold_output(self, phase: str) -> Control:
        return self._output(
            0.0, 0.0, 0.0, "parking", "hold", phase, 0.0, 0.0,
        )

    # ------------------------------------------------------------ 通用控制

    def _forward_steering(self, state: VehicleState, station: float,
                          remaining: float, speed: float,
                          step_s: float) -> float:
        if remaining <= 2.5:
            heading_error = math.remainder(
                self.lane_heading - state.yaw_rad, math.tau
            )
            target = -1.3 * heading_error
        else:
            lookahead = _clamp(
                self.settings.lookahead_min_m
                + self.settings.lookahead_speed_gain_s * speed,
                self.settings.lookahead_min_m,
                self.settings.lookahead_max_m,
            )
            tx, ty, _ = self.path.point_at(
                min(self.path.length_m, station + lookahead)
            )
            alpha = math.remainder(
                math.atan2(ty - state.y, tx - state.x) - state.yaw_rad,
                math.tau,
            )
            curvature = 2.0 * math.sin(alpha) / max(lookahead, 0.5)
            wheel_angle = math.atan(self.settings.wheelbase_m * curvature)
            target = -wheel_angle / self.settings.wheel_angle_per_steer_rad
        if self.check_swept_path and remaining > 2.5:
            # 停车交接的兜底情况先低舵角起步，形成滚动后再沿进场线转向。
            target *= _clamp((speed - 0.08) / 0.37, 0.0, 1.0)
        return self._apply_steering(target, step_s)

    def _pure_pursuit_steering(self, state: VehicleState, path: PolylinePath,
                               station: float, speed: float,
                               step_s: float, reverse: bool) -> float:
        """倒车帧下的纯跟踪：前视点取在行进方向前方，自然修正横向偏差。"""
        lookahead = _clamp(0.9 + 0.5 * speed, 0.9, 1.6)
        target_station = min(path.length_m, station + lookahead)
        tx, ty, _ = path.point_at(target_station)
        travel_heading = state.yaw_rad + (math.pi if reverse else 0.0)
        alpha = math.remainder(
            math.atan2(ty - state.y, tx - state.x) - travel_heading,
            math.tau,
        )
        curvature = 2.0 * math.sin(alpha) / max(lookahead, 0.5)
        wheel_angle = math.atan(self.settings.wheelbase_m * curvature)
        sign = 1.0 if reverse else -1.0
        target = sign * wheel_angle / self.settings.wheel_angle_per_steer_rad
        if self.stall_time >= 1.5:
            target *= 0.6       # 停滞时减小舵角，降低轮胎侧向刮擦
        return self._apply_steering(target, step_s)

    def _path_steering(self, state: VehicleState, path: PolylinePath,
                       station: float, step_s: float,
                       reverse: bool) -> float:
        """路径曲率前馈 + 路径切向航向误差，倒车时方向盘符号取反。

        """
        _, _, tangent = path.point_at(station)
        probe = min(path.length_m, station + 0.8)
        _, _, tangent_ahead = path.point_at(probe)
        curvature = math.remainder(tangent_ahead - tangent, math.tau) \
            / max(probe - station, 0.2)
        wheel_angle = math.atan(self.settings.wheelbase_m * curvature)
        travel_heading = state.yaw_rad + (math.pi if reverse else 0.0)
        heading_error = math.remainder(tangent - travel_heading, math.tau)
        sign = 1.0 if reverse else -1.0
        target = sign * wheel_angle / self.settings.wheel_angle_per_steer_rad \
            + sign * self.settings.path_heading_gain * heading_error
        if self.stall_time >= 1.5:
            target *= 0.6       # 停滞时减小舵角，降低轮胎侧向刮擦
        return self._apply_steering(target, step_s)

    def _govern_accel(self, throttle: float, brake: float,
                      speed: float) -> tuple[float, float]:
        """低速加速度异常时先收油，低速余量允许时才补轻刹。"""
        limit = self.settings.launch_accel_governor_mps2
        if speed < 2.0 and self.accel_filtered > limit:
            throttle = 0.0
            if speed > 0.20:
                brake = max(brake, min(0.075, (self.accel_filtered - limit) * 0.075))
            self.tracker.pedal = -brake
        return throttle, brake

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
            self.final_nose_rad - self.state_yaw, math.tau
        ))
        blink = stage in ("prep", "maneuver", "dock") or (
            stage == "approach"
            and remaining <= self.settings.blind_distance_m
        )
        return Control(
            throttle=throttle, brake=brake, steering=steering,
            gear=gear, stage=stage, phase=phase,
            remaining_m=remaining, target_speed_mps=target,
            slot_distance_m=slot_distance,
            slot_heading_error_deg=heading_error,
            hold_elapsed_s=self.hold_elapsed,
            done=self.done,
            slot_id=self.slot.slot.id,
            left_blinker=blink and self.blinker_left,
            right_blinker=blink and not self.blinker_left,
        )
