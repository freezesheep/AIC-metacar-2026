"""平行车道泊车（附件一 2.22）的路径规划与跟踪控制。

车辆沿车道驶过目标空车位，在车位前方的车道停位点停稳，然后倒车沿
「两段相切圆弧（S 形）+ 短直线」进入平行车位：终点正好是车位中心，
车头与车道方向一致（与前车同向）。

几何关系（车道坐标系：u=车道方向，n=车道指向车位一侧）：
    车位中心 C，车道中心线到车位的横向距离 h。
    选圆弧半径 R，两个圆弧转角 θ 满足 h = 2R(1 − cosθ)。
    车位中心沿 u 前移 Δ = 2R·sinθ 即为倒车起点（再留一段直线余量）。
    倒车时先向车位一侧转 θ，再反向转 θ 回正，最后直线走到 C。
"""

import math
from dataclasses import dataclass

from .drive import PedalTracker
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
    time_limit_s: float = 200.0
    timeout_brake_max: float = 0.5
    timeout_brake_ramp_per_s: float = 0.5
    min_lateral_m: float = 1.2
    max_lateral_m: float = 6.0
    launch_accel_governor_mps2: float = 4.0    # 起步加速度限幅阈值（超过则加制动）
    ego_length_m: float = 4.6
    ego_width_m: float = 1.8
    collision_buffer_m: float = 0.05          # 规划碰撞检查的额外安全余量

    def __post_init__(self) -> None:
        if not 0.0 < self.cruise_speed_kmh < 60.0:
            raise ValueError("巡航速度应大于 0 且低于 60 km/h。")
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
        if not 0.0 < self.time_limit_s <= 200.0:
            raise ValueError("平行泊车时限应大于 0 且不超过 200 s。")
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
    timeout: bool = False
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

    def __init__(self, path: PolylinePath, slot: OrientedSlot,
                 settings: ParallelParkingSettings,
                 objects=()) -> None:
        self.settings = settings
        self.slot = slot
        self.objects = tuple(objects or ())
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
        # 停位点固定取车位中心沿车道再走 stage_distance_m：倒车时先沿
        # 车道直退 maneuver_lead_m，再开始两段圆弧，车头扫过相邻车辆的
        # 角度更小；直退+圆弧的几何需要稳定的停位距离，不能随半径搜索变化。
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
        (self.maneuver_lead, self.maneuver_lon,
         self.maneuver_lat) = self._choose_maneuver(objects)

        self.phase = "approach"
        self.tracker = PedalTracker()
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
        self.align_elapsed_s = 0.0
        self.align_gear = "drive"
        self.prep_elapsed_s = 0.0
        self.prep_park_elapsed_s = 0.0
        self.end_zone_elapsed_s = 0.0
        self.dock_path: PolylinePath | None = None
        self.dock_last_station: float | None = None
        self.dock_elapsed_s = 0.0
        self.straighten_elapsed_s = 0.0
        self.straighten_gear = "reverse"
        self.hold_elapsed = 0.0
        self.hold_phase_elapsed_s = 0.0
        self.hold_brake = 0.0
        self.timeout_brake = 0.0
        self.done = False
        self.timeout = False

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
        settings = self.settings
        path = PolylinePath(points)
        buffer = settings.collision_buffer_m
        station = 0.0
        while station <= path.length_m:
            x, y, tangent = path.point_at(station)
            yaw = tangent + math.pi          # 倒车时车头方向
            for obj in objects or ():
                if obj.kind not in ("vehicle", "static"):
                    continue
                if min(obj.length_m, obj.width_m) <= 0.0:
                    continue
                if obb_overlap(x, y, yaw,
                               settings.ego_length_m + 2.0 * buffer,
                               settings.ego_width_m + 2.0 * buffer,
                               obj.x, obj.y, obj.yaw_rad,
                               obj.length_m, obj.width_m):
                    return True
            station += 0.15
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
        """按实际停稳位姿规划直退+两段圆弧倒车路径。"""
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

    # ------------------------------------------------------------------ 主循环
    def update(self, state: VehicleState, elapsed_s: float,
               step_s: float) -> Control:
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
        speed = abs(state.speed_mps)
        self.stall_time = self.stall_time + step_s if speed < 0.10 else 0.0
        raw_accel = (speed - self.last_speed) / step_s
        self.accel_filtered += self._ACCEL_FILTER_RATE * (
            raw_accel - self.accel_filtered
        )
        self.last_speed = speed

        if elapsed_s >= self.settings.time_limit_s:
            return self._timeout_output(step_s)
        if self.timeout:
            self.timeout_brake = min(
                self.settings.timeout_brake_max,
                self.timeout_brake
                + self.settings.timeout_brake_ramp_per_s * step_s,
            )
            return self._output(
                0.0, self.timeout_brake, 0.0, "drive", "timeout", "超时",
                0.0, 0.0,
            )
        if self.done:
            return self._hold_output("已完成")

        if self.phase == "approach":
            return self._approach_update(state, speed, step_s)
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
        return self._hold_update(speed, step_s)

    # ------------------------------------------------------------ 接近与对准
    def _approach_update(self, state: VehicleState, speed: float,
                         step_s: float) -> Control:
        projection = self.path.project(state.x, state.y, self.last_station)
        self.last_station = projection.station_m
        remaining = self.stage_station_m - projection.station_m
        if remaining <= self.settings.approach_margin_m \
                and speed <= self.settings.hold_enter_speed_mps:
            self.phase = "prep"
            self.prep_elapsed_s = 0.0
            self.prep_park_elapsed_s = 0.0
            self.tracker.update(0.0, speed, step_s)
            return self._output(
                0.0, 0.45, self.steering, "drive", "prep", "入库前停车",
                max(0.0, remaining), 0.0,
            )

        target = self._speed_envelope(
            remaining, self.settings.approach_decel_mps2,
            self.settings.approach_margin_m, self.settings.cruise_speed_mps,
        )
        target = self._slew_target(target, step_s)
        steering = self._forward_steering(
            state, projection.station_m, remaining, speed, step_s
        )
        throttle, brake = self.tracker.update(target, speed, step_s)
        throttle, brake = self._govern_accel(throttle, brake, speed)
        return self._output(
            throttle, brake, steering, "drive", "approach", "接近车位",
            remaining, target,
        )

    def _prep_update(self, state: VehicleState, speed: float,
                     step_s: float) -> Control:
        self.prep_elapsed_s += step_s
        if speed > 0.12 and self.prep_elapsed_s < 3.0:
            self.tracker.update(0.0, speed, step_s)
            return self._output(
                0.0, 0.60, self.steering, "drive", "prep", "等待停稳",
                0.0, 0.0,
            )
        self.prep_park_elapsed_s += step_s
        self.tracker.update(0.0, speed, step_s)
        if self.prep_park_elapsed_s < 0.3 \
                or (self.prep_park_elapsed_s < 0.8 and speed > 0.05):
            return self._output(
                0.0, 0.90, self.steering, "parking", "prep", "驻车对准",
                0.0, 0.0,
            )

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
            self.prep_park_elapsed_s = 0.0
            self.notes.append("未到倒车起点，停车点前移 0.35 m")
            return self._output(
                0.0, 0.0, self.steering, "drive", "approach", "重新对准",
                0.0, 0.0,
            )

        maneuver_path, spec = self._build_maneuver_path(state)
        if maneuver_path is None:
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
        self.last_station = None
        self.previous_target = 0.0
        self.end_zone_elapsed_s = 0.0
        return self._output(
            0.0, 0.25, self.steering, "reverse", "maneuver", "开始倒车",
            self.maneuver_path.length_m, 0.0,
        )

    # ------------------------------------------------------------ 倒车入库
    def _maneuver_update(self, state: VehicleState, speed: float,
                         step_s: float) -> Control:
        assert self.maneuver_path is not None
        self.maneuver_started_s = (self.maneuver_started_s or 0.0) + step_s
        projection = self.maneuver_path.project(
            state.x, state.y, self.last_station
        )
        self.last_station = projection.station_m
        remaining = self.maneuver_path.length_m - projection.station_m
        if remaining <= self.settings.maneuver_finish_m \
                and speed <= self.settings.hold_enter_speed_mps:
            return self._start_align(state, speed, step_s)
        if (self.maneuver_started_s or 0.0) >= self.settings.maneuver_timeout_s:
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
        target_speed = self._slew_target(target_speed, step_s)
        # 倒车路径用「曲率前馈 + 路径切向航向误差」跟踪：前馈直接给出
        # 当前路径点需要的方向盘，航向误差再做修正；相比纯跟踪不会因为
        # 前视点落在路径另一侧而长时间打满方向、错过换向点。
        steering = self._path_steering(
            state, self.maneuver_path, projection.station_m, step_s,
            reverse=True,
        )
        throttle, brake = self.tracker.update(
            target_speed, speed, step_s, allow_kick=True
        )
        throttle, brake = self._govern_accel(throttle, brake, speed)
        return self._output(
            throttle, brake, steering, "reverse", "maneuver", "沿S形倒车",
            remaining, target_speed,
        )

    # ------------------------------------------------------------ 末段对正
    def _start_align(self, state: VehicleState, speed: float,
                     step_s: float) -> Control:
        self.phase = "align"
        self.align_elapsed_s = 0.0
        along = ((self.center[0] - state.x) * self.ux
                 + (self.center[1] - state.y) * self.uy)
        self.align_gear = "drive" if along >= 0.0 else "reverse"
        return self._align_update(state, speed, step_s)

    def _align_update(self, state: VehicleState, speed: float,
                      step_s: float) -> Control:
        """沿车道短距离前进/倒车，把车中心对到车位中心。

        S 形倒车到「车位中心后方 0.45 m」即结束，这一段用直线蠕行把
        纵向偏差补掉；转向只做小角度航向修正，不改变横向位置。
        """
        self.align_elapsed_s += step_s
        along = ((self.center[0] - state.x) * self.ux
                 + (self.center[1] - state.y) * self.uy)
        heading_error = math.remainder(
            self.final_nose_rad - state.yaw_rad, math.tau
        )
        heading_deg = abs(math.degrees(heading_error))
        if abs(along) <= 0.05 and heading_deg <= 2.0 \
                and speed <= self.settings.hold_enter_speed_mps:
            return self._finish_motion(state, speed, self.align_gear, step_s)
        if self.align_elapsed_s >= self.settings.creep_timeout_s:
            self.notes.append("末段对正超时，按当前位姿驻车")
            return self._finish_motion(state, speed, self.align_gear, step_s)

        # 纵向到位后若航向还差 2° 以上，用小距离前进/后退来回「揉」正：
        # 前进与倒车的航向修正符号相反，齿轮在车位中心两侧小幅交替，
        # 每次都能把车头往同一方向转一点。
        if along > 0.08:
            self.align_gear = "drive"
        elif along < -0.08:
            self.align_gear = "reverse"
        gear = self.align_gear
        sign = -1.0 if gear == "drive" else 1.0
        target = _clamp(sign * self.settings.creep_gain * heading_error,
                        -0.30, 0.30)
        steering = self._apply_steering(target, step_s)
        if abs(along) <= 0.05:
            target_speed = 0.25
        else:
            target_speed = self.settings.creep_speed_mps
            if abs(along) < 0.15:
                target_speed = min(target_speed, 0.10)
        throttle, brake = self.tracker.update(target_speed, speed, step_s)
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
        self.dock_elapsed_s += step_s
        gear = "reverse"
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
            return self._finish_motion(state, speed, gear, step_s)

        if remaining <= self.settings.dock_end_tol_m:
            along = ((self.center[0] - state.x) * self.ux
                     + (self.center[1] - state.y) * self.uy)
            if abs(along) <= 0.08 \
                    and abs(math.degrees(heading_error)) <= 2.0 \
                    and speed <= self.settings.hold_enter_speed_mps:
                return self._finish_motion(state, speed, gear, step_s)
            if abs(along) > self.settings.dock_align_max_m or speed > 0.30:
                self.notes.append("精修摆正阶段结束，按当前位姿驻车")
                return self._finish_motion(state, speed, gear, step_s)
            # 按纵向误差选择前进或倒车修正：车位中心在前方(+u)时前进，
            # 已经越过中心时倒车；前进与倒车的航向修正符号相反。
            target_speed = self.settings.dock_align_speed_mps
            if along > 0.08:
                gear = "drive"
                target = -self.settings.dock_align_gain * heading_error
            else:
                gear = "reverse"
                target = self.settings.dock_align_gain * heading_error
            steering = self._apply_steering(target, step_s)
            throttle, brake = self.tracker.update(target_speed, speed, step_s)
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
    def _finish_motion(self, state: VehicleState, speed: float, gear: str,
                       step_s: float) -> Control:
        self.straighten_gear = gear
        if abs(self.steering) > 0.02 or speed > 0.06:
            if self.phase != "straighten":
                self.phase = "straighten"
                self.straighten_elapsed_s = 0.0
            return self._straighten_update(state, speed, step_s)
        self._enter_hold(state)
        return self._hold_output("驻车保持")

    def _straighten_update(self, state: VehicleState, speed: float,
                           step_s: float) -> Control:
        self.straighten_elapsed_s += step_s
        steering = self._apply_steering(0.0, step_s)
        throttle, brake = self.tracker.update(0.0, speed, step_s)
        if (abs(self.steering) <= 0.03 and speed <= 0.06) \
                or self.straighten_elapsed_s >= self.settings.straighten_time_s:
            self._enter_hold(state)
            return self._hold_output("驻车保持")
        return self._output(
            throttle, brake, steering, self.straighten_gear, "straighten",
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
        self.hold_brake = max(0.0, -self.tracker.pedal)
        if slot_distance > 1.0:
            self.notes.append(f"到位后车位中心距离 {slot_distance:.2f} m 偏大")
        if abs(heading_error) > 20.0:
            self.notes.append(f"到位后航向误差 {heading_error:+.1f}° 偏大")

    def _hold_update(self, speed: float, step_s: float) -> Control:
        self.hold_brake = min(
            self.settings.hold_brake, self.hold_brake + 1.0 * step_s
        )
        self.hold_phase_elapsed_s += step_s
        quiet = speed <= self.settings.quiet_speed_mps \
            and abs(self.accel_filtered) <= self.settings.quiet_accel_mps2
        self.hold_elapsed = self.hold_elapsed + step_s if quiet else 0.0
        if self.hold_elapsed >= self.settings.hold_time_s:
            self.done = True
        elif self.hold_phase_elapsed_s >= self.settings.hold_time_s + 2.0:
            slot_distance = math.hypot(
                self.state_x - self.center[0], self.state_y - self.center[1]
            )
            if slot_distance <= 1.0:
                self.done = True
        return self._hold_output("驻车保持")

    def _hold_output(self, phase: str) -> Control:
        return self._output(
            0.0, self.hold_brake, 0.0, "parking", "hold", phase, 0.0, 0.0,
        )

    # ------------------------------------------------------------ 通用控制
    def _timeout_output(self, step_s: float) -> Control:
        self.timeout = True
        self.timeout_brake = min(
            self.settings.timeout_brake_max,
            self.timeout_brake
            + self.settings.timeout_brake_ramp_per_s * step_s,
        )
        return self._output(
            0.0, self.timeout_brake, 0.0, "drive", "timeout", "超时",
            0.0, 0.0,
        )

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
        """低速起步加速度限幅：实测加速度超过阈值时叠加少量制动。

        平台静摩擦释放那一帧的冲击由最小可动扭矩决定，无法事后消除；
        这里主要压住释放后的持续加速，避免区间峰值继续升高。
        """
        limit = self.settings.launch_accel_governor_mps2
        if speed < 2.0 and self.accel_filtered > limit:
            brake = max(brake, min(0.4, (self.accel_filtered - limit) * 0.1))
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
            done=self.done, timeout=self.timeout,
            slot_id=self.slot.slot.id,
            left_blinker=blink and self.blinker_left,
            right_blinker=blink and not self.blinker_left,
        )
