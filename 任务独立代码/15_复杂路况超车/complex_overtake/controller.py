"""复杂路况超车（附件一 2.15）的参考路径、车道决策与跟踪控制。

场景为三条同向车道的直路：主车从低速车道出发，前方各车道都有慢车，
终点仍在低速车道。规则要求只能从最左侧高速车道超车，在低速车道
超越其他车辆视为违规。

控制流程：先在当前车道跟车；确认横移到高速车道的走廊内没有同向
车辆后，用三次 smoothstep 一次横移到位；在高速车道内超越所有邻近
的低速车道车辆，同时仍跟随高速车道内更慢的前车；回移走廊清空后，
再平滑回到终点所在车道。横向目标由“基础路径 + 横向偏移剖面”给出，
纵向根据规划横向位置上的前车净距跟随，油门和刹车交给 ``PedalTracker``。

平台路线如果本身已经包含变道（直线场景中相对首尾连线的最大横向
偏移超过 1.2 m），则直接跟踪路线，不再叠加偏移。
"""

import math
from dataclasses import dataclass, replace

from .drive import PedalTracker


def _point_xy(point) -> tuple[float, float]:
    """兼容 (x, y) 元组与 MetaCar Vector3/Vector2 两种坐标对象。"""
    try:
        return float(point[0]), float(point[1])
    except (TypeError, IndexError, KeyError):
        return float(point.x), float(point.y)


def _smoothstep(progress: float) -> float:
    """三次 smoothstep，两端一阶导数为 0。"""
    t = max(0.0, min(1.0, progress))
    return t * t * (3.0 - 2.0 * t)


@dataclass(frozen=True)
class ComplexOvertakeSettings:
    """复杂路况超车的可调参数，入口通过构造该对象修改。"""

    cruise_speed_kmh: float = 20.0             # 无阻碍时的巡航速度
    lane_width_m: float = 3.5                  # 车道宽度；用于横向判定和兜底横移量
    lane_change_length_m: float = 32.0         # 一次横移（可跨多条车道）的纵向距离
    lookahead_min_m: float = 2.4               # 纯跟踪最小前视距离
    lookahead_speed_gain_s: float = 0.65       # 前视距离随车速增加的比例
    lookahead_max_m: float = 4.5               # 前视距离上限
    wheelbase_m: float = 2.7                   # 主车轴距，用于曲率换算
    wheel_angle_per_steer_rad: float = 0.70    # 方向盘 ±1 对应的前轮转角
    max_steering: float = 0.95                 # 下发方向盘的绝对值上限
    steering_slew_per_s: float = 3.0           # 方向盘变化率上限
    curve_lateral_accel_mps2: float = 1.2      # 弯道允许的横向加速度
    min_curve_speed_mps: float = 1.0           # 弯道目标速度下限
    curve_preview_s: float = 2.0               # 曲率前视时间
    curve_preview_min_m: float = 8.0           # 曲率前视距离下限
    finish_zone_m: float = 24.0                # 终点前主动降速区
    finish_speed_mps: float = 1.5              # 终点附近保底前进速度
    finish_decel_mps2: float = 0.7             # 终点降速区的规划减速度
    stop_margin_m: float = 0.10                # 终点速度包络留出的余量
    finish_done_m: float = 1.0                 # 越过终点该距离后制动
    stop_brake_max: float = 0.12               # 越过终点后的制动力上限
    stop_brake_ramp_per_s: float = 0.5         # 越过终点后制动力上升率
    target_drop_rate_mps2: float = 1.2         # 目标车速最大下降率
    target_rise_rate_mps2: float = 1.0         # 目标车速最大上升率
    time_limit_s: float = 200.0                # 单项时限

    # ---------------------------------------------------------------- 超车决策
    trigger_center_gap_m: float = 55.0         # 同车道前车中心距小于该值才考虑超车
    min_speed_gain_mps: float = 0.8            # 前车至少慢这么多才值得超车
    same_lane_half_width_m: float = 1.9        # 同车道横向判定半宽
    target_lane_half_width_m: float = 1.9      # 目标高速车道的横向判定半宽
    side_clearance_margin_m: float = 0.60      # 并排时的额外横向安全余量
    shift_corridor_back_m: float = 5.0         # 横移前检查后方的纵向距离
    shift_corridor_ahead_m: float = 7.0        # 目标车道内允许的最小纵向净空
    target_lane_min_gap_m: float = 7.0         # 目标车道内不允许变道的纵向净空
    return_lead_min_gap_m: float = 7.0         # 强制返回时允许的最小前车净距
    pass_clearance_m: float = 6.0              # 超越触发超车的前车后，回移所需的净距
    low_lane_pass_gap_m: float = 12.0          # 低速车道内距其他车辆小于该值就开始限速
    low_lane_pass_margin_mps: float = 0.6      # 低速车道跟车时低于前车速度的余量
    min_return_length_m: float = 3.5           # 回移段的最短纵向距离
    min_return_length_per_lateral_m: float = 3.0  # 每米横向偏移所需的最短回移距离
    follow_desired_gap_m: float = 9.0          # 跟车目标车身净距
    follow_min_gap_m: float = 5.0              # 评分下限 5 m
    gap_gain: float = 0.8                      # 间距误差到速度补偿的增益，1/s
    min_overtake_remaining_m: float = 110.0    # 剩余距离不足时不开始超车
    pass_retry_cooldown_s: float = 3.0         # 两次超车尝试之间的最小间隔
    max_left_lanes: int = 3                    # 最多允许跨越的车道数

    def __post_init__(self) -> None:
        if not 0.0 < self.cruise_speed_kmh < 60.0:
            raise ValueError("巡航速度应大于 0 且低于默认限速 60 km/h。")
        if not 2.5 <= self.lane_width_m <= 4.5:
            raise ValueError("车道宽度应在 2.5~4.5 m 内。")
        if not 20.0 <= self.lane_change_length_m <= 55.0:
            raise ValueError("跨车道横移的纵向距离应在 20~55 m 内。")
        if not 0.0 < self.lookahead_min_m < self.lookahead_max_m:
            raise ValueError("前视距离应满足 0 < 最小值 < 最大值。")
        if not 0.0 < self.wheelbase_m <= 6.0:
            raise ValueError("轴距应在 (0, 6] m 内。")
        if not 0.0 < self.wheel_angle_per_steer_rad <= 1.2:
            raise ValueError("方向盘到前轮转角的比例应在 (0, 1.2] 内。")
        if not 0.0 < self.max_steering <= 1.0:
            raise ValueError("方向盘上限应在 (0, 1] 内。")
        if not 0.0 < self.steering_slew_per_s:
            raise ValueError("方向盘变化率应大于 0。")
        if not 0.0 < self.curve_lateral_accel_mps2 <= 3.0:
            raise ValueError("弯道横向加速度应在 (0, 3] m/s² 内。")
        if not 0.0 <= self.min_curve_speed_mps < self.cruise_speed_mps:
            raise ValueError("弯道最低速度应在 [0, 巡航速度) 内。")
        if not 0.0 <= self.finish_speed_mps < self.cruise_speed_mps:
            raise ValueError("终点保底速度应在 [0, 巡航速度) 内。")
        if not 0.0 < self.finish_decel_mps2 <= 3.0:
            raise ValueError("终点规划减速度应在 (0, 3] m/s² 内。")
        if not 0.0 < self.finish_zone_m:
            raise ValueError("终点降速区应大于 0。")
        if not 0.0 <= self.stop_margin_m < self.finish_zone_m:
            raise ValueError("终点速度包络余量应在 [0, 降速区) 内。")
        needed_zone = (self.cruise_speed_mps ** 2 / (2.0 * self.finish_decel_mps2)
                       + self.stop_margin_m)
        if self.finish_zone_m + 1e-9 < needed_zone:
            raise ValueError(
                f"终点降速区应不小于 {needed_zone:.1f} m，以保证目标车速连续。"
            )
        if not 0.0 < self.finish_done_m <= 5.0:
            raise ValueError("越过终点的制动距离应在 (0, 5] m 内。")
        if not 0.0 < self.stop_brake_max <= 0.5:
            raise ValueError("终点驻车制动力上限应在 (0, 0.5] 内。")
        if not 0.0 < self.stop_brake_ramp_per_s:
            raise ValueError("终点驻车制动力上升率应大于 0。")
        if not (0.0 < self.target_drop_rate_mps2
                and 0.0 < self.target_rise_rate_mps2):
            raise ValueError("目标车速的升降率应大于 0。")
        if not 0.0 < self.time_limit_s <= 200.0:
            raise ValueError("复杂路况超车单项时限应大于 0 且不超过 200 s。")
        if not 30.0 <= self.trigger_center_gap_m <= 90.0:
            raise ValueError("超车触发距离应在 30~90 m 内。")
        if not 0.1 <= self.min_speed_gain_mps < self.cruise_speed_mps:
            raise ValueError("超车所需速度差应在 [0.1, 巡航速度) 内。")
        if not 1.2 <= self.same_lane_half_width_m <= 2.5:
            raise ValueError("同车道横向判定半宽应在 1.2~2.5 m 内。")
        if not 1.2 <= self.target_lane_half_width_m <= 2.5:
            raise ValueError("目标车道横向判定半宽应在 1.2~2.5 m 内。")
        if not 0.2 <= self.side_clearance_margin_m <= 1.2:
            raise ValueError("并排横向安全余量应在 0.2~1.2 m 内。")
        if not 2.0 <= self.shift_corridor_back_m <= 12.0:
            raise ValueError("横移后方检查距离应在 2~12 m 内。")
        if not 3.0 <= self.shift_corridor_ahead_m <= 15.0:
            raise ValueError("目标车道纵向净空应在 3~15 m 内。")
        if not 3.0 <= self.target_lane_min_gap_m <= 15.0:
            raise ValueError("目标车道最小纵向净空应在 3~15 m 内。")
        if not 4.0 <= self.return_lead_min_gap_m <= 15.0:
            raise ValueError("强制返回的最小前车净距应在 4~15 m 内。")
        if not 5.0 <= self.low_lane_pass_gap_m <= 25.0:
            raise ValueError("低速车道限速距离应在 5~25 m 内。")
        if not 2.0 <= self.pass_clearance_m <= 20.0:
            raise ValueError("超越目标后的净距应在 2~20 m 内。")
        if not 0.2 <= self.low_lane_pass_margin_mps <= 2.0:
            raise ValueError("低速车道跟车速度余量应在 0.2~2 m/s 内。")
        if not 3.0 <= self.follow_min_gap_m < self.follow_desired_gap_m <= 20.0:
            raise ValueError("目标净距应大于评分下限且不超过 20 m。")
        if not 0.0 < self.gap_gain <= 3.0:
            raise ValueError("间距增益应在 (0, 3] 内。")
        if not 60.0 <= self.min_overtake_remaining_m <= 180.0:
            raise ValueError("开始超车所需剩余距离应在 60~180 m 内。")
        if not 0.0 <= self.pass_retry_cooldown_s <= 10.0:
            raise ValueError("超车重试间隔应在 0~10 s 内。")
        if not 1 <= self.max_left_lanes <= 4:
            raise ValueError("最多跨越车道数应在 1~4 之间。")
        if not 2.0 <= self.min_return_length_m <= self.lane_change_length_m:
            raise ValueError("最短回移距离应在 2 m 到变道长度之间。")
        if not 2.0 <= self.min_return_length_per_lateral_m <= 6.0:
            raise ValueError("每米横向偏移所需的最短回移距离应在 2~6 m 内。")

    @property
    def cruise_speed_mps(self) -> float:
        return self.cruise_speed_kmh / 3.6


@dataclass(frozen=True)
class VehicleState:
    """主车状态，坐标单位为米，航向为数学正方向（逆时针）弧度。"""

    x: float
    y: float
    yaw_rad: float
    speed_mps: float
    length_m: float = 4.6
    width_m: float = 1.8


@dataclass(frozen=True)
class ObservedVehicle:
    """障碍车辆，坐标和速度均为米、米每秒。"""

    id: int
    x: float
    y: float
    yaw_rad: float
    vx_mps: float
    vy_mps: float
    length_m: float
    width_m: float


@dataclass(frozen=True)
class Projection:
    station_m: float
    lateral_m: float
    heading_rad: float
    distance_m: float


@dataclass(frozen=True)
class Control:
    throttle: float
    brake: float
    steering: float           # MetaCar 约定：负数向左、正数向右
    left_blinker: bool
    right_blinker: bool
    stage: str
    remaining_m: float
    lateral_m: float
    offset_m: float
    lead_gap_m: float | None
    lead_speed_mps: float | None
    target_speed_mps: float
    curvature_1pm: float
    phase: str
    high_speed_lead_gap_m: float | None = None


@dataclass(frozen=True)
class _Lead:
    vehicle: ObservedVehicle
    station_m: float
    lateral_m: float
    center_gap_m: float
    bumper_gap_m: float
    forward_speed_mps: float


class PolylinePath:
    """折线参考路径：投影、按弧长取点、前方最大曲率与区间裁剪。"""

    _MIN_POINT_SPACING_M = 1e-3
    _MIN_LENGTH_M = 0.5

    def __init__(self, points, name: str = "参考路径") -> None:
        cleaned: list[tuple[float, float]] = []
        for point in points:
            try:
                x, y = _point_xy(point)
            except (TypeError, IndexError, ValueError, AttributeError) as exc:
                raise ValueError("路径点应包含数值 x、y 坐标。") from exc
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError("路径点包含非有限坐标。")
            if cleaned and math.hypot(x - cleaned[-1][0], y - cleaned[-1][1]) \
                    < self._MIN_POINT_SPACING_M:
                continue
            cleaned.append((x, y))
        if len(cleaned) < 2:
            raise ValueError("参考路径至少需要两个不同点。")

        self.name = name
        self.points = tuple(cleaned)
        self._dx: list[float] = []
        self._dy: list[float] = []
        self._segment_length: list[float] = []
        self._cumulative: list[float] = [0.0]
        for (x0, y0), (x1, y1) in zip(self.points, self.points[1:]):
            length = math.hypot(x1 - x0, y1 - y0)
            self._dx.append((x1 - x0) / length)
            self._dy.append((y1 - y0) / length)
            self._segment_length.append(length)
            self._cumulative.append(self._cumulative[-1] + length)

        self.length_m = self._cumulative[-1]
        if self.length_m < self._MIN_LENGTH_M:
            raise ValueError("参考路径长度不足，请检查场景坐标。")

        self._vertex_curvature: list[float] = [0.0] * len(self.points)
        for index in range(1, len(self.points) - 1):
            previous = math.atan2(self._dy[index - 1], self._dx[index - 1])
            following = math.atan2(self._dy[index], self._dx[index])
            turn = math.remainder(following - previous, math.tau)
            distance = 0.5 * (self._segment_length[index - 1]
                              + self._segment_length[index])
            self._vertex_curvature[index] = turn / max(distance, 1e-3)

    # ------------------------------------------------------------------ 投影
    def project(self, x: float, y: float,
                hint_station: float | None = None) -> Projection:
        """把位置投影到最近线段；拐角附近用上一帧弧长消歧。"""
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("投影位置包含非有限坐标。")
        candidates: list[Projection] = []
        nearest_distance = math.inf
        for index, (x0, y0) in enumerate(self.points[:-1]):
            ux, uy = self._dx[index], self._dy[index]
            segment_length = self._segment_length[index]
            along = (x - x0) * ux + (y - y0) * uy
            along = max(0.0, min(segment_length, along))
            px, py = x0 + along * ux, y0 + along * uy
            distance = math.hypot(x - px, y - py)
            nearest_distance = min(nearest_distance, distance)
            candidates.append(Projection(
                station_m=self._cumulative[index] + along,
                lateral_m=ux * (y - y0) - uy * (x - x0),
                heading_rad=math.atan2(uy, ux),
                distance_m=distance,
            ))

        tolerance = nearest_distance + 0.05
        usable = [item for item in candidates if item.distance_m <= tolerance]
        if hint_station is not None:
            return min(usable, key=lambda item: abs(item.station_m - hint_station))
        return min(usable, key=lambda item: item.distance_m)

    # -------------------------------------------------------------- 按弧长取点
    def point_at(self, station_m: float) -> tuple[float, float, float]:
        """返回给定累计弧长处的 (x, y, 切向航向)。"""
        if not math.isfinite(station_m):
            raise ValueError("弧长必须是有限数值。")
        station = max(0.0, min(self.length_m, station_m))
        index = self._segment_index(station)
        along = station - self._cumulative[index]
        x0, y0 = self.points[index]
        return (
            x0 + along * self._dx[index],
            y0 + along * self._dy[index],
            math.atan2(self._dy[index], self._dx[index]),
        )

    def _segment_index(self, station_m: float) -> int:
        low, high = 0, len(self._segment_length) - 1
        while low < high:
            middle = (low + high + 1) // 2
            if self._cumulative[middle] <= station_m:
                low = middle
            else:
                high = middle - 1
        return low

    def curvature_ahead(self, station_m: float, distance_m: float) -> float:
        """返回 [station, station+distance] 区间内的最大绝对曲率。"""
        if distance_m <= 0.0:
            return 0.0
        start = max(0.0, station_m)
        end = min(self.length_m, station_m + distance_m)
        peak = 0.0
        for index in range(1, len(self.points) - 1):
            vertex_station = self._cumulative[index]
            if start <= vertex_station <= end:
                peak = max(peak, abs(self._vertex_curvature[index]))
        return peak

    def slice_stations_raw(self, start_m: float, end_m: float) -> "PolylinePath":
        """按弧长区间裁剪，保留原路线顶点，供后续拐角圆角化使用。"""
        start = max(0.0, min(self.length_m, start_m))
        end = max(0.0, min(self.length_m, end_m))
        if end - start < self._MIN_LENGTH_M:
            raise ValueError("裁剪后的参考路径过短。")
        samples = [self.point_at(start)[:2]]
        for index in range(1, len(self.points) - 1):
            station = self._cumulative[index]
            if start + 1e-6 < station < end - 1e-6:
                samples.append(self.points[index])
        samples.append(self.point_at(end)[:2])
        return PolylinePath(samples, f"{self.name}（裁剪）")

    def max_abs_turn(self) -> float:
        peak = 0.0
        for index in range(1, len(self.points) - 1):
            before = self.points[index - 1]
            corner = self.points[index]
            after = self.points[index + 1]
            in_length = math.hypot(corner[0] - before[0], corner[1] - before[1])
            out_length = math.hypot(after[0] - corner[0], after[1] - corner[1])
            if min(in_length, out_length) < 1e-3:
                continue
            in_heading = math.atan2(corner[1] - before[1], corner[0] - before[0])
            out_heading = math.atan2(after[1] - corner[1], after[0] - corner[0])
            peak = max(peak, abs(math.remainder(out_heading - in_heading, math.tau)))
        return peak

    def simplify_collinear(self, distance_tol_m: float = 0.02) -> "PolylinePath":
        """去掉直线上冗余的中间点，保留真正改变方向的顶点。"""
        if not (math.isfinite(distance_tol_m) and distance_tol_m >= 0.0):
            raise ValueError("共线简化容差应为非负有限米数。")
        if len(self.points) < 3:
            return self
        kept: list[tuple[float, float]] = [self.points[0]]
        for index in range(1, len(self.points) - 1):
            ax, ay = kept[-1]
            bx, by = self.points[index]
            cx, cy = self.points[index + 1]
            acx, acy = cx - ax, cy - ay
            chord = math.hypot(acx, acy)
            if chord < 1e-6:
                continue
            abx, aby = bx - ax, by - ay
            distance = abs(abx * acy - aby * acx) / chord
            projection = (abx * acx + aby * acy) / (chord * chord)
            if distance <= distance_tol_m and 0.0 < projection < 1.0:
                continue
            kept.append((bx, by))
        kept.append(self.points[-1])
        return PolylinePath(kept, self.name)

    def fillet_corners(self, radius_m: float,
                       min_turn_rad: float = math.radians(25.0)) -> "PolylinePath":
        """把折线的急转弯顶点替换成半径 ``radius_m`` 的相切圆弧。"""
        if not (math.isfinite(radius_m) and 0.2 <= radius_m <= 200.0):
            raise ValueError("圆角半径应在 0.2~200 m 内。")
        if len(self.points) < 3:
            return self

        turns = [0.0] * len(self.points)
        for index in range(1, len(self.points) - 1):
            before, corner, after = (
                self.points[index - 1], self.points[index], self.points[index + 1]
            )
            in_length = math.hypot(corner[0] - before[0], corner[1] - before[1])
            out_length = math.hypot(after[0] - corner[0], after[1] - corner[1])
            if min(in_length, out_length) < 1e-3:
                continue
            cross = ((corner[0] - before[0]) * (after[1] - corner[1])
                     - (corner[1] - before[1]) * (after[0] - corner[0]))
            dot = ((corner[0] - before[0]) * (after[0] - corner[0])
                   + (corner[1] - before[1]) * (after[1] - corner[1]))
            turns[index] = math.atan2(cross, dot)
        sharp = [abs(turn) >= min_turn_rad for turn in turns]

        points: list[tuple[float, float]] = [self.points[0]]
        for index in range(1, len(self.points) - 1):
            before = self.points[index - 1]
            corner = self.points[index]
            after = self.points[index + 1]
            in_length = math.hypot(corner[0] - before[0], corner[1] - before[1])
            out_length = math.hypot(after[0] - corner[0], after[1] - corner[1])
            if in_length < 1e-3 or out_length < 1e-3:
                continue
            in_x, in_y = (corner[0] - before[0]) / in_length, \
                (corner[1] - before[1]) / in_length
            out_x, out_y = (after[0] - corner[0]) / out_length, \
                (after[1] - corner[1]) / out_length
            turn = turns[index]
            if not sharp[index]:
                points.append(corner)
                continue
            if abs(turn) >= math.radians(160.0):
                points.append(corner)
                continue

            tangent = radius_m * math.tan(abs(turn) / 2.0)
            in_limit = 0.45 if sharp[index - 1] else 0.95
            out_limit = 0.45 if sharp[index + 1] else 0.95
            max_tangent = min(in_length * in_limit, out_length * out_limit)
            if tangent > max_tangent:
                tangent = max_tangent
            if tangent < 0.05:
                points.append(corner)
                continue
            effective_radius = tangent / math.tan(abs(turn) / 2.0)
            sign = 1.0 if turn > 0.0 else -1.0
            t1 = (corner[0] - tangent * in_x, corner[1] - tangent * in_y)
            t2 = (corner[0] + tangent * out_x, corner[1] + tangent * out_y)
            center = (t1[0] + sign * effective_radius * -in_y,
                      t1[1] + sign * effective_radius * in_x)
            start_angle = math.atan2(t1[1] - center[1], t1[0] - center[0])
            end_angle = math.atan2(t2[1] - center[1], t2[0] - center[0])
            sweep = math.remainder(end_angle - start_angle, math.tau)
            if sign > 0.0 and sweep < 0.0:
                sweep += math.tau
            if sign < 0.0 and sweep > 0.0:
                sweep -= math.tau
            if abs(sweep) > math.pi:
                points.append(corner)
                continue

            points.append(t1)
            arc_steps = max(4, int(abs(sweep) * effective_radius / 0.25))
            for step in range(1, arc_steps + 1):
                angle = start_angle + sweep * step / arc_steps
                points.append((
                    center[0] + effective_radius * math.cos(angle),
                    center[1] + effective_radius * math.sin(angle),
                ))
            points.append(t2)
        points.append(self.points[-1])
        return PolylinePath(points, f"{self.name}（圆角）")

    # -------------------------------------------------------------- 路径构造
    @classmethod
    def from_route(cls, route_points, start: tuple[float, float],
                   end: tuple[float, float],
                   fillet_radius_m: float | None = 5.0) -> "PolylinePath":
        """用平台路线构造起点到终点的参考路径。

        平台路线可能覆盖整张地图或方向相反，因此先按起终点投影裁剪，再检查
        起点是否离路线过远。路线按 3~5 m 间隔采样时，弯道可能只剩一个尖锐
        顶点；``fillet_radius_m`` 不为 None 时用相切圆弧补出转弯段。
        """
        raw = []
        for point in route_points or ():
            try:
                raw.append(_point_xy(point))
            except (TypeError, IndexError, ValueError, AttributeError) as exc:
                raise ValueError("平台路线点应包含数值 x、y 坐标。") from exc
        if len(raw) < 2:
            raise ValueError("平台路线点不足。")

        path = cls(raw, "平台路线")

        def near(a, b):
            return math.hypot(a[0] - b[0], a[1] - b[1]) <= 1.0

        if near(start, raw[0]) and near(end, raw[-1]):
            trimmed = path
        elif near(start, raw[-1]) and near(end, raw[0]):
            trimmed = cls(list(reversed(raw)), "平台路线（反向）")
        else:
            start_projection = path.project(*start)
            end_projection = path.project(*end)
            if end_projection.station_m - start_projection.station_m < 1.0:
                reversed_path = cls(list(reversed(raw)), "平台路线（反向）")
                reversed_start = reversed_path.project(*start)
                reversed_end = reversed_path.project(*end)
                if (reversed_end.station_m - reversed_start.station_m
                        > end_projection.station_m - start_projection.station_m):
                    path = reversed_path
                    start_projection = reversed_start
                    end_projection = reversed_end

            if abs(start_projection.lateral_m) > 8.0:
                raise ValueError("起点偏离平台路线超过 8 m。")
            if abs(end_projection.lateral_m) > 8.0:
                raise ValueError("终点偏离平台路线超过 8 m。")
            if end_projection.station_m - start_projection.station_m < 1.0:
                raise ValueError("平台路线在起点和终点之间的长度不足。")

            trimmed = path.slice_stations_raw(
                start_projection.station_m, end_projection.station_m
            )
        trimmed = trimmed.simplify_collinear()
        if trimmed.max_abs_turn() >= math.radians(160.0):
            raise ValueError("平台路线包含接近 180° 的发卡尖角，无法作为参考线。")
        if fillet_radius_m is not None:
            trimmed = trimmed.fillet_corners(fillet_radius_m)
        last_x, last_y = trimmed.points[-1]
        end_distance = math.hypot(end[0] - last_x, end[1] - last_y)
        if 0.05 < end_distance <= 8.0:
            trimmed = cls(list(trimmed.points) + [end], "平台路线（含终点）")
        return trimmed


def route_has_lane_change(path: PolylinePath,
                          min_lateral_m: float = 1.2) -> bool:
    """判断平台路线本身是否已经包含一次横向变道。

    直线场景中，原车道中心线到首尾连线的横向偏差应接近 0；路线若已经为
    超车绕行，则会向**左**偏出约一个车道宽。只看向左的正横向偏移，避免
    把终点前向右并回低速车道的路线误判成超车路线。首尾切向夹角明显变化
    说明路线在转弯而不是变道，此时仍按“路线是某条车道中心线”处理。
    """
    if len(path.points) < 3 or path.length_m < 20.0:
        return False
    x0, y0 = path.points[0]
    x1, y1 = path.points[-1]
    if math.hypot(x1 - x0, y1 - y0) < 10.0:
        return False
    _, _, first_heading = path.point_at(0.0)
    ux, uy = math.cos(first_heading), math.sin(first_heading)
    max_left = max(
        ux * (y - y0) - uy * (x - x0) for x, y in path.points
    )
    if max_left <= min_lateral_m:
        return False
    _, _, last_heading = path.point_at(path.length_m)
    heading_change = abs(math.remainder(last_heading - first_heading, math.tau))
    return heading_change <= math.radians(15.0)


def _half_extent(length_m: float, width_m: float,
                 relative_yaw_rad: float) -> float:
    cosine, sine = abs(math.cos(relative_yaw_rad)), abs(math.sin(relative_yaw_rad))
    return (cosine * length_m + sine * width_m) / 2.0


class _LeadTracker:
    """按车辆 ID 平滑估计前车速度，并记录首次出现时间。"""

    def __init__(self) -> None:
        self.previous_id: int | None = None
        self.previous_station: float | None = None
        self.previous_time: float | None = None
        self.speed_est = 0.0
        self.first_seen: float | None = None

    def update(self, lead: _Lead | None, elapsed_s: float) -> _Lead | None:
        if lead is None:
            self.previous_id = None
            self.previous_station = None
            self.previous_time = None
            self.speed_est = 0.0
            self.first_seen = None
            return None
        if self.first_seen is None:
            self.first_seen = elapsed_s
        dt = None if self.previous_time is None \
            else elapsed_s - self.previous_time
        if lead.vehicle.id == self.previous_id and dt is not None \
                and 0.0 < dt <= 0.5 and self.previous_station is not None:
            sample = (lead.station_m - self.previous_station) / dt
            sample = max(-1.0, min(20.0, sample))
            self.speed_est += 0.2 * (sample - self.speed_est)
        else:
            self.speed_est = lead.forward_speed_mps
        self.previous_id = lead.vehicle.id
        self.previous_station = lead.station_m
        self.previous_time = elapsed_s
        estimated = max(0.0, lead.forward_speed_mps, self.speed_est)
        return replace(lead, forward_speed_mps=estimated)


class ComplexOvertakeController:
    """复杂路况超车：跨车道横移剖面 + 纯跟踪 + 净距自适应巡航。

    车辆先在当前低速车道跟车；确认左侧高速车道及其间的车道在横移
    走廊内无车后，一次平滑横移到高速车道，在高速车道内完成超越。
    高速车道内仍需跟随更慢的前车，不允许从右侧低速车道超车。低速
    车道前方的车辆清空、并且回移走廊安全后，再回到终点所在车道。
    """

    _ACCEL_FILTER_RATE = 0.25
    _STAGE_FOLLOW = "跟车"
    _STAGE_SHIFT_OUT = "变道"
    _STAGE_PASS = "超车"
    _STAGE_RETURN = "返回"

    def __init__(self, path: PolylinePath, settings: ComplexOvertakeSettings,
                 pass_offset_m: float = 0.0, return_offset_m: float = 0.0,
                 start_offset_m: float = 0.0,
                 auto_lane_offset: bool = True) -> None:
        self.path = path
        self.settings = settings
        self.auto_lane_offset = auto_lane_offset
        self.start_offset_m = start_offset_m if auto_lane_offset else 0.0
        self.pass_offset_m = max(0.0, pass_offset_m) if auto_lane_offset else 0.0
        self.return_offset_m = return_offset_m if auto_lane_offset else 0.0
        self.tracker = PedalTracker()
        self.steering = 0.0
        self.last_station: float | None = None
        self.last_speed = 0.0
        self.accel_filtered = 0.0
        self.finish_brake = 0.0
        self.timeout_brake = 0.0
        self.previous_target_speed: float | None = None

        self.stage = self._STAGE_FOLLOW
        self.shift_out_start: float | None = None
        self.shift_back_start: float | None = None
        self.shift_back_length = settings.lane_change_length_m
        self.lead: _Lead | None = None
        self.high_speed_lead: _Lead | None = None
        self.path_blocker: _Lead | None = None
        self.ego_lead_tracker = _LeadTracker()
        self.high_speed_lead_tracker = _LeadTracker()
        self.ego_length = 4.6
        self.ego_width = 1.8
        self.pass_started_s: float | None = None
        self.pass_finished_s: float | None = None
        self.pass_target_id: int | None = None
        self.tracker_emergency_decel: float | None = None
        self.low_lane_cap_mps: float | None = None
        self.shift_hazard_speed_mps: float | None = None

    # ------------------------------------------------------------------ 主循环
    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               obstacles: tuple[ObservedVehicle, ...] = ()) -> Control:
        if not all(math.isfinite(v) for v in (
            state.x, state.y, state.yaw_rad, state.speed_mps,
            state.length_m, state.width_m, elapsed_s, step_s,
        )):
            raise ValueError("收到无效的车辆位置、航向、速度或仿真时间。")
        if min(state.length_m, state.width_m) <= 0.0:
            raise ValueError("主车尺寸无效。")
        if step_s <= 0.0 or step_s > 1.0:
            raise ValueError("仿真步长应在 (0, 1] s 内。")

        self.ego_length, self.ego_width = state.length_m, state.width_m
        projection = self.path.project(state.x, state.y, self.last_station)
        self.last_station = projection.station_m
        remaining = self.path.length_m - projection.station_m
        if projection.station_m >= self.path.length_m - 0.05:
            end_x, end_y, end_heading = self.path.point_at(self.path.length_m)
            overshoot = ((state.x - end_x) * math.cos(end_heading)
                         + (state.y - end_y) * math.sin(end_heading))
            if overshoot > 0.0:
                remaining = -overshoot
        speed = abs(state.speed_mps)

        raw_accel = (speed - self.last_speed) / step_s
        self.accel_filtered += self._ACCEL_FILTER_RATE * (
            raw_accel - self.accel_filtered
        )
        self.last_speed = speed

        self.lead = self.ego_lead_tracker.update(
            self._select_lane_lead(
                projection.station_m, self.start_offset_m,
                self.settings.same_lane_half_width_m, obstacles,
            ),
            elapsed_s,
        )
        self.high_speed_lead = self.high_speed_lead_tracker.update(
            self._select_lane_lead(
                projection.station_m, self.pass_offset_m,
                self.settings.target_lane_half_width_m, obstacles,
            ),
            elapsed_s,
        )
        self._update_stage(projection.station_m, remaining, elapsed_s, obstacles)

        if elapsed_s >= self.settings.time_limit_s:
            self.timeout_brake = min(
                self.settings.stop_brake_max,
                self.timeout_brake + self.settings.stop_brake_ramp_per_s * step_s,
            )
            return self._control(0.0, self.timeout_brake, 0.0, remaining,
                                 projection, 0.0, 0.0, "超时")
        if remaining <= -self.settings.finish_done_m:
            self.finish_brake = min(
                self.settings.stop_brake_max,
                self.finish_brake + self.settings.stop_brake_ramp_per_s * step_s,
            )
            return self._control(0.0, self.finish_brake, 0.0, remaining,
                                 projection, 0.0, 0.0, "已越过终点")

        self.low_lane_cap_mps = self._low_lane_pass_cap(
            projection.station_m, obstacles
        )
        self.shift_hazard_speed_mps = self._side_hazard_speed(
            projection.station_m, obstacles
        )

        steering = self._steering_control(
            state, projection.station_m, speed, step_s
        )
        target_speed, curvature, phase = self._target_speed(
            projection.station_m, remaining, speed
        )
        target_speed = self._slew_target_speed(target_speed, step_s)
        throttle, brake = self.tracker.update(
            target_speed, speed, step_s, self.tracker_emergency_decel
        )
        offset = self._offset_at(projection.station_m)
        left_blinker = self.stage == self._STAGE_SHIFT_OUT
        right_blinker = self.stage == self._STAGE_RETURN
        return Control(
            throttle=throttle,
            brake=brake,
            steering=steering,
            left_blinker=left_blinker,
            right_blinker=right_blinker,
            stage=self.stage,
            remaining_m=remaining,
            lateral_m=projection.lateral_m,
            offset_m=offset,
            lead_gap_m=None if self.lead is None else self.lead.bumper_gap_m,
            lead_speed_mps=None if self.lead is None
            else self.lead.forward_speed_mps,
            target_speed_mps=target_speed,
            curvature_1pm=curvature,
            phase=phase,
            high_speed_lead_gap_m=None if self.high_speed_lead is None
            else self.high_speed_lead.bumper_gap_m,
        )

    # -------------------------------------------------------------- 超车状态机
    def _update_stage(self, station: float, remaining: float, elapsed: float,
                      obstacles: tuple[ObservedVehicle, ...]) -> None:
        self.path_blocker = self._select_path_blocker(station, obstacles)
        if not self.auto_lane_offset:
            return

        if self.stage == self._STAGE_FOLLOW:
            if self.lead is not None and self._should_start_pass(
                    station, remaining, self.lead, elapsed, obstacles):
                self._start_pass(station, elapsed)
        elif self.stage == self._STAGE_SHIFT_OUT:
            if station >= self.shift_out_start \
                    + self.settings.lane_change_length_m:
                self.stage = self._STAGE_PASS
            elif self._shift_abort_required(station, remaining, obstacles):
                self._start_return(station, remaining, abort=True)
        elif self.stage == self._STAGE_PASS:
            if abs(self.pass_offset_m - self.return_offset_m) < 0.5:
                return
            if self._should_start_return(station, remaining, obstacles):
                self._start_return(station, remaining)
        elif self.stage == self._STAGE_RETURN:
            if station >= self.shift_back_start + self.shift_back_length:
                self.stage = self._STAGE_FOLLOW
                self.pass_finished_s = elapsed

    def _should_start_pass(self, station: float, remaining: float, lead: _Lead,
                           elapsed: float,
                           obstacles: tuple[ObservedVehicle, ...]) -> bool:
        if remaining < self.settings.min_overtake_remaining_m:
            return False
        if not 0.2 < lead.center_gap_m <= self.settings.trigger_center_gap_m:
            return False
        if self.pass_finished_s is not None \
                and elapsed - self.pass_finished_s \
                < self.settings.pass_retry_cooldown_s:
            return False
        # 平台对脚本驱动车辆的速度字段可能恒为 0，前车速度需要位置差分。
        if self.ego_lead_tracker.first_seen is None \
                or elapsed - self.ego_lead_tracker.first_seen < 0.3:
            return False
        if lead.forward_speed_mps >= self.settings.cruise_speed_mps \
                - self.settings.min_speed_gain_mps:
            return False
        if self.pass_offset_m <= 0.5:
            return True
        return self._shift_corridor_clear(
            station, obstacles, 0.0, self.pass_offset_m,
            self.settings.lane_change_length_m,
        )

    def _start_pass(self, station: float, elapsed: float) -> None:
        self.pass_started_s = elapsed
        self.pass_target_id = None if self.lead is None \
            else self.lead.vehicle.id
        self.shift_out_start = station + 1.0
        self.shift_back_start = None
        self.shift_back_length = self.settings.lane_change_length_m
        if self.pass_offset_m <= 0.5:
            self.stage = self._STAGE_PASS
        else:
            self.stage = self._STAGE_SHIFT_OUT

    def _shift_abort_required(self, station: float, remaining: float,
                              obstacles: tuple[ObservedVehicle, ...]) -> bool:
        if remaining < self.settings.finish_zone_m \
                + self._min_return_distance() + 2.0:
            return True
        progress = (station - self.shift_out_start) \
            / self.settings.lane_change_length_m
        if progress >= 0.45:
            return False
        if not self._immediate_side_hazard(station, obstacles):
            return False
        length = self._abort_return_length(station, remaining)
        return self._shift_corridor_clear(
            station, obstacles, self._offset_at(station),
            self.return_offset_m, length,
        )

    def _should_start_return(self, station: float, remaining: float,
                             obstacles: tuple[ObservedVehicle, ...]) -> bool:
        if abs(self.pass_offset_m - self.return_offset_m) < 0.5:
            return False
        force_remaining = self.settings.finish_zone_m \
            + self._min_return_distance() + 2.0
        force = remaining <= force_remaining
        # 触发超车的那辆前车必须已经被甩开，否则回移就只是回到它后面，
        # 不构成任务要求的超车。其他低速车道车辆在更远处时，可以回到
        # 它们后面跟车，不要求全部超越。
        if not force and not self._pass_target_cleared(station, obstacles):
            return False
        length = self._return_length(remaining)
        if not self._shift_corridor_clear(
                station, obstacles, self._offset_at(station),
                self.return_offset_m, length):
            return False
        if force and self._nearest_lower_ahead_bumper(station, obstacles) \
                < self.settings.return_lead_min_gap_m:
            return False
        return True

    def _start_return(self, station: float, remaining: float,
                      abort: bool = False) -> None:
        self.stage = self._STAGE_RETURN
        self.shift_back_start = station + 1.0
        available = max(0.0, remaining - 1.0)
        if abort:
            preferred = self._abort_return_length(station, remaining)
        else:
            preferred = self.settings.lane_change_length_m
        self.shift_back_length = self._compressed_length(available, preferred)

    def _compressed_length(self, available: float, preferred: float) -> float:
        minimum = min(self.settings.min_return_length_m,
                      max(2.0, available))
        return min(
            self.settings.lane_change_length_m,
            max(minimum, min(preferred, available)),
        )

    def _return_length(self, remaining: float) -> float:
        available = max(0.0, remaining - 1.0)
        return self._compressed_length(
            available, self.settings.lane_change_length_m
        )

    def _abort_return_length(self, station: float, remaining: float) -> float:
        delta = abs(self._offset_at(station) - self.return_offset_m)
        preferred = max(
            self.settings.min_return_length_m,
            delta * self.settings.min_return_length_per_lateral_m,
        )
        return self._compressed_length(max(0.0, remaining - 1.0), preferred)

    def _min_return_distance(self, offset_m: float | None = None) -> float:
        offset = self.pass_offset_m if offset_m is None else offset_m
        delta = abs(offset - self.return_offset_m)
        return max(
            self.settings.min_return_length_m,
            delta * self.settings.min_return_length_per_lateral_m,
        )

    # ------------------------------------------------------------ 走廊与净距检查
    def _is_lower_lane(self, lateral_m: float) -> bool:
        """判断车辆是否位于高速车道右侧的低速/普通车道。"""
        if self.pass_offset_m <= 0.5:
            return lateral_m < -0.5 * self.settings.lane_width_m
        return lateral_m < self.pass_offset_m \
            - 0.5 * self.settings.lane_width_m

    def _in_high_speed_lane(self, station: float) -> bool:
        if self.pass_offset_m <= 0.5:
            return True
        return self._offset_at(station) \
            >= self.pass_offset_m - 0.5 * self.settings.lane_width_m

    def _shift_corridor_clear(self, station: float,
                              obstacles: tuple[ObservedVehicle, ...],
                              from_offset: float, target_offset: float,
                              length: float) -> bool:
        """检查一次横移走廊内是否与同向车辆冲突。

        - 目标车道内、主车前后邻近的车辆会阻止变道；
        - 中间车道按主车「穿过该车道的纵向位置」检查净空，而不是用
          整段横移长度，既避免并排碰撞，也不会为远处车辆错过窗口。
        """
        if abs(target_offset - from_offset) < 0.5:
            return True
        low = min(from_offset, target_offset)
        high = max(from_offset, target_offset)
        half_lane = 0.5 * self.settings.lane_width_m
        ego_extent = 0.5 * self.ego_length
        back = self.settings.shift_corridor_back_m

        for obj in obstacles:
            try:
                obj_station, obj_lateral = self._project_object(obj)
            except ValueError:
                continue
            heading = self.path.point_at(obj_station)[2]
            forward_speed = math.cos(heading) * obj.vx_mps \
                + math.sin(heading) * obj.vy_mps
            if forward_speed < -0.5:
                continue
            obj_extent = _half_extent(obj.length_m, obj.width_m,
                                      obj.yaw_rad - heading)
            bumper_gap = obj_station - station - ego_extent - obj_extent

            if abs(obj_lateral - target_offset) <= half_lane + 0.2:
                if -back <= bumper_gap <= self.settings.target_lane_min_gap_m:
                    return False
                continue
            if obj_lateral <= low + 0.2 * half_lane \
                    or obj_lateral >= high - 0.2 * half_lane:
                continue

            # 主车并不是走完整段横移才进入这条中间车道，而是在大约
            # (目标 lateral - 当前 lateral) / 总横移量 的位置穿过它。
            # 按这个「穿过点」检查前车距离，避免为了远处一辆中间车道
            # 车辆而错过整段回移窗口；若该车恰好就在穿过点附近，仍会
            # 被前方净空条件拦住。
            span = target_offset - from_offset
            unit = 0.0 if abs(span) < 1e-6 \
                else (obj_lateral - from_offset) / span
            unit = max(0.05, min(0.95, unit))
            crossing_distance = length * unit
            if -back <= bumper_gap \
                    <= crossing_distance + self.settings.shift_corridor_ahead_m:
                return False
        return True

    def _immediate_side_hazard(self, station: float,
                               obstacles: tuple[ObservedVehicle, ...]) -> bool:
        target = self.pass_offset_m if self.stage == self._STAGE_SHIFT_OUT \
            else self.return_offset_m
        for obj in obstacles:
            try:
                obj_station, obj_lateral = self._project_object(obj)
            except ValueError:
                continue
            gap = obj_station - station
            if not -3.0 <= gap <= 5.0:
                continue
            threshold = 0.5 * (self.ego_width + obj.width_m) \
                + self.settings.side_clearance_margin_m
            planned = self._offset_at(obj_station)
            if abs(obj_lateral - planned) < threshold \
                    or abs(obj_lateral - target) < threshold:
                return True
        return False

    def _side_hazard_speed(self, station: float,
                           obstacles: tuple[ObservedVehicle, ...]
                           ) -> float | None:
        if self.stage not in (self._STAGE_SHIFT_OUT, self._STAGE_RETURN):
            return None
        target = self.pass_offset_m if self.stage == self._STAGE_SHIFT_OUT \
            else self.return_offset_m
        half_lane = 0.5 * self.settings.lane_width_m
        cap: float | None = None
        for obj in obstacles:
            try:
                obj_station, obj_lateral = self._project_object(obj)
            except ValueError:
                continue
            heading = self.path.point_at(obj_station)[2]
            obj_speed = max(0.0, math.cos(heading) * obj.vx_mps
                            + math.sin(heading) * obj.vy_mps)
            obj_extent = _half_extent(obj.length_m, obj.width_m,
                                      obj.yaw_rad - heading)
            bumper = obj_station - station - 0.5 * self.ego_length - obj_extent
            if not -self.settings.shift_corridor_back_m <= bumper \
                    <= self.settings.target_lane_min_gap_m:
                continue
            threshold = 0.5 * (self.ego_width + obj.width_m) \
                + self.settings.side_clearance_margin_m
            if abs(obj_lateral - target) <= half_lane + 0.2 \
                    or abs(obj_lateral - self._offset_at(obj_station)) < threshold:
                limit = max(0.0, obj_speed - 0.5)
                cap = limit if cap is None else min(cap, limit)
        return cap

    def _pass_target_cleared(self, station: float,
                             obstacles: tuple[ObservedVehicle, ...]) -> bool:
        """触发超车的前车是否已经被甩开足够距离。

        只跟踪这一辆目标车，避免为了等待远处其他车道的车辆而错过回移
        窗口；并排和横移走廊的安全性由 ``_shift_corridor_clear`` 检查。
        """
        if self.pass_target_id is None:
            return True
        ego_extent = 0.5 * self.ego_length
        for obj in obstacles:
            if obj.id != self.pass_target_id:
                continue
            try:
                obj_station, _ = self._project_object(obj)
            except ValueError:
                return True
            heading = self.path.point_at(obj_station)[2]
            obj_extent = _half_extent(obj.length_m, obj.width_m,
                                      obj.yaw_rad - heading)
            bumper = obj_station - station - ego_extent - obj_extent
            return bumper < -self.settings.pass_clearance_m
        return True

    def _nearest_lower_ahead_bumper(self, station: float,
                                    obstacles: tuple[ObservedVehicle, ...]) -> float:
        ego_extent = 0.5 * self.ego_length
        nearest = math.inf
        for obj in obstacles:
            try:
                obj_station, obj_lateral = self._project_object(obj)
            except ValueError:
                continue
            if not self._is_lower_lane(obj_lateral):
                continue
            heading = self.path.point_at(obj_station)[2]
            obj_extent = _half_extent(obj.length_m, obj.width_m,
                                      obj.yaw_rad - heading)
            bumper = obj_station - station - ego_extent - obj_extent
            if bumper >= -0.5:
                nearest = min(nearest, bumper)
        return nearest

    # -------------------------------------------------------------- 前车识别
    def _project_object(self, obj: ObservedVehicle) -> tuple[float, float]:
        if not all(math.isfinite(v) for v in (
            obj.x, obj.y, obj.yaw_rad, obj.vx_mps, obj.vy_mps,
            obj.length_m, obj.width_m,
        )) or min(obj.length_m, obj.width_m) <= 0.0:
            raise ValueError("障碍车辆数据无效。")
        projection = self.path.project(obj.x, obj.y)
        if projection.station_m >= self.path.length_m - 0.05:
            end_x, end_y, end_heading = self.path.point_at(self.path.length_m)
            overshoot = ((obj.x - end_x) * math.cos(end_heading)
                         + (obj.y - end_y) * math.sin(end_heading))
            # 已驶过参考路径终点的车辆会被投影到终点并“停”在那里，
            # 不能当成终点前的前车，否则会在终点前无谓制动。
            if overshoot > 1.0:
                raise ValueError("障碍车辆已越过参考路径终点。")
        return projection.station_m, projection.lateral_m

    def _select_lane_lead(self, station: float, lane_offset: float,
                          half_width_m: float,
                          obstacles: tuple[ObservedVehicle, ...]) -> _Lead | None:
        nearest: _Lead | None = None
        ego_extent = 0.5 * self.ego_length
        for obj in obstacles:
            try:
                obj_station, obj_lateral = self._project_object(obj)
            except ValueError:
                continue
            center_gap = obj_station - station
            if center_gap <= 0.2 or center_gap > 70.0:
                continue
            if abs(obj_lateral - lane_offset) > half_width_m:
                continue
            heading = self.path.point_at(obj_station)[2]
            forward_speed = math.cos(heading) * obj.vx_mps \
                + math.sin(heading) * obj.vy_mps
            if forward_speed < -0.5:
                continue
            lead_extent = _half_extent(obj.length_m, obj.width_m,
                                       obj.yaw_rad - heading)
            candidate = _Lead(
                vehicle=obj,
                station_m=obj_station,
                lateral_m=obj_lateral,
                center_gap_m=center_gap,
                bumper_gap_m=center_gap - ego_extent - lead_extent,
                forward_speed_mps=max(0.0, forward_speed),
            )
            if nearest is None or candidate.center_gap_m < nearest.center_gap_m:
                nearest = candidate
        return nearest

    def _select_path_blocker(self, station: float,
                             obstacles: tuple[ObservedVehicle, ...]) -> _Lead | None:
        """选取当前规划横向位置上、会影响纵向安全的前车。"""
        nearest: _Lead | None = None
        ego_extent = 0.5 * self.ego_length
        for obj in obstacles:
            try:
                obj_station, obj_lateral = self._project_object(obj)
            except ValueError:
                continue
            gap = obj_station - station
            if gap <= 0.2 or gap > 55.0:
                continue
            planned_offset = self._offset_at(obj_station)
            lateral_limit = 0.5 * (self.ego_width + obj.width_m) + 0.35
            if abs(obj_lateral - planned_offset) > lateral_limit:
                continue
            heading = self.path.point_at(obj_station)[2]
            forward_speed = math.cos(heading) * obj.vx_mps \
                + math.sin(heading) * obj.vy_mps
            if forward_speed < -0.5:
                continue
            obj_extent = _half_extent(obj.length_m, obj.width_m,
                                      obj.yaw_rad - heading)
            candidate = _Lead(
                vehicle=obj,
                station_m=obj_station,
                lateral_m=obj_lateral,
                center_gap_m=gap,
                bumper_gap_m=gap - ego_extent - obj_extent,
                forward_speed_mps=max(0.0, forward_speed),
            )
            if nearest is None or candidate.center_gap_m < nearest.center_gap_m:
                nearest = candidate
        return nearest

    def _low_lane_pass_cap(self, station: float,
                           obstacles: tuple[ObservedVehicle, ...]
                           ) -> float | None:
        """未进入高速车道时，不允许在低速车道内超越其他车辆。

        用前方其他车道车辆的速度作为目标车速上限；若本车道前车更慢，
        ``path_blocker`` 会给出更低的跟随目标，两者取小即可。
        """
        if not self.auto_lane_offset or self._in_high_speed_lane(station):
            return None
        cap: float | None = None
        ego_extent = 0.5 * self.ego_length
        lane_width = self.settings.lane_width_m
        current_offset = self._offset_at(station)
        lane_low = min(self.start_offset_m, self.pass_offset_m,
                       self.return_offset_m) - lane_width
        lane_high = max(self.start_offset_m, self.pass_offset_m,
                        self.return_offset_m) + lane_width
        for obj in obstacles:
            try:
                obj_station, obj_lateral = self._project_object(obj)
            except ValueError:
                continue
            if abs(obj_lateral - current_offset) \
                    <= self.settings.same_lane_half_width_m:
                continue
            if not lane_low < obj_lateral < lane_high:
                continue
            gap = obj_station - station
            if gap <= 0.2 or gap > 40.0:
                continue
            heading = self.path.point_at(obj_station)[2]
            forward_speed = math.cos(heading) * obj.vx_mps \
                + math.sin(heading) * obj.vy_mps
            if forward_speed < -0.5:
                continue
            obj_extent = _half_extent(obj.length_m, obj.width_m,
                                      obj.yaw_rad - heading)
            bumper = gap - ego_extent - obj_extent
            if bumper > self.settings.low_lane_pass_gap_m:
                continue
            limit = max(0.0, max(0.0, forward_speed)
                        - self.settings.low_lane_pass_margin_mps)
            cap = limit if cap is None else min(cap, limit)
        return cap

    # -------------------------------------------------------------- 横向剖线
    def _shift_out_offset(self, station_m: float) -> float:
        if self.shift_out_start is None:
            return self.start_offset_m
        progress = (station_m - self.shift_out_start) \
            / self.settings.lane_change_length_m
        if progress <= 0.0:
            return self.start_offset_m
        if progress >= 1.0:
            return self.pass_offset_m
        return self.start_offset_m \
            + (self.pass_offset_m - self.start_offset_m) \
            * _smoothstep(progress)

    def _offset_at(self, station_m: float) -> float:
        """当前参考线在给定弧长处的横向偏移，左正右负。"""
        if self.shift_out_start is None:
            return self.start_offset_m
        if self.shift_back_start is not None \
                and station_m >= self.shift_back_start:
            at_back = self._shift_out_offset(self.shift_back_start)
            progress = (station_m - self.shift_back_start) \
                / max(self.shift_back_length, 1e-3)
            if progress >= 1.0:
                return self.return_offset_m
            return at_back + (self.return_offset_m - at_back) \
                * _smoothstep(progress)
        return self._shift_out_offset(station_m)

    # -------------------------------------------------------------- 横向控制
    def _steering_control(self, state: VehicleState, station_m: float,
                          speed: float, step_s: float) -> float:
        if station_m >= self.path.length_m - 0.05:
            _, _, final_heading = self.path.point_at(self.path.length_m)
            heading_error = math.remainder(final_heading - state.yaw_rad, math.tau)
            target = -1.3 * heading_error
        else:
            lookahead = max(
                self.settings.lookahead_min_m,
                min(self.settings.lookahead_max_m,
                    self.settings.lookahead_min_m
                    + self.settings.lookahead_speed_gain_s * speed),
            )
            target_station = min(self.path.length_m, station_m + lookahead)
            base_x, base_y, heading = self.path.point_at(target_station)
            offset = self._offset_at(target_station)
            target_x = base_x - math.sin(heading) * offset
            target_y = base_y + math.cos(heading) * offset
            alpha = math.remainder(
                math.atan2(target_y - state.y, target_x - state.x)
                - state.yaw_rad,
                math.tau,
            )
            curvature = 2.0 * math.sin(alpha) / max(lookahead, 0.5)
            wheel_angle = math.atan(self.settings.wheelbase_m * curvature)
            target = -wheel_angle / self.settings.wheel_angle_per_steer_rad
        target = max(-self.settings.max_steering,
                     min(self.settings.max_steering, target))
        max_change = self.settings.steering_slew_per_s * step_s
        change = max(-max_change, min(max_change, target - self.steering))
        self.steering += change
        return self.steering

    # -------------------------------------------------------------- 纵向控制
    def _slew_target_speed(self, target_mps: float, step_s: float) -> float:
        if self.previous_target_speed is None:
            self.previous_target_speed = target_mps
            return target_mps
        max_drop = self.settings.target_drop_rate_mps2 * step_s
        max_rise = self.settings.target_rise_rate_mps2 * step_s
        target = max(target_mps, self.previous_target_speed - max_drop)
        target = min(target, self.previous_target_speed + max_rise)
        self.previous_target_speed = target
        return target

    def _target_speed(self, station_m: float, remaining_m: float,
                      speed: float) -> tuple[float, float, str]:
        cruise = self.settings.cruise_speed_mps
        preview = max(
            self.settings.curve_preview_min_m,
            self.settings.curve_preview_s * speed,
        )
        curvature = self.path.curvature_ahead(station_m, preview)
        if curvature > 1e-4:
            curve_speed = math.sqrt(
                self.settings.curve_lateral_accel_mps2 / curvature
            )
            curve_speed = max(self.settings.min_curve_speed_mps,
                              min(cruise, curve_speed))
        else:
            curve_speed = cruise

        target = curve_speed
        phase = "巡航" if curve_speed >= cruise - 1e-9 else "弯前减速"

        blocker = self.path_blocker
        if blocker is not None:
            gap_error = blocker.bumper_gap_m - self.settings.follow_desired_gap_m
            follow_target = blocker.forward_speed_mps \
                + self.settings.gap_gain * gap_error
            target = min(target, max(0.0, follow_target))
            phase = "跟随前车"
            closing = max(0.0, speed - blocker.forward_speed_mps)
            margin = blocker.bumper_gap_m - self.settings.follow_min_gap_m
            if margin <= 0.05:
                target, phase = 0.0, "车距不足，制动"
                self.tracker_emergency_decel = 4.5
            else:
                needed = 0.0 if closing <= 0.05 else (
                    closing * closing / (2.0 * max(margin - 0.25, 0.05)) + 0.3
                )
                if needed > 2.5:
                    target, phase = 0.0, "紧急制动"
                    self.tracker_emergency_decel = min(4.5, needed)
                else:
                    self.tracker_emergency_decel = None
        else:
            self.tracker_emergency_decel = None

        if self.low_lane_cap_mps is not None:
            if self.low_lane_cap_mps < target - 1e-6:
                phase = "低速车道禁止超车"
            target = min(target, self.low_lane_cap_mps)
        if self.shift_hazard_speed_mps is not None:
            if self.shift_hazard_speed_mps < target - 1e-6:
                phase = "侧向避让"
            target = min(target, self.shift_hazard_speed_mps)

        if remaining_m <= 0.0:
            target = self.settings.finish_speed_mps
            phase = "通过终点"
        elif remaining_m <= self.settings.finish_zone_m:
            envelope = math.sqrt(
                2.0 * self.settings.finish_decel_mps2
                * max(remaining_m - self.settings.stop_margin_m, 0.0)
            )
            target = min(target, max(self.settings.finish_speed_mps, envelope))
            phase = "接近终点"

        return max(0.0, target), curvature, phase

    # ------------------------------------------------------------------ 输出
    def _control(self, throttle: float, brake: float, steering: float,
                 remaining_m: float, projection: Projection,
                 target_speed_mps: float, curvature: float,
                 phase: str) -> Control:
        return Control(
            throttle=throttle,
            brake=brake,
            steering=steering,
            left_blinker=False,
            right_blinker=False,
            stage=self.stage,
            remaining_m=remaining_m,
            lateral_m=projection.lateral_m,
            offset_m=self._offset_at(projection.station_m),
            lead_gap_m=None if self.lead is None else self.lead.bumper_gap_m,
            lead_speed_mps=None if self.lead is None
            else self.lead.forward_speed_mps,
            target_speed_mps=target_speed_mps,
            curvature_1pm=curvature,
            phase=phase,
            high_speed_lead_gap_m=None if self.high_speed_lead is None
            else self.high_speed_lead.bumper_gap_m,
        )
