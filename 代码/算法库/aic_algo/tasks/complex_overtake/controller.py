"""复杂路况超车（附件一 2.15）的参考路径、车道决策与跟踪控制。

场景为多条同向车道的直路：主车从低速车道出发，前方各车道都有慢车，
终点仍在低速车道。规则要求只能从最左侧高速车道超车，在低速车道
超越其他车辆视为违规。

先比较前车速度、剩余道路与各车道的动态净空，再滚动比较继续超越和
插入车队空隙。转向前复核整车扫掠，按所选路线跟车、调速或重新起步。

平台路线如果本身已经包含变道（直线场景中相对首尾连线的最大横向
偏移超过 1.2 m），则直接跟踪路线，不再叠加偏移。
"""

import logging
import math
from dataclasses import dataclass, replace

from ...core.curve_planning import CurvePlan, LaneEdges, OffsetReference, SteeringResponse
from ...core.traffic import MAX_TRAFFIC_SPEED_MPS, reliable_velocity
from ...core.geometry import obb_overlap_axes
from ...core.longitudinal import ParkHold
from .drive import PedalTracker
from .planning import MergePlan, Traffic, forecast_merge, shift_margin, shift_profile

log = logging.getLogger(__name__)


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
class _ReturnCurve:
    lead_m: float
    length_m: float
    skew: float = 0.0
    cosine: bool = False

    def sample(self, along: float) -> tuple[float, float]:
        """横移比例及其沿程导数，供轨迹跟踪和车身扫掠共用。"""
        u = max(0.0, min(1.0, along / self.length_m))
        t = u + self.skew * u * (1.0 - u)
        fraction, derivative = shift_profile(t, self.cosine)
        return fraction, derivative * (1.0 + self.skew * (1.0 - 2.0 * u)) / self.length_m


@dataclass(frozen=True)
class ComplexOvertakeSettings:
    """复杂路况超车的可调参数，入口通过构造该对象修改。"""

    cruise_speed_kmh: float = 20.0             # 无阻碍时的巡航速度
    lane_width_m: float = 3.5                  # 车道宽度；用于横向判定和兜底横移量
    lane_change_length_m: float = 32.0         # 一次横移（可跨多条车道）的纵向距离
    lookahead_min_m: float = 2.4               # 纯跟踪最小前视距离
    lookahead_speed_gain_s: float = 0.65       # 前视距离随车速增加的比例
    lookahead_max_m: float = 7.0               # 跨车道长弯的最大前视，急弯按曲率缩短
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
    stop_brake_max: float = 0.055              # 越过终点后的常规制动，近停再减小
    stop_brake_ramp_per_s: float = 0.5         # 越过终点后制动力上升率
    target_drop_rate_mps2: float = 1.2         # 目标车速最大下降率
    smooth_curve_control = True
    target_rise_rate_mps2: float = 1.0         # 目标车速最大上升率

    # ---------------------------------------------------------------- 超车决策
    trigger_center_gap_m: float = 55.0         # 基础预瞄距离，高闭合速度按制动距离增长
    passing_reserve_kmh: float = 2.5          # 高速道连续超越的速度余量，0 关闭
    passing_ceiling_kmh: float = 57.5         # 给默认 60 km/h 限速保留跟踪误差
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
    min_return_length_per_lateral_m: float = 2.0  # 低速回移几何下限；带速回移还需校验舵角
    follow_desired_gap_m: float = 9.0          # 跟车目标车身净距
    follow_min_gap_m: float = 5.0              # 评分下限 5 m
    gap_gain: float = 0.8                      # 间距误差到速度补偿的增益，1/s
    min_overtake_remaining_m: float = 110.0    # 剩余距离不足时不开始超车
    pass_retry_cooldown_s: float = 3.0         # 两次超车尝试之间的最小间隔
    max_left_lanes: int = 3                    # 最多允许跨越的车道数
    maneuver_speed_kmh: float = 16.0           # 跟车和横移期间的加速目标

    def __post_init__(self) -> None:
        if not (math.isfinite(self.cruise_speed_kmh) and self.cruise_speed_kmh > 0.0):
            raise ValueError("巡航速度应为正的有限数值。")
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
        if not self.curve_lateral_accel_mps2 > 0.0:
            raise ValueError("弯道横向加速度上限应为正数，正无穷表示停用。")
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
        if not (0 <= self.passing_reserve_kmh <= 5 and 0 < self.passing_ceiling_kmh <= 60):
            raise ValueError("超车提速余量应在 0~5 km/h，提速上限应在 (0, 60] km/h。")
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
    track_index: int = 0

    @property
    def track_key(self) -> tuple[int, int]:
        return self.id, self.track_index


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
    gear: str = "D"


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
        self.previous_id: tuple[int, int] | None = None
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
        if self.first_seen is None or lead.vehicle.track_key != self.previous_id:
            self.first_seen = elapsed_s
        dt = None if self.previous_time is None \
            else elapsed_s - self.previous_time
        if lead.vehicle.track_key == self.previous_id and dt is not None \
                and 0.0 < dt <= 0.5 and self.previous_station is not None:
            sample = (lead.station_m - self.previous_station) / dt
            sample = max(-1.0, min(20.0, sample))
            self.speed_est += 0.2 * (sample - self.speed_est)
        else:
            self.speed_est = lead.forward_speed_mps
        self.previous_id = lead.vehicle.track_key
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
    _TRAFFIC_SAMPLE_S = 0.20
    _TRAFFIC_SAMPLE_MAX_S = 0.70
    _TRAFFIC_STILL_SPEED_MPS = 0.10
    _BRAKE_RESPONSE_S = 0.30
    _RETURN_START_LEAD_M = 1.0
    _RETURN_SETTLE_M = 2.0
    _STAGE_SHIFT_OUT = "变道"
    _STAGE_PASS = "超车"
    _STAGE_RETURN = "返回"

    def __init__(self, path: PolylinePath, settings: ComplexOvertakeSettings,
                 pass_offset_m: float = 0.0, return_offset_m: float = 0.0,
                 start_offset_m: float = 0.0,
                 auto_lane_offset: bool = True, roads=()) -> None:
        self.path = path
        self.settings = settings
        self.auto_lane_offset = auto_lane_offset
        self.edges = LaneEdges(roads, longitudinal_only=True, allow_dashed_crossing=True) if roads else None
        self.start_offset_m = start_offset_m if auto_lane_offset else 0.0
        self.pass_offset_m = pass_offset_m if auto_lane_offset else 0.0
        self.return_offset_m = return_offset_m if auto_lane_offset else 0.0
        self.tracker = PedalTracker()
        self.steering = 0.0
        self.last_station: float | None = None
        self.last_speed = 0.0
        self.accel_filtered = 0.0
        self.finish_brake = 0.0
        self.finish_hold = ParkHold(0.15, 0.05, 0.5)
        self._bad_velocity_logged = False
        self._direction_logged = False
        self.previous_target_speed: float | None = None

        already_left = (auto_lane_offset and abs(self.pass_offset_m - self.start_offset_m) < 0.5
                        and self.pass_offset_m > self.return_offset_m + 0.5)
        self.stage = self._STAGE_PASS if already_left else self._STAGE_FOLLOW
        self.shift_out_start: float | None = None
        self.shift_out_length = settings.lane_change_length_m
        self.shift_back_start: float | None = None
        self.shift_back_length = settings.lane_change_length_m
        self.return_curve: _ReturnCurve | None = None
        self.lead: _Lead | None = None
        self.high_speed_lead: _Lead | None = None
        self.path_blocker: _Lead | None = None
        self.ego_lead_tracker = _LeadTracker()
        self.high_speed_lead_tracker = _LeadTracker()
        self.ego_length = 4.6
        self.ego_width = 1.8
        self.ego_lateral_m = self.start_offset_m
        self.pass_started_s: float | None = None
        self.pass_finished_s: float | None = None
        self.pass_target_id: tuple[int, int] | None = None
        self.pass_target: _Lead | None = None
        self.target_seen_s = 0.0
        self.target_seen_alongside = False
        self.target_cleared = False
        self.tracker_emergency_decel: float | None = None
        self._reported_blocker: tuple[int, bool] | None = None
        self._reported_return_blocker: int | None = None
        self.low_lane_cap_mps: float | None = None
        self._low_lane_limit_id: int | None = None
        self.shift_hazard_speed_mps: float | None = None
        self.merge_speed_mps: float | None = None
        self.merge_plan: MergePlan | None = None
        self._timed_return = False
        self._traffic: list[Traffic] = []
        self._exit_verified = False
        self._passing_speed = settings.cruise_speed_mps
        # 较低的巡航设置保持原值，不用超车余量补偿任意设置与道路限速之间的差额。
        if settings.cruise_speed_kmh >= settings.passing_ceiling_kmh - settings.passing_reserve_kmh:
            self._passing_speed = max(self._passing_speed, settings.passing_ceiling_kmh / 3.6)
        self._road_speed = settings.cruise_speed_mps
        self._parked_return_speed = None
        self._traffic_log_s = -1.0
        self._projections: dict[ObservedVehicle, tuple[float, float]] = {}
        self._traffic_sample_s: float | None = None
        self._position_history: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
        self._traffic_velocities: dict[tuple[int, int], tuple[float, float]] = {}
        self._stationary_traffic_ids: set[tuple[int, int]] = set()
        self._traffic_tracks: dict[tuple[int, int], tuple[float, float, float]] = {}
        self._next_track_index: dict[int, int] = {}
        self._return_wait_reason = ""
        self._return_wait_logged_s = -10.0
        self._update_curve_plan()

    # ------------------------------------------------------------------ 主循环
    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               obstacles: tuple[ObservedVehicle, ...] = (), *,
               gear_echo: str | None = None,
               throttle_echo: float | None = None,
               brake_echo: float | None = None) -> Control:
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
        self.ego_lateral_m = projection.lateral_m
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
        if remaining <= -self.settings.finish_done_m or self.finish_hold.parking:
            # 平台还未切走时安全收车。越过纵向终点并不能证明回并成功。
            in_lane = abs(projection.lateral_m - self.return_offset_m) <= 0.5 * self.settings.lane_width_m
            phase = "已越过终点" if in_lane else "错过回并，停车"
            self.finish_brake = min(
                self.settings.stop_brake_max, ParkHold.SETTLE_BRAKE + 0.02 * speed,
                self.finish_brake + self.settings.stop_brake_ramp_per_s * step_s,
            )
            brake, hold_phase = self.finish_hold.update(
                position=(state.x, state.y), speed=speed, accel=self.accel_filtered,
                elapsed_s=elapsed_s, step_s=step_s, gear_echo=gear_echo,
                in_target=speed <= self.finish_hold.enter_speed_mps, previous_brake=self.finish_brake,
            )
            if speed <= self.finish_hold.enter_speed_mps or self.finish_hold.parking:
                phase += "/" + hold_phase
                self.finish_brake = brake
                if self.finish_hold.parking and gear_echo != "P":
                    self.finish_brake = ParkHold.SETTLE_BRAKE
            return self._control(0.0, self.finish_brake, 0.0, remaining,
                                 projection, 0.0, 0.0, phase)
        self._projections.clear()
        obstacles = self._observe_traffic(obstacles, elapsed_s)

        self._traffic = self._traffic_at(projection.station_m, obstacles)
        lead = self._select_lane_lead(projection.station_m, self.start_offset_m,
                                      self.settings.same_lane_half_width_m, obstacles)
        if self.auto_lane_offset and self.stage == self._STAGE_FOLLOW and lead is None:
            lead = self._adjacent_pass_target(projection.station_m, obstacles)
        self.lead = self.ego_lead_tracker.update(lead, elapsed_s)
        self.high_speed_lead = self.high_speed_lead_tracker.update(
            self._select_lane_lead(
                projection.station_m, self.pass_offset_m,
                self.settings.target_lane_half_width_m, obstacles,
            ),
            elapsed_s,
        )
        self._exit_verified = False
        self._road_speed = self._passing_target(remaining)
        previous_stage = self.stage
        if self.stage in (self._STAGE_SHIFT_OUT, self._STAGE_PASS):
            self._observe_pass_target(projection.station_m, elapsed_s, obstacles)
            traffic = self._traffic
            self._parked_return_speed = self._static_return_speed(remaining, traffic)
            self.merge_plan = self._forecast_merge(projection.station_m, remaining, traffic)
            if elapsed_s - self._traffic_log_s >= 0.5:
                plan = self.merge_plan
                log.info("复杂路况超车滚动规划 | 剩余 %.1f m | %s | 轨迹号/前距/横偏/纵速/横速 %s",
                         remaining, "暂无可行窗口" if plan is None else
                         f"前车 {plan.front}，{plan.start_m:.1f} m 后回并，横移段 {plan.length_m:.1f} m，"
                         f"入弯 {plan.entry_speed:.1f} m/s，加速度 {plan.acceleration:+.1f} m/s²，"
                         f"横移净距下界 {plan.clearance_m:.2f} m",
                         " ".join(f"{o.key}/{o.along:.1f}/{o.lateral:+.1f}/{o.speed:.1f}/{o.side_speed:.1f}"
                                  for o in traffic))
                self._traffic_log_s = elapsed_s
        else:
            self.merge_plan = None
            self._parked_return_speed = None
        self._update_stage(projection.station_m, remaining, elapsed_s, obstacles)
        if self.stage != previous_stage:
            log.info("复杂路况超车 %s → %s | 目标车 %s | 剩余 %.1f m | 实际横偏 %+.2f m",
                     previous_stage, self.stage, self.pass_target_id, remaining, projection.lateral_m)
        # 使用本帧最终采用的横向剖面找前车。
        self.path_blocker = self._select_path_blocker(projection.station_m, obstacles)

        self.low_lane_cap_mps = self._low_lane_pass_cap(
            projection.station_m, obstacles
        )
        self.shift_hazard_speed_mps = self._side_hazard_speed(
            projection.station_m, obstacles
        )
        self.merge_speed_mps = self._merge_speed_limit(projection.station_m, remaining, obstacles)

        steering = self._steering_control(
            state, projection.station_m, speed, step_s
        )
        target_speed, curvature, phase = self._target_speed(
            projection.station_m, remaining, speed
        )
        planned_speed = target_speed
        target_speed = self._slew_target_speed(target_speed, speed, step_s)
        brake_only = (
            self.tracker_emergency_decel is not None or target_speed <= 0.05
            or gear_echo not in (None, "D") or (brake_echo or 0.0) > 0.02
        )
        start = self.tracker.start_from_rest(
            progress_m=projection.station_m, speed=speed,
            target_speed=0.0 if self.tracker_emergency_decel is not None else min(planned_speed, target_speed),
            elapsed_s=elapsed_s, gear_echo=gear_echo, brake_echo=brake_echo,
        )
        if start is not None:
            throttle, phase = start
            brake = 0.0
        else:
            throttle, brake = self.tracker.update(
                target_speed, speed, step_s, self.tracker_emergency_decel,
                brake_only=brake_only,
                throttle_echo=throttle_echo, brake_echo=brake_echo,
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
        if not self.auto_lane_offset:
            return

        if self.stage == self._STAGE_FOLLOW:
            if self.lead is not None and self._should_start_pass(
                    station, remaining, self.lead, elapsed, obstacles):
                self._start_pass(station, elapsed)
        elif self.stage == self._STAGE_SHIFT_OUT:
            if (station >= self.shift_out_start + self.shift_out_length
                    and self._in_high_speed_lane()):
                self.stage = self._STAGE_PASS
            elif self._shift_abort_required(station, remaining, obstacles):
                self._start_return(station, remaining, abort=True)
        elif self.stage == self._STAGE_PASS:
            curve = self._choose_return(station, remaining, obstacles)
            if curve is not None and (self._timed_return or curve.lead_m <= self._RETURN_START_LEAD_M):
                self._start_return(station, remaining, curve=curve)
                return
            if curve is not None:
                self._return_wait_reason = f"沿高速车道前行，预计 {curve.lead_m:.1f} m 后可横移"
            if elapsed - self._return_wait_logged_s >= 1.0:
                log.info("复杂路况超车回并检查 | %s | 剩余 %.2f m | 目标车 %s | 距上次观测 %.2f s",
                         self._return_wait_reason, remaining, self.pass_target_id, elapsed - self.target_seen_s)
                self._return_wait_logged_s = elapsed
        elif self.stage == self._STAGE_RETURN:
            if (station >= self.shift_back_start + self.shift_back_length
                    and abs(self.ego_lateral_m - self.return_offset_m) <= 0.5 * self.settings.lane_width_m):
                self.stage = self._STAGE_FOLLOW
                self.pass_finished_s = elapsed
                # 下次遇到慢车，从本次回并的车道重新起算，不能跳回元素最初的横偏。
                self.start_offset_m = self.return_offset_m

    def _adjacent_pass_target(self, station, obstacles):
        """本车道无车时，邻道慢车也可能让低速道禁超规则限制前进。"""
        cfg = self.settings
        if self._in_high_speed_lane():
            return None
        lower = self.start_offset_m - cfg.lane_width_m
        upper = self.pass_offset_m - 0.5 * cfg.lane_width_m
        candidates = [o for o in self._traffic if lower < o.lateral < upper
                      and 0 < o.along < self.path.length_m - station
                      and self._TRAFFIC_STILL_SPEED_MPS < o.speed < cfg.cruise_speed_mps - cfg.min_speed_gain_mps
                      and abs(o.side_speed) < 0.8]
        if not candidates:
            return None
        target = min(candidates, key=lambda o: o.along / (cfg.cruise_speed_mps - o.speed))
        vehicle = next(obj for obj in obstacles if obj.track_key == target.key)
        return _Lead(vehicle, station + target.along, target.lateral, target.along,
                     target.along - target.extent, target.speed)

    def _should_start_pass(self, station: float, remaining: float, lead: _Lead,
                           elapsed: float,
                           obstacles: tuple[ObservedVehicle, ...]) -> bool:
        # 先给去程和回程留够道路。短路线上的实际横移空间与终点降速区无关。
        needed = (1.0 + self.settings.lane_change_length_m + self._min_return_distance()
                  + self._RETURN_START_LEAD_M + self._RETURN_SETTLE_M)
        if remaining < needed:
            return False
        if remaining < self.settings.min_overtake_remaining_m:
            passing_space = remaining - self._min_return_distance() - self._RETURN_SETTLE_M - self._RETURN_START_LEAD_M
            gain = passing_space * (1.0 - lead.forward_speed_mps / self.settings.cruise_speed_mps)
            if gain < lead.center_gap_m + 0.5 * (self.ego_length + lead.vehicle.length_m):
                return False
        closing = max(0., self.last_speed - lead.forward_speed_mps)
        trigger = max(self.settings.trigger_center_gap_m,
                      self._closing_distance(closing, self.settings.target_drop_rate_mps2)
                      + self.settings.follow_desired_gap_m + self.ego_length)
        if not 0.2 < lead.center_gap_m <= trigger:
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
        if self.pass_offset_m - self.start_offset_m <= 0.5:
            return False
        # 如果高速道慢车会更早截断路线，保持跟车并等待下一次窗口。
        fast = self.high_speed_lead
        cruise = self.settings.cruise_speed_mps
        if fast is not None and fast.forward_speed_mps < cruise:
            t_pass = (lead.center_gap_m + self.ego_length + self.settings.pass_clearance_m) / (
                cruise - lead.forward_speed_mps)
            t_block = (fast.bumper_gap_m - self.settings.follow_min_gap_m) / (cruise - fast.forward_speed_mps)
            if t_block < t_pass:
                return False
        self.shift_out_length = self.settings.lane_change_length_m
        # 多车道横移时，按实际速度拉长曲线。只有延长后的车道走廊也畅通才采用。
        length = min(self._change_length(self.pass_offset_m - self.start_offset_m, self.settings.cruise_speed_mps),
                     lead.bumper_gap_m - 1.0, remaining - needed + self.shift_out_length)
        if length > self.shift_out_length and self._shift_corridor_clear(
                station, obstacles, self.start_offset_m, self.pass_offset_m, length):
            self.shift_out_length = length
            return True
        return self._shift_corridor_clear(
            station, obstacles, self.start_offset_m, self.pass_offset_m,
            self.settings.lane_change_length_m,
        )

    def _change_length(self, displacement: float, speed: float) -> float:
        # 三次横移的最大二阶导数为 6，回并时用同一横向加速度约束反推曲线长度。
        return speed * math.sqrt(6.0 * abs(displacement) / self.settings.curve_lateral_accel_mps2)

    def _start_pass(self, station: float, elapsed: float) -> None:
        self._timed_return = False
        self.pass_started_s = elapsed
        self.pass_target_id = None if self.lead is None \
            else self.lead.vehicle.track_key
        self.pass_target = self.lead
        self.target_seen_s = elapsed
        self.target_seen_alongside = False
        self.target_cleared = False
        self.shift_out_start = station + 1.0
        self.shift_back_start = None
        self.return_curve = None
        self.shift_back_length = self.settings.lane_change_length_m
        if self.pass_offset_m - self.start_offset_m <= 0.5:
            self.stage = self._STAGE_PASS
        else:
            self.stage = self._STAGE_SHIFT_OUT
        self._update_curve_plan()

    def _shift_abort_required(self, station: float, remaining: float,
                              obstacles: tuple[ObservedVehicle, ...]) -> bool:
        progress = (station - self.shift_out_start) \
            / self.shift_out_length
        if progress >= 0.45:
            return False
        if not self._immediate_side_hazard(station, obstacles):
            return False
        length = self._abort_return_length(station, remaining)
        return self._shift_corridor_clear(
            station, obstacles, self._offset_at(station),
            self.return_offset_m, length,
        )

    def _choose_return(self, station: float, remaining: float,
                       obstacles: tuple[ObservedVehicle, ...]) -> _ReturnCurve | None:
        if abs(self.pass_offset_m - self.return_offset_m) < 0.5:
            self._return_wait_reason = "已在终点车道"
            return None
        # 高速道突然被截断时，允许安全退回原前车之后。不能把失联当作已经超越。
        if self.pass_target_id is not None and not self.target_cleared:
            blocked = (self.high_speed_lead is not None and self.merge_plan is None
                       and self.high_speed_lead.bumper_gap_m < self._lookahead_distance())
            if (not blocked or self.pass_target is None or self.pass_target.center_gap_m <= 0
                    or not any(o.key == self.pass_target_id for o in self._traffic)):
                self._return_wait_reason = "尚未确认超过目标车"
                return None
        available = remaining - self._RETURN_START_LEAD_M - self._settle_distance(self.last_speed)
        if available < self._min_return_distance():
            self._return_wait_reason = "回并可用长度不足"
            return None
        lead = self._select_lane_lead(
            station, self.return_offset_m, self.settings.target_lane_half_width_m, obstacles,
        )
        plan = self.merge_plan
        if plan is not None and plan.timed and plan.front is None:
            if plan.start_m > max(0.5, self.last_speed * 0.05):
                self._return_wait_reason = f"高速道继续行驶，距选定出口 {plan.start_m:.1f} m"
                return None
            if self._timed_exit_clear(station, plan, obstacles):
                self._timed_return = True
                return _ReturnCurve(self._RETURN_START_LEAD_M + plan.start_m, plan.length_m, cosine=True)
            self._exit_verified = False
        if lead is not None and plan is not None and plan.front != lead.vehicle.track_key:
            self._return_wait_reason = f"左道继续超越 {lead.vehicle.track_key}，预计 {plan.start_m:.1f} m 后回并"
            return None
        if (lead is not None and lead.vehicle.track_key in self._stationary_traffic_ids
                and lead.bumper_gap_m < remaining + self.settings.follow_min_gap_m):
            self._return_wait_reason = f"静止车辆 {lead.vehicle.track_key} 阻挡终点车道"
            return None
        origin = self._offset_at(station)
        minimum = self._min_return_distance(origin)
        preferred = max(self.settings.lane_change_length_m,
                        self._change_length(self.return_offset_m - origin, self.last_speed))
        self._return_wait_reason = "缺少可跟踪的回并距离"
        # 优先现在开始。依次尝试较短横移、提早或推迟穿越中间车道，以及继续在高速车道直行。
        for extra in (0.0, self.ego_length, 2 * self.ego_length, 3 * self.ego_length):
            longest = min(preferred, available - extra)
            if longest < minimum:
                break
            standard = min(longest, self.settings.lane_change_length_m)
            planned = min(longest, plan.length_m) if plan and plan.start_m <= 1.0 else longest
            for length in dict.fromkeys((planned, longest, standard, (standard + minimum) / 2, minimum)):
                for skew in (0.0, 0.45, -0.45):
                    curve = _ReturnCurve(self._RETURN_START_LEAD_M + extra, length, skew)
                    curvature = abs(self.return_offset_m - origin) * (
                        6 * (1 + abs(skew))**2 + 3 * abs(skew)) / length**2
                    entry_sq = max(0.0, self.last_speed**2 - 2 * self.settings.target_drop_rate_mps2
                                   * max(0.0, curve.lead_m - self._BRAKE_RESPONSE_S * self.last_speed))
                    if abs(self.curve_plan.steering.command(curvature, math.sqrt(entry_sq))) > 0.85 * self.settings.max_steering:
                        continue
                    if self._return_candidate_clear(station, origin, curve, lead, obstacles):
                        return curve
        return None

    def _traffic_at(self, station, obstacles):
        """把所有有效观测投影到同一条道路上，保留纵横向速度和车身尺寸。"""
        cars = []
        for obj in obstacles:
            try:
                s, lateral = self._project_object(obj)
            except ValueError:
                continue
            heading = self.path.point_at(s)[2]
            cs, sn = math.cos(heading), math.sin(heading)
            angle = obj.yaw_rad - heading
            cars.append(Traffic(
                obj.track_key, s - station, lateral,
                cs * obj.vx_mps + sn * obj.vy_mps, cs * obj.vy_mps - sn * obj.vx_mps,
                self.ego_length / 2 + _half_extent(obj.length_m, obj.width_m, angle),
                self.ego_width / 2 + _half_extent(obj.width_m, obj.length_m, angle),
            ))
        return cars

    def _settle_distance(self, speed):
        return min(self._RETURN_SETTLE_M, max(0.8, speed * self._BRAKE_RESPONSE_S))

    def _static_return_speed(self, remaining, traffic):
        """按越过静止车后还能用于回并的路长，预先限制入弯速度。"""
        delta = self.return_offset_m - self.pass_offset_m
        if abs(delta) < 0.5:
            return None
        cfg = self.settings
        limit = cfg.cruise_speed_mps
        for car in traffic:
            if (car.key not in self._stationary_traffic_ids or abs(car.speed) >= self._TRAFFIC_STILL_SPEED_MPS
                    or abs(car.lateral - self.return_offset_m) > cfg.target_lane_half_width_m
                    or not -car.extent - cfg.shift_corridor_back_m <= car.along <= remaining):
                continue
            # 在曲线上找到两车横向范围首次重叠的位置，届时必须已拉开后向净距。
            tail = remaining - car.along - car.extent - cfg.shift_corridor_back_m - 0.5
            u = next((i / 50 for i in range(51) if abs(
                self.pass_offset_m + delta * _smoothstep(i / 50) - car.lateral) < car.width + 0.35), 1.0)
            for v in (cfg.cruise_speed_mps, 10.0, 8.0, 6.0, 4.0, 3.0, 2.0, 1.0):
                if v > cfg.cruise_speed_mps:
                    continue
                length = (tail - self._settle_distance(v)) / max(0.02, 1.0 - u)
                if length < max(self._min_return_distance(), self._change_length(delta, v)):
                    continue
                if abs(self.curve_plan.steering.command(6 * abs(delta) / length**2, v)) <= 0.85 * cfg.max_steering:
                    break
            else:
                v = 1.0
            # 按制动距离倒推当前速度上界，远处的静止车辆不应让左道提前爬行。
            approach = max(0.0, car.along - car.extent - self._BRAKE_RESPONSE_S * self.last_speed)
            limit = min(limit, math.sqrt(v**2 + 2 * cfg.target_drop_rate_mps2 * approach))
        return limit if limit < cfg.cruise_speed_mps else None

    def _passing_target(self, remaining):
        """在高速道超越车队时建立速度差，保留曲率、终点和实际障碍限速。"""
        cfg = self.settings
        if self.stage == self._STAGE_RETURN and self._timed_return and self._in_high_speed_lane():
            return self._road_speed
        if self.stage != self._STAGE_PASS or not self._in_high_speed_lane():
            return cfg.cruise_speed_mps
        traffic = [o for o in self._traffic
                   if 0 <= o.speed < cfg.cruise_speed_mps - cfg.min_speed_gain_mps
                   and abs(o.side_speed) < 0.8 and o.lateral < self.pass_offset_m - cfg.lane_width_m / 2
                   and -o.extent - cfg.pass_clearance_m < o.along < remaining]
        if len(traffic) >= 2:
            # 额外提速只对仍有足够距离超越的车队生效。
            last = max(traffic, key=lambda o: o.along)
            reserve = self._change_length(self.pass_offset_m - self.return_offset_m, self._passing_speed)
            gain = (remaining - reserve) * (1 - last.speed / self._passing_speed)
            if 0 < last.along and gain > last.along + last.extent:
                return self._passing_speed
        return cfg.cruise_speed_mps

    def _forecast_merge(self, station, remaining, traffic):
        out_end = 0.0
        if self.stage == self._STAGE_SHIFT_OUT:
            out_end = max(0.0, self.shift_out_start + self.shift_out_length - station)
        plan = forecast_merge(
            traffic, self.settings, speed=self.last_speed, cruise=self._road_speed, origin=self.pass_offset_m,
            goal=self.return_offset_m, remaining=remaining, out_end=out_end,
            min_length=self._min_return_distance(), lead=self._RETURN_START_LEAD_M,
            settle=self._settle_distance(self.last_speed), response=self._BRAKE_RESPONSE_S,
            half_length=self.ego_length / 2, half_width=self.ego_width / 2,
            must_pass=None if self.target_cleared else self.pass_target_id, previous=self.merge_plan,
        )
        if plan is not None and plan.timed and plan.front is None and plan.acceleration >= 0:
            curve = _ReturnCurve(plan.start_m + self._RETURN_START_LEAD_M, plan.length_m, cosine=True)
            # 预测路线可能跨实线，必须在决定继续前进之前就检查，不能留到起转帧。
            if not self._markings_clear(station, self.pass_offset_m, self.return_offset_m, curve):
                return None
            self._exit_verified = (plan.start_m > max(1.0, self.last_speed * 0.10)
                                   or abs(plan.entry_speed - self.last_speed) <= 0.45)
        return plan

    def _merge_speed_limit(self, station, remaining, obstacles):
        """只为已选中的车队空隙调速。未选定空隙时继续按真实行驶路线控速。"""
        plan = self.merge_plan
        if self.stage in (self._STAGE_SHIFT_OUT, self._STAGE_PASS):
            if plan is None:
                return self._short_gap_limit(station, remaining, obstacles)
            if plan.front is None:
                return None
            lead = next((o for o in self._traffic if o.key == plan.front), None)
            if lead is None:
                return None
            # 仅在所选空隙要求减速时收油，不让相邻车道自然靠近的车辆决定巡航速度。
            if plan.acceleration < 0:
                return max(plan.entry_speed, self.last_speed + plan.acceleration * self._BRAKE_RESPONSE_S)
            return plan.entry_speed
        if self.stage != self._STAGE_RETURN or (self._timed_return and self._in_high_speed_lane()):
            return None
        lead = self._select_lane_lead(
            station, self.return_offset_m, self.settings.target_lane_half_width_m, obstacles,
        )
        if lead is None:
            return None
        gap = lead.bumper_gap_m - self.settings.return_lead_min_gap_m
        travel = max(0.0, self.shift_back_start + self.shift_back_length - station)
        horizon = self._BRAKE_RESPONSE_S + travel / max(0.5, self.last_speed)
        decel = self.settings.target_drop_rate_mps2
        closing = math.sqrt((decel * horizon)**2 + 2 * decel * max(0.0, gap)) - decel * horizon
        return max(0.0, lead.forward_speed_mps + closing)

    def _short_gap_limit(self, station, remaining, obstacles):
        """短路段放不下第二次超越时，提前匹配目标车前面的行驶空隙。"""
        if self.pass_target is None or self.high_speed_lead is not None:
            return None
        lead = self._select_lane_lead(
            station, self.return_offset_m, self.settings.target_lane_half_width_m,
            tuple(o for o in obstacles if o.track_key != self.pass_target_id),
        )
        if lead is None or lead.forward_speed_mps <= self._TRAFFIC_STILL_SPEED_MPS:
            return None
        cfg = self.settings
        cruise = cfg.cruise_speed_mps
        span = self.pass_offset_m - self.return_offset_m
        reserve = max(cfg.lane_change_length_m, self._change_length(span, cruise)) + self._RETURN_SETTLE_M
        gain = max(0., remaining - reserve) * (1.0 - lead.forward_speed_mps / cruise)
        extent = lead.center_gap_m - lead.bumper_gap_m
        if gain >= lead.center_gap_m + extent + cfg.pass_clearance_m:
            return None
        gap = lead.bumper_gap_m - cfg.return_lead_min_gap_m
        if gap <= 0:
            return None
        speed = max(0.5, self.last_speed)
        length = max(cfg.lane_change_length_m, self._change_length(span, speed))
        horizon = self._BRAKE_RESPONSE_S + (length + self._RETURN_START_LEAD_M) / speed
        decel = cfg.target_drop_rate_mps2
        target = self.pass_target
        approach = 0.
        if not self.target_cleared and abs(target.forward_speed_mps - lead.forward_speed_mps) <= 0.5:
            approach = min(gap, max(0., target.station_m - station + target.center_gap_m
                                   - target.bumper_gap_m + cfg.pass_clearance_m))
        closing = math.sqrt((decel * horizon)**2 + 2 * decel * (gap - approach)) - decel * horizon
        limit = lead.forward_speed_mps + math.sqrt(closing**2 + 2 * decel * approach)
        if not self.target_cleared:
            limit = max(limit, target.forward_speed_mps + cfg.min_speed_gain_mps)
        return limit

    def _timed_exit_clear(self, station, plan, obstacles):
        """保速通过后回并。只有预测与当前走行速度一致时才能执行窄窗口。"""
        if abs(self.last_speed - plan.entry_speed) > 0.45:
            return False
        curve = _ReturnCurve(plan.start_m + self._RETURN_START_LEAD_M, plan.length_m, cosine=True)
        return (self._markings_clear(station, self.pass_offset_m, self.return_offset_m, curve)
                and not any(self._return_sweeps_vehicle(station, self.pass_offset_m,
                            self.return_offset_m, curve, obj, timed=True) for obj in obstacles))

    def _markings_clear(self, station, origin, goal, curve):
        if self.edges is None:
            return True
        count = math.ceil(curve.length_m / 0.5)
        for i in range(count + 1):
            distance = curve.length_m * i / count
            u, du = curve.sample(distance)
            offset = origin + (goal - origin) * u
            x, y, heading = self.path.point_at(station + curve.lead_m + distance)
            yaw = heading + math.atan((goal - origin) * du)
            if self.edges.body_clearance(x - math.sin(heading) * offset, y + math.cos(heading) * offset,
                                         yaw, self.ego_length / 2, self.ego_width / 2) < 0.12:
                return False
        return True

    def _return_candidate_clear(self, station, origin, curve, lead, obstacles):
        if lead is not None:
            closing = max(0.0, self.last_speed - lead.forward_speed_mps)
            merge_time = (curve.length_m + curve.lead_m) / max(self.last_speed, 0.5)
            merge_gap = lead.bumper_gap_m - closing * merge_time
            safe_gap = self.settings.return_lead_min_gap_m + self._closing_distance(
                closing, self.settings.target_drop_rate_mps2,
            )
            if merge_gap < safe_gap:
                self._return_wait_reason = f"终点车道前车 {lead.vehicle.track_key} 的预计净距不足"
                if lead.vehicle.id != self._reported_return_blocker:
                    log.info("复杂路况超车等待并回：前车 #%s，当前净距 %.2f m，"
                             "预计并回净距 %.2f m，所需 %.2f m",
                             lead.vehicle.id, lead.bumper_gap_m, merge_gap, safe_gap)
                self._reported_return_blocker = lead.vehicle.id
                return False
        self._reported_return_blocker = None
        return self._shift_corridor_clear(station, obstacles, origin, self.return_offset_m,
                                          curve.length_m, returning=True, curve=curve)

    def _start_return(self, station: float, remaining: float,
                      abort: bool = False, curve: _ReturnCurve | None = None) -> None:
        self.stage = self._STAGE_RETURN
        if curve is None:
            length = self._abort_return_length(station, remaining) if abort else self._return_length(remaining)
            curve = _ReturnCurve(self._RETURN_START_LEAD_M, length)
        self.return_curve = curve
        self.shift_back_start = station + curve.lead_m
        self.shift_back_length = curve.length_m
        log.info("复杂路况超车选定回并路线 | 直行 %.1f m | 横移段 %.1f m | %s | 曲线偏置 %+.2f",
                 curve.lead_m, curve.length_m, "保速余弦" if curve.cosine else "平滑三次", curve.skew)
        self._update_curve_plan()

    def _compressed_length(self, available: float, preferred: float) -> float:
        minimum = min(self.settings.min_return_length_m,
                      max(2.0, available))
        return min(
            self.settings.lane_change_length_m,
            max(minimum, min(preferred, available)),
        )

    def _return_length(self, remaining: float) -> float:
        available = max(0.0, remaining - self._RETURN_START_LEAD_M - self._RETURN_SETTLE_M)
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
    def _in_high_speed_lane(self) -> bool:
        return abs(self.ego_lateral_m - self.pass_offset_m) <= 0.5 * self.settings.lane_width_m

    def _shift_corridor_clear(self, station: float,
                              obstacles: tuple[ObservedVehicle, ...],
                              from_offset: float, target_offset: float,
                              length: float, *, returning: bool = False, curve: _ReturnCurve | None = None) -> bool:
        """检查一次横移走廊内是否与同向车辆冲突。

        - 目标车道内、主车前后邻近的车辆会阻止变道；
        - 中间车道按主车「穿过该车道的纵向位置」检查净空，而不是用
          整段横移长度，既避免并排碰撞，也不会为远处车辆错过窗口。
        """
        if abs(target_offset - from_offset) < 0.5:
            return True
        if curve is None:
            curve = _ReturnCurve(self._RETURN_START_LEAD_M, length)
        if not self._markings_clear(station, from_offset, target_offset, curve):
            self._return_wait_reason = "道路实线或边线阻挡变道"
            return False
        if not returning:
            return self._outbound_clear(station, obstacles, from_offset, target_offset, curve)
        half_lane = 0.5 * self.settings.lane_width_m
        ego_extent = 0.5 * self.ego_length
        back = self.settings.shift_corridor_back_m

        for obj in obstacles:
            try:
                obj_station, obj_lateral = self._project_object(obj)
            except ValueError:
                continue
            heading = self.path.point_at(obj_station)[2]
            obj_extent = _half_extent(obj.length_m, obj.width_m,
                                      obj.yaw_rad - heading)
            bumper_gap = obj_station - station - ego_extent - obj_extent

            in_target = abs(obj_lateral - target_offset) <= half_lane + 0.2
            if in_target:
                rear_gap = station - obj_station - ego_extent - obj_extent
                if rear_gap <= back and bumper_gap <= self.settings.target_lane_min_gap_m:
                    parked_behind = (obj_station <= station
                                     and obj.track_key in self._stationary_traffic_ids
                                     and math.hypot(obj.vx_mps, obj.vy_mps) < self._TRAFFIC_STILL_SPEED_MPS
                                     and rear_gap + curve.lead_m + length >= back)
                    if parked_behind:
                        # 后车净距达到要求之前，车身不得提前横移到与静止车重叠的横向范围。
                        fraction, _ = curve.sample(back - rear_gap + 0.5 - curve.lead_m)
                        offset = from_offset + fraction * (target_offset - from_offset)
                        parked_behind = abs(obj_lateral - offset) >= 0.5 * (self.ego_width + obj.width_m) + 0.35
                    if not parked_behind:
                        self._return_wait_reason = f"终点车道被车辆 {obj.track_key} 占用"
                        return False

            if self._return_sweeps_vehicle(station, from_offset, target_offset, curve, obj):
                lane = "终点车道" if in_target else "相邻车道"
                self._return_wait_reason = (f"{lane}车辆 {obj.track_key} 与回并轨迹冲突，"
                                            f"前向距离 {obj_station - station:.1f} m，横偏 {obj_lateral:+.1f} m")
                return False
        return True

    def _outbound_clear(self, station, obstacles, origin, goal, curve):
        """同时检查并线前后净距、侧后方追车和途中横穿的车辆。"""
        cfg = self.settings
        cars = self._traffic_at(station, obstacles)
        speed = max(self.last_speed, min(cfg.maneuver_speed_kmh / 3.6, cfg.cruise_speed_mps))
        travel = curve.lead_m + curve.length_m
        duration = travel / speed
        for o in cars:
            if abs(o.lateral - goal) > cfg.target_lane_half_width_m:
                continue
            # 后车追近时不能抢在车头之前切入。远离的车辆仍需满足当前净距。
            after = o.along + o.speed * duration - travel
            if o.along < 0:
                if max(o.along, after) + o.extent > -cfg.shift_corridor_back_m:
                    return False
            elif min(o.along, after) - o.extent < max(cfg.target_lane_min_gap_m, cfg.shift_corridor_ahead_m):
                return False
        return shift_margin(cars, origin, goal, self.ego_length / 2, self.ego_width / 2,
                            curve.lead_m, curve.lead_m / speed, curve.length_m, speed,
                            resolution=0.4) >= 0.50

    def _return_sweeps_vehicle(self, station, from_offset, target_offset, curve, obj, *, timed=False):
        """沿实际回并曲线检查整车，并为交通车在主车加减速期间的位置留出范围。"""
        travel = curve.length_m + curve.lead_m
        samples = math.ceil(travel / 0.4)
        speed = self.last_speed
        obj_cs, obj_sn = math.cos(obj.yaw_rad), math.sin(obj.yaw_rad)
        for i in range(samples + 1):
            distance = travel * i / samples
            s = station + distance
            fraction, slope = curve.sample(distance - curve.lead_m)
            offset = from_offset + (target_offset - from_offset) * fraction
            x, y, heading = self.path.point_at(s)
            x -= math.sin(heading) * offset
            y += math.cos(heading) * offset
            yaw = heading + math.atan((target_offset - from_offset) * slope)
            cs, sn = math.cos(yaw), math.sin(yaw)
            fast = math.sqrt(speed**2 + 2 * self.settings.target_rise_rate_mps2 * distance)
            soon = 2 * distance / max(0.1, speed + fast)
            # 按可实现的减速度估计最迟到达时间，不能假定高速回并的第一帧就降到低速。
            slow = max(0.5, min(speed, self.settings.maneuver_speed_kmh / 3.6))
            decel = self.settings.target_drop_rate_mps2
            braking = min(distance, max(0.0, speed**2 - slow**2) / (2 * decel))
            end_speed = math.sqrt(max(0.0, speed**2 - 2 * decel * braking))
            late = (2 * braking / max(0.1, speed + end_speed)
                    + (distance - braking) / slow + self._BRAKE_RESPONSE_S)
            if timed:
                # 已选定保速横移，校验实际速度波动和转弯增加的路程。
                soon = distance / max(0.5, speed + 0.5)
                late = distance * 1.02 / max(0.5, speed - 0.6)
            late = max(soon, late)
            middle, half_time = 0.5 * (soon + late), 0.5 * (late - soon)
            along = abs(obj_cs * obj.vx_mps + obj_sn * obj.vy_mps)
            across = abs(obj_cs * obj.vy_mps - obj_sn * obj.vx_mps)
            if obb_overlap_axes(x, y, ((cs, sn), (-sn, cs)), (self.ego_length / 2, self.ego_width / 2),
                                obj.x + obj.vx_mps * middle, obj.y + obj.vy_mps * middle,
                                obj.yaw_rad, obj.length_m + 2 * along * half_time,
                                obj.width_m + 2 * across * half_time, margin_m=0.35):
                return True
        return False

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

    def _observe_pass_target(self, station, elapsed, obstacles):
        """从变道开始跟踪前车。并排后短暂丢失时，按保守位置估计车尾净距。"""
        if self.pass_target is None:
            return
        for obj in obstacles:
            if obj.track_key != self.pass_target_id:
                continue
            try:
                obj_station, lateral = self._project_object(obj)
            except ValueError:
                continue
            heading = self.path.point_at(obj_station)[2]
            speed = max(0.0, math.cos(heading) * obj.vx_mps + math.sin(heading) * obj.vy_mps)
            if self.lead is not None and self.lead.vehicle.track_key == obj.track_key:
                speed = max(speed, self.lead.forward_speed_mps)
            extent = _half_extent(obj.length_m, obj.width_m, obj.yaw_rad - heading)
            gap = obj_station - station
            self.pass_target = _Lead(obj, obj_station, lateral, gap, gap - self.ego_length / 2 - extent, speed)
            self.target_seen_s = elapsed
            self.target_seen_alongside = self._in_high_speed_lane() and gap <= self.ego_length
            rear_gap = -gap - self.ego_length / 2 - extent
            self.target_cleared = self.target_seen_alongside and rear_gap >= self.settings.pass_clearance_m
            return
        age = elapsed - self.target_seen_s
        if self.target_seen_alongside and not self.target_cleared and 0 < age <= 3.0 and self._in_high_speed_lane():
            last = self.pass_target
            # 给丢失期间的速度误差和继续加速留余量，不把未观测直接当作已通过。
            front = last.station_m + (last.forward_speed_mps + 1.0) * age + 0.5 * age**2
            extent = last.center_gap_m - last.bumper_gap_m
            self.target_cleared = station - front - extent >= self.settings.pass_clearance_m

    # -------------------------------------------------------------- 前车识别
    def _project_object(self, obj: ObservedVehicle) -> tuple[float, float]:
        if obj not in self._projections:
            self._projections[obj] = self._project_uncached(obj)
        return self._projections[obj]

    def _project_uncached(self, obj: ObservedVehicle) -> tuple[float, float]:
        if not all(math.isfinite(v) for v in (
            obj.x, obj.y, obj.yaw_rad, obj.vx_mps, obj.vy_mps,
            obj.length_m, obj.width_m,
        )) or min(obj.length_m, obj.width_m) <= 0.0:
            raise ValueError("障碍车辆数据无效。")
        projection = self.path.project(obj.x, obj.y)
        if projection.station_m <= 0.05:
            x, y, yaw = self.path.point_at(0.0)
            along = (obj.x - x) * math.cos(yaw) + (obj.y - y) * math.sin(yaw)
            if along < 0.:
                return along, projection.lateral_m
        if projection.station_m >= self.path.length_m - 0.05:
            end_x, end_y, end_heading = self.path.point_at(self.path.length_m)
            overshoot = ((obj.x - end_x) * math.cos(end_heading)
                         + (obj.y - end_y) * math.sin(end_heading))
            # 保留刚过终点的前车真实净距，避免它突然消失或被钉在终点。
            if overshoot > 0.0:
                return self.path.length_m + overshoot, projection.lateral_m
        return projection.station_m, projection.lateral_m

    def _lookahead_distance(self):
        return (self.settings.follow_desired_gap_m + self.ego_length
                + self._closing_distance(self.last_speed, self.settings.target_drop_rate_mps2))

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
            if center_gap <= 0.2 or center_gap > max(70., self._lookahead_distance()):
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
            if gap <= 0.2 or gap > max(55., self._lookahead_distance()):
                continue
            planned_offset = self._offset_at(obj_station)
            plan = self.merge_plan
            if (self.stage == self._STAGE_PASS and self._exit_verified and plan is not None
                    and plan.start_m < gap
                    and abs(obj_lateral - self.pass_offset_m) <= self.settings.target_lane_half_width_m):
                # 按计划在障碍物之前离开高速车道，只有通过整段扫掠的出口才可免去跟车降速。
                u = (gap - plan.start_m - self._RETURN_START_LEAD_M) / plan.length_m
                fraction, _ = shift_profile(min(1., max(0., u)), plan.timed)
                planned_offset += (self.return_offset_m - self.pass_offset_m) * fraction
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

    def _associate_traffic(self, obstacles, elapsed):
        """同一平台编号下，按相邻帧的位置连续性分配各车的轨迹编号。"""
        tracks = {key: item for key, item in self._traffic_tracks.items() if 0 <= elapsed - item[2] <= 8.0}
        matches = []
        for i, obj in enumerate(obstacles):
            cs, sn = math.cos(obj.yaw_rad), math.sin(obj.yaw_rad)
            for key, (x, y, seen) in tracks.items():
                if key[0] != obj.id:
                    continue
                dt = elapsed - seen
                # 未取得世界坐标速度前，不用可疑回显把匹配中心横推至另一条车道。
                vx, vy = self._traffic_velocities.get(key, (0.0, 0.0))
                dx, dy = obj.x - x - vx * dt, obj.y - y - vy * dt
                if abs(cs * dx + sn * dy) <= 1.0 + 35.0 * dt and abs(cs * dy - sn * dx) <= 0.8 + 2.0 * dt:
                    matches.append((math.hypot(dx, dy), key, i))
        assigned, used = {}, set()
        for _, key, i in sorted(matches):
            if i not in assigned and key not in used:
                assigned[i] = key
                used.add(key)
        observed = []
        for i, obj in enumerate(obstacles):
            key = assigned.get(i)
            if key is None:
                index = self._next_track_index.get(obj.id, 0)
                key = (obj.id, index)
                self._next_track_index[obj.id] = index + 1
            tracks[key] = (obj.x, obj.y, elapsed)
            observed.append(replace(obj, track_index=key[1]) if key[1] else obj)
        self._traffic_tracks = tracks
        return tuple(observed)

    @staticmethod
    def _stationary_jitter(history):
        """区分原地抖动与持续缓行。离开小范围或沿同一方向移动即退出。"""
        if len(history) < 5 or history[-1][0] - history[0][0] < 1.2:
            return False
        _, xs, ys = zip(*history)
        if math.hypot(max(xs) - min(xs), max(ys) - min(ys)) > 0.25:
            return False
        net = math.dist(history[0][1:], history[-1][1:])
        total = sum(math.dist(a[1:], b[1:]) for a, b in zip(history, history[1:]))
        return net <= max(0.05, 0.6 * total)

    def _observe_traffic(self, obstacles: tuple[ObservedVehicle, ...],
                         elapsed: float) -> tuple[ObservedVehicle, ...]:
        # 异常速度参与关联会让同一辆车每帧换轨迹号，继而丢失位置差分和首次观测时间。
        # 保留车身位置，和零速回显共用差分估速，未取得差分时仍按静止障碍避让。
        checked = []
        for obj in obstacles:
            speed = math.hypot(obj.vx_mps, obj.vy_mps)
            if not (speed <= MAX_TRAFFIC_SPEED_MPS):
                if not self._bad_velocity_logged:
                    log.warning("复杂路况超车车辆 #%s 速度异常 %.2f m/s，改用位置差分", obj.id, speed)
                    self._bad_velocity_logged = True
                obj = replace(obj, vx_mps=0.0, vy_mps=0.0)
            checked.append(obj)
        obstacles = self._associate_traffic(checked, elapsed)
        dt = None if self._traffic_sample_s is None else elapsed - self._traffic_sample_s
        if dt is None or dt < 0.0 or dt >= self._TRAFFIC_SAMPLE_S:
            positions = {obj.track_key: (obj.x, obj.y) for obj in obstacles
                         if math.isfinite(obj.x) and math.isfinite(obj.y)}
            estimates: dict[tuple[int, int], tuple[float, float]] = {}
            stationary_ids = set()
            history = {key: [(elapsed, x, y)] for key, (x, y) in positions.items()}
            if dt is not None and self._TRAFFIC_SAMPLE_S <= dt <= self._TRAFFIC_SAMPLE_MAX_S:
                for vehicle_id, (x, y) in positions.items():
                    samples = self._position_history.get(vehicle_id)
                    if not samples:
                        continue
                    history[vehicle_id] = [p for p in samples if elapsed - p[0] <= 1.8] + [(elapsed, x, y)]
                    _, old_x, old_y = samples[-1]
                    vx, vy = (x - old_x) / dt, (y - old_y) / dt
                    speed = math.hypot(vx, vy)
                    previous_velocity = self._traffic_velocities.get(vehicle_id)
                    if speed > MAX_TRAFFIC_SPEED_MPS:
                        continue
                    if speed <= 1.25 and self._stationary_jitter(history[vehicle_id]):
                        estimates[vehicle_id] = (0., 0.)
                        stationary_ids.add(vehicle_id)
                        continue
                    # 位置量化会把小幅抖动放大为几秒后的假切入。只平滑相近估计，
                    # 确认停车、突然起步或运动方向突变时直接采用新样本。
                    if (previous_velocity is not None and speed >= self._TRAFFIC_STILL_SPEED_MPS
                            and math.dist(previous_velocity, (vx, vy)) <= 1.5):
                        weight = -math.expm1(-dt / 0.45)
                        vx = previous_velocity[0] + weight * (vx - previous_velocity[0])
                        vy = previous_velocity[1] + weight * (vy - previous_velocity[1])
                    estimates[vehicle_id] = (vx, vy)
                    if (speed < self._TRAFFIC_STILL_SPEED_MPS
                            and previous_velocity is not None
                            and math.hypot(*previous_velocity) < self._TRAFFIC_STILL_SPEED_MPS):
                        stationary_ids.add(vehicle_id)
            self._traffic_sample_s = elapsed
            self._position_history = history
            self._traffic_velocities = estimates
            self._stationary_traffic_ids = stationary_ids

        # 速度大小合理也可能方向错误。跟车、车道预测和整车扫掠必须使用同一组矢量。
        observed = []
        for obj in obstacles:
            raw = obj.vx_mps, obj.vy_mps
            velocity = reliable_velocity(*raw, self._traffic_velocities.get(obj.track_key))
            if raw != velocity:
                if not self._direction_logged and math.hypot(*raw) > 1.0:
                    log.info("复杂路况超车 %s 速度矢量与位移不符，回显 %s，位置差分 %s m/s",
                             obj.track_key, raw, velocity)
                    self._direction_logged = True
                obj = replace(obj, vx_mps=velocity[0], vy_mps=velocity[1])
            observed.append(obj)
        return tuple(observed)

    def _low_lane_pass_cap(self, station: float,
                           obstacles: tuple[ObservedVehicle, ...]
                           ) -> float | None:
        """未进入高速车道时，不允许在低速车道内超越其他车辆。

        对邻道行驶车辆用速度和净距逐步降速。进入本车路线的车辆，
        包括静止车辆，由 ``path_blocker`` 和换道净空检查处理。
        """
        if not self.auto_lane_offset or (self._in_high_speed_lane() and self.stage != self._STAGE_RETURN):
            self._low_lane_limit_id = None
            return None
        cap: float | None = None
        limit_source = None
        ego_extent = 0.5 * self.ego_length
        lane_width = self.settings.lane_width_m
        approach_speed = max(self.last_speed, self.previous_target_speed or 0.0)
        lane_low = min(self.start_offset_m, self.pass_offset_m,
                       self.return_offset_m) - lane_width
        lane_high = max(self.start_offset_m, self.pass_offset_m,
                        self.return_offset_m) + lane_width
        for obj in obstacles:
            try:
                obj_station, obj_lateral = self._project_object(obj)
            except ValueError:
                continue
            if self.path_blocker is not None and self.path_blocker.vehicle.track_key == obj.track_key:
                continue
            if not lane_low < obj_lateral < lane_high:
                continue
            gap = obj_station - station
            if gap <= 0.2:
                continue
            heading = self.path.point_at(obj_station)[2]
            if math.cos(obj.yaw_rad - heading) < 0.707:
                continue
            forward_speed = math.cos(heading) * obj.vx_mps \
                + math.sin(heading) * obj.vy_mps
            if forward_speed < -0.5:
                continue
            if self._timed_return and self.stage == self._STAGE_RETURN and self._in_high_speed_lane():
                # 已规划的高速道超越若仍能在越线前完成，不要反过来用邻车速度破坏该窗口。
                relative = self.last_speed - forward_speed
                if relative > 0 and self._offset_at(station + self.last_speed * gap / relative) \
                        >= self.pass_offset_m - 0.5 * lane_width + 0.2:
                    continue
            # 已观测到邻道车辆静止时，其纵向位置不应把空闲车道锁成 0。
            # 路线或变道走廊实际与车辆相交时，仍由独立避碰条件制动。
            if (obj.track_key in self._stationary_traffic_ids
                    and math.hypot(obj.vx_mps, obj.vy_mps) < self._TRAFFIC_STILL_SPEED_MPS):
                continue
            obj_extent = _half_extent(obj.length_m, obj.width_m,
                                      obj.yaw_rad - heading)
            bumper = gap - ego_extent - obj_extent
            closing = max(0.0, approach_speed - forward_speed)
            response_gap = closing * self._BRAKE_RESPONSE_S
            braking_gap = self._closing_distance(closing, self.settings.target_drop_rate_mps2)
            if bumper > self.settings.low_lane_pass_gap_m + braking_gap:
                continue
            follow_speed = max(0.0, forward_speed - self.settings.low_lane_pass_margin_mps)
            if forward_speed > self._TRAFFIC_STILL_SPEED_MPS:
                follow_speed = max(follow_speed, min(forward_speed, 0.3))
            approach_gap = max(0.0, bumper - self.settings.follow_min_gap_m - response_gap)
            limit = math.sqrt(
                follow_speed**2 + 2.0 * self.settings.target_drop_rate_mps2 * approach_gap
            )
            if cap is None or limit < cap:
                cap = limit
                limit_source = (obj.id, bumper, obj_lateral, forward_speed)
        source_id = None if limit_source is None else limit_source[0]
        if limit_source is not None and source_id != self._low_lane_limit_id:
            log.info("复杂路况超车邻道限速：车辆 #%s，净距 %.2f m，横偏 %+.2f m，"
                     "前向速度 %.2f m/s，限速 %.2f m/s", *limit_source, cap)
        self._low_lane_limit_id = source_id
        return cap

    # -------------------------------------------------------------- 横向剖线
    def _shift_out_offset(self, station_m: float) -> float:
        if self.shift_out_start is None:
            return self.start_offset_m
        progress = (station_m - self.shift_out_start) \
            / self.shift_out_length
        if progress <= 0.0:
            return self.start_offset_m
        if progress >= 1.0:
            return self.pass_offset_m
        return self.start_offset_m \
            + (self.pass_offset_m - self.start_offset_m) \
            * _smoothstep(progress)

    def _offset_at(self, station_m: float) -> float:
        """当前参考线在给定弧长处的横向偏移，左正右负。"""
        if self.shift_back_start is not None \
                and station_m >= self.shift_back_start:
            at_back = self._shift_out_offset(self.shift_back_start)
            fraction, _ = self.return_curve.sample(station_m - self.shift_back_start)
            return at_back + (self.return_offset_m - at_back) \
                * fraction
        return self._shift_out_offset(station_m)

    # -------------------------------------------------------------- 横向控制
    def _lane_point(self, station: float) -> tuple[float, float]:
        x, y, heading = self.path.point_at(station)
        offset = self._offset_at(station)
        return x - math.sin(heading) * offset, y + math.cos(heading) * offset

    def _update_curve_plan(self) -> None:
        use_offset = self.start_offset_m or self.shift_out_start is not None or self.shift_back_start is not None
        self.offset_reference = (
            OffsetReference(self.path, self._lane_point, "复杂路况超车轨迹") if use_offset else None
        )
        path = self.offset_reference.path if self.offset_reference else self.path
        self.curve_plan = CurvePlan(
            path, self.settings, steering=SteeringResponse(self.settings), include_finish=False,
            cruise_speed_mps=self._passing_speed,
        )

    def _steering_control(self, state: VehicleState, station_m: float,
                          speed: float, step_s: float) -> float:
        if station_m >= self.path.length_m - 0.05:
            _, _, final_heading = self.path.point_at(self.path.length_m)
            heading_error = math.remainder(final_heading - state.yaw_rad, math.tau)
            target = -1.3 * heading_error
        else:
            hint = self.offset_reference.station_at(station_m) if self.offset_reference else station_m
            projection = self.curve_plan.path.project(state.x, state.y, hint)
            target = self.curve_plan.steering.track_command(
                self.curve_plan, projection, state.yaw_rad, speed,
                travel_yaw=getattr(state, "travel_yaw_rad", None),
            )
        self.steering = self.curve_plan.steering.smooth_command(target, self.steering, step_s)
        return self.steering

    # -------------------------------------------------------------- 纵向控制
    def _closing_distance(self, closing_speed: float, decel: float) -> float:
        return closing_speed * self._BRAKE_RESPONSE_S + closing_speed**2 / (2.0 * decel)

    def _slew_target_speed(self, target_mps: float, speed: float, step_s: float) -> float:
        if self.tracker_emergency_decel is not None or target_mps <= 0.05:
            # 当帧立即制动，解除后从实际车速继续，避免以 0 为起点再刹数秒。
            self.previous_target_speed = speed
            return target_mps
        if self.previous_target_speed is None:
            self.previous_target_speed = max(speed, target_mps)
        max_drop = self.settings.target_drop_rate_mps2 * step_s
        max_rise = self.settings.target_rise_rate_mps2 * step_s
        target = max(target_mps, self.previous_target_speed - max_drop)
        target = min(target, self.previous_target_speed + max_rise)
        if self.merge_speed_mps is not None:
            target = min(target, max(self.merge_speed_mps, speed - max_drop))
        self.previous_target_speed = target
        return target

    def _target_speed(self, station_m: float, remaining_m: float,
                      speed: float) -> tuple[float, float, str]:
        curve_station = self.offset_reference.station_at(station_m) if self.offset_reference else station_m
        target, curvature, phase = self.curve_plan.road_target(curve_station, remaining_m, speed)

        if target >= self._road_speed - 0.05:
            phase = "巡航" if self._road_speed <= self.settings.cruise_speed_mps else "高速道连续超越"
        target = min(target, self._road_speed)
        blocker = self.path_blocker
        self.tracker_emergency_decel = None
        if blocker is not None:
            gap_error = blocker.bumper_gap_m - self.settings.follow_desired_gap_m
            follow_target = blocker.forward_speed_mps \
                + self.settings.gap_gain * gap_error
            closing = max(0.0, speed - blocker.forward_speed_mps)
            available = (blocker.bumper_gap_m - self.settings.follow_min_gap_m
                         - closing * self._BRAKE_RESPONSE_S)
            allowed_closing = math.sqrt(
                2.0 * self.settings.target_drop_rate_mps2 * max(0.0, available)
            )
            follow_target = min(follow_target, blocker.forward_speed_mps + allowed_closing)
            if follow_target < target:
                target = max(0.0, follow_target)
                phase = "跟随前车"
            unsafe_gap = blocker.bumper_gap_m <= self.settings.follow_min_gap_m + 0.05
            collision_risk = blocker.bumper_gap_m <= 1.0 + self._closing_distance(
                closing, self.tracker.EMERGENCY_TARGET_MPS2,
            )
            if closing > 0.05 and (unsafe_gap or collision_risk):
                phase = "车距不足，制动" if unsafe_gap else "紧急制动"
                self.tracker_emergency_decel = self.tracker.EMERGENCY_TARGET_MPS2
                target = 0.0

            key = (blocker.vehicle.id, self.tracker_emergency_decel is not None)
            if key != self._reported_blocker:
                log.info("复杂路况超车%s：前车 #%s，净距 %.2f m，"
                         "前车速度 %.2f m/s，接近速度 %.2f m/s",
                         phase, blocker.vehicle.id, blocker.bumper_gap_m,
                         blocker.forward_speed_mps, closing)
                self._reported_blocker = key
        else:
            self._reported_blocker = None

        if self.tracker_emergency_decel is not None:
            return target, curvature, phase

        # 首次变道前不追着前车加速。已并回后由跟车净距闭环控制，避免目标随滑行速度一路下滑。
        if (self.stage == self._STAGE_FOLLOW and self.pass_finished_s is None and self.lead is not None
                and self.lead.center_gap_m <= self.settings.trigger_center_gap_m):
            target = min(target, max(speed, self.settings.maneuver_speed_kmh / 3.6))

        if self.low_lane_cap_mps is not None:
            if self.low_lane_cap_mps < target - 1e-6:
                phase = "低速车道禁止超车"
            target = min(target, self.low_lane_cap_mps)
        if self.shift_hazard_speed_mps is not None:
            if self.shift_hazard_speed_mps < target - 1e-6:
                phase = "侧向避让"
            target = min(target, self.shift_hazard_speed_mps)

        if self.merge_speed_mps is not None and self.merge_speed_mps < target:
            target, phase = self.merge_speed_mps, "预留回并车距"
        elif (self.stage == self._STAGE_PASS and self.merge_plan is not None
              and self.merge_plan.front is None and phase == "巡航"):
            phase = "左道继续超越"
        if (self.stage == self._STAGE_PASS and self._parked_return_speed is not None
                and self._parked_return_speed < target):
            target, phase = self._parked_return_speed, "静止车旁规划回并"

        checkpoint = self.settings.finish_speed_mps >= self.settings.cruise_speed_mps - 0.05
        if not checkpoint and remaining_m <= 0.0:
            target = min(target, self.settings.finish_speed_mps)
            if blocker is None:
                phase = "通过终点"
        elif not checkpoint and remaining_m <= self.settings.finish_zone_m:
            envelope = math.sqrt(
                2.0 * self.settings.finish_decel_mps2
                * max(remaining_m - self.settings.stop_margin_m, 0.0)
            )
            envelope = max(self.settings.finish_speed_mps, envelope)
            if envelope < target:
                target, phase = envelope, "接近终点"

        if (self.stage == self._STAGE_PASS
                and abs(self.pass_offset_m - self.return_offset_m) >= 0.5):
            # 仅在剩余道路放不下保速回并曲线时收速，避免按停车距离提前制动。
            available = max(0.0, remaining_m - self._RETURN_START_LEAD_M - self._RETURN_SETTLE_M)
            scale = self._change_length(self.pass_offset_m - self.return_offset_m, 1.0)
            return_cap = available / scale if scale > 0.0 else math.inf
            if available < self._min_return_distance():
                return_cap = 0.0
            if return_cap < target:
                target = return_cap
                phase = "回并弯前减速" if target < speed else "超车保速"

        return max(0.0, target), curvature, phase

    # ------------------------------------------------------------------ 输出
    def _control(self, throttle: float, brake: float, steering: float,
                 remaining_m: float, projection: Projection,
                 target_speed_mps: float, curvature: float,
                 phase: str) -> Control:
        return Control(
            gear="P" if self.finish_hold.parking else "D",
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
