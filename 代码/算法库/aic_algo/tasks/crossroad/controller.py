"""十字路口通行（附件一 2.18）的信号灯停车、路口让行与路径跟踪控制。

车辆沿平台路线接近有信号灯的十字路口。红灯（以及无法安全通过的
黄灯）时，在停止线前把车头停在 0~3 m 范围内并保持制动；绿灯时按
路口限速通过，同时预测横向车流，必要时在停止线前等待。进入路口后
不再停车，只用紧急制动处理近距离危险。横向采用纯跟踪，纵向采用
净距跟随与 ``PedalTracker``。
"""

import logging
import math
from collections import deque
from dataclasses import dataclass, replace

from ...core.longitudinal import ParkHold
from ...core.curve_planning import CurvePlan, SteeringResponse, intersection_arrival_samples
from ...core.traffic import MAX_TRAFFIC_SPEED_MPS, reliable_velocity
from .drive import PedalTracker
from .timing import GreenCountdown, arrival_time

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
class CrossroadSettings:
    """十字路口通行的可调参数，入口通过构造该对象修改。"""

    cruise_speed_kmh: float = 20.0             # 无阻碍时的巡航速度
    intersection_speed_kmh: float = 12.0       # 接近路口和通过路口时的最高车速
    lane_width_m: float = 3.5                  # 道路数据不可用时的车道宽度
    lookahead_min_m: float = 2.2               # 纯跟踪最小前视距离
    lookahead_speed_gain_s: float = 0.65       # 前视距离随车速增加的比例
    lookahead_max_m: float = 8.0               # 带速直行留出转向响应距离，急弯仍按曲率缩短
    wheelbase_m: float = 2.7                   # 主车轴距，用于曲率换算
    wheel_angle_per_steer_rad: float = 0.70    # 方向盘 ±1 对应的前轮转角
    max_steering: float = 0.95                 # 下发方向盘的绝对值上限
    steering_slew_per_s: float = 2.0           # 方向盘变化率上限
    curve_lateral_accel_mps2: float = 1.2      # 弯道允许的横向加速度
    min_curve_speed_mps: float = 1.0           # 弯道目标速度下限
    curve_preview_s: float = 2.0               # 曲率前视时间
    curve_preview_min_m: float = 8.0           # 曲率前视距离下限
    finish_zone_m: float = 24.0                # 终点前主动降速区
    finish_speed_mps: float = 1.5              # 终点附近保底前进速度
    finish_decel_mps2: float = 0.7             # 终点降速区的规划减速度
    stop_margin_m: float = 0.10                # 速度包络留出的余量
    finish_done_m: float = 1.0                 # 越过终点该距离后制动
    stop_brake_max: float = 0.12               # 越过终点后的制动力上限
    stop_brake_ramp_per_s: float = 0.5         # 越过终点后制动力上升率
    target_drop_rate_mps2: float = 1.2         # 目标车速最大下降率
    smooth_curve_control = True
    target_rise_rate_mps2: float = 1.0         # 目标车速最大上升率

    # ---------------------------------------------------------------- 信号灯
    red_detection_zone_m: float = 10.0         # 车头距停止线该距离内必须完成红灯停车
    red_stop_front_m: float = 1.9              # 红灯停车时车头距停止线的目标距离（0~3 m）
    red_decel_mps2: float = 1.8                # 路口正常减速，最后一段另用缓刹
    red_approach_speed_kmh: float = 12.0       # 低于此速度切换为停线缓刹
    signal_preview_m: float = 30.0             # 灯色未知时保留保守预瞄
    yellow_commit_distance_m: float = 3.0      # 黄灯时车头已进入该距离内则继续通过
    hold_brake: float = ParkHold.SETTLE_BRAKE   # 红灯/让行停稳后的轻刹
    hold_brake_ramp_per_s: float = 1.0         # 保持制动力上升率
    hold_speed_mps: float = 0.15               # 判定停稳的车速

    # ---------------------------------------------------------------- 路口交通
    conflict_horizon_s: float = 10.0           # 冲突预测时间窗
    conflict_margin_m: float = 1.0             # 两车中心之外的额外余量
    conflict_time_step_s: float = 0.25         # 冲突预测的离散步长
    conflict_prediction_accel_mps2: float = 1.0  # 预测自车起步快慢的加速度
    yield_activation_m: float = 15.0           # 距停止线该距离内才因冲突停车
    clear_dwell_s: float = 0.6                 # 冲突消失后确认安全的时间
    intersection_clear_radius_m: float = 12.0  # 路口中心该半径内有车时继续等待
    emergency_distance_m: float = 4.5          # 近距离冲突的最小搜索半径
    follow_desired_gap_m: float = 9.0          # 跟车目标车身净距
    follow_min_gap_m: float = 5.0              # 安全下限 5 m
    gap_gain: float = 0.8                      # 间距误差到速度补偿的增益，1/s
    same_lane_half_width_m: float = 2.0        # 同车道横向判定半宽
    lead_search_m: float = 55.0                # 前车搜索距离下限，高速时按制动距离延长

    def __post_init__(self) -> None:
        if not (math.isfinite(self.cruise_speed_kmh) and self.cruise_speed_kmh > 0.0):
            raise ValueError("巡航速度应为正的有限数值。")
        if not 0.0 < self.intersection_speed_kmh < self.cruise_speed_kmh:
            raise ValueError("路口限速应大于 0 且低于巡航速度。")
        if not 2.5 <= self.lane_width_m <= 4.5:
            raise ValueError("车道宽度应在 2.5~4.5 m 内。")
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
            raise ValueError("速度包络余量应在 [0, 降速区) 内。")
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
        if not 5.0 <= self.red_detection_zone_m <= 20.0:
            raise ValueError("红灯检测区应在 5~20 m 内。")
        if not 0.0 < self.red_stop_front_m <= 3.0:
            raise ValueError("红灯停车车头目标距离应在 (0, 3] m 内。")
        if not 0.2 <= self.red_decel_mps2 <= 3.0:
            raise ValueError("红灯规划减速度应在 0.2~3 m/s² 内。")
        if not 0.0 < self.red_approach_speed_kmh < self.intersection_speed_kmh + 1e-6:
            raise ValueError("红灯接近速度应不大于路口限速。")
        if not 10.0 <= self.signal_preview_m <= 60.0:
            raise ValueError("信号灯预览距离应在 10~60 m 内。")
        if not 1.0 <= self.yellow_commit_distance_m <= 10.0:
            raise ValueError("黄灯通过距离应在 1~10 m 内。")
        if not 0.0 < self.hold_brake <= 0.9:
            raise ValueError("保持制动力应大于 0，且不超过 0.9。")
        if not 0.2 <= self.hold_brake_ramp_per_s <= 3.0:
            raise ValueError("保持制动力上升率应在 0.2~3 /s 内。")
        if not 0.02 <= self.hold_speed_mps <= 0.4:
            raise ValueError("停稳车速应在 0.02~0.4 m/s 内。")
        if not 3.0 <= self.conflict_horizon_s <= 15.0:
            raise ValueError("冲突预测时间窗应在 3~15 s 内。")
        if not 0.2 <= self.conflict_margin_m <= 2.0:
            raise ValueError("冲突安全余量应在 0.2~2 m 内。")
        if not 0.1 <= self.conflict_time_step_s <= 0.5:
            raise ValueError("冲突预测步长应在 0.1~0.5 s 内。")
        if not 0.3 <= self.conflict_prediction_accel_mps2 <= 2.0:
            raise ValueError("自车预测加速度应在 0.3~2 m/s² 内。")
        if not 5.0 <= self.yield_activation_m <= 30.0:
            raise ValueError("让行激活距离应在 5~30 m 内。")
        if not 0.0 <= self.clear_dwell_s <= 2.0:
            raise ValueError("冲突消失确认时间应在 0~2 s 内。")
        if not 4.0 <= self.intersection_clear_radius_m <= 25.0:
            raise ValueError("路口清空半径应在 4~25 m 内。")
        if not 2.0 <= self.emergency_distance_m <= 8.0:
            raise ValueError("紧急制动距离应在 2~8 m 内。")
        if not 3.0 <= self.follow_min_gap_m < self.follow_desired_gap_m <= 20.0:
            raise ValueError("目标净距应大于安全下限且不超过 20 m。")
        if not 0.0 < self.gap_gain <= 3.0:
            raise ValueError("间距增益应在 (0, 3] 内。")
        if not 1.2 <= self.same_lane_half_width_m <= 2.5:
            raise ValueError("同车道横向判定半宽应在 1.2~2.5 m 内。")
        if not 20.0 <= self.lead_search_m <= 80.0:
            raise ValueError("前车搜索距离应在 20~80 m 内。")

    @property
    def cruise_speed_mps(self) -> float:
        return self.cruise_speed_kmh / 3.6

    @property
    def intersection_speed_mps(self) -> float:
        return self.intersection_speed_kmh / 3.6

    @property
    def red_approach_speed_mps(self) -> float:
        return self.red_approach_speed_kmh / 3.6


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
    junction_remaining_m: float | None = None
    conflict_id: int | None = None
    conflict_time_s: float | None = None
    yielding: bool = False
    signal_state: str = "unknown"
    signal_remaining_s: float | None = None
    stop_line_distance_m: float | None = None
    red_stop: bool = False
    red_violation: bool = False
    stopped_front_m: float | None = None
    park: bool = False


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


def _half_extent(length_m: float, width_m: float,
                 relative_yaw_rad: float) -> float:
    cosine, sine = abs(math.cos(relative_yaw_rad)), abs(math.sin(relative_yaw_rad))
    return (cosine * length_m + sine * width_m) / 2.0


@dataclass(frozen=True)
class SignalState:
    """当前主车方向对应的信号灯状态。"""

    state: str = "unknown"          # red / green / yellow / unknown
    remaining_s: float | None = None
    light_id: str | None = None
    road_id: str | None = None
    source: str = "无信号"
    candidates: tuple[tuple[str, str, str, float], ...] = ()


@dataclass(frozen=True)
class _Conflict:
    vehicle_id: int
    time_s: float


class CrossroadController:
    """十字路口通行：信号灯停车、路口冲突让行、纯跟踪与净距巡航。

    红灯（以及来不及通过的黄灯）时，车辆在停止线前把车头停在 0~3 m
    范围内并保持制动；绿灯时按路口限速通过，同时预测横向车流，必要时
    在停止线前等待。进入路口后不再停车，只用紧急制动处理近距离危险。
    """

    _ACCEL_FILTER_RATE = 0.25
    _BRAKE_RECOVERY_S = 0.22
    _STOP_BRAKE_MAX = 0.072  # 常规停线时限制踏板积累，给延迟和高制动增益留余量
    _BRAKE_RESPONSE_S = 0.30
    _GREEN_GUARD_S = 0.55           # 为信号更新和到线速度误差留时间
    _RESTART_DELAY_S = 2.20        # 静止时还需等待松刹、换挡和探测起步油门
    _UNTIMED_CROSSING_MPS = 2.35   # 无可靠倒计时时低速确认绿灯通过
    _FINAL_DECEL_MPS2 = 1.0
    _STOP_APPROACH_DECEL_MPS2 = 1.8
    _EMERGENCY_HORIZON_S = 0.85
    _EMERGENCY_CLEARANCE_M = 0.30
    _FOLLOW_BRAKE_ON_MPS2 = 2.5
    _FOLLOW_BRAKE_OFF_MPS2 = 2.2
    _VELOCITY_WINDOW_S = 0.22
    _VELOCITY_MIN_S = 0.10

    def __init__(self, path: PolylinePath, settings: CrossroadSettings,
                 stop_line_station: float | None = None, *,
                 curve_plan: CurvePlan | None = None) -> None:
        self.path = path
        self.settings = settings
        self.curve_plan = curve_plan or CurvePlan(
            path, settings, steering=SteeringResponse(settings), include_finish=False,
        )
        if stop_line_station is not None \
                and not (0.0 <= stop_line_station <= path.length_m + 0.1):
            stop_line_station = None
        self.stop_line_station = stop_line_station
        self.signal = SignalState()
        self._last_signal_key = None
        self._bound_signal_road = None
        self._countdown = GreenCountdown()
        self._green_left = None
        self._green_wait = False
        self._entered_on_go = False
        self.tracker = PedalTracker()
        self.steering = 0.0
        self.last_station: float | None = None
        self.last_speed = 0.0
        self.accel_filtered = 0.0
        self.finish_brake = 0.0
        self.previous_target_speed: float | None = None
        self.previous_front_distance: float | None = None
        self.ego_length = 4.6
        self.ego_width = 1.8

        self.lead: _Lead | None = None
        self.path_blocker: _Lead | None = None
        self.conflict: _Conflict | None = None
        self.intersection_blocked = False
        self.emergency = False
        self.yielding = False
        self.red_stop = False
        self.red_violation = False
        self.stopped_front_m: float | None = None
        self.clear_elapsed = 0.0
        self.hold_pedal = 0.0
        self.hold_latched = False
        self.tracker_emergency_decel: float | None = None
        self._reported_emergency: tuple[str, int] | None = None
        self._brake_recovery_s = 0.0
        self._motion_history: dict[int, list[deque]] = {}
        self._bad_velocity_logged = False

    # ------------------------------------------------------------------ 主循环
    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               obstacles: tuple[ObservedVehicle, ...] = (),
               signal: SignalState | None = None,
               brake_echo: float | None = None, *,
               throttle_echo: float | None = None,
               steering_echo: float | None = None,
               gear_echo: str | None = None) -> Control:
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
        self.signal = signal if signal is not None else SignalState()
        # 一旦读到停止线道路上的本向灯，短时丢失时也不能换用其他道路的绿灯。
        if self.signal.source == "停止线道路":
            self._bound_signal_road = self.signal.road_id
        elif self._bound_signal_road and self.signal.road_id != self._bound_signal_road:
            self.signal = SignalState(source="已绑定本向灯缺失或冲突", candidates=self.signal.candidates)
        if self.last_station is None and steering_echo is not None and abs(state.speed_mps) > 0.3:
            self.steering = steering_echo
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

        front_distance = None if self.stop_line_station is None else (
            self.stop_line_station
            - (projection.station_m + 0.5 * self.ego_length)
        )
        was_stopping = self.red_stop or self.yielding
        obstacles, new_motion = self._observe_motion(obstacles, elapsed_s)
        self.lead, self.path_blocker = self._select_leads(projection.station_m, obstacles)
        self._update_signal_state(front_distance, elapsed_s)
        emergency_hit = self._emergency_conflict(state, obstacles + new_motion)
        self.emergency = emergency_hit is not None
        if self.red_stop:
            self.conflict = None
            self.intersection_blocked = False
        else:
            self.conflict = self._predict_conflict(
                projection.station_m, speed, obstacles
            )
            self.intersection_blocked = self._intersection_occupied(obstacles)
        self._update_yield(projection.station_m, step_s)

        if remaining <= -self.settings.finish_done_m and not self.emergency:
            self.finish_brake = min(
                self.settings.stop_brake_max,
                self.finish_brake + self.settings.stop_brake_ramp_per_s * step_s,
            )
            return self._control(0.0, self.finish_brake, 0.0, remaining,
                                 projection, 0.0, 0.0, "已越过终点",
                                 front_distance)

        steering = self._steering_control(
            state, projection, speed, step_s
        )
        target_speed, curvature, phase = self._target_speed(
            projection.station_m, remaining, speed, front_distance
        )
        emergency_braking = self.tracker_emergency_decel is not None
        if emergency_braking:
            self._brake_recovery_s = self._BRAKE_RECOVERY_S
            blocker = self.path_blocker
            if emergency_hit is not None:
                obstacle, contact_time = emergency_hit
                reason = "近距离车身冲突"
                risk = f"预计 {contact_time:.2f} s 内接触安全边界"
            else:
                obstacle = blocker.vehicle
                reason = "前车净距或相对速度"
                risk = f"前车净距 {blocker.bumper_gap_m:.2f} m"
            key = (reason, obstacle.id)
            if key != self._reported_emergency:
                self._reported_emergency = key
                log.info("十字路口紧急制动，%s，障碍 #%s (%.2f, %.2f)，长宽 %.2f×%.2f m，"
                         "航向 %.1f°，速度 (%+.2f, %+.2f) m/s，%s，剩余 %.2f m，目标减速度 %.2f m/s²",
                         reason, obstacle.id, obstacle.x, obstacle.y, obstacle.length_m, obstacle.width_m,
                         math.degrees(obstacle.yaw_rad), obstacle.vx_mps, obstacle.vy_mps, risk,
                         remaining, self.tracker_emergency_decel)
        elif self._reported_emergency is not None:
            self._reported_emergency = None
            self.previous_target_speed = min(speed, target_speed)
            log.info("十字路口紧急制动解除，当前车速 %.2f m/s，等待制动释放", speed)

        recovery = self._brake_recovery_s > 0.0 or (
            brake_echo is not None and brake_echo > 0.02
        )
        if not emergency_braking:
            self._brake_recovery_s = max(0.0, self._brake_recovery_s - step_s)
        # 红灯或让行仍有制动距离时用渐变目标。靠近停止点且所需减速增大时立即响应。
        stopping = (self.red_stop or self.yielding) and front_distance is not None
        clear_gap = (self.path_blocker is None
                     or self.path_blocker.bumper_gap_m > self.settings.follow_desired_gap_m + self.ego_length)
        clear_green = (
            self.signal.state == "green" and not stopping and not emergency_braking
            and clear_gap and not self.intersection_blocked and self.conflict is None
        )
        if was_stopping and clear_green and target_speed > speed:
            # 放行时从实际车速恢复，不延续上一帧的停车目标和负踏板。
            self.previous_target_speed = max(speed, self.previous_target_speed or 0.0)
            if self.tracker.pedal < 0.0:
                self.tracker.resync(0.0, speed)
            log.info("十字路口绿灯放行 | 车速 %.2f m/s | 回显刹车 %.3f", speed, brake_echo or 0.0)
        stopping_distance = speed * self._BRAKE_RESPONSE_S + speed**2 / (2.0 * self._STOP_APPROACH_DECEL_MPS2)
        urgent_stop = (stopping and target_speed < speed - 0.05
                       and front_distance - self.settings.red_stop_front_m <= stopping_distance)
        following = phase == "跟随前车"
        planned_speed = target_speed
        target_speed = self._slew_target_speed(
            0.0 if emergency_braking else target_speed, step_s,
            allow_immediate_drop=(emergency_braking or urgent_stop or (stopping and target_speed <= 0.05)
                                  or (following and target_speed < speed)),
            approaching=stopping or following or phase == "路口减速",
        )
        decel = 2.5 if urgent_stop and not emergency_braking else self.tracker_emergency_decel
        brake_only = (
            emergency_braking or urgent_stop or recovery or target_speed <= 0.05
            or gear_echo not in (None, "D") or (brake_echo or 0.0) > 0.02
        )
        near_line = front_distance is not None and abs(front_distance) <= self.settings.red_detection_zone_m
        # 起步无响应时，线前可申请一次驻车重试。车头越线后只允许 D 挡小步探测。
        self.tracker.park_retry_allowed = near_line and front_distance > 0.0
        self.tracker.green_left_s = self._green_left
        self.tracker.rolling_release = clear_green and near_line and not brake_only
        retry = self.tracker.green_retry(
            allowed=clear_green and near_line
                    and min(planned_speed, self.tracker.speed_ceiling_mps) > 0.1
                    and self._brake_recovery_s <= 0.0,
            red_stop=self.red_stop, position=(state.x, state.y), speed=speed,
            elapsed_s=elapsed_s, gear_echo=gear_echo, brake_echo=brake_echo, throttle_echo=throttle_echo,
        )
        if retry:
            phase, target_speed = retry, 0.0
            self.previous_target_speed = 0.0
            throttle, brake = self.tracker.hold(0.0, speed, step_s, fixed=True)
        elif (clear_green and near_line and planned_speed > speed and not self._brake_recovery_s
              and (brake_echo or 0.0) > 0.01):
            throttle, brake = self.tracker.hold(0.0, speed, step_s, fixed=True)
            phase = "绿灯松刹"
        else:
            start = self.tracker.start_from_rest(
                progress_m=projection.station_m, speed=speed,
                target_speed=0.0 if emergency_braking or urgent_stop or recovery else min(planned_speed, target_speed),
                elapsed_s=elapsed_s, gear_echo=gear_echo, brake_echo=brake_echo,
                throttle_echo=throttle_echo,
            )
            if start is not None:
                throttle, phase = start
                brake = 0.0
            else:
                throttle, brake = self.tracker.update(
                    target_speed, speed, step_s, decel,
                    brake_only=brake_only,
                    throttle_echo=throttle_echo, brake_echo=brake_echo,
                )

        if (stopping or phase == "路口减速") and not emergency_braking and brake > self._STOP_BRAKE_MAX:
            # 刹车回显可能领先轮端减速多帧，尤其是接近停车时目标降至零的最后一脚。
            # 同时校正踏板内部值，避免下一帧沿用未执行的过大制动。真实冲突保留避碰权限。
            brake = self._STOP_BRAKE_MAX
            self.tracker.pedal = -brake
        hold_requested = (self.red_stop or self.yielding or emergency_braking) \
            and target_speed <= 0.05
        if not hold_requested:
            self.hold_latched = False
        elif speed <= self.settings.hold_speed_mps:
            self.hold_latched = True
        holding = hold_requested and self.hold_latched
        if holding:
            self.hold_pedal = min(
                self.settings.hold_brake, ParkHold.SETTLE_BRAKE,
                self.hold_pedal + self.settings.hold_brake_ramp_per_s * step_s,
            )
            self.stopped_front_m = front_distance
        else:
            self.hold_pedal = max(
                0.0,
                self.hold_pedal - self.settings.hold_brake_ramp_per_s * step_s,
            )
            if self.red_stop or self.yielding:
                self.stopped_front_m = None
        if holding:
            throttle = 0.0
            brake = max(brake, self.hold_pedal)
            if speed <= self.settings.hold_speed_mps:
                brake = min(brake, ParkHold.SETTLE_BRAKE_MAX)

        stage = self._stage(remaining, front_distance, phase)
        return Control(
            throttle=throttle,
            brake=brake,
            steering=steering,
            left_blinker=False,
            right_blinker=False,
            stage=stage,
            remaining_m=remaining,
            lateral_m=projection.lateral_m,
            offset_m=0.0,
            lead_gap_m=None if self.lead is None else self.lead.bumper_gap_m,
            lead_speed_mps=None if self.lead is None
            else self.lead.forward_speed_mps,
            target_speed_mps=target_speed,
            curvature_1pm=curvature,
            phase=phase,
            junction_remaining_m=None if self.stop_line_station is None
            else self.stop_line_station - projection.station_m,
            conflict_id=None if self.conflict is None
            else self.conflict.vehicle_id,
            conflict_time_s=None if self.conflict is None
            else self.conflict.time_s,
            yielding=self.yielding,
            signal_state=self.signal.state,
            signal_remaining_s=self.signal.remaining_s,
            stop_line_distance_m=front_distance,
            red_stop=self.red_stop,
            red_violation=self.red_violation,
            stopped_front_m=self.stopped_front_m,
            park=(holding and (front_distance is None or front_distance >= 0.0))
                 or retry == self.tracker.RETRY_PARK,
        )

    # -------------------------------------------------------------- 信号灯状态
    def in_signal_zone(self, front_distance: float | None) -> bool:
        """路口范围内不插入升挡脉冲，避免松刹时把瞬时掉速误判成限速。"""
        return (front_distance is not None
                and -self.settings.intersection_clear_radius_m - self.ego_length
                <= front_distance <= self.settings.signal_preview_m)

    def _wait_for_next_green(self, distance: float) -> bool:
        cfg = self.settings
        speed = self.last_speed
        # 高速时提前到制动距离以外判断。远处不因过早看到短绿灯而牺牲巡航。
        preview = (speed * self._BRAKE_RESPONSE_S + speed**2 / (2 * cfg.red_decel_mps2)
                   + cfg.red_stop_front_m + cfg.red_approach_speed_mps**2 / (2 * self._FINAL_DECEL_MPS2))
        if self._green_left is None or distance > max(cfg.signal_preview_m, preview):
            return False
        eta = arrival_time(max(0., distance), speed, cfg.intersection_speed_mps,
                           min(cfg.target_rise_rate_mps2, cfg.conflict_prediction_accel_mps2),
                           cfg.red_decel_mps2)
        if speed < cfg.hold_speed_mps:
            eta += self._RESTART_DELAY_S
        # 前车在停止线前尚未驶离时，本车到线时间也受其速度限制。
        lead = self.path_blocker
        if lead is not None and lead.bumper_gap_m < distance and lead.forward_speed_mps > 0.1:
            eta = max(eta, (distance - lead.bumper_gap_m + cfg.follow_min_gap_m) / lead.forward_speed_mps)
        margin = self._GREEN_GUARD_S
        if self._green_wait:
            margin += 0.35
        elif speed >= 1.0 and distance >= 0.0:
            # 松刹后仍在掉速时，不假设能立刻提速到路口限速。在可停车区提前决策。
            if speed < cfg.intersection_speed_mps and self.accel_filtered <= 0.0:
                eta = max(eta, distance / speed)
            # 已经接近停止线且绿灯足以通过时，不在最后几帧为固定时间余量急刹。
            # 留下至少三个 30 Hz 采样周期，灯色一旦改变立即按新状态决策。
            stop_room = speed * self._BRAKE_RESPONSE_S + speed**2 / (2 * cfg.red_decel_mps2)
            margin = max(0.10, margin * min(1.0, distance / stop_room))
        wait = self._green_left <= eta + margin
        if wait and not self._green_wait:
            log.info("十字路口绿灯余时不足 | 余时 %.2f s | 预计到线 %.2f s | 车头距线 %.2f m | 车速 %.2f m/s",
                     self._green_left, eta, distance, speed)
        return wait

    def _update_signal_state(self, front_distance: float | None, elapsed_s: float) -> None:
        state = self.signal.state
        key = (state, self.signal.road_id, self.signal.light_id, self.signal.source, self.signal.candidates)
        if key != self._last_signal_key:
            log.info("十字路口选灯 | %s | 道路 %s 灯号 %s 灯色 %s | 附近灯(道路,灯号,灯色,距离m) %s",
                     self.signal.source, self.signal.road_id, self.signal.light_id, state, self.signal.candidates)
            self._last_signal_key = key
        self._green_left = self._countdown.observe(self.signal, elapsed_s)
        if self.stop_line_station is None or front_distance is None:
            self.red_stop = self._green_wait = False
            return

        # 仅在合法放行时进入路口才允许随后清空。红灯已开始停车即使车头轻微
        # 越线，仍须完成制动，不能在红灯下恢复巡航或要求倒车纠正位置。
        was_stopping = self.red_stop
        if front_distance > 0.30:
            self._entered_on_go = False
        crossed = self.previous_front_distance is not None and self.previous_front_distance >= 0.0 > front_distance
        if front_distance < -self.ego_length or (
                crossed and state == "green" and not was_stopping and not self.yielding):
            self._entered_on_go = True
        if self._entered_on_go:
            self.red_stop = self._green_wait = False
        elif state == "green":
            self._green_wait = self._wait_for_next_green(front_distance)
            self.red_stop = self._green_wait
        elif state == "yellow":
            self.red_stop = was_stopping or front_distance > self.settings.yellow_commit_distance_m
            self._green_wait = False
        else:
            self.red_stop = True
            self._green_wait = False
        if front_distance < 0.0 and not self.red_stop and self.last_speed > self.settings.hold_speed_mps:
            self._entered_on_go = True
        if crossed:
            if self.red_stop:
                log.warning("十字路口停车时车头越线 %.2f m，维持停车请求直至放行", -front_distance)
            self.red_violation = self.red_violation or state == "red"
            log.info("十字路口车头过线 | 进口灯道路 %s 灯号 %s 灯色 %s | 剩余时间 %s | 车速 %.1f km/h",
                     self.signal.road_id, self.signal.light_id, state,
                     self.signal.remaining_s, self.last_speed * 3.6)
        self.previous_front_distance = front_distance

    def _stop_center_station(self) -> float | None:
        if self.stop_line_station is None:
            return None
        return self.stop_line_station - 0.5 * self.ego_length \
            - self.settings.red_stop_front_m

    # -------------------------------------------------------------- 让行决策
    def _update_yield(self, station: float, step_s: float) -> None:
        if self.stop_line_station is None or self.red_stop:
            self.yielding = False
            return
        if station > self.stop_line_station + 1.0 and self._entered_on_go:
            self.yielding = False
            self.clear_elapsed = 0.0
            return
        if self.conflict is not None or self.intersection_blocked:
            self.clear_elapsed = 0.0
            if station >= self.stop_line_station - self.settings.yield_activation_m:
                self.yielding = True
            return
        if not self.yielding:
            return
        self.clear_elapsed += step_s
        if self.clear_elapsed >= self.settings.clear_dwell_s:
            self.yielding = False
            self.clear_elapsed = 0.0

    def _predict_conflict(self, station: float, speed: float,
                          obstacles: tuple[ObservedVehicle, ...]
                          ) -> _Conflict | None:
        if self.stop_line_station is None:
            return None
        if station > self.stop_line_station + 1.0 and self._entered_on_go:
            return None
        horizon = self.settings.conflict_horizon_s
        step = self.settings.conflict_time_step_s
        accel = self.settings.conflict_prediction_accel_mps2
        vmax = self.settings.intersection_speed_mps
        arrivals = None
        best: _Conflict | None = None
        for obj in obstacles:
            if not all(math.isfinite(v) for v in (
                obj.x, obj.y, obj.vx_mps, obj.vy_mps,
                obj.length_m, obj.width_m,
            )) or min(obj.length_m, obj.width_m) <= 0.0:
                continue
            if self._is_same_lane_lead(obj, station):
                continue
            clearance = 0.5 * (self.ego_width + obj.width_m) \
                + self.settings.conflict_margin_m
            # 带速接近时，既检查原低速预测，也覆盖从实际车速减到路口限速的轨迹。
            if arrivals is None:
                arrivals = intersection_arrival_samples(
                    self.curve_plan, station, speed, horizon, step, accel, vmax, lambda _: vmax,
                )
            for time_s, points, margin in arrivals:
                ox = obj.x + obj.vx_mps * time_s
                oy = obj.y + obj.vy_mps * time_s
                if any(math.hypot(px - ox, py - oy) <= clearance + margin for px, py in points):
                    if best is None or time_s < best.time_s:
                        best = _Conflict(obj.id, time_s)
                    break
        return best

    def _intersection_occupied(
        self, obstacles: tuple[ObservedVehicle, ...]
    ) -> bool:
        """路口中心附近仍有车辆或行人时，绿灯也不驶入。"""
        if self.stop_line_station is None:
            return False
        sample = min(self.path.length_m, self.stop_line_station + 4.0)
        center_x, center_y, _ = self.path.point_at(sample)
        for obj in obstacles:
            if self._is_same_lane_lead(obj, self.stop_line_station):
                heading = self.path.point_at(
                    min(self.path.length_m, self.stop_line_station + 4.0)
                )[2]
                forward = math.cos(heading) * obj.vx_mps \
                    + math.sin(heading) * obj.vy_mps
                if forward > 1.0:
                    continue
            if math.hypot(obj.x - center_x, obj.y - center_y) \
                    <= self.settings.intersection_clear_radius_m:
                return True
        return False

    def _emergency_conflict(self, state: VehicleState,
                            obstacles: tuple[ObservedVehicle, ...]) -> tuple[ObservedVehicle, float] | None:
        """用两车当前航向和相对速度求车身安全边界首次相交的时刻。"""
        ego_vx = state.speed_mps * math.cos(state.yaw_rad)
        ego_vy = state.speed_mps * math.sin(state.yaw_rad)
        horizon = self._EMERGENCY_HORIZON_S
        clearance = self._EMERGENCY_CLEARANCE_M
        ego_radius = math.hypot(state.length_m, state.width_m) / 2.0
        earliest = None
        for obj in obstacles:
            if min(obj.length_m, obj.width_m) <= 0.0 or not all(math.isfinite(v) for v in (
                obj.x, obj.y, obj.yaw_rad, obj.vx_mps, obj.vy_mps, obj.length_m, obj.width_m,
            )):
                continue
            dx, dy = obj.x - state.x, obj.y - state.y
            rel_vx, rel_vy = obj.vx_mps - ego_vx, obj.vy_mps - ego_vy
            body_reach = ego_radius + math.hypot(obj.length_m, obj.width_m) / 2.0 + 2.0 * clearance
            search_radius = max(self.settings.emergency_distance_m, body_reach) + math.hypot(rel_vx, rel_vy) * horizon
            if math.hypot(dx, dy) > search_radius:
                continue

            # 在两个车身的四条轴上求投影重叠的时间区间，再取公共区间。
            enter, leave = 0.0, horizon
            for axis_yaw in (state.yaw_rad, state.yaw_rad + math.pi / 2,
                             obj.yaw_rad, obj.yaw_rad + math.pi / 2):
                ax, ay = math.cos(axis_yaw), math.sin(axis_yaw)
                offset = dx * ax + dy * ay
                velocity = rel_vx * ax + rel_vy * ay
                extent = (_half_extent(state.length_m, state.width_m, state.yaw_rad - axis_yaw)
                          + _half_extent(obj.length_m, obj.width_m, obj.yaw_rad - axis_yaw) + clearance)
                if abs(velocity) <= 1e-9:
                    if abs(offset) > extent:
                        break
                    continue
                a, b = (-extent - offset) / velocity, (extent - offset) / velocity
                enter, leave = max(enter, min(a, b)), min(leave, max(a, b))
                if enter > leave:
                    break
            else:
                if earliest is None or enter < earliest[1]:
                    earliest = (obj, enter)
        return earliest

    # -------------------------------------------------------------- 前车识别
    def _observe_motion(self, obstacles: tuple[ObservedVehicle, ...], elapsed_s: float
                        ) -> tuple[tuple[ObservedVehicle, ...], tuple[ObservedVehicle, ...]]:
        """同号脚本车按上一帧位置分别关联，用近期世界坐标位移校验速度矢量。"""
        current = {}
        checked = []
        new_motion = []
        for obj in obstacles:
            if not all(map(math.isfinite, (obj.x, obj.y, obj.yaw_rad, obj.length_m, obj.width_m))) \
                    or min(obj.length_m, obj.width_m) <= 0.0:
                continue
            histories = self._motion_history.get(obj.id, [])
            history = deque()
            if histories:
                def distance(track):
                    _, x, y = track[-1]
                    return math.hypot(obj.x - x, obj.y - y)

                nearest = min(histories, key=distance)
                dt = elapsed_s - nearest[-1][0]
                if (0 < dt <= self._VELOCITY_WINDOW_S
                        and distance(nearest) <= MAX_TRAFFIC_SPEED_MPS * dt + 0.05):
                    histories.remove(nearest)
                    history = nearest
            history.append((elapsed_s, obj.x, obj.y))
            while elapsed_s - history[0][0] > self._VELOCITY_WINDOW_S:
                history.popleft()
            current.setdefault(obj.id, []).append(history)
            t, x, y = history[0]
            dt = elapsed_s - t
            estimate = ((obj.x - x) / dt, (obj.y - y) / dt) if dt >= self._VELOCITY_MIN_S else None
            vx, vy = reliable_velocity(obj.vx_mps, obj.vy_mps, estimate)
            if (vx, vy) != (obj.vx_mps, obj.vy_mps):
                # 横穿车刚起步时，窗口差分会滞后。近距离避碰还要检查方向可信的即时速度。
                speed = math.hypot(obj.vx_mps, obj.vy_mps)
                lateral = obj.vy_mps * math.cos(obj.yaw_rad) - obj.vx_mps * math.sin(obj.yaw_rad)
                if 0.1 < speed <= MAX_TRAFFIC_SPEED_MPS and abs(lateral) <= max(1., 0.3 * speed):
                    new_motion.append(obj)
                if not self._bad_velocity_logged:
                    log.info("十字路口障碍 #%s 速度回显 (%+.2f, %+.2f) m/s 与位置或速度范围不符，"
                             "改用位移估速，样本不足时按静止处理", obj.id, obj.vx_mps, obj.vy_mps)
                    self._bad_velocity_logged = True
                obj = replace(obj, vx_mps=vx, vy_mps=vy)
            checked.append(obj)
        self._motion_history = current
        return tuple(checked), tuple(new_motion)

    def _project_object(self, obj: ObservedVehicle
                        ) -> tuple[float, float, float]:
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
            if overshoot > 1.0:
                raise ValueError("障碍车辆已越过参考路径终点。")
        return projection.station_m, projection.lateral_m, projection.distance_m

    def _is_same_lane_lead(self, obj: ObservedVehicle,
                           ego_station: float) -> bool:
        try:
            obj_station, _, distance = self._project_object(obj)
        except ValueError:
            return False
        if distance > self.settings.same_lane_half_width_m + 0.4:
            return False
        if obj_station <= ego_station + 0.2:
            return False
        heading = self.path.point_at(obj_station)[2]
        forward_speed = math.cos(heading) * obj.vx_mps \
            + math.sin(heading) * obj.vy_mps
        return forward_speed > -0.5

    def _select_leads(self, station: float,
                      obstacles: tuple[ObservedVehicle, ...]) -> tuple[_Lead | None, _Lead | None]:
        lead = blocker = None
        ego_extent = 0.5 * self.ego_length
        # 高速接近排队车辆时，看到前车的距离必须覆盖正常减速、制动延迟和停车净距。
        speed = max(self.last_speed, self.settings.cruise_speed_mps)
        preview = (self.settings.follow_desired_gap_m + speed * self._BRAKE_RESPONSE_S
                   + speed**2 / (2 * self.settings.red_decel_mps2))
        for obj in obstacles:
            try:
                obj_station, obj_lateral, distance = self._project_object(obj)
            except ValueError:
                continue
            corridor = 0.5 * (self.ego_width + obj.width_m) + 0.35
            if distance > max(self.settings.same_lane_half_width_m, corridor):
                continue
            center_gap = obj_station - station
            if center_gap <= 0.2:
                continue
            heading = self.path.point_at(obj_station)[2]
            forward_speed = math.cos(heading) * obj.vx_mps \
                + math.sin(heading) * obj.vy_mps
            if forward_speed < -0.5:
                continue
            obj_extent = _half_extent(obj.length_m, obj.width_m,
                                      obj.yaw_rad - heading)
            if center_gap > max(self.settings.lead_search_m, preview + ego_extent + obj_extent):
                continue
            candidate = _Lead(
                vehicle=obj,
                station_m=obj_station,
                lateral_m=obj_lateral,
                center_gap_m=center_gap,
                bumper_gap_m=center_gap - ego_extent - obj_extent,
                forward_speed_mps=max(0.0, forward_speed),
            )
            if (distance <= self.settings.same_lane_half_width_m
                    and (lead is None or candidate.bumper_gap_m < lead.bumper_gap_m)):
                lead = candidate
            if distance <= corridor and (blocker is None or candidate.bumper_gap_m < blocker.bumper_gap_m):
                blocker = candidate
        return lead, blocker

    # -------------------------------------------------------------- 速度控制
    def _slew_target_speed(self, target_mps: float, step_s: float, *,
                           allow_immediate_drop: bool = False, approaching: bool = False) -> float:
        if self.previous_target_speed is None:
            self.previous_target_speed = target_mps
            return target_mps
        if not allow_immediate_drop:
            rate = self.settings.target_drop_rate_mps2
            if approaching:
                rate = max(rate, self.settings.red_decel_mps2 + 0.2)
            max_drop = rate * step_s
            target_mps = max(target_mps, self.previous_target_speed - max_drop)
        max_rise = self.settings.target_rise_rate_mps2 * step_s
        target = min(target_mps, self.previous_target_speed + max_rise)
        self.previous_target_speed = target
        return target

    def _target_speed(self, station_m: float, remaining_m: float,
                      speed: float, front_distance: float | None
                      ) -> tuple[float, float, str]:
        target, curvature, phase = self.curve_plan.road_target(station_m, remaining_m, speed)

        if front_distance is not None and front_distance >= -2.0 and not (self.red_stop or self.yielding):
            approach_speed = self.settings.intersection_speed_mps
            # 正常放行时只在停止线附近收至路口车速，给制动建立和灯色变化留余量。
            zone = (self.settings.red_stop_front_m + self.settings.stop_margin_m
                    + approach_speed**2 / (2.0 * self.settings.red_decel_mps2))
            if self.signal.state not in ("green", "yellow"):
                zone = self.settings.signal_preview_m
            until_zone = max(0.0, front_distance - zone - speed * self._BRAKE_RESPONSE_S)
            approach_limit = math.sqrt(approach_speed**2 + 2.0 * self.settings.red_decel_mps2 * until_zone)
            # 没有可信倒计时也能通行，但只在近线降低车速，给突变红灯留出制动空间。
            if self.signal.state == "green" and self._green_left is None and front_distance >= 0.0:
                crawl = min(approach_speed, self._UNTIMED_CROSSING_MPS)
                room = max(0., front_distance - self.settings.red_stop_front_m - speed * self._BRAKE_RESPONSE_S)
                approach_limit = min(approach_limit, math.sqrt(crawl**2 + 2 * self.settings.red_decel_mps2 * room))
            if approach_limit < target:
                target, phase = approach_limit, "路口减速"

        blocker = self.path_blocker
        if blocker is not None:
            gap_error = blocker.bumper_gap_m - self.settings.follow_desired_gap_m
            # 解 Δv·响应时间 + Δv²/(2a) ≤ 可用净距，提前跟上排队车的速度。
            # 近车仍以间距反馈收口，绿灯后前车未驶离时保持相同约束。
            decel = self.settings.red_decel_mps2
            delay_speed = decel * self._BRAKE_RESPONSE_S
            safe_closing = math.sqrt(delay_speed**2 + 2 * decel * max(0., gap_error)) - delay_speed
            follow_target = blocker.forward_speed_mps + min(self.settings.gap_gain * gap_error, safe_closing)
            if follow_target < target:
                target, phase = max(0.0, follow_target), "跟随前车"
            closing = max(0.0, speed - blocker.forward_speed_mps)
            margin = blocker.bumper_gap_m - self.settings.follow_min_gap_m
            if margin <= 0.05:
                target, phase = 0.0, "车距不足，制动"
                self.tracker_emergency_decel = 4.5
            else:
                needed = 0.0 if closing <= 0.05 else (
                    closing * closing / (2.0 * max(margin - 0.25, 0.05)) + 0.3
                )
                # 延迟响应使所需减速度在临界值附近摆动，稳定降到退出阈值后再恢复跟车。
                threshold = (self._FOLLOW_BRAKE_OFF_MPS2 if self.tracker_emergency_decel is not None
                             else self._FOLLOW_BRAKE_ON_MPS2)
                if needed > threshold:
                    target, phase = 0.0, "紧急制动"
                    self.tracker_emergency_decel = min(4.5, needed)
                else:
                    self.tracker_emergency_decel = None
        else:
            self.tracker_emergency_decel = None

        if self.emergency:
            target, phase = 0.0, "紧急制动"
            self.tracker_emergency_decel = 4.5

        if self.tracker_emergency_decel is not None:
            return target, curvature, phase

        if self.red_stop:
            approach_target = target
            target = self._stop_envelope(
                station_m, self._stop_center_station(), target
            )
            if target < approach_target:
                if self._green_wait:
                    phase = "绿灯余时不足，停车"
                elif front_distance is not None and front_distance <= self.settings.red_detection_zone_m:
                    phase = "红灯停车"
                else:
                    phase = "红灯减速"
        elif self.yielding:
            target = self._stop_envelope(
                station_m, self._stop_center_station(), target
            )
            phase = "让行停车"

        if phase == "路口减速" and self.signal.state == "yellow" \
                and front_distance is not None \
                and front_distance <= self.settings.yellow_commit_distance_m:
            phase = "黄灯通过"

        if self.red_stop or self.yielding:
            return max(0.0, target), curvature, phase
        if remaining_m <= 0.0:
            target = min(target, self.settings.finish_speed_mps)
            phase = "通过终点"
        elif remaining_m <= self.settings.finish_zone_m:
            envelope = math.sqrt(
                2.0 * self.settings.finish_decel_mps2
                * max(remaining_m - self.settings.stop_margin_m, 0.0)
            )
            finish_limit = max(self.settings.finish_speed_mps, envelope)
            if finish_limit < target:
                target = finish_limit
                phase = "接近终点"

        return max(0.0, target), curvature, phase

    def _stop_envelope(self, station_m: float, stop_center: float | None,
                       target: float) -> float:
        if stop_center is None:
            return target
        usable = stop_center - station_m - self.settings.stop_margin_m
        if usable <= 0.5:
            return 0.0
        slow = self.settings.red_approach_speed_mps
        final_decel = min(self.settings.red_decel_mps2, self._FINAL_DECEL_MPS2)
        final_distance = slow**2 / (2.0 * final_decel)
        # 先减至缓刹速度，再连续收至停车点。高速段为踏板延迟留出距离。
        extra = max(0.0, usable - final_distance - self._BRAKE_RESPONSE_S * max(0., self.last_speed - slow))
        envelope = math.sqrt(2.0 * final_decel * min(usable, final_distance)
                             + 2.0 * self.settings.red_decel_mps2 * extra)
        return min(target, envelope)

    # -------------------------------------------------------------- 转向控制
    def _steering_control(self, state: VehicleState, projection: Projection,
                          speed: float, step_s: float) -> float:
        station_m = projection.station_m
        if station_m >= self.path.length_m - 0.05:
            _, _, final_heading = self.path.point_at(self.path.length_m)
            heading_error = math.remainder(final_heading - state.yaw_rad, math.tau)
            target = -1.3 * heading_error
        else:
            target = self.curve_plan.steering.track_command(
                self.curve_plan, projection, state.yaw_rad, speed,
                travel_yaw=getattr(state, "travel_yaw_rad", None), position=(state.x, state.y),
            )
        self.steering = self.curve_plan.steering.smooth_command(target, self.steering, step_s)
        return self.steering

    # ------------------------------------------------------------------ 输出
    def _stage(self, remaining_m: float, front_distance: float | None,
               phase: str) -> str:
        if remaining_m <= 0.0:
            return "通过终点"
        if self.emergency:
            return "紧急制动"
        if self.red_stop and self._green_wait:
            return "绿灯余时不足，停车"
        if self.red_stop and phase in ("红灯减速", "红灯停车"):
            if self.last_speed <= self.settings.hold_speed_mps \
                    and front_distance is not None \
                    and front_distance <= self.settings.red_detection_zone_m + 1.0:
                return "红灯停车"
            return "红灯减速"
        if self.yielding:
            return "让行"
        if front_distance is not None:
            if -12.0 <= front_distance <= 10.0:
                return "通过路口"
            if phase == "路口减速":
                return "路口减速"
        if self.lead is not None:
            return "跟车"
        return "巡航"

    def _control(self, throttle: float, brake: float, steering: float,
                 remaining_m: float, projection: Projection,
                 target_speed_mps: float, curvature: float,
                 phase: str, front_distance: float | None) -> Control:
        return Control(
            throttle=throttle,
            brake=brake,
            steering=steering,
            left_blinker=False,
            right_blinker=False,
            stage=phase,
            remaining_m=remaining_m,
            lateral_m=projection.lateral_m,
            offset_m=0.0,
            lead_gap_m=None if self.lead is None else self.lead.bumper_gap_m,
            lead_speed_mps=None if self.lead is None
            else self.lead.forward_speed_mps,
            target_speed_mps=target_speed_mps,
            curvature_1pm=curvature,
            phase=phase,
            junction_remaining_m=None if self.stop_line_station is None
            else self.stop_line_station - projection.station_m,
            conflict_id=None if self.conflict is None
            else self.conflict.vehicle_id,
            conflict_time_s=None if self.conflict is None
            else self.conflict.time_s,
            yielding=self.yielding,
            signal_state=self.signal.state,
            signal_remaining_s=self.signal.remaining_s,
            stop_line_distance_m=front_distance,
            red_stop=self.red_stop,
            red_violation=self.red_violation,
            stopped_front_m=self.stopped_front_m,
        )
