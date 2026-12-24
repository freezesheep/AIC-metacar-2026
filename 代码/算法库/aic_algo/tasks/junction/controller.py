"""丁字路口通行（附件一 2.17）的路径跟踪、路口识别与让行控制。

车辆沿平台路线从支路驶向主路，在无信号灯的丁字路口观察其他交通
参与者。接近路口时先降到路口限速；用匀速/匀加速预测自车与各车的
未来位置，若会在路口冲突，就在路口前的让行线停车，直到冲突消失并
确认安全后再起步。进入路口后不再停在路口中央，只用紧急制动处理
近距离危险。横向采用纯跟踪，纵向采用净距跟随与 ``PedalTracker``。
"""

import logging
import math
from dataclasses import dataclass, replace

from ...core.curve_planning import CurvePlan, SteeringResponse
from .drive import PedalTracker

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
class JunctionSettings:
    """丁字路口通行的可调参数，入口通过构造该对象修改。"""

    cruise_speed_kmh: float = 20.0             # 无阻碍时的巡航速度
    junction_speed_kmh: float = 12.0           # 距路口和转弯时的最高车速
    lane_width_m: float = 3.5                  # 道路数据不可用时的车道宽度
    lookahead_min_m: float = 2.2               # 纯跟踪最小前视距离
    lookahead_speed_gain_s: float = 0.50       # 前视距离随车速增加的比例
    lookahead_max_m: float = 11.0              # 高速直道给转向延迟留出距离，急弯仍按曲率缩短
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
    stop_margin_m: float = 0.10                # 黄线/终点速度包络留出的余量
    finish_done_m: float = 1.0                 # 越过终点该距离后制动
    stop_brake_max: float = 0.12               # 越过终点后的制动力上限
    stop_brake_ramp_per_s: float = 0.5         # 越过终点后制动力上升率
    target_drop_rate_mps2: float = 1.2         # 目标车速最大下降率
    smooth_curve_control = True
    target_rise_rate_mps2: float = 1.0         # 目标车速最大上升率

    # ---------------------------------------------------------------- 路口与让行
    junction_window_m: float = 6.0             # 检测转弯所用的航向差分窗口
    junction_turn_threshold_rad: float = math.radians(25.0)  # 判定路口的转角
    turn_entry_heading_rad: float = math.radians(5.0)  # 判定开始转弯的航向偏差
    junction_preview_m: float = 22.0           # 距路口该距离内按路口限速行驶
    yield_offset_m: float = 5.0                # 让行停车线在转弯中心之前的位置
    yield_activation_m: float = 15.0           # 距停车线该距离内才因冲突停车
    yield_decel_mps2: float = 1.0              # 让行停车速度包络的规划减速度
    yield_horizon_s: float = 10.0              # 冲突预测时间窗
    conflict_margin_m: float = 1.0             # 两车中心之外的额外横向/纵向余量
    conflict_time_step_s: float = 0.25         # 冲突预测的离散步长
    yield_prediction_accel_mps2: float = 1.0   # 预测自车起步快慢的加速度
    clear_dwell_s: float = 0.6                 # 冲突消失后确认安全的时间
    release_gap_m: float = 30.0                # 路口附近该距离内仍有车驶向路口时继续等待
    release_lateral_m: float = 2.5             # 判定车辆位于路口车道内的横向范围
    release_sample_offset_m: float = 6.0       # 从路口中心向出口方向取样，取主路切向
    hold_brake: float = 0.60                   # 让行停稳后的制动力
    hold_brake_ramp_per_s: float = 1.0         # 让行制动力上升率
    hold_speed_mps: float = 0.15               # 判定让行停稳的车速
    emergency_distance_m: float = 4.5          # 触发紧急制动的中心距离
    follow_desired_gap_m: float = 9.0          # 跟车目标车身净距
    follow_min_gap_m: float = 5.0              # 评分/安全下限 5 m
    gap_gain: float = 0.8                      # 间距误差到速度补偿的增益，1/s
    same_lane_half_width_m: float = 2.0        # 同车道横向判定半宽
    lead_search_m: float = 55.0                # 前车搜索距离

    def __post_init__(self) -> None:
        if not (math.isfinite(self.cruise_speed_kmh) and self.cruise_speed_kmh > 0.0):
            raise ValueError("巡航速度应为正的有限数值。")
        if not 0.0 < self.junction_speed_kmh < self.cruise_speed_kmh:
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
        if not 2.0 <= self.junction_window_m <= 12.0:
            raise ValueError("路口检测窗口应在 2~12 m 内。")
        if not math.radians(10.0) <= self.junction_turn_threshold_rad \
                <= math.radians(60.0):
            raise ValueError("路口判定转角应在 10~60° 内。")
        if not math.radians(2.0) <= self.turn_entry_heading_rad \
                <= math.radians(15.0):
            raise ValueError("转弯起点航向偏差应在 2~15° 内。")
        if not 8.0 <= self.junction_preview_m <= 50.0:
            raise ValueError("路口减速预览距离应在 8~50 m 内。")
        if not 2.0 <= self.yield_offset_m <= 12.0:
            raise ValueError("让行停车线前移距离应在 2~12 m 内。")
        if not 5.0 <= self.yield_activation_m <= 30.0:
            raise ValueError("让行激活距离应在 5~30 m 内。")
        if not 0.2 <= self.yield_decel_mps2 <= 3.0:
            raise ValueError("让行规划减速度应在 0.2~3 m/s² 内。")
        if not 3.0 <= self.yield_horizon_s <= 15.0:
            raise ValueError("冲突预测时间窗应在 3~15 s 内。")
        if not 0.2 <= self.conflict_margin_m <= 2.0:
            raise ValueError("冲突安全余量应在 0.2~2 m 内。")
        if not 0.1 <= self.conflict_time_step_s <= 0.5:
            raise ValueError("冲突预测步长应在 0.1~0.5 s 内。")
        if not 0.3 <= self.yield_prediction_accel_mps2 <= 2.0:
            raise ValueError("自车预测加速度应在 0.3~2 m/s² 内。")
        if not 0.0 <= self.clear_dwell_s <= 2.0:
            raise ValueError("冲突消失确认时间应在 0~2 s 内。")
        if not 4.0 <= self.release_gap_m <= 40.0:
            raise ValueError("路口放行净空应在 4~40 m 内。")
        if not 1.5 <= self.release_lateral_m <= 4.0:
            raise ValueError("路口放行横向范围应在 1.5~4 m 内。")
        if not 3.0 <= self.release_sample_offset_m <= 20.0:
            raise ValueError("路口出口取样距离应在 3~20 m 内。")
        if not 0.2 <= self.hold_brake <= 0.9:
            raise ValueError("让行保持制动力应在 0.2~0.9 内。")
        if not 0.2 <= self.hold_brake_ramp_per_s <= 3.0:
            raise ValueError("让行制动力上升率应在 0.2~3 /s 内。")
        if not 0.02 <= self.hold_speed_mps <= 0.4:
            raise ValueError("让行停稳车速应在 0.02~0.4 m/s 内。")
        if not 2.0 <= self.emergency_distance_m <= 8.0:
            raise ValueError("紧急制动距离应在 2~8 m 内。")
        if not 3.0 <= self.follow_min_gap_m < self.follow_desired_gap_m <= 20.0:
            raise ValueError("目标净距应大于评分下限且不超过 20 m。")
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
    def junction_speed_mps(self) -> float:
        return self.junction_speed_kmh / 3.6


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
        self._projection_blocks = ()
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
    def prepare_projection_index(self) -> None:
        """坡后预规划时给长路径建静态包围圆。普通路口和未预规划的路线仍遍历全部线段。"""
        block_size = 24
        if self._projection_blocks or len(self._segment_length) <= block_size:
            return
        blocks = []
        for start in range(0, len(self._segment_length), block_size):
            stop = min(start + block_size, len(self._segment_length))
            # 圆心是块内的真实顶点。圆覆盖所有端点，也覆盖块内的完整线段。
            cx, cy = self.points[(start + stop) // 2]
            radius = max(math.hypot(px - cx, py - cy) for px, py in self.points[start:stop+1])
            blocks.append((cx, cy, radius, range(start, stop)))
        self._projection_blocks = tuple(blocks)

    def _projection_segments(self, x, y):
        # 到最近圆心的距离是全局最近距离的上界。保留消歧窗口及浮点余量，
        # 按原线段顺序遍历所有可能的块，交叉路和回头弯都不能仅靠上帧位置裁掉。
        distances = [(math.hypot(x - cx, y - cy), radius, indices)
                     for cx, cy, radius, indices in self._projection_blocks]
        limit = min(item[0] for item in distances) + 0.050001
        for distance, radius, indices in distances:
            if distance <= limit + radius:
                yield from indices

    def project(self, x: float, y: float,
                hint_station: float | None = None) -> Projection:
        """把位置投影到最近线段；拐角附近用上一帧弧长消歧。"""
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("投影位置包含非有限坐标。")
        candidates: list[Projection] = []
        nearest_distance = math.inf
        indices = (self._projection_segments(x, y) if self._projection_blocks
                   else range(len(self._segment_length)))
        for index in indices:
            x0, y0 = self.points[index]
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
    超车绕行，则会向左偏出约一个车道宽。首尾切向夹角明显变化说明路线在
    转弯而不是变道，此时仍按“路线是某条车道中心线”处理。
    """
    if len(path.points) < 3 or path.length_m < 20.0:
        return False
    x0, y0 = path.points[0]
    x1, y1 = path.points[-1]
    chord = math.hypot(x1 - x0, y1 - y0)
    if chord < 10.0:
        return False
    ux, uy = (x1 - x0) / chord, (y1 - y0) / chord
    max_lateral = max(
        abs(ux * (y - y0) - uy * (x - x0)) for x, y in path.points
    )
    if max_lateral <= min_lateral_m:
        return False
    _, _, first_heading = path.point_at(0.0)
    _, _, last_heading = path.point_at(path.length_m)
    heading_change = abs(math.remainder(last_heading - first_heading, math.tau))
    return heading_change <= math.radians(15.0)


def _half_extent(length_m: float, width_m: float,
                 relative_yaw_rad: float) -> float:
    cosine, sine = abs(math.cos(relative_yaw_rad)), abs(math.sin(relative_yaw_rad))
    return (cosine * length_m + sine * width_m) / 2.0


@dataclass(frozen=True)
class _Conflict:
    vehicle_id: int
    time_s: float


class JunctionController:
    """丁字路口通行：路口识别、让行决策、纯跟踪与净距巡航。

    车辆沿平台路线从支路驶入主路。接近路口时先降到路口限速；若按两车
    匀速预测会在路口内与主路车辆相遇，就在路口前的让行线停车，等冲突
    消失并确认安全后再起步。进入路口后不再因新冲突停在路口中央，只用
    紧急制动处理近距离危险。
    """

    _ACCEL_FILTER_RATE = 0.25

    def __init__(self, path: PolylinePath, settings: JunctionSettings, *,
                 curve_plan: CurvePlan | None = None) -> None:
        self.path = path
        self.settings = settings
        self.curve_plan = curve_plan or CurvePlan(
            path, settings, steering=SteeringResponse(settings), include_finish=False,
        )
        self.tracker = PedalTracker()
        self.steering = 0.0
        self.last_station: float | None = None
        self.last_speed = 0.0
        self.accel_filtered = 0.0
        self.finish_brake = 0.0
        self.previous_target_speed: float | None = None
        self.ego_length = 4.6
        self.ego_width = 1.8

        self.junction_station = self._find_junction_station()
        self.turn_entry_station = self._find_turn_entry_station()
        self.yield_station = None if self.turn_entry_station is None else max(
            0.0, self.turn_entry_station - settings.yield_offset_m
        )
        self.turn_right = self._turn_is_right()
        self.lead: _Lead | None = None
        self.path_blocker: _Lead | None = None
        self.conflict: _Conflict | None = None
        self.release_blocked = False
        self.emergency = False
        self.yielding = False
        self.clear_elapsed = 0.0
        self.hold_pedal = 0.0
        self.tracker_emergency_decel: float | None = None

    # ------------------------------------------------------------------ 主循环
    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               obstacles: tuple[ObservedVehicle, ...] = (), *,
               gear_echo: str | None = None, brake_echo: float | None = None,
               throttle_echo: float | None = None) -> Control:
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

        self.lead = self._select_lead(projection.station_m, obstacles)
        self.path_blocker = self._select_path_blocker(
            projection.station_m, obstacles
        )
        self.emergency = self._emergency_conflict(state, obstacles)
        self.conflict = self._predict_conflict(
            projection.station_m, speed, obstacles
        )
        self.release_blocked = self._release_blocked(obstacles)
        self._update_yield(projection.station_m, step_s)

        if remaining <= -self.settings.finish_done_m:
            self.finish_brake = min(
                self.settings.stop_brake_max,
                self.finish_brake + self.settings.stop_brake_ramp_per_s * step_s,
            )
            return self._control(0.0, self.finish_brake, 0.0, remaining,
                                 projection, 0.0, 0.0, "已越过终点")

        steering = self._steering_control(
            state, projection, speed, step_s
        )
        was_emergency = self.tracker_emergency_decel is not None
        target_speed, curvature, phase = self._target_speed(
            projection.station_m, remaining, speed
        )
        if not was_emergency and self.tracker_emergency_decel is not None and self.path_blocker is not None:
            blocker = self.path_blocker
            log.info("丁字路口制动，前车 %s，净距 %.2f m，前车速度 %.2f m/s，自车速度 %.2f m/s",
                     blocker.vehicle.id, blocker.bumper_gap_m, blocker.forward_speed_mps, speed)
        # 有冲突或前车时，减速沿用原制动响应，避免弯道缓收油推迟刹车。
        self.tracker.stop_or_yield = (
            self.yielding or self.path_blocker is not None
            or self.tracker_emergency_decel is not None
        )
        planned_speed = target_speed
        previous_target = self.previous_target_speed
        if self.tracker_emergency_decel is None and planned_speed > 0.05:
            if (self.previous_target_speed == 0.0 and not self.tracker.stop_or_yield
                    and min(planned_speed, self.tracker.speed_ceiling_mps) >= speed):
                # 短时危险解除后若仍在滚动，从当前实速恢复，避免目标从零爬升继续压刹。
                self.previous_target_speed = speed
                self.tracker.resync(0.0, speed)
                self.tracker.last_target = self.tracker.ramped_target = speed
                self.tracker.emergency_braking = False
                self.tracker.emergency_s = 0.0
            target_speed = self._slew_target_speed(target_speed, step_s)
        else:
            target_speed = self.previous_target_speed = 0.0
        brake_only = (
            self.tracker_emergency_decel is not None or target_speed <= 0.05
            or gear_echo not in (None, "D") or (brake_echo or 0.0) > 0.02
        )
        self.tracker.prepare_turn(steering, curvature, speed, min(planned_speed, target_speed), brake_only)
        # 坡上间距充足且没有接近前车，实际限速仍允许提速或保持巡航时，只把限速交给坡控。
        # 低速跟踪器按实速裁剪内部目标，换挡抖动可能让内部目标下降而误发轻刹。
        blocker = self.path_blocker
        ceiling = self.tracker.speed_ceiling_mps
        permitted = min(planned_speed, target_speed, ceiling)
        follow_on_hill = (
            self.tracker.uphill_pedal_control and blocker is not None
            and not self.yielding and not self.emergency and self.tracker_emergency_decel is None
            and blocker.bumper_gap_m > self.settings.follow_min_gap_m + 0.5 + 0.35 * speed
            and blocker.forward_speed_mps >= speed
            and (previous_target is None or permitted >= min(ceiling, previous_target))
            and ((min(planned_speed, ceiling) > speed + 0.30 and permitted > speed + 0.05)
                 or (permitted == ceiling and ceiling > 0.30
                     and speed <= ceiling + min(0.60, 0.15 * ceiling)
                     and blocker.bumper_gap_m >= self.settings.follow_desired_gap_m))
        )
        start = None if follow_on_hill else self.tracker.start_from_rest(
            progress_m=projection.station_m, speed=speed,
            target_speed=0.0 if self.tracker_emergency_decel is not None else min(planned_speed, target_speed),
            elapsed_s=elapsed_s, gear_echo=gear_echo, brake_echo=brake_echo,
            throttle_echo=throttle_echo,
        )
        if follow_on_hill:
            throttle = brake = 0.0
            # 上一帧可能因车距不足触发了紧急制动。跳过速度环时要同步清除旧状态，
            # 否则坡控会一直收到上一帧的停车请求。
            self.tracker.emergency_braking = False
            self.tracker.emergency_s = 0.0
            self.tracker.standing_start = None
            self.tracker.resync(0.0, speed, keep_accel=True)
            self.tracker.last_target = self.tracker.ramped_target = speed
        elif start is not None:
            throttle, phase = start
            brake = 0.0
        else:
            throttle, brake = self.tracker.update(
                target_speed, speed, step_s, self.tracker_emergency_decel,
                brake_only=brake_only,
            )

        holding = self.yielding and speed <= self.settings.hold_speed_mps \
            and target_speed <= 0.05
        if holding:
            self.hold_pedal = min(
                self.settings.hold_brake,
                self.hold_pedal + self.settings.hold_brake_ramp_per_s * step_s,
            )
        else:
            self.hold_pedal = max(
                0.0,
                self.hold_pedal - self.settings.hold_brake_ramp_per_s * step_s,
            )
        if holding:
            throttle = 0.0
            brake = max(brake, self.hold_pedal)

        stage = self._stage(projection.station_m, remaining)
        left_blinker, right_blinker = self._blinkers(projection.station_m)
        return Control(
            throttle=throttle,
            brake=brake,
            steering=steering,
            left_blinker=left_blinker,
            right_blinker=right_blinker,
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
            junction_remaining_m=None if self.junction_station is None
            else self.junction_station - projection.station_m,
            conflict_id=None if self.conflict is None
            else self.conflict.vehicle_id,
            conflict_time_s=None if self.conflict is None
            else self.conflict.time_s,
            yielding=self.yielding,
        )

    # -------------------------------------------------------------- 路口识别
    def _find_junction_station(self) -> float | None:
        """用滑动窗口的航向变化找出路线中转弯最急的位置。"""
        if self.path.length_m < 2.0 * self.settings.junction_window_m:
            return None
        window = self.settings.junction_window_m
        best_turn = 0.0
        best_station: float | None = None
        station = 0.0
        while station <= self.path.length_m + 1e-9:
            before = self.path.point_at(max(0.0, station - window / 2.0))[2]
            after = self.path.point_at(
                min(self.path.length_m, station + window / 2.0)
            )[2]
            turn = abs(math.remainder(after - before, math.tau))
            if turn > best_turn:
                best_turn = turn
                best_station = station
            station += 0.5
        if best_turn < self.settings.junction_turn_threshold_rad:
            return None
        return best_station

    def _find_turn_entry_station(self) -> float | None:
        """找到开始明显偏离直线行驶的弧长，让行线应设在这里之前。"""
        if self.junction_station is None:
            return None
        approach = self.path.point_at(
            max(0.0, self.junction_station - 15.0)
        )[2]
        station = 0.0
        while station < self.junction_station:
            heading = self.path.point_at(station)[2]
            if abs(math.remainder(heading - approach, math.tau)) \
                    > self.settings.turn_entry_heading_rad:
                return station
            station += 0.5
        return max(0.0, self.junction_station - 5.0)

    def _turn_is_right(self) -> bool:
        if self.junction_station is None:
            return False
        before = self.path.point_at(
            max(0.0, self.junction_station - 8.0)
        )[2]
        after = self.path.point_at(
            min(self.path.length_m, self.junction_station + 8.0)
        )[2]
        return math.remainder(after - before, math.tau) < 0.0

    # -------------------------------------------------------------- 让行决策
    def _update_yield(self, station: float, step_s: float) -> None:
        if self.junction_station is None or self.yield_station is None:
            self.yielding = False
            return
        # 车辆已经进入转弯段时不再停车让行，避免停在路口中央；
        # 让行线到转弯起点之间留有几米缓冲，制动稍有超调仍可停住。
        commit_station = self.turn_entry_station \
            if self.turn_entry_station is not None else self.junction_station
        if station > commit_station + 1.0:
            self.yielding = False
            self.clear_elapsed = 0.0
            return
        if self.conflict is not None \
                or (self.yielding and self.release_blocked):
            self.clear_elapsed = 0.0
            if station >= self.yield_station - self.settings.yield_activation_m:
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
        """预测自车与其他车辆在时间窗内是否会在路线上相遇。

        自车按当前车速和 ``yield_prediction_accel_mps2`` 沿参考线前进，
        其他车辆按当前速度直线预测；两车中心距离小于车宽和再加余量时
        认为冲突。已经在自车车道前方的同向车辆交给跟车逻辑，不按冲突
        处理，避免在让行线前无谓等待。
        """
        if self.junction_station is None or self.yield_station is None:
            return None
        commit_station = self.turn_entry_station \
            if self.turn_entry_station is not None else self.junction_station
        if station > commit_station + 1.0:
            return None
        horizon = self.settings.yield_horizon_s
        step = self.settings.conflict_time_step_s
        accel = self.settings.yield_prediction_accel_mps2
        # 自车到路口本来就要降到 junction_speed；预测时不能按当前高速
        # 直接冲过路口，否则会低估冲突、错过让行时机。
        vmax = self.settings.junction_speed_mps
        v0 = min(max(0.0, speed), vmax)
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
            simulated_speed = v0
            s = station
            time_s = step
            while time_s <= horizon + 1e-9:
                simulated_speed = min(vmax, simulated_speed + accel * step)
                s = min(self.path.length_m, s + simulated_speed * step)
                px, py, _ = self.path.point_at(s)
                ox = obj.x + obj.vx_mps * time_s
                oy = obj.y + obj.vy_mps * time_s
                if math.hypot(px - ox, py - oy) <= clearance:
                    if best is None or time_s < best.time_s:
                        best = _Conflict(obj.id, time_s)
                    break
                time_s += step
        return best

    def _emergency_conflict(self, state: VehicleState,
                            obstacles: tuple[ObservedVehicle, ...]) -> bool:
        """近距离且正在接近的车辆优先于让行逻辑，直接制动。"""
        ux, uy = math.cos(state.yaw_rad), math.sin(state.yaw_rad)
        ego_vx = state.speed_mps * ux
        ego_vy = state.speed_mps * uy
        for obj in obstacles:
            dx, dy = obj.x - state.x, obj.y - state.y
            distance = math.hypot(dx, dy)
            if distance > self.settings.emergency_distance_m:
                continue
            if distance < 1e-3:
                return True
            rel_vx, rel_vy = obj.vx_mps - ego_vx, obj.vy_mps - ego_vy
            closing = -(dx * rel_vx + dy * rel_vy) / distance
            # 直路上邻道平行经过也会出现中心距缩短。只排除当前及未来一秒
            # 车身横向都明确分离的情况，转弯、横穿和正在切入的车辆仍按近距处理。
            yaw = obj.yaw_rad - state.yaw_rad
            lateral = dy * ux - dx * uy
            lateral_rate = rel_vy * ux - rel_vx * uy
            width = self.ego_width / 2 + _half_extent(obj.width_m, obj.length_m, yaw)
            if (abs(self.steering) < 0.025 and abs(math.sin(yaw)) < 0.10
                    and abs(lateral) - abs(lateral_rate) > width + 0.45):
                ahead = min(self.path.length_m, (self.last_station or 0.) + max(5., state.speed_mps))
                if math.cos(self.path.point_at(ahead)[2] - state.yaw_rad) > 0.999:
                    continue
            if distance <= 0.65 * self.settings.emergency_distance_m \
                    or closing > 0.5:
                if not self.emergency:
                    log.info("丁字路口近距冲突，车辆 %s，中心距 %.2f m，横距 %+.2f m，接近速度 %.2f m/s",
                             obj.id, distance, lateral, closing)
                return True
        return False

    def _release_blocked(self,
                         obstacles: tuple[ObservedVehicle, ...]) -> bool:
        """路口附近还有车正驶向路口时不要起步。

        预测窗口之外、但距离路口很近的车辆也可能在自车缓慢起步时到达。
        这里以路口后的主路切向为基准，检查车辆是否在路口车道的横向范围
        内、且速度指向路口；已在同一车道前方行驶的车辆交给跟车逻辑。
        """
        if self.junction_station is None or self.yield_station is None:
            return False
        sample = min(
            self.path.length_m,
            self.junction_station + self.settings.release_sample_offset_m,
        )
        junction_x, junction_y, heading = self.path.point_at(sample)
        ux, uy = math.cos(heading), math.sin(heading)
        for obj in obstacles:
            dx, dy = obj.x - junction_x, obj.y - junction_y
            along = dx * ux + dy * uy
            lateral = abs(ux * dy - uy * dx)
            if lateral > self.settings.release_lateral_m:
                continue
            if abs(along) > self.settings.release_gap_m:
                continue
            forward = obj.vx_mps * ux + obj.vy_mps * uy
            if abs(forward) <= 0.2:
                return True
            if along < 0.0 and forward > 0.2:
                return True
            if along > 0.0 and forward < -0.2:
                return True
        return False

    # -------------------------------------------------------------- 前车识别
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
            obj_station, obj_lateral, distance = self._project_object(obj)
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

    def _select_lead(self, station: float,
                     obstacles: tuple[ObservedVehicle, ...]) -> _Lead | None:
        nearest: _Lead | None = None
        ego_extent = 0.5 * self.ego_length
        for obj in obstacles:
            try:
                obj_station, obj_lateral, distance = self._project_object(obj)
            except ValueError:
                continue
            if distance > self.settings.same_lane_half_width_m:
                continue
            center_gap = obj_station - station
            if center_gap <= 0.2 or center_gap > self.settings.lead_search_m:
                continue
            if abs(obj_lateral) > self.settings.same_lane_half_width_m:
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
                center_gap_m=center_gap,
                bumper_gap_m=center_gap - ego_extent - obj_extent,
                forward_speed_mps=max(0.0, forward_speed),
            )
            if nearest is None or candidate.center_gap_m < nearest.center_gap_m:
                nearest = candidate
        return nearest

    def _select_path_blocker(self, station: float,
                             obstacles: tuple[ObservedVehicle, ...]) -> _Lead | None:
        nearest: _Lead | None = None
        ego_extent = 0.5 * self.ego_length
        for obj in obstacles:
            try:
                obj_station, obj_lateral, distance = self._project_object(obj)
            except ValueError:
                continue
            if distance > 0.5 * (self.ego_width + obj.width_m) + 0.35:
                continue
            gap = obj_station - station
            if gap <= 0.2 or gap > self.settings.lead_search_m:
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

    # -------------------------------------------------------------- 速度控制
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
        target, curvature, phase = self.curve_plan.road_target(station_m, remaining_m, speed)

        if self.junction_station is not None:
            settings = self.settings
            entry = self.junction_station - settings.junction_preview_m
            exit_station = self.junction_station + 8.0
            approach = max(0.0, entry - station_m - 0.35 * speed)
            departure = max(0.0, station_m - exit_station)
            limit = math.sqrt(settings.junction_speed_mps**2
                              + 2.0 * settings.target_drop_rate_mps2 * approach
                              + 2.0 * settings.target_rise_rate_mps2 * departure)
            if limit < target:
                target = limit
                phase = "路口减速" if departure == 0.0 else "出弯加速"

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

        if self.emergency:
            target, phase = 0.0, "紧急制动"
            self.tracker_emergency_decel = 4.5

        if self.yielding and self.yield_station is not None:
            usable = self.yield_station - station_m - self.settings.stop_margin_m
            if usable <= 0.5:
                target = 0.0
            else:
                envelope = math.sqrt(
                    2.0 * self.settings.yield_decel_mps2 * usable
                )
                target = min(target, envelope)
            phase = "让行停车"

        if remaining_m <= 0.0:
            target = self.settings.finish_speed_mps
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
                travel_yaw=getattr(state, "travel_yaw_rad", None),
            )
        self.steering = self.curve_plan.steering.smooth_command(target, self.steering, step_s)
        return self.steering

    # ------------------------------------------------------------------ 输出
    def _stage(self, station_m: float, remaining_m: float) -> str:
        if self.remaining_is_finished(remaining_m):
            return "通过终点"
        if self.emergency:
            return "紧急制动"
        if self.yielding:
            return "让行"
        if self.junction_station is not None:
            distance = self.junction_station - station_m
            if -10.0 <= distance <= 10.0:
                return "通过路口"
            if 0.0 < distance <= self.settings.junction_preview_m:
                return "路口减速"
        if self.lead is not None:
            return "跟车"
        return "巡航"

    @staticmethod
    def remaining_is_finished(remaining_m: float) -> bool:
        return remaining_m <= 0.0

    def _blinkers(self, station_m: float) -> tuple[bool, bool]:
        if self.junction_station is None:
            return False, False
        distance = self.junction_station - station_m
        if not -15.0 <= distance <= 30.0:
            return False, False
        return (not self.turn_right, self.turn_right)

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
            junction_remaining_m=None if self.junction_station is None
            else self.junction_station - projection.station_m,
            conflict_id=None if self.conflict is None
            else self.conflict.vehicle_id,
            conflict_time_s=None if self.conflict is None
            else self.conflict.time_s,
            yielding=self.yielding,
        )
