"""有行人右转（附件一 2.20）的信号灯停车、行人让行与路径跟踪控制。

车辆沿平台路线接近有信号灯的十字路口并右转。红灯（以及来不及通过的
黄灯）时，在停止线前把车头停在 0~3 m 范围内并保持制动；绿灯后如果
右转轨迹上（人行横道方向）有行人正在通过或即将进入，就在停止线前
等待，确认行人离开后再起步右转。进入路口后只用紧急制动处理近距离
危险。横向采用纯跟踪，纵向采用净距跟随与 ``PedalTracker``。
"""

import math
from dataclasses import dataclass

from ...core.longitudinal import ParkHold
from ...core.curve_planning import CurvePlan, SteeringResponse, intersection_arrival_samples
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
class RightTurnSettings:
    """有行人右转的可调参数，入口通过构造该对象修改。"""

    cruise_speed_kmh: float = 20.0             # 无阻碍时的巡航速度
    intersection_speed_kmh: float = 12.0       # 接近路口和通过路口时的最高车速
    lane_width_m: float = 3.5                  # 道路数据不可用时的车道宽度
    lookahead_min_m: float = 2.2               # 纯跟踪最小前视距离
    lookahead_speed_gain_s: float = 0.50       # 前视距离随车速增加的比例
    lookahead_max_m: float = 3.8               # 前视距离上限
    wheelbase_m: float = 2.7                   # 主车轴距，用于曲率换算
    wheel_angle_per_steer_rad: float = 0.70    # 方向盘 ±1 对应的前轮转角
    max_steering: float = 0.95                 # 下发方向盘的绝对值上限
    steering_slew_per_s: float = 2.0           # 方向盘变化率上限
    curve_lateral_accel_mps2: float = 1.2      # 弯道允许的横向加速度
    min_curve_speed_mps: float = 1.0           # 弯道目标速度下限
    curve_preview_s: float = 2.0               # 曲率前视时间
    curve_preview_min_m: float = 8.0           # 曲率前视距离下限
    final_approach_m: float = 10.0             # 终点前保持航向的距离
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
    red_stop_front_m: float = 1.5              # 红灯停车时车头距停止线的目标距离（0~3 m）
    red_decel_mps2: float = 1.0                # 红灯停车速度包络的规划减速度
    red_approach_speed_kmh: float = 12.0       # 接近停止线时的最高车速
    signal_preview_m: float = 30.0             # 距停止线该距离内开始按信号灯限速
    yellow_commit_distance_m: float = 3.0      # 黄灯时车头已进入该距离内则继续通过
    hold_brake: float = ParkHold.SETTLE_BRAKE   # 红灯/让行停稳后的轻刹
    hold_brake_ramp_per_s: float = 1.0         # 保持制动力释放率
    hold_speed_mps: float = 0.20               # 判定可以锁存保持制动的车速

    # -------------------------------------------------------------- 右转专用
    turn_speed_kmh: float = 8.0                # 右转通过路口时的最高车速
    turn_zone_m: float = 25.0                  # 停止线后按右转限速控制的区段长度
    turn_detect_heading_rad: float = math.radians(30.0)  # 判定左/右转的航向变化
    right_blinker_preview_m: float = 30.0      # 距停止线该距离内打开右转灯
    right_blinker_hold_m: float = 15.0         # 通过停止线后继续亮右转灯的距离

    # ---------------------------------------------------------------- 行人
    pedestrian_search_m: float = 35.0          # 只考虑自车前方该距离内的行人
    pedestrian_watch_lateral_m: float = 6.0    # 只考虑离参考路径该横向距离内的行人
    pedestrian_corridor_margin_m: float = 0.6  # 占道判定的额外横向余量
    pedestrian_stop_gap_m: float = 3.0         # 停车后车头距行人中心的目标净距
    pedestrian_horizon_s: float = 4.0          # 预测行人进入轨迹的时间窗
    pedestrian_closing_speed_mps: float = 0.15  # 判定行人正在朝轨迹靠近的最小横向速度
    pedestrian_clear_dwell_s: float = 0.5      # 行人离开后确认安全的时间
    pedestrian_decel_mps2: float = 1.2         # 行人让行停车的规划减速度

    # ---------------------------------------------------------------- 路口交通
    conflict_horizon_s: float = 6.0            # 其他车辆冲突预测时间窗
    conflict_margin_m: float = 1.0             # 两车中心之外的额外余量
    conflict_time_step_s: float = 0.25         # 冲突预测的离散步长
    conflict_prediction_accel_mps2: float = 1.0  # 预测自车起步快慢的加速度
    yield_activation_m: float = 15.0           # 距停止线该距离内才因冲突停车
    clear_dwell_s: float = 0.6                 # 冲突消失后确认安全的时间
    intersection_clear_radius_m: float = 12.0  # 路口中心该半径内有车时继续等待
    emergency_distance_m: float = 4.5          # 触发紧急制动的中心距离
    follow_desired_gap_m: float = 9.0          # 跟车目标车身净距
    follow_min_gap_m: float = 5.0              # 安全下限 5 m
    gap_gain: float = 0.8                      # 间距误差到速度补偿的增益，1/s
    same_lane_half_width_m: float = 2.0        # 同车道横向判定半宽
    lead_search_m: float = 55.0                # 前车搜索距离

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
        if not 3.0 <= self.final_approach_m <= 20.0:
            raise ValueError("终点保持航向距离应在 3~20 m 内。")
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
        if not 0.0 < self.hold_brake <= 1.0:
            raise ValueError("保持制动力应大于 0，且不超过 1.0。")
        if not 0.2 <= self.hold_brake_ramp_per_s <= 3.0:
            raise ValueError("保持制动力上升率应在 0.2~3 /s 内。")
        if not 0.02 <= self.hold_speed_mps <= 0.4:
            raise ValueError("停稳车速应在 0.02~0.4 m/s 内。")
        if not 0.0 < self.turn_speed_kmh < self.intersection_speed_kmh:
            raise ValueError("右转限速应大于 0 且低于路口限速。")
        if not 8.0 <= self.turn_zone_m <= 50.0:
            raise ValueError("右转控制区长度应在 8~50 m 内。")
        if not math.radians(10.0) <= self.turn_detect_heading_rad <= math.radians(80.0):
            raise ValueError("转向判定航向变化应在 10~80° 内。")
        if not 10.0 <= self.right_blinker_preview_m <= 60.0:
            raise ValueError("右转灯提前距离应在 10~60 m 内。")
        if not 5.0 <= self.right_blinker_hold_m <= 30.0:
            raise ValueError("右转灯保持距离应在 5~30 m 内。")
        if not 10.0 <= self.pedestrian_search_m <= 50.0:
            raise ValueError("行人搜索距离应在 10~50 m 内。")
        if not 3.0 <= self.pedestrian_watch_lateral_m <= 10.0:
            raise ValueError("行人横向关注距离应在 3~10 m 内。")
        if not 0.2 <= self.pedestrian_corridor_margin_m <= 1.5:
            raise ValueError("行人占道余量应在 0.2~1.5 m 内。")
        if self.pedestrian_stop_gap_m < 1.5 or self.pedestrian_stop_gap_m > 6.0:
            raise ValueError("行人停车净距应在 1.5~6 m 内。")
        if not 1.0 <= self.pedestrian_horizon_s <= 8.0:
            raise ValueError("行人预测时间窗应在 1~8 s 内。")
        if not 0.05 <= self.pedestrian_closing_speed_mps <= 1.0:
            raise ValueError("行人靠近速度阈值应在 0.05~1 m/s 内。")
        if not 0.0 <= self.pedestrian_clear_dwell_s <= 2.0:
            raise ValueError("行人离开确认时间应在 0~2 s 内。")
        if not 0.3 <= self.pedestrian_decel_mps2 <= 3.0:
            raise ValueError("行人让行减速度应在 0.3~3 m/s² 内。")
        if not 3.0 <= self.conflict_horizon_s <= 15.0:
            raise ValueError("车辆冲突预测时间窗应在 3~15 s 内。")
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

    @property
    def turn_speed_mps(self) -> float:
        return self.turn_speed_kmh / 3.6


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
    """障碍物，``kind`` 用于区分机动车、行人和自行车。"""

    id: int
    x: float
    y: float
    yaw_rad: float
    vx_mps: float
    vy_mps: float
    length_m: float
    width_m: float
    kind: str = "vehicle"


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
    turn_direction: str = "none"   # left / right / none
    pedestrian_id: int | None = None
    pedestrian_gap_m: float | None = None
    pedestrian_yield: bool = False
    pedestrian_wait_s: float = 0.0
    park: bool = False             # 红灯/让行停稳后挂驻车挡，防止低速蠕动


@dataclass(frozen=True)
class _Lead:
    vehicle: ObservedVehicle
    station_m: float
    lateral_m: float
    center_gap_m: float
    bumper_gap_m: float
    forward_speed_mps: float


@dataclass(frozen=True)
class _PedestrianBlocker:
    vehicle: ObservedVehicle
    station_m: float
    lateral_m: float
    distance_m: float
    time_to_path_s: float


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
        """用平台路线构造起点到终点的参考路径。"""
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


_VULNERABLE_KINDS = frozenset({"pedestrian", "bicycle", "rider"})


@dataclass(frozen=True)
class _Conflict:
    vehicle_id: int
    time_s: float


@dataclass(frozen=True)
class SignalState:
    """当前主车方向对应的信号灯状态。"""

    state: str = "unknown"          # red / green / yellow / unknown
    remaining_s: float | None = None
    light_id: str | None = None
    # 同一灯组的三个相位，用于平台实跑时核对所选相位是否正确。
    straight_state: str = "unknown"
    left_state: str = "unknown"
    right_state: str = "unknown"


class RightTurnController:
    """有行人右转：信号灯停车、行人让行、纯跟踪与净距巡航。

    红灯（以及来不及通过的黄灯）时，车辆在停止线前把车头停在 0~3 m
    范围内并保持制动；绿灯后如果右转轨迹上有人行横道行人，就在停止线
    前等待。若已经进入路口才出现行人，则在行人前方停车，直到行人离开
    轨迹并确认安全后再继续。
    """

    _ACCEL_FILTER_RATE = 0.25

    def __init__(self, path: PolylinePath, settings: RightTurnSettings,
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

        self.turn_direction = self._detect_turn_direction()
        self.turn_right = self.turn_direction == "right"
        self.turn_zone_end = None if stop_line_station is None else min(
            path.length_m, stop_line_station + settings.turn_zone_m
        )
        self.turn_exit = self.curve_plan.signal_turn_exit(stop_line_station, self.turn_zone_end, self.turn_direction)
        # 终点前保持的航向取自进入终点区之前 5 m，避开平台路线在终点
        # 之后可能残留的转弯，防止车辆在终点前突然打方向。
        heading_station = max(
            0.0, path.length_m - settings.final_approach_m - 5.0
        )
        self.final_heading_rad = path.point_at(heading_station)[2]
        self.lead: _Lead | None = None
        self.path_blocker: _Lead | None = None
        self.pedestrian: _PedestrianBlocker | None = None
        self.pedestrian_stop_station: float | None = None
        self.conflict: _Conflict | None = None
        self.intersection_blocked = False
        self.emergency = False
        self.yielding = False
        self.pedestrian_yield = False
        self.red_stop = False
        self.red_violation = False
        self.stopped_front_m: float | None = None
        self.clear_elapsed = 0.0
        self.wait_elapsed = 0.0
        self.ped_clear_elapsed = 0.0
        self.ped_wait_elapsed = 0.0
        self.hold_pedal = 0.0
        self.hold_latched = False
        self.tracker_emergency_decel: float | None = None

    def _detect_turn_direction(self) -> str:
        """按停止线前后的路线航向变化判断左转、右转或直行。

        车头越过停止线后 25 m 内的航向变化足以覆盖常规十字路口的
        转弯弧线；没有停止线时退化为整条路线中最急的一次转向。
        """
        threshold = self.settings.turn_detect_heading_rad
        if self.stop_line_station is not None:
            before = self.path.point_at(
                max(0.0, self.stop_line_station - 10.0)
            )[2]
            after = self.path.point_at(
                min(self.path.length_m, self.stop_line_station + 25.0)
            )[2]
            change = math.remainder(after - before, math.tau)
            if change >= threshold:
                return "left"
            if change <= -threshold:
                return "right"
            return "none"

        best_change = 0.0
        station = 0.0
        while station <= self.path.length_m - 10.0:
            before = self.path.point_at(station)[2]
            after = self.path.point_at(min(self.path.length_m, station + 15.0))[2]
            change = math.remainder(after - before, math.tau)
            if abs(change) > abs(best_change):
                best_change = change
            station += 1.0
        if best_change >= threshold:
            return "left"
        if best_change <= -threshold:
            return "right"
        return "none"

    # ------------------------------------------------------------------ 主循环
    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               obstacles: tuple[ObservedVehicle, ...] = (),
               signal: SignalState | None = None, *,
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
        self.signal = signal if signal is not None else SignalState()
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
        self._update_signal_state(front_distance)
        self.lead = self._select_lead(projection.station_m, obstacles)
        self.path_blocker = self._select_path_blocker(
            projection.station_m, obstacles
        )
        self.pedestrian = self._select_pedestrian(
            projection.station_m, obstacles
        )
        self.emergency = self._emergency_conflict(state, obstacles)
        if self.red_stop:
            self.conflict = None
            self.intersection_blocked = False
        else:
            self.conflict = self._predict_conflict(
                projection.station_m, speed, obstacles
            )
            self.intersection_blocked = self._intersection_occupied(obstacles)
        self._update_pedestrian_yield(projection.station_m, step_s)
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
        self.tracker.stop_or_yield = self.red_stop or self.yielding or self.pedestrian_yield or self.path_blocker is not None
        planned_speed = target_speed
        target_speed = self._slew_target_speed(
            0.0 if emergency_braking else target_speed, step_s,
            allow_immediate_drop=emergency_braking or self.red_stop or self.yielding or self.pedestrian_yield,
        )
        brake_only = (
            emergency_braking or target_speed <= 0.05
            or gear_echo not in (None, "D") or (brake_echo or 0.0) > 0.02
        )
        start = self.tracker.start_from_rest(
            progress_m=projection.station_m, speed=speed,
            target_speed=0.0 if emergency_braking else min(planned_speed, target_speed),
            elapsed_s=elapsed_s, gear_echo=gear_echo, brake_echo=brake_echo,
            throttle_echo=throttle_echo,
        )
        if start is not None:
            throttle, phase = start
            brake = 0.0
        else:
            throttle, brake = self.tracker.update(
                target_speed, speed, step_s, self.tracker_emergency_decel,
                brake_only=brake_only,
            )

        # 停车请求锁存到通行条件恢复，由适配器确认停稳和实际挡位。
        hold_requested = (self.red_stop or self.yielding or emergency_braking
                          or self.pedestrian_yield) \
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
            throttle = 0.0
            brake = max(brake, self.hold_pedal)
            if speed <= self.settings.hold_speed_mps:
                brake = min(brake, ParkHold.SETTLE_BRAKE_MAX)
        else:
            self.hold_pedal = max(
                0.0,
                self.hold_pedal - self.settings.hold_brake_ramp_per_s * step_s,
            )
            if self.red_stop or self.yielding or self.pedestrian_yield:
                self.stopped_front_m = None

        stage = self._stage(projection.station_m, remaining, front_distance)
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
            turn_direction=self.turn_direction,
            pedestrian_id=None if self.pedestrian is None
            else self.pedestrian.vehicle.id,
            pedestrian_gap_m=None if self.pedestrian is None
            else self.pedestrian.station_m - projection.station_m
            - 0.5 * self.ego_length,
            pedestrian_yield=self.pedestrian_yield,
            pedestrian_wait_s=self.ped_wait_elapsed,
            park=holding,
        )

    # -------------------------------------------------------------- 信号灯状态
    def _update_signal_state(self, front_distance: float | None) -> None:
        state = self.signal.state
        if self.stop_line_station is None or front_distance is None:
            self.red_stop = False
        elif state == "red":
            # 车头已经越过停止线时不再停车，继续通过路口。
            self.red_stop = front_distance >= -0.2
        elif state == "yellow":
            self.red_stop = front_distance > self.settings.yellow_commit_distance_m
        else:
            self.red_stop = False

        if self.previous_front_distance is not None and front_distance is not None:
            crossed = self.previous_front_distance >= 0.0 > front_distance
            if crossed:
                if state == "red" or (state == "yellow" and self.red_stop):
                    self.red_violation = True
        self.previous_front_distance = front_distance

    def _stop_center_station(self) -> float | None:
        if self.stop_line_station is None:
            return None
        return self.stop_line_station - 0.5 * self.ego_length \
            - self.settings.red_stop_front_m

    # -------------------------------------------------------------- 行人让行
    def _select_pedestrian(self, ego_station: float,
                           obstacles: tuple[ObservedVehicle, ...]
                           ) -> _PedestrianBlocker | None:
        """选择右转轨迹前方需要让行的行人或骑行者。

        判定分两种：已经位于自车横向走廊内；或正在横向靠近轨迹，
        并会在 ``pedestrian_horizon_s`` 内进入走廊。沿路平行行走、
        远离轨迹或已经位于自车后方的行人不影响通行。
        """
        best: _PedestrianBlocker | None = None
        corridor = 0.5 * self.ego_width + self.settings.pedestrian_corridor_margin_m
        for obj in obstacles:
            if obj.kind not in _VULNERABLE_KINDS:
                continue
            try:
                obj_station, obj_lateral, distance = self._project_object(obj)
            except ValueError:
                continue
            ahead = obj_station - ego_station
            if ahead < -0.5 or ahead > self.settings.pedestrian_search_m:
                continue
            if abs(obj_lateral) > self.settings.pedestrian_watch_lateral_m:
                continue
            half_width = corridor + 0.5 * obj.width_m
            if abs(obj_lateral) <= half_width:
                time_to_path = 0.0
            else:
                heading = self.path.point_at(obj_station)[2]
                lateral_speed = -math.sin(heading) * obj.vx_mps \
                    + math.cos(heading) * obj.vy_mps
                # obj_lateral 的符号代表行人在路径哪一侧；朝向路径的
                # 横向速度与它异号。
                closing = -math.copysign(1.0, obj_lateral) * lateral_speed
                if closing <= self.settings.pedestrian_closing_speed_mps:
                    continue
                time_to_path = (abs(obj_lateral) - half_width) / closing
                if time_to_path > self.settings.pedestrian_horizon_s:
                    continue
            candidate = _PedestrianBlocker(
                vehicle=obj,
                station_m=obj_station,
                lateral_m=obj_lateral,
                distance_m=distance,
                time_to_path_s=time_to_path,
            )
            if best is None or candidate.station_m < best.station_m:
                best = candidate
        return best

    def _update_pedestrian_yield(self, station: float, step_s: float) -> None:
        if self.red_stop:
            self.pedestrian_yield = False
            self.pedestrian_stop_station = None
            self.ped_clear_elapsed = 0.0
            self.ped_wait_elapsed = 0.0
            return
        if self.pedestrian is not None:
            self.ped_clear_elapsed = 0.0
            self.pedestrian_stop_station = self._pedestrian_stop_center(station)
            if not self.pedestrian_yield:
                self.ped_wait_elapsed = 0.0
            self.pedestrian_yield = True
            self.ped_wait_elapsed += step_s
            return
        if not self.pedestrian_yield:
            self.ped_wait_elapsed = 0.0
            return
        self.ped_clear_elapsed += step_s
        if self.ped_clear_elapsed >= self.settings.pedestrian_clear_dwell_s:
            self.pedestrian_yield = False
            self.pedestrian_stop_station = None
            self.ped_clear_elapsed = 0.0
            self.ped_wait_elapsed = 0.0

    def _pedestrian_stop_center(self, station: float) -> float | None:
        """返回行人让行时的目标停车中心弧长。

        自车还在停止线前时，优先停在停止线，避免把车头驶入人行横道；
        若行人本就在停止线前的走廊里，则停在行人之前。已经进入路口后
        出现行人时，停在行人前方 ``pedestrian_stop_gap_m`` 处。
        """
        if self.pedestrian is None:
            return None
        centers: list[float] = []
        if self.stop_line_station is not None \
                and station <= self.stop_line_station + 0.5:
            stop_center = self._stop_center_station()
            if stop_center is not None:
                centers.append(stop_center)
        centers.append(
            self.pedestrian.station_m - 0.5 * self.ego_length
            - self.settings.pedestrian_stop_gap_m
        )
        return min(centers)

    # -------------------------------------------------------------- 让行决策
    def _update_yield(self, station: float, step_s: float) -> None:
        if self.stop_line_station is None or self.red_stop:
            self.yielding = False
            self.wait_elapsed = 0.0
            return
        if station > self.stop_line_station + 1.0:
            self.yielding = False
            self.clear_elapsed = 0.0
            self.wait_elapsed = 0.0
            return
        conflict = self.conflict
        if conflict is not None or self.intersection_blocked:
            self.clear_elapsed = 0.0
            if station >= self.stop_line_station - self.settings.yield_activation_m:
                self.yielding = True
            if self.yielding:
                self.wait_elapsed += step_s
            return
        if not self.yielding:
            self.wait_elapsed = 0.0
            return
        self.clear_elapsed += step_s
        if self.clear_elapsed >= self.settings.clear_dwell_s:
            self.yielding = False
            self.clear_elapsed = 0.0
            self.wait_elapsed = 0.0

    def _predict_conflict(self, station: float, speed: float,
                          obstacles: tuple[ObservedVehicle, ...],
                          horizon_s: float | None = None
                          ) -> _Conflict | None:
        if self.stop_line_station is None:
            return None
        if station > self.stop_line_station + 1.0:
            return None
        horizon = self.settings.conflict_horizon_s \
            if horizon_s is None else horizon_s
        step = self.settings.conflict_time_step_s
        accel = self.settings.conflict_prediction_accel_mps2
        arrivals = None
        best: _Conflict | None = None
        for obj in obstacles:
            if obj.kind in _VULNERABLE_KINDS:
                # 行人交给专门的横向接近/占道判定，避免把在路侧平行
                # 行走的行人误判为车辆冲突。
                continue
            if not all(math.isfinite(v) for v in (
                obj.x, obj.y, obj.vx_mps, obj.vy_mps,
                obj.length_m, obj.width_m,
            )) or min(obj.length_m, obj.width_m) <= 0.0:
                continue
            if self._is_same_lane_lead(obj, station):
                continue
            clearance = 0.5 * (self.ego_width + obj.width_m) \
                + self.settings.conflict_margin_m
            if arrivals is None:
                nominal = self.settings.turn_speed_mps if self.turn_right else self.settings.intersection_speed_mps
                arrivals = intersection_arrival_samples(self.curve_plan, station, max(0.0, speed),
                                                        horizon, step, accel, nominal, self._intersection_limit)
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
        """右转路径上仍有停住或极慢的交通参与者时，绿灯也不驶入。"""
        if self.stop_line_station is None:
            return False
        end_station = self.turn_zone_end if self.turn_zone_end is not None \
            else self.stop_line_station + self.settings.turn_zone_m
        end_station = min(self.path.length_m, end_station + 8.0)
        for obj in obstacles:
            if math.hypot(obj.vx_mps, obj.vy_mps) > 1.0:
                continue
            try:
                obj_station, _, distance = self._project_object(obj)
            except ValueError:
                continue
            if distance > 0.5 * (self.ego_width + obj.width_m) + 0.35:
                continue
            if self.stop_line_station - 2.0 <= obj_station <= end_station:
                return True
        return False

    def _emergency_conflict(self, state: VehicleState,
                            obstacles: tuple[ObservedVehicle, ...]) -> bool:
        ego_vx = state.speed_mps * math.cos(state.yaw_rad)
        ego_vy = state.speed_mps * math.sin(state.yaw_rad)
        for obj in obstacles:
            dx, dy = obj.x - state.x, obj.y - state.y
            distance = math.hypot(dx, dy)
            if distance > self.settings.emergency_distance_m:
                continue
            # 在自车横向范围之外的车辆（例如路侧行人）不构成紧急危险，
            # 否则会在等待间隙时误触发制动。
            lateral = abs(-math.sin(state.yaw_rad) * dx
                          + math.cos(state.yaw_rad) * dy)
            if lateral > 0.5 * (self.ego_width + obj.width_m) + 0.3:
                continue
            if distance < 1e-3:
                return True
            rel_vx, rel_vy = obj.vx_mps - ego_vx, obj.vy_mps - ego_vy
            closing = -(dx * rel_vx + dy * rel_vy) / distance
            if distance <= 0.65 * self.settings.emergency_distance_m \
                    or closing > 0.5:
                return True
        return False

    # -------------------------------------------------------------- 前车识别
    def _project_object(self, obj: ObservedVehicle
                        ) -> tuple[float, float, float]:
        if not all(math.isfinite(v) for v in (
            obj.x, obj.y, obj.yaw_rad, obj.vx_mps, obj.vy_mps,
            obj.length_m, obj.width_m,
        )) or min(obj.length_m, obj.width_m) <= 0.0:
            raise ValueError("障碍物数据无效。")
        projection = self.path.project(obj.x, obj.y)
        if projection.station_m >= self.path.length_m - 0.05:
            end_x, end_y, end_heading = self.path.point_at(self.path.length_m)
            overshoot = ((obj.x - end_x) * math.cos(end_heading)
                         + (obj.y - end_y) * math.sin(end_heading))
            if overshoot > 1.0:
                raise ValueError("障碍物已越过参考路径终点。")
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
    def _slew_target_speed(self, target_mps: float, step_s: float, *,
                           allow_immediate_drop: bool = False) -> float:
        if self.previous_target_speed is None:
            self.previous_target_speed = target_mps
            return target_mps
        if not allow_immediate_drop:
            max_drop = self.settings.target_drop_rate_mps2 * step_s
            target_mps = max(target_mps, self.previous_target_speed - max_drop)
        max_rise = self.settings.target_rise_rate_mps2 * step_s
        target = min(target_mps, self.previous_target_speed + max_rise)
        self.previous_target_speed = target
        return target

    def _intersection_limit(self, station_m: float) -> float:
        crossed = (self.stop_line_station is not None
                   and station_m + 0.5 * self.ego_length > self.stop_line_station + 0.2)
        if self.turn_direction != "none" and self.signal.state != "green" and not crossed:
            return self.settings.turn_speed_mps
        limit = self.settings.intersection_speed_mps
        if self.turn_exit is not None and station_m > self.turn_exit[0]:
            distance = station_m - self.turn_exit[0]
            return min(self.settings.cruise_speed_mps, math.sqrt(
                limit**2 + 2.0 * self.settings.target_rise_rate_mps2 * distance))
        return limit

    def _target_speed(self, station_m: float, remaining_m: float,
                      speed: float, front_distance: float | None
                      ) -> tuple[float, float, str]:
        target, curvature, phase = self.curve_plan.road_target(station_m, remaining_m, speed)

        if front_distance is not None \
                and -2.0 <= front_distance <= self.settings.signal_preview_m:
            target = min(target, self.settings.red_approach_speed_mps)
            phase = "路口减速"

        if self.turn_direction != "none" and self.stop_line_station is not None \
                and self.stop_line_station - 10.0 <= station_m <= (
                    max(self.turn_zone_end, self.turn_exit[1]) if self.turn_exit else self.turn_zone_end):
            target = min(target, self._intersection_limit(station_m))
            phase = "右转通过" if self.turn_right else "左转通过"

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

        if self.red_stop:
            target = self._stop_envelope(
                station_m, self._stop_center_station(), target,
                self.settings.red_decel_mps2,
            )
            phase = "红灯停车" if front_distance is not None \
                and front_distance <= self.settings.red_detection_zone_m \
                else "红灯减速"
        elif self.pedestrian_yield:
            target = self._stop_envelope(
                station_m, self.pedestrian_stop_station, target,
                self.settings.pedestrian_decel_mps2,
            )
            phase = "行人让行"
        elif self.yielding:
            target = self._stop_envelope(
                station_m, self._stop_center_station(), target,
                self.settings.red_decel_mps2,
            )
            phase = "让行停车"

        if phase == "路口减速" and self.signal.state == "yellow" \
                and front_distance is not None \
                and front_distance <= self.settings.yellow_commit_distance_m:
            phase = "黄灯通过"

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
                       target: float, decel_mps2: float | None = None) -> float:
        if stop_center is None:
            return target
        decel = self.settings.red_decel_mps2 if decel_mps2 is None \
            else decel_mps2
        usable = stop_center - station_m - self.settings.stop_margin_m
        if usable <= 0.5:
            return 0.0
        envelope = math.sqrt(2.0 * decel * usable)
        return min(target, envelope)

    # -------------------------------------------------------------- 转向控制
    def _steering_control(self, state: VehicleState, projection: Projection,
                          speed: float, step_s: float) -> float:
        station_m = projection.station_m
        remaining_to_end = self.path.length_m - station_m
        if remaining_to_end <= self.settings.final_approach_m:
            # 终点前保持进入终点区之前的航向，不再跟随最后几米里的
            # 前视点。平台路线终点之后可能还带一段转弯，裁剪后的末段
            # 会残留弯道；按前视点跟踪会让车辆在终点前突然打方向。
            heading_error = math.remainder(
                self.final_heading_rad - state.yaw_rad, math.tau
            )
            target = -1.3 * heading_error
        elif station_m >= self.path.length_m - 0.05:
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
    def _stage(self, station_m: float, remaining_m: float,
               front_distance: float | None) -> str:
        if remaining_m <= 0.0:
            return "通过终点"
        if self.emergency:
            return "紧急制动"
        if self.red_stop:
            if self.last_speed <= self.settings.hold_speed_mps \
                    and front_distance is not None \
                    and front_distance <= self.settings.red_detection_zone_m + 1.0:
                return "红灯停车"
            return "红灯减速"
        if self.pedestrian_yield:
            return "行人让行"
        if self.yielding:
            return "让行"
        if front_distance is not None:
            if self.turn_direction != "none" \
                    and -self.settings.right_blinker_hold_m <= front_distance <= 25.0:
                return "右转通过" if self.turn_right else "左转通过"
            if -12.0 <= front_distance <= 10.0:
                return "通过路口"
            if 0.0 < front_distance <= self.settings.signal_preview_m:
                return "路口减速"
        if self.lead is not None:
            return "跟车"
        return "巡航"

    def _blinkers(self, station_m: float) -> tuple[bool, bool]:
        """接近停止线和通过路口期间打开对应转向灯。"""
        if self.turn_direction == "none":
            return False, False
        if self.stop_line_station is not None:
            front = self.stop_line_station - station_m
            if -self.settings.right_blinker_hold_m \
                    <= front <= self.settings.right_blinker_preview_m:
                return not self.turn_right, self.turn_right
            return False, False
        if self.turn_zone_end is not None \
                and station_m <= self.turn_zone_end:
            return not self.turn_right, self.turn_right
        return False, False

    def _control(self, throttle: float, brake: float, steering: float,
                 remaining_m: float, projection: Projection,
                 target_speed_mps: float, curvature: float,
                 phase: str, front_distance: float | None) -> Control:
        left_blinker, right_blinker = self._blinkers(projection.station_m)
        return Control(
            throttle=throttle,
            brake=brake,
            steering=steering,
            left_blinker=left_blinker,
            right_blinker=right_blinker,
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
            turn_direction=self.turn_direction,
            pedestrian_id=None if self.pedestrian is None
            else self.pedestrian.vehicle.id,
            pedestrian_gap_m=None if self.pedestrian is None
            else self.pedestrian.station_m - projection.station_m
            - 0.5 * self.ego_length,
            pedestrian_yield=self.pedestrian_yield,
            pedestrian_wait_s=self.ped_wait_elapsed,
        )
