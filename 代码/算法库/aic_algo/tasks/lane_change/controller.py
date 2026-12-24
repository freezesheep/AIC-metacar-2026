"""车辆变道（附件一 2.11）的参考路径与跟踪控制，只使用 Python 标准库。

参考路径优先取平台公开的路线（``SceneStaticData.route``），按起点和终点裁剪；
若路线只沿原车道、终点在相邻车道，则在末段叠加平滑横向偏移完成变道；
路线和推荐轨迹都不可用时用起终点连线兜底。横向采用曲率前馈和偏差反馈，纵向按曲率
预限速，油门和刹车交给 ``PedalTracker``。
"""

import math
from dataclasses import dataclass

from ...core.curve_planning import CurvePlan, SteeringResponse
from .drive import PedalTracker


def _point_xy(point) -> tuple[float, float]:
    """兼容 (x, y) 元组与 MetaCar Vector3/Vector2 两种坐标对象。"""
    try:
        return float(point[0]), float(point[1])
    except (TypeError, IndexError, KeyError):
        return float(point.x), float(point.y)


@dataclass(frozen=True)
class LaneChangeSettings:
    """可调参数集中在此，入口通过构造该对象修改。"""

    cruise_speed_kmh: float = 20.0           # 直线段巡航速度；弯道由曲率前视自动降速
    curve_lateral_accel_mps2: float = 1.2     # 弯道允许的横向加速度
    min_curve_speed_mps: float = 1.0          # 弯道目标速度下限，避免过度爬行
    lookahead_min_m: float = 2.4              # 纯跟踪最小前视距离
    lookahead_speed_gain_s: float = 0.65       # 前视距离随车速增加的比例
    lookahead_max_m: float = 4.5              # 变道场景前视不宜过长，避免切内弯
    lane_change_length_m: float = 40.0        # 末段完成一次车道横移的纵向距离
    max_lane_offset_m: float = 8.0            # 允许的目标车道横向偏移上限
    wheelbase_m: float = 2.7                  # 主车轴距，用于曲率换算
    wheel_angle_per_steer_rad: float = 0.70   # 方向盘 ±1 对应的前轮转角
    max_steering: float = 0.95                # 下发方向盘的绝对值上限
    steering_slew_per_s: float = 1.45         # 规划与跟踪共用的方向盘变化率上限
    curve_preview_s: float = 2.0              # 曲率前视时间
    curve_preview_min_m: float = 8.0          # 曲率前视距离下限
    finish_zone_m: float = 24.0               # 终点前主动降速区，需覆盖巡航速度的减速距离
    finish_speed_mps: float = 1.5             # 终点附近保底前进速度，检查点是蓝色横线无需停车
    finish_decel_mps2: float = 0.7            # 终点降速区的规划减速度，缩短末段耗时
    stop_margin_m: float = 0.10               # 终点速度包络留出的余量
    finish_done_m: float = 1.0                # 越过终点该距离后制动
    stop_brake_max: float = 0.12              # 越过终点后的制动力上限
    stop_brake_ramp_per_s: float = 0.5        # 越过终点后制动力上升率
    target_drop_rate_mps2: float = 1.2        # 目标车速最大下降率，防止急刹尖峰
    smooth_curve_control = True
    target_rise_rate_mps2: float = 1.0        # 目标车速最大上升率，压弯后加速留足 |a| 余量

    def __post_init__(self) -> None:
        if not (math.isfinite(self.cruise_speed_kmh) and self.cruise_speed_kmh > 0.0):
            raise ValueError("巡航速度应为正的有限数值。")
        if not self.curve_lateral_accel_mps2 > 0.0:
            raise ValueError("弯道横向加速度上限应为正数，正无穷表示停用。")
        if not 0.0 <= self.min_curve_speed_mps < self.cruise_speed_mps:
            raise ValueError("弯道最低速度应在 [0, 巡航速度) 内。")
        if not 0.0 < self.lookahead_min_m < self.lookahead_max_m:
            raise ValueError("前视距离应满足 0 < 最小值 < 最大值。")
        if not 10.0 <= self.lane_change_length_m <= 150.0:
            raise ValueError("变道过渡距离应在 10~150 m 内。")
        if not 1.0 <= self.max_lane_offset_m <= 12.0:
            raise ValueError("允许的车道横向偏移应在 1~12 m 内。")
        if not 0.0 < self.wheelbase_m <= 6.0:
            raise ValueError("轴距应在 (0, 6] m 内。")
        if not 0.0 < self.wheel_angle_per_steer_rad <= 1.2:
            raise ValueError("方向盘到前轮转角的比例应在 (0, 1.2] 内。")
        if not 0.0 < self.max_steering <= 1.0:
            raise ValueError("方向盘上限应在 (0, 1] 内。")
        if not 0.0 < self.steering_slew_per_s:
            raise ValueError("方向盘变化率应大于 0。")
        if not 0.0 < self.curve_preview_min_m:
            raise ValueError("曲率前视距离应大于 0。")
        if not 0.0 <= self.finish_speed_mps < self.cruise_speed_mps:
            raise ValueError("终点保底速度应在 [0, 巡航速度) 内。")
        if not 0.0 < self.finish_decel_mps2 <= 3.0:
            raise ValueError("终点规划减速度应在 (0, 3] m/s² 内。")
        if not 0.0 < self.finish_zone_m:
            raise ValueError("终点降速区应大于 0。")
        if not 0.0 <= self.stop_margin_m < self.finish_zone_m:
            raise ValueError("终点速度包络余量应在 [0, 降速区) 内。")
        # 降速区必须覆盖从巡航速度减到 0 的距离，否则进入降速区的瞬间
        # 目标车速会从巡航值跳变，踏板会给出一次急刹并造成加速度尖峰。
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


@dataclass(frozen=True)
class Projection:
    """主车在参考路径上的投影。"""

    station_m: float        # 从路径起点沿参考线累计的弧长
    lateral_m: float        # 相对参考线的横向偏差，左正右负
    heading_rad: float      # 投影点处参考线的切向航向
    distance_m: float       # 到参考线的最近距离


@dataclass(frozen=True)
class Control:
    throttle: float
    brake: float
    steering: float         # MetaCar 约定：负数向左、正数向右
    remaining_m: float
    lateral_m: float
    station_m: float
    target_speed_mps: float
    curvature_1pm: float
    phase: str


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

        # 每个顶点处的离散曲率 κ=dθ/ds，正值为左弯。端点曲率记 0。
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
        """把位置投影到最近线段。

        ``hint_station`` 用于在折线拐角附近两段距离接近时优先选择上一帧的
        邻近段，避免投影点和累计弧长来回跳变。
        """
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
        # cumulative 长度为 n，segment 数为 n-1；用二分查找减少长路径开销。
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

    def slice_stations(self, start_m: float, end_m: float,
                       spacing_m: float = 0.5) -> "PolylinePath":
        """按弧长区间重采样成新折线，用于裁掉路线两端的多余部分。"""
        if not (math.isfinite(start_m) and math.isfinite(end_m)):
            raise ValueError("裁剪弧长必须是有限数值。")
        if not 0.0 < spacing_m <= 2.0:
            raise ValueError("重采样间距应在 (0, 2] m 内。")
        start = max(0.0, min(self.length_m, start_m))
        end = max(0.0, min(self.length_m, end_m))
        if end - start < self._MIN_LENGTH_M:
            raise ValueError("裁剪后的参考路径过短。")
        samples = []
        station = start
        while station < end:
            x, y, _ = self.point_at(station)
            samples.append((x, y))
            station += spacing_m
        x, y, _ = self.point_at(end)
        samples.append((x, y))
        return PolylinePath(samples, f"{self.name}（裁剪）")

    def slice_stations_raw(self, start_m: float, end_m: float) -> "PolylinePath":
        """按弧长区间裁剪，但保留原路线顶点，供后续拐角圆角化使用。

        重采样会把长直段和拐角一起切成等距折线，拐角两侧只剩 0.5 m，
        圆角半径会被压得很小；裁剪时保留原顶点则能保住拐角两侧的真实长度。
        """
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
        """返回折线所有内部顶点中最大的绝对转角（弧度）。"""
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
        """去掉直线上冗余的中间点，保留真正改变方向的顶点。

        平台路线在直道上可能每 1 m 一个点；若不先合并，圆角的切点会被
        紧邻拐角的短线段限制成不到 1 m。只删除到前后点连线距离不超过
        ``distance_tol_m`` 的点，因此不会抹掉弯道形状。
        """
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
        """把折线的急转弯顶点替换成半径 ``radius_m`` 的圆弧。

        平台路线可能按 3~5 m 间隔采样，弯道只剩一个尖锐顶点。直接用折线
        跟踪会切到内侧；用相切圆弧补出转弯段更接近真实道路。小转角顶点
        （密集圆弧采样）保持不变，接近 180° 的退化尖角也不做圆角。
        """
        if not (math.isfinite(radius_m) and 0.2 <= radius_m <= 200.0):
            raise ValueError("圆角半径应在 0.2~200 m 内。")
        if len(self.points) < 3:
            return self

        # 先算出每个顶点的转角，判断哪些顶点需要圆角；相邻两个急弯共享
        # 一条线段时要给彼此的切点留出空间，其余线段可用到 95%。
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
                # 接近 180° 的单个顶点是退化发卡弯，切点趋于无穷，无法
                # 用相切圆角表达；保留顶点交给纯跟踪，避免生成极小圆弧。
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
            # 循环末尾统一追加后一个顶点，t2 作为下一段的起点已经在前方，
            # 这里补上可避免丢点；重复点会在构造时自动去除。
            points.append(t2)
        points.append(self.points[-1])
        return PolylinePath(points, f"{self.name}（圆角）")

    # -------------------------------------------------------------- 路径构造
    @classmethod
    def from_route(cls, route_points, start: tuple[float, float],
                   end: tuple[float, float],
                   fillet_radius_m: float | None = 5.0,
                   append_end: bool = True) -> "PolylinePath":
        """用平台路线构造起点到终点的参考路径。

        平台路线可能覆盖整张地图或方向相反，因此先按起终点投影裁剪，再检查
        起点是否离路线过远。路线按 3~5 m 间隔采样时，弯道可能只剩一个尖锐
        顶点；``fillet_radius_m`` 不为 None 时用相切圆弧补出转弯段。
        ``append_end`` 为 False 时只返回路线本身，供变道叠加横向偏移后再接终点。
        路线不可用时抛出 ``ValueError``，由调用方改用推荐轨迹或报错。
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
            # 路线端点就是场景起终点时直接使用整条路线。蛇形/环形路线
            # 可能多次靠近起点，按投影裁剪容易选错分段。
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
            # 真实变道段是平缓弧线；单点发卡说明路线方向或采样异常，
            # 交给调用方改用推荐轨迹或报错。
            raise ValueError("平台路线包含接近 180° 的发卡尖角，无法作为变道参考线。")
        if fillet_radius_m is not None:
            trimmed = trimmed.fillet_corners(fillet_radius_m)
        if not append_end:
            return trimmed
        # 终点是平台判定的检查点，若它略偏离路线中心线，补一段短连线，
        # 保证车辆真正驶到检查点而不是停在路线投影处。
        last_x, last_y = trimmed.points[-1]
        end_distance = math.hypot(end[0] - last_x, end[1] - last_y)
        if 0.05 < end_distance <= 8.0:
            trimmed = cls(list(trimmed.points) + [end], "平台路线（含终点）")
        return trimmed

    @classmethod
    def from_lane_change(cls, route_points, start: tuple[float, float],
                         end: tuple[float, float],
                         transition_length_m: float = 55.0,
                         max_lane_offset_m: float = 8.0, *,
                         entry_heading_rad: float | None = None,
                         exit_heading_rad: float | None = None) -> "PolylinePath":
        """用平台路线和相邻车道终点构造变道参考路径。

        路线本身已经进入目标车道时直接使用；若路线只沿原车道、终点在
        相邻车道，则在路线末段叠加平滑横向偏移。跨相邻车道的斜直线用路向
        重建参考线。五次偏移使变道两端与道路方向和曲率平滑衔接。
        """
        base = cls.from_route(
            route_points, start, end,
            fillet_radius_m=5.0, append_end=False,
        )
        heading = exit_heading_rad if exit_heading_rad is not None else entry_heading_rad
        if heading is not None:
            # 部分平台路线只把相邻车道的起终点连成一条斜线。
            ux, uy = math.cos(heading), math.sin(heading)
            dx, dy = end[0] - start[0], end[1] - start[1]
            forward, offset = dx * ux + dy * uy, ux * dy - uy * dx
            last_heading = base.point_at(base.length_m)[2]
            # 短变道的末段斜线可能超过 18°。只有已确认下段直行且本段横移
            # 单调时才允许更大的尾段夹角，避免把真实转弯识别成变道。
            monotone = all(
                math.copysign(1.0, offset) * (ux * (by - ay) - uy * (bx - ax)) >= -0.12
                for (ax, ay), (bx, by) in zip(base.points, base.points[1:]))
            diagonal = exit_heading_rad is not None and monotone and 12.0 <= forward <= 30.0
            tolerance = math.radians(30.0 if diagonal else 18.0)
            heading_matches = abs(math.remainder(last_heading - heading, math.tau)) <= tolerance
            entry_matches = (entry_heading_rad is None
                             or abs(math.remainder(entry_heading_rad - heading, math.tau)) <= math.radians(18.0))
            chord_tolerance = 0.25 * math.hypot(dx, dy)
            follows_chord = all(
                abs(dx * (y - start[1]) - dy * (x - start[0])) <= chord_tolerance
                for x, y in base.points
            )
            # 平台也会给“先沿车道、再斜接检查点”的折线。用末段一辆车长的
            # 切向判断出场是否已对正，不能只看是否到达目标坐标。
            tail_x, tail_y, _ = base.point_at(max(0.0, base.length_m - 6.0))
            end_x, end_y = base.points[-1]
            tail_drift = ux * (end_y - tail_y) - uy * (end_x - tail_x)
            unfinished_shift = (
                exit_heading_rad is not None and abs(tail_drift) > 0.25
                and math.dist(base.points[-1], end) < 1.0
                and all(min(0.0, offset) - 0.25 <= ux * (y - start[1]) - uy * (x - start[0])
                        <= max(0.0, offset) + 0.25 for x, y in base.points)
                and all((bx - ax) * ux + (by - ay) * uy > math.cos(tolerance) * math.hypot(bx - ax, by - ay)
                        for (ax, ay), (bx, by) in zip(base.points, base.points[1:]))
            )
            if (forward >= 12.0 and 2.0 <= abs(offset) <= min(6.0, max_lane_offset_m)
                    and heading_matches and entry_matches
                    and (unfinished_shift or (follows_chord and base.max_abs_turn() <= math.radians(5.0)))):
                projected_end = (start[0] + ux * forward, start[1] + uy * forward)
                base = cls((start, projected_end), "同向车道参考线")
        last_x, last_y = base.points[-1]
        gap = math.hypot(end[0] - last_x, end[1] - last_y)
        if gap <= 1.0:
            return base

        end_x, end_y, heading = base.point_at(base.length_m)
        dx, dy = end[0] - end_x, end[1] - end_y
        lateral = math.cos(heading) * dy - math.sin(heading) * dx
        if abs(lateral) > max_lane_offset_m:
            raise ValueError(
                f"终点距平台路线横向 {abs(lateral):.1f} m，"
                f"超过允许的 {max_lane_offset_m:.1f} m。"
            )

        length = base.length_m
        # 变道提前开始、角度平缓：用更长的纵向过渡（更小横向角），并在过渡后
        # 留出对正距离，避免大角度斜切压路桩。
        # 五次偏移的最大斜率为 1.875 倍平均斜率。尽量为每米横移留出
        # 5.5 m 前进距离（峰值约 19°），出口至少保留 2 m 用于回正。
        straight_after = max(2.0, min(0.15 * length, length - 5.5 * abs(lateral)))
        transition_end = max(0.5 * length, length - straight_after)
        transition = min(transition_length_m, transition_end)
        transition_start = transition_end - transition

        samples: list[tuple[float, float]] = []
        station = 0.0
        while station < transition_start:
            x, y, _ = base.point_at(station)
            samples.append((x, y))
            station += 0.5
        while station < length:
            x, y, tangent = base.point_at(station)
            progress = min(1.0, max(0.0, (station - transition_start) / transition))
            blend = progress**3 * (10.0 + progress * (-15.0 + 6.0 * progress))
            offset = lateral * blend
            samples.append((
                x - math.sin(tangent) * offset,
                y + math.cos(tangent) * offset,
            ))
            station += 0.5
        x, y, tangent = base.point_at(length)
        samples.append((
            x - math.sin(tangent) * lateral,
            y + math.cos(tangent) * lateral,
        ))
        if math.hypot(end[0] - samples[-1][0], end[1] - samples[-1][1]) > 0.05:
            samples.append(end)
        return cls(samples, "平台路线（平滑变道）")



class LaneChangeController:
    """沿参考折线完成车辆变道：纯跟踪转向 + 曲率预限速。"""

    _ACCEL_FILTER_RATE = 0.25

    def __init__(self, path: PolylinePath, settings: LaneChangeSettings) -> None:
        self.path = path
        self.settings = settings
        self.curve_plan = CurvePlan(
            path, settings, steering=SteeringResponse(settings), include_finish=False,
        )
        self.tracker = PedalTracker()
        self.steering = 0.0
        self.last_station: float | None = None
        self.last_speed = 0.0
        self.accel_filtered = 0.0
        self.finish_brake = 0.0
        self.previous_target_speed: float | None = None

    def update(self, state: VehicleState, elapsed_s: float, step_s: float, *,
               gear_echo: str | None = None, brake_echo: float | None = None,
               throttle_echo: float | None = None, steering_echo: float | None = None) -> Control:
        if not all(math.isfinite(v) for v in (
            state.x, state.y, state.yaw_rad, state.speed_mps, elapsed_s, step_s,
        )):
            raise ValueError("收到无效的车辆位置、航向、速度或仿真时间。")
        if step_s <= 0.0 or step_s > 1.0:
            raise ValueError("仿真步长应在 (0, 1] s 内。")

        projection = self.path.project(state.x, state.y, self.last_station)
        self.last_station = projection.station_m
        remaining = self.path.length_m - projection.station_m
        if projection.station_m >= self.path.length_m - 0.05:
            # 投影在末端会钳位，沿出口切向单独计算越过终点的距离，
            # 这样平台延迟结束场景时车辆也会在 1 m 后停住而不是一直前进。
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

        if remaining <= -self.settings.finish_done_m:
            # 终点后不再需要抢时间，制动力斜坡接入，避免平台高刹车增益
            # 把一次 0.55 的阶跃放大成 5 m/s² 以上的减速度尖峰。
            self.finish_brake = min(
                self.settings.stop_brake_max,
                self.finish_brake + self.settings.stop_brake_ramp_per_s * step_s,
            )
            return self._control(0.0, self.finish_brake, 0.0, remaining, projection,
                                 0.0, 0.0, "已越过终点")

        if self.previous_target_speed is None and steering_echo is not None and speed > 0.3:
            self.steering = steering_echo
        steering = self._steering_control(state, projection, speed, step_s)
        target_speed, curvature, phase = self._target_speed(
            projection.station_m, remaining, speed
        )
        planned_speed = target_speed
        target_speed = self._slew_target_speed(target_speed, step_s)
        progress = self.tracker.observe_turn(state, steering, self.settings.max_steering, throttle_echo)
        start = self.tracker.start_from_rest(
            progress_m=progress, speed=speed, target_speed=min(planned_speed, target_speed),
            elapsed_s=elapsed_s, gear_echo=gear_echo, brake_echo=brake_echo, throttle_echo=throttle_echo,
        )
        if start is not None:
            throttle, launch_phase = start
            return self._control(throttle, 0.0, steering, remaining, projection,
                                 target_speed, curvature, launch_phase)
        brake_only = (
            gear_echo not in (None, "D") or (brake_echo or 0.0) > 0.02
            or planned_speed <= speed < self.tracker.LOW_SPEED_RELEASE_MPS
        )
        throttle, brake = self.tracker.update(
            target_speed, speed, step_s, brake_only=brake_only,
        )
        return self._control(throttle, brake, steering, remaining, projection,
                             target_speed, curvature, phase)

    # -------------------------------------------------------------- 横向控制
    def _steering_control(self, state: VehicleState, projection: Projection,
                          speed: float, step_s: float) -> float:
        response = self.curve_plan.steering
        target = response.track_command(
            self.curve_plan, projection, state.yaw_rad, speed,
            travel_yaw=getattr(state, "travel_yaw_rad", None), position=(state.x, state.y),
        )
        self.steering = response.smooth_command(target, self.steering, step_s)
        return self.steering

    # -------------------------------------------------------------- 纵向控制
    def _slew_target_speed(self, target_mps: float, step_s: float) -> float:
        """限制目标车速的每帧变化率。

        即使曲率前视或终点包络在某一帧给出明显更低的目标值，踏板跟踪器
        也只会收到渐变目标，不会因为目标阶跃而瞬态给出大制动力。
        """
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

    # ------------------------------------------------------------------ 输出
    def _control(self, throttle: float, brake: float, steering: float,
                 remaining_m: float, projection: Projection,
                 target_speed_mps: float, curvature: float,
                 phase: str) -> Control:
        return Control(
            throttle=throttle,
            brake=brake,
            steering=steering,
            remaining_m=remaining_m,
            lateral_m=projection.lateral_m,
            station_m=projection.station_m,
            target_speed_mps=target_speed_mps,
            curvature_1pm=curvature,
            phase=phase,
        )
