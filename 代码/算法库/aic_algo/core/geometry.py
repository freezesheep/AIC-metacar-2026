"""统一几何库：折线参考路径、投影、曲率与二维有向包围盒（OBB）。

合并自任务 18/21/22/23/24/25/26 的重复实现：以任务 25 的扩展版本为基准，
补回任务 21 的 ``extend_straight``、``obb_overlap_axes``、``point_in_obb``，
并保留 ``point_xy`` 兼容别名。所有任务共用这一份几何代码。
"""

import math
from bisect import bisect_left
from dataclasses import dataclass


def _point_xy(point) -> tuple[float, float]:
    """兼容 (x, y) 元组与 MetaCar Vector3/Vector2 两种坐标对象。"""
    try:
        return float(point[0]), float(point[1])
    except (TypeError, IndexError, KeyError):
        return float(point.x), float(point.y)


#: 公开别名，供沿用 ``point_xy`` 命名的任务直接导入。
point_xy = _point_xy


# MetaCar D 挡车速、舵角回显与航向变化的拟合系数，速度用 m/s。
STEERING_SPEED_LOSS = 0.0135


def steering_speed_limit_sq(curvature: float, wheelbase_m: float = 2.7,
                            planned_wheel_angle_rad: float = 0.532) -> float:
    """由可用前轮舵角和平台高速转向响应求可跟踪速度。"""
    if abs(curvature) <= 1e-6:
        return math.inf
    available_curvature = math.tan(planned_wheel_angle_rad) / wheelbase_m
    return max(0.0, (available_curvature / abs(curvature) - 1.0) / STEERING_SPEED_LOSS)


def braking_curve_speed(path, station_m: float, local_limit_mps: float, *,
                        lateral_accel_mps2: float, decel_mps2: float,
                        min_curve_speed_mps: float, speed_mps: float = 0.0) -> float:
    """从前方曲率限速反推当前允许速度，留出踏板响应距离。"""
    max_speed_sq = local_limit_mps**2
    response_distance = 0.35 * max(local_limit_mps, abs(speed_mps))
    horizon = station_m + response_distance + max_speed_sq / (2.0 * decel_mps2)
    first = bisect_left(path._cumulative, station_m)
    last = bisect_left(path._cumulative, horizon, first)
    for index in range(first, last):
        curvature = abs(path._vertex_curvature[index])
        if curvature <= 1e-4:
            continue
        curve_bound = (steering_speed_limit_sq(curvature) if math.isinf(lateral_accel_mps2)
                       else lateral_accel_mps2 / curvature)
        curve_speed_sq = max(min_curve_speed_mps**2, curve_bound)
        distance = max(0.0, path._cumulative[index] - station_m - response_distance)
        max_speed_sq = min(max_speed_sq, curve_speed_sq + 2.0 * decel_mps2 * distance)
    return math.sqrt(max_speed_sq)


@dataclass(frozen=True)
class Projection:
    station_m: float
    lateral_m: float
    heading_rad: float
    distance_m: float


def project_bend(path, x, y, hint_station, projection_type):
    """同一弯道按实际最近点更新里程，仅在交叠分支之间使用上帧提示。"""
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("投影位置包含非有限坐标。")
    if hint_station is None:
        start, stop = 0, len(path._segment_length)
    else:
        start = path._segment_index(hint_station - 8.0)
        stop = path._segment_index(hint_station + 22.0) + 1
    candidates = []
    nearest_distance = math.inf
    for index in range(start, stop):
        x0, y0 = path.points[index]
        ux, uy = path._dx[index], path._dy[index]
        segment_length = path._segment_length[index]
        along = (x - x0) * ux + (y - y0) * uy
        along = max(0.0, min(segment_length, along))
        px, py = x0 + along * ux, y0 + along * uy
        distance = math.hypot(x - px, y - py)
        nearest_distance = min(nearest_distance, distance)
        candidates.append(projection_type(
            station_m=path._cumulative[index] + along,
            lateral_m=ux * (y - y0) - uy * (x - x0),
            heading_rad=math.atan2(uy, ux),
            distance_m=distance,
        ))

    # 在附近线段选最近投影。密集采样时，按上一帧弧长选点会拖住投影。
    nearest = min(candidates, key=lambda item: item.distance_m)
    if hint_station is None:
        return nearest
    if nearest_distance > 2.0:
        return path.project(x, y)
    if abs(nearest.station_m - hint_station) > 3.0:
        # 近邻路段相交时，优先保留仍与上一帧相连的投影。
        consistent = [item for item in candidates
                      if abs(item.station_m - hint_station) <= 3.0
                      and item.distance_m <= nearest_distance + 0.05]
        return min(consistent, key=lambda item: item.distance_m, default=nearest)
    return nearest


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

    def extend_straight(self, extra_m: float) -> "PolylinePath":
        """沿末端切向延长路径，用于停车位在平台路线终点之后的情况。"""
        if not (math.isfinite(extra_m) and extra_m > 0.0):
            raise ValueError("路径延长距离应为正有限米数。")
        x, y, heading = self.point_at(self.length_m)
        tail = (x + extra_m * math.cos(heading), y + extra_m * math.sin(heading))
        return PolylinePath(list(self.points) + [tail], f"{self.name}（延长）")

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


def _obb_overlap(center1, axis1, half1, center2, axis2, half2,
                 margin_m: float = 0.0) -> bool:
    """两个矩形是否重叠。axis 为 ((ux,uy),(vx,vy))，half 为对应半长。"""
    axes = (axis1[0], axis1[1], axis2[0], axis2[1])
    for axis in axes:
        a = axis1[0][0] * axis[0] + axis1[0][1] * axis[1]
        b = axis1[1][0] * axis[0] + axis1[1][1] * axis[1]
        radius1 = half1[0] * abs(a) + half1[1] * abs(b)
        c = axis2[0][0] * axis[0] + axis2[0][1] * axis[1]
        d = axis2[1][0] * axis[0] + axis2[1][1] * axis[1]
        radius2 = half2[0] * abs(c) + half2[1] * abs(d)
        distance = abs((center2[0] - center1[0]) * axis[0]
                       + (center2[1] - center1[1]) * axis[1])
        if distance > radius1 + radius2 + margin_m:
            return False
    return True


def obb_overlap(x1: float, y1: float, yaw1: float, length1: float, width1: float,
                x2: float, y2: float, yaw2: float, length2: float, width2: float,
                margin_m: float = 0.0) -> bool:
    """按车身中心、航向、长宽判断两个有向矩形是否重叠。"""
    if min(length1, width1, length2, width2) <= 0.0:
        return False
    axis1 = ((math.cos(yaw1), math.sin(yaw1)),
             (-math.sin(yaw1), math.cos(yaw1)))
    axis2 = ((math.cos(yaw2), math.sin(yaw2)),
             (-math.sin(yaw2), math.cos(yaw2)))
    return _obb_overlap((x1, y1), axis1, (0.5 * length1, 0.5 * width1),
                        (x2, y2), axis2, (0.5 * length2, 0.5 * width2),
                        margin_m)


def obb_overlap_axes(cx: float, cy: float, axis, half,
                     x2: float, y2: float, yaw2: float,
                     length2: float, width2: float,
                     margin_m: float = 0.0) -> bool:
    """把任意轴向定义的矩形与一辆车身 OBB 做重叠判断。"""
    if min(length2, width2) <= 0.0:
        return False
    axis2 = ((math.cos(yaw2), math.sin(yaw2)),
             (-math.sin(yaw2), math.cos(yaw2)))
    return _obb_overlap((cx, cy), axis, half,
                        (x2, y2), axis2, (0.5 * length2, 0.5 * width2),
                        margin_m)


def point_in_obb(x: float, y: float, cx: float, cy: float, axis,
                 half, margin_m: float = 0.0) -> bool:
    """点是否落在给定轴向矩形的外扩范围内。"""
    dx, dy = x - cx, y - cy
    for unit, extent in zip(axis, half):
        if abs(dx * unit[0] + dy * unit[1]) > extent + margin_m:
            return False
    return True
