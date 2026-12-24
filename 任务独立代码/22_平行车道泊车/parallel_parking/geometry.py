"""折线参考路径与二维有向包围盒（OBB）几何工具。

坐标单位为米，航向为数学正方向（逆时针）弧度。本模块不依赖 MetaCar SDK，
离线演示与单元测试可直接复用。
"""

import math
from dataclasses import dataclass


def point_xy(point) -> tuple[float, float]:
    """兼容 (x, y) 元组与 MetaCar Vector3/Vector2 两种坐标对象。"""
    try:
        return float(point[0]), float(point[1])
    except (TypeError, IndexError, KeyError):
        return float(point.x), float(point.y)


@dataclass(frozen=True)
class Projection:
    station_m: float      # 投影点距路径起点的弧长
    lateral_m: float      # 相对路径的横向偏差，路径左侧为正
    heading_rad: float    # 投影点处路径切向
    distance_m: float     # 原位置到投影点的直线距离


class PolylinePath:
    """折线参考路径：投影、按弧长取点、区间裁剪。"""

    _MIN_POINT_SPACING_M = 1e-3
    _MIN_LENGTH_M = 0.5

    def __init__(self, points, name: str = "参考路径") -> None:
        cleaned: list[tuple[float, float]] = []
        for point in points:
            try:
                x, y = point_xy(point)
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

    def slice_stations_raw(self, start_m: float, end_m: float) -> "PolylinePath":
        """按弧长区间裁剪，保留原路线顶点。"""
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

    def extend_straight(self, extra_m: float) -> "PolylinePath":
        """沿末端切向延长路径，用于停车位在平台路线终点之后的情况。"""
        if not (math.isfinite(extra_m) and extra_m > 0.0):
            raise ValueError("路径延长距离应为正有限米数。")
        x, y, heading = self.point_at(self.length_m)
        tail = (x + extra_m * math.cos(heading), y + extra_m * math.sin(heading))
        return PolylinePath(list(self.points) + [tail], f"{self.name}（延长）")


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
