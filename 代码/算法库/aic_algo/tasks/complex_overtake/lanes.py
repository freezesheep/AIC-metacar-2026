"""从平台道路数据推导复杂超车场景的车道规划。

道路可以有多条同向车道，最左侧为高速车道，其余为低速/普通车道。平台
``SceneStaticData.roads`` 里的 ``LaneInfo`` 提供车道中心线、宽度以及左右
相邻车道 ID，据此可以确定：

* 起点所在车道到最左侧同向车道需要横移几条车道；
* 高速车道中心线相对参考路径的横向偏移（左正右负）；
* 终点所在车道相对参考路径的横向偏移，用于终点前回到正确车道。

没有道路数据时退化为「左移一条车道」，并在日志中明确标记。
"""

import math
from dataclasses import dataclass

from .controller import PolylinePath


@dataclass(frozen=True)
class LanePlan:
    """车道规划结果，偏移均相对控制器使用的基础参考路径。"""

    left_lane_count: int
    lane_width_m: float
    start_offset_m: float
    high_speed_offset_m: float
    return_offset_m: float
    start_lane_id: str
    high_speed_lane_id: str | None
    end_lane_id: str | None
    source: str


@dataclass(frozen=True)
class _LaneEntry:
    id: str
    width_m: float
    centerline: PolylinePath
    left_id: str
    right_id: str


def _point_xy(point) -> tuple[float, float]:
    try:
        return float(point[0]), float(point[1])
    except (TypeError, IndexError, KeyError):
        return float(point.x), float(point.y)


def _collect_lanes(roads) -> list[_LaneEntry]:
    entries: list[_LaneEntry] = []
    seen: set[str] = set()
    for road in roads or ():
        for lane in getattr(road, "lanes", None) or ():
            lane_id = str(getattr(lane, "id", "") or "")
            if not lane_id or lane_id in seen:
                continue
            points = []
            for point in getattr(lane, "path_points", None) or ():
                try:
                    points.append(_point_xy(point))
                except (TypeError, IndexError, ValueError, AttributeError):
                    points = []
                    break
            if len(points) < 2:
                continue
            try:
                centerline = PolylinePath(points, f"车道 {lane_id}")
                width = float(getattr(lane, "width", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if not 2.0 <= width <= 6.0:
                continue
            entries.append(_LaneEntry(
                id=lane_id,
                width_m=width,
                centerline=centerline,
                left_id=str(getattr(lane, "left_lane_id", "") or ""),
                right_id=str(getattr(lane, "right_lane_id", "") or ""),
            ))
            seen.add(lane_id)
    return entries


def _nearest_lane(entries: list[_LaneEntry], point: tuple[float, float]
                  ) -> tuple[_LaneEntry, float, float] | None:
    best: tuple[_LaneEntry, float, float] | None = None
    for entry in entries:
        projection = entry.centerline.project(*point)
        if best is None or projection.distance_m < best[1]:
            best = (entry, projection.distance_m, projection.station_m)
    if best is None:
        return None
    entry, distance, station = best
    if distance > max(2.6, 0.5 * entry.width_m + 0.9):
        return None
    return best


def _lane_heading(entry: _LaneEntry, station_m: float) -> float:
    return entry.centerline.point_at(station_m)[2]


def _lateral_on_base(base_path: PolylinePath, entry: _LaneEntry,
                     station_m: float) -> float:
    x, y, _ = entry.centerline.point_at(station_m)
    return base_path.project(x, y).lateral_m


def plan_lanes(roads, start: tuple[float, float], end: tuple[float, float],
               base_path: PolylinePath, fallback_lane_width_m: float = 3.5,
               max_left_lanes: int = 3) -> LanePlan:
    """根据道路车道和起终点生成横移计划。"""
    if not 1 <= max_left_lanes <= 4:
        raise ValueError("最多左侧车道数应在 1~4 之间。")
    if not 2.0 <= fallback_lane_width_m <= 5.0:
        raise ValueError("默认车道宽度应在 2~5 m 之间。")

    entries = _collect_lanes(roads)
    if not entries:
        return LanePlan(
            left_lane_count=1,
            lane_width_m=fallback_lane_width_m,
            start_offset_m=0.0,
            high_speed_offset_m=fallback_lane_width_m,
            return_offset_m=0.0,
            start_lane_id="",
            high_speed_lane_id=None,
            end_lane_id="",
            source="无道路车道数据，默认左移 1 条",
        )

    by_id = {entry.id: entry for entry in entries}
    nearest_start = _nearest_lane(entries, start)
    if nearest_start is None:
        return LanePlan(
            left_lane_count=1,
            lane_width_m=fallback_lane_width_m,
            start_offset_m=0.0,
            high_speed_offset_m=fallback_lane_width_m,
            return_offset_m=0.0,
            start_lane_id="",
            high_speed_lane_id=None,
            end_lane_id="",
            source="起点不在已知车道内，默认左移 1 条",
        )

    start_lane, _, start_station = nearest_start
    start_heading = _lane_heading(start_lane, start_station)
    start_offset = _lateral_on_base(base_path, start_lane, start_station)
    widths = [start_lane.width_m]
    count = 0
    previous_offset = start_offset
    high_speed_lane = start_lane
    high_speed_offset = start_offset
    current = start_lane
    visited = {start_lane.id}

    while count < max_left_lanes:
        left_id = current.left_id
        if not left_id or left_id in visited:
            break
        candidate = by_id.get(left_id)
        if candidate is None:
            break
        projection = candidate.centerline.project(*start)
        heading = _lane_heading(candidate, projection.station_m)
        heading_change = abs(math.remainder(heading - start_heading, math.tau))
        # 对向车道与当前车道方向相差约 180°，不能作为同向高速车道。
        if heading_change > math.radians(45.0):
            break
        offset = _lateral_on_base(base_path, candidate, projection.station_m)
        if offset < previous_offset + 0.5 * min(candidate.width_m,
                                                  current.width_m):
            break
        if offset > 16.0:
            break
        count += 1
        widths.append(candidate.width_m)
        previous_offset = offset
        high_speed_offset = offset
        high_speed_lane = candidate
        current = candidate
        visited.add(candidate.id)

    geometric = False
    if count == 0:
        # 部分平台数据只给车道中心线、不给 leftLane 链。起点车道确实在
        # 最左侧时这里找不到任何候选；若左侧还有并排的同向车道，则按
        # 几何选最左的一条，避免整段“只跟车不超车”。
        start_station = base_path.project(*start).station_m
        for entry in entries:
            if entry.id in visited:
                continue
            projection = entry.centerline.project(*start)
            lane_x, lane_y, lane_heading = entry.centerline.point_at(
                projection.station_m)
            beside = base_path.project(lane_x, lane_y)
            # 车道必须和起点并排，避免把远处另一条路的车道当成邻居。
            if abs(beside.station_m - start_station) > 5.0:
                continue
            if abs(math.remainder(lane_heading - start_heading, math.tau)) \
                    > math.radians(45.0):
                continue
            offset = beside.lateral_m
            if offset < start_offset + 0.5 * min(entry.width_m,
                                                 start_lane.width_m):
                continue
            if offset > 16.0 or offset - start_offset \
                    > max_left_lanes * max(entry.width_m, start_lane.width_m) + 0.5:
                continue
            if offset > high_speed_offset:
                high_speed_offset = offset
                high_speed_lane = entry
                geometric = True
        if high_speed_lane is not start_lane:
            widths.append(high_speed_lane.width_m)
            mean_width = sum(widths) / len(widths)
            count = max(1, round((high_speed_offset - start_offset) / mean_width))

    lane_width = sum(widths) / len(widths)
    if count == 0:
        high_speed_offset = start_offset
        source = "起点已在最左侧高速车道"
    else:
        if high_speed_offset - start_offset < 0.8:
            # 基础路径与车道中心线不平行时投影可能失真，用车道宽度兜底。
            high_speed_offset = start_offset + count * lane_width
        source = (f"道路车道（leftLane 链缺失，按几何左移 {count} 条）"
                  if geometric else f"道路车道（起点车道左移 {count} 条）")

    return_offset = 0.0
    end_lane_id: str | None = None
    nearest_end = _nearest_lane(entries, end)
    if nearest_end is not None:
        end_lane, _, end_station = nearest_end
        end_lane_id = end_lane.id
        candidate_offset = _lateral_on_base(base_path, end_lane, end_station)
        if abs(candidate_offset) <= 10.0:
            return_offset = candidate_offset

    return LanePlan(
        left_lane_count=count,
        lane_width_m=lane_width,
        start_offset_m=start_offset,
        high_speed_offset_m=high_speed_offset,
        return_offset_m=return_offset,
        start_lane_id=start_lane.id,
        high_speed_lane_id=high_speed_lane.id if count > 0 else None,
        end_lane_id=end_lane_id,
        source=source,
    )
