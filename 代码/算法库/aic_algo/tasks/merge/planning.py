"""从公开地图定位汇入车道，并用整车外廓校验参考路线。"""

import math
from dataclasses import dataclass

from .geometry import PolylinePath, _point_xy

Point = tuple[float, float]
Segment = tuple[Point, Point]
PROTECTED_TYPES = {1, 2, 3}  # MetaCar 0.4.0 中线、道路侧线、实线


@dataclass(frozen=True)
class MergePlan:
    path: PolylinePath
    goal: Point
    source: str
    start_lane: str
    end_lane: str
    merge_start_m: float
    merge_end_m: float
    left: bool
    borders: tuple[Segment, ...]


def _nearest_lane(roads, point: Point, direction: Point):
    candidates = []
    for road in roads:
        if road.driving_type.value != 1:
            continue
        for lane in road.lanes:
            if len(lane.path_points) < 2:
                continue
            line = PolylinePath(lane.path_points)
            foot = line.project(*point)
            alignment = (math.cos(foot.heading_rad) * direction[0]
                         + math.sin(foot.heading_rad) * direction[1])
            if alignment > 0.5 and foot.distance_m <= lane.width / 2:
                candidates.append((foot.distance_m, road, lane, line))
    if not candidates:
        raise ValueError("场景端点未匹配到同向机动车道。")
    _, road, lane, line = min(candidates, key=lambda item: item[0])
    return road, lane, line


def _nearby_borders(roads, guide: PolylinePath) -> tuple[Segment, ...]:
    xs, ys = zip(*guide.points)
    xmin, xmax = min(xs) - 6.0, max(xs) + 6.0
    ymin, ymax = min(ys) - 6.0, max(ys) + 6.0
    segments = set()
    for road in roads:
        for lane in road.lanes:
            for border in (lane.left_border, lane.right_border):
                if border.type.value not in PROTECTED_TYPES:
                    continue
                points = list(map(_point_xy, border.path_points))
                for a, b in zip(points, points[1:]):
                    if (max(a[0], b[0]) >= xmin and min(a[0], b[0]) <= xmax
                            and max(a[1], b[1]) >= ymin and min(a[1], b[1]) <= ymax):
                        segments.add(tuple(sorted((a, b))))
    return tuple(sorted(segments))


def touches_border(x: float, y: float, yaw: float, length: float, width: float,
                   borders: tuple[Segment, ...], margin: float = 0.0) -> bool:
    """把地图线段变换到车身坐标，再检查与矩形的区间交集。"""
    forward_x, forward_y = math.cos(yaw), math.sin(yaw)
    for a, b in borders:
        ax, ay = a[0] - x, a[1] - y
        bx, by = b[0] - x, b[1] - y
        lower, upper = 0.0, 1.0
        for start, end, half in (
            (ax * forward_x + ay * forward_y, bx * forward_x + by * forward_y,
             length / 2 + margin),
            (-ax * forward_y + ay * forward_x, -bx * forward_y + by * forward_x,
             width / 2 + margin),
        ):
            delta = end - start
            if abs(delta) < 1e-8:
                if abs(start) > half:
                    break
                continue
            near, far = sorted(((-half - start) / delta, (half - start) / delta))
            lower, upper = max(lower, near), min(upper, far)
            if lower > upper:
                break
        else:
            return True
    return False


def _clear_path(path: PolylinePath, length: float, width: float,
                borders: tuple[Segment, ...]) -> bool:
    # 同时检查车头和车尾。缓冲量覆盖地图和控制离散采样误差的一部分。
    count = math.ceil(path.length_m / 0.20)
    for index in range(count + 1):
        x, y, yaw = path.point_at(path.length_m * index / count)
        if touches_border(x, y, yaw, length, width, borders, margin=0.07):
            return False
    return True


def _published_path(route_points, start: Point, end: Point) -> PolylinePath:
    guide = PolylinePath(route_points)
    if guide.project(*start).distance_m > 0.8 or guide.project(*end).distance_m > 0.8:
        raise ValueError("公开轨迹没有覆盖起点或终点。")
    path = PolylinePath.from_route(route_points, start, end, fillet_radius_m=None)
    # 坐标允许有采样舍入，终点判定仍使用场景坐标。
    if math.dist(path.points[-1], end) > 1e-3:
        if math.dist(path.points[-2], end) < 0.15:
            return PolylinePath((*path.points[:-2], end))
        return PolylinePath((*path.points[:-1], end))
    return path


def build_plan(roads, route_points, trajectory_points, start: Point, end: Point,
               car_length: float, car_width: float) -> MergePlan:
    dx, dy = end[0] - start[0], end[1] - start[1]
    separation = math.hypot(dx, dy)
    if not math.isfinite(separation) or separation < 2.0:
        raise ValueError("汇入场景起终点无效。")

    start_road, start_lane, entry = _nearest_lane(roads, start, (dx / separation, dy / separation))
    end_road, end_lane, exit_lane = _nearest_lane(roads, end, (dx / separation, dy / separation))
    if start_road.id == end_road.id:
        raise ValueError("起终点匹配到同一道路，无法确认汇入任务。")

    heading = entry.project(*start).heading_rad
    ux, uy = math.cos(heading), math.sin(heading)

    def along(point: Point) -> float:
        return (point[0] - start[0]) * ux + (point[1] - start[1]) * uy

    distance = along(end)
    lateral = -dx * uy + dy * ux
    left = lateral > 0.0
    side = start_lane.left_border if left else start_lane.right_border
    entry_end = along(entry.points[-1])
    exit_begin = along(exit_lane.points[0])

    # 目标点可能靠近路缘。沿终点横断面向目标车道中心靠拢，
    # 同时限制位移，保证仍可在目标点附近驶过。
    exit_foot = exit_lane.project(*end)
    center_x, center_y, _ = exit_lane.point_at(exit_foot.station_m)
    to_center = -(center_x - end[0]) * uy + (center_y - end[1]) * ux
    lateral += max(-0.55, min(0.55, to_center))

    # 唯一已知的主路边沿从出口段开始。提前一段车头长度收完方向，
    # 覆盖公开地图缺少边沿几何的过渡段，以及平台的转向跟踪误差。
    nose_clearance = car_length / 2 + 0.60
    merge_end = min(exit_begin - nose_clearance, entry_end + 10.0, distance - 4.0)
    merge_start = max(2.0, merge_end - max(11.0, abs(lateral) * 4.5))
    parallel = abs(math.remainder(exit_foot.heading_rad - heading, math.tau)) < 0.18
    borders = _nearby_borders(roads, PolylinePath((start, end)))
    # 仅在同向两车道之间存在虚线开口，且能在车道收窄前完成汇入时，
    # 才从车道几何重建平滑轨迹。其余场景须有覆盖终点的公开轨迹。
    if (parallel and side.type.value == 6 and merge_start < entry_end < merge_end
            and merge_end - merge_start >= max(7.0, abs(lateral) * 3.0)):
        dashed_begin = along(_point_xy(side.path_points[0])) if side.path_points else math.inf
        if merge_start >= dashed_begin:
            points = []
            count = math.ceil(distance / 0.25)
            for index in range(count + 1):
                s = distance * index / count
                blend = max(0.0, min(1.0, (s - merge_start) / (merge_end - merge_start)))
                offset = lateral * blend**3 * (10.0 + blend * (-15.0 + 6.0 * blend))
                points.append((start[0] + ux * s - uy * offset, start[1] + uy * s + ux * offset))
            path = PolylinePath(points, "地图车道与虚线")
            if _clear_path(path, car_length, car_width, borders):
                start_station = path.project(start[0] + ux * merge_start,
                                             start[1] + uy * merge_start).station_m
                end_station = path.project(start[0] + ux * merge_end - uy * lateral,
                                           start[1] + uy * merge_end + ux * lateral).station_m
                return MergePlan(path, end, path.name, start_lane.id, end_lane.id, start_station,
                                 end_station, left, borders)

    for points, label in ((route_points, "平台路线"), (trajectory_points, "推荐轨迹")):
        if not points:
            continue
        try:
            path = _published_path(points, start, end)
        except ValueError:
            continue
        if _clear_path(path, car_length, car_width, borders):
            end_station = path.project(*exit_lane.points[0]).station_m
            start_station = path.project(*entry.points[-1]).station_m
            return MergePlan(path, end, label, start_lane.id, end_lane.id,
                             max(0.0, min(start_station, end_station) - 4.0),
                             end_station, left, borders)
    raise ValueError("没有覆盖终点且整车能避开实线和路缘的汇入路线。")
