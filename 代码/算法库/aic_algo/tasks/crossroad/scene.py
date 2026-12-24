"""平台数据解析辅助（由原 metacar_runner 抽出的算法部分）。"""

import math

from .controller import ObservedVehicle, SignalState, PolylinePath


def _stop_line_station(roads, path: PolylinePath, approach_road_id=None, *, with_road=False):
    """优先使用实际横跨路线的停止线，保留该线所属道路用于匹配本向灯。"""
    candidates = []
    for road in roads or ():
        points = getattr(road, "stop_line", None) or ()
        road_id = str(getattr(road, "id", "") or "")
        for a, b in zip(points, points[1:]):
            dx, dy = b.x - a.x, b.y - a.y
            if not all(map(math.isfinite, (a.x, a.y, b.x, b.y))) or math.hypot(dx, dy) < 0.05:
                continue
            mid = path.project((a.x + b.x) / 2, (a.y + b.y) / 2)
            if mid.distance_m > 8.0 or abs(math.cos(math.atan2(dy, dx) - mid.heading_rad)) > 0.5:
                continue
            pa, pb = path.project(a.x, a.y), path.project(b.x, b.y)
            crosses = pa.lateral_m * pb.lateral_m <= 0
            if not crosses and min(pa.distance_m, pb.distance_m) > 1.4:
                continue
            fraction = abs(pa.lateral_m) / max(abs(pa.lateral_m) + abs(pb.lateral_m), 1e-6)
            station = pa.station_m + fraction * (pb.station_m - pa.station_m)
            if 1.0 < station < path.length_m:
                candidates.append((not crosses, station, road_id != approach_road_id, road_id))
    _, station, _, road_id = min(candidates, default=(True, None, True, None))
    return (station, road_id) if with_road else station


def _exit_road(roads, path, station, approach):
    """部分路口的本向灯挂在出口道，仅认可地图连接且与行驶方向相符的后继。"""
    if station is None or not approach:
        return None
    incoming = next((road for road in roads if str(getattr(road, "id", "")) == approach), None)
    successors = set(map(str, getattr(incoming, "successor_ids", ()) or ()))
    matches = set()
    for road in roads:
        rid = str(getattr(road, "id", ""))
        if rid not in successors:
            continue
        for lane in getattr(road, "lanes", ()) or ():
            points = getattr(lane, "path_points", ()) or ()
            if len(points) < 2:
                continue
            a, b = points[:2]
            foot = path.project(a.x, a.y)
            direction = math.atan2(b.y - a.y, b.x - a.x)
            if (0 < foot.station_m - station <= 55 and foot.distance_m <= 1.8
                    and math.hypot(b.y - a.y, b.x - a.x) > 0.01
                    and math.cos(direction - foot.heading_rad) > 0.9):
                matches.add(rid)
    return next(iter(matches)) if len(matches) == 1 else None


def _stop_line_from_lights(message, path: PolylinePath) -> float | None:
    """道路没有 stopLine 时，用最近的信号灯位置投影推断停止线。"""
    best: tuple[float, float] | None = None
    for group in getattr(message, "traffic_light_groups", None) or ():
        for light in getattr(group, "traffic_lights", None) or ():
            position = getattr(light, "position", None)
            if position is None:
                continue
            projection = path.project(position.x, position.y)
            if projection.distance_m > 8.0 or projection.station_m < 1.0:
                continue
            if best is None or projection.station_m < best[0]:
                best = (projection.station_m, projection.distance_m)
    return None if best is None else best[0]


def _state_name(state) -> str:
    name = getattr(state, "name", None)
    if name is not None:
        return str(name).lower()
    return str(state).lower()


def _signal_for(message, path: PolylinePath, stop_line_station: float | None,
                approach_road_id: str | None, exit_road_id=None) -> SignalState:
    """选择主车方向对应的信号灯，并读取直行/左转/右转状态。"""
    if stop_line_station is None:
        return SignalState()
    stop_x, stop_y, _ = path.point_at(stop_line_station)
    before = path.point_at(max(0.0, stop_line_station - 10.0))[2]
    after = path.point_at(
        min(path.length_m, stop_line_station + 10.0)
    )[2]
    heading_change = math.remainder(after - before, math.tau)
    if abs(heading_change) < math.radians(20.0):
        state_attr, time_attr = "straight_state", "straight_remaining_time"
    elif heading_change > 0.0:
        state_attr, time_attr = "left_state", "left_remaining_time"
    else:
        state_attr, time_attr = "right_state", "right_remaining_time"

    candidates = []
    nearby = []
    for group in getattr(message, "traffic_light_groups", None) or ():
        for light in getattr(group, "traffic_lights", None) or ():
            position = getattr(light, "position", None)
            if position is None:
                continue
            distance = math.hypot(position.x - stop_x, position.y - stop_y)
            if not math.isfinite(distance) or distance > 55.0:
                continue
            road_id = str(getattr(light, "road_id", "") or "")
            light_id = str(getattr(light, "id", "") or "")
            color = _state_name(getattr(light, state_attr, "unknown"))
            nearby.append((road_id, light_id, color, round(distance, 1)))
            if approach_road_id and road_id == approach_road_id:
                priority = 0
            elif exit_road_id and road_id == exit_road_id:
                priority = 1
            elif (not approach_road_id or not road_id) and distance <= 8.0:
                priority = 2
            else:
                continue
            candidates.append((priority, distance, road_id, light_id, color, light))
    evidence = tuple(sorted(nearby))
    if not candidates:
        return SignalState(candidates=evidence, source="无匹配灯")
    priority, _, road_id, light_id, color, light = min(candidates, key=lambda item: item[:4])
    # 同一方向有多个灯头时，不能只凭灯杆距离在互相矛盾的灯色中选择绿灯。
    if priority == 2 and any(row[2] != color for row in nearby):
        return SignalState(candidates=evidence, source="道路不明确且灯色冲突")
    if any(row[4] != color for row in candidates if row[0] == priority):
        return SignalState(candidates=evidence, source="本向灯色冲突")
    try:
        remaining = float(getattr(light, time_attr, None))
    except (ValueError, TypeError, OverflowError):
        remaining = None
    return SignalState(
        state=color if color in ("red", "green", "yellow") else "unknown",
        remaining_s=remaining if remaining is not None and math.isfinite(remaining) and remaining >= 0 else None,
        light_id=light_id, road_id=road_id, candidates=evidence,
        source=("停止线道路", "同向后继", "道路不明确")[priority],
    )


def _obstacles(message, ego_id: int) -> tuple[ObservedVehicle, ...]:
    try:
        from metacar.models import ObstacleType
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先按 README 安装依赖。") from exc

    participant_types = {
        ObstacleType.CAR, ObstacleType.TRUCK, ObstacleType.BUS,
        ObstacleType.SPECIAL_VEHICLE, ObstacleType.MOTORCYCLE,
        ObstacleType.DYNAMIC, ObstacleType.PEDESTRIAN,
        ObstacleType.BICYCLE, ObstacleType.RIDER,
    }
    result: list[ObservedVehicle] = []
    for item in message.obstacles or ():
        if item.id == ego_id or item.type not in participant_types:
            continue
        if not all(math.isfinite(v) for v in (
            item.pos_x, item.pos_y, item.ori_z,
            item.length, item.width,
        )) or min(item.length, item.width) <= 0.0:
            continue
        # 速度异常时仍保留有定位的车身，由控制器用位置差分恢复运动。
        vx, vy = getattr(item, "vel_x", None), getattr(item, "vel_y", None)
        result.append(ObservedVehicle(
            id=item.id,
            x=item.pos_x,
            y=item.pos_y,
            yaw_rad=-math.radians(item.ori_z),
            vx_mps=math.nan if vx is None else vx,
            vy_mps=math.nan if vy is None else vy,
            length_m=item.length,
            width_m=item.width,
        ))
    return tuple(result)

