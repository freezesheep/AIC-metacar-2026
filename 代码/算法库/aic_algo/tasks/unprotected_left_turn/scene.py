"""平台数据解析辅助（由原 metacar_runner 抽出的算法部分）。"""

import math

from .controller import ObservedVehicle, SignalState, PolylinePath

def _stop_line_station(roads, path: PolylinePath,
                      approach_road_id: str | None = None) -> float | None:
    """从道路 stopLine 点集找主车前方最近的停止线弧长。"""
    candidates: list[tuple[float, int, str]] = []
    for road in roads or ():
        points = list(getattr(road, "stop_line", None) or ())
        if len(points) < 2:
            continue
        xs = [point.x for point in points]
        ys = [point.y for point in points]
        projection = path.project(sum(xs) / len(xs), sum(ys) / len(ys))
        if projection.distance_m > 8.0 or projection.station_m < 1.0:
            continue
        # 主车方向的停止线横跨车道，与路径切向接近垂直；横向道路的
        # 停止线往往与路径平行，不能误用。
        line_angle = math.atan2(ys[-1] - ys[0], xs[-1] - xs[0])
        heading = path.point_at(projection.station_m)[2]
        if abs(math.cos(line_angle - heading)) > 0.5:
            continue
        road_id = str(getattr(road, "id", "") or "")
        priority = 0 if approach_road_id and road_id == approach_road_id else 1
        candidates.append((projection.station_m, priority, road_id))
    if not candidates:
        return None
    preferred = [item for item in candidates if item[1] == 0] or candidates
    return min(preferred, key=lambda item: item[0])[0]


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


def _phase_state(light, state_attr: str) -> str:
    state = getattr(light, state_attr, None)
    return "unknown" if state is None else _state_name(state)


def _phase_priority(state: str) -> int:
    """绿灯优先、其次黄灯、红灯，最后才是未知。

    无保护左转场景里，直行圆盘绿灯才允许左转；有些平台的左转字段
    长期为红灯或缺失。若直行已经放行，就不能被左转字段一直挡住。
    """
    return {"green": 0, "yellow": 1, "red": 2}.get(state, 3)



def _signal_for(message, path: PolylinePath, stop_line_station: float | None,
                approach_road_id: str | None) -> SignalState:
    """选择主车方向对应的信号灯，并读取左转/直行/右转状态。

    无保护左转以直行圆盘信号为主：直行/左转两个相位里只要有一个
    放行就按放行处理，避免左转字段长期为红导致绿灯不起步。若两个
    相位都没有放行，再按红灯处理。
    """
    if stop_line_station is None:
        return SignalState()
    stop_x, stop_y, _ = path.point_at(stop_line_station)
    before = path.point_at(max(0.0, stop_line_station - 10.0))[2]
    after = path.point_at(
        min(path.length_m, stop_line_station + 25.0)
    )[2]
    heading_change = math.remainder(after - before, math.tau)
    if abs(heading_change) < math.radians(20.0):
        phase_attrs = (
            ("straight_state", "straight_remaining_time"),
            ("left_state", "left_remaining_time"),
            ("right_state", "right_remaining_time"),
        )
    elif heading_change > 0.0:
        phase_attrs = (
            ("straight_state", "straight_remaining_time"),
            ("left_state", "left_remaining_time"),
        )
    else:
        phase_attrs = (
            ("straight_state", "straight_remaining_time"),
            ("right_state", "right_remaining_time"),
        )

    approach_heading = path.point_at(max(0.0, stop_line_station - 10.0))[2]
    ux, uy = math.cos(approach_heading), math.sin(approach_heading)
    best: tuple[tuple[int, int, float], object] | None = None
    for group in getattr(message, "traffic_light_groups", None) or ():
        for light in getattr(group, "traffic_lights", None) or ():
            position = getattr(light, "position", None)
            if position is None:
                continue
            dx, dy = position.x - stop_x, position.y - stop_y
            distance = math.hypot(dx, dy)
            # 有的路口灯在停止线后 30~60 m，不能只搜 30 m，否则会漏掉
            # 主车进口道的灯，转而选到别的道路长期红灯。
            if distance > 80.0:
                continue
            road_id = str(getattr(light, "road_id", "") or "")
            road_match = 0 if approach_road_id \
                and road_id == approach_road_id else 1
            along = dx * ux + dy * uy
            lateral = -uy * dx + ux * dy
            ahead = 0 if along >= -2.0 else 1
            # 平台实跑中主车进口道的灯可能在停止线后约 40 m；如果只按
            # 距离选，会选到离停止线更近但横向 15~20 m 的相邻道路灯。
            # 用横向距离分档优先靠近本车道的灯，再比较距离。
            lateral_bucket = int(abs(lateral) // 5.0)
            key = (road_match, ahead, lateral_bucket, distance)
            if best is None or key < best[0]:
                best = (key, light)
    if best is None:
        return SignalState()
    light = best[1]

    chosen: tuple[int, int, str, float | None] | None = None
    for order, (state_attr, time_attr) in enumerate(phase_attrs):
        state = _phase_state(light, state_attr)
        remaining = getattr(light, time_attr, None)
        priority = _phase_priority(state)
        if chosen is None or (priority, order) < (chosen[0], chosen[1]):
            chosen = (priority, order, state, remaining)
    if chosen is None:
        return SignalState()
    _, _, state, remaining = chosen
    return SignalState(
        state=state,
        remaining_s=float(remaining) if remaining is not None else None,
        light_id=str(getattr(light, "id", "") or ""),
        straight_state=_phase_state(light, "straight_state"),
        left_state=_phase_state(light, "left_state"),
        right_state=_phase_state(light, "right_state"),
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
            item.vel_x, item.vel_y, item.length, item.width,
        )) or min(item.length, item.width) <= 0.0:
            continue
        result.append(ObservedVehicle(
            id=item.id,
            x=item.pos_x,
            y=item.pos_y,
            yaw_rad=-math.radians(item.ori_z),
            vx_mps=item.vel_x,
            vy_mps=item.vel_y,
            length_m=item.length,
            width_m=item.width,
        ))
    return tuple(result)

