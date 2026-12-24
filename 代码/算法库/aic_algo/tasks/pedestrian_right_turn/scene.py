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
    """绿灯优先、其次黄灯、红灯，最后才是未知。"""
    return {"green": 0, "yellow": 1, "red": 2}.get(state, 3)



def _signal_for(message, path: PolylinePath, stop_line_station: float | None,
                approach_road_id: str | None) -> SignalState:
    """选择主车方向对应的信号灯，并读取右转/直行/左转状态。

    有行人右转以右转相位为主：右转箭头或直行圆盘只要有一个放行就
    按放行处理，避免平台的右转字段长期缺失或为红导致绿灯不起步。
    两个相位都不放行时按红灯停车。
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
            ("right_state", "right_remaining_time"),
            ("left_state", "left_remaining_time"),
        )
    elif heading_change > 0.0:
        phase_attrs = (
            ("straight_state", "straight_remaining_time"),
            ("left_state", "left_remaining_time"),
        )
    else:
        phase_attrs = (
            ("right_state", "right_remaining_time"),
            ("straight_state", "straight_remaining_time"),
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
            if distance > 80.0:
                continue
            road_id = str(getattr(light, "road_id", "") or "")
            road_match = 0 if approach_road_id \
                and road_id == approach_road_id else 1
            along = dx * ux + dy * uy
            lateral = -uy * dx + ux * dy
            ahead = 0 if along >= -2.0 else 1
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

    kinds = {
        ObstacleType.PEDESTRIAN: "pedestrian",
        ObstacleType.BICYCLE: "bicycle",
        ObstacleType.RIDER: "bicycle",
    }
    # 规则文档给出的数值：PEDESTRIAN=4、BICYCLE=8、RIDER=17。
    # 如果 SDK 返回的是整数值而不是枚举，也能正确识别弱势参与者。
    numeric_kinds = {4: "pedestrian", 8: "bicycle", 17: "bicycle"}
    participant_types = {
        ObstacleType.CAR, ObstacleType.TRUCK, ObstacleType.BUS,
        ObstacleType.SPECIAL_VEHICLE, ObstacleType.MOTORCYCLE,
        ObstacleType.DYNAMIC, ObstacleType.PEDESTRIAN,
        ObstacleType.BICYCLE, ObstacleType.RIDER,
    }
    result: list[ObservedVehicle] = []
    for item in message.obstacles or ():
        if item.id == ego_id:
            continue
        kind = kinds.get(item.type)
        if kind is None:
            raw_type = getattr(item.type, "value", item.type)
            kind = numeric_kinds.get(raw_type)
        if kind is None:
            if item.type not in participant_types:
                continue
            kind = "vehicle"
        if not all(math.isfinite(v) for v in (
            item.pos_x, item.pos_y, item.ori_z,
            item.vel_x, item.vel_y, item.length, item.width,
        )):
            continue
        length, width = item.length, item.width
        if kind in ("pedestrian", "bicycle") and min(length, width) <= 0.0:
            # 有的平台不给行人/骑行者尺寸；按 0.5 m 的保守包围盒处理，
            # 否则这些目标会被过滤掉，行人让行逻辑完全失效。
            length = width = 0.5
        if min(length, width) <= 0.0:
            continue
        result.append(ObservedVehicle(
            id=item.id,
            x=item.pos_x,
            y=item.pos_y,
            yaw_rad=-math.radians(item.ori_z),
            vx_mps=item.vel_x,
            vy_mps=item.vel_y,
            length_m=length,
            width_m=width,
            kind=kind,
        ))
    return tuple(result)

