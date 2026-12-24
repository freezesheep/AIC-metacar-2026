"""斜坡泊车场景解析：道路坡度、接近车道和车位/障碍物（算法部分）。"""

import logging
import math
from dataclasses import replace

from .geometry import PolylinePath, point_xy
from .planner import Box, Car, Lane, Pose, local, make_plan

logger = logging.getLogger(__name__)
#: 原 runner 使用 ``log`` 命名，保留别名避免抽取后的函数找不到 logger。
log = logger

def _grade(a, b):
    dx, dy = b.x - a.x, b.y - a.y
    dz = b.z - a.z
    length2 = dx * dx + dy * dy
    if (not all(map(math.isfinite, (dx, dy, dz))) or length2 < 0.5**2
            or abs(dz) > math.sqrt(length2) * math.tan(math.radians(30))):
        return None
    return dz * dx / length2, dz * dy / length2


def _route_grade(route, start):
    for a, b in sorted(zip(route, route[1:]), key=lambda pair: math.dist(point_xy(pair[0]), start.xy)):
        if math.dist(point_xy(a), start.xy) > 6.0:
            break
        heading = math.atan2(b.y - a.y, b.x - a.x)
        if abs(math.remainder(heading - start.yaw, math.pi)) <= 0.40:
            grade = _grade(a, b)
            if grade is not None:
                return grade
    return None


def _lane_candidates(data, start, scene_grade=None):
    road_lanes = []
    route_grade = _route_grade(data.route, start)
    for road in data.roads:
        if road.driving_type.value != 1:
            continue
        grade = _grade(road.begin_pos, road.end_pos)
        source = "道路起终点高程"
        if route_grade is not None and (grade is None or math.hypot(*grade) < 0.01):
            grade, source = route_grade, "接近段路线高程"
        elif scene_grade is not None and (grade is None or math.hypot(*grade) < 0.01):
            grade, source = scene_grade, "本场景起终点高程"
        if grade is None:
            continue
        borders = tuple(dict.fromkeys(
            (getattr(border.type, "name", str(border.type)),
             tuple(map(point_xy, border.path_points)))
            for other in road.lanes
            for border in (other.left_border, other.right_border)
            if border is not None
        ))
        for lane in road.lanes:
            try:
                path = PolylinePath(lane.path_points, f"道路 {road.id} 车道 {lane.id}")
            except ValueError:
                continue
            lines = [tuple(map(point_xy, road.stop_line))]
            lines.extend(points for kind, points in borders if kind == "STOP_LINE")
            item = Lane(path, borders, tuple(line for line in lines if line), grade, source)
            road_lanes.append((road, item))
    choices = []
    for road, item in road_lanes:
        projection = item.path.project(*start.xy)
        if projection.distance_m > 1.6:
            continue
        path = item.path
        if abs(math.remainder(start.yaw - projection.heading_rad, math.tau)) > math.pi / 2:
            path = PolylinePath(reversed(path.points), path.name)
        choices.append(_extend_lane(road, replace(item, path=path), road_lanes))
    return tuple(choices)


def _extend_lane(road, lane, road_lanes):
    """地图把相邻直坡拆成多个道路段时，沿同方向且端点相接的车道继续。"""
    points = list(lane.path.points)
    borders, lines = list(lane.borders), list(lane.stop_lines)
    used = {lane.path.name}
    for _ in range(len(road_lanes)):
        heading = math.atan2(points[-1][1] - points[-2][1], points[-1][0] - points[-2][0])
        candidates = []
        for other, item in road_lanes:
            if item.path.name in used:
                continue
            linked = other.id in (*road.predecessor_ids, *road.successor_ids)
            for following in (item.path.points, item.path.points[::-1]):
                dx = following[0][0] - points[-1][0]
                dy = following[0][1] - points[-1][1]
                distance = math.hypot(dx, dy)
                tangent = math.atan2(following[1][1] - following[0][1], following[1][0] - following[0][0])
                angle = abs(math.remainder(tangent - heading, math.tau))
                short_join = distance <= (0.75 if linked else 0.20) and angle < 0.30
                # 连续地图中相连车道可能有采样断口。只补前方的同向缺口，
                # 排除相邻平行车道和方向不一致的路段。
                along = dx * math.cos(heading) + dy * math.sin(heading)
                lateral = dy * math.cos(heading) - dx * math.sin(heading)
                linked_gap = linked and distance <= 2.0 and angle < 0.18 \
                    and along > 0.0 and abs(lateral) <= 0.30
                if short_join or linked_gap:
                    candidates.append((distance, other, item, following))
        if not candidates:
            break
        _, road, item, following = min(candidates, key=lambda candidate: candidate[0])
        used.add(item.path.name)
        points.extend(following[1:] if math.dist(points[-1], following[0]) < 1e-3 else following)
        borders.extend(item.borders)
        lines.extend(item.stop_lines)
    return replace(lane, path=PolylinePath(points, lane.path.name), borders=tuple(borders), stop_lines=tuple(lines))


def _objects(message):
    slots, obstacles = [], []
    ignored = {"ROAD_MARK", "TRAFFIC_SIGN", "TRAFFIC_LIGHT", "SPEED_LIMIT_SIGN"}
    people = {"PEDESTRIAN", "BICYCLE", "RIDER", "MOTORCYCLE"}
    for item in message.obstacles:
        kind = item.type.name
        if item.id == message.main_vehicle.id or kind in ignored:
            continue
        if not all(map(math.isfinite, (item.pos_x, item.pos_y, item.pos_z, item.ori_z, item.length, item.width))):
            raise ValueError(f"障碍物或车位 #{item.id} 的位置、方向或尺寸无效")
        yaw, length, width = -math.radians(item.ori_z), item.length, item.width
        if kind == "PARKING_SLOT":
            if min(length, width) <= 0.0:
                log.warning("车位 #%s 尺寸无效，跳过", item.id)
                continue
            if length < width:
                length, width, yaw = width, length, yaw + math.pi / 2
            slots.append(Box(item.id, item.pos_x, item.pos_y, yaw, length, width, item.pos_z))
        else:
            if min(length, width) <= 0.0:
                if kind not in people:
                    raise ValueError(f"障碍物 #{item.id} 缺少有效长宽")
                length = width = 0.70
            obstacles.append(Box(item.id, item.pos_x, item.pos_y, yaw, length, width, item.pos_z))
    return tuple(slots), tuple(obstacles)


def _diagnose(data, state, car, lanes, slots, obstacles, end):
    log.info("路线 %d 点 | 道路 %d 条 | 车道候选 %d | 起始位姿 %.2f, %.2f, z=%.2f, 航向 %.1f°",
             len(data.route), len(data.roads), len(lanes), state.x, state.y, state.z, math.degrees(state.yaw))
    log.info("主车 %.2f×%.2f m | 障碍物 %d | 场景目标 %s", car.length, car.width, len(obstacles), end)
    for lane in lanes:
        gx, gy = lane.gradient
        grade = math.degrees(math.atan(gx * math.cos(state.yaw) + gy * math.sin(state.yaw)))
        log.info("%s | 当前坡角 %+.2f°（%s）| 停止线 %d 条 | 边界 %d 条",
                 lane.path.name, grade, lane.grade_source, len(lane.stop_lines), len(lane.borders))
    for slot in slots:
        occupied = any(slot.overlaps(obstacle, -0.08) for obstacle in obstacles)
        log.info("车位 #%s | 中心 (%.2f, %.2f, z=%.2f) | %.2f×%.2f m | 航向 %.1f° | %s",
                 slot.id, slot.x, slot.y, slot.z, slot.length, slot.width, math.degrees(slot.yaw),
                 "占用" if occupied else "空闲")
    for obstacle in obstacles:
        log.info("障碍 #%s | 中心 (%.2f, %.2f, z=%.2f) | %.2f×%.2f m | 航向 %.1f°",
                 obstacle.id, obstacle.x, obstacle.y, obstacle.z, obstacle.length, obstacle.width,
                 math.degrees(obstacle.yaw))

