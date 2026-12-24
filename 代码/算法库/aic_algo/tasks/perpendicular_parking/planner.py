"""垂直倒车的起点与轨迹，按轴距、舵角和整车扫掠空间验算。"""

import math
from dataclasses import dataclass, replace

from .geometry import PolylinePath, obb_overlap

STEP_M = 0.12
BUFFER_M = 0.06
# 带前置定位点的倒车，给舵机滞后和后轴估计误差留出外侧扫掠余量。
TRACKING_BUFFER_M = 0.20


@dataclass(frozen=True)
class Staging:
    approach: PolylinePath
    stage_xy: tuple[float, float]
    heading_rad: float
    reverse: PolylinePath
    lead_m: float


def _world(slot, along, inward):
    return (slot.slot.x + slot.along[0] * along + slot.inward[0] * inward,
            slot.slot.y + slot.along[1] * along + slot.inward[1] * inward)


def _local(slot, x, y):
    dx, dy = x - slot.slot.x, y - slot.slot.y
    return (dx * slot.along[0] + dy * slot.along[1],
            dx * slot.inward[0] + dy * slot.inward[1])


def _samples(length):
    count = max(1, math.ceil(length / STEP_M))
    return (i / count for i in range(1, count + 1))


def rear_position(x, y, yaw, offset):
    return x - offset * math.cos(yaw), y - offset * math.sin(yaw)


def pose_obstacle(x, y, yaw, objects, length_m, width_m, *, buffer_m=BUFFER_M):
    return next((
        obj
        for obj in objects
        if obb_overlap(x, y, yaw, length_m + 2 * buffer_m, width_m + 2 * buffer_m,
                       obj.x, obj.y, obj.yaw_rad, obj.length_m, obj.width_m)
    ), None)


def pose_clear(x, y, yaw, objects, length_m, width_m, *, buffer_m=BUFFER_M):
    return pose_obstacle(x, y, yaw, objects, length_m, width_m, buffer_m=buffer_m) is None


def first_obstacle(path, objects, length_m, width_m, *, reverse=False,
                   center_offset_m=0.0, buffer_m=BUFFER_M, start_m=0.0, end_m=None):
    """检查包括端点在内的扫掠矩形，返回首个阻挡物供控制与日志共用。"""
    if not objects:
        return None
    end = path.length_m if end_m is None else min(path.length_m, end_m)
    start = min(end, max(0.0, start_m))
    count = max(1, math.ceil((end - start) / STEP_M))
    for i in range(count + 1):
        x, y, heading = path.point_at(start + (end - start) * i / count)
        yaw = heading + math.pi if reverse else heading
        center_x, center_y = rear_position(x, y, yaw, -center_offset_m)
        obj = pose_obstacle(center_x, center_y, yaw, objects, length_m, width_m, buffer_m=buffer_m)
        if obj is not None:
            return obj
    return None


def path_clear(path, objects, length_m, width_m, **options):
    return first_obstacle(path, objects, length_m, width_m, **options) is None


def _minimum_radius(settings):
    wheel_angle = settings.max_steering * settings.wheel_angle_per_steer_rad
    # 留少量舵量给轨迹误差修正。
    return settings.wheelbase_m / math.tan(0.94 * wheel_angle)


def reverse_path(slot, pose, settings, obstacles, lead_m):
    """从真实车姿计算直退、圆弧和沿车位长轴直退三段。"""
    x, y, yaw = pose
    offset = settings.rear_axle_offset_m
    x, y = rear_position(x, y, yaw, offset)
    along, inward = _local(slot, x, y)
    ux, uy = math.cos(yaw), math.sin(yaw)
    forward = ux * slot.along[0] + uy * slot.along[1]
    side = ux * slot.inward[0] + uy * slot.inward[1]
    angle = math.atan2(-side, forward)
    if abs(angle) > math.radians(55.0):
        return None

    arc_x = along - lead_m * math.cos(angle)
    arc_y = inward + lead_m * math.sin(angle)
    radius = arc_x / (1.0 - math.sin(angle))
    tail = offset - (arc_y + radius * math.cos(angle))
    if radius < _minimum_radius(settings) or tail < 0.08:
        return None
    points = [(x, y), _world(slot, arc_x, arc_y)]
    sweep = math.pi / 2 - angle
    for ratio in _samples(radius * sweep):
        turn = angle + ratio * sweep
        points.append(_world(slot, radius * (1.0 - math.sin(turn)),
                             arc_y + radius * (math.cos(angle) - math.cos(turn))))
    points.append(_world(slot, 0.0, offset))
    path = PolylinePath(points, "垂直倒车轨迹")
    if path_clear(path, obstacles, settings.ego_length_m, settings.ego_width_m,
                  reverse=True, center_offset_m=offset,
                  buffer_m=TRACKING_BUFFER_M if offset else BUFFER_M):
        return path
    return None


def _staging_on_lane(lane, slot, settings, obstacles, min_station_m):
    radius_min = _minimum_radius(settings)
    swing_radius = max(4.8, radius_min + 0.9)
    lead = max(0.65, settings.stage_overshoot_m)
    offset = settings.rear_axle_offset_m
    tight_radii = (radius_min + 0.24, radius_min + 0.50, radius_min + 0.9)
    preferred = max(radius_min + 0.30, slot.lateral_m - 0.30)
    radii = ((preferred, preferred + 0.5 * offset, *tight_radii)
             if slot.lateral_m >= 4.8 else (*tight_radii, preferred))
    for degrees in (0, 20, 26, 32, 38, 44):
        angle = math.radians(degrees)
        for radius in radii:
            stage_x = radius * (1.0 - math.sin(angle)) + lead * math.cos(angle)
            join_x = stage_x - swing_radius * math.sin(angle)
            join_xy = _world(slot, join_x, -slot.lateral_m)
            join = lane.project(*join_xy)
            if join.station_m < max(0.5, min_station_m) or join.distance_m > 0.18:
                continue
            if abs(math.remainder(join.heading_rad - slot.along_heading_rad, math.tau)) > 0.12:
                continue
            join_on_lane = lane.point_at(join.station_m)[:2]
            correction = (join_on_lane[0] - join_xy[0], join_on_lane[1] - join_xy[1])
            points = [join_on_lane]
            for ratio in _samples(swing_radius * angle) if angle else ():
                turn = ratio * angle
                x, y = _world(slot, join_x + swing_radius * math.sin(turn),
                              -slot.lateral_m - swing_radius * (1.0 - math.cos(turn)))
                points.append((x + correction[0], y + correction[1]))
            sign = math.copysign(1.0, slot.along[0] * slot.inward[1] - slot.along[1] * slot.inward[0])
            heading = slot.along_heading_rad - sign * angle
            stage_xy = rear_position(*points[-1], heading, -offset)
            path = reverse_path(slot, (*stage_xy, heading), settings, obstacles, lead)
            if path is None:
                continue
            prefix = lane.slice_stations_raw(0.0, join.station_m)
            approach = PolylinePath([*prefix.points, *points[1:]], "泊车进场与对正")
            if path_clear(approach, obstacles, settings.ego_length_m, settings.ego_width_m,
                          center_offset_m=offset, start_m=join.station_m - 12.0):
                return Staging(approach, stage_xy, heading, path, lead)
    return None


def _merge_path(slot, rear_pose, distance, merge_x, radius):
    """在车位坐标系用三次曲线连接后轴位姿和通道，起终点切线连续。"""
    x, y, yaw = rear_pose
    start_x, start_y = _local(slot, x, y)
    length = merge_x - start_x
    ux, uy = math.cos(yaw), math.sin(yaw)
    forward = ux * slot.along[0] + uy * slot.along[1]
    if length < 1.0 or forward < 0.65:
        return None
    slope = (ux * slot.inward[0] + uy * slot.inward[1]) / forward
    shift = -distance - start_y
    a = length * slope - 2.0 * shift
    b = 3.0 * shift - 2.0 * length * slope
    points = []
    for t in (0.0, *_samples(length / forward)):
        dy = slope + (3.0 * a * t + 2.0 * b) * t / length
        ddy = (6.0 * a * t + 2.0 * b) / (length * length)
        if abs(ddy) * radius > (1.0 + dy * dy) ** 1.5:
            return None
        inward = start_y + ((a * t + b) * t + length * slope) * t
        points.append(_world(slot, start_x + length * t, inward))
    return PolylinePath(points, "车位前横移")


def plan_from_pose(slot, rear_pose, settings, obstacles):
    """从当前后轴出发，同时验算过渡段、前进摆正和整条倒车路线。"""
    if not pose_clear(slot.slot.x, slot.slot.y, slot.inward_heading_rad, obstacles,
                      settings.ego_length_m, settings.ego_width_m):
        return None
    radius = _minimum_radius(settings)
    base = slot.lateral_m
    # 狭窄通道先争取直退所需净距，再尝试靠近车位或绕开通道边缘。
    wide = max(radius + settings.rear_axle_offset_m,
               0.5 * (slot.depth_m + settings.ego_width_m) + 0.35)
    choices = (wide, base, base + 0.55, base + 0.85, base + 1.15, base + 1.45, base + 1.70,
               base - 0.45, base - 0.65, base - 0.85, base - 1.05, wide + 0.55)
    offset = settings.rear_axle_offset_m
    for distance in choices:
        if not settings.min_lateral_m <= distance <= settings.max_lateral_m:
            continue
        shifted = replace(slot, lateral_m=distance)
        for merge_x in (-8.0, -5.0, -2.0, 0.0, 2.0, 3.5):
            transition = _merge_path(slot, rear_pose, distance, merge_x, radius)
            if transition is None or not path_clear(
                transition, obstacles, settings.ego_length_m, settings.ego_width_m,
                center_offset_m=offset, buffer_m=TRACKING_BUFFER_M,
            ):
                continue
            # 仅在并线后的直段搜索起点，避免把摆车起点反投影到过渡曲线。
            lane = PolylinePath([transition.points[-1], _world(slot, distance + 5.0, -distance)],
                                "沿车位短边对正")
            staging = _staging_on_lane(lane, shifted, settings, obstacles, 0.0)
            if staging is not None:
                approach = PolylinePath([*transition.points, *staging.approach.points[1:]],
                                        "泊车进场与对正")
                return replace(staging, approach=approach)
            # 同一横向距离，延后并线也不能修复倒车段或对正段的碰撞。
            break
    return None


def plan_staging(lane, slot, settings, obstacles, min_station_m=0.0):
    """原车道足够平直时直接对正，否则保留前段路线并重建车位旁通道。"""
    tangent = lane.point_at(slot.lane_station_m)[2]
    if abs(math.remainder(tangent - slot.along_heading_rad, math.tau)) <= math.radians(1.0):
        staging = _staging_on_lane(lane, slot, settings, obstacles, min_station_m)
        if staging is not None:
            return staging
    join = max(min_station_m, slot.lane_station_m - 18.0, 0.0)
    staging = plan_from_pose(slot, lane.point_at(join), settings, obstacles)
    if staging is None or join < STEP_M:
        return staging
    prefix = lane.slice_stations_raw(0.0, join)
    approach = PolylinePath([*prefix.points, *staging.approach.points[1:]], "泊车进场与对正")
    return replace(staging, approach=approach)
