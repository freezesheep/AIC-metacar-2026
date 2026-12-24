"""平行泊车的后轴路径搜索和带转向滞后的短程试走。"""

import math
from dataclasses import dataclass

from ..slope_parking import planner as geo


@dataclass(frozen=True)
class Candidate:
    track: geo.Track
    cost: float
    pull_up: bool = False


def pull_up_clear(pose, slot, car, obstacles, clearance):
    """沿当前车头方向前移至车位纵向中心。直线扫掠恰好是加长的车身矩形。"""
    along, _ = geo.local(pose.xy, slot.xy, slot.yaw)
    cosine = math.cos(pose.yaw - slot.yaw)
    if along >= 0 or cosine < 0.98:
        return False
    run = -along / cosine
    end = geo.Pose(*geo.world(run, 0., pose.xy, pose.yaw), pose.yaw)
    swept = geo.Box(0, *geo.world(run / 2, 0., pose.xy, pose.yaw),
                    pose.yaw, car.length + run, car.width)
    return (geo.fits(end, car, slot, 0.02)
            and not any(swept.overlaps(other, clearance) for other in obstacles))


def pull_up_steering(pose, slot, car, obstacles, clearance, max_steering):
    """从实停后轴位姿计算短弧回正，随后直行。返回 None 表示两条路线均不可用。"""
    straight = 0.0 if pull_up_clear(pose, slot, car, obstacles, clearance) else None
    angle = math.remainder(pose.yaw - slot.yaw, math.tau)
    if abs(angle) < 1e-6 or (straight is not None and abs(angle) < math.radians(0.4)):
        return straight
    axle = car.rear_pose(pose)
    along, _ = geo.local(axle.xy, slot.xy, slot.yaw)
    available = -car.rear_axle_offset - along
    if available <= 0.0 or math.cos(angle) < 0.98:
        return straight

    # 后轴沿圆弧从当前航向转至车位长轴，纵向推进量为 -sin(angle) / curvature。
    # 尽量留出最后一段直行，转角较大时延长回正段。
    ratio = car.wheel_angle / max_steering
    limit = math.tan(min(0.52, max_steering) * ratio) / car.wheelbase
    advance = max(0.70 * available, abs(math.sin(angle)) / limit)
    if advance >= available:
        return straight
    curvature = -math.sin(angle) / advance
    count = math.ceil(abs(angle / curvature) / 0.01)
    clear = _clearance_check(car, obstacles, clearance)
    for i in range(count + 1):
        turn = -angle * i / count
        dx, dy = math.sin(turn) / curvature, (1.0 - math.cos(turn)) / curvature
        body = car.body_pose(geo.Pose(*geo.world(dx, dy, axle.xy, axle.yaw), axle.yaw + turn))
        if not clear(body, clearance):
            return straight
    if not pull_up_clear(body, slot, car, obstacles, clearance):
        return straight
    return -math.atan(car.wheelbase * curvature) / ratio


def steering_request(track, station, lateral, yaw, speed, goal_yaw, car, settings, compact):
    """试走和实际倒车使用相同的曲率前馈、横偏反馈及末段回正。"""
    tangent = track.at(station)
    preview = track.at(station + min(0.24, 0.035 + 0.40 * speed))
    error = math.remainder(tangent.heading - yaw - math.pi, math.tau)
    heading_gain = 3.8 if compact else settings.path_heading_gain
    lateral_gain = 3.0 if compact else 1.45
    wheel = (math.atan(settings.wheelbase_m * preview.curvature)
             + heading_gain * error
             - math.atan2(lateral_gain * lateral, 0.80 + 0.25 * speed))
    remaining = track.length - station
    if remaining < 0.85:
        # 预瞄点落到直线后，仍按实际剩余航向差回正。
        yaw_left = math.remainder(goal_yaw - yaw, math.tau)
        run = max(0.05, remaining - settings.maneuver_margin_m)
        finish = math.atan2(settings.wheelbase_m * yaw_left, run)
        wheel += geo.clamp((0.85 - remaining) / 0.30, 0.0, 1.0) * (finish - wheel)
    return geo.clamp(wheel * settings.max_steering / car.wheel_angle,
                     -settings.max_steering, settings.max_steering)


def _trial(track, stage, slot, car, clear, settings, lag, compact, pull_up_obstacles=None):
    """用后轴自行车模型估算执行偏差。步长约 3～5 cm，不依赖平台时钟。"""
    x, y = car.rear_pose(stage).xy
    yaw = stage.yaw
    station = command = applied = 0.0
    dt = 0.09
    slew = settings.steering_slew_per_s * dt
    response = -math.expm1(-dt / lag)
    stop = track.length - settings.maneuver_margin_m
    if stop <= 0 or settings.maneuver_decel_mps2 <= 0:
        return math.inf
    while station < stop - 1e-6:
        point = track.at(station)
        dx, dy = x - point.x, y - point.y
        lateral = dy * math.cos(point.heading) - dx * math.sin(point.heading)
        speed = min(0.48, settings.park_speed_mps, math.sqrt(0.036 / max(0.01, abs(point.curvature))),
                    math.sqrt(2 * settings.maneuver_decel_mps2 * (track.length - station)))
        request = steering_request(track, station, lateral, yaw, speed, slot.yaw, car, settings, compact)
        command += geo.clamp(request - command, -slew, slew)
        applied += response * (command - applied)
        distance = min(speed * dt, stop - station)
        delta = distance * math.tan(applied * car.wheel_angle / settings.max_steering) / car.wheelbase
        x -= distance * math.cos(yaw + delta / 2)
        y -= distance * math.sin(yaw + delta / 2)
        yaw += delta
        station += distance
        body = car.body_pose(geo.Pose(x, y, yaw))
        if not clear(body, 0.025):
            return math.inf

    # 收油后按踏板延迟和剩余制动距离外推，比较最不利的车角余量。
    speed = min(speed, math.sqrt(2 * settings.maneuver_decel_mps2 * settings.maneuver_margin_m))
    coast = speed * 0.10 + speed**2 / (2 * settings.maneuver_decel_mps2)
    delta = coast * math.tan(applied * car.wheel_angle / settings.max_steering) / car.wheelbase
    end = car.body_pose(geo.Pose(x - coast * math.cos(yaw + delta / 2),
                                y - coast * math.sin(yaw + delta / 2), yaw + delta))
    if not clear(end, 0.025):
        return math.inf
    if pull_up_obstacles is not None and not pull_up_clear(end, slot, car, pull_up_obstacles, 0.025):
        return math.inf
    along, across = geo.local(end.xy, slot.xy, slot.yaw)
    angle = abs(math.remainder(end.yaw - slot.yaw, math.tau))
    correction = 0.0 if geo.fits(end, car, slot, 0.02) else 1.0
    return correction + abs(along) + 2 * abs(across) + car.length * angle / 2


def _clearance_check(car, obstacles, clearance):
    # 先用外接圆排除远处路沿，近处仍逐一做原有车身矩形检测。
    radius = math.hypot(car.length, car.width) / 2 + 2 * clearance
    bounds = [(obj, (radius + math.hypot(obj.length, obj.width) / 2)**2) for obj in obstacles]

    def clear(pose, margin):
        box = car.box(pose)
        for other, limit in bounds:
            dx, dy = pose.x - other.x, pose.y - other.y
            if dx * dx + dy * dy <= limit and box.overlaps(other, margin):
                return False
        return True

    return clear


def _dense_clear(track, car, clear, clearance):
    return all(clear(track.body_pose(track.at(i * 0.01), car, True), clearance)
               for i in range(math.ceil(track.length / 0.01)))


def fallback_clear(track, stage, slot, car, obstacles, settings, clearance, compact):
    """备用几何轨迹也要通过相同的扫掠与转向延迟检查。"""
    clear = _clearance_check(car, obstacles, clearance)
    return (_dense_clear(track, car, clear, clearance)
            and all(math.isfinite(_trial(track, stage, slot, car, clear, settings, lag, compact))
                    for lag in (0.12, 0.32)))


def best_reverse(stage, slot, car, planning_car, obstacles, settings, clearance):
    """先比较居中和让出路沿的终点，再用两种舵机响应筛选可跟踪轨迹。"""
    max_lat = (slot.width - car.width) / 2 - 0.036
    max_back = (slot.length - car.length) / 2 - 0.036
    if min(max_lat, max_back) < 0:
        return None
    # 横向让量、后移量、中段及末段半径倍数。先试居中，窄位再逐步释放空间。
    targets = ((0.0, 0.0, 1.12, 1.35), (0.0, 0.12, 1.01, 1.01),
               (0.0, 0.18, 1.04, 1.04), (0.06, 0.10, 1.08, 1.35),
               (0.105, 0.15, 1.08, 1.35), (0.115, 0.12, 1.08, 1.35),
               (0.11, 0.18, 1.06, 1.35), (0.124, 0.29, 1.08, 1.35),
               (0.124, 0.275, 1.06, 1.35), (0.124, 0.26, 1.03, 1.35))
    direct = ((min(lat, max_lat), min(back, max_back), mid, finish)
              for lat, back, mid, finish in targets)
    result = _search(direct, stage, slot, car, planning_car, obstacles, settings, clearance)
    if result is not None:
        return result

    # 前车贴近车位时，倒车换向点可比最终驻车点靠后。后轴仍留在车位内，
    # 车尾由实际障碍物约束。只考虑一次短距离直行能收回的让量。
    limit = min(slot.length / 2 - car.rear_axle_offset - clearance,
                max_back + 0.5 * min(settings.creep_speed_mps, 0.16) * settings.pull_up_timeout_s)
    staged = ((0., max_back + extra, mid, finish)
              for extra in (0.15, 0.30, 0.40, 0.45, 0.60, 0.75) if max_back + extra <= limit
              for mid, finish in ((1.03, 1.03), (1.06, 1.25)))
    return _search(staged, stage, slot, car, planning_car, obstacles, settings, clearance, pull_up=True)


def _search(targets, stage, slot, car, planning_car, obstacles, settings, clearance, *, pull_up=False):
    _, side = geo.local(stage.xy, slot.xy, slot.yaw)
    radius = 1 / (0.94 * planning_car.curvature_limit)
    clear = _clearance_check(car, obstacles, clearance)
    feasible = []
    for lateral, back, scale, finish_scale in targets:
        lateral = math.copysign(lateral, side)
        if pull_up:
            end = geo.Pose(*geo.world(-back, lateral, slot.xy, slot.yaw), slot.yaw)
            if not pull_up_clear(end, slot, car, obstacles, clearance):
                continue
        for lead in (0.38, 0.16):
            track = geo._curb_reverse_track(
                stage, slot, planning_car, lead, 0.005, lateral, back,
                finish_scale * radius, scale * radius, 0.16, math.radians(settings.max_turn_deg),
            )
            if track is None:
                continue
            # 先检查最容易擦到路沿和邻车的回正段，入选路线再按 1 cm 加密。
            if not all(clear(track.body_pose(pt, car, True), clearance) for pt in reversed(track.points)):
                continue
            peak = max(abs(math.remainder(pt.heading - slot.yaw - math.pi, math.tau))
                       for pt in track.points)
            cost = back + 2 * abs(lateral) + 0.15 * peak
            # 同样能入位时优先让车角多留一档余量，再比较换向距离。
            if pull_up and not all(clear(track.body_pose(pt, car, True), 2 * clearance)
                                   for pt in track.points):
                cost += 0.5
            feasible.append(Candidate(track, cost, pull_up))

    ranked = []
    for candidate in sorted(feasible, key=lambda c: c.cost):
        cost = candidate.cost + max(
            _trial(candidate.track, stage, slot, car, clear, settings, lag, True,
                   obstacles if pull_up else None) for lag in (0.12, 0.32))
        if math.isfinite(cost):
            if pull_up:
                # 换向方案已按净空和补行距离排序，首条通过两种延迟及加密检查即可。
                if _dense_clear(candidate.track, car, clear, clearance):
                    return Candidate(candidate.track, cost, True)
                continue
            ranked.append(Candidate(candidate.track, cost, pull_up))
    for candidate in sorted(ranked, key=lambda c: c.cost):
        track = candidate.track
        if _dense_clear(track, car, clear, clearance):
            return candidate
    return None
