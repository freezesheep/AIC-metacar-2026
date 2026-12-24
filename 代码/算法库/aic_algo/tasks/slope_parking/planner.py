"""任务 24 的空位选择、停车点和车身扫掠。路径在水平面上建模。"""

import math
from bisect import bisect_right
from dataclasses import dataclass

from .geometry import PolylinePath, obb_overlap, point_in_obb
from .longitudinal import clamp

PARK_HEADING_TOL_RAD = math.radians(2.5)


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float

    @property
    def xy(self):
        return self.x, self.y


@dataclass(frozen=True)
class Box:
    id: int
    x: float
    y: float
    yaw: float
    length: float
    width: float
    z: float = 0.0

    @property
    def xy(self):
        return self.x, self.y

    def overlaps(self, other, margin=0.0):
        return obb_overlap(self.x, self.y, self.yaw, self.length, self.width,
                           other.x, other.y, other.yaw, other.length, other.width, margin)

    def contains(self, point, margin=0.0):
        return point_in_obb(*point, *self.xy, axes(self.yaw),
                            (self.length / 2, self.width / 2), margin)


@dataclass(frozen=True)
class Car:
    length: float
    width: float
    wheelbase: float
    wheel_angle: float
    rear_axle_offset: float = 0.0

    def __post_init__(self):
        if not all(math.isfinite(value) and value > 0.0
                   for value in (self.length, self.width, self.wheelbase, self.wheel_angle)):
            raise ValueError("主车长宽、轴距或最大转角无效")
        if self.wheelbase >= self.length or self.wheel_angle >= 1.0:
            raise ValueError("主车轴距或最大转角不合理")
        if not math.isfinite(self.rear_axle_offset) or not 0.0 <= self.rear_axle_offset < self.length / 2:
            raise ValueError("车身定位点到后轴的距离无效")

    def box(self, pose):
        return Box(0, pose.x, pose.y, pose.yaw, self.length, self.width)

    def rear_pose(self, pose):
        return Pose(*world(-self.rear_axle_offset, 0.0, pose.xy, pose.yaw), pose.yaw)

    def body_pose(self, axle):
        return Pose(*world(self.rear_axle_offset, 0.0, axle.xy, axle.yaw), axle.yaw)

    @property
    def curvature_limit(self):
        return math.tan(self.wheel_angle) / self.wheelbase


@dataclass(frozen=True)
class Lane:
    path: PolylinePath
    borders: tuple  # (线类型, 折线点)
    stop_lines: tuple
    gradient: tuple[float, float]
    grade_source: str = ""


@dataclass(frozen=True)
class TrackPoint:
    x: float
    y: float
    heading: float  # 行进方向
    curvature: float

    def pose(self, reverse: bool):
        return Pose(self.x, self.y, self.heading + math.pi if reverse else self.heading)


class Track:
    def __init__(self, points, uses_rear_axle=False, reverse_arcs=False):
        dense = []
        for point in points:
            if not dense or math.hypot(dense[-1].x - point.x, dense[-1].y - point.y) >= 1e-3:
                dense.append(point)
        self.points = tuple(dense)
        self.uses_rear_axle = uses_rear_axle
        self.reverse_arcs = reverse_arcs
        self.path = PolylinePath((point.x, point.y) for point in self.points)
        self.stations = [0.0]
        for a, b in zip(self.points, self.points[1:]):
            self.stations.append(self.stations[-1] + math.hypot(b.x - a.x, b.y - a.y))

    @classmethod
    def from_xy(cls, points):
        cleaned = []
        for point in points:
            if not cleaned or math.dist(cleaned[-1], point) >= 1e-3:
                cleaned.append(point)
        points = cleaned
        if len(points) < 2:
            raise ValueError("轨迹没有足够的独立采样点")
        headings = []
        for index in range(len(points)):
            a, b = points[max(index - 1, 0)], points[min(index + 1, len(points) - 1)]
            headings.append(math.atan2(b[1] - a[1], b[0] - a[0]))
        samples = []
        for index, (x, y) in enumerate(points):
            a, b = max(index - 1, 0), min(index + 1, len(points) - 1)
            delta = math.remainder(headings[b] - headings[a], math.tau)
            span = sum(math.dist(points[j], points[j + 1]) for j in range(a, b))
            samples.append(TrackPoint(x, y, headings[index], delta / span))
        return cls(samples)

    @property
    def length(self):
        return self.stations[-1]

    def at(self, station):
        station = clamp(station, 0.0, self.length)
        i = min(bisect_right(self.stations, station) - 1, len(self.points) - 2)
        a, b = self.points[i:i + 2]
        ratio = (station - self.stations[i]) / (self.stations[i + 1] - self.stations[i])
        return TrackPoint(a.x + ratio * (b.x - a.x), a.y + ratio * (b.y - a.y),
                          a.heading + ratio * math.remainder(b.heading - a.heading, math.tau),
                          a.curvature + ratio * (b.curvature - a.curvature))

    def ahead(self, station, distance):
        left = bisect_right(self.stations, station)
        right = bisect_right(self.stations, station + distance)
        return self.points[left:right]

    def tracking_pose(self, body, car):
        return car.rear_pose(body) if self.uses_rear_axle else body

    def body_pose(self, point, car, reverse):
        pose = point.pose(reverse)
        return car.body_pose(pose) if self.uses_rear_axle else pose


@dataclass(frozen=True)
class Plan:
    lane: Lane
    slot: Box
    approach: Track
    reverse_preview: Track
    borders: tuple
    stop_source: str
    stop_station: float
    line_station: float | None


def axes(yaw):
    x, y = math.cos(yaw), math.sin(yaw)
    return (x, y), (-y, x)


def local(point, origin, yaw):
    dx, dy = point[0] - origin[0], point[1] - origin[1]
    u, v = axes(yaw)
    return dx * u[0] + dy * u[1], dx * v[0] + dy * v[1]


def world(x, y, origin, yaw):
    u, v = axes(yaw)
    return origin[0] + x * u[0] + y * v[0], origin[1] + x * u[1] + y * v[1]


def fits(pose, car, slot, margin=0.0):
    return all(slot.contains(world(sx * car.length / 2, sy * car.width / 2, pose.xy, pose.yaw), -margin)
               for sx in (-1, 1) for sy in (-1, 1))


def parked_pose(pose, car, slot, margin=0.0):
    return (abs(math.remainder(pose.yaw - slot.yaw, math.pi)) <= PARK_HEADING_TOL_RAD
            and fits(pose, car, slot, margin))


def _segment_hits_box(a, b, box, margin):
    if (max(a[0], b[0]) < box.x - box.length or min(a[0], b[0]) > box.x + box.length
            or max(a[1], b[1]) < box.y - box.length or min(a[1], b[1]) > box.y + box.length):
        return False
    a, b = local(a, box.xy, box.yaw), local(b, box.xy, box.yaw)
    low, high = 0.0, 1.0
    for start, end, half in zip(a, b, (box.length / 2 + margin, box.width / 2 + margin)):
        delta = end - start
        if abs(delta) < 1e-9:
            if abs(start) > half:
                return False
        else:
            enter, leave = sorted(((-half - start) / delta, (half - start) / delta))
            low, high = max(low, enter), min(high, leave)
            if low > high:
                return False
    return True


def obstruction(pose, car, obstacles, borders, margin=0.0):
    body = car.box(pose)
    for obstacle in obstacles:
        if body.overlaps(obstacle, margin):
            return obstacle
    return next(((a, b) for a, b in borders if _segment_hits_box(a, b, body, margin)), None)


def clear(pose, car, obstacles, borders, margin=0.0):
    return obstruction(pose, car, obstacles, borders, margin) is None


def _protected_borders(lane, slots):
    protected = []
    mouths = []
    for slot in slots:
        station = lane.path.project(*slot.xy).station_m
        lane_center = lane.path.point_at(station)[:2]
        side = math.copysign(1.0, local(lane_center, slot.xy, slot.yaw)[1])
        mouths.append((slot, side * slot.width / 2))
    for kind, points in lane.borders:
        for a, b in zip(points, points[1:]):
            if kind not in ("MIDDLE_LINE", "SOLID_LINE", "SIDE_LINE"):
                continue
            if kind != "SIDE_LINE":
                protected.append((a, b))
                continue
            # 仅侧线中与已知车位口相邻的部分可穿越。实线与中线始终受保护。
            heading = math.atan2(b[1] - a[1], b[0] - a[0])
            nearby = []
            for slot, mouth_y in mouths:
                x0, y0 = local(a, slot.xy, slot.yaw)
                x1, y1 = local(b, slot.xy, slot.yaw)
                if (abs(math.remainder(heading - slot.yaw, math.pi)) <= math.radians(20.0)
                        and min(x0, x1) <= slot.length / 2 + 0.08 and max(x0, x1) >= -slot.length / 2 - 0.08
                        and min(y0, y1) <= mouth_y + 0.36 and max(y0, y1) >= mouth_y - 0.36):
                    nearby.append((slot, mouth_y))
            if not nearby:
                protected.append((a, b))
                continue
            n = max(1, math.ceil(math.dist(a, b) / 0.24))
            for i in range(n):
                p, q = (tuple(a[j] + (b[j] - a[j]) * k / n for j in range(2)) for k in (i, i + 1))
                mid = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
                if not any(_slot_mouth(mid, slot, mouth_y) for slot, mouth_y in nearby):
                    protected.append((p, q))
    return tuple(protected)


def _slot_mouth(point, slot, mouth_y):
    x, y = local(point, slot.xy, slot.yaw)
    return abs(x) <= slot.length / 2 + 0.08 and abs(y - mouth_y) <= 0.36


def _line_stations(path, lines, start):
    stations = []
    for line in lines:
        if len(line) == 1:
            projection = path.project(*line[0])
            if projection.distance_m <= 0.40:
                stations.append(projection.station_m)
        for a, b in zip(line, line[1:]):
            lx, ly = b[0] - a[0], b[1] - a[1]
            for p, q in zip(path.points, path.points[1:]):
                dx, dy = q[0] - p[0], q[1] - p[1]
                det = dx * ly - dy * lx
                if abs(det) < 1e-8:
                    continue
                ax, ay = a[0] - p[0], a[1] - p[1]
                along, across = (ax * ly - ay * lx) / det, (ax * dy - ay * dx) / det
                if 0.0 <= along <= 1.0 and 0.0 <= across <= 1.0:
                    stations.append(path.project(p[0] + along * dx, p[1] + along * dy).station_m)
    return sorted(s for s in stations if s > start)


def _smooth_approach(path, start, start_s, end_s, stage_offset=0.0):
    length = end_s - start_s
    if length < 1.0:
        raise ValueError("前进段太短")
    merge_m = min(7.5, max(2.5, length - 0.5))
    aligned_m = min(3.0, 0.30 * length)
    count = math.ceil(length / 0.15)
    points = []
    for i in range(count + 1):
        distance = length * i / count
        px, py, heading = path.point_at(start_s + distance)
        u = clamp(distance / merge_m, 0.0, 1.0)
        blend = u**3 * (10.0 - 15.0 * u + 6.0 * u * u)
        v = clamp(1.0 - (length - aligned_m - distance) / max(5.0, merge_m), 0.0, 1.0)
        lateral = stage_offset * v**3 * (10.0 - 15.0 * v + 6.0 * v * v)
        px, py = world(0.0, lateral, (px, py), heading)
        x, y = world(distance, 0.0, start.xy, start.yaw)
        points.append((x + blend * (px - x), y + blend * (py - y)))
    return Track.from_xy(points)


def _reverse_track(stage, slot, car, lead, tail, end_offset, end_back):
    stage = car.rear_pose(stage)
    origin, yaw = car.rear_pose(Pose(slot.x, slot.y, slot.yaw)).xy, slot.yaw
    lead_xy = world(-lead, 0.0, stage.xy, stage.yaw)
    x0, y0 = local(lead_xy, origin, yaw)
    x1, y1 = tail - end_back, end_offset
    run = x0 - x1
    if run <= 1.0:
        return None
    delta = math.remainder(stage.yaw - yaw, math.tau)
    if abs(delta) > math.radians(22):
        return None
    slope = -math.tan(delta) * run
    dy = y1 - y0
    # 两端一阶导数按车头对齐，二阶导数为零，直退和末段回正可连续接舵。
    c3, c4, c5 = 10 * dy - 6 * slope, -15 * dy + 8 * slope, 6 * dy - 3 * slope
    curve_count = math.ceil(run / 0.10)
    lead_count, tail_count = max(1, math.ceil(lead / 0.10)), math.ceil(tail / 0.10)
    reverse = stage.yaw + math.pi
    points = [TrackPoint(*world(-lead * i / lead_count, 0.0, stage.xy, stage.yaw), reverse, 0.0)
              for i in range(lead_count)]
    for i in range(curve_count + 1):
        u = i / curve_count
        y = y0 + slope * u + u**3 * (c3 + u * (c4 + u * c5))
        dyds = (slope + u*u * (3 * c3 + u * (4 * c4 + u * 5 * c5))) / run
        d2yds2 = u * (6 * c3 + u * (12 * c4 + u * 20 * c5)) / run**2
        curvature = -d2yds2 / (1.0 + dyds*dyds)**1.5
        if abs(curvature) > 0.90 * car.curvature_limit:
            return None
        points.append(TrackPoint(*world(x0 - run * u, y, origin, yaw),
                                 yaw + math.atan2(dyds, -1.0), curvature))
    for i in range(1, tail_count + 1):
        points.append(TrackPoint(*world(x1 - tail * i / tail_count, y1, origin, yaw), yaw + math.pi, 0.0))
    return Track(points, uses_rear_axle=True)


def _arc_track(stage, slot, car, lead, tail, offset, end_back):
    """任务 22 的两段等半径反向圆弧，末段直退对正。"""
    delta = math.remainder(slot.yaw - stage.yaw, math.tau)
    if abs(delta) > math.radians(16.0):
        return None
    stage = car.rear_pose(stage)
    heading = stage.yaw + math.pi
    end_heading = heading + delta
    begin = world(lead, 0.0, stage.xy, heading)
    finish_body = Pose(*world(-end_back, offset, slot.xy, slot.yaw), slot.yaw)
    finish = car.rear_pose(finish_body).xy
    arc_end = world(-tail, 0.0, finish, end_heading)
    along, lateral = local(arc_end, begin, heading + delta / 2)
    if along <= 1.0 or abs(lateral) < 0.08:
        return None
    ratio = lateral / along
    half_tan = ratio + math.copysign(math.hypot(ratio, math.sin(delta / 2)), ratio)
    theta = 2 * math.atan(half_tan / (1 + math.cos(delta / 2)))
    angle_a, angle_b = delta / 2 + theta, delta / 2 - theta
    curvature = 2 * math.sin(theta) / along
    if abs(curvature) > 0.94 * car.curvature_limit:
        return None
    lengths = (lead, angle_a / curvature, -angle_b / curvature, tail)
    if min(lengths) <= 0.0:
        return None
    lead_count, a_count, b_count, tail_count = (math.ceil(length / 0.09) for length in lengths)
    points = [TrackPoint(*world(lead * i / lead_count, 0.0, stage.xy, heading), heading, 0.0)
              for i in range(lead_count)]
    pivot = world(math.sin(angle_a) / curvature, (1 - math.cos(angle_a)) / curvature, begin, heading)
    for i in range(a_count):
        a = angle_a * i / a_count
        x, y = world(math.sin(a) / curvature, (1 - math.cos(a)) / curvature, begin, heading)
        points.append(TrackPoint(x, y, heading + a, curvature))
    for i in range(b_count):
        a = angle_b * i / b_count
        x, y = world(-math.sin(a) / curvature, -(1 - math.cos(a)) / curvature, pivot, heading + angle_a)
        points.append(TrackPoint(x, y, heading + angle_a + a, -curvature))
    for i in range(tail_count + 1):
        points.append(TrackPoint(*world(tail * i / tail_count, 0.0, arc_end, end_heading), end_heading, 0.0))
    return Track(points, uses_rear_axle=True, reverse_arcs=True)


def _curb_reverse_track(stage, slot, car, lead, tail, lateral, back, final_radius, middle_radius,
                        blend_angle, max_turn_rad):
    """从车位反算三段圆弧，在靠边沿的回正段降低曲率。"""
    stage_yaw = math.remainder(stage.yaw - slot.yaw, math.tau)
    if abs(stage_yaw) > math.radians(12):
        return None
    x, y = local(car.rear_pose(stage).xy, slot.xy, slot.yaw)
    end_x = -back - car.rear_axle_offset
    run = x - lead * math.cos(stage_yaw) - (end_x + tail)
    shift = y - lead * math.sin(stage_yaw) - lateral
    side = math.copysign(1.0, shift)
    stage_angle = side * stage_yaw

    # 扣掉末弧额外位移和起点航向项，按剩余的纵横位移求摆车侧半径和最大航向。
    delta_radius = final_radius - middle_radius
    dx = run - delta_radius * math.sin(blend_angle) - middle_radius * math.sin(stage_angle)
    dy = abs(shift) - delta_radius * (1 - math.cos(blend_angle)) - middle_radius * (1 - math.cos(stage_angle))
    beta = math.atan2(dy, dx)
    peak = 2 * beta - stage_angle
    if dx <= 0.0 or peak <= max(blend_angle, stage_angle) or peak > max_turn_rad:
        return None
    return_radius = math.hypot(dx, dy) / (2 * math.sin(beta - stage_angle)) - middle_radius
    if return_radius < 1 / (0.94 * car.curvature_limit):
        return None

    x, y, heading = end_x, lateral, 0.0
    points = [(x, y, heading, 0.0)]
    for distance, next_heading, radius in (
        (tail, 0.0, math.inf),
        (final_radius * blend_angle, blend_angle, final_radius),
        (middle_radius * (peak - blend_angle), peak, middle_radius),
        (return_radius * (peak - stage_angle), stage_angle, -return_radius),
        (lead, stage_angle, math.inf),
    ):
        count = max(1, math.ceil(distance / 0.075))
        for i in range(1, count + 1):
            fraction = i / count
            angle = heading + (next_heading - heading) * fraction
            if math.isinf(radius):
                px = x + distance * fraction * math.cos(heading)
                py = y + side * distance * fraction * math.sin(heading)
            else:
                px = x + radius * (math.sin(angle) - math.sin(heading))
                py = y + side * radius * (math.cos(heading) - math.cos(angle))
            points.append((px, py, side * angle, -side / radius))
        x, y = points[-1][:2]
        heading = next_heading
    return Track((TrackPoint(*world(x, y, slot.xy, slot.yaw), slot.yaw + heading + math.pi, curvature)
                  for x, y, heading, curvature in reversed(points)), uses_rear_axle=True, reverse_arcs=True)


def build_curb_reverse(stage, slot, car, obstacles, *, clearance_m, max_turn_rad):
    """窄车位靠道路边沿时，把收弧位置和终点净空一起检查。"""
    _, stage_lateral = local(stage.xy, slot.xy, slot.yaw)
    # 所有候选依然保留 _clear_track 的 3.5 cm 四角入位余量。
    lateral = (slot.width - car.width) / 2 - 0.036
    back = min(0.40, (slot.length - car.length) / 2 - 0.036)
    if lateral <= 0.0 or back <= 0.0:
        return None
    lateral = math.copysign(lateral, stage_lateral)
    radius = 1 / (0.94 * car.curvature_limit)
    # 优先让中间弧留出反打余量，同时给停车滑行留出比原方案更大的后沿余量。
    # 紧凑车位前车角与后轮扫掠接近，在原采样点之间加密复核净空。
    for rear_margin, middle_scale in ((0.055, 1.08), (0.070, 1.06), (0.085, 1.03)):
        inset = min(back, max(0.0, (slot.length - car.length) / 2 - rear_margin))
        for lead in (0.38, 0.16, 0.52):
            track = _curb_reverse_track(
                stage, slot, car, lead, 0.005, lateral, inset,
                1.35 * radius, middle_scale * radius, 0.16, max_turn_rad,
            )
            if not _clear_track(track, car, slot, obstacles, (), clearance_m):
                continue
            if all(clear(track.body_pose(track.at(i * 0.01), car, True), car, obstacles, (), clearance_m)
                   for i in range(math.ceil(track.length / 0.01))):
                return track
    end = Pose(*world(-back, lateral, slot.xy, slot.yaw), slot.yaw)
    if not clear(end, car, obstacles, (), clearance_m):
        return None
    for lead in (0.48, 0.30, 0.64):
        for final_scale in (1.50, 1.40, 1.60):
            for middle_scale in (1.003, 1.035):
                for angle in (0.16, 0.125, 0.19):
                    for tail in (0.02, 0.055):
                        track = _curb_reverse_track(
                            stage, slot, car, lead, tail, lateral, back,
                            final_scale * radius, middle_scale * radius, angle, max_turn_rad,
                        )
                        if track is not None and _clear_track(track, car, slot, obstacles, (), clearance_m):
                            return track
    return None


def build_reverse(stage, slot, car, obstacles, borders, *, clearance_m=0.065, end_lateral_m=math.inf):
    distance, side = local(stage.xy, slot.xy, slot.yaw)
    offset = math.copysign(clamp((slot.width - car.width) / 2 - 0.04, 0.0, 0.20), side)
    # 短车位末端多留 15 cm 给停车滑行和倒车跟踪滞后，避免实际停在车位后沿外。
    clearance = (slot.length - car.length) / 2
    margin = 0.15 if slot.length - car.length < 1.0 else 0.075
    end_back = min(0.55, clearance - margin)
    if end_back < 0.0:
        end_back = 0.0

    def feasible(track):
        if track is None:
            return False
        end = track.body_pose(track.points[-1], car, True)
        _, lateral = local(end.xy, slot.xy, slot.yaw)
        return abs(lateral) <= end_lateral_m + 1e-6 and _clear_track(track, car, slot, obstacles, borders, clearance_m)

    def search(first_lats, compact_lats, third_lats):
        for tail, back in ((0.70, 0.0), (0.34, end_back)):
            for arc_start in (8.9, 8.0, 7.2, 6.4, 5.9):
                lead = max(0.55, distance - arc_start)
                for lat in first_lats:
                    track = _reverse_track(stage, slot, car, lead, tail, lat, back)
                    if feasible(track):
                        return track
        # 紧凑车位优先试早切入、贴近车位中心的缓弧，给末段回正留出转角余量。
        for lead in (0.48, 0.56, 0.64):
            for tail in (0.12, 0.08):
                for lat in compact_lats:
                    track = _arc_track(stage, slot, car, lead, tail, lat, end_back)
                    if (track is not None
                            and max(abs(point.curvature) for point in track.points) <= 0.87 * car.curvature_limit
                            and feasible(track)):
                        return track
        # 先试车位中心和更长的末端直行，尽量把横向余量和回正距离留给控制器。
        leads = [max(0.48, distance - arc_start)
                 for arc_start in (5.55, 5.40, 5.70, 5.25, 5.85, 5.15, 5.95, 6.20, 6.60, 7.10)]
        if slot.width - car.width < 0.40:
            leads[:0] = (0.64, 0.70)
        for lead in leads:
            for tail in (0.32, 0.20, 0.12, 0.08):
                for lat in third_lats:
                    track = _arc_track(stage, slot, car, lead, tail, lat, end_back)
                    if feasible(track):
                        return track
        return None

    # 窄位给车道侧多留一点跟踪余量，倒车结束时残余航向误差会把车头留在车道侧。
    inset = -math.copysign(min(0.07, 0.25 * (slot.width - car.width)), side)
    track = None
    if 0.0 < slot.width - car.width < 0.40:
        track = search((inset,), (inset,), (inset,))
    if track is None:
        track = search((0.0,), (0.0,), (0.0,))
    if track is None and abs(offset) > 1e-9:
        track = search((offset,), (-0.35 * offset, 0.35 * offset),
                       (0.60 * offset, offset))
    if track is None and math.isfinite(end_lateral_m):
        # 窄平行车位可利用车位后端的纵向余量来提前回正，保持终点横向居中。
        back = max(0.0, min(0.28, clearance - 0.055))
        lateral = min(0.04, end_lateral_m)
        for arc_start in (6.05, 5.93, 6.18, 5.80, 6.32, 5.68, 6.50):
            lead = max(0.08, distance - arc_start)
            for tail in (0.08, 0.18, 0.30):
                for lat in (0.0, lateral, -lateral):
                    candidate = _arc_track(stage, slot, car, lead, tail, lat, back)
                    if feasible(candidate):
                        return candidate
    if track is not None:
        return track
    raise ValueError("停位姿态下没有足够转弯余量的无碰撞倒车路线")


def _clear_track(track, car, slot, obstacles, borders, clearance_m=0.065):
    return (track is not None and fits(track.body_pose(track.points[-1], car, True), car, slot, 0.035)
            and _collision_free(track, car, obstacles, borders, True, clearance_m))


def _collision_free(track, car, obstacles, borders, reverse, clearance_m=0.065):
    return all(clear(track.body_pose(point, car, reverse), car, obstacles, borders, clearance_m)
               for point in track.points)


def build_trim(start, slot, car, obstacles, borders, reverse=False, uphill=False):
    """从停稳位姿规划一段近端修正，检查全程扫掠及终点位置、航向。"""
    along, across = local(start.xy, slot.xy, slot.yaw)
    heading_error = math.remainder(slot.yaw - start.yaw, math.tau)
    if not (abs(along) < 1.55 and abs(across) < 0.44 and abs(heading_error) < math.radians(14)):
        return None
    axle = car.rear_pose(start)
    travel_heading = axle.yaw + (math.pi if reverse else 0.0)
    preferred = along if reverse else -along
    # 上坡修正优先直轮起步。直行段与曲线段一起做完整车身扫掠。
    best = None
    for lead in ((0.08, 0.05, 0.0) if uphill else (0.0,)):
        for length in (0.52, 0.56, 0.58, 0.61, 0.63, 0.66, 0.70, 0.77, 0.84, 0.98, 1.12, 1.26, 1.40, 1.54):
            if abs(length - preferred) > 0.60:
                continue
            arc_length = length - lead
            count = math.ceil(length / 0.06)
            stations = {length * i / count for i in range(count + 1)}
            stations.add(lead)
            for correction in (0.0, 0.010, -0.010):
                curvature = (heading_error + correction) / arc_length
                if abs(curvature) > 0.86 * car.curvature_limit:
                    continue
                points = []
                for s in sorted(stations):
                    turn_s = max(0.0, s - lead)
                    angle = turn_s * curvature
                    if s <= lead or abs(curvature) < 1e-6:
                        x, y = s, 0.0
                    else:
                        x, y = lead + math.sin(angle) / curvature, (1 - math.cos(angle)) / curvature
                    k = curvature if s > lead or lead == 0.0 else 0.0
                    points.append(TrackPoint(*world(x, y, axle.xy, travel_heading), travel_heading + angle, k))
                track = Track(points, uses_rear_axle=True)
                end = track.body_pose(points[-1], car, reverse)
                if (parked_pose(end, car, slot, 0.025)
                        and all(clear(track.body_pose(point, car, reverse), car, obstacles, borders, 0.045)
                                for point in points)):
                    end_along, end_across = local(end.xy, slot.xy, slot.yaw)
                    score = abs(end_along) + 2.5 * abs(end_across) + 5.0 * abs(correction) - 1.3 * lead
                    if best is None or score < best[0]:
                        best = score, track
    if best is not None:
        return best[1]
    # 单圆弧只能闭合航向。若停稳位姿带横向偏差，改用 S 形横向修正。
    return _lateral_trim(start, slot, car, obstacles, borders, reverse, uphill, along, across)


def _lateral_trim(start, slot, car, obstacles, borders, reverse, uphill, along, across):
    """用两段反向等半径圆弧闭合停稳位姿的横向与纵向偏差。"""
    axle = car.rear_pose(start)
    axle_x, axle_y = local(axle.xy, slot.xy, slot.yaw)
    direction = -1.0 if reverse else 1.0
    travel_base = math.pi if reverse else 0.0
    limit_along = max(0.0, slot.length / 2 - car.length / 2 - 0.10)
    limit_across = max(0.0, slot.width / 2 - car.width / 2 - 0.025)
    targets = [0.0]
    for magnitude in (0.10, 0.20, 0.30, 0.45, 0.52, 0.60):
        target = direction * magnitude
        if abs(target) <= limit_along:
            targets.append(target)
    across_targets = [0.0]
    if abs(across) > 1e-6 and limit_across > 0.0:
        sign = 1.0 if across > 0 else -1.0
        edge = sign * min(abs(across), limit_across)
        steps = int(min(abs(across), limit_across) / 0.02)
        across_targets.extend(sign * 0.02 * i for i in range(1, steps + 1))
        if abs(edge) > 1e-9 and all(abs(edge - target) > 1e-9 for target in across_targets):
            across_targets.append(edge)
    leads = (0.0, 0.06, 0.10) if uphill else (0.0,)
    tails = (0.30, 0.24, 0.20, 0.16, 0.12, 0.08, 0.0)
    best = None
    for target_along in targets:
        if direction * (target_along - along) <= 0.08:
            continue
        target_x = target_along - car.rear_axle_offset
        run_total = direction * (target_x - axle_x)
        for target_across in across_targets:
            lateral = direction * (target_across - axle_y)
            for lead in leads:
                for tail in tails:
                    run = run_total - lead - tail
                    if run <= 0.10:
                        continue
                    track = _double_arc_trim_track(slot, car, axle_x, axle_y, direction,
                                                   travel_base, lead, run, lateral, tail)
                    if track is None:
                        continue
                    end = track.body_pose(track.points[-1], car, reverse)
                    if (not parked_pose(end, car, slot, 0.025)
                            or not all(clear(track.body_pose(point, car, reverse), car, obstacles,
                                             borders, 0.045) for point in track.points)):
                        continue
                    end_along, end_across = local(end.xy, slot.xy, slot.yaw)
                    score = (0 if tail >= 0.16 else 1,
                             abs(end_along) + 5.0 * abs(end_across) - 0.5 * lead,
                             -tail)
                    if best is None or score < best[0]:
                        best = score, track
    return None if best is None else best[1]


def _double_arc_trim_track(slot, car, axle_x, axle_y, direction, travel_base, lead, run, lateral, tail):
    """车位行进坐标系里由两段等半径反向圆弧加末端直行组成的修正。"""
    if run <= 0.0:
        return None
    heading_base = math.remainder(slot.yaw + travel_base, math.tau)

    def add(total_distance, offset, heading, curvature):
        x = axle_x + direction * total_distance
        y = axle_y + direction * offset
        points.append(TrackPoint(*world(x, y, slot.xy, slot.yaw),
                                 math.remainder(heading_base + heading, math.tau), curvature))

    points = []
    if lead > 0.0:
        count = max(1, math.ceil(lead / 0.06))
        for index in range(count):
            add(lead * index / count, 0.0, 0.0, 0.0)
    if abs(lateral) < 1e-6:
        if lead + run + tail < 0.5:
            return None
        count = max(8, math.ceil((run + tail) / 0.06))
        for index in range(count + 1):
            add(lead + (run + tail) * index / count, 0.0, 0.0, 0.0)
        return Track(points, uses_rear_axle=True)
    turn = 2.0 * math.atan2(lateral, run)
    curvature = 2.0 * math.sin(abs(turn)) / run
    if curvature > 0.95 * car.curvature_limit:
        return None
    radius = 1.0 / curvature
    first_curvature = math.copysign(curvature, turn)
    second_curvature = -first_curvature
    arc_length = radius * abs(turn)
    if lead + 2.0 * arc_length + tail < 0.5:
        return None
    first_count = max(4, math.ceil(arc_length / 0.05))
    for index in range(first_count + 1):
        distance = arc_length * index / first_count
        heading = first_curvature * distance
        add(lead + math.sin(heading) / first_curvature,
            (1.0 - math.cos(heading)) / first_curvature, heading, first_curvature)
    end_x = math.sin(turn) / first_curvature
    end_y = (1.0 - math.cos(turn)) / first_curvature
    second_count = max(4, math.ceil(arc_length / 0.05))
    for index in range(1, second_count + 1):
        distance = arc_length * index / second_count
        local_x = math.sin(second_curvature * distance) / second_curvature
        local_y = (1.0 - math.cos(second_curvature * distance)) / second_curvature
        add(lead + end_x + math.cos(turn) * local_x - math.sin(turn) * local_y,
            end_y + math.sin(turn) * local_x + math.cos(turn) * local_y,
            turn + second_curvature * distance, second_curvature)
    if tail > 0.0:
        count = max(1, math.ceil(tail / 0.06))
        for index in range(1, count + 1):
            add(lead + run + tail * index / count, lateral, 0.0, 0.0)
    return Track(points, uses_rear_axle=True)


def make_plan(start, car, lanes, slots, obstacles, end=None):
    if not slots:
        raise ValueError("平台没有提供可用的车位几何")
    candidates = []
    for lane in lanes:
        path = lane.path
        origin = path.project(*start.xy)
        if origin.distance_m > 1.6 or abs(math.remainder(start.yaw - origin.heading_rad, math.tau)) > 0.6:
            continue
        lines = _line_stations(path, lane.stop_lines, origin.station_m)
        line_station = lines[0] if lines else None
        borders = _protected_borders(lane, slots)
        for observed in slots:
            point = path.project(*observed.xy)
            heading_error = math.remainder(observed.yaw - point.heading_rad, math.pi)
            if not 1.25 < abs(point.lateral_m) < 6.0 or abs(heading_error) > math.radians(12):
                continue
            slot = Box(observed.id, observed.x, observed.y, point.heading_rad + heading_error,
                       observed.length, observed.width, observed.z)
            if not fits(Pose(slot.x, slot.y, slot.yaw), car, slot, 0.06):
                continue
            if any(slot.overlaps(obstacle, -0.08) for obstacle in obstacles):
                continue
            score = 2.0 * origin.distance_m + (abs(point.station_m - origin.station_m) * 0.05
                                                if end is None else math.dist(slot.xy, end))
            candidates.append((score, lane, origin, point, slot, borders, line_station))
    for _, lane, origin, point, slot, borders, line_station in sorted(candidates, key=lambda item: item[0]):
        path = lane.path
        if line_station is None:
            if slot.length - car.length < 1.0:
                distances = (7.0, 7.8, 8.8, 9.6, 10.4, 11.4, 12.4, 13.5)
            else:
                distances = (9.6, 10.4, 8.8, 11.4, 12.4, 13.5)
            stops = (point.station_m + distance for distance in distances)
        else:
            stops = (line_station - car.length / 2 - 0.25,)
        for stop_s in stops:
            if not origin.station_m + 1.0 < stop_s < path.length_m - 0.05:
                continue
            stage_x, stage_y, heading = path.point_at(stop_s)
            side = math.copysign(1.0, point.lateral_m)
            shifts = (0.0, 0.20, 0.36, 0.50, 0.72, 0.92, 1.08)
            if car.rear_axle_offset > 0.0 and slot.length - car.length < 1.0:
                # 窄位先给倒车打舵时的车头外摆留余量，前进扫掠仍须通过标线检查。
                shifts = (0.78, 0.92, 1.08, 0.62, 0.50, 0.36, 0.20, 0.0)
            for gap in shifts:
                shift = side * gap
                stage = Pose(*world(0.0, shift, (stage_x, stage_y), heading), heading)
                try:
                    reverse = build_reverse(stage, slot, car, obstacles, borders)
                    approach = _smooth_approach(path, start, origin.station_m, stop_s, shift)
                except ValueError:
                    continue
                if any(abs(p.curvature) > car.curvature_limit or not clear(p.pose(False), car, obstacles, borders, 0.03)
                       for p in approach.points):
                    continue
                source = "车道及车位几何" if line_station is None else "道路停止线"
                return Plan(lane, slot, approach, reverse, borders, source, stop_s, line_station)
    raise ValueError("找不到可从当前车道安全驶入的空车位或停位点")
