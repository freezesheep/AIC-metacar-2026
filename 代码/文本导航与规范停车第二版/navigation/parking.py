"""从本轮公开车位与障碍物构造正向入库路线。绝对坐标、车长和朝向都取自当前场景。"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import shapely
from metacar import RegionType

import config
from control.safety import bay_occupied, body, obstacles
from control.steering import local_pose
from navigation.campus import Campus
from navigation.map_builder import SLOT, valid_xy
from navigation.open_campus import OPENING_LEAD_M, OpenCampus, is_residential_layout
from navigation.passage import bend_detour, passage_path
from navigation.planner import (
    Path,
    _integrate,
    check_body,
    free_domain,
    parallel_segments,
    sample_segments,
    tangent_segments,
)

NORMAL = RegionType.NORMAL_PARKING.value


@dataclass(frozen=True)
class Bay:
    id: str
    x: float
    y: float
    heading: float
    length: float
    width: float
    shape: shapely.Polygon

    def errors(self, pose):
        dx, dy = pose[0] - self.x, pose[1] - self.y
        c, s = math.cos(self.heading), math.sin(self.heading)
        return dx * c + dy * s, dy * c - dx * s, math.remainder(pose[2] - self.heading, math.tau)

    def contains_car(self, site, pose):
        _, _, yaw = self.errors(pose)
        return abs(yaw) <= math.radians(config.PARK_YAW_DEG) and self.shape.covers(
            body(site, pose).buffer(config.PARK_INSIDE_MARGIN_M)
        )

    def record(self, site):
        return {
            "id": self.id,
            "center_m": site.frame.world(self.x, self.y),
            "length_m": self.length,
            "width_m": self.width,
            "entry_ori_z_deg": -math.degrees(self.heading + site.frame.angle) % 360,
        }


def _markers(ext, msg):
    for obj in msg.obstacles:
        if obj.type.value == SLOT:
            yield obj.model_dump(mode="json")
    # 普通停车区仅在尺寸明确为一个车位时使用，不把一整个停车场当作一个空位。
    for r in ext["regions"]:
        if r["type"] != NORMAL or not _valid_marker(r):
            continue
        width, length = sorted((float(r["length"]), float(r["width"])))
        if length <= 7.5 and width <= 3.5:
            yield r


def _valid_marker(item):
    return (
        valid_xy(item)
        and all(
            isinstance(item.get(k), (float, int)) and math.isfinite(item[k])
            for k in ("ori_z", "width", "length")
        )
        and min(item["width"], item["length"]) > 0
    )


def _fits(item, car):
    width, length = sorted((item["width"], item["length"]))
    return length >= car.length + 0.25 and width >= car.width + 0.16


def _bay(site, item):
    x, y = site.frame.local(item["pos_x"], item["pos_y"])
    width, length = sorted((item["width"], item["length"]))
    h = -math.radians(item["ori_z"]) - site.frame.angle
    if item["width"] > item["length"]:
        h += math.pi / 2
    return Bay(str(item["id"]), x, y, h, length, width, site.frame.rectangle(item))


def _paths(pose, bay, opening):
    goal = bay.x, bay.y, bay.heading
    long, cross, angle = bay.errors(pose)
    if abs(angle) < 1e-5 and abs(cross) < 1e-4 and long < -config.PARK_WAIT_M:
        yield ((-long, 0),)
        return
    choices = []
    # 开场先直行越过任务牌支柱所在的侧向位置，再向车位侧转弯。
    for lead in (OPENING_LEAD_M, 8.5, 10.5) if opening else (0, 2.5, 5.0):
        for tail in (10, 12, 8.5, 14):
            for first, last in ((1, -1), (-1, 1), (1, 1), (-1, -1)):
                parts = tangent_segments(pose, goal, lead, tail, first, last)
                if parts:
                    length = sum(p[0] for p in parts)
                    cost = length + 0.4 * (parts[1][0] + parts[3][0]) + max(0, 10 - tail)
                    choices.append((cost, parts))
    for _, parts in sorted(choices):
        yield parts


def _approaches(site, pose, bay, objects):
    """先尝试原驶入轨迹。全部受阻时，在长直段内绕行，末段保留整库复核距离。"""
    opening = math.hypot(*pose[:2]) < 1
    originals = list(_paths(pose, bay, opening))
    yield from originals
    if not objects or not originals:
        return
    # 只修补代价最低的基准曲线，限制每个候选车位的二次搜索开销。
    parts = originals[0]
    start = pose
    for i, (length, k) in enumerate(parts):
        end = _integrate(*start, length, k)
        tail = config.PARK_REVIEW_M if i == len(parts) - 1 else site.length / 2
        if not k and length > tail + 2 * config.TURN_RADIUS_M:
            for alternative in parallel_segments(site, start, end, objects, tail):
                if not any(abs(curve * distance) > 1e-6 for distance, curve in alternative):
                    continue
                if opening and i == 0 and alternative[1][0] < OPENING_LEAD_M:
                    continue
                yield parts[:i] + alternative + parts[i + 1 :]
        start = end


@dataclass
class ParkingCourse:
    site: Campus | OpenCampus
    bay: Bay
    domain: shapely.Geometry
    overlap: float
    reserved: list
    regions: list
    layout: str = "residential"
    selection: dict | None = None

    def observed(self, msg):
        # 车位 ID 可能全部是 -1。以位置、长宽和轴线匹配，不能只按 ID 匹配。
        # 绑定过实时车位的园区任务必须持续收到该车位，不能用静态区域掩盖丢失。
        require_live = self.selection and self.selection["has_live_slot"]
        for item in _markers({"regions": [] if require_live else self.regions}, msg):
            if _valid_marker(item) and _fits(item, msg.main_vehicle):
                other = _bay(self.site, item)
                if self.bay.shape.hausdorff_distance(other.shape) <= config.SLOT_MATCH_M:
                    return True
        return False


def _site_and_domain(ext, start, item, markers):
    # 借最近楼栋建立局部坐标系。非目标车位、禁停区和功能区始终保留。
    nearest = min(
        ext["buildings"],
        key=lambda b: math.hypot(b["pos_x"] - item["pos_x"], b["pos_y"] - item["pos_y"]),
    )
    restricted = [r for r in ext["regions"] if r["type"] != NORMAL]
    site = Campus(
        dict(ext, regions=restricted),
        [dict(start, obstacles=[])],
        nearest["id"],
        yaw_tolerance_deg=config.NAV_START_YAW_DEG,
    )
    bay = _bay(site, item)
    reserved = [
        site.frame.rectangle(m)
        for m in markers
        if math.hypot(item["pos_x"] - m["pos_x"], item["pos_y"] - m["pos_y"]) > 0.15
    ]
    domain = site.geometry
    # 楼体粗框在实采中可能跨进车位尾端。只允许在这个明确的单车位内侧，
    # 以摄像头确认的地面补全可用空间，不能抹掉其他楼、禁停区或障碍物。
    face = site.target.face
    overlap = max(0.0, bay.shape.bounds[3] - face)
    pad = config.BODY_MARGIN_M + 0.2
    pocket = bay.shape.buffer(pad, join_style="mitre")
    if pocket.intersects(site.target.shape):
        if (
            bay.y >= face
            or abs(math.sin(bay.heading)) < 0.98
            or pocket.bounds[3] > face + config.SIGN_DEPTH_M - 0.25
        ):
            raise ValueError("车位与楼体重叠过深")
        keep = [b.shape for b in site.blocks if b is not site.target]
        keep.extend(shape for _, shape in site.outer)
        domain = domain.union(pocket.difference(shapely.union_all(keep)))
    elif not domain.covers(bay.shape):
        raise ValueError("车位不在当前可核实的通道内")
    return site, bay, domain, overlap, reserved


def parking_layout(ext, start, task=None):
    if task is not None and task.target_type == "assigned_slot":
        return "open"
    return "residential" if is_residential_layout(ext, start) else "open"


def _parking_bend(site, pose, target, objects, free, reserved, previous, prior, lead):
    """只复用同一局部系、同一车位、同一驶入方向的弯道，禁用旧路线的库前后缀。"""
    if (not objects or previous is None or prior is None or len(prior) < 3 or
            lead > 0. or math.hypot(*pose[:2]) < OPENING_LEAD_M):
        return None
    goal = (target.x, target.y, target.heading)
    if (prior[-1, 3] - prior[0, 3] <= config.PARK_REVIEW_M or
            math.dist(pose[:2], goal[:2]) <= config.PARK_REVIEW_M):
        return None
    if (previous.site.frame != site.frame or
            previous.layout != ("open" if isinstance(site, OpenCampus) else "residential")):
        return None
    old = previous.bay
    # 车位 ID 可重复或为 -1，必须同时验证物理轮廓和跟踪器所持路线的终点。
    if (math.dist((old.x, old.y), goal[:2]) > config.SLOT_MATCH_M or
            old.shape.hausdorff_distance(target.shape) > config.SLOT_MATCH_M or
            abs(math.remainder(old.heading - target.heading, math.tau)) > 1e-5 or
            math.dist(prior[-1, :2], (old.x, old.y)) > .01 or
            abs(math.remainder(prior[-1, 2] - old.heading, math.tau)) > 1e-5):
        return None
    return bend_detour(site, pose, goal, objects, free, prior, parking=True, reserved=reserved)


def _residential_path(site, pose, bay, objects, free, reserved, *, previous=None, prior=None):
    lead = max(0.0, OPENING_LEAD_M - pose[1]) if abs(pose[0]) < 1 else 0.0
    bend = _parking_bend(site, pose, bay, objects, free, reserved, previous, prior, lead)
    if bend is not None:
        return bend
    prefer_passage = len(objects) > 1 or (len(objects) == 1 and objects[0].area > 1.5)
    for guided in (prefer_passage, not prefer_passage):
        if guided:
            path = passage_path(
                site, pose, (bay.x, bay.y, bay.heading), objects, free,
                lead=lead, tail=config.PARK_REVIEW_M, reserved=reserved,
            )
            if path is not None:
                return path
            continue
        for parts in _approaches(site, pose, bay, objects):
            if reserved and len(parts) > 1 and parts[-1][0] < config.PARK_REVIEW_M:
                continue
            points = sample_segments(pose, parts)
            if math.dist(points[-1, :2], (bay.x, bay.y)) > 0.01:
                continue
            try:
                clearance = check_body(points, site, free, measure_domain=True, reserved=reserved)
            except ValueError:
                continue
            return Path(points, clearance, 0)
    return None


def plan_parking(
    ext, start, msg, *, world_obstacles=(), task=None, previous=None, diagnostics=None, prior=None
):
    """选位和整条进库轨迹同时检查平台物体和视觉障碍，视觉地图使用世界坐标。"""
    world_obstacles = tuple(world_obstacles)
    if parking_layout(ext, start, task) == "open":
        from navigation.open_parking import plan_open_parking

        return plan_open_parking(
            ext, start, msg, task, previous, world_obstacles,
            diagnostics if diagnostics is not None else [], prior=prior,
        )
    markers = [m for m in _markers(ext, msg) if _valid_marker(m)]
    candidates = [m for m in markers if _fits(m, msg.main_vehicle)]
    if not candidates:
        raise ValueError("平台未提供尺寸合适的单个车位，无法确认空位")
    best = None
    reasons = set()
    for item in candidates:
        try:
            site, bay, domain, overlap, reserved = _site_and_domain(ext, start, item, markers)
        except ValueError as exc:
            reasons.add(str(exc))
            continue
        pose = local_pose(site, msg)
        objects = obstacles(site, msg, include_slots=False)
        # 候选车位可分属不同楼排，必须在各自的局部坐标系中做几何运算。
        objects.extend(site.frame.to_local_shape(obj) for obj in world_obstacles)
        if bay_occupied(site, msg, bay, objects):
            reasons.add("车位被占用")
            continue
        free = free_domain(domain, objects)
        if not free.covers(bay.shape):
            reasons.add("车位处于受限区域")
            continue
        for heading in (bay.heading, math.remainder(bay.heading + math.pi, math.tau)):
            target = replace(bay, heading=heading)
            path = _residential_path(site, pose, target, objects, free, reserved,
                                     previous=previous, prior=prior)
            if path is None:
                continue
            rows = path.points
            sweep = abs(rows[1:, 4]) @ (rows[1:, 3] - rows[:-1, 3])
            cost = rows[-1, 3] + sweep - min(1.5, path.clearance) - min(bay.width - site.width, 0.8)
            if best is None or cost < best[0]:
                course = ParkingCourse(site, target, domain, overlap, reserved, ext["regions"])
                best = cost, course, path
    if best is None:
        detail = "、".join(sorted(reasons)) or "未找到车身净空和转弯半径合格的驶入路线"
        raise ValueError(f"无可用空车位，{detail}")
    return best[1], best[2]
