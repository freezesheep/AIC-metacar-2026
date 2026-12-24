"""相机间按世界几何关联。每路只贡献最新实测，静态占用由独立的可见性复核撤销。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

import config
from navigation.obstacle_map import CLEAR_S, DYNAMIC_KINDS, GUARDRAIL_VOTE_GAP_S, Track, _rail_visible, _same_rail
from perception.camera import GroundProjection

STATIC = frozenset(("guardrail", "cone", "barrier"))


def _car_fragment(full, part):
    """同图的车尾小框须与主框高度重叠，且两个实测接地点足够近。"""
    if (full.kind != part.kind or full.wall_suspect != part.wall_suspect
            or part.confidence > .72 * full.confidence):
        return False
    x, y, w, h = part.box
    left, top, width, height = full.box
    if min(w, h) <= 0 or w > .75 * width or h > height or abs(top - y) > .15 * height:
        return False
    overlap = min(left + width, x + w) - max(left, x)
    if (overlap < .50 * w or min(top + height, y + h) - max(top, y) < .85 * h
            or abs(full.forward - part.forward) > 1.7):
        return False
    large, small = math.hypot(*full.half_edge), math.hypot(*part.half_edge)
    # 两框只有部分重叠时，更严格地限制横向位置，避免误并相邻车辆。
    limit = large + small if overlap >= .9 * w else .7 * min(large, small)
    return min(large, small) > 0 and abs(full.right - part.right) < limit


def deduplicate_cars(items):
    """一车一票，车尾小框伸出整车框的部分在大框接地平面上补齐宽度。"""
    if len(items) < 2:
        return items
    result, bounds = [], {}
    for part in sorted(items, key=lambda o: o.confidence, reverse=True):
        if part.kind != "parked_car":
            result.append(part)
            continue
        for i, full in enumerate(result):
            if not _car_fragment(full, part):
                continue
            x, _, w, _ = full.box
            left, right = bounds.get(i, (x, x + w))
            bounds[i] = min(left, part.box[0]), max(right, part.box[0] + part.box[2])
            break
        else:
            result.append(part)
    for i, (left, right) in bounds.items():
        full = result[i]
        x, _, w, _ = full.box
        ex, ey = full.half_edge
        extent = math.hypot(ex, ey)
        scale = (extent + full.radius) / (w * extent)
        offset = scale * (left + right - 2 * x - w)
        factor = 1 + scale * (right - left - w)
        result[i] = replace(full, forward=full.forward + ex * offset, right=full.right + ey * offset,
                            half_edge=(ex * factor, ey * factor))
    return result


def _crossing_edges(a, b, delta):
    """前视和侧视可能只量到同车相邻两条边。要求实测线段相交，误差带相交不算。"""
    if (abs(a.last_seen - b.last_seen) > config.FUSION_SYNC_S
            or math.cos(a.sight_rad - b.sight_rad) < .90):
        return False
    ax, ay = a.half_edge
    bx, by = b.half_edge
    la, lb = math.hypot(ax, ay), math.hypot(bx, by)
    det = abs(ax * by - ay * bx)
    if min(la, lb) < .65 or det < .87 * la * lb:
        return False
    dx, dy = delta
    return abs(dx * by - dy * bx) < det and abs(dx * ay - dy * ax) < det


def _compatible(a, b):
    """跨视角不依靠像素位置或框面积。尺寸和朝向约束避免把相邻路障并成一个。"""
    if a.kind != b.kind:
        return False
    delta = b.x - a.x, b.y - a.y
    gap = math.hypot(*delta)
    if a.kind == "guardrail":
        return (gap <= min(1.75, .85 * max(math.hypot(*a.half_edge), math.hypot(*b.half_edge)))
                and _same_rail(a.half_edge, b.half_edge, delta))
    if a.kind in DYNAMIC_KINDS:
        if gap > 1.95 or a.wall_suspect != b.wall_suspect:
            return False
        if a.moving and b.moving and math.hypot(a.vx - b.vx, a.vy - b.vy) > 2.0:
            return False
        if a.kind != "parked_car":
            # 行人和摩托车轮廓较窄，并排行进时不能使用车身尺寸的距离门限。
            limit = .42 if a.kind == "pedestrian" else .78
            return gap <= min(limit, .20 + a.sigma + b.sigma)

        # 以近侧车身往内部半米为参考点，另校验前、侧实测边的交点。
        def center(o):
            return o.x + .5 * math.cos(o.sight_rad), o.y + .5 * math.sin(o.sight_rad)

        return (gap <= 1.65 and math.dist(center(a), center(b)) <= 1.0) or _crossing_edges(a, b, delta)
    if a.kind == "barrier":
        if a.subtype and b.subtype and a.subtype != b.subtype:
            return False
        if min(a.radius, b.radius) < .5 * max(a.radius, b.radius):
            return False
    # 锥桶的测距误差可能很大，不能仅因误差带重叠就合并相邻两只。
    limit = .48 if a.kind == "cone" else min(.9, max(.4, min(a.radius, b.radius)))
    return gap <= min(limit, .22 + a.sigma + b.sigma)


def _combined(items):
    """选取时间相近的不同视角，保留互补的梁端和车辆近侧轮廓。"""
    latest = max(o.last_seen for o in items)
    fresh = [o for o in items if latest - o.last_seen <= config.FUSION_SYNC_S]
    best = min(fresh, key=lambda o: (not o.moving, o.sigma + latest - o.last_seen))
    if len(fresh) == 1:
        return best
    # 同一车身的不同侧面不能简单平均。沿用质量较好的位置和速度，以所有边界的凸包验车。
    support = tuple(p for item in fresh if item is not best for p in item.vertices())
    # 静态绕行仍保留上面的完整扫掠。交会预测会单独按时间推演，不能把其他
    # 镜头的未来扫掠当成当前车身。合并时间戳前保留每路各自的最后实测点。
    motion_support = ()
    if best.moving:
        motion_support = tuple(p for item in fresh for p in item.vertices(predict=False))
    # 凸包合并后圆角的采样相位会改变，增加少量余量覆盖原轮廓的离散顶点。
    padding = 1.005 * max(o.radius + 1.6 * o.minor_sigma for o in fresh)
    return replace(best, support=support, motion_support=motion_support, radius=padding - 1.6 * best.minor_sigma,
                   last_seen=latest, unseen_s=0.)


@dataclass
class _Object:
    number: int
    track: Track
    sources: dict[int, Track] = field(default_factory=dict)
    clear: dict[int, tuple[float, float, int]] = field(default_factory=dict)

    def refresh(self, now, incoming, live, owners):
        prior = self.track
        for view, o in incoming:
            self.sources[view] = o
        # 动态目标继续使用按拍摄时刻做出的运动预测。原视角已退出时不再把旧车位并入。
        if prior.kind not in STATIC:
            self.sources = {view: live[o.id] for view, o in self.sources.items()
                            if o.id in live and owners.get(o.id, self.number) == self.number}
            if not self.sources:
                return False
        if not incoming and prior.kind in STATIC:
            return True
        source = list(self.sources.values())
        best = _combined(source)
        hits = prior.hits
        confirmed = prior.confirmed
        if incoming:
            self.clear.clear()
            # 同一仿真时刻即使同时有前视和侧视，也只增加一次时序证据。
            stamps = sorted({o.last_seen for _, o in incoming if o.last_seen > prior.last_seen})
            previous = prior.last_seen
            gap = config.VEHICLE_VOTE_GAP_S if best.kind in DYNAMIC_KINDS else GUARDRAIL_VOTE_GAP_S
            for stamp in stamps:
                if not confirmed and stamp - previous > gap:
                    hits = 0
                hits += 1
                previous = stamp
            if not confirmed and len(source) == 1:
                # 继承本地对远处小锥、墙面、被空检打断的单帧候选的严格投票规则。
                hits = best.hits
            threshold = 3 if best.kind == "barrier" or best.tiny_cone or best.weak_vehicle else 2
            confirmed = (confirmed or any(o.confirmed for o in source)
                         or (len(source) > 1 and hits >= threshold and not best.wall_suspect))
        self.track = replace(best, id=self.number, hits=hits, confirmed=confirmed,
                             views=tuple(self.sources), source_ids=tuple(o.id for o in source),
                             unseen_s=max(0., now - best.last_seen))
        return True


@dataclass
class _View:
    pose: tuple[float, float, float]
    model: GroundProjection
    image: np.ndarray

    def visible(self, o, fresh, blocked):
        x, y, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = o.x - x, o.y - y
        m = self.model
        depth, u, v = m.project(dx * c + dy * s, dx * s - dy * c)
        if not (m.near_depth + .55 < depth < config.GUARDRAIL_VIEW_M
                and .05 < u < .95 and m.cy < v < .8):
            return False
        h, w = self.image.shape[:2]
        # 只检查预计脚点和梁端附近的曝光。黑屏、过曝图不能用来宣告障碍消失。
        for k in ((-1, 0, 1) if o.kind == "guardrail" else (0,)):
            ex, ey = dx + k * o.half_edge[0], dy + k * o.half_edge[1]
            _, col, row = m.project(ex * c + ey * s, ex * s - ey * c)
            if not (.05 < col < .95 and m.cy < row < .8):
                return False
            i, j = int(row * h), int(col * w)
            patch = self.image[max(0, i - 4):i + 2, max(0, j - 4):j + 5, 1]
            if not patch.size or np.mean((patch > 4) & (patch < 251)) < .6:
                return False
        if o.kind == "guardrail":
            return _rail_visible(o.xy, o.half_edge, self.pose, m, fresh, w, blocked)
        lens = x + c * m.x - s * m.y, y + s * m.x + c * m.y
        if depth >= 16 or blocked(lens, o.xy):
            return False
        for other in fresh:
            dx, dy = other.x - x, other.y - y
            z, col, _ = m.project(dx * c + dy * s, dx * s - dy * c)
            if (0 < z < depth - .3 and
                    abs(col - u) * z < m.fx * (other.radius + math.hypot(*other.half_edge))):
                return False
        return True


def _retain_static(obj, now, pose, speed, views, fresh, blocked):
    """侧向经过时会有较长的反光和遮挡。只累计同一相机连续清晰的新图。"""
    o = obj.track
    dx, dy = o.x - pose[0], o.y - pose[1]
    dist = math.hypot(dx, dy) - math.hypot(*o.half_edge) - o.radius
    age = now - o.last_seen
    if (dist > config.STATIC_MEMORY_RANGE_M
            or age > config.STATIC_MEMORY_S and dist > config.OBSTACLE_LOOKAHEAD_M):
        return False
    c, s = math.cos(pose[2]), math.sin(pose[2])
    along, side = abs(dx * c + dy * s), abs(dx * s - dy * c)
    extent = abs(o.half_edge[0] * c + o.half_edge[1] * s)
    passing = abs(speed) > .3 and along < extent + .75 * side + 1.
    for key, view in views.items():
        if passing or not view.visible(o, fresh, blocked):
            obj.clear.pop(key, None)
            continue
        first, last, count = obj.clear.get(key, (now, now, 0))
        if now - last > GUARDRAIL_VOTE_GAP_S:
            first, count = now, 0
        obj.clear[key] = (first, now, count + 1)
        # 侧视和换相机复核多给几帧。停下后正对目标的可靠空检允许及早恢复原路线。
        slow = abs(speed) > .3 and (key != 0 or key not in obj.sources)
        wait = config.STATIC_SIDE_CLEAR_S if slow else CLEAR_S
        if count + 1 >= 5 and now - first >= wait:
            return False
    return True


class FusionMap:
    """每个本地 ID 对应一个世界目标，按时间关联，侧视切换时保留可信的静态轨迹。"""

    def __init__(self):
        self.objects = {}
        self.seen = {}
        self.split_id = 6_000_000
        self.time = None

    def _assign(self, view, observations, groups):
        # 一路一帧与地图一对一匹配。同一相机在同一帧看见的两个目标绝不互相确认。
        candidates = []
        for i, o in enumerate(observations):
            for key, obj in self.objects.items():
                if o.kind != obj.track.kind:
                    continue
                # 同一控制帧的另一路可能已看到车辆转向或分离，不沿用上帧的错误配对。
                if any(not _compatible(o, current) for _, current in groups.get(key, ())):
                    continue
                previous = obj.sources.get(view)
                if previous is not None and previous.id == o.id:
                    # 同一镜头接着跟踪时，只由同时段的其他实测判断目标是否已经分离。
                    # 旧视角退出时，其最后一帧的位置不能拆散另一镜头的连续轨迹。
                    if o.kind in STATIC or all(
                        _compatible(o, other) for v, other in obj.sources.items()
                        if v != view and abs(o.last_seen - other.last_seen) <= config.FUSION_SYNC_S
                    ):
                        candidates.append((-1., i, key))
                    continue
                if _compatible(o, obj.track):
                    candidates.append((math.dist(o.xy, obj.track.xy), i, key))
        assigned, taken = set(), set()
        for _, i, key in sorted(candidates):
            if i in assigned or key in taken:
                continue
            groups.setdefault(key, []).append((view, observations[i]))
            assigned.add(i)
            taken.add(key)
        for i, o in enumerate(observations):
            if i in assigned:
                continue
            key = o.id
            if key in self.objects:
                self.split_id += 1
                key = self.split_id
            self.objects[key] = _Object(key, o)
            groups[key] = [(view, o)]

    def update(self, now, pose, speed, streams, frames, blocked):
        """streams 为各镜头当前轨迹。frames 只含本时刻实际更新的相机、位姿与图像。"""
        if self.time is not None and now < self.time:
            self.__init__()
        self.time = now
        live, groups, fresh = {}, {}, []
        for key, tracks in streams.items():
            new = []
            for o in tracks:
                live[o.id] = o
                # 侧视远端轨迹可能离开范围后又随着转向进入范围。旧预测不能当作新图。
                if (o.last_seen > self.seen.get(o.id, -math.inf)
                        and (o.kind not in STATIC or o.last_seen == now)):
                    new.append(o)
            if new:
                self._assign(key, new, groups)
                fresh.extend(new)
        self.seen = {key: o.last_seen for key, o in live.items()}
        owners = {o.id: key for key, group in groups.items() for _, o in group}
        output = []
        views = None
        for key, obj in list(self.objects.items()):
            incoming = groups.get(key, [])
            if not obj.refresh(now, incoming, live, owners):
                del self.objects[key]
                continue
            o = obj.track
            if not incoming and o.kind in STATIC:
                if not o.confirmed:
                    # 候选遵从本地的空检和近场保护，不能仅凭记忆升级。
                    if not any(i in live for i in o.source_ids):
                        del self.objects[key]
                        continue
                else:
                    if views is None:
                        views = {k: _View(p, GroundProjection.from_camera(data, image.shape), image)
                                 for k, (p, data, image) in frames.items()}
                    if not _retain_static(obj, now, pose, speed, views, fresh, blocked):
                        del self.objects[key]
                        continue
                age = now - o.last_seen
                o = replace(o, unseen_s=age, remembered=o.confirmed and age > config.FUSION_SYNC_S)
            output.append(o)
        return output
