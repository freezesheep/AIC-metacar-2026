"""按场地、整车净空和实际相机观察窗选择巡检路线。区域标线不占用通行空间。"""
from __future__ import annotations

import math
import numpy as np
import shapely

from perception.camera import Camera
from . import settings as cfg
from .connector import direct, sample_segments
from .perimeter import plan_loop
from .site import Size, path_gap, pose_of, region_shape, visual_shapes
from .traffic import detour
from .viewpoints import select_views


def _samples(regions):
    """对每个区域均匀取样。小停车排与大禁停区分别计权，避免面积掩盖漏扫。"""
    groups = []
    for region in regions:
        x, y, yaw = pose_of(region)
        s, c = math.sin(yaw), math.cos(yaw)
        axes = []
        for length in (region["length"], region["width"]):
            n = min(64, max(1, math.ceil(length/cfg.COVERAGE_CELL_M)))
            axes.append(((np.arange(n)+.5)/n-.5)*length)
        a, b = np.meshgrid(*axes)
        groups.append(np.column_stack(((x+c*a-s*b).ravel(), (y+s*a+c*b).ravel())))
    return groups


def _camera_layout(sample):
    """读取本轮四路相机。没有传感器数据的纯几何调用使用标准安装位置。"""
    cams = {round(c["orientation"]["ori_z"]/90) % 4: c
            for c in sample.get("sensor", {}).get("ego_rgb_cams", ())}
    offsets = dict(front=(1.67, 0.), rear=(-2.17, 0.), left=(0., 1.09), right=(0., -1.09))
    for i, name in enumerate(("front", "right", "rear", "left")):
        if i in cams:
            p = cams[i]["position"]
            offsets[name] = (p["x"], p["y"])
    ratio = 123.168/320
    if 0 in cams:
        c = cams[0]
        camera = Camera(c, sample["pose_gnss"], (c["image_height"], c["image_width"]))
        ratio = camera.fx/min(camera.cx, camera.w-camera.cx)
    return offsets, ratio


def _view_distances(path, arc, bends, targets, blockers, layout):
    if not len(targets):
        return np.empty(0)
    offsets, ratio = layout
    views = select_views(path, arc, bends, targets, offsets["front"][0], offsets["rear"][0],
                         obstacles=blockers, lateral=abs(offsets["left"][1]), edge_ratio=ratio)
    distances = {tuple(t): math.inf for t in targets}
    for view in views:
        x, y, yaw = path[view.index]
        u, v = offsets[view.camera]
        c, s = math.cos(yaw), math.sin(yaw)
        origin = x+c*u-s*v, y+s*u+c*v
        distances[view.target] = min(distances[view.target], math.dist(origin, view.target))
    return np.asarray(list(distances.values()))


def _metrics(path, groups, targets, blockers, layout):
    ds = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
    arc = np.r_[0., np.cumsum(ds)]
    turns = abs(np.diff(np.unwrap(path[:, 2])))
    # 以弯道、直段不同速度估时，预留起步和终点减速。按每米一个观察位置评估视距。
    seconds = 3.+float(np.sum(ds / np.where(turns > .03*ds, cfg.BEND_MPS, cfg.NEAR_MPS)))
    step = max(1., arc[-1]/1500.)
    xy = path[np.searchsorted(arc, np.arange(0., arc[-1], step)), :2]

    def quality(dist):
        near = np.mean(dist <= cfg.COVERAGE_RANGE_M)
        good = np.mean(np.clip((cfg.COVERAGE_RANGE_M-dist) /
                               (cfg.COVERAGE_RANGE_M-cfg.PREFERRED_RANGE_M), 0., 1.))
        return float(near), float(good)
    # 未见部分按分区覆盖。已见车辆必须在非弯道上有符合视场和遮挡约束的观察窗。
    line = shapely.LineString(np.vstack((xy, path[-1, :2])))
    ratios, close = zip(*(quality(shapely.distance(group, line)) for group in groups))
    # 每个未覆盖区域和已见但拍不到的车都产生代价。得分相近时优先较短、少转弯的方案。
    loss = 300.*(1.-min(ratios)) + 110.*(1.-float(np.mean(close)))
    distances = _view_distances(path, arc, turns > .03*ds, targets, blockers, layout)
    visible = int(np.isfinite(distances).sum())
    near = int((distances <= cfg.COVERAGE_RANGE_M).sum())
    if len(targets):
        loss += 45.*(1.-quality(distances)[1])
        loss += 90.*(len(targets)-near) + 120.*(len(targets)-visible)
    cost = seconds + 2.*float(turns.sum()) + loss
    return dict(cost=round(cost, 3), length_m=round(float(arc[-1]), 2),
                estimated_s=round(seconds, 2), near_fraction=[round(v, 3) for v in ratios],
                targets_in_range=near, targets_visible=visible)


def _lanes(span):
    """窄场地可以直穿。宽场地同时比较不同道数和两端的偏移。"""
    if span <= 2*cfg.COVERAGE_RANGE_M:
        for offset in (.5, .35, .65):
            yield 1, span*offset, 0.
    default = max(2, math.ceil(span/cfg.SWEEP_PITCH_M))
    for n in sorted({max(2, default-1), default, default+1}):
        edge = cfg.LANE_OFFSET_M
        for first, last in ((7., 7.), (9.5, 5.), (5., 9.5), (-edge, 7.), (7., -edge),
                            (-edge, edge), (edge, -edge), (edge, edge)):
            pitch = (span-first-last)/(n-1)
            if 2*cfg.TURN_RADIUS_M <= pitch <= 2*cfg.COVERAGE_RANGE_M+2.:
                yield n, first, pitch


def _corridors(span, intervals):
    """从横向投影的空隙构造通道图。按道数分层，保留到每条末道的低代价组合。

    同一末道及道数的后续间距代价相同。保留多个前缀，因进场曲线和遮挡仍需实算。
    """
    edge = cfg.TURN_RADIUS_M
    reach = cfg.COVERAGE_RANGE_M
    left = -edge
    nodes = []
    for lo, hi in sorted([*intervals, (span+edge, span+edge)]):
        if lo > left:
            right = min(lo, span+edge)
            steps = max(1, math.ceil((right-left)/cfg.COVERAGE_CELL_M))
            nodes.extend(np.linspace(left, right, steps+1))
        left = max(hi, left)
        if left >= span+edge:
            break
    nodes = sorted(set(map(float, nodes)))
    # 首末道与边界的距离控制漏扫，中间间距兼顾覆盖与最小掉头半径。
    def end_cost(d):
        return (d-.65*cfg.PREFERRED_RANGE_M)**2 + 6.*max(0., d-reach)**2

    layer = {x: [(end_cost(x), (x,))] for x in nodes if x <= reach+edge}
    for _ in range(math.ceil(span/cfg.SWEEP_PITCH_M)+2):
        if not layer:
            break
        finals = sorted((cost+end_cost(span-x), lanes) for x, rows in layer.items()
                        if span-x <= reach+edge for cost, lanes in rows)
        for _, lanes in finals[:cfg.SWEEP_ALTERNATIVES]:
            yield lanes
        following = {}
        for y in nodes:
            choices = []
            for x, rows in layer.items():
                pitch = y-x
                if 2*cfg.TURN_RADIUS_M <= pitch <= 2*reach+2.:
                    penalty = (pitch-cfg.SWEEP_PITCH_M)**2 + 6.*max(0., pitch-2*reach)**2
                    choices.extend((cost+penalty, lanes+(y,)) for cost, lanes in rows)
            if choices:
                following[y] = sorted(choices)[:cfg.SWEEP_ALTERNATIVES]
        layer = following


def _sweeps(envelope, start, size, blocked, fixed):
    """沿场地两个主轴生成不同间距、偏移和起始方向的蛇形通道。连接弧满足最小半径。"""
    vertices = np.asarray(envelope.exterior.coords)[:4]
    radius = cfg.TURN_RADIUS_M
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        u = (b-a)/np.linalg.norm(b-a)
        v = np.array([-u[1], u[0]])
        yaw = math.atan2(u[1], u[0])
        along, side = vertices @ u, vertices @ v
        lo, hi = along.min(), along.max()
        bottom, top = side.min(), side.max()
        span = top-bottom
        if hi-lo < 6.:
            continue
        begin = np.dot(start[:2], u)
        # 对同一通道组合比较两端起扫，较近的一侧先试。过长接入由下方统一过滤。
        sign = 1 if np.dot(start[:2], v) <= (bottom+top)/2 else -1
        origin = bottom if sign == 1 else top
        layouts = [tuple(first+k*pitch for k in range(n)) for n, first, pitch in _lanes(span)]
        if fixed:
            margin = size.width/2 + cfg.BODY_MARGIN_M + cfg.TRACKING_MARGIN_M + .35
            intervals = []
            for shape in fixed:
                vertices_xy = np.asarray(shape.exterior.coords)
                along_obstacle = vertices_xy @ u
                if along_obstacle.max() < lo-size.radius or along_obstacle.min() > hi+size.radius:
                    continue
                lateral = sign*(vertices_xy @ v - origin)
                intervals.append((lateral.min()-margin, lateral.max()+margin))
            layouts.extend(_corridors(span, intervals))
        layouts += [tuple(span-x for x in lanes) for lanes in layouts
                    if abs(origin + sign*(span-lanes[0])-np.dot(start[:2], v)) <= 38.+max(0., lo-begin)]
        leads = {}
        for lanes in dict.fromkeys(layouts):
            lat = origin + sign*lanes[0]
            entry = lo+1.5
            # 给起点横向偏移留出转弯空间，避免无意义的整圈掉头。
            if abs(math.remainder(start[2]-yaw, math.tau)) < .3:
                shift = abs(lat-np.dot(start[:2], v))
                reach = math.sqrt(max(0., 4*radius*shift-shift**2)) if shift < 2*radius else 2*radius
                entry = max(entry, begin+reach+.5)
            if entry >= hi-3.:
                continue
            if lat not in leads:
                leads[lat] = direct(start, (*(entry*u+lat*v), yaw), size, blocked)
            lead = leads[lat]
            if lead is None or len(lead)*cfg.PATH_STEP_M > 38.+max(0., lo-begin):
                continue
            segments = []
            for k, offset in enumerate(lanes):
                length = hi-entry if not k else hi-lo
                if k == len(lanes)-1:
                    # 使正常终点的整个车身离开区域，保留制动与跟踪误差。
                    segments.append((length+max(4., size.length/2+1.5), 0.))
                    break
                turn = (math.pi*radius/2, sign*(-1)**k/radius)
                pitch = lanes[k+1]-offset
                if pitch < 0:
                    turn = (turn[0], -turn[1])
                    pitch = -pitch
                segments.extend(((length, 0.), turn, (max(0., pitch-2*radius), 0.), turn))
            lane = sample_segments(lead[-1], segments)[:, :3]
            yield np.vstack((lead, lane[1:]))


def _repair(path, first_hit, size, blocked, fixed):
    """开场尝试局部改线。仅用相切圆弧，限制尝试次数，逐次复核整条路线。"""
    for _ in range(min(len(fixed), cfg.SWEEP_MAX_DETOURS)):
        body = shapely.Polygon(size.corners(path[first_hit:first_hit+1])[0])
        obstacle = min(fixed, key=body.distance)
        center = np.asarray(obstacle.centroid.coords[0])
        radius = float(np.linalg.norm(np.asarray(obstacle.exterior.coords)-center, axis=1).max())
        if radius > cfg.TURN_RADIUS_M:
            return None
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
        station = max(0., arc[first_hit]-cfg.DETOUR_PREVIEW_M*.7)
        proposal = detour(path, arc, station, size, blocked, center, radius, 0., allow_search=False)
        if proposal is None:
            return None
        start, end, segment = proposal
        path = np.vstack((path[:start], segment, path[end+1:]))
        path[:, 2] = np.unwrap(path[:, 2])
        first_hit = path_gap(path, size, blocked, planning=True)
        if first_hit == len(path):
            return path
    return None


class Alternatives:
    """缓存同一起始段的不同完整巡检方案。新发现的远处占用可在分岔前触发选路。"""

    def __init__(self):
        self.branches = []
        self.last_map = None

    def retain(self, route, choices, groups, sample):
        self.groups, self.layout = groups, _camera_layout(sample)
        self.branches.clear()
        self.last_map = None
        for path, info in sorted(choices, key=lambda row: row[1]["cost"]):
            if path is route or info["entry_occupied"]:
                continue
            n = min(len(path), len(route))
            # 同一点、同一航向才允许接续。后续绕行改变里程时，用位姿重新定位分岔点。
            split = np.flatnonzero(np.any(abs(path[:n]-route[:n]) > 1e-7, axis=1))
            if not len(split) or split[0]*cfg.PATH_STEP_M <= cfg.MAX_LOOKAHEAD_M:
                continue
            self.branches.append(path[split[0]-1:].copy())

    def reconsider(self, nav, station, centers):
        if not self.branches or nav.traffic.holding or nav.extension or nav.solved or nav.early_end:
            return
        items = nav.traffic.items
        if any(h.moving or not h.confirmed or h.kind == "vehicle" for h in items):
            return
        key = tuple(sorted((h.kind, round(h.x*2), round(h.y*2), round(h.radius*2))
                           for h in items))
        lanes = nav.traffic.avoidance.lanes
        key = key, lanes.version
        if (not items and not lanes.segments) or key == self.last_map:
            return
        self.last_map = key
        first = int(np.searchsorted(nav.arc, station))
        blocked = nav.forbidden.union(nav.traffic.geometry())
        shapely.prepare(blocked)
        hit = first + path_gap(nav.points[first:], nav.size, blocked, planning=True)
        blocked_ahead = hit < len(nav.arc)
        if blocked_ahead and nav.arc[hit]-station <= cfg.DETOUR_PREVIEW_M:
            return  # 近距离冲突直接留给逐帧制动和局部绕行。
        anchor = int(np.searchsorted(nav.arc, max(nav.lock_until, station+cfg.MAX_LOOKAHEAD_M)))
        if anchor >= hit:
            return
        before = lanes.cost(nav.points[anchor:], nav.size)
        if not blocked_ahead and before < 1.5:
            return
        best = original = None
        blockers = nav._blockers()
        for tail in self.branches:
            same = np.flatnonzero(np.all(abs(nav.points[anchor:hit, :2]-tail[0, :2]) < 1e-6, axis=1))
            if not len(same):
                continue
            i = anchor+int(same[0])
            if abs(math.remainder(nav.points[i, 2]-tail[0, 2], math.tau)) > 1e-6:
                continue
            if path_gap(tail, nav.size, blocked, planning=True) != len(tail):
                continue
            if original is None:
                original = _metrics(nav.points, self.groups, centers, blockers, self.layout)
                # 当前路线还需一次绕行，按允许增加的里程给替代路线留余量。
                limit = original["cost"] + before + (cfg.DETOUR_MAX_EXTRA_M/cfg.BEND_MPS
                                                       if blocked_ahead else -1.)
            info = _metrics(np.vstack((nav.points[:i], tail)), self.groups, centers, blockers, self.layout)
            after = lanes.cost(np.vstack((nav.points[anchor:i], tail)), nav.size)
            if info["cost"]+after < limit and info["targets_in_range"] >= original["targets_in_range"]:
                best, limit = (i, tail, info, after), info["cost"]+after
        if best is not None:
            i, tail, info, after = best
            event = dict(at_m=round(float(station), 2), branch_m=round(float(nav.arc[i]), 2),
                         blocked_m=round(float(nav.arc[hit]), 2) if blocked_ahead else None,
                         traffic_cost=[round(before, 2), round(after, 2)], before_m=round(float(nav.arc[-1]), 2),
                         **info)
            nav.splice(i, len(nav.arc)-1, tail, station)
            nav.loop = None
            self.branches.clear()
            return event


def plan_inspection(regions, sample, obstacles=(), *, targets=(), temporary=(), alternatives=None):
    """外圈只是候选之一。返回实际路径和本轮选路依据，不要求起点在区域外或终点回到起点。"""
    shapes = [region_shape(r) for r in regions]
    if not shapes:
        raise ValueError("缺少巡检区域")
    zones = shapely.union_all(shapes)
    envelope = shapely.minimum_rotated_rectangle(zones)
    start, size = pose_of(sample["pose_gnss"]), Size.of(sample["main_vehicle"])
    fixed = visual_shapes(obstacles)
    blocked = shapely.union_all(fixed)
    temporary_shape = shapely.union_all(visual_shapes(temporary))
    bounds = shapely.total_bounds([zones, blocked, shapely.Point(start[:2])])
    if max(bounds[2:]-bounds[:2]) > 2000:
        raise ValueError("巡检范围过大，请核对坐标")
    if not path_gap(np.array([start]), size, blocked, planning=True):
        raise ValueError("起点车身净空不足")
    restricted = shapely.union_all([p for r, p in zip(regions, shapes) if r.get("type") == 1])
    groups = [shapely.points(group) for group in _samples(regions)]
    targets = np.asarray(targets, dtype=float)
    # 目标车的遮挡由 select_views 统一处理。碰撞检查仍保留所有轮廓。
    centers = shapely.points(targets) if len(targets) else None
    blockers = shapely.union_all([p for p in fixed if centers is None or
                                  not shapely.covers(p, centers).any()])
    layout = _camera_layout(sample) if len(targets) else None
    choices = []
    interrupted = []
    shapely.prepare(blocked)
    shapely.prepare(blockers)

    def consider(kind, path, *, repaired=False):
        hit = path_gap(path, size, blocked, planning=True)
        if hit != len(path):
            if kind == "sweep":
                interrupted.append((path, hit))
            return
        if not path_gap(path[-1:], size, restricted, planning=True):
            return
        info = _metrics(path, groups, targets, blockers, layout)
        # 一帧不能判明移动车去向。只对接入段的暂时冲突增加代价，行驶时连续复核并制动。
        start_part = path[:math.ceil(cfg.DETOUR_PREVIEW_M/cfg.PATH_STEP_M)]
        occupied = path_gap(start_part, size, temporary_shape, planning=True) != len(start_part)
        info.update(kind=kind, entry_occupied=occupied, repaired=repaired)
        choices.append((path, info))

    for path in _sweeps(envelope, start, size, blocked, fixed):
        consider("sweep", path)
    try:
        perimeter = plan_loop(regions, sample, obstacles)
    except ValueError:
        # 起点在区域内、外沿有墙等情况下，环线不可行并不阻止内部巡检。
        pass
    else:
        consider("perimeter", np.asarray(perimeter))
    # 先按未修复路线的覆盖和接入长度排序，接回后仍按统一标准重新比较。
    if interrupted:
        def rank(item):
            path, hit = item
            line = shapely.LineString(path[::6, :2])
            coverage = min(np.mean(shapely.dwithin(group, line, cfg.COVERAGE_RANGE_M)) for group in groups)
            return line.length + 300.*(1.-coverage) + 10.*(1-hit/len(path))
        full = any(not info["entry_occupied"] and min(info["near_fraction"]) >= .98
                   and info["targets_in_range"] == len(targets) for _, info in choices)
        for path, hit in sorted(interrupted, key=rank)[:2 if full else 8]:
            repaired = _repair(path, hit, size, blocked, fixed)
            if repaired is not None:
                consider("sweep", repaired, repaired=True)
    if not choices:
        raise ValueError("没有满足建筑和已知车辆净空的巡检路线")
    route, info = min(choices, key=lambda row: (row[1]["entry_occupied"], row[1]["cost"]))
    if alternatives is not None:
        alternatives.retain(route, choices, groups, sample)
    route[:, 2] = np.unwrap(route[:, 2])
    return route.tolist(), dict(info, feasible=len(choices), obstructed=len(interrupted),
                                perimeter_m=next((r["length_m"] for _, r in choices
                                                  if r["kind"] == "perimeter"), None))
