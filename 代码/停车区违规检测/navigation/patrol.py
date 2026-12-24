"""由每轮停车区几何生成巡检通道。靠近入口的排优先，平行通道尽量蛇形衔接。"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely

from . import settings as cfg
from .connector import direct, search, sample_segments
from .site import Size, path_gap, pose_of, region_shape, visual_shapes


@dataclass
class Row:
    angle: float
    lo: float
    hi: float
    bottom: float
    top: float
    side: int = 0  # 双排区域拆成两个要求观察的外沿；单排两侧可选。

    def pose(self, u, v, direction):
        c, s = math.cos(self.angle), math.sin(self.angle)
        return (c*u-s*v, s*u+c*v, self.angle + (math.pi if direction < 0 else 0))


def _rows(regions, targets):
    requests = {}
    if targets is not None:
        shapes = [region_shape(item) for item in regions]
        for xy in targets:
            if len(xy) != 2 or not all(math.isfinite(v) for v in xy):
                raise ValueError("复查目标须为有限的世界坐标")
            p = shapely.Point(xy)
            i = min(range(len(shapes)), key=lambda k: shapes[k].distance(p))
            requests.setdefault(i, []).append(xy)

    rows = []
    for i, region in enumerate(regions):
        if targets is not None and i not in requests:
            continue
        _, _, axis = pose_of(region)
        size = Size.of(region)
        # 单个垂直车位按短边排列。整块停车带按长边排列，宽停车带检查两外沿。
        along_length = size.length < size.width
        if max(size.length, size.width) > cfg.MAX_SINGLE_DEPTH_M:
            along_length = not along_length
        angle = axis if along_length else axis + math.pi/2
        angle = math.radians(round(math.degrees(angle)) % 180)
        c, s = math.cos(angle), math.sin(angle)
        x, y = np.asarray(region_shape(region).exterior.coords).T
        u, v = c*x+s*y, c*y-s*x
        spans = [(u.min(), u.max())]
        if targets is not None:
            spans = [(x*c+y*s-1.5, x*c+y*s+1.5) for x, y in requests[i]]
        for a, b in spans:
            rows.append(Row(angle, a, b, v.min(), v.max()))

    combined = []
    for r in sorted(rows, key=lambda q: q.lo):
        for q in combined:
            if (r.angle == q.angle and r.lo-q.hi <= cfg.ROW_GAP_M and
                    max(abs(r.bottom-q.bottom), abs(r.top-q.top)) <= cfg.ROW_TOLERANCE_M):
                q.hi = max(r.hi, q.hi)
                q.bottom, q.top = min(r.bottom, q.bottom), max(r.top, q.top)
                break
        else:
            combined.append(r)
    result = []
    for row in combined:
        if row.top - row.bottom > cfg.MAX_SINGLE_DEPTH_M:
            for side in (-1, 1):
                result.append(Row(row.angle, row.lo, row.hi, row.bottom, row.top, side))
        else:
            result.append(row)
    return result


def _lanes(rows, size, forbidden):
    """车排两侧和相向两排的共享通道。整车净空不足的候选在排序前剔除。"""
    lanes = []
    for i, row in enumerate(rows):
        offsets = []
        for j, other in enumerate(rows):
            if i == j or row.angle != other.angle or row.side == -1 or other.side == 1:
                continue
            gap = other.bottom - row.top
            if not size.width + 2*cfg.BODY_MARGIN_M < gap <= cfg.PAIR_MAX_GAP_M:
                continue
            if min(row.hi, other.hi) < max(row.lo, other.lo):
                continue
            offsets.append(((row.top+other.bottom)/2, (i, j)))
        for side in (row.side,) if row.side else (-1, 1):
            edge = row.top if side > 0 else row.bottom
            for delta in (0.0, -0.6, 0.8):
                offsets.append((edge + side*(cfg.LANE_OFFSET_M+delta), (i,)))
        for v, ids in offsets:
            lo = min(rows[j].lo for j in ids) - cfg.END_OVERLAP_M
            hi = max(rows[j].hi for j in ids) + cfg.END_OVERLAP_M
            for direction, at in ((1, lo), (-1, hi)):
                entry = row.pose(at, v, direction)
                lane = sample_segments(entry, [(hi-lo, 0)])[:, :3]
                if path_gap(lane, size, forbidden, planning=True) == len(lane):
                    lanes.append((lane, frozenset(ids)))
    return lanes


def _join(pose, lanes, unseen, size, forbidden, first):
    options = []
    for lane, ids in lanes:
        count = len(ids & unseen)
        if not count:
            continue
        # 入口已在通道起点附近时，允许略过留给首辆车的前向余量。
        delta = math.remainder(lane[0, 2]-pose[2], math.tau)
        if abs(delta) < 1e-6 and math.dist(pose[:2], lane[0, :2]) < cfg.END_OVERLAP_M:
            d = np.asarray(pose[:2]) - lane[0, :2]
            tangent = np.array([math.cos(pose[2]), math.sin(pose[2])])
            if d @ tangent > 0 and abs(d @ (-tangent[1], tangent[0])) < 1e-6:
                lane = sample_segments(pose, [(math.dist(pose[:2], lane[-1,:2]), 0)])[:, :3]
        # 先按接点距离筛选，折返时优先相反方向，避免绕一圈再从同一端进入。
        bias = (1-count) * 16.0
        if not first and abs(delta) > 2.8:
            bias -= 6.0
        estimate = math.dist(pose[:2], lane[0,:2]) + bias
        options.append((estimate, bias, lane, ids))
    options.sort(key=lambda option: option[0])
    best, score = None, math.inf
    for estimate, bias, lane, ids in options:
        if estimate >= score:
            break
        join = direct(pose, lane[0], size, forbidden)
        if join is None:
            continue
        cost = float(np.linalg.norm(np.diff(join[:,:2], axis=0), axis=1).sum()) + bias
        if cost < score:
            best, score = (join, lane, ids), cost
    if best is not None:
        return best

    for _, _, lane, ids in options[:cfg.MAX_CONNECTIONS]:
        join = search(pose, lane[0], size, forbidden)
        if join is not None:
            return join, lane, ids
    raise ValueError("无法安全接入剩余停车排，检查场地净空、车辆朝向及障碍物")


def plan_route(regions, sample, obstacles=(), targets=None):
    """返回含起点的世界坐标折线。targets 为复查对象而非主车终点。

    仅用公开区域、车身和视觉轮廓估计通行空间，未知的场地边界需行驶中持续观察。
    未连通全部所选停车排时拒绝返回部分路线。
    """
    regions = list(regions)
    if not regions or any(r.get("type") not in (0, 1) for r in regions):
        raise ValueError("未收到有效的普通停车区或禁停区")
    pose = pose_of(sample["pose_gnss"])
    size = Size.of(sample["main_vehicle"])
    shapes = [region_shape(r) for r in regions] + visual_shapes(obstacles)
    bounds = shapely.total_bounds([*shapes, shapely.Point(pose[:2])])
    if max(bounds[2:] - bounds[:2]) > 2000:
        raise ValueError("停车场范围过大，请核对坐标")
    forbidden = shapely.union_all(shapes)
    shapely.prepare(forbidden)
    if not path_gap(np.array([pose]), size, forbidden, planning=True):
        raise ValueError("起点车身净空不足")
    rows = _rows(regions, targets)
    if not rows:
        raise ValueError("缺少有效的巡检目标")
    lanes = _lanes(rows, size, forbidden)
    unseen = set(range(len(rows)))
    parts = []
    while unseen:
        join, lane, ids = _join(pose, lanes, unseen, size, forbidden, not parts)
        parts.extend((join[1:] if parts else join, lane[1:]))
        pose = lane[-1]
        unseen.difference_update(ids)
    points = np.vstack(parts)
    if path_gap(points, size, forbidden, planning=True) != len(points):
        raise ValueError("巡检全程净空不足")
    return points[:, :2].tolist()
