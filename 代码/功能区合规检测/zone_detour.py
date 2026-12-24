"""沿巡检线局部绕开已定位的固定物。所有坐标、沿程距离及净空均以米计。"""
from __future__ import annotations

import math
from itertools import product

import numpy as np

from zone_route import RouteTracker, STEP_M

# 从主车矩形到可见接地点的最小距离，包含物体占地、投影和跟踪余量。
RADIUS = {"水马": 1.30, "锥桶": .80}
MIN_RADIUS = 5.0


class DetourUnavailable(ValueError):
    """观测和路线有效，但没有找到能安全回线的绕行方案。"""


def _direction(points):
    tangent = np.gradient(points, axis=0)
    lengths = np.linalg.norm(tangent, axis=1)
    if np.any(lengths < 1e-6):
        raise ValueError("绕行路径折返")
    return tangent / lengths[:, None]


def _collision(points, obstacles, radii, half):
    """逐个站点按路线切线摆放主车矩形，核对侧面、车头及车尾扫掠范围。"""
    tangent = _direction(points)
    delta = obstacles[None, :, :] - points[:, None, :]
    x = (delta*tangent[:, None, :]).sum(axis=2)
    y = (delta[:, :, 1]*tangent[:, 0, None] - delta[:, :, 0]*tangent[:, 1, None])
    return np.hypot(np.maximum(0., abs(x)-half[0]), np.maximum(0., abs(y)-half[1])) < radii


def _box_offset(points, box):
    a = math.radians(box["ori_z"])
    c, s = math.cos(a), math.sin(a)
    local = (points - [box["pos_x"], box["pos_y"]]) @ [[c, s], [-s, c]]
    return abs(local) - np.array([box["length"], box["width"]]) / 2


def _feasible(points, moving, region, buildings, margin):
    diff = np.diff(points, axis=0)
    ds = np.linalg.norm(diff, axis=1)
    if np.any(ds < .05):
        return False
    bend = np.linalg.norm(np.diff(diff/ds[:, None], axis=0), axis=1)
    if np.any(bend * MIN_RADIUS > .5*(ds[1:]+ds[:-1])):
        return False
    # 未改动的接缝用于检查曲率，入口前的原线可在区外。
    points = points[moving]
    if np.any(_box_offset(points, region) > -margin):
        return False
    for b in buildings:
        gap = np.maximum(0., _box_offset(points, b))
        if np.any(np.linalg.norm(gap, axis=1) < margin):
            return False
    return True


def _ramp(t):
    """五次过渡，首尾的位移一阶、二阶导数均为零。"""
    x = np.clip(t, 0., 1.)
    return x**3 * (10.-15.*x+6.*x**2)


def _bypass(route, hits, first_m, xy, radii, half, region, buildings, parked, refine):
    # 相邻的挡路物共用一次侧移。法向固定在遇障处，避免路线直弯连接处产生折线。
    rows, cols = np.nonzero(hits)
    arc, path = route.arc, route.points
    cut = np.flatnonzero(np.diff(arc[rows]) > 10.)
    if cut.size:
        rows, cols = rows[:cut[0]+1], cols[:cut[0]+1]
    nearest = np.argmin(np.linalg.norm(path[rows]-xy[cols], axis=1))
    i, k = rows[nearest], cols[nearest]
    dx, dy = _direction(path)[i]
    normal = np.array([-dy, dx])
    lateral = float((xy[k]-path[i]) @ normal)
    margin = math.hypot(*half)+.45
    left, right = arc[rows[0]], arc[rows[-1]]
    if left <= first_m or right >= route.length_m:
        raise DetourUnavailable("前方固定障碍距主车或终点过近，无法绕行回线")
    # 在弯道内直接叠加横向加速度容易超出转向能力。备选方案是连同相邻
    # 两段圆弧一起平移，在进弯前完成变线，出弯后再回到原巡检线。
    spans = [(left, right)]
    turn = arc[1:-1][np.linalg.norm(np.diff(route.direction, axis=0), axis=1) > .012]
    for part in np.split(turn, np.where(np.diff(turn) > 12.)[0]+1):
        group = np.asarray(part)
        if group.size and group[0]-right < 10 and left-group[-1] < 10:
            spans.append((min(left, group[0]-.5), max(right, group[-1]+.5)))
    spans.append((min(left+1.8, arc[i]), max(right-1.8, arc[i])))
    # 车身转弯时的实际朝向会偏离曲线切线，给所绕目标单独增加余量。
    desired = radii.copy()
    near_bend = np.any((turn > left-1.) & (turn < right+1.))
    desired[cols] += .60 if near_bend else .30

    # 先尝试较小侧移。车身扫过障碍时保持偏移，随后平滑回到原巡检线。
    # 复核时车辆已经停稳，可多试几组平移量和过渡长度，所有方案沿用相同净空和曲率要求。
    offsets = (0., .55, .85, 1.15)
    widths = (10., 13., 16.)
    if refine:
        offsets += (.30, .70, 1., 1.45)
        widths += (8., 11.5, 14.5, 19.)
    options = sorted((radii[k]+half[1]+.35+extra+sign*lateral, sign)
                     for sign in (-1, 1) for extra in offsets)
    for offset, sign in options:
        if not 0 < offset <= 4.6:
            continue
        for (begin, finish), width in product(spans, widths):
            start, end = max(first_m, begin-width), min(route.length_m, finish+width)
            if begin <= start or finish >= end:
                continue
            factor = _ramp((arc-start)/(begin-start))*_ramp((end-arc)/(end-finish))
            shifted = path + factor[:, None]*(sign*offset*normal)
            low = max(0, int(arc.searchsorted(start))-2)
            high = min(len(arc), int(arc.searchsorted(end))+2)
            section = shifted[low:high]
            if not _feasible(section, factor[low:high] > 0, region, buildings, margin):
                continue
            if _collision(section, xy, desired, half).any():
                continue
            if len(parked) and _collision(section, parked, 2.95, half).any():
                continue
            return RouteTracker(shifted)
    raise DetourUnavailable("固定障碍两侧缺少可平滑绕行的净空")


def detour(points, progress_m, fixed, region, buildings, car, parked=(), *, horizon_m=math.inf, refine=False):
    """无需改变时返回原对象。净空不足时抛出 DetourUnavailable，由控制端刹停复核。"""
    if not fixed:
        return points
    route = RouteTracker(points, progress_m)
    half = np.array([car.length, car.width]) / 2
    xy = np.asarray([item["xy"] for item in fixed], dtype=float)
    radii = np.array([RADIUS.get(item["kind"], math.nan) for item in fixed])
    parked = np.asarray(parked, dtype=float)
    if (xy.shape != (len(fixed), 2) or not np.isfinite(xy).all()
            or not np.isfinite(radii).all() or not np.isfinite(parked).all()
            or not np.isfinite(half).all() or min(half) <= 0):
        raise ValueError("固定障碍位置或车辆参数异常")
    # 常规巡检线每 0.4 米采样一次。稀疏折线先补点，避免跨过障碍。
    if route.ds.max() > 1.5*STEP_M:
        dense = [route.points[0]]
        for i, ds in enumerate(route.ds):
            count = math.ceil(ds/STEP_M)
            dense.extend(np.linspace(route.points[i], route.points[i+1], count+1)[1:])
        route = RouteTracker(dense)
    margin = math.hypot(*half)+.45
    inside = np.all(_box_offset(route.points, region) <= -margin, axis=1)
    # 入口未完全进入功能区时不横向偏移，以免与牌杆或区界冲突。
    first_m = max(progress_m+.8, float(route.arc[np.argmax(inside)]))
    pending = math.inf
    while True:
        hits = _collision(route.points, xy, radii, half)
        hits[route.arc < progress_m] = False
        count = np.count_nonzero(hits)
        # 入口阶段后半程仍在重规划。只为近期冲突改线，避让段本身仍需完整检查。
        if not hits[route.arc <= progress_m+horizon_m].any():
            return points if pending == math.inf else list(map(tuple, route.points.tolist()))
        if count >= pending:
            raise DetourUnavailable("未能消除所有固定障碍冲突")
        pending = count
        route = _bypass(route, hits, first_m, xy, radii, half, region, buildings, parked, refine)
