"""只在巡检长直段向已观测的远车靠近。原始路径的站距和采样下标保持不变。"""
from __future__ import annotations

import numpy as np
import shapely

from . import settings as cfg
from .site import path_gap
from .viewpoints import MAX_VIEW_M, SIDE_VIEW_M, clear_sight


def _profile(s, start, stop, ramp):
    """五次平滑过渡，接回直线时横移、斜率和二阶导数均为零。"""
    t = np.clip(np.minimum(s-start, stop-s) / ramp, 0., 1.)
    value = t**3 * (10 + t*(-15 + 6*t))
    slope = 30*t**2*(1-t)**2 / ramp
    return value, np.where(s < (start+stop)/2, slope, -slope)


def _choices(xy, along, side, eligible, lo, hi, tangent, pending, obstacles):
    """比较左右两侧尚能看清的车，优先兼顾待核车、远车以及同一段可见的多个目标。"""
    groups = [[], []]
    weight = [0., 0.]
    normal = np.array([-tangent[1], tangent[0]])
    for k in np.flatnonzero(eligible):
        distance = abs(side[k])
        # 在靠近前先检查侧视和两个斜视方向。切线坐标为相机位置。
        u = along[k] + np.array([-1., 0., 1.])*(.42*distance + .65)
        u = u[(u >= lo) & (u <= hi)]
        if not len(u):
            continue
        origins = xy[k] - side[k]*normal + (u - along[k])[:, None]*tangent
        if not clear_sight(origins, xy[k], xy, obstacles).any():
            continue
        group = int(side[k] < 0)
        groups[group].append(k)
        priority = 2. if distance >= SIDE_VIEW_M else 1.
        if len(pending) and np.any(np.linalg.norm(pending-xy[k], axis=1) < 1.5):
            priority += 3.
        weight[group] += priority
    return groups[int(weight[1] > weight[0])]


def adjust(path, station, targets, size, forbidden, *, pending=(), obstacles=None, zones=None,
           parking_rows=None):
    """给一条即将驶入或正在行驶的长直段生成候选路线，无可行调整时返回原路线。

    path 必须是原始 [x, y, 逆时针弧度] 序列，station 用原始累计距离。
    调用方接受调整后应锁定当前直段，弯道后才考虑下一段，不叠加横移。
    """
    path = np.asarray(path, dtype=float)
    result = path.copy()
    xy = np.asarray(list(targets), dtype=float)
    area = forbidden if zones is None else zones
    if not xy.size or len(path) < 3 or area.is_empty:
        return result
    xy = xy[np.isfinite(xy).all(axis=1)]
    if not len(xy) or not np.isfinite(station) or station < 0:
        return result
    pending = np.asarray(list(pending), dtype=float)
    keep_out = None

    ds = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
    arc = np.r_[0., np.cumsum(ds)]
    straight = (np.abs(np.diff(np.unwrap(path[:, 2]))) < 1e-7) & (ds > 0)
    edges = np.flatnonzero(np.diff(np.r_[False, straight, False]))
    for i, j in edges.reshape(-1, 2):
        if arc[i] > station + 2*cfg.TURN_RADIUS_M:
            break
        # 不改已进入跟踪控制器前视窗口的点，离开圆弧后以及下次转弯前保持直行。
        lo = max(station + cfg.MAX_LOOKAHEAD_M, arc[i] + cfg.TURN_EXIT_HOLD_M)
        hi = arc[j] - .5*cfg.TURN_EXIT_HOLD_M
        min_ramp = 1.10 * cfg.TURN_RADIUS_M
        if hi-lo < 2*min_ramp:
            continue
        tangent = np.array([np.cos(path[i, 2]), np.sin(path[i, 2])])
        normal = np.array([-tangent[1], tangent[0]])
        rel = xy - path[i, :2]
        along = arc[i] + rel @ tangent
        side = rel @ normal
        # 近景计数半径不限制观察规划。远处有稳定提示时也要尝试改善观测距离。
        eligible = ((along >= lo+.65*min_ramp) & (along <= hi-.65*min_ramp)
                    & (abs(side) >= 7.0) & (abs(side) <= MAX_VIEW_M)
                    & shapely.intersects_xy(area, xy[:, 0], xy[:, 1]))
        if not eligible.any():
            continue
        chosen = _choices(xy, along, side, eligible, lo, hi, tangent, pending, obstacles)
        if not chosen:
            continue
        direction = np.sign(side[chosen[0]])
        # 远车或未定号目标可利用更长的直段渐进靠近。短段按曲率主动收窄。
        desired = min(1.65, .28 + .18*(abs(side[chosen]).max()-7.))
        ramp = min(.5*(hi-lo), max(min_ramp, np.sqrt(desired*5.78*cfg.TURN_RADIUS_M/.8)))
        # 按车身长度估计前后相机安装偏移，尽量让两个拍摄窗口都处于匀向段。
        oblique = .42 * abs(side[chosen]) + .65
        front = np.min(along[chosen] - oblique) - .35*size.length
        rear = np.max(along[chosen] + oblique) + .45*size.length
        start = max(lo, front - ramp - .5)
        stop = min(hi, rear + ramp + .5)
        if stop-start < 2*ramp:
            continue

        # 五次曲线的最大二阶导数小于 5.78。按转弯半径再留出曲率裕量。
        shift = min(desired, .8*ramp*ramp/(5.78*cfg.TURN_RADIUS_M))
        a, b = np.searchsorted(arc, [start, stop])
        a = max(i, a-1)
        s = arc[a:b+1]
        if len(s) < 3 or np.max(np.diff(s)) > .5:
            continue
        # 加密净空检查以补偿横移后采样间距的增长，同时避让可能探出区域的车辆。
        stride = int(np.ceil(np.max(np.diff(s))/(.90*cfg.PATH_STEP_M)))
        dense = np.interp(np.arange(stride*(len(s)-1)+1)/stride, np.arange(len(s)), s)
        base = path[i, :2] + (dense-arc[i])[:, None]*tangent
        if not np.allclose(base[::stride], path[a:b+1, :2], atol=1e-5, rtol=0.):
            continue
        delta, slope = _profile(dense, start, stop, ramp)
        if keep_out is None:
            keep_out = shapely.union_all([forbidden, obstacles,
                                          *shapely.buffer(shapely.points(xy), size.radius)])
        # 从车位排外侧经过时，不为拍远车而挤占尚未看清的近车净空。
        # 已规划穿越车位排或避障的路线不受这个可选拍摄偏移限制。
        clearance = keep_out
        if parking_rows is not None and not parking_rows.is_empty:
            original = path[a:b+1]
            if path_gap(original, size, parking_rows, planning=True) == len(original):
                clearance = clearance.union(parking_rows)
        for scale in (1., .85, .70, .55, .40, .25):
            d = scale * shift * direction
            candidate = np.column_stack((base + d*delta[:, None]*normal,
                                         path[i, 2] + np.arctan(d*slope)))
            if path_gap(candidate, size, clearance, planning=True) == len(candidate):
                # 只替换横移段的内部采样，保留原始圆弧和前后接点。
                result[a+1:b] = candidate[::stride][1:-1]
                return result
    return result
