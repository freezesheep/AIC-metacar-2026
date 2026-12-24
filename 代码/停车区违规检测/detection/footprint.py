"""多视角车身外接矩形拟合。输入只使用世界坐标和车身左右边缘视线。"""

import math

import numpy as np
from shapely import Point

from perception.settings import CAR_LENGTH, CAR_WIDTH, MAX_OBJECT_RANGE
from .violation import Rect, classify, vertices


def _edges(car, center, max_range=MAX_OBJECT_RANGE):
    """取指定范围内未被画面边缘截断的轮廓，重复图像不增加权重。"""
    views, seen = [], set()
    for view in car.get("silhouettes") or car.get("views", ()):
        if (view.get("truncated") or view.get("origin") is None
                or view.get("bearing_edges") is None):
            continue
        pos = np.asarray(view["origin"][:2], float)
        edges = np.asarray(view["bearing_edges"], float)
        if pos.shape != (2,) or edges.shape != (2,) or not np.isfinite(edges).all():
            continue
        dist = np.linalg.norm(center-pos)
        if not 1.0 < dist <= max_range:
            continue
        key = view.get("file") or (*pos, *edges)
        if key in seen:
            continue
        seen.add(key)
        # 一对切线应从左右两侧夹住车心，且只保留朝向车心的射线。
        along = np.stack([np.cos(edges), np.sin(edges)], axis=1)
        normals = np.column_stack([-along[:, 1], along[:, 0]])
        sides = normals @ (pos-center)
        if sides[0]*sides[1] < 0 and np.all(along @ (center-pos) > 0):
            views.append((normals*np.sign(sides[:, None]), abs(sides), (pos-center)/dist))
    return views


def _fit(center, views):
    # 至少四个视点，不能只是几乎相同或相反的观察方向。
    if len(views) < 4:
        return None
    normals, offsets, directions = map(np.vstack, zip(*views))
    if np.linalg.eigvalsh(directions.T @ directions / len(views))[0] < 0.035:
        return None
    y = offsets.ravel()
    prior = np.array([0., 0., CAR_LENGTH/2, CAR_WIDTH/2])
    best, loss = None, math.inf
    # 给定车轴方向 u、v 后，矩形支撑距离为 a|n·u| + b|n·v|。
    # 对每个候选朝向同时解车心修正量和两条半边长。异常框按残差降权。
    for deg in range(180):
        angle = math.radians(deg)
        c, s = math.cos(angle), math.sin(angle)
        design = np.column_stack((normals, abs(normals @ [[c, -s], [s, c]])))
        w = np.ones_like(y)
        ridge = .005 * len(y)
        for _ in range(4):
            lhs = design.T*w
            fit = np.linalg.solve(lhs@design + ridge*np.eye(4), lhs@y + ridge*prior)
            residual = abs(design@fit - y)
            # 0.15 m 对应焦距约 124 px、距离 10 至 17 m 时的 1 至 2 像素。
            w = .15 / np.maximum(residual, .15)
        dx, dy, length, width = fit * [1, 1, 2, 2]
        if not (2.8 <= length <= 6.2 and 1.2 <= width <= 2.6 and math.hypot(dx, dy) < .85):
            continue
        err = np.minimum(residual, .45).mean()
        if err < loss:
            loss = err
            # 车身圆角、遮挡容易低估矩形宽度。低于小客车保守下限时扩大误差带。
            extra = max(0., 1.55-width)/2
            rect = Rect(center[0]+dx, center[1]+dy, length, max(1.55, width), angle)
            best = rect, float(np.median(residual)), extra
    return best if loss < .32 else None


def distant_outline(center, views):
    """远处车辆还需独立通过双侧切线拟合。无可靠朝向时不能用默认矩形代替。"""
    from . import settings as cfg

    edges = _edges(dict(silhouettes=views), center, cfg.DISTANT_RANGE_M)
    if len(edges) < cfg.DISTANT_MIN_TIMES:
        return None
    fit = _fit(center, edges)
    if fit is None or fit[1] > cfg.DISTANT_FIT_ERROR_M:
        return None
    rect, residual, extra = fit
    return dict(x=float(rect.x), y=float(rect.y), length=float(rect.length), width=float(rect.width),
                heading=rect.heading, residual=residual, extra=float(extra), views=len(edges))


def estimate(car, regions, slots):
    """返回近似车身、判定与误差带。朝向为世界坐标逆时针角，前后等价。"""
    center = np.asarray(car["center"], float)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("车心坐标无效")
    regions, slots = list(regions), list(slots)
    distant = car.get("distant_outline")
    if distant:
        rect = Rect(*(distant[k] for k in ("x", "y", "length", "width", "heading")))
        fit = rect, distant["residual"], distant["extra"]
        view_count = distant["views"]
    else:
        views = _edges(car, center)
        fit = _fit(center, views)
        view_count = len(views)
    if fit is not None:
        rect, residual, extra = fit
        # 即使多帧一致也保留 8 cm 的标定和车身圆角余量。
        error = float(max(.08, residual) + extra)
        if distant:
            error = max(error, .40)
    else:
        # 方向不充分时先沿最近车位摆放示意轮廓，仅凭先验不判断压线。
        slot = min((Rect.region(z) for z in slots if z["type"] == 0),
                   key=lambda r: math.dist((r.x, r.y), center), default=None)
        rect = Rect(*center, CAR_LENGTH, CAR_WIDTH, slot.heading if slot else 0.)
        residual, error = None, .65
    poly = rect.shape()
    result = classify(poly, regions, slots=slots, uncertainty=error)
    if fit is None and not any(r["type"] == 1 and
                               Rect.region(r).shape().buffer(-error).covers(Point(center))
                               for r in regions):
        result.update(status="uncertain", reasons=["车身多视角不足"])
    result.update(polygon=vertices(poly), uncertainty_m=round(error, 4),
                  body_center=[float(rect.x), float(rect.y)],
                  length_m=round(float(rect.length), 3), width_m=round(float(rect.width), 3),
                  heading_deg=round(math.degrees(rect.heading) % 180, 2),
                  fit_views=view_count, fit_residual_m=residual,
                  footprint_source="silhouettes" if fit else "prior")
    return result

