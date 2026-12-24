"""从尚未走过的路线中选择互补的车门和车身视角，所有坐标均为世界米。"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import shapely

from perception.settings import CAR_WIDTH
from . import settings as cfg


# 远车仍值得从相互独立的方向观察车身。这里只决定采样，不放宽最终判违门槛。
SIDE_VIEW_M = 15.
MAX_VIEW_M = 30.


@dataclass(frozen=True)
class View:
    index: int
    target: tuple[float, float]
    camera: str
    side: float
    score: float
    far: bool


def clear_sight(origins, target, cars, obstacles):
    """相机到目标的视线。其它车辆按最小车宽遮挡，不将停车区域本身视作障碍。"""
    rays = target - origins
    length2 = np.maximum(np.sum(rays*rays, axis=1), .01)
    visible = np.ones(len(origins), bool)
    for car in cars:
        if math.dist(car, target) < 1.5:
            continue
        v = car - target
        t = -(rays @ v) / length2
        miss2 = v @ v - t*t*length2
        visible &= ~((t > 0.) & (t < 1.) & (miss2 < (.6*CAR_WIDTH)**2))
    if obstacles is not None and not obstacles.is_empty and visible.any():
        segments = np.stack([origins, np.broadcast_to(target, origins.shape)], axis=1)
        visible &= ~shapely.intersects(obstacles, shapely.linestrings(segments))
    return visible


def select_views(points, arc, bends, targets, front, rear, *, station=0., pending=(),
                 obstacles=None, previous=(), lateral=1.09, edge_ratio=123.168/320):
    """以实际相机偏移评估可见性，返回按路线下标排列的观察窗中心。

    edge_ratio 为焦距除以可用半幅宽度。pending 可先于新的地图快照到达。
    前后机斜拍优先读门字，远车额外选择侧向最近点和另一方向的定位视角。
    """
    pending = [tuple(map(float, p)) for p in pending if all(map(math.isfinite, p))]
    centers = pending.copy()
    for p in targets:
        if all(map(math.isfinite, p)) and all(math.dist(p, q) >= 1.5 for q in centers):
            centers.append(tuple(map(float, p)))
    if not centers or not math.isfinite(station) or len(arc) < 2:
        return []

    arc = np.asarray(arc)
    valid = arc >= station
    valid[-1] = False
    valid[:-1] &= ~np.asarray(bends[:len(arc)-1], dtype=bool)
    ids = np.flatnonzero(valid)
    if not len(ids):
        return []
    poses = np.asarray(points)[ids]
    ca, sa = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    forward, left = np.column_stack((ca, sa)), np.column_stack((-sa, ca))
    cars = np.asarray(centers)
    views = []
    for n, target in enumerate(cars):
        delta = target - poses[:, :2]
        along = np.sum(delta*forward, axis=1)
        cross = np.sum(delta*left, axis=1)
        side = abs(cross)
        eligible = (side > 2.5) & (side < MAX_VIEW_M)
        prior = [r for r in previous if not r.get("cancelled") and math.dist(r["target"], target) < 1.5]
        weight = (1.5 if n < len(pending) else 1.) / (1. + .4*len(prior))
        selected = []

        def best_view(camera, valid_mask, error, axis, offset, *, other_direction=False):
            pick = np.flatnonzero(eligible & valid_mask)
            if not len(pick):
                return
            origins = poses[pick, :2] + axis[pick]*offset
            rays = target - origins
            distances = np.linalg.norm(rays, axis=1)
            bearings = rays / np.maximum(.01, distances[:, None])
            good = (distances <= MAX_VIEW_M) & clear_sight(origins, target, cars, obstacles)
            if other_direction:
                # 避免与上一条侧向视线近乎共线，保留适于交叉定位的基线。
                good &= abs(bearings @ selected[-1][1]) < .7
            if not good.any():
                return
            # 同距离时偏向窗口中央，降低极斜、即将裁边的视角权重。
            quality = weight / ((1. + (error[pick]/1.25)**2) * np.maximum(5., distances))
            for shot in prior:
                # 同一方向的相邻重复补拍价值低。绕到另一边后，同机位仍可获得新视角。
                if "from_m" in shot:
                    quality[abs(arc[ids[pick]]-shot["from_m"]) < 2*cfg.VIEW_WINDOW_M] *= .25
            k = int(np.argmax(np.where(good, quality, -1.)))
            i = pick[k]
            name = camera or ("left" if cross[i] > 0 else "right")
            view = View(int(ids[i]), centers[n], name, float(side[i]), float(quality[k]),
                        bool(side[i] >= SIDE_VIEW_M))
            selected.append((view, bearings[k], distances[k]))

        # 仅瞄准车心会让车门编号贴边甚至截断。相机水平视场边缘再为门字留出余量。
        ideal = max(.42, edge_ratio)*side + .65
        for name, pos, sign in (("front", front, 1.), ("rear", rear, -1.)):
            depth = sign*(along-pos)
            error = abs(depth-ideal)
            visible = (depth >= edge_ratio*side+.45) & (error < 1.6) & (side < 20.)
            best_view(name, visible, error, forward, pos)

        # 优先侧向正视，遇遮挡时可向前、向后挪动观察位置。
        side_mask = abs(along) < np.minimum(5., .45*side)
        if selected:
            # 车身斜拍时的横距可能比相机距离短数米。只按真实相机距离决定是否还需侧视。
            if min(d for _, _, d in selected) < SIDE_VIEW_M:
                views.extend(v for v, _, _ in selected)
                continue
            # 斜拍距离超过近景阈值时，即使横距略小于阈值，正侧方仍可能提供近景。
            # 让侧机参与距离和遮挡比较，避免把临界距离的可见目标误记为漏扫。
        count = len(selected)
        offsets = left*np.sign(cross)[:, None]
        best_view(None, side_mask, abs(along)*.35, offsets, lateral)
        if len(selected) > count and selected[-1][0].far:
            best_view(None, side_mask, abs(along)*.35, offsets, lateral, other_direction=True)
        views.extend(v for v, _, _ in selected)
    return sorted(views, key=lambda v: v.index)
