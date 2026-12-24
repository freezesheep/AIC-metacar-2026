"""本轮已观测的通行段。只影响选路代价，不把历史车流加入固定障碍图。"""
from __future__ import annotations

import math
import numpy as np
import shapely

from perception.settings import CAR_WIDTH
from . import settings as cfg


class Corridors:
    def __init__(self):
        self.segments = []
        self.anchors = {}
        self._geometry = None
        self.version = 0

    def update(self, histories, now):
        before = len(self.segments)
        self.segments = [s for s in self.segments if now-s[0] < cfg.LANE_MEMORY_S]
        changed = before != len(self.segments)
        self.anchors = {k: p for k, p in self.anchors.items() if k in histories}
        for key, history in histories.items():
            h = history[-1]
            if h.kind != "vehicle" or len(history) < 3:
                continue
            a = self.anchors.setdefault(key, history[0])
            dt = h.seen_s-a.seen_s
            length = math.hypot(h.x-a.x, h.y-a.y)
            if dt < .3 or length < 1.2:
                continue
            self.anchors[key] = h
            # 要求实测位移与运动方向一致，绝不把相机切换的跳点连成车道。
            if dt > 2. or length > 6.*dt or any(
                    (h.x-a.x)*p.vx+(h.y-a.y)*p.vy < .65*length*math.hypot(p.vx, p.vy)
                    for p in (a, h)):
                continue
            self.segments.append((h.seen_s, ((a.x, a.y), (h.x, h.y))))
            changed = True
        if changed:
            self._geometry = None
            self.version += 1

    def cost(self, points, size):
        if not self.segments or not len(points):
            return 0.
        if self._geometry is None:
            self._geometry = shapely.MultiLineString([line for _, line in self.segments])
            shapely.prepare(self._geometry)
        # 穿过通道一次的代价较小，沿来车路径行驶及在通道里驻车的代价较大。
        idx = np.unique(np.r_[np.arange(0, len(points), 6), len(points)-1])
        poses = points[idx]
        hit = shapely.dwithin(self._geometry, shapely.polygons(size.corners(poses)),
                              .5*CAR_WIDTH+cfg.BODY_MARGIN_M)
        distance = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1)
        return float(.35*distance[hit[1:]].sum()+3.*hit[-1])
