"""二维占用地图：四路视觉障碍 + 本轮已知条件（楼体/车位/区域/平台障碍）融合成栅格。

坐标系与规划器一致，为当前任务园区局部坐标（Campus 局部系，单位 m）。地图以主车为中心，
覆盖 MAP_RADIUS_M 半径。图层：
    0 UNKNOWN  未知或行驶域外
    1 FREE     可通行地面（含期望净距）
    2 STATIC   本轮已知静态条件：楼体、车位、区域等（campus.blocked）
    3 VISUAL   四路视觉已确认/待确认障碍形状（含测距误差与安全膨胀）
    4 PLATFORM 平台上报的动态障碍物
净距场 clearance 为每个自由格到最近非自由格的距离（米），用于 A* 的净距代价。
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import shapely

import config

UNKNOWN, FREE, STATIC, VISUAL, PLATFORM = 0, 1, 2, 3, 4
_COLORS = {
    UNKNOWN: (28, 22, 18), FREE: (58, 74, 58), STATIC: (130, 130, 130),
    VISUAL: (40, 40, 230), PLATFORM: (0, 165, 255),
}


def _union(shapes):
    items = [s for s in shapes if s is not None and not s.is_empty]
    if not items:
        return None
    return shapely.union_all(items) if len(items) > 1 else items[0]


class WorldMap:
    def __init__(self, campus, pose_local, *, visual=(), platform=(),
                 resolution=None, radius=None, clearance_pref=None):
        self.resolution = float(resolution or config.MAP_RESOLUTION_M)
        self.radius = float(config.MAP_RADIUS_M if radius is None else radius)
        self.clearance_pref = float(config.PLANNER_CLEARANCE_PREF_M if clearance_pref is None else clearance_pref)
        res = self.resolution
        n = int(math.ceil(2 * self.radius / res))
        if n % 2:
            n += 1
        self.size = n
        cx, cy = float(pose_local[0]), float(pose_local[1])
        x0 = cx - n // 2 * res
        y0 = cy - n // 2 * res
        self.origin = (x0, y0)  # 左上角栅格左下角坐标，格心在 (x0+(i+0.5)*res)
        xs = x0 + (np.arange(n) + 0.5) * res
        ys = y0 + (np.arange(n) + 0.5) * res
        xx, yy = np.meshgrid(xs, ys)
        grid = np.zeros((n, n), np.uint8)

        drive = getattr(campus, "geometry", None)
        if drive is not None and not drive.is_empty:
            grid[shapely.contains_xy(drive, xx, yy)] = FREE
        blocked = getattr(campus, "blocked", None)
        if blocked is not None and not blocked.is_empty:
            grid[shapely.intersects_xy(blocked, xx, yy)] = STATIC
        platform_union = _union(platform)
        if platform_union is not None:
            grid[shapely.intersects_xy(platform_union, xx, yy)] = PLATFORM
        visual_union = _union(visual)
        if visual_union is not None:
            grid[shapely.intersects_xy(visual_union, xx, yy)] = VISUAL
        self.grid = grid

        free = (grid == FREE).astype(np.uint8)
        self.clearance = (cv2.distanceTransform(free, cv2.DIST_L2, 5) * res).astype(np.float32)
        near = np.clip(1.0 - self.clearance / max(res, self.clearance_pref), 0.0, 1.0)
        self.penalty = (near ** 2).astype(np.float32)

    def index(self, x, y):
        """把园区局部坐标换算为栅格行列；域外返回 None。"""
        i = int(math.floor((x - self.origin[0]) / self.resolution))
        j = int(math.floor((y - self.origin[1]) / self.resolution))
        if 0 <= j < self.size and 0 <= i < self.size:
            return j, i
        return None

    def clearance_at(self, points):
        """输入 (N,2) 园区局部坐标，返回对应净距（米）；域外记 0。"""
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        out = np.zeros(len(pts), np.float32)
        for k, (x, y) in enumerate(pts):
            ij = self.index(x, y)
            if ij is not None:
                out[k] = self.clearance[ij]
        return out

    def summary(self):
        counts = {name: int(np.count_nonzero(self.grid == code))
                  for name, code in (("unknown", UNKNOWN), ("free", FREE), ("static", STATIC),
                                     ("visual", VISUAL), ("platform", PLATFORM))}
        return {"resolution_m": self.resolution, "radius_m": self.radius, "size": self.size,
                "origin": list(self.origin), "cells": counts}

    def render(self, pose_local=None):
        canvas = np.zeros((self.size, self.size, 3), np.uint8)
        for code, color in _COLORS.items():
            canvas[self.grid == code] = color
        # 自由格叠加净距亮度，便于观察通道中心。
        free = self.grid == FREE
        shade = np.clip(self.clearance / max(self.resolution, self.clearance_pref), 0, 1)
        canvas[free] = np.stack([58 + 60 * shade, 74 + 70 * shade, 58 + 40 * shade], -1)[free].astype(np.uint8)
        if pose_local is not None:
            ij = self.index(pose_local[0], pose_local[1])
            if ij is not None:
                cv2.circle(canvas, (ij[1], ij[0]), 4, (255, 255, 255), -1)
                heading = pose_local[2] if len(pose_local) > 2 else 0.0
                tip = (int(round(ij[1] + 10 * math.sin(heading))), int(round(ij[0] - 10 * math.cos(heading))))
                cv2.line(canvas, (ij[1], ij[0]), tip, (255, 255, 255), 2)
        # 图像 y 轴向下对应园区局部 y 向上：翻转后保存。
        return cv2.flip(canvas, 0)

    def save(self, path, pose_local=None):
        ok, encoded = cv2.imencode(".png", self.render(pose_local))
        if ok:
            encoded.tofile(str(path))
