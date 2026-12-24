"""停车场坐标、矩形和整车轨迹净空。统一使用世界坐标及逆时针数学角。"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import shapely

from . import settings as cfg


def pose_of(record):
    values = record.get("pos_x"), record.get("pos_y"), record.get("ori_z")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        raise ValueError("对象位置或朝向无效")
    return values[0], values[1], math.remainder(-math.radians(values[2]), math.tau)


@dataclass(frozen=True)
class Size:
    length: float
    width: float

    @classmethod
    def of(cls, record):
        dims = record.get("length"), record.get("width")
        if not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in dims):
            raise ValueError("车身或区域尺寸无效")
        return cls(*dims)

    @property
    def radius(self):
        return math.hypot(self.length, self.width) * 0.5

    def corners(self, poses):
        poses = np.asarray(poses, dtype=float)
        yaw = poses[:, 2]
        axis = np.column_stack((np.cos(yaw), np.sin(yaw)))
        a = axis * (0.5 * self.length)
        b = np.column_stack((-axis[:, 1], axis[:, 0])) * (0.5 * self.width)
        return poses[:, None, :2] + np.stack((a+b, -a+b, -a-b, a-b), axis=1)


def region_shape(record):
    return shapely.Polygon(Size.of(record).corners([pose_of(record)])[0])


def visual_shapes(obstacles):
    shapes = []
    for poly in obstacles:
        coords = np.asarray(poly, dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < 3 or not np.isfinite(coords).all():
            raise ValueError("障碍轮廓格式无效")
        geom = shapely.Polygon(coords)
        if not geom.is_valid or geom.area <= 0:
            raise ValueError("障碍轮廓无效")
        shapes.append(geom)
    return shapes


def inspection_bounds(regions, obstacles=()):
    """矩形决定外圈四边。两区的凸包封住中间通道，保留错开的外角空地。"""
    shapes = [region_shape(r) for r in regions if r.get("type") in (0, 1)]
    if not shapes:
        raise ValueError("缺少停车区或禁停区")
    zones = shapely.union_all(shapes)
    envelope = shapely.minimum_rotated_rectangle(zones)
    forbidden = shapely.union_all([zones.convex_hull, *visual_shapes(obstacles)])
    return envelope, forbidden


def path_gap(points, size, forbidden, *, planning=False):
    """返回首次侵入预留净空的采样点序号，没有侵入时返回点数。
    对相邻采样之间可能的最大角点位移增加半步保护量。
    """
    if forbidden.is_empty:
        return len(points)
    pad = cfg.BODY_MARGIN_M + cfg.PATH_STEP_M * 0.5 * (1 + size.radius / cfg.TURN_RADIUS_M)
    if planning:
        pad += cfg.TRACKING_MARGIN_M
    boxes = shapely.polygons(size.corners(points))
    hit = np.flatnonzero(shapely.dwithin(forbidden, boxes, pad))
    return int(hit[0]) if hit.size else len(points)
