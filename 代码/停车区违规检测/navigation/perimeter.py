"""沿停车区和禁停区的共同外缘巡检一圈。坐标为主车中心，航向逆时针为正。"""
from __future__ import annotations

import math

import numpy as np
import shapely

from . import settings as cfg
from .connector import direct, sample_segments, search
from .site import Size, inspection_bounds, path_gap, pose_of


def _ring(envelope, offset):
    """外接矩形的四边由相切的四分之一圆连接。窄边不足时两段圆弧直接相接。"""
    a, b, c = np.asarray(envelope.exterior.coords)[:3]
    radius = cfg.TURN_RADIUS_M
    u = (b - a) / math.dist(a, b)
    left = np.array([-u[1], u[0]])
    length = max(0., math.dist(a, b) + 2 * (offset - radius))
    width = max(0., math.dist(b, c) + 2 * (offset - radius))
    start = (a + c) / 2 - u * (length / 2) - left * (width / 2 + radius)
    turn = (radius * math.pi / 2, 1 / radius)
    segments = [(length, 0), turn, (width, 0), turn] * 2
    return sample_segments((*start, math.atan2(u[1], u[0])), segments)[:-1, :3]


def _join(start, ring, size, forbidden):
    """约每米选一个接入点，比较两种绕行方向。先尝试短圆弧，受阻再搜索。"""
    distance = np.linalg.norm(ring[:, :2] - start[:2], axis=1)
    indices = set(range(0, len(ring), max(1, round(1 / cfg.PATH_STEP_M))))
    indices.add(int(distance.argmin()))
    options = []
    for i in indices:
        x, y, yaw = ring[i]
        for step, angle in ((1, yaw), (-1, yaw + math.pi)):
            delta = abs(math.remainder(angle - start[2], math.tau))
            lower = max(distance[i], cfg.TURN_RADIUS_M * delta)
            options.append((lower, i, step, (x, y, angle)))
    options.sort()
    best, cost = None, math.inf
    for lower, i, step, goal in options:
        if lower >= cost:
            break
        path = direct(start, goal, size, forbidden)
        if path is not None:
            length = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum()
            if length < cost:
                best, cost = (path, i, step), length
    if best is not None:
        return best
    for _, i, step, goal in options[:cfg.MAX_CONNECTIONS]:
        path = search(start, goal, size, forbidden)
        if path is not None:
            return path, i, step
    raise ValueError("无法从起点安全接入外圈")


def plan_loop(regions, sample, obstacles=()):
    """返回 [x, y, yaw] 序列，先接入再绕一周，终点回到接入点。

    使用公开区域、主车姿态及尺寸和可选的视觉障碍多边形。
    允许从错开的外角接入，仍避开两个区域、两区之间的缝隙和已知障碍。
    """
    envelope, forbidden = inspection_bounds(regions, obstacles)
    start = pose_of(sample["pose_gnss"])
    size = Size.of(sample["main_vehicle"])
    bounds = shapely.total_bounds([forbidden, shapely.Point(start[:2])])
    if max(bounds[2:] - bounds[:2]) > 2000:
        raise ValueError("巡检范围过大，请核对坐标")
    shapely.prepare(forbidden)
    if not path_gap(np.array([start]), size, forbidden, planning=True):
        raise ValueError("起点车身净空不足")

    # 外沿有车或圆角切得过近时逐步外移，选用最近的可通过外圈。
    for extra in (0., 0.5, 1., 1.5, 2., 3., 4.):
        ring = _ring(envelope, cfg.LANE_OFFSET_M + extra)
        if path_gap(ring, size, forbidden, planning=True) == len(ring):
            break
    else:
        raise ValueError("外圈受阻，无法绕行一周")
    entry, i, step = _join(start, ring, size, forbidden)
    loop = ring[(i + step * np.arange(1, len(ring) + 1)) % len(ring)]
    if step == -1:
        loop[:, 2] += math.pi
    route = np.vstack((entry, loop))
    route[:, 2] = np.unwrap(route[:, 2])
    if path_gap(route, size, forbidden, planning=True) != len(route):
        raise ValueError("外圈接入处车身净空不足")
    return route.tolist()
