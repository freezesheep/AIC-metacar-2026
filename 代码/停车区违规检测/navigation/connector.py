"""复用文本导航工程的相切圆弧与航向栅格运动原语。所有接入都必须通过整车检查。"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
import shapely
from shapely.affinity import affine_transform

from . import settings as config
from .site import Size, path_gap

STEP = config.GRID_M
RAD = config.TURN_RADIUS_M
ANGLE = math.pi / 4


@dataclass
class Move:
    dx: int
    dy: int
    heading: int
    points: np.ndarray
    cost: float


def _integrate(x, y, yaw, length, curvature):
    if not curvature:
        return x + length * math.cos(yaw), y + length * math.sin(yaw), yaw
    end = yaw + length * curvature
    return (
        x + (math.sin(end) - math.sin(yaw)) / curvature,
        y + (math.cos(yaw) - math.cos(end)) / curvature,
        end,
    )


def sample_segments(pose, segments):
    """对相切的直线、圆弧按实际弧长采样，各段保持连续姿态。"""
    x, y, yaw = pose
    s = 0.0
    rows = [(x, y, yaw, s, 0)]
    for length, curvature in segments:
        if length <= 1e-9:
            continue  # 相切圆弧在浮点运算后可能只剩极短的直线
        n = math.ceil(length / config.PATH_STEP_M)
        for _ in range(n):
            step = length / n
            x, y, yaw = _integrate(x, y, yaw, step, curvature)
            s += step
            rows.append((x, y, yaw, s, curvature))
    return np.asarray(rows)


def tangent_segments(start, goal, lead, tail, first, last):
    """沿两转向圆的公切线连接两段弧。前后均留直线，弧度取正，曲率携带方向。"""
    r = config.TURN_RADIUS_M
    a, b = start[2], goal[2]
    x0 = start[0] + lead * math.cos(a) - first * r * math.sin(a)
    y0 = start[1] + lead * math.sin(a) + first * r * math.cos(a)
    x1 = goal[0] - tail * math.cos(b) - last * r * math.sin(b)
    y1 = goal[1] - tail * math.sin(b) + last * r * math.cos(b)
    dx, dy = x1 - x0, y1 - y0
    d = math.hypot(dx, dy)
    offset = (last - first) * r
    if d < abs(offset) or d < 1e-6:
        return None
    tangent = math.atan2(dy, dx) - math.asin(offset / d)
    sweep1 = first * math.remainder(tangent - a, math.tau)
    sweep2 = last * math.remainder(b - tangent, math.tau)
    if min(sweep1, sweep2) < -1e-6 or max(sweep1, sweep2) > math.radians(250):
        return None
    return (
        (lead, 0),
        (r * max(0, sweep1), first / r),
        (math.sqrt(d * d - offset * offset), 0),
        (r * max(0, sweep2), last / r),
        (tail, 0),
    )


def _shift(offset):
    """保持进出航向，用反向双圆弧横移。偏移较大时在两弧之间加公切线。"""
    distance = abs(offset)
    if distance < 1e-7:
        return 0.0, ()
    angle = math.acos(max(math.cos(ANGLE), 1 - distance / (2 * RAD)))
    straight = max(0.0, distance - 2 * RAD * (1 - math.cos(angle))) / math.sin(angle)
    along = 2 * RAD * math.sin(angle) + straight * math.cos(angle)
    k = math.copysign(1 / RAD, offset)
    return along, ((angle * RAD, k), (straight, 0.0), (angle * RAD, -k))


@lru_cache(maxsize=24)
def motion(heading, turn):
    """前进一格，或短直线、相切的 45° 圆弧、短直线。终点严格落回栅格。"""
    yaw = heading * ANGLE
    if turn:
        trim = RAD * math.tan(ANGLE / 2)
        a = STEP * math.ceil(trim / STEP) - trim
        b = STEP * math.sqrt(2) * math.ceil(trim / (STEP * math.sqrt(2))) - trim
        if heading % 2:
            a, b = b, a
        pieces = [(a, 0), (RAD * ANGLE, turn / RAD), (b, 0)]
    else:
        pieces = [(STEP * (math.sqrt(2) if heading % 2 else 1), 0)]
    points = []
    x = y = s = 0.0
    for length, curvature in pieces:
        n = math.ceil(length / config.PATH_STEP_M)
        for _ in range(n):
            x, y, yaw = _integrate(x, y, yaw, length / n, curvature)
            s += length / n
            points.append((x, y, yaw, s, curvature))
    dx, dy = round(x / STEP), round(y / STEP)
    if math.hypot(dx * STEP - x, dy * STEP - y) > 1e-6:
        raise RuntimeError("圆弧端点偏离栅格")
    return Move(dx, dy, (heading + turn) % 8, np.asarray(points), s + 1.5 * abs(turn))


@lru_cache(maxsize=96)
def _sweep_mask(size: Size, heading: int, turn: int):
    """每个方向只构建一次扫掠模板。相邻姿态矩形两两取凸包，保留弯道内侧空间。"""
    move = motion(heading, turn)
    poses = np.vstack(([0, 0, heading * ANGLE], move.points[:, :3]))
    corners = size.corners(poses) / STEP
    r = math.ceil(np.max(np.abs(corners)))
    mask = np.zeros((2*r+1, 2*r+1), np.uint8)
    pixels = np.rint(corners + r).astype(np.int32)
    for a, b in zip(pixels, pixels[1:]):
        cv2.fillConvexPoly(mask, cv2.convexHull(np.vstack((a,b))), 1)
    return mask


class _Grid:
    """仅在两个接点周围栅格化。按车身姿态判断窄通道能否通过。"""

    def __init__(self, forbidden, size, ex, ey):
        pad = math.ceil(2.6 * RAD / STEP)
        ix, iy = round(ex / STEP), round(ey / STEP)
        self.x0, self.y0 = min(ix, 0) - pad, min(iy, 0) - pad
        nx, ny = abs(ix) + 2*pad + 1, abs(iy) + 2*pad + 1
        if nx * ny > 1_000_000:
            raise ValueError("巡检范围过大，请核对区域位置")
        x, y = (np.arange(nx) + self.x0) * STEP, (np.arange(ny) + self.y0) * STEP
        # 像素化后再做连续轨迹净空复核。膨胀量包含取整误差。
        blocked = forbidden.buffer(config.BODY_MARGIN_M + config.TRACKING_MARGIN_M + STEP * 0.72)
        self.free = (~shapely.intersects_xy(blocked, x[None, :], y[:, None])).astype(np.uint8)
        self.size = size
        self._moves = {}

    def _options(self, h):
        if h not in self._moves:
            self._moves[h] = [
                (motion(h, t), cv2.erode(
                    self.free, _sweep_mask(self.size, h, t),
                    borderType=cv2.BORDER_CONSTANT, borderValue=0
                ))
                for t in (0, -1, 1)
            ]
        return self._moves[h]

    def connect(self, h, ex, ey, max_expansions=None):
        start = -self.x0, -self.y0, h
        end = round(ex/STEP)-self.x0, round(ey/STEP)-self.y0, 0
        costs = {start: 0.0}
        parent = {}
        queue = [(0.0, 0.0, start)]
        expanded = 0
        while queue:
            _, cost, node = heapq.heappop(queue)
            if cost > costs[node]:
                continue
            if node == end:
                break
            expanded += 1
            if expanded > (max_expansions or config.MAX_EXPANSIONS):
                return None
            i, j, heading = node
            for move, allowed in self._options(heading):
                if not allowed[j, i]:
                    continue
                nxt = i + move.dx, j + move.dy, move.heading
                g = cost + move.cost
                if g >= costs.get(nxt, math.inf) - 1e-9:
                    continue
                costs[nxt] = g
                parent[nxt] = node, move
                turns = min(nxt[2], 8 - nxt[2])
                d = STEP * math.hypot(nxt[0] - end[0], nxt[1] - end[1])
                # 加权 A* 优先返回可通行路径，不追求全局最短。
                estimate = max(d, turns * RAD * ANGLE) + 1.5 * turns
                heapq.heappush(queue, (g + 1.3 * estimate, g, nxt))
        else:
            return None
        chain = []
        while node != start:
            node, move = parent[node]
            chain.append(move)
        parts = [np.array([[0, 0, h * ANGLE, 0, 0]])]
        for move in reversed(chain):
            x, y, _, s, _ = parts[-1][-1]
            parts.append(move.points + [x, y, 0, s, 0])
        return np.vstack(parts)


def search(start, goal, size, forbidden, *, max_expansions=None):
    """沿目标航向建栅格，用小圆弧处理起点角度和末段亚格横向偏移。"""
    gx, gy, yaw = goal
    c, s = math.cos(yaw), math.sin(yaw)
    relative = start[2] - yaw
    h = round(relative / ANGLE) % 8
    delta = math.remainder(h * ANGLE - relative, math.tau)
    head = sample_segments(start, [(RAD * abs(delta), math.copysign(1/RAD, delta))])
    x, y = head[-1, :2]
    u, v = (gx-x)*c + (gy-y)*s, (gy-y)*c - (gx-x)*s
    ey = STEP * round(v / STEP)
    run, shift = _shift(v - ey)
    ex = STEP * math.floor((u - run) / STEP + 1e-9)
    entry = x + ex*c - ey*s, y + ex*s + ey*c, yaw
    finish = sample_segments(entry, (*shift, (u - ex - run, 0)))
    for section in (head, finish):
        if path_gap(section, size, forbidden, planning=True) != len(section):
            return None
    local = affine_transform(forbidden, (c, s, -s, c, -x*c-y*s, x*s-y*c))
    middle = _Grid(local, size, ex, ey).connect(h, ex, ey, max_expansions)
    if middle is None:
        return None
    middle[:, :2] = middle[:, :2] @ [[c, s], [-s, c]] + (x, y)
    middle[:, 2] += yaw
    points = np.vstack((head[:, :3], middle[1:, :3], finish[1:, :3]))
    return points if path_gap(points, size, forbidden, planning=True) == len(points) else None


def direct(start, goal, size, forbidden):
    """先枚举直线及四种转向圆公切线，以弧长排序。"""
    distance = math.dist(start[:2], goal[:2])
    if distance < 1e-6 and abs(math.remainder(goal[2]-start[2], math.tau)) < 1e-7:
        return np.asarray([start])
    candidates = []
    for first in (-1, 1):
        for last in (-1, 1):
            parts = tangent_segments(start, goal, 0.0, 0.0, first, last)
            if parts is not None:
                candidates.append((sum(l for l, _ in parts), parts))
    for _, parts in sorted(candidates):
        points = sample_segments(start, parts)[:, :3]
        if (math.dist(points[-1, :2], goal[:2]) <= 1e-5 and
                path_gap(points, size, forbidden, planning=True) == len(points)):
            return points
    return None
