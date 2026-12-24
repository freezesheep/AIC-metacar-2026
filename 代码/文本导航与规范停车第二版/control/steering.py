"""按弧长投影跟踪局部轨迹。数学角左转为正，MetaCar 转向右转为正。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

import config


def local_pose(site, msg):
    p = msg.pose_gnss
    return (
        *site.frame.local(p.pos_x, p.pos_y),
        math.remainder(-math.radians(p.ori_z) - site.frame.angle, math.tau),
    )


@dataclass
class Bend:
    start: float
    end: float
    speed: float
    sweep_rad: float


def _bends(rows, max_lookahead):
    """一次规划只分段一次。第 i 行的曲率描述从 i-1 到 i 的区间。"""
    k = rows[:, 4]
    ds = np.diff(rows[:, 3], prepend=rows[0, 3])
    direction = np.where(np.abs(k) > 0.01, np.sign(k), 0)
    edges = np.flatnonzero(np.diff(direction, prepend=0, append=0))
    bends = []
    last_direction = 0
    for i, j in pairwise(edges):
        if not direction[i]:
            continue
        start = float(rows[max(0, i - 1), 3])
        end = float(rows[j - 1, 3])
        curvature = np.abs(k[i:j])
        sweep = float(curvature @ ds[i:j])
        speed = math.sqrt(config.TURN_LATERAL_MPS2 / float(curvature.max()))
        # 一个前视距离内的短直线不足以回正再提速，按整组弯道的较低速度通过。
        if bends and start - bends[-1].end <= max_lookahead:
            bend = bends[-1]
            if direction[i] != last_direction:
                speed = min(speed, config.S_BEND_SPEED_KMH / 3.6)
            bend.end = end
            bend.speed = min(bend.speed, speed)
            bend.sweep_rad += sweep
        else:
            bends.append(Bend(start, end, speed, sweep))
        last_direction = direction[i]
    # 规划器常用两段 45° 圆弧组成直角弯，合并后再按总转角定速。
    reduction = max(0.0, config.TURN_SPEED_KMH - config.TURN_90_SPEED_KMH)
    for bend in bends:
        weight = min(1.0, max(0.0, math.degrees(bend.sweep_rad) / 45.0 - 1.0))
        bend.speed = min(bend.speed, (config.TURN_SPEED_KMH - weight * reduction) / 3.6)
    return bends


def path_bends(points, method=None):
    """按路径方法与预瞄上限划分弯段，供 Tracker 与路线速度剖面共用。"""
    tight = method == "passage" or method in ("door_approach", "door_shift")
    lookahead = config.PASSAGE_MAX_LOOKAHEAD_M if tight else config.MAX_LOOKAHEAD_M
    return _bends(points, lookahead)


class Tracker:
    def __init__(self, path, *, pursuit_offset=0.0):
        self.points = path.points
        self.passage = getattr(path, "method", None) == "passage"
        self.tight_turn = self.passage or getattr(path, "method", None) in ("door_approach", "door_shift")
        self.max_lookahead = (
            config.PASSAGE_MAX_LOOKAHEAD_M if self.tight_turn else config.MAX_LOOKAHEAD_M
        )
        self.pursuit_offset = pursuit_offset
        self.s = 0.0
        self.index = 0
        self.end = float(self.points[-1, 3])
        self.cross = self.angle = 0.0
        self.bends = path_bends(self.points, getattr(path, "method", None))

    def update(self, pose):
        x, y, yaw = pose
        rows = self.points
        # 局部向前搜索，不能跳到远处折返段。
        lo = max(0, self.index - 4)
        hi = int(np.searchsorted(rows[:, 3], self.s + 5))
        d = rows[lo:hi, :2] - (x, y)
        self.index = lo + int(np.argmin((d * d).sum(axis=1)))
        px, py, heading, s, _ = rows[self.index]
        dx, dy = x - px, y - py
        self.cross = float(dy * math.cos(heading) - dx * math.sin(heading))
        self.angle = math.remainder(yaw - heading, math.tau)
        self.s = max(self.s, float(s + dx * math.cos(heading) + dy * math.sin(heading)))

    def ahead(self, length):
        rows = self.points
        last = int(np.searchsorted(rows[:, 3], self.s + length, side="right"))
        return rows[self.index : max(self.index + 1, last) : 2]

    def _aim_point(self, aim):
        """按弧长在轨迹点之间插值，避免车经过采样点时瞄点突然跳到下一格。"""
        rows = self.points
        i = int(np.searchsorted(rows[:, 3], aim, side="right"))
        if i == len(rows):
            # 到达末段时继续沿终点切线预瞄，不能随剩余距离缩短到零。
            x, y, heading, s, _ = rows[-1]
            return x + (aim - s) * math.cos(heading), y + (aim - s) * math.sin(heading)
        if i == 0:
            return rows[0, 0], rows[0, 1]
        x0, y0, _, s0, _ = rows[i - 1]
        x1, y1, _, s1, _ = rows[i]
        fraction = (aim - s0) / (s1 - s0)
        return x0 + fraction * (x1 - x0), y0 + fraction * (y1 - y0)

    def steer(self, pose, speed, *, lookahead=None):
        x, y, yaw = pose
        # 普通路线与车间通道分别按车速计算，缩短夹道预瞄不影响普通直道。
        base, gain = (1.9, 0.23) if self.tight_turn else (2.7, 0.46)
        look = min(self.max_lookahead, base + gain * abs(speed))
        if lookahead is not None:
            look = min(look, lookahead)
        # 定位在车身中心，圆弧中车身偏航滞后于中心的运动方向。追踪参考点向后移，
        # 瞄点沿路径同步后退，保持直道预瞄距离。车身净空、定位和停车仍使用中心。
        offset = min(self.pursuit_offset, look / 2)
        tx, ty = self._aim_point(self.s + look - offset)
        dx = tx - x + offset * math.cos(yaw)
        dy = ty - y + offset * math.sin(yaw)
        lateral = dy * math.cos(yaw) - dx * math.sin(yaw)
        curvature = 2 * lateral / max(1.0, dx * dx + dy * dy)
        angle = math.atan(config.WHEELBASE_M * curvature)
        return max(-0.85, min(0.85, -angle / config.MAX_WHEEL_ANGLE_RAD))

    def turn_limit(self, limits):
        """进弯提前降速，出弯随已驶过的距离恢复，并同时考虑下一弯。"""
        cap2 = limits.cruise**2
        decel = min(limits.decel, config.TURN_PREVIEW_DECEL_MPS2)
        lead = limits.cruise * config.TURN_PREVIEW_S
        if self.passage:
            lead = max(lead, limits.cruise * config.OBSTACLE_REACTION_S)
        # 横偏和航向误差在前视距离上产生的横向位移越大，越晚恢复油门。
        hold = min(
            config.TURN_EXIT_HOLD_M,
            abs(self.cross) + self.max_lookahead * abs(math.sin(self.angle)),
        )
        for bend in self.bends:
            approach = max(0.0, bend.start - self.s - lead)
            exit_distance = max(0.0, self.s - bend.end - hold)
            cap2 = min(cap2, bend.speed**2 + 2 * (decel * approach + limits.accel * exit_distance))
        return math.sqrt(cap2)
