"""按规划路线预先确定每个里程点的目标速度（速度剖面）。

输入规划路径（局部坐标折线，列为 x, y, yaw, s, 曲率）与驾驶上限，输出各里程点目标速度：
  1. 基准：巡航目标 limits.cruise（由 config.RESIDENTIAL_CRUISE_KMH / CAMPUS_CRUISE_KMH 设定，受任务限速 92% 封顶）；
  2. 弯道：与 Tracker 相同的弯段划分，段内按横向加速度与总转角限速，入弯前按 TURN_PREVIEW_DECEL_MPS2 提前降速；
  3. 门前/入园：按 DOOR_APPROACH_KMH 与 DOOR_PREVIEW_DECEL_MPS2 从停车点反推；园区入口叠加 FACE_WALL_CREEP 低速段；
  4. 泊车入库：按 PARK_ENTRY_KMH 从库前复核点反推，终点为 0；
  5. 正向/反向遍历：不超过 limits.accel 可加速到的速度，也不超过 limits.decel 能及时减到的速度。
行驶时逐帧限速取剖面在当前里程的取值与在线障碍限速的较小值；避障、让行等在线约束仍可临时压低速度。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import config
from control.steering import path_bends


@dataclass(frozen=True)
class SpeedProfile:
    s: np.ndarray          # 里程（m），与路径采样点一致
    v: np.ndarray          # 目标速度（m/s）
    reason: tuple[str, ...]  # 每点起控制作用的限制来源：cruise/bend/door/face_wall/parking/stop/accel/decel
    cruise_mps: float = 0.0  # 设定的巡航目标（受任务限速 92% 封顶）

    def at(self, station: float) -> float:
        """返回里程 station 处的目标速度（m/s），按相邻采样点线性插值。"""
        if station <= self.s[0]:
            return float(self.v[0])
        if station >= self.s[-1]:
            return float(self.v[-1])
        return float(np.interp(station, self.s, self.v))

    def table(self):
        return np.column_stack((self.s, self.v, self.v * 3.6))

    def summary(self) -> dict:
        """面向日志的摘要：巡航目标、最低速度以及所有低于巡航的区段。"""
        cruise = float(self.cruise_mps or self.v.max())
        slow = self.v < cruise - 1e-6
        segments = []
        start = None
        for i in range(len(self.s) + 1):
            inside = i < len(self.s) and bool(slow[i])
            if inside and start is None:
                start = i
            elif not inside and start is not None:
                part = slice(start, i)
                j = start + int(np.argmin(self.v[part]))
                segments.append({
                    "start_m": round(float(self.s[start]), 2),
                    "end_m": round(float(self.s[i - 1]), 2),
                    "min_kmh": round(float(self.v[j]) * 3.6, 1),
                    "reason": self.reason[j],
                })
                start = None
        return {
            "cruise_kmh": round(cruise * 3.6, 1),
            "min_kmh": round(float(self.v.min()) * 3.6, 1),
            "length_m": round(float(self.s[-1]), 2),
            "slow_segments": segments,
        }


def _apply(v, reason, s, cap, label):
    """把候选限速叠到剖面上，只在更严格时更新并记录来源。"""
    better = cap < v - 1e-9
    v[better] = cap[better]
    for index in np.flatnonzero(better):
        reason[index] = label


def build_speed_profile(path, limits, kind: str) -> SpeedProfile:
    """kind: "entrance"（住宅单元门口/综合门口）、"campus"（园区方向入口）、"parking"（泊车位）。"""
    points = np.asarray(path.points, dtype=float)
    if len(points) < 2:
        raise ValueError("路径点不足，无法生成速度剖面")
    s = points[:, 3].astype(float)
    if not np.all(np.diff(s) > 0):
        raise ValueError("路径里程必须单调递增")
    cruise = float(limits.cruise)
    v = np.full(len(s), cruise)
    reason = ["cruise"] * len(s)
    method = getattr(path, "method", None)

    # 1) 弯道限速：段内按 Tracker 的弯速，入弯前按 TURN_PREVIEW_DECEL_MPS2 提前减速。
    decel_turn = max(0.05, min(limits.decel, config.TURN_PREVIEW_DECEL_MPS2))
    for bend in path_bends(points, method):
        before = np.sqrt(bend.speed**2 + 2.0 * decel_turn * np.maximum(0.0, bend.start - s))
        cap = np.where(s <= bend.end, np.where(s < bend.start, before, bend.speed), np.inf)
        _apply(v, reason, s, cap, "bend")

    remaining = float(s[-1]) - s

    # 2) 门前/园区入口/泊车入库的接近限速与终点停车。
    if kind in ("entrance", "campus"):
        slow = config.DOOR_APPROACH_KMH / 3.6
        decel_door = max(0.05, min(limits.decel, config.DOOR_PREVIEW_DECEL_MPS2))
        door_cap = np.where(
            remaining > config.DOOR_APPROACH_M,
            np.sqrt(slow**2 + 2.0 * decel_door * np.maximum(0.0, remaining - config.DOOR_APPROACH_M)),
            slow,
        )
        _apply(v, reason, s, door_cap, "door")
    if kind == "campus":
        creep = config.FACE_WALL_CREEP_MPS
        decel_creep = max(0.05, min(limits.decel, 0.8))
        creep_cap = np.sqrt(creep**2 + 2.0 * decel_creep * np.maximum(0.0, remaining - config.FACE_WALL_CREEP_M))
        _apply(v, reason, s, creep_cap, "face_wall")
    if kind == "parking":
        entry = config.PARK_ENTRY_KMH / 3.6
        decel_park = max(0.05, min(1.0, limits.decel))
        park_cap = np.sqrt(entry**2 + 2.0 * decel_park * np.maximum(0.0, remaining - config.PARK_REVIEW_M - 1.5))
        _apply(v, reason, s, park_cap, "parking")

    # 3) 终点停稳；正向按起步加速度上限、反向按制动减速度上限遍历。
    v[-1] = 0.0
    reason[-1] = "stop"
    ds = np.diff(s)
    for i in range(1, len(s)):
        allowed = math.sqrt(v[i - 1] ** 2 + 2.0 * limits.accel * ds[i - 1])
        if allowed < v[i] - 1e-9:
            v[i] = allowed
            if reason[i] == "cruise":
                reason[i] = "accel"
    for i in range(len(s) - 2, -1, -1):
        allowed = math.sqrt(v[i + 1] ** 2 + 2.0 * limits.decel * ds[i])
        if allowed < v[i] - 1e-9:
            v[i] = allowed
            if reason[i] == "cruise":
                reason[i] = "decel"
    return SpeedProfile(s, v, tuple(reason), cruise)
