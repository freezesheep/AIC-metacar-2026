"""巡检控制线程的四路感知。只用当前及历史原图，不等待写盘和 OCR。"""
from __future__ import annotations

import math
import zlib

import numpy as np

from zone_projection import View
from zone_silver import distant_boxes
from zone_tracking import ObstacleTracker, candidates

SAMPLE_S = .10
TENTATIVE_S = .35


def _objects(frame, spec, pose):
    found = candidates(frame, spec, pose)
    distant = distant_boxes(frame)
    if not distant:
        return found
    view = View(spec, pose)
    # 与常规框重叠的远景车窗不再作为独立目标计入。
    for box in distant:
        x, y, w, h = box
        if any(a <= x+w/2 <= a+c and b <= y+h/2 <= b+d
               for o in found if o["kind"] == "银色车" for a, b, c, d in [o["box"]]):
            continue
        car = view.locate({"box": box})
        if car:
            found.append(dict(kind="银色车", box=box, clipped=False, center_xy=car["xy"]))
    return found


class PatrolVision:
    def __init__(self, workers=None):
        self.workers = workers
        self.tracker = ObstacleTracker()
        self.fixed = []
        self.moving = []
        self.clipped = set()
        self.visible_frames = set()
        self.fresh_s = self.changed_s = -math.inf
        self._last = {}
        self._frames = {}
        self._pending = {}

    def _scan(self, t, views, pose):
        if set(views) != {0, 90, 180, 270}:
            raise ValueError("巡检感知需要四路画面")
        pending = {}
        for direction, (spec, frame) in views.items():
            # 重复画面不能配上新的主车位姿重新测距，也不能给运动重复投票。
            h = len(frame)
            key = direction, zlib.crc32(np.ascontiguousarray(frame[h//2:]))
            if self._last.get(direction) != key:
                self.changed_s = t
                self._last[direction] = key
            if self.workers is not None and key not in self._frames:
                pending[key] = self.workers.submit(_objects, frame, spec, pose)
        # 仅并行处理同一时刻的独立相机。按原顺序汇合，控制决策始终等待当组，不跨帧排队。
        rows, clipped = [], set()
        for direction, (spec, frame) in views.items():
            key = self._last[direction]
            if key not in self._frames:
                found = pending[key].result() if key in pending else _objects(frame, spec, pose)
                self._frames[key] = any(o["kind"] == "银色车" and o["clipped"]
                                        and o["box"][3] >= .1*len(frame) for o in found)
                for obj in found:
                    rows.append(dict(obj, camera_id=spec["id"], file=f'{direction}/{key[1]}'))
            # 重复帧仍保留本组可见的大截断框，不能用它推算距离或速度。
            if self._frames[key]:
                clipped.add(direction)
        self.clipped = clipped
        self.visible_frames = {f"{direction}/{crc}" for direction, crc in self._last.values()}
        return rows

    def update(self, t, views, pose):
        """每帧推进预测时钟。fresh_s 表示最近的完整采样时间，目标年龄单独计算。"""
        if not math.isfinite(t) or t < self.fresh_s:
            raise ValueError("巡检感知时钟无效")
        rows = []
        if t-self.fresh_s >= SAMPLE_S-1e-6:
            rows = self._scan(t, views, pose)
            self.fresh_s = t
        self.tracker.update(t, rows)
        if any(o["kind"] != "银色车" for o in rows):
            self.fixed = self.tracker.fixed.results()
            for obj in self.fixed:
                obj.pop("file", None)

        moving = []
        latest = {tr["id"]: tr["points"][-1] for tr in self.tracker.tracks}
        for p in self.tracker.current:
            self._pending.pop(p["id"], None)
            point = latest[p["id"]]
            p = dict(p, distant=all(box[3] < 15 for box in point["boxes"]), frames=point["files"])
            if p["state"] == "moving":
                moving.append(p)
            elif p["state"] == "uncertain":
                self._pending[p["id"]] = p
        # 第一次看见的银车也可触发降速。定位尚未稳定时只保留最近坐标，不外推。
        for key, p in list(self._pending.items()):
            age = t-p["time_s"]
            if age > TENTATIVE_S:
                del self._pending[key]
            else:
                moving.append(dict(p, time_s=t, age_s=round(age, 3), predicted=age > 0,
                                   velocity=None, speed_mps=None))
        self.moving = moving
