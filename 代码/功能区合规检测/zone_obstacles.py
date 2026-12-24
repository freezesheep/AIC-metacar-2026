"""只记录本轮 SDK 障碍信息。与图像采样频率、巡检控制和上报判定相互独立。"""
from __future__ import annotations

import json
import logging
import math
from collections import Counter

from metacar.models import ObstacleType

from zone_data import write_json

log = logging.getLogger(__name__)
TYPES = {t.value: t.name for t in ObstacleType}


def _finite(row, *keys):
    return all(type(row.get(k)) in (int, float) and math.isfinite(row[k]) for k in keys)


def sdk_status(summary):
    if not summary or not summary["frames"]:
        return "没有采集记录，无法判断"
    if summary["nonempty_frames"]:
        return "收到非空列表" if summary["located"] else "收到非空列表，未找到有效平面坐标"
    if summary["unavailable_frames"] or summary.get("errors"):
        return "记录不完整，尚未观察到非空列表"
    return "已记录帧均为空列表"


class ObstacleLog:
    """沿用入口的单线程写盘队列。控制端只冻结本帧关心的字段，不保留图像。"""
    def __init__(self, folder, scene, writer):
        self.folder, self.scene, self.writer = folder, scene, writer
        self.stream = None
        self.last_time = -1.
        self.stopped = False
        self.types, self.ids = Counter(), set()
        self.errors = 0
        self.data: dict = dict(scene=scene, frames=0, empty_frames=0, nonempty_frames=0,
                               unavailable_frames=0, observations=0, located=0, with_velocity=0,
                               peak=0, first_nonempty_s=None, stages={})

    def observe(self, msg, stage):
        status = msg.scene_status
        t = status.used_time
        if self.stopped or status.sub_scene_name != self.scene or not math.isfinite(t) or t < self.last_time-1e-6:
            self.stopped = True
            return
        self.last_time = t
        try:
            # SDK 的 JSON 序列化保留枚举数值，将非有限浮点数写成 null。
            raw = msg.model_dump_json(include={"obstacles", "pose_gnss"})
            self.writer.submit(self._append, t, stage, raw)
        except Exception:
            self._error()

    def patrol_frames(self, frames):
        for msg, cameras in frames:
            self.observe(msg, "patrol")
            yield msg, cameras

    def _error(self):
        self.errors += 1
        if self.errors == 1:
            log.exception("SDK obstacles 记录异常，继续原有流程")

    def _append(self, t, stage, raw):
        try:
            row = json.loads(raw)
            items = row.get("obstacles")
            state = ("unavailable" if not isinstance(items, list) else
                     "nonempty" if items else "empty")
            row.update(time_s=t, stage=stage, state=state)
            if self.stream is None:
                self.stream = (self.folder/"obstacles.jsonl").open("w", encoding="utf-8")
            self.stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n")
            self.stream.flush()
            data = self.data
            stage_counts = data["stages"].setdefault(stage, Counter())
            stage_counts[state] += 1
            data["frames"] += 1
            data[state+"_frames"] += 1
            first = state == "nonempty" and data["nonempty_frames"] == 1
            if first:
                data["first_nonempty_s"] = t
            if state == "nonempty":
                data["observations"] += len(items)
                data["peak"] = max(data["peak"], len(items))
                for obj in items:
                    if not isinstance(obj, dict):
                        continue
                    kind = obj.get("type")
                    label = TYPES.get(kind, str(kind)) if isinstance(kind, int) else "未分类"
                    self.types[label] += 1
                    if isinstance(obj.get("id"), int):
                        self.ids.add(obj["id"])
                    if _finite(obj, "pos_x", "pos_y"):
                        data["located"] += 1
                        if _finite(obj, "vel_x", "vel_y"):
                            data["with_velocity"] += 1
            if first or stage_counts.total() == 1:
                log.info("SDK obstacles  %.3f s  %s，%s", t, stage,
                         f"返回 {len(items)} 条" if state != "unavailable" else "字段缺失或格式异常")
            if first or stage_counts.total() == 1 or data["frames"] % 60 == 0:
                self._summary(False)
        except Exception:
            self._error()

    def _summary(self, final):
        result = dict(self.data, types=dict(self.types), ids=sorted(self.ids),
                      errors=self.errors, final=final)
        result["status"] = sdk_status(result)
        write_json(self.folder/"obstacles.json", result)
        if final:
            log.info("SDK obstacles  %s，非空 %d/%d 帧，单帧最多 %d 条，%d 个不同 ID。详情 %s",
                     result["status"], result["nonempty_frames"], result["frames"],
                     result["peak"], len(self.ids), self.folder/"obstacles.json")

    def _finish(self):
        try:
            if self.stream is not None:
                self.stream.close()
            self._summary(True)
        except Exception:
            self._error()

    def close(self):
        self.writer.submit(self._finish).result()
        # 训练连接已结束，识别四路存图不会阻塞本轮的控制、驻车或上报。
        try:
            from zone_obstacle_report import diagnose
            diagnose(self.folder, self.folder)
        except Exception:
            log.exception("障碍物图像复核失败，请查看本轮 SDK 记录和原图")
