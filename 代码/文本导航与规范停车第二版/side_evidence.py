"""左、右侧视的原图和检测框留档。异步写盘与搜索、推理线程分离。"""

import logging
import math
from concurrent.futures import ThreadPoolExecutor

import cv2

from run_log import save_image

log = logging.getLogger(__name__)

_MAX_PENDING = 4  # 含正在编码的一帧，队列满时舍弃新证据，不能反压行驶控制。
_INTERVAL_S = 1.0


def _annotate(image, boxes):
    marked = image.copy()
    h, w = marked.shape[:2]
    for item in boxes:
        x, y, a, b = item["box"]
        color = (18, 98, 235) if item["accepted"] else (95, 95, 95)
        cv2.rectangle(marked, (x, y), (x + a - 1, y + b - 1), color, 2)
        label = f'{item["kind"]} {item["confidence"]:.2f}'
        if item.get("rider"):
            label += " +rider"
        if item.get("zoomed"):
            label += " zoom"
        if not item["accepted"]:
            label += " filtered"
        font = cv2.FONT_HERSHEY_SIMPLEX
        tw, th = cv2.getTextSize(label, font, .45, 1)[0]
        u = max(0, min(x, w - tw - 6))
        v = y - 4 if y >= th + 8 else min(h - 5, y + b + th + 4)
        cv2.rectangle(marked, (u, v - th - 3), (u + tw + 5, v + 4), color, -1)
        cv2.putText(marked, label, (u + 2, v), font, .45, (255, 255, 255), 1, cv2.LINE_AA)
    if not boxes:
        cv2.putText(marked, "Recheck - no roadblock detected", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (18, 98, 235), 2, cv2.LINE_AA)
    return marked


class SideEvidence:
    """只持有侧视检测器脱离 SDK 的快照，异步 YOLO 用提交时的画面、位姿和相机编号。"""

    def __init__(self, record):
        self.record = record
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="side-evidence")
        self.pending = []
        self.saved = self.dropped = self.failed = 0
        self.last = {}
        self.last_reason = {}

    def _write(self, t, image, metadata):
        try:
            save_image(self.record.folder, metadata["image"], image)
            marked = _annotate(image, metadata["boxes"])
            save_image(self.record.folder, metadata["annotated"], marked)
            self.record.event(t, "侧视障碍观测", **metadata)
            self.saved += 1
        except Exception as exc:
            self.failed += 1
            log.warning("侧视证据未保存 %s，%s", metadata["image"], exc)

    def _offer(self, t, view, source, camera_id, stamp, pose, image, boxes, tracks, world, new_ids):
        key = (view, source)
        previous, kinds = self.last.get(key, (-math.inf, set()))
        if stamp <= previous:
            return
        current = {b["kind"] for b in boxes}
        if not boxes and not kinds:
            return
        if boxes and not new_ids and not current - kinds and stamp - previous < _INTERVAL_S:
            return
        if source == "yolo":
            tracks = world.vehicles.maps[view].predict_at(stamp) if any(b["accepted"] for b in boxes) else ()
        # 只将这张图实际命中的局部轨迹关联到融合地图。预测和记忆中的旧目标不能补票。
        ids = {o.id for o in tracks if o.last_seen == stamp}
        matches = [o for o in world.tracks if ids.intersection(o.source_ids or (o.id,))]
        confirmed = [o.id for o in matches if o.confirmed]
        if not boxes:
            # 每次连续观测中断时补一张空图，供复查漏检。空图不能证明道路畅通。
            reason = "空检复查"
        elif new_ids.intersection(confirmed):
            reason = "确认"
        elif current - kinds:
            reason = "发现"
        elif stamp - previous >= _INTERVAL_S:
            reason = "持续观测"
        else:
            return
        # 画面边缘的候选可能间歇出现。发现和确认分别限频，允许紧接着初见保存确认帧。
        token = (key, reason, tuple(sorted(current)))
        if stamp - self.last_reason.get(token, -math.inf) < .5:
            return
        self.pending = [task for task in self.pending if not task.done()]
        if len(self.pending) >= _MAX_PENDING:
            self.dropped += 1
            return
        stem = f"{source}_{view}_{stamp:.4f}"
        metadata = dict(
            view=view, camera_id=camera_id, capture_s=stamp, view_pose_xy_yaw_rad=pose,
            reason=reason, source=source, boxes=boxes, source_ids=sorted(ids),
            track_ids=[o.id for o in matches], confirmed=confirmed,
            image=stem + ".png", annotated=stem + "_marked.png",
        )
        self.pending.append(self.worker.submit(self._write, t, image, metadata))
        self.last[key] = stamp, current
        self.last_reason[token] = stamp

    def capture(self, t, world, new_ids):
        try:
            self._capture(t, world, new_ids)
        except Exception as exc:
            # 证据缺失不能中断下一帧车辆控制，记录异常以便赛后核查。
            self.failed += 1
            log.warning("侧视证据未入队，%s", exc)

    def _capture(self, t, world, new_ids):
        for key, side in world.sides.items():
            if side.stamp != t or side.image is None:
                continue
            boxes = [dict(kind=d.kind, box=d.box, confidence=d.confidence, accepted=True)
                     for d in side.detections]
            self._offer(t, key, "side", side.camera_id, t, side.pose, side.image,
                        boxes, side.tracks, world, new_ids)
        vehicles = world.vehicles
        if vehicles is None:
            return
        for key, frame in vehicles.evidence:
            if key == 0:
                continue
            record = next((r for r in vehicles.records if r["view"] == key and not r["stale"]
                           and r["capture_s"] == frame.time and r["image_time_s"] == frame.image_time
                           and r["camera_id"] == frame.camera.get("id")), None)
            if record is None:
                continue
            accepted = {tuple(d["box"]) for d in record["accepted"]}
            boxes = []
            for b in record["boxes"]:
                box = b["x"], b["y"], b["w"], b["h"]
                boxes.append(dict(kind=b.get("kind", "parked_car"), box=box, confidence=b["score"],
                                  rider=b.get("rider", False), zoomed=b.get("zoomed", False),
                                  accepted=box in accepted))
            self._offer(t, key, "yolo", record["camera_id"], frame.image_time, frame.pose,
                        frame.image, boxes, (), world, new_ids)

    def close(self):
        self.worker.shutdown()

    def stats(self):
        return dict(saved=self.saved, dropped=self.dropped, failed=self.failed)
