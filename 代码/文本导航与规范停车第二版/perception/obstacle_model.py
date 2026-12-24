"""专项路障模型（锥桶/水马/钢护栏/围栏/警示板），移植自停车区违规检测第二版。"""

from __future__ import annotations

import cv2
import numpy as np

import config
from perception.onnx_runner import session

TYPES = tuple(config.OBSTACLE_TYPES)
SCORES = tuple(config.OBSTACLE_SCORES)


def overlap(first, second):
    x, y, r, b = first
    l, t, u, v = second
    common = max(0, min(r, u) - max(x, l)) * max(0, min(b, v) - max(y, t))
    return common / max(1., (r - x) * (b - y) + (u - l) * (v - t) - common)


def center_distance(first, second):
    x, y, r, b = first
    l, t, u, v = second
    return max(abs(x + r - l - u) / max(1, r - x + u - l), abs(y + b - t - v) / max(1, b - y + v - t))


def supported(im, obj, vehicles):
    """整图有上下文时复核弱证据。不要把细长截断车身、尾灯或标线当路障。"""
    x, y, r, b = obj["xyxy"]
    w, h = r - x, b - y
    score = obj["confidence"]
    kind = obj["subtype"]
    edge = x < 1.5 or r > im.shape[1] - 1.5
    if kind == "warning_board" and edge and w < .55 * h and score < .65:
        return False
    if kind != "cone":
        for car in vehicles:
            a, t, d, e = car["xyxy"]
            if car["confidence"] < .65 or min(d, r) <= max(a, x):
                continue
            # 车顶编号牌位于车身上沿附近；同时要求车身支撑、尺寸关系及黄底。
            if (a <= .5 * (x + r) <= d and w < .55 * (d - a) and h < .48 * (e - t)
                    and abs(b - t) < .17 * (e - t) and y <= t):
                patch = im[int(y):int(b), int(x):int(r)]
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                if cv2.countNonZero(cv2.inRange(hsv, (13, 80, 60), (38, 255, 255))) > .37 * hsv.shape[0] * hsv.shape[1]:
                    return False
            # 专项框与更可信的完整车身重合时优先保留车辆。落在车前的低矮障碍仍需保留。
            if overlap(obj["xyxy"], car["xyxy"]) > .72 and score + .15 < car["confidence"]:
                return False
    if edge and kind != "cone":
        # 车窗、保险杠裁切后与护栏很像。检查下沿是否悬在高分车身内部。
        for car in vehicles:
            a, t, d, e = car["xyxy"]
            poly = car.get("polygon", [])
            if (len(poly) < 3 or car["confidence"] < max(.75, score + .06) or e - b < .12 * (e - t)
                    or a > x + 1 or t > y + 1 or d < r - 1 or w * h > .4 * (d - a) * (e - t)):
                continue
            x0, y0, x1, y1 = np.rint(obj["xyxy"]).astype(int)
            pad = max(2, round(.2 * h))
            mask = np.zeros((y1 - y0 + pad, x1 - x0), np.uint8)
            cv2.fillPoly(mask, [np.asarray(poly, np.int32) - np.array([x0, y0], np.int32)], 1)
            if mask.size and (mask[:-pad].mean() > .85 or
                              (mask[-pad:].mean() > .9 and mask[-pad - 2:-pad].mean() > .7)):
                return False
    if kind != "cone" or score >= .55:
        return True
    l, t, u, v = np.rint([x, y, r, b]).astype(int)
    patch = im[t:v, l:u]
    if not patch.size:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, (4, 83, 90), (17, 255, 255))
    # 小目标可能只剩数个暖色像素。低分候选需同时有颜色证据与亮色条带。
    warm = cv2.countNonZero(orange) >= max(2, .04 * orange.size)
    if score < .23:
        white = cv2.inRange(hsv, (0, 0, 160), (179, 105, 255))
        if score < .13 and (max(w, h) > .05 * im.shape[1] or cv2.countNonZero(orange) < .10 * orange.size):
            return False
        return warm and cv2.countNonZero(white) >= max(1, .025 * white.size)
    if not warm:
        for car in vehicles:
            a, c, d, e = car["xyxy"]
            if car["confidence"] > .65 and a < x < r < d and c < y < b < e and h < .75 * (e - c):
                return False
    return True


def consolidate(objects, specialized, im):
    """不同尺度只匹配同一位置的同类物体。不得合并相邻锥桶或覆盖遮挡车辆。"""
    other = [o for o in objects if o["label"] == "vehicle"]
    hazards = []
    first = sorted((p for p in specialized if supported(im, p, other)), key=lambda o: -o["confidence"])
    fallback = sorted((o for o in objects if o["label"] != "vehicle"), key=lambda o: -o["confidence"])
    for p in first + fallback:
        matches = [(overlap(q["xyxy"], p["xyxy"]), i) for i, q in enumerate(hazards)
                   if q["label"] == p["label"]]
        best, i = max(matches, default=(0, None))
        if i is not None and (best > .43 or (best > .20 and center_distance(p["xyxy"], hazards[i]["xyxy"]) < .27)):
            # 小目标两次独立检测只相差几像素时融合边界，降低车轮接地点抖动。
            if (p["label"] == "cone" and p.get("source") != hazards[i].get("source")
                    and best > .42 and p["confidence"] >= .33):
                a = np.asarray(hazards[i]["xyxy"])
                if a[3] - a[1] < im.shape[0] * .045:
                    hazards[i] = {**hazards[i], "xyxy": ((a + np.asarray(p["xyxy"])) / 2).round(2).tolist()}
            # 保留专项检测的子类，置信度不相加。原模型若有可靠的轮廓则一并保留。
            if best > .66 and p.get("polygon"):
                hazards[i] = {**hazards[i], "polygon": p["polygon"]}
            continue
        if p["label"] == "barrier" and not p.get("subtype"):
            # 单模型的粗类别可能混入截断车身。没有专项支持时只保留高分候选。
            if p["confidence"] < .6:
                continue
            p = {**p, "subtype": "unspecified"}
        hazards.append(p)
    return other + hazards


class ObstacleDetector:
    def __init__(self, threads=config.MULTIVIEW_THREADS, scores=SCORES):
        if tuple(TYPES) != ("cone", "water_barrier", "guardrail", "fence", "warning_board"):
            raise ValueError("路障模型类别与解码器不一致")
        self.session, self.input_name = session(
            config.OBSTACLE_MODEL, threads, config.OBSTACLE_SHA256
        )
        self.scores = np.asarray(scores, np.float32)

    def predict(self, frames, *, tiles=False):
        """frames 为 {相机键: BGR}。以实际相机像素恢复检测，不再裁去上部（tiles 除外）。"""
        if not frames:
            return {}
        transforms, crops = [], []
        tw, th = (384, 224) if tiles else (640, 256)
        for im in frames.values():
            h, w = im.shape[:2]
            top = 0 if tiles else round(h * 7 / 15)
            transforms.append((w, h, top))
            crop = im[top:]
            if crop.shape[:2] != (th, tw):
                crop = cv2.resize(crop, (tw, th))
            crops.append(crop)
        x = cv2.dnn.blobFromImages(crops, scalefactor=1 / 255., swapRB=True)
        rows = self.session.run(None, {self.input_name: x})[0]
        return {key: self._decode(rows[i].T, tw, th, *transforms[i]) for i, key in enumerate(frames)}

    def predict_image(self, image):
        return self.predict({"0": image})["0"]

    def _decode(self, rows, tw, th, w, h, top):
        label = rows[:, 4:].argmax(axis=1)
        prob = rows[:, 4:].max(axis=1)
        idx = np.flatnonzero(prob >= self.scores[label])
        if idx.size == 0:
            return []
        boxes = rows[idx, :4].copy()
        boxes[:, :2] -= .5 * boxes[:, 2:]
        kept = cv2.dnn.NMSBoxes(boxes.tolist(), prob[idx].tolist(), 0., .52)
        detections = []
        for j in np.asarray(kept, dtype=int).reshape(-1)[:60]:
            k = idx[j]
            x, y, bw, bh = map(float, boxes[j])
            box = np.clip([x * w / tw, top + y * (h - top) / th, (x + bw) * w / tw, top + (y + bh) * (h - top) / th],
                          [0, top, 0, top], [w, h, w, h]).round(2).tolist()
            if min(box[2] - box[0], box[3] - box[1]) < 3:
                continue
            subtype = TYPES[label[k]]
            detections.append(dict(label="cone" if subtype == "cone" else "barrier", subtype=subtype,
                                   xyxy=box, confidence=round(float(prob[k]), 5), polygon=[], source="specialist"))
        return detections
