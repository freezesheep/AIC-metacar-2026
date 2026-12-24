"""YOLOX-Tiny 的离线车辆检测。输入 BGR 原图，输出原图像素框。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

import config

_SIZE = 416
_VEHICLES = (2, 5, 7)  # COCO 的 car、bus、truck，类别从零开始


@dataclass(frozen=True)
class VehicleBox:
    x: int
    y: int
    w: int
    h: int
    score: float
    kind: str = "parked_car"
    rider: bool = False
    zoomed: bool = False
    bike_hint: float = 0.0  # 人形下方较弱的摩托车响应，仅供其他视角复核


def _pair_riders(boxes):
    """同画面一人只匹配一车。保留轮胎的接地点，避免骑手脚部形成第二个障碍。"""
    people = [b for b in boxes if b.kind == "pedestrian"]
    if not people:
        return boxes
    result = []
    for bike in boxes:
        if bike.kind == "pedestrian":
            continue
        if bike.kind == "motorcycle":
            matches = []
            for p in people:
                gap = abs(p.x + p.w / 2 - bike.x - bike.w / 2)
                overlap = min(p.y + p.h, bike.y + bike.h) - max(p.y, bike.y)
                if (gap <= .48 * bike.w and overlap >= .25 * min(p.h, bike.h)
                        and p.y <= bike.y + .28 * bike.h
                        and p.y + p.h <= bike.y + 1.2 * bike.h):
                    matches.append((gap, p))
            if matches:
                _, p = min(matches, key=lambda pair: pair[0])
                people.remove(p)
                top = min(p.y, bike.y)
                bike = replace(bike, rider=True, y=top, h=bike.h + bike.y - top)
        result.append(bike)
    # 人形高宽比只能用于独立行人，骑手和车身重叠时会更宽。
    return result + [p for p in people if p.h > 1.10 * p.w]


def _anchors():
    # 官方 ONNX 导出保留了三层原始回归量，按层、行、列的顺序排列。
    layers = []
    for stride in (8, 16, 32):
        n = _SIZE // stride
        y, x = np.indices((n, n), dtype=np.float32)
        layers.append(np.column_stack((x.ravel(), y.ravel(), np.full(n * n, stride, np.float32))))
    return np.vstack(layers)


_GRID = _anchors()


def _preprocess(image: np.ndarray):
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or not image.size):
        raise ValueError("YOLOX 需要 uint8 三通道 BGR 图像")
    h, w = int(image.shape[0]), int(image.shape[1])
    ratio = _SIZE / max(h, w)
    width, height = max(1, int(w * ratio)), max(1, int(h * ratio))
    # 该权重使用原始 0～255 强度，缩放后靠左上角放置，仅右侧和下侧补灰。
    canvas = np.full((_SIZE, _SIZE, 3), 114, dtype=np.uint8)
    canvas[:height, :width] = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)
    return tensor, (w / width, h / height)


def _agreeing_cars(lo, hi, weak):
    """单次推理的相邻网格可以提供候选，不能当作不同时间的多票。限制成对比较量。"""
    selected = np.flatnonzero(weak)
    result = np.zeros(len(lo), dtype=bool)
    if 3 <= len(selected) <= 48:
        a, b = lo[selected], hi[selected]
        area = np.prod(b - a, axis=1)
        overlap = np.minimum(b[:, None], b) - np.maximum(a[:, None], a)
        common = np.prod(np.maximum(overlap, 0), axis=2)
        union = area[:, None] + area - common
        result[selected] = (common > .75 * union).sum(axis=1) >= 3
    return result


def _decode(output, shape, scale, *, detail=False) -> list[VehicleBox]:
    if output.shape != (1, len(_GRID), 85) or not np.isfinite(output).all():
        raise ValueError("YOLOX 输出尺寸不符或含非有限数值")
    # 先按物体概率筛选，只对剩余候选解码。
    cutoff = min(config.YOLO_CONFIDENCE, config.YOLO_WEAK_CONFIDENCE, config.YOLO_ROAD_USER_SCORE)
    idx = np.flatnonzero(output[0, :, 4] >= (min(cutoff, .15) if detail else cutoff))
    if not idx.size:
        return []
    rows = output[0, idx]
    labels = rows[:, 5:].argmax(axis=1)
    scores = rows[:, 4] * rows[np.arange(len(rows)), 5 + labels]
    strong = np.isin(labels, _VEHICLES) & (scores >= config.YOLO_CONFIDENCE)
    weak = (labels == 2) & (rows[:, 7] >= .65) & (scores >= cutoff) & ~strong
    strong |= np.isin(labels, (0, 3)) & (scores >= config.YOLO_ROAD_USER_SCORE)
    keep = strong | weak
    if not keep.any():
        return []
    grid, rows, scores = _GRID[idx[keep]], rows[keep], scores[keep]
    step = grid[:, 2:3] * scale
    center = (grid[:, :2] + rows[:, :2]) * step
    half = np.exp(rows[:, 2:4].clip(-10, 10)) * step * 0.5
    size = (shape[1], shape[0])
    lo = np.rint(np.clip(center - half, 0, size)).astype(int)
    hi = np.rint(np.clip(center + half, 0, size)).astype(int)
    # 完全落在补灰区的框，以及被裁成线段的框均无有效接地点。
    valid = (hi > lo).all(axis=1)
    valid &= strong[keep] | _agreeing_cars(lo, hi, weak[keep] & valid)
    if not valid.any():
        return []
    boxes = np.column_stack((lo, hi - lo))[valid]
    kept_labels, scores = labels[keep][valid], scores[valid]
    # 轿车、货车和客车共用抑制，骑手与摩托车须分别解码后配对。
    result = []
    for kind, mask in (("parked_car", np.isin(kept_labels, _VEHICLES)),
                       ("motorcycle", kept_labels == 3), ("pedestrian", kept_labels == 0)):
        if not mask.any():
            continue
        rects, values = boxes[mask].tolist(), scores[mask].tolist()
        selected = cv2.dnn.NMSBoxes(rects, values, 0.0, config.YOLO_NMS_IOU)
        result.extend(VehicleBox(*rects[i], values[i], kind) for i in np.asarray(selected).ravel())
    result = _pair_riders(result)
    if detail and any(p.kind == "pedestrian" for p in result):
        # 只有清晰的人形与较弱的摩托车响应重叠时才留下线索。弱框本身不能建图。
        bike_score = output[0, idx, 4] * output[0, idx, 8]
        weak_bikes = (labels == 3) & (bike_score >= .15) & (bike_score < config.YOLO_ROAD_USER_SCORE)
        if weak_bikes.any():
            keys = idx[weak_bikes]
            xy = (output[0, keys, :2] + _GRID[keys, :2]) * _GRID[keys, 2:3] * scale
            for i, p in enumerate(result):
                if p.kind != "pedestrian" or p.score < .50:
                    continue
                under = ((abs(xy[:, 0] - p.x - .5 * p.w) <= .65 * p.w)
                         & (xy[:, 1] >= p.y + .5 * p.h) & (xy[:, 1] <= p.y + 1.1 * p.h))
                if under.any():
                    result[i] = replace(p, bike_hint=float(bike_score[weak_bikes][under].max()))
    return result


def _zoom_region(output, scale, shape, model, boxes):
    """用首轮未达确认阈值的小目标响应选一个窗口，按标定排除天空和车头。"""
    h, w = shape[:2]
    row = output[0]
    motor = row[:, 4] * row[:, 8]
    # 边缘摩托车常被同时赋予偏低的汽车分。复核此歧义优先于远处的弱人形。
    confidence = np.maximum(row[:, 4] * row[:, 5], 2 * motor)
    candidates = np.flatnonzero(confidence >= .05)
    if not candidates.size:
        return None
    top = candidates[np.argsort(-confidence[candidates])[:32]]
    steps = _GRID[top, 2:3] * scale
    centers = (_GRID[top, :2] + row[top, :2]) * steps
    sizes = np.exp(row[top, 2:4].clip(-10, 10)) * steps
    for index, (x, y), (bw, bh) in zip(top, centers, sizes):
        if not (0 <= x < w and .012 * h <= bh <= .095 * h and .2 * bh <= bw <= 2.2 * bh):
            continue
        if not (model.cy - .04 < y / h < model.cy + .12 and
                (y + bh / 2) / h > model.cy + .6 * model.fy * model.z / config.OBSTACLE_LOOKAHEAD_M):
            continue
        # 透视高度远低于人形且没有摩托车响应，多为路锥，交给路障检测器。
        if motor[index] < .05 and bh * model.z < .85 * (y + bh / 2 - model.cy * h):
            continue
        if any(b.x <= x < b.x + b.w and b.y <= y < b.y + b.h
               and not (b.kind == "parked_car" and b.score < .55 and motor[index] >= .08)
               for b in boxes):
            continue
        size = min(w, h, int(min(.45 * h, max(.2 * h, 6 * max(bw, bh)))))
        left = max(0, min(w - size, round(x) - size // 2))
        upper = max(0, min(h - size, round(y) - size // 2))
        return left, upper, size, round(x), round(y)
    return None


class VehicleDetector:
    """后台线程复用同一个 CPU 会话，初始化和推理均不访问网络。"""

    def __init__(self):
        import onnxruntime as ort

        path = Path(config.YOLO_MODEL)
        weights = path.read_bytes()
        if hashlib.sha256(weights).hexdigest() != config.YOLO_SHA256:
            raise ValueError(f"YOLOX 权重校验失败 {path.name}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, config.YOLO_THREADS)
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(weights, options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def warmup(self):
        """在连接训练端前触发首次内存分配，并检查模型输出和解码接口。"""
        self(np.zeros((_SIZE, _SIZE, 3), dtype=np.uint8))

    def _predict(self, image):
        tensor, scale = _preprocess(image)
        output, = self.session.run(None, {self.input_name: tensor})
        return np.asarray(output), scale

    def __call__(self, image: np.ndarray) -> list[VehicleBox]:
        output, scale = self._predict(image)
        return _decode(output, image.shape, scale)

    def inspect(self, image, model, *, allow_zoom):
        start = perf_counter()
        output, scale = self._predict(image)
        boxes = _decode(output, image.shape, scale)
        if not allow_zoom or (perf_counter() - start) * 1000 >= config.YOLO_ZOOM_BUDGET_MS:
            return boxes, None
        roi = _zoom_region(output, scale, image.shape, model, boxes)
        if roi is None:
            return boxes, None
        left, top, size, cx, cy = roi
        crop = image[top:top + size, left:left + size]
        output, scale = self._predict(crop)
        for b in _decode(output, crop.shape, scale, detail=True):
            if (b.kind == "parked_car" or min(b.x, b.y) <= 0 or b.x + b.w >= size - 1
                    or b.y + b.h >= size - 1):
                continue
            b = replace(b, x=b.x + left, y=b.y + top, zoomed=True)
            if (abs(b.x + b.w / 2 - cx) > .15 * size or abs(b.y + b.h / 2 - cy) > .15 * size):
                continue
            # 同一底边、框面积相近时，高分摩托车可替换原图的一次低分错类。
            # 保留旁边独立的小车，也不让局部图和原图重复为同一人投票。
            for old in boxes[:]:
                dx = max(0, min(old.x + old.w, b.x + b.w) - max(old.x, b.x))
                dy = max(0, min(old.y + old.h, b.y + b.h) - max(old.y, b.y))
                if dx * dy < .60 * max(old.w * old.h, b.w * b.h):
                    continue
                if old.kind == b.kind or (b.kind == "motorcycle" and old.kind == "parked_car"
                                         and old.score < .55 and b.score > old.score + .12):
                    if old.score >= b.score:
                        break
                    boxes.remove(old)
            else:
                boxes.append(b)
        return _pair_riders(boxes), (left, top, size)
