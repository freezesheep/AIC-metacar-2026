"""离线检测、识别和多帧确认。所有定位框均以未裁剪相机图的像素为坐标。"""

from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import cv2
import numpy as np

import config

from .instruction import Instruction, parse_instruction


def _local_engine():
    import rapidocr

    root = config.ROOT / "models"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    params = {
        "Global.log_level": "error",
        "Global.use_cls": False,
        "EngineConfig.onnxruntime.intra_op_num_threads": config.OCR_THREADS,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "Det.limit_side_len": config.OCR_DET_MIN_SIDE,
    }
    # 显式指定模型路径，避免 RapidOCR 在缺文件时联网下载。
    for kind, meta in manifest.items():
        path = root / meta["file"]
        if not path.is_file():
            path = Path(rapidocr.__file__).parent / "models" / meta["file"]
        if not path.is_file():
            raise FileNotFoundError(f"离线权重缺失，请检查 RapidOCR 安装或 models 目录。{path}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]:
                raise ValueError(f"权重校验失败 {path.name}")
        params[f"{kind}.model_path"] = str(path)
    return rapidocr.RapidOCR(params=params)


@dataclass
class Reading:
    method: str
    lines: list[dict]
    instruction: Instruction | None
    reason: str

    @property
    def score(self):
        return min((row["score"] for row in self.lines), default=0.0)


def _valid_frame(frame):
    return (
        isinstance(frame, np.ndarray)
        and frame.ndim == 3
        and frame.shape[2] == 3
        and frame.dtype == np.uint8
        and frame.size > 0
    )


def _panels(image):
    """按黄色连通域找候选，边缘截断或只有小楼号时交给全图检测。"""
    height, width = image.shape[:2]
    # 宽视场或高分辨率画面中，文字仍可读的任务牌也可能只占很小的比例。
    min_area = min(0.006 * width * height, 72 * 32)
    mask = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (14, 112, 90), (41, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, w, h = cv2.boundingRect(contour)
        if w * h < min_area or not 1.2 <= w / h <= 6 or h < 18:
            continue
        if cv2.contourArea(contour) < 0.4 * w * h or min(x, y, width - x - w, height - y - h) <= 0:
            continue
        margin = round(h * 0.10)
        left, top = x - margin, y - margin
        left, top = max(left, 0), max(top, 0)
        patch = image[top : y + h + margin, left : x + w + margin]
        inverse = np.float32([[1, 0, left], [0, 1, top], [0, 0, 1]])
        # 只对明显倾斜的四边形做透视展开，正面小字避免反复插值。
        polygon = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
        if len(polygon) == 4 and cv2.isContourConvex(polygon):
            pts = polygon.reshape(4, 2).astype(np.float32)
            order = np.argsort(pts[:, 1])
            upper = sorted(pts[order[:2]], key=lambda p: p[0])
            lower = sorted(pts[order[2:]], key=lambda p: p[0])
            corners = np.float32([*upper, *reversed(lower)])
            rectangle = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
            if np.max(np.abs(corners - rectangle - (x, y))) > 0.12 * h:
                transform = cv2.getPerspectiveTransform(corners, rectangle + margin)
                patch = cv2.warpPerspective(image, transform, (w + 2 * margin, h + 2 * margin))
                inverse = np.linalg.inv(transform)
        yield patch, inverse


def board_present(frame):
    """跳过训练端尚未加载任务牌的最初几帧。"""
    return _valid_frame(frame) and next(_panels(frame), None) is not None


class SignReader:
    """同一进程内复用一个 CPU 推理实例。可直接传入 CameraFrame.frame。"""

    def __init__(self, engine=None):
        self.engine = _local_engine() if engine is None else engine

    def _read(self, image, method, inverse, buildings) -> Reading:
        output = self.engine(image, use_cls=False)
        lines = []
        if output.txts and output.boxes is not None:
            boxes = cv2.perspectiveTransform(np.asarray(output.boxes, dtype=np.float32), inverse)
            for text, score, box in zip(output.txts, output.scores, boxes):
                if text.strip() and math.isfinite(score):
                    lines.append(
                        {
                            "text": text.strip(),
                            "score": round(float(score), 6),
                            "box": np.rint(box).astype(int).tolist(),
                        }
                    )
        if not lines:
            return Reading(method, [], None, "未检出文字")
        # RapidOCR 按阅读顺序输出。跳过任务前的楼号，不从无时间前缀的片段猜指令。
        starts = [i for i, line in enumerate(lines) if "秒" in line["text"]]
        if len(starts) > 1:
            return Reading(method, lines, None, "存在多条时间指令")
        if starts and starts[0] > 0 and any(c.isdigit() for c in lines[starts[0]]["text"]):
            lines = lines[starts[0] :]
        if min(row["score"] for row in lines) < config.OCR_MIN_LINE_SCORE:
            return Reading(method, lines, None, "存在低置信度文字行")
        try:
            task = parse_instruction("".join(row["text"] for row in lines), buildings)
        except ValueError as exc:
            return Reading(method, lines, None, str(exc))
        return Reading(method, lines, task, "")

    def read(self, frame, buildings=()) -> Reading:
        if not _valid_frame(frame):
            return Reading("none", [], None, "无有效画面")
        candidates = []
        for panel, inverse in islice(_panels(frame), 2):
            item = self._read(panel, "panel", inverse, buildings)
            # 小牌原图识别失败时只重试一次。放大图仍属于同一帧、同一块牌。
            if not item.instruction and panel.shape[0] <= 120:
                scale = 3 if panel.shape[0] < 60 else 2
                enlarged = cv2.resize(panel, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                back = inverse @ np.diag([1 / scale, 1 / scale, 1])
                item = self._read(enlarged, "panel", back, buildings)
            if item.instruction:
                candidates.append(item)
        if len({r.instruction for r in candidates}) > 1:
            return Reading("panel", [], None, "检测到不同的任务牌")
        if candidates:
            return max(candidates, key=lambda r: r.score)
        return self._read(frame, "full", np.eye(3, dtype=np.float32), buildings)


class Consensus:
    """同一时间点至多一票。不同目标不拼接，计时回退时清空历史。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.window = deque(maxlen=config.OCR_WINDOW)
        self.last_time = None
        self.confirmed = None
        self.confirmed_at = None
        self.conflict = False

    def observe(self, t: float, readings: list[Reading]) -> Instruction | None:
        if not math.isfinite(t) or t < 0:
            return None
        if self.last_time is not None and t < self.last_time:
            self.reset()
        if self.last_time == t:
            return self.confirmed
        self.last_time = t
        options = {r.instruction for r in readings if r.instruction}
        vote = next(iter(options)) if len(options) == 1 else None
        self.window.append(vote)
        if vote and self.window.count(vote) >= config.OCR_CONFIRMATIONS:
            if self.confirmed and self.confirmed != vote:
                self.conflict = True
                self.confirmed = self.confirmed_at = None
            if not self.conflict and not self.confirmed:
                self.confirmed = vote
                self.confirmed_at = t
        return self.confirmed
