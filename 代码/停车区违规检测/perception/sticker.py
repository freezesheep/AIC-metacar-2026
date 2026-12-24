"""离线任务牌识别与车身编号识别，沿用上一项 VLA 工程的模型校验和任务牌裁剪。"""

import hashlib
import json
import math
import re
import unicodedata
from itertools import islice
from pathlib import Path

import cv2
import numpy as np

import config
from . import settings as cfg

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


def _panels(image):
    """按黄色连通域找候选，边缘截断或只有小楼号时交给全图检测。"""
    height, width = image.shape[:2]
    # 宽视场或高分辨率画面中，文字仍可读的任务牌也可能只占很小的比例。
    min_area = min(0.006 * width * height, 72 * 32)
    mask = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), *cfg.BOARD_HSV)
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



def sticker_id(text):
    value = "".join(unicodedata.normalize("NFKC", text).split())
    value = re.sub("[‐‑−－–—]", "-", value)
    return value if value in config.STICKER_IDS else None


def _rectified(image, contour, rect):
    """优先用四边形展开贴纸。缺角或弧形连通域回退到原始矩形。"""
    x, y, w, h = rect
    points = cv2.approxPolyDP(contour, 0.035 * cv2.arcLength(contour, True), True)
    if len(points) != 4 or not cv2.isContourConvex(points):
        return image[y:y+h, x:x+w]
    top, bottom = np.split(points.reshape(4, 2)[np.argsort(points[:, 0, 1])], 2)
    quad = np.float32([*sorted(top, key=lambda p: p[0]), *sorted(bottom, key=lambda p: -p[0])])
    target = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(quad, target), (w, h))


def _patches(image):
    """限定在车身区域内找有文字笔画的高对比贴纸，兼容白底、深底和有色底。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    options = []
    for mask in (cv2.inRange(hsv, (0, 0, 155), (179, 88, 255)),
                 cv2.inRange(hsv, (0, 98, 105), (179, 255, 255)),
                 cv2.inRange(hsv, (0, 0, 0), (179, 255, 68))):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = rect = cv2.boundingRect(contour)
            if w < 14 or h < 7 or not 1.14 <= w / h <= 6.5 or w * h > width * height * 0.52:
                continue
            if cv2.contourArea(contour) < 0.5 * w * h:
                continue
            patch = gray[y:y+h, x:x+w]
            # 排除车灯和车窗纯色区域。
            ink = np.count_nonzero(cv2.absdiff(patch[:, 1:], patch[:, :-1]) > 28, axis=1)
            if patch.std() < 22 or np.mean(ink >= 4) < 0.2:
                continue
            options.append((w * h, rect, contour))
    for _, rect, contour in sorted(options, key=lambda item: -item[0])[:cfg.STICKER_MAX_PATCHES]:
        yield _rectified(image, contour, rect)


class Reader:
    def __init__(self, engine=None):
        self.engine = engine

    def warmup(self):
        if self.engine is None:
            self.engine = _local_engine()

    def _text(self, frame, detect):
        self.warmup()
        # RapidOCR 的开关在引擎实例中保持，必须每次显式切换检测与单行模式。
        output = self.engine(frame, use_det=detect, use_cls=False, use_rec=True)
        return [(s.strip(), float(score)) for s, score in zip(output.txts or (), output.scores or ())
                if s.strip() and math.isfinite(score)]

    def board(self, frame):
        panels = list(islice(_panels(frame), 2))
        for panel in [p for p, _ in panels] + [frame]:
            lines = self._text(panel, True)
            # 路边楼名、地面编号不能替代任务牌。
            text = "".join(s for s, confidence in lines if confidence >= 0.76)
            if any(s in text for s in ("停车", "违停", "违规", "巡检", "巡逻", "秒内", "上报", "禁停")):
                return text
        return ""

    def sticker(self, body):
        choices = {}
        for patch in _patches(body):
            factor = max(1., 56 / patch.shape[0])
            patch = cv2.resize(patch, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            enhanced = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
            if np.median(enhanced) < 96:
                enhanced = 255 - enhanced
            for text, score in self._text(cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR), False):
                value = sticker_id(text)
                if value and score >= cfg.STICKER_MIN_SCORE:
                    choices[value] = max(choices.get(value, 0), score)
        if not choices and min(body.shape[:2]) >= 25:
            for text, score in self._text(body, True):
                value = sticker_id(text)
                # 全车图里只接受带有字母或连字符的编号，过滤裸车位号。
                if value and not value.isnumeric() and score >= cfg.STICKER_MIN_SCORE:
                    choices[value] = max(choices.get(value, 0), score)
        ranked = sorted(choices.items(), key=lambda pair: -pair[1])
        if not ranked or (len(ranked) > 1 and ranked[0][1] - ranked[1][1] < 0.12):
            return None, 0.0
        return ranked[0]
