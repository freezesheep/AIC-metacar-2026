"""从前视 BGR 原图定位黄色规则牌，按行保留 OCR 实际读数，不推断规则内容。"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

Box = tuple[int, int, int, int]
MODEL_NAME = "PP-OCRv6_rec_small.onnx"
MODEL_SHA256 = "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884"


def _valid(frame) -> bool:
    return (isinstance(frame, np.ndarray) and frame.dtype == np.uint8
            and frame.ndim == 3 and frame.shape[2] == 3 and frame.size > 0)


def _lines(frame: np.ndarray, box: Box) -> list[tuple[Box, int]]:
    """按暗色笔画的水平投影分行。返回带留白的原图框及未放大的字高。"""
    left, top, width, height = box
    # 黄牌和黑框之间有抗锯齿色边。去掉边缘，避免把整条边框当作文字。
    mx, my = max(2, round(width * .025)), max(1, round(height * .018))
    region = frame[top + my:top + height - my, left + mx:left + width - mx]
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    fg, bg = np.percentile(gray, (4, 80))
    ink = gray < bg - max(25, .30 * (bg - fg))
    active = np.flatnonzero(ink.mean(axis=1) >= .035)
    if not active.size:
        return []
    lines = []
    # 对较大的牌面，单个字中间可能有窄的水平空隙。
    runs = np.split(active, np.flatnonzero(np.diff(active) > max(1, height // 45)) + 1)
    for run in runs:
        y0, y1 = int(run[0]), int(run[-1]) + 1
        h = y1 - y0
        if h < max(4, .055 * height) or h > height * .48:
            continue
        cols = np.flatnonzero(ink[y0:y1].any(axis=0))
        x0, x1 = int(cols[0]), int(cols[-1]) + 1
        if x1 - x0 < max(1.5 * h, .14 * width):
            continue
        px, py = max(2, round(h * .4)), max(1, round(h * .23))
        x0, x1 = max(1, mx + x0 - px), min(width - 1, mx + x1 + px)
        y0, y1 = max(0, my + y0 - py), min(height, my + y1 + py)
        lines.append(((left + x0, top + y0, x1 - x0, y1 - y0), h))
    return lines


def detect_board(frame: np.ndarray | None) -> Box | None:
    """返回完整黄色牌面内部的 (x, y, 宽, 高)，排除未加载的黑牌和无文字的黄块。"""
    if frame is None or not _valid(frame):
        return None
    rows, cols = frame.shape[:2]
    yellow = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), (14, 95, 104), (42, 255, 255))
    # 靠近后黑边外的细黄圈可能闭合。按连通域筛选，避免外圈遮蔽内部牌面。
    _, _, stats, _ = cv2.connectedComponentsWithStats(yellow, connectivity=4)
    candidates = []
    for component in stats[1:]:
        x, y, w, h, area = map(int, component)
        if w < max(45, cols * .07) or h < 18 or not 1.5 <= w / h <= 3.4:
            continue
        if min(x, y, cols - x - w, rows - y - h) <= 0 or y + h / 2 > .65 * rows:
            continue
        if area < .55 * w * h:
            continue
        if _lines(frame, (x, y, w, h)):
            candidates.append((x, y, w, h))
    # 本阶段只处理单牌入口。地图未给牌杆坐标，不能按面积把另一块牌关联到正前方区域。
    return candidates[0] if len(candidates) == 1 else None


def _variants(crop: np.ndarray) -> list[np.ndarray]:
    """保留原色，另试不同横纵比例的灰度拉伸，适应车载相机的非方形像素。"""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    low, high = np.percentile(gray, (1, 85))
    contrast = np.clip((gray.astype(np.float32) - low) * (255 / max(1, high - low)), 0, 255)
    enhanced = cv2.cvtColor(contrast.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    w = 48 * crop.shape[1] / crop.shape[0]
    return [cv2.resize(src, (round(w * ratio), 48), interpolation=cv2.INTER_CUBIC)
            for src, ratio in ((crop, .8), (enhanced, .75), (enhanced, 1.0))]


def _rank(texts, scores) -> list[dict]:
    # 只从真实读数中选择，不按预设规则补字。同一帧多次预处理只计为一帧。
    groups = {}
    for text, score in zip(texts, scores):
        key = "".join(text.split())
        if not key or not np.isfinite(score):
            continue
        hit = groups.setdefault(key, dict(text=text.strip(), score=0., votes=0))
        hit["votes"] += 1
        if score > hit["score"]:
            hit.update(text=text.strip(), score=float(score))
    longest = max(map(len, groups), default=0)

    def quality(key):
        hit = groups[key]
        # 极短残片即使单字分数高，也不能挤掉完整行。
        return len(key) >= .65 * longest, hit["score"] + .03 * hit["votes"]

    return [groups[key] for key in sorted(groups, key=quality, reverse=True)]


class BoardReader:
    """连接前创建一次。按行批量调用 RapidOCR 3.9.2 的本地识别器。"""

    def __init__(self):
        import rapidocr
        from rapidocr.ch_ppocr_rec import TextRecognizer
        from rapidocr.utils.parse_parameters import ParseParams

        if not rapidocr.__file__:
            raise RuntimeError("未找到本地 RapidOCR 安装目录")
        root = Path(rapidocr.__file__).resolve().parent
        model = root / "models" / MODEL_NAME
        if not model.is_file() or hashlib.sha256(model.read_bytes()).hexdigest() != MODEL_SHA256:
            raise RuntimeError(f"RapidOCR 本地模型缺失或校验不符，请检查 {model}")
        config = ParseParams.load(root / "config.yaml")
        config.Rec.model_path = str(model)  # 显式路径，模型已内嵌字典，不触发下载。
        config.Rec.font_path = None
        config.Rec.engine_cfg = config.EngineConfig.onnxruntime
        config.Rec.engine_cfg.intra_op_num_threads = 2
        config.Rec.engine_cfg.inter_op_num_threads = 1
        self.recognizer = TextRecognizer(config.Rec)

    def read(self, frame: np.ndarray, box: Box | None) -> list[dict]:
        from rapidocr.ch_ppocr_rec import TextRecInput

        if not _valid(frame) or box is None:
            return []
        x, y, w, h = box
        if min(x, y) < 0 or w < 12 or h < 8 or x + w > frame.shape[1] or y + h > frame.shape[0]:
            return []
        lines = _lines(frame, box)
        if not lines:
            return []
        batch = []
        for (x, y, w, h), _ in lines:
            batch.extend(_variants(frame[y:y+h, x:x+w]))
        result = self.recognizer(TextRecInput(img=batch, return_word_box=False))
        n = len(batch) // len(lines)
        output = []
        for i, (rect, ink_height) in enumerate(lines):
            group = slice(i * n, (i + 1) * n)
            hits = _rank(result.txts[group], result.scores[group])
            # 保留未识别行，避免一条规则丢失时将其他行误判为完整牌面。
            best = hits[0] if hits else {"text": "", "score": 0.0}
            output.append(dict(text=best["text"], score=best["score"], box=list(rect),
                               ink_height=ink_height, candidates=hits))
        return output
