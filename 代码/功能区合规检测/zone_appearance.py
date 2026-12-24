"""车身小图分类。只辅助关联和补拍，不直接决定车型、违规或是否让行。"""
from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).with_suffix(".json")
LABELS = ("银色车", "棕色", "蓝色", "红色", "三轮车")
FEATURES = 12*4 + 4*4 + 12 + 1


def features(frame, box):
    """用车身内的色相、饱和度和亮度分布，不使用位置、机位、时刻或车号。"""
    x, y, w, h = box
    if w < 8 or h < 6 or min(x, y) < 0 or x+w > frame.shape[1] or y+h > frame.shape[0]:
        return None
    # 避开框边缘的地面及车轮阴影，保留侧向和正面车漆。
    roi = frame[y:y+h-h//8, x+w//10:x+w-w//10]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # 红漆在背光中偏紫，正面受光时色相会跨过 179/0 的环形边界。
    hue, saturation = hsv[:, :, 0], hsv[:, :, 1]
    hue[((hue >= 153) | (hue < 5)) & (saturation >= 128)] = 170
    hs = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256])
    sv = cv2.calcHist([hsv], [1, 2], None, [4, 4], [0, 256, 0, 256])
    # 对有明显车漆的像素单独统计色相，减轻曝光变化导致的明度偏差。
    paint = hs[:, 2:].sum(axis=1)
    hist = np.concatenate((hs.ravel(), sv.ravel(), paint)) / (roi.shape[0]*roi.shape[1])
    return np.append(np.sqrt(hist), 1.)


@lru_cache(maxsize=1)
def weights():
    try:
        model = json.loads(MODEL.read_text(encoding="utf-8"))
        matrix = np.asarray(model["weights"], dtype=float)
        if (model["version"] != 1 or tuple(model["labels"]) != LABELS
                or matrix.shape != (len(LABELS), FEATURES) or not np.isfinite(matrix).all()):
            raise ValueError("特征或权重不匹配")
        return matrix
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logging.getLogger(__name__).warning("未启用车身分类，沿用原识别流程，%s", exc)
        return None


def classify(frame, box):
    matrix = weights()
    if matrix is None:
        return None
    vector = features(frame, box)
    if vector is None:
        return None
    logits = matrix @ vector
    scores = np.exp(logits-logits.max())
    return LABELS[int(scores.argmax())], round(float(1./scores.sum()), 4)
