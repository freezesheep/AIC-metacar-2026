"""车门小字的定向复读。整行和首字母来自同一张照片，只能算一次观测。"""
import re

import cv2
import numpy as np

import config
from .door_ocr import straighten


_GAMMA = (255 * np.power(np.arange(256) / 255, .7)).astype(np.uint8)


def left_edge_tail(image, box, reader):
    """首字母出画时，连字符也更靠左。两种宽度都读出相同的完整尾号才作旁证。"""
    if box[0] != 0 or box[2] >= image.shape[1]:
        return []
    row = straighten(image, box)
    if row is None:
        return []
    results = []
    for width in (60, 80):
        tail = cv2.resize(255-row[3:-3, 40:], (width, 48), interpolation=cv2.INTER_CUBIC)
        words = reader._text(cv2.cvtColor(tail, cv2.COLOR_GRAY2BGR), False)
        if len(words) != 1 or words[0][1] < .85:
            return []
        results.append(words[0])
    text, score = max(results, key=lambda item: item[1])
    if (results[0][0] != results[1][0] or score < .90
            or not any(text == code[1:] for code in config.STICKER_IDS)):
        return []
    return [dict(text=text, score=round(score, 4), variant="左缘尾号复读")]


def reread(image, box, reader):
    """对疑难车门框增加两次单行识别，保留模型实际读到的完整编号或字母。"""
    x, y, w, h = box
    height, width = image.shape[:2]
    if min(x, y) < 0 or min(w, h) <= 0 or x+w > width or y+h > height:
        raise ValueError("车门文字框超出图像")
    if w < 20 or h < 5 or x == 0 or x+w == width or y == 0 or y+h == height:
        return []
    row = straighten(image, box)
    if row is None:
        return []

    # 先提亮弱笔画再压缩整行，减轻画面边缘的横向拉伸。首字母保留原对比度。
    # 拉直后宽 160 像素，左侧 75 像素覆盖首字母和连字符，避开两位尾号。
    reads = []
    for name, patch, size, pattern in (
        ("小字复读", cv2.LUT(row, _GAMMA), (88, 48), r"[A-Z]-[0-9]{2}"),
        ("首字母", row[:, :75], (36, 48), r"[A-Z]-?"),
    ):
        compact = cv2.resize(patch, size, interpolation=cv2.INTER_CUBIC)
        bgr = cv2.cvtColor(255-compact, cv2.COLOR_GRAY2BGR)
        for text, score in reader._text(bgr, False):
            if re.fullmatch(pattern, text):
                reads.append(dict(text=text, score=float(score), variant=name, mirrored=False))
    return reads
