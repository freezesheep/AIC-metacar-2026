"""水平环视相机中的银灰车外观候选。单帧颜色不能确定目标是否在移动。"""
from __future__ import annotations

import cv2
import numpy as np


def _silver_body(patch: np.ndarray, roof: np.ndarray, *, partial=False) -> bool:
    hue, sat, val = cv2.split(patch)
    # 银车玻璃与背光侧面会反射蓝色场地。排除明亮的蓝漆和其他大面积彩色车漆。
    blue = (hue >= 93) & (hue <= 130)
    dark = blue & (val < 136)
    if dark.mean() < .28 or (blue & (sat > 200) & (val > 125)).mean() > .24:
        return False
    glass = dark & (sat > 180) & (val < 110)
    if glass.mean() < .08 or (~blue & (sat > 100) & (val > 65)).mean() > .04:
        return False

    # 正面常有大块银灰反光，背光侧面主要呈中等饱和度的蓝灰色。
    side = (dark & (val >= 50) & (sat >= 115) & (sat < 205)).mean()
    silver = ((sat < 70) & (val > 100) & (val < 236) & ((hue >= 90) | (val < 170))).mean()
    if side < .09 or (silver < .035 and side < .22):
        return False
    h, w = patch.shape[:2]
    if (partial or h < 16) and silver < .10:
        return False
    if h < 16 and (dark.mean() < .4 or w > 3*h):
        return False

    # 向上查看候选外的黄色号牌、篷布与绿色车厢，排除停车目标。
    hue, sat, val = cv2.split(roof)
    yellow = (hue >= 12) & (hue <= 39) & (sat > 55) & (val > 75)
    green = (hue >= 41) & (hue < 92) & (sat >= 30) & (val >= 15)
    # 规则牌与邻车的篷顶可能落入车顶检查带。仅对车窗和侧板都清晰的
    # 近景银车放宽遮挡比例，远景仍要求大面积银色反光。
    if h >= 22 and side >= .2 and glass.mean() >= .2:
        return (yellow | green).mean() < .075
    wide_silver = w > 4*h and silver > .18
    return (yellow | green).mean() < (.018 if h < 22 and not wide_silver else .05)


def _separate_car(mask: np.ndarray, hsv: np.ndarray, x, y, w, h):
    """超宽连通块中按连续暗色车窗定位车身，裁掉邻车后重新检查车漆及车顶。"""
    cols = np.flatnonzero(mask.mean(axis=0) > .35)
    if not cols.size:
        return None
    group = max(np.split(cols, np.flatnonzero(np.diff(cols) > 4)+1), key=len)
    left = max(x, x+int(group[0])-h//2)
    right = min(x+w, x+int(group[-1])+1+h//2)
    if not 24 <= right-left <= 4*h:
        return None
    roof = hsv[max(0, y-round(.4*h)):y+round(.6*h), left:right]
    if _silver_body(hsv[y:y+h, left:right], roof, partial=True):
        return left, y, right-left, h
    return None


def _without_cone(hsv, dark, box):
    """竖向闭运算可能把锥桶底座接到银车上。测距应取车身下沿，不能取底座。"""
    x, y, w, h = box
    if x == 0 or x+w == hsv.shape[1] or w < 3*h or h < 20:
        return box
    patch = hsv[y:y+h, x:x+w]
    hue, sat, val = cv2.split(patch[h//2:])
    orange = (((hue < 20) | (hue >= 155)) & (sat > 68) & (val > 75)).astype(np.uint8)
    if cv2.countNonZero(orange) < 10:
        return box
    # 核对闭运算前的暗色车身与独立橙色块。只有车身完整且底边被小块拉低才收紧。
    parts = cv2.connectedComponentsWithStats(dark)[2][1:].tolist()
    if not parts:
        return box
    a, b, width, height, size = max(parts, key=lambda p: p[4])
    if (size < .85*cv2.countNonZero(dark) or width < .65*w or height < .6*h
            or h-b-height < 4 or b > 2):
        return box
    for u, v, cw, ch, area in cv2.connectedComponentsWithStats(orange)[2][1:].tolist():
        if (10 <= area and .45 <= cw/ch <= 2. and cw < .15*w and ch < .3*h
                and v+h//2 >= b+height-3 and h-v-h//2-ch <= 5):
            return x+a, y+b, width, height
    return box


def silver_boxes(frame: np.ndarray | None) -> list[tuple[int, int, int, int]]:
    """返回原图上的 (x, y, 宽, 高)。保留画面边缘的近车，供后续核对截断情况。"""
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 32):
        return []
    top = frame.shape[0] // 2 + 3
    hsv = np.asarray(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    # 竖向连接车窗和车底，尽量保留相邻车辆间的横向间隔。
    dark = np.asarray(cv2.inRange(hsv[top:], (93, 0, 0), (130, 255, 135)))
    mask = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((17, 9), np.uint8))
    boxes = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:].tolist():
        # 远离地平线的零碎轮胎、地面阴影及主车引擎盖不单独计为车体。
        if w < 24 or h < 15 or not .70 <= w/h <= 6 or area < .3*w*h or y > .5*h:
            continue
        y += top
        roof = hsv[max(0, y-round(.4*h)):y+round(.6*h), x:x+w]
        if w <= 5.5*h and _silver_body(hsv[y:y+h, x:x+w], roof):
            raw = dark[y-top:y-top+h, x:x+w]
            boxes.append(_without_cone(hsv, raw, (x, y, w, h)))
        elif w > 5*h and h <= 24:
            part = _separate_car(dark[y-top:y-top+h, x:x+w] != 0, hsv, x, y, w, h)
            if part is not None:
                boxes.append(part)
    return boxes


def distant_boxes(frame: np.ndarray | None) -> list[tuple[int, int, int, int]]:
    """仅供预警的远景侧向小车。宁可在车身重叠时丢点，也不把邻车的车底用于测速。"""
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 48):
        return []
    # 地平线附近只保留窄带。远处车窗和停车目标可能仅隔 3 px，减小连接范围。
    top = frame.shape[0]//2+3
    hsv = cv2.cvtColor(frame[top-8:top+20], cv2.COLOR_BGR2HSV)
    dark = cv2.inRange(hsv[8:], (93, 0, 0), (130, 255, 135))
    mask = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((7, 3), np.uint8))
    boxes = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:].tolist():
        if (y > 2 or not 9 <= h < 15 or w < 24 or not 1.7*h <= w <= 5*h
                or area < .6*w*h or x == 0 or x+w >= frame.shape[1]):
            continue
        _, sat, val = cv2.split(hsv[y+8:y+8+h, x:x+w])
        body = dark[y:y+h, x:x+w] != 0
        # 银车蓝灰色车门及暗色车窗。排除反光蓝漆与背景色块。
        side = body & (val >= 50) & (sat >= 115) & (sat < 205)
        glass = body & (sat > 180) & (val < 110)
        if (body.mean() < .40 or side.mean() < .17 or glass.mean() < .13
                or ((sat > 200) & (val > 125)).mean() > .18):
            continue
        hue, sat, val = cv2.split(hsv[y:y+8+h//2, x:x+w])
        # 有色车顶、黄篷和号牌不能作为侧方来车。
        if ((hue >= 12) & (hue < 92) & (sat >= 35) & (val >= 25)).mean() > .025:
            continue
        boxes.append((x, top+y, w, h))
    return boxes
