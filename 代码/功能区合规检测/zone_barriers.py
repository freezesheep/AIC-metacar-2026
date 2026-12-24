"""仅凭单帧外观提取橙白锥桶和橙红水马候选，不参与车辆名单或行驶控制。"""
from __future__ import annotations

import cv2
import numpy as np

Box = tuple[int, int, int, int]


def _cone_top(hsv: np.ndarray, parts, x, y, w, h) -> int | None:
    """锥桶有窄顶、浅色反光带和宽底，阴影下橙色可能偏红。"""
    for a, b, tw, th, area in parts:
        gap = y - b - th
        if not (.12*w <= tw <= .8*w and .25*h <= th <= h and .08*h <= gap <= .8*h
                and abs(a+tw/2-x-w/2) <= .3*w and area >= .35*tw*th):
            continue
        band = hsv[b+th:y, x:x+w]
        if ((band[:, :, 1] < 80) & (band[:, :, 2] > 135)).mean() > .28:
            return b
    return None


def barrier_boxes(frame: np.ndarray | None) -> list[tuple[str, Box]]:
    """水平相机的 BGR 原图，返回类别及全图坐标 (x, y, w, h)。"""
    if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3
            or frame.dtype != np.uint8 or min(frame.shape[:2]) < 32):
        return []
    horizon = frame.shape[0]//2
    hsv = cv2.cvtColor(frame[horizon:], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 81, 61), (18, 255, 255))
    mask |= cv2.inRange(hsv, (150, 81, 61), (179, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if not cv2.countNonZero(mask):
        return []
    parts = [p for p in cv2.connectedComponentsWithStats(mask)[2][1:].tolist() if p[4] >= 6]
    found = []
    for x, y, w, h, area in parts:
        if w < 6 or h < 7 or area < .4*w*h:
            continue
        # 水平相机下，用色块高度占底边到地平线的比例区分锥桶下段和整块水马。
        ratio = h/(y+h)
        if .12 <= ratio < .28:
            top = _cone_top(hsv, parts, x, y, w, h)
            if top is not None:
                found.append(("锥桶", (x, horizon+top, w, y+h-top)))
            continue
        if not (.28 <= ratio <= .62 and .45*h <= w <= 4*h and area >= .49*w*h):
            continue
        # 小块残缺车漆和入口处低饱和度的棕色地面不能作为水马。
        if (x == 0 or x+w == frame.shape[1]) and (h < 12 or w < h):
            continue
        if (hsv[y:y+h, x:x+w, 1] >= 125).mean() < .35:
            continue
        # 水马上方应露出蓝色场地，排除红色车身上方的车窗、车顶和号牌。
        strip = hsv[y-max(3, h//2):y, x:x+w]
        floor = cv2.inRange(strip, (94, 40, 145), (138, 164, 255))
        if cv2.countNonZero(floor) >= .55*floor.size:
            found.append(("水马", (x, horizon+y, w, h)))
    return found
