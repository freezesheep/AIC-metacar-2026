"""用车窗、车身和下缘联合提取仿真中横停车辆的可见占用边界。"""

from __future__ import annotations

import math

import cv2
import numpy as np

import config


def _contact_bands(bottom, horizon, fx, fy, z):
    """按地面实际尺寸分带。深度跳变处重新分段，避免把近车和远车连成墙。"""
    i = 0
    while i < len(bottom):
        if bottom[i] <= horizon:
            i += 1
            continue
        rise = bottom[i] - horizon
        count = max(3, round(0.82 * fx * rise / (fy * z)))
        rows = bottom[i:i + count]
        jump = np.flatnonzero(np.abs(rows - bottom[i]) > max(3, 0.27 * rise))
        n = int(jump[0]) if jump.size else len(rows)
        if n >= max(2, count // 3):
            # 车底常有蓝色阴影。取局部中值，避免单列阴影把整车推近。
            yield i, i + n, float(np.median(rows[:n]))
        i += n


def vehicle_edges(image, model):
    """返回一组有重叠的车身边缘占用点，每点带独立的距离误差和像素范围。

    相机俯仰已由 GroundProjection 校验。车顶以上的楼窗、地面纹理和车头
    不参与车底估距。只推断可见边缘，横向一排车不能用外接圆填满中间通道。
    """
    height, width = image.shape[:2]
    fx, fy = model.fx * width, model.fy * height
    cx, cy = model.cx * width, model.cy * height
    scale = height / 480
    y0 = max(0, round(cy + 2 * scale))
    y1 = min(round(height * 0.84), math.ceil(cy + fy * model.z / model.near_depth))
    if y1 - y0 < 10:
        return
    roi = image[y0:y1]
    blue, green, red = cv2.split(roi)
    hue, sat, value = cv2.split(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV))
    cool = cv2.subtract(blue, red)
    # 银色车的门板反射天光，车窗更暗。深色车还需窗下的轮胎或车底明暗变化。
    glass = (hue >= 92) & (hue <= 135) & (sat >= 78) & (value <= 158) & (cool >= 18)
    shade = (value <= 105) & (blue >= green) & (cool >= 4)
    cold = glass | shade | ((cool >= 5) & (value < 214))
    edge = cv2.dilate(cold.astype(np.uint8), np.ones((5, 5), np.uint8))
    # 中性银漆只能填补车体内的空缺，不能让整片阴影连到车底。
    paint = (edge != 0) & (sat <= 40) & (value < 153) & (blue >= red)
    mask = (cold | paint).astype(np.uint8)
    size = max(1, round(1.4 * scale)) * 2 + 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((size + 2, size), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for i in range(1, count):
        x, y, w, h, area = map(int, stats[i])
        if w < 8 or h < 7 or area < w * h * 0.19:
            continue
        # 车窗应在地平线下不远处，且轮廓要到达相机可测量的近地面。
        rise = y0 + y + h - cy
        if y0 + y - cy > 0.44 * rise or rise < fy * model.z / config.VEHICLE_VIEW_M:
            continue
        patch = np.s_[y:y + h, x:x + w]
        body = labels[patch] == i
        glass_roi = glass[patch] & body
        # 一整块纯色、只有窄立柱或只有地上阴影都不足以说明有车。
        if np.count_nonzero(glass_roi[:max(3, h // 2)].any(axis=0)) < max(4, w * 0.09):
            continue
        if np.ptp(value[patch][body]) < 42:
            continue
        bottom = y0 + y + h - 0.5 - np.argmax(body[::-1], axis=0)
        bottom[~body.any(axis=0)] = cy
        # 被视野下缘截断时没有可信接地点，沿用先前的多帧观测。
        bottom[bottom >= y1 - 1] = cy
        for left, right, row in _contact_bands(bottom, cy, fx, fy, model.z):
            depth = fy * model.z / (row - cy)
            if not model.near_depth <= depth <= config.VEHICLE_VIEW_M:
                continue
            across = (x + (left + right) / 2 - cx) * depth / fx
            if math.hypot(depth, across) > 22:
                continue
            # 局部前后窗、轮胎可能分居相邻列。只在本段一米左右的邻域取证。
            margin = max(3, round(1.0 * fx / depth))
            a, b = max(0, left - margin), min(w, right + margin)
            end = min(h, round(row - y0 - y) + 1)
            cut = max(2, round((row - cy) * 0.54 + cy - y0 - y))
            if end <= cut or (b - a) * depth / fx < 0.75:
                continue
            windows = glass_roi[:cut, a:b]
            base = shade[patch][cut:end, a:b] & body[cut:end, a:b]
            if windows.mean() < 0.035 or base.mean() < 0.045:
                continue
            if body[:end, left:right].mean() < 0.43:
                continue
            span = (right - left) * depth / fx
            sigma = math.hypot(0.042 * depth, 1.35 * scale * depth / (row - cy))
            confidence = 0.86 if windows.mean() > 0.12 and base.mean() > 0.12 else 0.68
            box = x + left, y0 + y, right - left, end
            yield depth, across, min(0.64, max(0.41, 0.55 * span)), sigma, confidence, box
