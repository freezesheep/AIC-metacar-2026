"""停车场车身粗定位。远处或相连轮廓只提示有车，不能据此计数。"""

import cv2
import numpy as np

from . import settings as cfg


def _silhouettes(image, camera):
    # 实采路面明亮，车窗、轮胎和车漆较暗或饱和。排除黄色网格和白线。
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hue, sat, _ = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    mask = ((gray < 92) | ((sat > 115) & ((hue < 15) | (hue > 42)))).astype("uint8")
    # 地面反投影分母过零处是地平线。留出两行去掉远处连成片的天际线。
    a, b, c = camera.inverse[2]
    if b <= 0:
        return
    horizon = -(a * np.arange(camera.w) + c) / b
    mask[np.arange(camera.h)[:, None] < np.rint(horizon) + 2] = 0
    bottom = int(camera.h * cfg.MAX_OCCLUSION_ROW)
    mask[bottom:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if x <= 0 or x+w >= camera.w or y+h >= bottom:
            continue
        if w >= 8 and h >= 6 and cv2.contourArea(contour) >= 0.32*w*h:
            yield [x, y, w, h]


def find_cars(image, camera):
    """返回像素框 [x,y,w,h] 和估计世界中心。score 只作排序，非统计概率。

    coarse=True 的远景、车群只用于安排走近观察，不作独立车辆或编号证据。
    """
    if image is None or image.shape != (camera.h, camera.w, 3):
        raise ValueError("车辆定位需要与相机标定分辨率一致的 BGR 图")
    result = []
    for box in _silhouettes(image, camera):
        x, y, w, h = box
        foot = camera.ground([[x+(w-1)/2, y+h-1]])[0]
        ray = foot - camera.origin[:2]
        distance = float(np.linalg.norm(ray))
        if not 1.0 < distance < 45.0:
            continue
        depth = float(ray @ camera.forward)
        span = w * depth / camera.fx
        # 斜视时同一宽度在画面边缘更大，按视线垂直方向近似换算。
        width = span * depth / distance
        height = h * depth / camera.fy
        if not (1.15 <= width <= 10 and 0.78 <= height <= 2.5):
            continue
        # 从车底向远处移动约半个车深。窄面按车头/尾，宽面按车侧。
        offset = float(np.interp(width, [cfg.CAR_WIDTH, 3.6], [cfg.CAR_LENGTH/2, cfg.CAR_WIDTH/2]))
        center = foot + ray * (offset / distance)
        coarse = distance + offset > cfg.MAX_OBJECT_RANGE or span > 5.6 or h < 12
        score = min(1., h/32) * min(1., 12./distance)
        result.append(dict(center=center.tolist(), box=box, distance=distance+offset,
                           coarse=coarse, score=min(score, 0.35 if coarse else 1.)))
    return sorted(result, key=lambda car: car["distance"])
