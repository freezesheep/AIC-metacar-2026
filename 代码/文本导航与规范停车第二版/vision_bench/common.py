"""评测集与回归脚本共用的小工具：侧视相机旋转、框匹配与图片解码。"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import cv2
import numpy as np


def image(path):
    pixels = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if pixels is None:
        raise ValueError(f"无法解码 {path}")
    return pixels


def rotate_view(camera, pose, shape):
    """右/左/后视相机转到虚拟车头朝向，与 control/avoidance.py `_SideView` 相同。"""
    data = copy.deepcopy(camera)
    angle = math.radians(math.remainder(data["orientation"]["ori_z"], 360))
    c, s = math.cos(angle), math.sin(angle)
    p = data["position"]
    p["x"], p["y"] = c * p["x"] - s * p["y"], s * p["x"] + c * p["y"]
    data["orientation"]["ori_z"] = 0.0
    data["frame_shape"] = list(shape)
    return data, (pose[0], pose[1], pose[2] - angle)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    common = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - common
    return common / union if union > 0 else 0.0


def match_boxes(pred_boxes, gt_boxes, threshold):
    """贪心一对一匹配（按 IoU 从高到低）。返回 [(预测下标, 标注下标, iou)] 与未匹配下标。"""
    pairs = sorted(((iou(p, g), pi, gi) for pi, p in enumerate(pred_boxes)
                    for gi, g in enumerate(gt_boxes)), reverse=True)
    used_p, used_g, matched = set(), set(), []
    for value, pi, gi in pairs:
        if value < threshold or pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        matched.append((pi, gi, round(value, 3)))
    return matched, [i for i in range(len(pred_boxes)) if i not in used_p], \
        [i for i in range(len(gt_boxes)) if i not in used_g]


def xywh_to_xyxy(box):
    x, y, w, h = box
    return [float(x), float(y), float(x + w), float(y + h)]
