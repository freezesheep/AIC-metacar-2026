"""平坦场地上的相机投影。世界坐标单位 m，图像按原始分辨率输入。"""
from dataclasses import dataclass
import math

import cv2
import numpy as np


# 近似车辆包围盒来自素材索引中的轿车与 SUV，偏航在半圈内边缘化。
_angles = np.arange(0, math.pi, math.pi / 36)
_C, _S = np.cos(_angles), np.sin(_angles)
_A = np.array([[1.99], [2.42]])
_B = np.array([[1.01], [1.09]])
MAX_RANGE_M = 22.0
RESOLUTION = 0.20
SIZE = 200
CENTER = SIZE // 2
PIXEL_TO_EGO = np.array([[0., -RESOLUTION, CENTER * RESOLUTION],
                         [-RESOLUTION, 0., CENTER * RESOLUTION],
                         [0., 0., 1.]])
_v, _u = np.indices((SIZE, SIZE))
_in_range = (_u - CENTER)**2 + (_v - CENTER)**2 <= (MAX_RANGE_M / RESOLUTION)**2


def rotation(data):
    roll, pitch, yaw = np.deg2rad([float(data.get(f"ori_{i}", 0)) for i in "xyz"])
    if not np.isfinite([roll, pitch, yaw]).all():
        raise ValueError("位姿角度无效")
    sr, sp, sy = np.sin([roll, pitch, -yaw])
    cr, cp, cy = np.cos([roll, pitch, -yaw])
    # SDK 航向顺时针，局部轴为前、左、上。
    return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array(
        [[cp, sr*sp, cr*sp], [0, cr, -sr], [-sp, sr*cp, cr*cp]])


@dataclass
class Observation:
    xy: np.ndarray
    label: str
    confidence: float
    sigma: float
    cameras: set
    partial: bool
    subtype: str | None = None
    radius: float = 0.


# 场景素材索引中地面两轴尺寸的近似值，半对角线用于朝向未知时的包围圆。
_BARRIER_FOOTPRINT = {"water_barrier": (1.50,.46), "guardrail": (4.00,.22),
                      "fence": (2.51,.43), "warning_board": (1.09,2.21)}


def barrier_radius(subtype, projected_width):
    size = _BARRIER_FOOTPRINT.get(subtype, (1.6,.55))
    prior = math.hypot(*size)*.5
    # 透视斜视会夸大投影宽度，端面对齐和画面截断会低估。保留尺寸下限，限制异常膨胀。
    return max(prior, min(2.35, max(1.45*prior, 1.65), .5*projected_width))


def _car_center(depth, left, right):
    """比较各朝向的投影宽度，同时补偿近侧轮胎与车身中心的距离。"""
    def support(q):
        # 投影边界满足 right_m - q * depth_m = ±support(q)。
        return (_A-.24)*abs(_S-q*_C) + (_B-.24)*abs(_C+q*_S) + .24*math.hypot(1, q)

    sl, sr = support(left), support(right)
    center_depth = depth + (_A-.43)*abs(_C) + (_B-.12)*abs(_S)
    center_right = ((left+right)*center_depth + sl-sr) / 2
    error = (left-right)*center_depth + sl + sr
    cost = 0.5 * (error / (.22 + .012 * depth))**2
    weights = np.exp(cost.min() - cost)
    weights /= weights.sum()
    d, r = (weights*center_depth).sum(), (weights*center_right).sum()
    spread = (weights*((center_depth-d)**2 + (center_right-r)**2)).sum()
    return np.array([d, r]), math.sqrt(spread + .15*abs(error).min()**2)


class Camera:
    def __init__(self, info, ego, attitude, image):
        self.id = str(info["id"])
        self.w = int(image.get("width", info["image_width"]))
        self.h = int(image.get("height", info["image_height"]))
        w0, h0 = int(info["image_width"]), int(info["image_height"])
        if min(self.w, self.h, w0, h0) <= 0:
            raise ValueError("图像尺寸无效")
        k = np.array(info["intrinsic_matrix"], float).reshape(3, 3)
        if not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError("相机内参无效")
        self.fx, self.cx = k[0, [0, 2]] * self.w / w0
        self.fy, self.cy = k[1, [1, 2]] * self.h / h0
        self.origin = np.r_[ego, 0.] + attitude @ [float(info["position"][i]) for i in "xyz"]
        if not np.isfinite(self.origin).all() or self.origin[2] <= .1:
            raise ValueError("相机高度或位置无效")
        self.axes = attitude @ rotation(info["orientation"])
        pixel = np.array([[self.cx, -self.fx, 0], [self.cy, 0, -self.fy], [1, 0, 0]])
        self.world_to_uv = pixel @ self.axes.T @ np.column_stack((np.eye(3)[:, :2], -self.origin))

    def project_box(self, box):
        label, confidence = str(box["label"]), float(box["confidence"])
        if label not in {"vehicle", "cone", "barrier"} or not 0 < confidence <= 1:
            raise ValueError("目标类别或置信度无效")
        coords = np.asarray(box["xyxy"], dtype=float)
        if coords.shape != (4,) or not np.isfinite(coords).all():
            raise ValueError("目标框格式无效")
        x1, y1, x2, y2 = coords.clip(0., (self.w, self.h, self.w, self.h))
        if x2 - x1 < 1 or y2 - y1 < 1:
            raise ValueError("目标框为空")
        # 大车框回归的边界常向内缩几个像素。轮胎被下沿裁掉或车身只露出
        # 一侧时，不能把框底当成准确的地面接触点。小车框和路障沿用 1 像素。
        margin = 1.
        if label == "vehicle" and y2-y1 >= .20*self.h:
            margin = max(1., min(.02*(y2-y1), .01*self.h))
        partial = bool(min(x1, self.w-x2, self.h-y2) <= margin)
        left, right = (x1-self.cx)/self.fx, (x2-self.cx)/self.fx
        q, v = (left+right)/2, (y2-self.cy)/self.fy
        ray = self.axes @ [1., -q, -v]
        if ray[2] >= -1e-5:
            return None
        depth = -self.origin[2] / ray[2]
        distance = depth * math.hypot(*ray[:2])
        if distance > MAX_RANGE_M:
            return None

        # 底边一像素扰动按平面反投影的局部导数传播到米。
        px = (1.15 if label == "vehicle" else .85) + (1-confidence)
        sigma = math.hypot(.10, px * distance * depth / (self.fy*self.origin[2]))
        xy = self.origin[:2] + depth * ray[:2]
        subtype, radius = None, 0.
        if label == "vehicle":
            if partial:
                # 被画面裁切时只能估计粗略占用，不能对车体宽度、朝向或速度作强约束。
                xy += ray[:2] * (1.18 / math.hypot(*ray[:2]))
            else:
                center, shape_sigma = _car_center(depth, left, right)
                xy += self.axes[:2, :2] @ [center[0]-depth, q*depth-center[1]]
                sigma = math.hypot(sigma, shape_sigma, .20)
        elif label == "barrier":
            sigma = math.hypot(sigma, .32)
            kind = box.get("subtype")
            subtype = kind if isinstance(kind,str) and kind in _BARRIER_FOOTPRINT else None
            radius = barrier_radius(subtype, depth*(right-left))
            if partial:
                sigma = math.hypot(sigma, radius*.65)
        if partial:
            sigma = math.hypot(sigma, 1.35 if label == "vehicle" else .45)
        return Observation(xy, label, confidence, sigma, {self.id}, partial, subtype, radius)

    def ground_grid(self, surface, boxes, pixel_to_world):
        surface = np.asarray(surface)
        if surface.shape != (self.h, self.w) or surface.dtype != np.uint8:
            raise ValueError("地面分类尺寸或类型无效")
        masked = surface.copy()
        masked[masked > 3] = 0
        for box in boxes:
            x1, y1, x2, y2 = np.rint(box["xyxy"]).clip(0, (self.w, self.h, self.w, self.h)).astype(int)
            masked[y1:y2, x1:x2] = 0
        mapping = self.world_to_uv @ pixel_to_world
        ground = cv2.warpPerspective(masked, mapping, (SIZE, SIZE),
                                     flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        # 齐次映射也会投影相机背面的点，须显式剔除。
        valid = mapping[2, 0]*_u + mapping[2, 1]*_v + mapping[2, 2] > .1
        ground[~(valid & _in_range)] = 0
        return ground
