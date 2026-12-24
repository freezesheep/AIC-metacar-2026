"""水平相机中的静止车轮廓、交通锥、红白路栏和银色护栏。主车中心为原点，前、右为正。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

import config
from perception.camera import GroundProjection
from perception.guardrail import projected_rails
from perception.vehicle_edges import vehicle_edges


@dataclass(frozen=True)
class Detection:
    kind: str
    forward: float
    right: float
    radius: float
    sigma: float  # 纵向测距不确定度，供多帧融合使用
    confidence: float
    box: tuple[int, int, int, int]  # 原始图像 x、y、宽、高
    half_edge: tuple[float, float] = (0.0, 0.0)  # 车辆底边或护栏中心到端点的前、右分量（米）
    wall_suspect: bool = False  # 底边贴近楼体且框形状异常，需补充观测
    tiny_cone: bool = False  # 背光轮廓可用像素过少，跟踪时增加一次确认
    weak_vehicle: bool = False  # 弱置信度小车须额外复核，保留原始置信度
    subtype: str = ""  # 路障子类：water_barrier/guardrail/fence/warning_board；旧检测为空


def _masks(roi):
    hue, sat, value = cv2.split(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV))
    # 远处的橙锥受天空反光影响，橙色区域饱和度常低于红色反光条。
    orange = (hue >= 4) & (hue <= 19) & (sat >= 80)
    red = (orange | (((hue <= 21) | (hue >= 168)) & (sat >= 112))) & (value >= 60)
    white = (sat < 60) & (value > 170)

    # 路面颜色仅用于检查路障是否接地，不能反向把非路面色判成障碍。
    h, w = hue.shape
    patch = np.s_[2 * h // 3 :: 4, w // 4 : 3 * w // 4 : 4]
    v0, s0 = float(np.median(value[patch])), float(np.median(sat[patch]))
    ground = (
        (value > max(48, min(105, v0 * 0.60)))
        & (value < 248)
        & (sat < max(85, min(135, s0 + 50)))
        & ((hue < 43) | (sat < 32))
        & ~red
    )
    return red, white, ground, value < max(48, v0 * 0.55)


def _cone_score(color, white):
    """白反光带可能把同一交通锥分成多段。小锥在远处可能只剩几像素。"""
    h, w = color.shape
    if color.mean() < 0.18 or not color[-1].any():
        return 0.0
    widths = color.sum(axis=1)
    third = max(1, h // 3)
    tapered = widths[:third].max() < 0.82 * widths[-third:].max()
    middle = white[third:-third, w // 3 : w - w // 3]
    stripe = middle.mean(axis=1).max() >= 0.5 and widths[:third].any() and widths[-third:].any()
    if not (tapered or stripe):
        return 0.0
    return float(0.64 + 0.14 * tapered + 0.14 * stripe + 0.03 * (w >= 5))


def _barrier_score(red, white):
    """横向路障要有连续多行红白交替色带，不能仅凭一个矩形或一条白线。"""
    h, w = red.shape
    if red.mean() < 0.22 or white.mean() < 0.18:
        return 0.0
    # 每行只数有一定宽度的连续色段，容许斜条纹和抗锯齿造成的缝隙。
    colors = red.astype(np.int8) - white.astype(np.int8)
    min_run = max(2, round(w * 0.04))
    striped = 0
    for row in colors:
        cuts = np.flatnonzero(np.diff(row)) + 1
        bounds = np.r_[0, cuts, w]
        runs = row[bounds[:-1]]
        widths = np.diff(bounds)
        keep = (runs != 0) & (widths >= min_run)
        if widths[keep].sum() >= 0.65 * w and np.count_nonzero(np.diff(runs[keep])) >= 3:
            striped += 1
    return 0.88 if striped >= max(3, math.ceil(0.45 * h)) else 0.0


def _touches_ground(ground, x, y, w, h):
    # 底边外必须看到地面，且物体下半部至少有一侧与路面相邻。
    margin = max(2, min(9, h // 4))
    bottom = y + h
    if ground[bottom : bottom + margin, x : x + w].mean() < 0.45:
        return False
    strip = ground[bottom - max(2, h // 3) : bottom]
    left = strip[:, max(0, x - margin) : x]
    right = strip[:, x + w : x + w + margin]
    return left.mean() >= 0.45 or right.mean() >= 0.45


def _distant_mask(roi, horizon, focal_height):
    """只在约 10～22 m 的地面投影带内找背光锥桶，竖向跨过反光带。"""
    start = max(0, int(horizon))
    end = min(len(roi), math.ceil(horizon + focal_height / 10) + 3)
    mask = np.zeros(roi.shape[:2], np.uint8)
    if end - start < 5:
        return mask
    b, g, r = cv2.split(roi[start:end])
    dim = (r >= b) & (r < 128) & (g < 128)
    mask[start:end] = cv2.morphologyEx(
        dim.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8),
        borderType=cv2.BORDER_CONSTANT, borderValue=0,
    )
    return mask


def _distant_score(roi, mask, x, y, w, h):
    """闭运算只用于连接轮廓，锥身、底座和接地点都要回到原图核实。"""
    shape = mask[y:y + h, x:x + w]
    widths = shape.sum(axis=1)
    third = max(1, h // 3)
    foot = widths[-third:].max()
    if foot < 0.70 * w or widths[:third].max() >= 0.75 * foot or widths[-1] < 0.5 * w:
        return 0.0
    b, g, r = cv2.split(roi[y:y + h, x:x + w])
    warm = cv2.subtract(r, b)
    warm[(shape == 0) | (r < g) | (r >= 128)] = 0
    if np.count_nonzero(warm >= 8) < 2:
        return 0.0
    # 水泥地的暖色在细栏杆上也会残留。要求底部有横向分布的橙色实像素，
    # 或者看到背光锥桶的宽黑底座。不能只凭上部几个暖色点推断底座。
    black_base = np.count_nonzero((np.maximum(r[-1], g[-1]) < 55) & (shape[-1] > 0)) >= w / 2
    orange = (warm >= 16) & (4 * warm.astype(np.int16) >= r)
    colored_base = np.count_nonzero(orange[-max(2, third):].any(axis=0)) >= w / 2
    if not (black_base or colored_base):
        return 0.0

    # 确认物体在底边结束。若深色立柱继续向下，或旁边多排明暗细线相连，
    # 孤立的小色块不足以证明有锥桶。强颜色和黑底同时出现时容许背景杂乱。
    bottom = y + h
    floor = np.median(roi[bottom:bottom + max(2, h // 4), x:x + w, 1])
    if np.median(g[-1]) > 0.8 * floor:
        return 0.0
    if not (black_base and colored_base):
        span = max(6, 2 * w, h)
        strip = roi[y - 1:bottom + 1, :, 1]
        for side in (strip[:, max(0, x - span):x], strip[:, x + w:x + w + span]):
            if side.shape[1] < 3:
                continue
            lines = (side < 0.7 * floor).any(axis=1) & (side >= floor).any(axis=1)
            if lines.mean() >= 0.6:
                return 0.0
    return 0.63


def detect_obstacles(image, camera, *, vehicle_cues=True) -> list[Detection]:
    """单帧候选不直接写入全局地图。只对可见地面上的接触点反投影。"""
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 32
    ):
        raise ValueError("障碍物检测缺少有效的前视画面")
    model = GroundProjection.from_camera(camera, image.shape)
    original_h, original_w = image.shape[:2]
    # 保留实采 640×480 的小目标细节，仅在高分辨率时限制每帧开销。
    ratio = min(1.0, 960 / original_w, 720 / original_h)
    if ratio < 1:
        image = cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    height, width = image.shape[:2]
    fx, fy = model.fx * width, model.fy * height
    cx, cy = model.cx * width, model.cy * height
    c, s = math.cos(model.yaw), math.sin(model.yaw)
    top = max(0, int(cy - 0.17 * height))
    end = int(0.84 * height)  # 留出车头和插值边界
    red, white, ground, dark = _masks(image[top:end])
    candidates = []
    for forward, lateral, edge, sigma, confidence, box in projected_rails(image, model):
        x, y, w, h = box
        candidates.append(Detection(
            "guardrail", forward, lateral, config.GUARDRAIL_RADIUS_M, sigma, confidence,
            (round(x * original_w / width), round(y * original_h / height),
             round(w * original_w / width), round(h * original_h / height)), edge,
        ))
    # 颜色轮廓仅保留给后视短退和历史离线对照。正式前视、侧视由独立 YOLO 线程处理车辆。
    for depth, across, radius, sigma, confidence, box in (vehicle_edges(image, model) if vehicle_cues else ()):
        x, y, w, h = box
        candidates.append(Detection(
            "parked_car", model.x + c * depth - s * across, -model.y + s * depth + c * across,
            radius, sigma, confidence,
            (round(x * original_w / width), round(y * original_h / height),
             round(w * original_w / width), round(h * original_h / height)),
        ))
    # 锥桶仅竖向跨白带，横向路障另用红白连通区域提取。
    masks = []
    if red.any():
        stripe = np.ones((2 * max(2, round(6 * height / 480)) + 1, 1), np.uint8)
        masks.append(("cone", cv2.morphologyEx(red.astype("uint8"), cv2.MORPH_CLOSE, stripe)))
        masks.append(("barrier", cv2.morphologyEx(
            (red | white).astype("uint8"), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
        )))
    distant = _distant_mask(image[top:end], cy - top, fy * model.z)
    masks.append(("cone", distant))
    for kind, mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if x < 1 or y < 1 or x + w >= width or y + h >= len(mask) or w < 2 or h < 4:
                continue
            body = np.s_[y : y + h, x : x + w]
            rise = top + y + h - 0.5 - cy
            if rise < 5:
                continue
            if kind == "cone" and mask is not distant:
                # 黑色底座通常略低于最后一排橙色像素。
                rows = dark[y + h : y + h + max(1, round(h * 0.15)), x : x + w]
                extension = int(np.cumprod(rows.mean(axis=1) > 0.55).sum())
                if y + h + extension >= len(mask):
                    continue
                h += extension
                rise += extension
            depth = fy * model.z / rise
            across = (x + w / 2 - cx) * depth / fx
            if not model.near_depth <= depth <= 22 or math.hypot(depth, across) > 25:
                continue
            span, tall = w * depth / fx, h * depth / fy
            if mask is distant:
                if not (depth >= 10 and 0.18 <= span <= 0.80 and 0.35 <= tall <= 1.2
                        and 0.25 <= span / tall <= 0.94):
                    continue
                score = _distant_score(image[top:end], mask, x, y, w, h)
                radius = max(0.18, 0.55 * span)
            elif kind == "cone":
                if not (0.12 <= span <= 0.91 and 0.24 <= tall <= 1.45):
                    continue
                if not 0.18 <= span / tall <= 1.35:
                    continue
                score = _cone_score(red[body], white[body])
                radius = max(0.18, min(0.45, 0.55 * span))
            else:
                if not (w >= 10 and h >= 5 and 0.65 <= span <= 4.5 and 0.30 <= tall <= 1.8):
                    continue
                if not 0.85 <= span / tall <= 7:
                    continue
                score = _barrier_score(red[body], white[body])
                radius = 0.52 * span
            if not score or not _touches_ground(ground, x, y, w, h):
                continue
            # GroundProjection.project 的逆变换，含安装偏移和偏航角。
            forward = model.x + c * depth - s * across
            right = -model.y + s * depth + c * across
            # 深度对底边行号的导数为 -depth/rise。近距离轮廓提供更高权重。
            pixel_error = max(0.85, 1.1 * height / 480)
            sigma = math.hypot(0.035 * depth, pixel_error * depth / rise)
            if kind == "barrier":
                sigma *= 1.2
            box = (
                round(x * original_w / width),
                round((top + y) * original_h / height),
                round(w * original_w / width),
                round(h * original_h / height),
            )
            # 同帧已有彩色锥桶或路栏时，不能用重叠的暗轮廓再建一条轨迹。
            if mask is distant and any(
                d.kind in ("cone", "barrier") and
                min(box[0] + box[2], d.box[0] + d.box[2]) > max(box[0], d.box[0]) and
                min(box[1] + box[3], d.box[1] + d.box[3]) > max(box[1], d.box[1])
                for d in candidates
            ):
                continue
            candidates.append(Detection(kind, forward, right, radius, sigma, score, box,
                                        tiny_cone=mask is distant and (w <= 2 or h <= 4)))

    # 路障上的单个红色条带不能再单独计作一个锥桶。
    barriers = [item.box for item in candidates if item.kind == "barrier"]
    selected = []
    for item in candidates:
        x, y, w, h = item.box
        if item.kind == "cone" and any(
            i <= x + w / 2 <= i + u and j <= y + h / 2 <= j + v
            for i, j, u, v in barriers
        ):
            continue
        selected.append(item)
    return sorted(selected, key=lambda a: a.forward)
