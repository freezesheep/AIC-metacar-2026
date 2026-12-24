"""识别同排小黄牌，拟合两入口的重复间距。不能从像素位置推断单元编号顺序。"""

from __future__ import annotations

import math
from itertools import combinations

import cv2
import numpy as np

import config
from navigation.campus import Campus


def _markers(img):
    height, width = img.shape[:2]
    mask = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), (14, 125, 100), (38, 255, 255))
    candidates = []
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if (
            0.375 * height < y < 0.5 * height
            and 0.01 * width < w < 0.04 * width
            and 1.2 < w / h < 3.5
            and area > w * h / 2
        ):
            candidates.append((float(x + w / 2), float(y + h / 2)))
    return sorted(candidates)


def repeated_markers(images):
    """静止观测取多帧中位数，首帧没加载文字、个别帧缺牌时仍能使用。"""
    rows = [_markers(img) for img in images]
    groups = {}
    for row in rows:
        if 4 <= len(row) <= 12 and np.ptp([p[1] for p in row]) < 5:
            groups.setdefault(len(row), []).append(row)
    best = max(groups.values(), key=len, default=[])
    if len(best) < 2 or len(best) * 2 < len(images):
        raise ValueError("未检测到多帧稳定的同排门牌，不能外推入口")
    pixels = np.median(best, axis=0)
    stable = [row for row in best if np.max(np.abs(row - pixels)) <= 3]
    if len(stable) < 2 or len(stable) * 2 < len(images):
        raise ValueError("门牌在画面中的位置不稳定")
    return np.median(stable, axis=0), len(stable)


def fit_front(campus: Campus, cam, images):
    """按横向顺序枚举同排关联，拟合 u = u0 + k·(楼心横距 ± 偏移)，k 单位 px/m。"""
    if len(campus.front) < 2 or len(campus.front) > 6:
        raise ValueError("近排楼栋数不适用双入口拟合")
    pos = cam["position"]
    camera_xy = (-pos["y"], pos["x"])
    centers = np.array([b.x for b in campus.front])
    lengths = [b.info["length"] for b in campus.front]
    if np.ptp(lengths) > 0.5 or abs(campus.target.info["length"] - np.mean(lengths)) > 0.5:
        raise ValueError("楼体长度不一致，不能迁移门牌偏移")
    faces = [b.face for b in campus.front]
    if np.ptp(faces) > 0.5:
        raise ValueError("门牌所在楼排前沿不齐")
    pixels, count = repeated_markers(images)
    width = cam["image_width"]
    n = len(pixels)
    fits = []
    for idx in combinations(range(2 * len(centers)), n):
        # 至少两栋楼各有完整左右两块牌，避免从单一跨度猜比例。
        if sum((2 * i in idx and 2 * i + 1 in idx) for i in range(len(centers))) < 2:
            continue
        x = np.array([centers[i // 2] - camera_xy[0] for i in idx])
        signs = np.array([1 if i % 2 else -1 for i in idx])
        model = np.column_stack((x, signs, np.ones(n)))
        coef, _, rank, _ = np.linalg.lstsq(model, pixels[:, 0], rcond=None)
        scale, offset_px, origin = coef
        if rank < 3 or scale <= 0 or abs(origin - cam["intrinsic_matrix"][2]) > width * 0.025:
            continue
        offset = offset_px / scale
        if not 0.12 < offset / np.mean(lengths) < 0.46:
            continue
        residual = float(np.sqrt(np.mean((model @ coef - pixels[:, 0]) ** 2)))
        if residual <= 1.5 * width / 640:
            fits.append((residual, idx, scale, offset, origin))
    if len(fits) != 1:
        raise ValueError("不能唯一关联近排黄牌与建筑，拒绝外推门口")
    error, idx, scale, offset, origin = fits[0]
    markers = []
    for (u, v), i in zip(pixels, idx):
        b = campus.front[i // 2]
        xx = b.x + (offset if i % 2 else -offset)
        markers.append(
            {
                "building": b.info["name"],
                "uv": [float(u), float(v)],
                "projection": campus.frame.world(xx, b.face),
            }
        )
    return {
        "markers": markers,
        "stable_frames": count,
        "px_per_m": float(scale),
        "horizontal_origin_px": float(origin),
        "rms_px": error,
        "offset_m": float(offset),
        "camera_local": camera_xy,
        "apparent_fx_px": float(scale * (np.mean(faces) - camera_xy[1])),
        "sdk_fx_px": cam["intrinsic_matrix"][0],
    }


def entrance_candidates(center_x, offset, unit):
    """面向楼体，局部 X 向右。首项为左一右二的目标，次项仅用于离线对照。"""
    if unit not in (1, 2):
        raise ValueError("住宅入口仅支持一、二单元")
    left, right = center_x - offset, center_x + offset
    return (left, right) if unit == 1 else (right, left)


def locate(campus, fit, task, order="left_first"):
    if task.get("target_type") != "entrance" or task.get("unit") not in (1, 2):
        raise ValueError("本轮仅支持带一、二单元的住宅入口")
    if order not in ("left_first", "right_first"):
        raise ValueError("单元顺序无效")
    if task["building_name"] != campus.target.info["name"]:
        raise ValueError("楼栋名称和 ID 不匹配")
    b = campus.target
    primary, alternate = entrance_candidates(b.x, fit["offset_m"], task["unit"])
    x = primary if order == "left_first" else alternate
    door = (x, b.face)
    stop = (x, b.face - config.DOOR_STANDOFF_M)
    return {
        "order": order,
        "door_local": door,
        "stop_local": stop,
        "door": campus.frame.world(*door),
        "stop": campus.frame.world(*stop),
        "occluded_by": campus.occluders(fit["camera_local"], door),
        "unit_confirmed": False,
        "region_center_confirmed": False,
    }


def ground_hint(campus, cam, images, fit):
    """以两种投影核对车前色块。这个提示只供选择复查地点，不会解锁栅格。"""
    k = cam["intrinsic_matrix"]
    camera_height = cam["position"]["z"]
    fx = fit["apparent_fx_px"]
    if not all(v and math.isfinite(v) and v > 0 for v in (k[0], k[4], fx, camera_height)):
        return None
    # 取连续几帧，检测均匀浅色地面。从引擎内参及近排实测比例各投影一次。
    image = np.median(images[-3:], axis=0).astype(np.uint8)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    ground = (hsv[:, :, 1] < 82) & (hsv[:, :, 2] > 95) & (hsv[:, :, 2] < 242)
    ground &= (hsv[:, :, 1] < 15) | ((hsv[:, :, 0] < 40) & (hsv[:, :, 0] > 4))
    near = max(fx, k[4]) * camera_height / (0.86 * h - k[5])
    far = min(fx, k[4]) * camera_height / 9
    strip = campus.width / 2 + config.BODY_MARGIN_M
    camera_x, camera_y = fit["camera_local"]
    end = None
    for d in np.arange(near, far, config.GRID_M):
        valid = True
        for sx, sy, cx in ((fx, fx, fit["horizontal_origin_px"]), (k[0], k[4], k[2])):
            lo, hi = [round(cx + sx * (x - camera_x) / d) for x in (-strip, strip)]
            v = round(k[5] + sy * camera_height / d)
            if (
                not (0 <= lo < hi < w and 2 <= v < h - 2)
                or ground[v - 2 : v + 3, lo : hi + 1].mean() < 0.92
            ):
                valid = False
                break
        if not valid:
            break
        end = float(d + camera_y)
    if end is None:
        return None
    return {
        "near_m": near + camera_y,
        "far_m": end,
        "half_width_m": strip,
        "check_at_m": max(0, end - campus.length / 2 - config.BODY_MARGIN_M),
    }


def front_images(folder, samples):
    cam_list = samples[0]["sensor"]["ego_rgb_cams"]
    cams = [c for c in cam_list if abs(math.remainder(c["orientation"]["ori_z"], 360)) < 0.1]
    if len(cams) != 1:
        raise ValueError("缺少唯一的正前视相机")
    cam = cams[0]
    images = []
    for sample in samples:
        for img in sample["images"]:
            if img["id"] == cam["id"] and img["file"]:
                image = cv2.imdecode(
                    np.frombuffer((folder / img["file"]).read_bytes(), np.uint8), 1
                )
                if image is not None:
                    images.append(image)
    if len(images) < 2:
        raise ValueError("缺少可用的连续前视图像")
    return cam, images
