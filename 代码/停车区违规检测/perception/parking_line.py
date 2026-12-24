"""由地面标线恢复整排车位。仅在两条分隔线之间建立车位，不推算遮挡区格数。"""

import math

import cv2
import numpy as np

from . import settings as cfg


def axes(region):
    yaw = -math.radians(region["ori_z"])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s], [-s, c]])


def is_slot(region):
    w, l = sorted((region["length"], region["width"]))
    return cfg.SLOT_LENGTH_RANGE[0] <= l <= cfg.SLOT_LENGTH_RANGE[1] and (
        cfg.SLOT_WIDTH_RANGE[0] <= w <= cfg.SLOT_WIDTH_RANGE[1])


def _stripe_centers(lines, visible):
    votes = lines.sum(axis=0)
    hits = np.flatnonzero((votes >= cfg.LINE_MIN_M * cfg.BEV_PIXELS_PER_M) &
                          (votes >= visible.sum(axis=0) * 0.54))
    if not len(hits):
        return []
    groups = np.split(hits, 1 + np.flatnonzero(np.diff(hits) > 1 + 0.05 * cfg.BEV_PIXELS_PER_M))
    return [float(np.average(g, weights=votes[g])) for g in groups
            if 0 <= g[-1] - g[0] < 0.43 * cfg.BEV_PIXELS_PER_M]


def _boundaries(lines, visible, extent, start, stop):
    centers = [start + idx / cfg.BEV_PIXELS_PER_M for idx in _stripe_centers(lines, visible)]
    # SDK 已给出整排外边界。仅与实测内部线配对，不均分未知区域。
    if start < 0.02:
        centers = [0.0] + [x for x in centers if x > 0.25]
    if stop > extent - 0.02:
        centers = [x for x in centers if x < extent - 0.25] + [extent]
    return list(zip(centers, centers[1:]))


def _world_slot(parent, xy, length, width, yaw, index):
    return {"id": f"line:{parent['id']}:{index}", "type": 0, "pos_x": float(xy[0]),
            "pos_y": float(xy[1]), "pos_z": parent.get("pos_z", 0.),
            "ori_x": 0., "ori_y": 0., "ori_z": float(yaw % 360),
            "length": float(length), "width": float(width)}


def analyze_ground(image, cam, view, regions, foreground):
    """地面反投影到各区域局部坐标，提取白线/黄线和空位证据。"""
    h, w = image.shape[:2]
    v = np.array(view)
    if len(v) < 3:
        return [], []
    low, high = v.min(axis=0), v.max(axis=0)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (16, 85, 140), (38, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 186), (179, 72, 255))
    # 消除整片明亮水泥地，只保留高于周围路面亮度的条纹。
    response = cv2.morphologyEx(hsv[:, :, 2], cv2.MORPH_TOPHAT, np.ones((17, 17), np.uint8))
    markings = yellow | ((response >= 18).astype("uint8") * white)
    source = cv2.merge((markings, foreground, hsv[:, :, 2]))
    results, empty = [], []
    ppm = cfg.BEV_PIXELS_PER_M
    for region in regions:
        length, width = region["length"], region["width"]
        mid = np.array([region["pos_x"], region["pos_y"]])
        basis = axes(region)
        dims = np.array([length, width])
        span = dims @ abs(basis) * .5
        if np.any(mid + span < low) or np.any(mid - span > high):
            continue
        corner = mid - dims @ basis * .5
        local = (v - corner) @ basis.T
        start = np.maximum(local.min(axis=0), 0.)
        stop = np.minimum(local.max(axis=0), dims)
        if np.any(stop - start < 1):
            continue
        size = np.rint((stop - start) * ppm).astype(int)
        ground = np.eye(3)
        ground[:2, :2] = basis.T / ppm
        ground[:2, 2] = corner + start @ basis
        warped = cv2.warpPerspective(source, cam.matrix @ ground, tuple(size),
                                     flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST)
        visible = np.zeros(warped.shape[:2], np.uint8)
        cv2.fillConvexPoly(visible, np.rint((local - start) * ppm).astype(np.int32), 1)
        visible = visible.astype(bool)
        lines = (warped[:, :, 0] > 0) & visible
        # 有彩色或暗色车底、过曝、大片亮线、未知区域或地面纹理不足时，不确认空位。
        surface = warped[:, :, 2]
        road = visible & (warped[:, :, 1] == 0) & ~lines & (surface > 32) & (surface < 240)
        full = bool(np.all(start < .01) and np.all(stop > dims - .01))
        if (full and visible.mean() >= .93 and road.mean() >= .90 and
                1.5 < surface[road].std() < 32 and (warped[:, :, 1] > 0).mean() < .03):
            empty.append(region)
        if region["type"] != 0 or is_slot(region) or not lines.any():
            continue
        xs = _boundaries(lines, visible, length, start[0], stop[0])
        ys = _boundaries(lines.T, visible.T, width, start[1], stop[1])
        for x0, x1 in xs:
            for y0, y1 in ys:
                a, b = x1 - x0, y1 - y0
                center = corner + np.array([(x0+x1)/2, (y0+y1)/2]) @ basis
                angle = region["ori_z"] + (90 if a < b else 0)
                slot = _world_slot(region, center, max(a, b), min(a, b), angle,
                                   f"{x0:.2f}:{y0:.2f}")
                if is_slot(slot):
                    results.append(slot)
    return results, empty
