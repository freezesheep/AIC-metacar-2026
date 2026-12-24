"""把前视/侧视门牌关联到当前楼栋的一处候选入口，再独立判断单元号。"""

from __future__ import annotations

import math
import re
from statistics import median
from unicodedata import normalize

import cv2
import numpy as np

import config
from navigation.survey_geometry import _unit_lines


def project_sign(pose, cam, u, face):
    """以相机的安装位姿发射像素射线，与实采估计的门牌立面求交。"""
    x, y, yaw = pose
    pos = cam["position"]
    ox = x + math.cos(yaw) * pos["x"] - math.sin(yaw) * pos["y"]
    oy = y + math.sin(yaw) * pos["x"] + math.cos(yaw) * pos["y"]
    a = yaw - math.radians(cam["orientation"]["ori_z"])
    focal = config.EFFECTIVE_FOCAL_PX * cam["image_width"] / 640
    left = (cam["intrinsic_matrix"][2] - u) / focal
    dx, dy = math.cos(a) - left * math.sin(a), math.sin(a) + left * math.cos(a)
    if dy <= 0.18:
        return None
    depth = (face + config.SIGN_DEPTH_M - oy) / dy
    if not 0.8 < depth < 25:
        return None
    return float(ox + dx * depth)


def rectify(roi, mask):
    """用黄牌外框矫正透视，并取中部文字带。"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        border = cv2.convexHull(max(contours, key=cv2.contourArea))
        poly = cv2.approxPolyDP(border, cv2.arcLength(border, True) * 0.04, True)
        if len(poly) == 4 and cv2.contourArea(poly) > mask.size * 0.48:
            points = poly.reshape(4, 2)
            order = np.argsort(points[:, 1])
            top = sorted(points[order[:2]], key=lambda p: p[0])
            bottom = sorted(points[order[2:]], key=lambda p: p[0])
            H = cv2.getPerspectiveTransform(
                np.float32(top + bottom), np.float32([[0, 0], [255, 0], [0, 119], [255, 119]])
            )
            return cv2.warpPerspective(roi, H, (256, 120), flags=cv2.INTER_CUBIC)
    return cv2.resize(roi, (256, 120), interpolation=cv2.INTER_CUBIC)


def _unwarp_plane(frame, labels, key, cam, yaw):
    """把斜视黄牌沿楼面展开。下缘可能被雨棚遮挡，按上沿与牌宽恢复文字带。"""
    v, u = np.nonzero(labels == key)
    heading = yaw - math.radians(cam["orientation"]["ori_z"])
    c, s = math.cos(heading), math.sin(heading)
    f = config.EFFECTIVE_FOCAL_PX * cam["image_width"] / 640
    cx, cy = cam["intrinsic_matrix"][2], cam["intrinsic_matrix"][5]
    q = (u - cx) / f
    depth = s - c * q
    if np.min(depth) < 0.12:
        return None
    xx = (c + s * q) / depth
    zz = (cy - v) / f / depth
    span = np.ptp(xx)
    if not 1.6 < span / max(1e-6, np.ptp(zz)) < 2.8:
        return None
    grid_x = np.linspace(xx.min(), xx.max(), 256)
    grid_z = zz.max() - span / 2.1 * np.linspace(0, 1, 120)[:, None]
    camera_z = c * grid_x + s
    map_u = cx + f * (grid_x * s - c) / camera_z
    map_v = cy - f * grid_z / camera_z
    return cv2.remap(
        frame, np.tile(map_u, (120, 1)).astype("f"), map_v.astype("f"), cv2.INTER_CUBIC
    )


def _decode(engine, patch, strokes, building):
    text, score = "", 0.0
    if engine is not None:
        out = engine(patch[38:88, 15:243], use_det=False, use_cls=False)
        if out.txts and out.scores:
            text, score = out.txts[0], float(out.scores[0])
    line = re.sub(r"\s+", "", normalize("NFKC", text)).upper()
    label = re.search(r"([A-Z]|\d+)(?:栋|幢|号楼)", line)
    digit = re.search(r"([一二12])单元", line)
    ocr = None
    conflict = False
    if score >= config.OCR_MIN_LINE_SCORE:
        expected = re.search(r"([A-Z]|\d+)(?:栋|幢|号楼)$", normalize("NFKC", building).upper())
        if label and (not expected or label[1] != expected[1]):
            conflict = True
        if digit:
            ocr = 1 if digit[1] in ("1", "一") else 2
        elif re.search(r"[三四五六七八九03-9]单元", line):
            conflict = True
    # 模糊时 OCR 可能漏掉“二”的一横。两种读法不一致时，不能采信其中任一种。
    ambiguous = not conflict and ocr is not None and strokes is not None and ocr != strokes
    return {
        "text": text,
        "score": score,
        "strokes": strokes,
        "ocr_unit": ocr,
        "unit": None if conflict or ambiguous else ocr or strokes,
        "ambiguous": ambiguous,
        "conflict": conflict,
    }


def inspect_signs(engine, images, cameras, pose, block, expected_x):
    """只检查能投影到该入口附近的黄牌，同一仿真帧的多个相机合并计票。"""
    detections = []
    for view, frame in images.items():
        cam = cameras[view]
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (14, 135, 116), (34, 255, 255))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for key, raw in enumerate(stats[1:], start=1):
            x, y, bw, bh, area = map(int, raw)
            oblique = bw / bh < 1.40
            if not (
                0 <= y < 0.52 * h
                and 16 <= bw < w * 0.6
                and bh >= 8
                and 0.38 < bw / bh < 4.0
                and area > (0.19 if oblique else 0.46) * bw * bh
                and x > 1
                and x + bw < w - 1
                and y + bh < h
            ):
                continue
            face = block.face if block.row_face is None else block.row_face
            estimate = project_sign(pose, cam, x + bw / 2, face)
            if estimate is None or abs(estimate - expected_x) > 3.0:
                continue
            if abs(estimate - block.x) > block.info["length"] / 2:
                continue
            if oblique:
                patch = _unwarp_plane(frame, labels, key, cam, pose[2])
                if patch is None:
                    continue
                strokes = None
            else:
                patch = rectify(frame[y : y + bh, x : x + bw], mask[y : y + bh, x : x + bw])
                strokes = _unit_lines(gray, x, y, bw, bh)
            if (oblique and bw >= 40 or bw > 70) and bh >= 30:
                normal = cv2.resize(
                    cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), (58, 28), interpolation=cv2.INTER_AREA
                )
                strokes = _unit_lines(normal, 0, 0, 58, 28)
            evidence = _decode(engine, patch, strokes, block.info["name"])
            if bw < 32 or bh < 15:
                evidence.update(unit=None, conflict=False, ambiguous=False)
            detections.append(
                (dict(view=view, box=[x, y, bw, bh], local_x=estimate, **evidence), patch)
            )
    return detections


class UnitVotes:
    """只统计同一入口的有效读数。单帧存疑可重读，有效读数冲突则锁定。"""

    def __init__(self):
        self.samples = {}
        self.conflict = False

    def observe(self, t, detections) -> str | None:
        """合并同一时刻的相机读数。因文字和笔画分歧而弃票时返回原因。"""
        if self.conflict or not math.isfinite(t):
            return
        votes = [d for d in detections if d["unit"] in (1, 2)]
        options = {d["unit"] for d in votes} | {u for u, _ in self.samples.values()}
        xs = [d["local_x"] for d in votes]
        if len(options) > 1 or any(d["conflict"] for d in detections):
            self.conflict = True
        elif xs and max(xs) - min(xs) > 1.8:
            self.conflict = True
        elif any(d.get("ambiguous") for d in detections):
            return "门牌文字与横笔画不一致"
        elif votes:
            self.samples.setdefault(t, (votes[0]["unit"], median(xs)))

    @property
    def unit(self):
        if self.conflict or len(self.samples) < config.UNIT_CONFIRMATIONS:
            return None
        return next(iter(self.samples.values()))[0]

    @property
    def x(self):
        return median(x for _, x in self.samples.values()) if self.unit else None
