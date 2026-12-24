"""用直行时的视差估计门牌中心的平面位置。只处理等焦距、正交安装的仿真相机。"""

from __future__ import annotations

import math
from collections import Counter

import cv2
import numpy as np

from .campus import Frame


def _unit_lines(gray, x, y, w, h):
    """只对足够宽的正面小牌统计中央数字的横笔画，不将猜测当作完整门牌 OCR。"""
    if w < 40 or h < 19:
        return None
    patch = gray[
        round(y + h * 0.295) : round(y + h * 0.705), round(x + w * 0.43) : round(x + w * 0.54)
    ]
    p = patch.mean(axis=1)
    dark = np.percentile(p, 87) - p
    peaks = [
        i
        for i in range(1, len(p) - 1)
        if dark[i] >= 24 and dark[i] >= max(dark[i - 1], dark[i + 1])
    ]
    if len(peaks) == 2:
        i, j = peaks
        if 2 <= j - i <= 5 and np.min(dark[i + 1 : j]) <= min(dark[i], dark[j]) - 11:
            return 2
    if (
        len(peaks) == 1
        and dark[peaks[0]] > 32
        and sum(dark > 17) <= 2
        and dark[0] < 16
        and dark[-1] < 16
    ):
        return 1
    return None


def plaques(frame, front):
    h, w = frame.shape[:2]
    mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), (14, 135, 116), (34, 255, 255))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if front else None
    results = []
    for x, y, bw, bh, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if (
            0.24 * h < y < 0.495 * h
            and 10 <= bw < 0.23 * w
            and bh >= 5
            and 0.5 < bw / bh < 4
            and area > 0.46 * bw * bh
            and x > 1
            and x + bw <= w - 2
        ):
            results.append(
                {
                    "box": list(map(int, (x, y, bw, bh))),
                    "lines": _unit_lines(gray, x, y, bw, bh) if front else None,
                }
            )
    return results


def _fit(pairs, baseline, front_y, side_y):
    """前视的逆横距与里程线性相关，侧视的横距与里程线性相关。两者联合解算焦距。"""
    if len(pairs) < 12 or baseline <= 0:
        return None
    y, u, v = np.asarray([p[:3] for p in pairs], float).T
    keep = np.ones(len(y), bool)
    for _ in range(3):
        if keep.sum() < 12 or np.ptp(y[keep]) < 8:
            return None
        a, b = np.polyfit(y[keep], 1 / u[keep], 1)
        m, n = np.polyfit(y[keep], v[keep], 1)
        if a >= -1e-7 or m >= -1e-5 or np.min(a * y[keep] + b) <= 0:
            return None
        front_err = u - 1 / np.maximum(a * y + b, 1e-6)
        side_err = v - (m * y + n)
        better = keep & (np.abs(front_err) < 6) & (np.abs(side_err) < 6)
        if np.array_equal(better, keep):
            break
        keep = better
    else:
        return None
    # P=f·L=-1/a，Q=f/(L-b0)=-m，其中 b0 为两台相机的横向基线。
    lateral = (baseline + math.sqrt(baseline**2 + 4 / (a * m))) / 2
    focal = -m * (lateral - baseline)
    df = -b / a + front_y
    ds = -n / m + side_y
    rms = math.sqrt(float(np.mean((front_err[keep] ** 2 + side_err[keep] ** 2) / 2)))
    if abs(df - ds) > 1.5 or not 75 < focal < 260 or rms > 3.5:
        return None
    return {
        "lateral_m": float(lateral),
        "station_m": float((df + ds) / 2),
        "depth_difference_m": float(abs(df - ds)),
        "effective_focal_px": float(focal),
        "paired_frames": int(sum(keep)),
        "span_m": float(np.ptp(y[keep])),
        "rms_px": rms,
    }


def _select(detections, cam, sign, front):
    choices = []
    for det in detections:
        x, y, w, h = det["box"]
        u = sign * (x + w / 2 - cam["intrinsic_matrix"][2])
        if front and 20 < u and y + h / 2 < 0.5 * cam["image_height"]:
            choices.append((u, det))
        if (
            not front
            and u < 0
            and 0.385 < (y + h / 2) / cam["image_height"] < 0.46
            and w >= 16
            and h >= 13
        ):
            choices.append((u, det))
    return min(choices, key=lambda item: item[0]) if choices else None


def triangulate(meta, cameras, frames):
    """先拟合，再关联楼号。坐标和单元编号分开给出，缺乏清晰笔画时保留空值。"""
    survey = meta["survey"]
    cam = {
        name: next((c for c in cameras if c["id"] == cid), None)
        for name, cid in survey["cameras"].items()
    }
    front = cam["front"]
    if not front or not frames or front["image_width"] != 640 or front["image_height"] != 480:
        return []
    ref = Frame(*survey["start_xy"], math.radians(270 - survey["heading_deg"]))
    blocks = []
    for b in meta["vla_extension"]["buildings"]:
        xx, yy = ref.local(b["pos_x"], b["pos_y"])
        blocks.append((xx, yy - b["width"] / 2, b))
    results = []
    for label, sign in (("left", -1), ("right", 1)):
        side = cam[label]
        if not side or abs(side["fov"] - front["fov"]) > 0.01 or side["image_width"] != 640:
            continue
        if any(
            abs(math.remainder(c["orientation"]["ori_z"] - a, 360)) > 0.2
            for c, a in ((front, 0), (side, sign * 90))
        ):
            continue
        for low, high in (
            (-math.inf, survey["aisle_bounds_m"][0]),
            (survey["aisle_bounds_m"][0], math.inf),
        ):
            row = [e for e in blocks if low < e[1] < high and e[0] * sign > 0]
            if not row:
                continue
            center, face, b = min(row, key=lambda item: abs(item[0]))
            pairs = []
            votes = []
            for entry in frames:
                x, y = ref.local(*entry["xy"])
                if (
                    abs(x) > 0.10
                    or entry["yaw"] is None
                    or abs(math.remainder(entry["yaw"] - survey["heading_deg"], 360)) > 0.25
                    or not 5 < face - y < 34
                ):
                    continue
                f = _select(entry["front"], front, sign, True)
                s = _select(entry[label], side, sign, False)
                if not f or not s:
                    continue
                pairs.append((y, f[0], -s[0]))
                if f[1]["lines"]:
                    votes.append(
                        {"sample": entry["sample"], "image": entry["file"], "station_m": y, **f[1]}
                    )
            baseline = sign * (front["position"]["y"] - side["position"]["y"])
            fit = _fit(pairs, baseline, front["position"]["x"], side["position"]["x"])
            if not fit:
                continue
            x = sign * fit["lateral_m"] - front["position"]["y"]
            y = fit["station_m"]
            if abs(x - center) > b["length"] / 2 or abs(face - y) > 5:
                continue
            # 按拟合结果剔除不属于同一块门牌的笔画证据。
            valid = []
            for item in votes:
                u, _, w, _ = item["box"]
                depth = y - item["station_m"] - front["position"]["x"]
                if depth <= 0:
                    continue
                prediction = (
                    front["intrinsic_matrix"][2]
                    + sign * fit["effective_focal_px"] * fit["lateral_m"] / depth
                )
                if abs(u + w / 2 - prediction) < 10:
                    valid.append(item)
            counts = Counter(v["lines"] for v in valid)
            unit = next(iter(counts)) if len(counts) == 1 and len(valid) >= 3 else None
            results.append(
                {
                    "building": b["name"],
                    "building_id": b["id"],
                    "camera": label,
                    "plaque_xy": ref.world(x, y),
                    "offset_from_center_m": x - center,
                    "side_on_building": "left" if x < center else "right",
                    "inferred_unit": unit,
                    "stroke_evidence": valid,
                    **fit,
                }
            )
    return results
