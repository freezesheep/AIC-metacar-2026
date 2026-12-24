"""从同步相机、GNSS 和逐帧障碍物记录重建测绘索引。"""

from __future__ import annotations

import csv
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from capture import write_json
from navigation.survey_geometry import plaques, triangulate
from replay import build_report, plan_digest, read_json, read_samples


def panels(frame):
    """定位黄色小牌，保留原图像素框供复查。仅凭颜色不能判定文字。"""
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (13, 110, 85), (39, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 3), np.uint8))
    for x, y, ww, hh, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if (
            0.19 * h < y < 0.57 * h
            and 6 <= ww < 0.28 * w
            and 3 <= hh < 0.15 * h
            and area > 0.29 * ww * hh
            and 0.5 < ww / hh < 6
        ):
            yield list(map(int, (x, y, ww, hh)))


def checked_telemetry(folder):
    """从时间与带符号纵速复算派生列，不修改原始车况或采样。"""
    raw = folder / "telemetry.csv"
    if not raw.is_file():
        return None
    previous = None
    peak = 0.0
    changed = 0
    with (
        raw.open(encoding="utf-8-sig", newline="") as src,
        (folder / "telemetry_checked.csv").open("w", encoding="utf-8-sig", newline="") as dest,
    ):
        reader = csv.DictReader(src)
        if not reader.fieldnames:
            return None
        writer = csv.DictWriter(dest, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            t, v = float(row["t_s"]), float(row["speed_mps"])
            accel = None
            if previous and 0 < t - previous[0] <= 0.5 and math.isfinite(v):
                accel = (v - previous[1]) / (t - previous[0])
                peak = max(peak, abs(accel))
                if abs(accel - float(row["accel_mps2"])) > 1e-6:
                    changed += 1
            previous = (t, v) if math.isfinite(t) and math.isfinite(v) else None
            row["accel_mps2"] = accel
            if row["reason"] and row["reason"] == "到达楼间" and row["target_mps"] in ("0.0", "0"):
                # 初次实采在锁定制动后停止更新地面和距离，防止沿用最后一次检测结果。
                for key in ("ground_fraction", "obstacle_gap_m", "nearest"):
                    row[key] = None
            writer.writerow(row)
    return {"max_abs_accel_mps2": peak, "changed_accel_rows": changed}


def analyze(folder: Path):
    folder = folder.resolve()
    meta = read_json(folder / "static.json")
    if meta.get("mode") != "survey":
        raise ValueError("请选择低速动态采集目录")
    survey = meta["survey"]
    cam = survey["cameras"]
    sx, sy = survey["start_xy"]
    a = math.radians(-survey["heading_deg"])
    c, s = math.cos(a), math.sin(a)
    marks = []
    samples = list(read_samples(folder))
    series = []
    cameras = []
    pairs = count = 0
    with (folder / "views.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "frame",
                "t_s",
                "distance_m",
                "x_m",
                "y_m",
                "yaw_deg",
                "speed_mps",
                "left",
                "right",
                "front",
                "rear",
                "sample",
            ]
        )
        for sample in samples:
            p = sample["pose_gnss"]
            t = sample["scene_status"]["used_time"]
            if p["pos_x"] is None or p["pos_y"] is None:
                continue
            distance = (p["pos_x"] - sx) * c + (p["pos_y"] - sy) * s
            paths = {im["id"]: im["file"] for im in sample["images"]}
            views = {label: paths.get(key) for label, key in cam.items()}
            if not cameras:
                cameras = sample["sensor"]["ego_rgb_cams"]
            station = {
                "sample": sample["source"],
                "file": views["front"],
                "xy": [p["pos_x"], p["pos_y"]],
                "yaw": p["ori_z"],
                "front": [],
                "left": [],
                "right": [],
            }
            pairs += int(bool(views["left"] and views["right"]))
            writer.writerow(
                [
                    count,
                    t,
                    round(distance, 4),
                    p["pos_x"],
                    p["pos_y"],
                    p["ori_z"],
                    sample["main_vehicle"]["speed"],
                    views["left"],
                    views["right"],
                    views["front"],
                    views.get("rear"),
                    sample["source"],
                ]
            )
            for label in ("left", "right", "front"):
                name = views[label]
                if not name:
                    continue
                frame = cv2.imdecode(np.frombuffer((folder / name).read_bytes(), np.uint8), 1)
                station[label] = plaques(frame, label == "front")
                for bounds in panels(frame):
                    marks.append(
                        {
                            "file": name,
                            "view": label,
                            "frame": count,
                            "time": t,
                            "xy": [p["pos_x"], p["pos_y"]],
                            "yaw": p["ori_z"],
                            "box": bounds,
                        }
                    )
            series.append(station)
            count += 1
    kinds = Counter()
    closest = None
    with (folder / "objects.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            kinds[row["kind"]] += 1
            x, y = float(row["x_m"]) - sx, float(row["y_m"]) - sy
            at, lateral = c * x + s * y, s * x - c * y
            if -3 <= at <= survey["distance_m"] + 4:
                gap = abs(lateral) - math.hypot(float(row["length_m"]), float(row["width_m"])) / 2
                if closest is None or gap < closest["axis_gap_m"]:
                    closest = {
                        "axis_gap_m": gap,
                        "station_m": at,
                        "time": row["t_s"],
                        "kind": row["kind"],
                        "id": row["id"],
                    }
    info = read_json(folder / "recording.json")
    positions = triangulate(meta, cameras, series)
    orders = {
        item["building_id"]: ((item["side_on_building"] == "left") == (item["inferred_unit"] == 1))
        for item in positions
        if item["inferred_unit"]
    }
    order = None
    if len(orders) >= 2 and len(set(orders.values())) == 1:
        order = "left_first" if all(orders.values()) else "right_first"
    result = {
        "input_sha256": plan_digest(meta, samples),
        "recording": info,
        "telemetry_check": checked_telemetry(folder),
        "view_pairs": pairs,
        "sample_count": count,
        "sdk_object_observations": dict(kinds),
        "nearest_to_axis": closest,
        "plaque_estimates": positions,
        "inferred_unit_order": order,
        "yellow_candidates": dict(Counter(m["view"] for m in marks)),
        "notice": "黄色候选框仅供核对，物体计数按逐帧观测次数统计。未上报不等于通道无障碍。",
    }
    write_json(folder / "panels.json", {"detections": marks})
    write_json(folder / "survey.json", result)
    build_report(folder)
    print(f"已整理左右同步画面 {pairs}/{count} 组。平台对象观测次数 {dict(kinds)}", flush=True)
    print(folder / "index.html", flush=True)
    for b in positions:
        print(
            b["building"],
            "门牌平面估计",
            tuple(round(v, 2) for v in b["plaque_xy"]),
            "候选单元",
            b["inferred_unit"],
            "匹配帧",
            b["paired_frames"],
            "笔画证据",
            len(b["stroke_evidence"]),
        )
    return result
