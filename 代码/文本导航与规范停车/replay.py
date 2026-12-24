"""从一次采样重建可离线打开的 HTML、SVG 以及数据质量摘要。"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from metacar import GearMode, ObstacleType

from navigation.map_builder import (
    CAR_TYPES,
    REGIONS,
    SLOT,
    SiteMap,
    valid_xy,
    visible_objects,
)


def latest_recording(root):
    candidates = sorted(root.glob("*/static.json"), reverse=True)
    for path in candidates:
        if any((path.parent / "samples").glob("*.json")):
            return path.parent
    raise ValueError("未发现采样记录，请先执行 capture 或用 --input 指定单次采样目录。")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def control_stats(path, info, warnings):
    """以逐帧日志复核车速、位移。旧采样没有该文件时，保留选中帧统计。"""
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.DictReader(source))
        if not rows or len(rows) != info.get("received", len(rows)):
            warnings.append("控制记录不完整，统计采用已保存的相机采样点。")
            return None
        speeds = [abs(float(r["speed_mps"])) for r in rows]
        points = [(float(r["x_m"]), float(r["y_m"])) for r in rows]
        if not all(map(math.isfinite, speeds)) or not all(
            math.isfinite(x) and math.isfinite(y) for x, y in points
        ):
            raise ValueError("非有限测量值")
        return speeds, points
    except (KeyError, ValueError, TypeError, OSError, csv.Error):
        warnings.append("控制记录异常，统计采用已保存的相机采样点。")
        return None


def read_samples(folder: Path, verify=True):
    """逐帧读取，验证缺失、尺寸及解码。诊断只写到报告副本，不修改原始数据。"""
    for path in sorted((folder / "samples").glob("*.json")):
        sample = read_json(path)
        sample["source"] = "samples/" + path.name
        for item in sample["images"]:
            if not item["file"]:
                continue
            name = item["file"]
            frame = folder / name
            if (
                not frame.resolve().is_relative_to((folder / "frames").resolve())
                or not name.startswith("frames/")
                or frame.suffix != ".png"
                or not frame.is_file()
            ):
                item.update(file=None, warning="文件缺失或路径无效")
            elif verify:
                try:
                    data = np.frombuffer(frame.read_bytes(), dtype=np.uint8)
                    item["sha256"] = hashlib.sha256(data).hexdigest()
                    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
                    if image is None or image.shape[:2] != (item["height"], item["width"]):
                        item.update(file=None, warning="PNG 无法解码或图像尺寸改变")
                except (OSError, cv2.error):
                    item.update(file=None, warning="无法读取 PNG")
        yield sample


def load_recognition(folder, meta, samples, warnings):
    """仅显示本批次、对应原图的结果，避免替换照片后仍展示旧任务。"""
    path = folder / "ocr.json"
    if not path.is_file():
        return None
    try:
        result = read_json(path)
        saved = result["images"]
        current = {
            img["file"]: img.get("sha256")
            for sample in samples
            for img in sample["images"]
            if img["file"]
        }
        if (
            result["created_at"] == meta["created_at"]
            and current.keys() == saved.keys()
            and all(saved[k]["sha256"] == digest for k, digest in current.items())
        ):
            return result
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    warnings.append("文字识别记录不可用或原图已变化，请重新运行 ocr。")
    return None


def plan_digest(meta, samples, recognition=None):
    # 忽略 OCR 推理耗时。原始位姿、相机标定、障碍物、图像摘要和任务任一变化均使路线过期。
    data = [meta, samples, recognition["instruction"] if recognition else None]
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def load_plan(folder, meta, samples, recognition, warnings):
    if (
        not recognition
        or recognition.get("decision") != "confirmed"
        or not (folder / "plan.json").is_file()
    ):
        return None
    try:
        plan = read_json(folder / "plan.json")
        if (
            plan["input_sha256"] == plan_digest(meta, samples, recognition)
            and plan["status"] == "hypothesis_only"
            and plan["routes"]
        ):
            return plan
    except (OSError, ValueError, KeyError, TypeError):
        pass
    warnings.append("路线记录已过期或无效，请重新运行 plan。")
    return None


def build_report(folder: Path, verify=True):
    folder = folder.resolve()
    meta = read_json(folder / "static.json")
    if meta.get("format") != 1:
        raise ValueError("采样格式不兼容，请指定含 static.json 的本工程采样目录。")
    ext = meta["vla_extension"]
    samples = list(read_samples(folder, verify))
    if not samples:
        raise ValueError("尚无采样帧，等待第一组数据写入后再回放。")
    recording = folder / "recording.json"
    info = read_json(recording) if recording.is_file() else {}
    warnings = []
    recognition = load_recognition(folder, meta, samples, warnings) if verify else None
    plan = load_plan(folder, meta, samples, recognition, warnings) if verify else None
    survey_result = None
    if verify and meta.get("mode") == "survey" and (folder / "survey.json").is_file():
        try:
            report = read_json(folder / "survey.json")
            if report.get("input_sha256") == plan_digest(meta, samples):
                survey_result = report
            else:
                warnings.append("测绘源数据已变化，请重新运行 survey-report。")
        except (OSError, ValueError, AttributeError):
            warnings.append("无法读取测绘分析结果。")
    if not info:
        warnings.append("采样尚未完成或上次记录意外中断。")
    if info.get("queued", len(samples)) != len(samples):
        warnings.append("部分选中帧未成功保存。")
    if info.get("busy_frames"):
        warnings.append(f"写盘繁忙，有 {info['busy_frames']} 个仿真帧延后或跳过采样。")
    counts = Counter()
    obstacles = set()
    speeds, positions = [], []
    site = SiteMap(ext, samples)
    for sample in samples:
        tag = sample["source"]
        if not sample["images"]:
            warnings.append(f"{tag} 未收到主车相机图像。")
        for image in sample["images"]:
            if image["file"]:
                counts[image["id"]] += 1
            if image.get("warning"):
                warnings.append(f"{tag} 相机 {image['id']}  {image['warning']}")
        car, pose = sample["main_vehicle"], sample["pose_gnss"]
        if valid_xy(pose) and pose["ori_z"] is not None and car["speed"] is not None:
            positions.append((pose["pos_x"], pose["pos_y"]))
            speeds.append(abs(car["speed"]))
        else:
            warnings.append(f"{tag} 主车定位、航向或速度无效。")
        sample["gear"] = GearMode(car["gear"]).name
        sample["request"] = GearMode(sample["command"]["gear"]).name
        sample["layer"] = site.moving(sample)
        for obj in visible_objects(sample):
            # 实采发现车位会给出占位 ID -1。不能把不同位置的匿名车位算成一个。
            key = obj["id"]
            if obj["type"] == SLOT and key < 0 and valid_xy(obj):
                key = (round(obj["pos_x"], 2), round(obj["pos_y"], 2))
            obstacles.add((obj["type"], key))
            obj["kind"] = ObstacleType(obj["type"]).name
    if not counts:
        warnings.append("无可用相机画面，无法核对指示牌。")
    if info.get("park_echo_s") is None and not any(s["gear"] == "PARKING" for s in samples):
        warnings.append("采样期间未在选中帧中观察到 P 挡回显。")
    control_file = folder / "controls.csv"
    all_ticks = control_stats(control_file, info, warnings) if control_file.is_file() else None
    if all_ticks:
        speeds, positions = all_ticks
    max_drift = max((math.dist(positions[0], p) for p in positions), default=None)
    if meta.get("mode") == "survey":
        if not info.get("survey", {}).get("completed"):
            warnings.append("动态测绘未完整走完或未确认驻车，检查停止原因和已采区间。")
    elif max_drift is not None and max_drift > 0.10:
        warnings.append("采样点相对起点位移超过 0.10 m，请检查主车状态。")
    summary = {
        "scene": meta["scene"],
        "recording": info,
        "samples": len(samples),
        "images": sum(counts.values()),
        "cameras": dict(counts),
        "buildings": len(ext["buildings"]),
        "regions": len(ext["regions"]),
        "region_types": dict(Counter(REGIONS[r["type"]][0] for r in ext["regions"])),
        "obstacle_types": dict(Counter(ObstacleType(t).name for t, _ in obstacles)),
        "slots": sum(t == SLOT for t, _ in obstacles),
        "vehicles": sum(t in CAR_TYPES for t, _ in obstacles),
        "max_speed_mps": max(speeds, default=None),
        "max_drift_m": max_drift,
        "checked_png": verify,
        "has_controls": control_file.is_file(),
        "motion_source": "controls.csv" if all_ticks else "samples",
        "warnings": warnings,
    }
    # 独立俯视图选障碍物最完整的一帧。交互页则随播放帧更新。
    best = max(samples, key=lambda s: len(s["obstacles"]))
    summary["map_sample"] = best["source"]
    (folder / "map.svg").write_text(site.svg(best), encoding="utf-8")
    (folder / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    payload = {
        "meta": meta,
        "summary": summary,
        "recognition": recognition,
        "plan": plan,
        "surveyResult": survey_result,
        "projection": [*site.xy(0, 0), site.scale],
        "samples": samples,
        "regionNames": {key: val[0] for key, val in REGIONS.items()},
    }
    # 本地页面无网络依赖，不用 fetch 读取 file:// 下的 JSON。
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    page = template.replace("<!--DATA-->", encoded).replace("<!--SITE-->", site.svg(samples[0]))
    (folder / "index.html").write_text(page, encoding="utf-8")
    return summary
