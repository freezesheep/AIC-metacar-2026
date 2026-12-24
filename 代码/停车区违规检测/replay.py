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
from metacar import GearMode

from parking_map import SiteMap, valid_xy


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


def read_samples(folder: Path, verify=True, *, on_image=None):
    """逐帧读取，验证缺失、尺寸及解码。诊断只写到报告副本，不修改原始数据。"""
    if on_image is not None and not verify:
        raise ValueError("图像分析需要开启原图校验")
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
                    actual = hashlib.sha256(data).hexdigest()
                    if item.get("sha256", actual) != actual:
                        item.update(file=None, warning="原图校验失败，PNG 内容发生变化")
                        continue
                    item["sha256"] = actual
                    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
                    if image is None or image.shape[:2] != (item["height"], item["width"]):
                        item.update(file=None, warning="PNG 无法解码或图像尺寸改变")
                except (OSError, cv2.error):
                    item.update(file=None, warning="无法读取 PNG")
                if on_image is not None and item["file"] and not item.get("warning"):
                    on_image(sample, item, image)
        yield sample


def require_project(folder):
    meta = read_json(folder/"static.json")
    if meta.get("project") != "parking-inspection" or meta.get("format") != 1:
        raise ValueError("请选择停车区违规检测项目的一次采样目录。")
    return meta


def digest(meta, samples):
    return hashlib.sha256(json.dumps([meta, samples], sort_keys=True).encode()).hexdigest()


def build_report(folder, verify=True):
    folder = Path(folder).resolve()
    meta = require_project(folder)
    regions = meta["vla_extension"]["regions"]
    samples = list(read_samples(folder, verify))
    if not samples:
        raise ValueError("未记录有效图像组，请检查采集日志。")
    warnings, counts = [], Counter()
    info = read_json(folder/"recording.json") if (folder/"recording.json").exists() else {}
    if info.get("queued") != len(samples) or info.get("busy_frames"):
        warnings.append("写盘中断或部分时间点未保存，请查看采集记录。")
    result = read_json(folder/"result.json") if (folder/"result.json").is_file() else {}
    fingerprint = digest(meta, samples) if verify else None
    for name in ("plan", "detect"):
        if verify and (folder/f"{name}.json").is_file():
            extra = read_json(folder/f"{name}.json")
            if extra.pop("input_sha256", None) == fingerprint:
                result.update(extra)
            else:
                warnings.append(f"{name} 输入发生变化，请重新运行。")
    site = SiteMap(regions, samples, result)
    warnings.extend(result.get("map_warnings", []))
    if not regions:
        warnings.append("本轮没有下发停车区域。")
    if len(site.regions) != len(regions):
        warnings.append("部分区域的坐标、姿态或尺寸无效。")
    for s in samples:
        if not s["images"]:
            warnings.append(s["source"]+" 没有相机画面")
        for im in s["images"]:
            if im["file"]:
                counts[im["id"]] += 1
            if im.get("warning"):
                warnings.append(f'{s["source"]} 相机 {im["id"]} {im["warning"]}')
        if not valid_xy(s["pose_gnss"]) or s["main_vehicle"]["speed"] is None:
            warnings.append(s["source"]+" 主车位置或速度无效")
        s["gear"] = GearMode(s["main_vehicle"]["gear"]).name
        s["layer"] = site.moving(s)
    calibration = {}
    if meta["mode"] in ("survey", "patrol"):
        drive = info.get("survey", {})
        if not drive.get("completed"):
            issue = "未完成巡检路线或未确认驻车" if meta["mode"] == "patrol" else "未确认在 3～4 m 内正常停稳"
            warnings.append(f"{issue}，请检查控制记录。{info.get('reason')}")
        try:
            from calibration import build_calibration
            calibration = build_calibration(folder, meta, samples)
        except (ValueError, OSError, TypeError, KeyError, ImportError) as exc:
            warnings.append(f"投影对照页未生成。{exc}")
    elif info.get("reason") and info["reason"] != "采样窗口结束":
        warnings.append(f"采样窗口提前结束，原因是{info['reason']}。")
    if not counts:
        warnings.append("无有效相机图像，请核对本轮传感器。")
    stats = control_stats(folder/"controls.csv", info, warnings)
    speeds, xy = stats or ([abs(s["main_vehicle"]["speed"]) for s in samples
                            if s["main_vehicle"]["speed"] is not None], site.history)
    drift = max((math.dist(xy[0],p) for p in xy),default=None)
    if meta["mode"]=="capture" and drift and drift>0.1:
        warnings.append("静止采样位移超过 0.1 m")
    if info.get("park_echo_s") is None:
        warnings.append("本轮未记录到 P 挡回显。")
    summary = dict(samples=len(samples), images=sum(counts.values()), cameras=counts,
                   region_types=Counter(["正常停车","禁停","功能区"][r["type"]] for r in regions),
                   max_speed_mps=max(speeds,default=None), max_drift_m=drift, checked_png=verify,
                   warnings=warnings, recording=info, scene=meta["scene"], regions=len(regions))
    if meta["mode"] in ("survey", "patrol"):
        summary.update(calibration=calibration, survey=info.get("survey", {}))
    (folder/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8")
    base = site.base()
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 710">'+base+samples[-1]["layer"]+'</svg>'
    (folder/"map.svg").write_text(svg,encoding="utf8")
    payload = dict(meta=meta, summary=summary, samples=samples, result=result, base=base)
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    data = json.dumps(payload,ensure_ascii=False,allow_nan=False).replace("<","\\u003c")
    (folder/"index.html").write_text(template.replace("/*DATA*/",data),encoding="utf8")
    return summary
