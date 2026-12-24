"""只回放本任务的采集目录，原始图像、控制与采样记录保持只读。"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

from zone_data import CAPTURES, FORMAT, PROJECT, image_error, read_json, write_json
from zone_map import render_map, valid_rectangle


def latest_recording(root=CAPTURES):
    for path in sorted(Path(root).glob("*/static.json"), reverse=True):
        try:
            meta = read_json(path)
        except (OSError, ValueError):
            continue
        if (meta.get("project") == PROJECT and meta.get("format") == FORMAT
                and any((path.parent / "samples").glob("*.json"))):
            return path.parent
    raise ValueError(f"未找到功能区记录，请检查 {root}。")


def control_stats(folder: Path, info: dict, warnings: list[str]):
    try:
        with (folder / "controls.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows or len(rows) != info.get("received"):
            raise ValueError
        xy = [(float(r["x_m"]), float(r["y_m"])) for r in rows]
        speed = [abs(float(r["speed_mps"])) for r in rows]
        if not all(map(math.isfinite, speed)) or not all(math.isfinite(x) and math.isfinite(y) for x, y in xy):
            raise ValueError
        stationary = not (info.get("approach") or info.get("patrol"))
        if stationary and any(float(r["throttle_cmd"]) or float(r["steering_cmd"]) for r in rows):
            warnings.append("静止采集期间出现油门或转向指令。")
        drift = max(math.dist(xy[0], p) for p in xy)
        if stationary and drift > 0.1:
            warnings.append(f"主车相对起点的最大位移为 {drift:.3f} m，请核对驻车。")
        return max(speed), drift
    except (OSError, csv.Error, KeyError, TypeError, ValueError):
        warnings.append("逐帧控制数据不全或测量值无效，无法核实最大速度和位移。")
        return None, None


def read_samples(folder: Path, counts: Counter, warnings: list[str]):
    for path in sorted((folder / "samples").glob("*.json")):
        if not path.stem.isdecimal():
            continue
        try:
            sample = read_json(path)
        except (OSError, ValueError):
            warnings.append(f"{path.name} 无法读取，已跳过。")
            continue
        sample["source"] = "samples/" + path.name
        if not sample["images"]:
            warnings.append(f"{path.name} 没有车载相机画面。")
        for item in sample["images"]:
            error = image_error(folder, item, path.stem)
            if error:
                item.update(file=None, warning=error)
            else:
                counts[item["id"]] += 1
            if item.get("warning"):
                warnings.append(f'{path.name} · 相机 {item["id"]} · {item["warning"]}')
        if any(sample["pose_gnss"].get(key) is None for key in ("pos_x", "pos_y", "ori_z")):
            warnings.append(f"{path.name} 主车位置或航向无效。")
        yield sample


def sampling_warnings(info: dict, times: list[float | None]) -> list[str]:
    """记录重试次数与实际采样间隔。忙碌帧数并不等于缺失的图像组数。"""
    messages = []
    if info.get("queued") != len(times):
        messages.append(f'入队 {info.get("queued", "未知")} 组，实际读取 {len(times)} 组，请检查采样记录。')
    if info.get("busy_frames"):
        gap = None
        for a, b in zip(times, times[1:]):
            if a is not None and b is not None:
                gap = max(gap or 0., b-a)
        detail = f"相邻采样最长间隔 {gap:.3f} 秒。" if gap is not None else ""
        messages.append(f'采样队列忙，{info["busy_frames"]} 个控制帧推迟采样。{detail}')
    return messages


def build_report(folder: Path) -> dict:
    folder = Path(folder).resolve()
    meta = read_json(folder / "static.json")
    if meta.get("project") != PROJECT or meta.get("format") != FORMAT:
        raise ValueError("请选择功能区合规检测的单次采集目录，其他任务的记录不会被修改。")
    ext = meta["vla_extension"]
    regions = ext["regions"]
    ids = [r["id"] for r in regions if r["type"] == 2]
    warnings, counts = [], Counter()
    if not ids:
        warnings.append("本轮没有 type=2 功能区，请核对平台场景和区域数据。")
    if len(ids) != len(set(ids)):
        warnings.append("存在重复的功能区 ID，请结合位置核对。")
    for obj in regions + ext["buildings"]:
        if not valid_rectangle(obj):
            warnings.append(f'对象 {obj["id"]} 的位置、方向或尺寸无效，地图已跳过。')
    samples = list(read_samples(folder, counts, warnings))
    if not samples:
        raise ValueError("没有可读取的采样记录。")
    info_path = folder / "recording.json"
    info = read_json(info_path) if info_path.is_file() else {}
    if meta.get("mode") == "patrol":
        if not info.get("patrol", {}).get("completed"):
            warnings.append("巡检未走完，" + info.get("reason", "缺少结束记录") + "。")
    elif meta.get("mode") == "approach":
        if not info.get("approach", {}).get("completed"):
            warnings.append("靠近读牌未正常完成，" + info.get("reason", "缺少结束记录") + "。")
    elif info.get("reason") != "采样窗口结束":
        warnings.append("采样未完成预设窗口，" + info.get("reason", "缺少结束记录") + "。")
    warnings.extend(sampling_warnings(info, [s["scene_status"]["used_time"] for s in samples]))
    if info.get("park_echo_s") is None:
        warnings.append("采样窗口内未确认 P 挡回显。")
    speed, drift = control_stats(folder, info, warnings)
    summary = dict(scene=meta["scene"], samples=len(samples), images=sum(counts.values()),
                   cameras=dict(counts), regions=len(regions), zone_ids=ids, recording=info,
                   max_speed_mps=speed, max_drift_m=drift, warnings=warnings)
    write_json(folder / "summary.json", summary)
    pose = next((s["pose_gnss"] for s in samples
                 if all(s["pose_gnss"].get(k) is not None for k in ("pos_x", "pos_y"))), None)
    (folder / "map.svg").write_text(render_map(ext, pose), encoding="utf-8")
    # 页面和原图可直接从本地磁盘打开，不依赖网络或本地服务器。
    payload = dict(meta=meta, summary=summary, samples=samples)
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("zone_viewer.html").read_text(encoding="utf-8")
    (folder / "index.html").write_text(template.replace("/*DATA*/", data), encoding="utf-8")
    return summary
