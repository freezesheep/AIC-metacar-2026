"""对已采集的各路相机逐张识别，保存证据、确认时刻和可供 SDK 使用的文本字段。"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

import config
from capture import write_json
from replay import build_report, read_json, read_samples

from .ocr import Consensus, SignReader


def analyze_capture(folder: Path, reader: SignReader) -> dict:
    folder = folder.resolve()
    meta = read_json(folder / "static.json")
    if meta.get("format") != 1:
        raise ValueError("请选择含 static.json 的有效采样目录")
    buildings = meta["vla_extension"]["buildings"]
    tracker = Consensus()
    results = {}
    hits = Counter()
    by_camera = Counter()
    missing = []
    start = perf_counter()
    for sample in read_samples(folder, verify=False):
        t = sample["scene_status"]["used_time"]
        readings = []
        for image in sample["images"]:
            name = image["file"]
            camera = image["id"]
            if not name:
                missing.append([sample["source"], camera])
                continue
            try:
                raw = (folder / name).read_bytes()
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
            except (OSError, cv2.error):
                img = None
            if img is None or img.shape[:2] != (image["height"], image["width"]):
                missing.append([sample["source"], camera])
                continue
            result = reader.read(img, buildings)
            readings.append(result)
            by_camera[camera] += 1
            if result.instruction:
                hits[camera] += 1
            results[name] = {
                "time_s": t,
                "camera": camera,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "score": result.score,
                **asdict(result),
            }
        tracker.observe(t, readings)
    task = tracker.confirmed
    summary = {
        "created_at": meta["created_at"],
        "rapidocr": version("rapidocr"),
        "onnxruntime": version("onnxruntime"),
        "settings": {
            "min_line_score": config.OCR_MIN_LINE_SCORE,
            "confirmations": config.OCR_CONFIRMATIONS,
            "window": config.OCR_WINDOW,
        },
        "elapsed_s": round(perf_counter() - start, 3),
        "image_counts": dict(by_camera),
        "detected_counts": {cam: hits[cam] for cam in by_camera},
        "missing": missing,
        "decision": "conflict" if tracker.conflict else ("confirmed" if task else "unconfirmed"),
        "confirmed_at_s": tracker.confirmed_at,
        "instruction": asdict(task) if task else None,
        "vla_extension": task.to_vla().model_dump(mode="json", by_alias=True, exclude_none=True)
        if task
        else None,
        "images": results,
    }
    write_json(folder / "ocr.json", summary)
    build_report(folder)
    return summary


def run_ocr(folders: list[Path]) -> int:
    if not folders:
        raise ValueError("没有可供识别的采样目录")
    reader = SignReader()
    ok = True
    for folder in folders:
        print(f"正在逐帧识别 {folder.name}", flush=True)
        result = analyze_capture(folder, reader)
        print(
            "通过指令检查的画面数 / 已读图像数  "
            + "　".join(
                f"相机 {cam}  {result['detected_counts'][cam]}/{count}"
                for cam, count in result["image_counts"].items()
            )
        )
        if result["missing"]:
            print(f"缺失或损坏图像 {len(result['missing'])} 张，详见 ocr.json")
        task = result["instruction"]
        if task:
            print(f"多帧确认于仿真 {result['confirmed_at_s']:.3f} s")
            for label, key in (
                ("原文", "ocr_text"),
                ("时间", "time_phrase"),
                ("地点", "location_phrase"),
                ("行为", "action_phrase"),
            ):
                print(f"{label}　{task[key]}")
        else:
            ok = False
            print(
                "多帧结果冲突，未生成提交内容"
                if result["decision"] == "conflict"
                else "尚无稳定的完整指令，未生成提交内容"
            )
        print(folder.resolve() / "index.html")
    return 0 if ok else 1
