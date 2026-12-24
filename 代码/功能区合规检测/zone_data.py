"""功能区专用采集格式。每组相机画面和同一仿真帧的状态共享一个索引。"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

PROJECT = "function-zone-inspection"
FORMAT = 1
ROOT = Path(__file__).resolve().parent
CAPTURES = ROOT / "captures"
APPROACHES = ROOT / "approaches"
PATROLS = ROOT / "patrols"


def write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot(msg, command) -> dict:
    # 图像样本携带同帧障碍物。旧样本可能缺少该字段，不能当成 SDK 返回空列表。
    data = json.loads(msg.model_dump_json(include={
        "scene_status": True, "main_vehicle": True, "pose_gnss": True,
        "sensor": {"ego_rgb_cams"}, "obstacles": True,
    }))
    data["command"] = command.model_dump(mode="json")
    return data


def save_sample(folder: Path, index: int, data: dict, cameras) -> None:
    specs = data["sensor"]["ego_rgb_cams"]
    by_id: dict[str, dict] = {cam["id"]: cam for cam in specs}
    expected = Counter(cam["id"] for cam in specs)
    received = Counter(cam.id for cam in cameras)
    images = data["images"] = []
    for offset, cam in enumerate(cameras):
        item = {"id": cam.id, "file": None}
        images.append(item)
        frame = cam.frame
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.size == 0
                or frame.ndim != 3 or frame.shape[2] != 3):
            item["warning"] = "图像缺失或格式异常"
            continue
        height, width = frame.shape[:2]
        spec = by_id.get(cam.id)
        if spec is None:
            item["warning"] = "缺少相机标定"
        elif expected[cam.id] != 1 or received[cam.id] != 1:
            item["warning"] = "相机编号重复，无法唯一匹配标定"
        elif (width, height) != (spec["image_width"], spec["image_height"]):
            item["warning"] = "实际分辨率与相机标定不符"
        try:
            ok, encoded = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise ValueError("编码器返回失败")
        except (cv2.error, ValueError):
            item["warning"] = "PNG 编码失败"
            continue
        # SDK 已解码为 BGR。使用数字文件名，允许相机编号含中文、冒号和斜杠。
        relative = f"frames/{index:05d}_{offset:02d}.png"
        (folder / relative).write_bytes(encoded.tobytes())
        item.update(file=relative, width=width, height=height,
                    sha256=hashlib.sha256(encoded).hexdigest())
    for missing in (expected - received).elements():
        images.append({"id": missing, "file": None, "warning": "相机缺图"})
    write_json(folder / "samples" / f"{index:05d}.json", data)


def image_error(folder: Path, item: dict, index: str) -> str | None:
    return checked_frame(folder, item, index)[1]


def checked_frame(folder: Path, item: dict, index: str) -> tuple[np.ndarray | None, str | None]:
    """回放只读本组的 PNG，校验失败时保留原始文件与索引供排查。"""
    name = item.get("file")
    if not isinstance(name, str) or not name:
        return None, item.get("warning") or "未保存原图"
    if not re.fullmatch(rf"frames/{re.escape(index)}_[0-9]{{2,}}\.png", name):
        return None, "图像路径与采样索引不符"
    path = folder / name
    try:
        if path.resolve().parent != folder / "frames":
            return None, "图像不在当前采集目录"
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != item.get("sha256"):
            return None, "原图校验失败"
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR) if raw else None
        if image is None or image.shape[:2] != (item.get("height"), item.get("width")):
            return None, "图像无法解码或尺寸已变化"
    except (OSError, cv2.error):
        return None, "原图缺失或读取失败"
    return image, None
