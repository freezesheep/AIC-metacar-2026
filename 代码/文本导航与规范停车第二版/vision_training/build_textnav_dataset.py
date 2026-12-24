"""构建文本导航域的训练数据：从历史运行/测绘/采集抽取四路相机帧，生成 YOLO11-seg 伪标签。

- 教师：当前多视角检测链路（parking.onnx 实例掩码 + 专项路障 + 极小锥桶），经与实时相同的
  地面投影与几何门控（建筑遮挡、贴楼体距离、裁剪上沿、物理尺寸、车身覆盖抑制）过滤；
  另补充颜色检测器的高置信锥桶框（矩形多边形）。
- 与 vision_bench 的评测运行整轮隔离（12/20 晚全部运行、12/24 16:34/14:19、12/22 满分轮、
  第二版 17:04 一轮都不进入训练），避免评测泄漏。
- 与停车区违规检测第二版的既有训练/验证列表合并，保留车辆/锥桶/路障的旧域样本防遗忘。
- 输出到 --workdir（默认 D:/AiC-textnav-training，避免占用 C 盘）。

用法（第二版目录，CPU 环境）::

    python -B -m vision_training.build_textnav_dataset
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from navigation.obstacle_map import DYNAMIC_KINDS, ROADBLOCK_KINDS  # noqa: E402
from navigation.vehicle_gate import VehicleGate  # noqa: E402
from perception.camera import GroundProjection  # noqa: E402
from perception.multiview import MultiViewDetector, project_object  # noqa: E402
from perception.obstacle_vision import detect_obstacles  # noqa: E402
from vision_bench.common import image as load_image, rotate_view  # noqa: E402

DEFAULT_ORIGINAL = ROOT.parent / "文本导航与规范停车"
DEFAULT_PARKING_V2 = ROOT.parent / "停车区违规检测第二版"
DEFAULT_WORKDIR = Path("D:/AiC-textnav-training")
# 评测集使用的运行整轮排除，防止训练泄漏。
BENCH_RUNS = {
    "20261224_163400_933532", "20261224_141917_403170", "20261222_145346_158819",
    "20261224_170457_671528",
}
TEACHER_VEHICLE = 0.45   # 教师正样本最低置信度
TEACHER_CONE = 0.45
TEACHER_BARRIER = 0.65
TEACHER_COLOR_CONE = 0.75
# 教师车辆标签的物理尺寸范围（米）：滤掉由立面/玻璃幕墙误检出的超大框。
TEACHER_VEHICLE_WIDTH_M = (1.0, 7.5)  # 侧向可见的停放车框宽约等于车长 4.5~5.5 m
TEACHER_VEHICLE_HEIGHT_M = (0.9, 2.5)
# 2026-12-17/18 的旧版园区/办公楼场景（沥青路面、草地、玻璃办公楼）与正式住宅街道域差异大，
# 且教师模型在其中把灌木、玻璃幕墙误判为车辆，不纳入本轮域适配数据。
SKIP_RUN_PREFIXES = ("20261217", "20261218")
RUN_PATTERNS = (
    (re.compile(r"^yolo_(0|1|-1)_(-?\d+(?:\.\d+)?)\.png$"), {"0": "0", "1": "1", "-1": "2"}),
    (re.compile(r"^side_(1|-1)_(-?\d+(?:\.\d+)?)\.png$"), {"1": "1", "-1": "2"}),
    (re.compile(r"^(?:before|obstacle)_(-?\d+(?:\.\d+)?)\.png$"), None),
    (re.compile(r"^stop_([0-3])\.png$"), "stop"),
)


def _utf8():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _is_bench(run_name):
    return run_name in BENCH_RUNS or run_name.startswith(("20261220_19", "20261220_20"))


def _run_items(runs_dir):
    """扫描运行目录中四路相机的原始帧，返回条目（图片路径、相机、位姿、楼栋等）。"""
    if not runs_dir.is_dir():
        return
    for folder in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        if _is_bench(folder.name) or folder.name.startswith(SKIP_RUN_PREFIXES):
            continue
        opening, static, telemetry_path = folder / "opening.json", folder / "static.json", folder / "telemetry.csv"
        if not (opening.is_file() and static.is_file() and telemetry_path.is_file()):
            continue
        try:
            info = _read(opening)
            buildings = (_read(static).get("buildings")
                         or _read(static).get("vla_extension", {}).get("buildings") or [])
        except (OSError, ValueError):
            continue
        cameras = {str(cam["id"]): cam for cam in info["sensor"]["ego_rgb_cams"]}
        car = info.get("main_vehicle") or {}
        ego_size = (float(car.get("length", 4.8)), float(car.get("width", 2.0)))
        with telemetry_path.open(encoding="utf-8-sig") as file:
            rows = []
            for row in csv.DictReader(file):
                try:
                    rows.append((float(row["t_s"]), float(row["x_m"]), float(row["y_m"]), float(row["yaw_deg"])))
                except (KeyError, TypeError, ValueError):
                    continue
        if not rows:
            continue
        for path in sorted(folder.glob("*.png")):
            name = path.name
            if name.endswith("_marked.png") or name.startswith(("board_", "route", "map_")):
                continue
            cam_id, t = None, None
            for pattern, mapping in RUN_PATTERNS:
                match = pattern.match(name)
                if not match:
                    continue
                if mapping == "stop":
                    cam_id, t = match.group(1), None
                elif mapping is None:
                    cam_id, t = "0", float(match.group(1))
                else:
                    cam_id, t = mapping[match.group(1)], float(match.group(2))
                break
            if cam_id is None or cam_id not in cameras:
                continue
            if t is None:  # stop_i.png 使用保护停车/停稳时刻
                t = rows[-1][0]
            _, x, y, ori = min(rows, key=lambda row: abs(row[0] - t))
            yield {"source": f"run/{folder.name}/{name}", "path": path, "camera": cameras[cam_id],
                   "cam_id": cam_id, "front": cam_id == "0", "pose": (x, y, -math.radians(ori)),
                   "buildings": buildings, "ego_size": ego_size, "time_s": t}


def _sample_items(collection_dir, source_label):
    """测绘（surveys）与静止采集（captures）：仅用前视 `_00` 帧与对应 sample JSON。"""
    if not collection_dir.is_dir():
        return
    for folder in sorted(p for p in collection_dir.iterdir() if p.is_dir()):
        if folder.name.startswith(SKIP_RUN_PREFIXES):
            continue
        samples, frames = folder / "samples", folder / "frames"
        if not (samples.is_dir() and frames.is_dir()):
            continue
        try:
            static = _read(folder / "static.json")
            buildings = (static.get("buildings")
                         or static.get("vla_extension", {}).get("buildings") or [])
        except (OSError, ValueError):
            continue
        for sample_path in sorted(samples.glob("*.json")):
            try:
                sample = _read(sample_path)
            except (OSError, ValueError):
                continue
            images = sample.get("images") or []
            cameras = {str(cam["id"]): cam for cam in sample.get("sensor", {}).get("ego_rgb_cams", [])}
            if "0" not in cameras:
                continue
            for item in images:
                if str(item.get("id")) != "0":
                    continue
                path = folder / item.get("file", f"frames/{sample_path.stem}_00.png")
                if not path.is_file():
                    continue
                pose = sample.get("pose_gnss") or {}
                car = sample.get("main_vehicle") or {}
                try:
                    t = float(sample.get("scene_status", {}).get("used_time", 0.0))
                    yield {"source": f"{source_label}/{folder.name}/{path.name}", "path": path,
                           "camera": cameras["0"], "cam_id": "0", "front": True,
                           "pose": (float(pose["pos_x"]), float(pose["pos_y"]), -math.radians(float(pose["ori_z"]))),
                           "buildings": buildings,
                           "ego_size": (float(car.get("length", 4.8)), float(car.get("width", 2.0))),
                           "time_s": t}
                except (KeyError, TypeError, ValueError):
                    continue


def _polygon_area(points):
    x, y = points[:, 0], points[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _label_polygon(obj, shape):
    """教师检测的多边形（缺失时用框四角），裁剪到图像范围；返回归一化坐标列表或 None。"""
    h, w = shape[:2]
    poly = obj.get("polygon") or []
    if len(poly) >= 3:
        pts = np.asarray(poly, dtype=float)
    else:
        x1, y1, x2, y2 = (float(v) for v in obj["xyxy"])
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1e-3)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1e-3)
    if _polygon_area(pts) < 12.0:
        return None
    norm = pts / np.array([w, h])
    return norm.round(6).tolist()


def _box_iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    common = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - common
    return common / union if union > 0 else 0.0


def _covered(block, car):
    """与 perception/multiview._infer 相同的车身部件覆盖抑制。"""
    if block.kind == "cone" or car.confidence < block.confidence + 0.10:
        return False
    bx, by, bw, bh = block.box
    cx, cy, cw, ch = car.box
    ix = max(0, min(bx + bw, cx + cw) - max(bx, cx))
    iy = max(0, min(by + bh, cy + ch) - max(by, cy))
    return ix * iy >= 0.6 * max(1, bw * bh)


def teacher_labels(detector, pixels, camera, pose, front, buildings, ego_size):
    """返回 (YOLO 分割标签行列表, 各类计数)。"""
    camera = dict(camera)
    camera["frame_shape"] = list(pixels.shape)
    raw = detector.predict_image(pixels)
    model = GroundProjection.from_camera(camera, pixels.shape)
    projected = []
    for obj in raw:
        item, _ = project_object(obj, model, pixels.shape, front=front, ego_size=ego_size if front else None)
        if item is not None:
            projected.append((obj, item))
    vehicles = [(o, it) for o, it in projected if it.kind in DYNAMIC_KINDS]
    roadblocks = [(o, it) for o, it in projected if it.kind in ROADBLOCK_KINDS and it.kind not in DYNAMIC_KINDS]
    gate = VehicleGate(buildings)
    v_visible, _ = gate.filter(pose, camera, [it for _, it in vehicles])
    r_visible, _ = gate.filter(pose, camera, [it for _, it in roadblocks], roadblocks=True)
    v_keep = [(o, it) for o, it in vehicles if any(it == v for v in v_visible)]
    r_keep = [(o, it) for o, it in roadblocks
              if any(it == v for v in r_visible) and not any(_covered(it, v) for _, v in v_keep)]

    candidates = []
    fx_px, fy_px = model.fx * pixels.shape[1], model.fy * pixels.shape[0]
    for obj, item in v_keep:
        if item.confidence < TEACHER_VEHICLE or item.weak_vehicle:
            continue
        depth = item.forward - model.x
        width_m = item.box[2] * depth / fx_px
        height_m = item.box[3] * depth / fy_px
        if not (TEACHER_VEHICLE_WIDTH_M[0] <= width_m <= TEACHER_VEHICLE_WIDTH_M[1]
                and TEACHER_VEHICLE_HEIGHT_M[0] <= height_m <= TEACHER_VEHICLE_HEIGHT_M[1]):
            continue
        candidates.append((0, item.confidence, obj, item.box))
    for obj, item in r_keep:
        if item.kind == "cone" and item.confidence >= TEACHER_CONE:
            candidates.append((1, item.confidence, obj, item.box))
        elif item.kind == "barrier" and item.confidence >= TEACHER_BARRIER:
            candidates.append((2, item.confidence, obj, item.box))

    # 颜色检测器的强锥桶补充（矩形多边形），不与已有锥桶框重叠时才加入。
    conic_boxes = [box for cls, _, _, box in candidates if cls == 1]
    try:
        color = detect_obstacles(pixels, camera, vehicle_cues=False)
        color_visible, _ = gate.filter(pose, camera, [d for d in color if d.kind == "cone"], roadblocks=True)
    except (ValueError, KeyError):
        color_visible = []
    for detection in color_visible:
        if detection.confidence < TEACHER_COLOR_CONE:
            continue
        x, y, w, h = detection.box
        box = (x, y, w, h)
        if any(_box_iou((x, y, x + w, y + h), (b[0], b[1], b[0] + b[2], b[1] + b[3])) > 0.2 for b in conic_boxes):
            continue
        candidates.append((1, detection.confidence, {"polygon": [], "xyxy": [x, y, x + w, y + h]}, box))
        conic_boxes.append(box)

    # 同类别高 IoU/包含的重复框只保留置信度最高者。
    candidates.sort(key=lambda c: -c[1])
    lines, kept_boxes, counts = [], [], Counter()
    for cls, confidence, obj, box in candidates:
        x, y, w, h = box
        xyxy = (x, y, x + w, y + h)
        if any(kcls == cls and (_box_iou(xyxy, other) > 0.55 or
                                max(0, min(xyxy[2], other[2]) - max(xyxy[0], other[0])) *
                                max(0, min(xyxy[3], other[3]) - max(xyxy[1], other[1]))
                                >= 0.8 * min(w * h, (other[2] - other[0]) * (other[3] - other[1])))
               for kcls, other in kept_boxes):
            continue
        polygon = _label_polygon(obj, pixels.shape)
        if polygon is None:
            continue
        lines.append(f"{cls} " + " ".join(f"{px:.6f} {py:.6f}" for px, py in polygon))
        kept_boxes.append((cls, xyxy))
        counts[cls] += 1
    return lines, counts


def _preview(samples, path, columns=3):
    """把若干带标签的样本画成联系表，便于人工核对伪标签质量。"""
    cell_w, cell_h = 320, 240
    rows = int(math.ceil(len(samples) / columns))
    canvas = np.full((rows * cell_h, columns * cell_w, 3), 24, np.uint8)
    colors = {0: (120, 230, 100), 1: (40, 170, 255), 2: (230, 130, 240)}
    for index, (image_path, lines, shape) in enumerate(samples):
        pixels = load_image(image_path)
        h, w = pixels.shape[:2]
        for line in lines:
            parts = line.split()
            cls = int(parts[0])
            coords = np.asarray([float(v) for v in parts[1:]]).reshape(-1, 2) * [w, h]
            pts = np.round(coords).astype(np.int32)
            cv2.polylines(pixels, [pts], True, colors.get(cls, (255, 255, 255)), 2)
        thumb = cv2.resize(pixels, (cell_w, cell_h))
        r, c = divmod(index, columns)
        canvas[r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w] = thumb
    ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if ok:
        encoded.tofile(str(path))


def main(argv=None):
    _utf8()
    parser = argparse.ArgumentParser(description="构建文本导航域分割训练数据")
    parser.add_argument("--original-root", type=Path, default=DEFAULT_ORIGINAL)
    parser.add_argument("--parking-v2", type=Path, default=DEFAULT_PARKING_V2)
    parser.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR)
    parser.add_argument("--val-every", type=int, default=7, help="文本导航样本每 N 个分一个到验证集")
    args = parser.parse_args(argv)
    workdir = args.workdir
    original = args.original_root.resolve()
    pv2_data = (args.parking_v2 / "dataset").resolve()

    items = list(_run_items(original / "runs")) + list(_run_items(ROOT / "runs"))
    items += list(_sample_items(original / "surveys", "survey")) + list(_sample_items(original / "captures", "capture"))
    print(f"候选文本导航帧 {len(items)}")

    for sub in ("images/train_tn", "images/val_tn", "labels/train_tn", "labels/val_tn", "candidate"):
        (workdir / sub).mkdir(parents=True, exist_ok=True)
    for stale in list((workdir / "images/train_tn").glob("*")) + list((workdir / "images/val_tn").glob("*")):
        stale.unlink()
    for stale in list((workdir / "labels/train_tn").glob("*")) + list((workdir / "labels/val_tn").glob("*")):
        stale.unlink()

    detector = MultiViewDetector()
    detector.warmup()
    seen_hash = set()
    records, skipped = [], Counter()
    started = time.perf_counter()
    for index, item in enumerate(items):
        path = item["path"]
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            skipped["unreadable"] += 1
            continue
        if digest in seen_hash:
            skipped["duplicate"] += 1
            continue
        seen_hash.add(digest)
        try:
            pixels = load_image(path)
        except ValueError:
            skipped["decode"] += 1
            continue
        if pixels.shape[:2] != (480, 640):
            skipped["resolution"] += 1
            continue
        camera, pose = item["camera"], item["pose"]
        front = item["front"]
        if not front:
            camera, pose = rotate_view(camera, pose, pixels.shape)
        try:
            lines, counts = teacher_labels(detector, pixels, camera, pose, front,
                                           item["buildings"], item["ego_size"])
        except Exception as exc:  # 单帧失败不中断整批
            skipped[f"error:{type(exc).__name__}"] += 1
            continue
        records.append({**{k: v for k, v in item.items() if k not in ("camera", "buildings")},
                        "lines": lines, "counts": counts})
        if (index + 1) % 200 == 0:
            print(f"  处理 {index + 1}/{len(items)}，已生成 {len(records)} 条……")
    detector.close()
    print(f"教师标注完成：{len(records)} 条，用时 {time.perf_counter() - started:.0f}s，跳过 {dict(skipped)}")

    # 分类分层划分训练/验证。
    records.sort(key=lambda r: r["source"])
    counters = Counter()
    split_counts = Counter()
    manifest_records = []
    for record in records:
        key = (record["counts"].get(0, 0) > 0, record["counts"].get(1, 0) > 0, record["counts"].get(2, 0) > 0)
        index = counters[key]
        counters[key] += 1
        split = "val" if index % args.val_every == args.val_every - 1 else "train"
        name = f"tn_{len(manifest_records):05d}"
        shutil.copyfile(record["path"], workdir / f"images/{split}_tn/{name}.png")
        (workdir / f"labels/{split}_tn/{name}.txt").write_text(
            ("\n".join(record["lines"]) + "\n") if record["lines"] else "", encoding="utf-8")
        split_counts[split] += 1
        manifest_records.append({"name": name, "split": split, "source": record["source"],
                                 "camera_id": record["cam_id"], "time_s": record["time_s"],
                                 "labels": dict(record["counts"])})

    # 合并停车区第二版既有数据集，避免旧域能力遗忘。
    def pv2_list(name):
        return [(pv2_data / line.strip().lstrip("./")).resolve() for line in
                (pv2_data / name).read_text(encoding="utf-8").splitlines() if line.strip()]

    train = pv2_list("train.txt") + sorted((workdir / "images/train_tn").glob("*.png"))
    val = pv2_list("val.txt") + sorted((workdir / "images/val_tn").glob("*.png"))
    missing = [p for p in train + val if not p.is_file()]
    if missing:
        print(f"警告：停车区第二版数据集缺图 {len(missing)} 个（示例 {missing[:2]}）")
    (workdir / "train.txt").write_text("\n".join(str(p) for p in train) + "\n", encoding="utf-8")
    (workdir / "val.txt").write_text("\n".join(str(p) for p in val) + "\n", encoding="utf-8")
    (workdir / "data.yaml").write_text(
        f"train: {(workdir / 'train.txt').as_posix()}\nval: {(workdir / 'val.txt').as_posix()}\n"
        "names: [vehicle, cone, barrier]\n", encoding="utf-8")

    total = Counter()
    empty = 0
    for record in manifest_records:
        if not record["labels"]:
            empty += 1
        for cls, count in record["labels"].items():
            total[int(cls)] += count
    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "workdir": str(workdir), "excluded_bench_runs": sorted(BENCH_RUNS) + ["20261220_19*", "20261220_20*"],
        "teacher_thresholds": {"vehicle": TEACHER_VEHICLE, "cone": TEACHER_CONE,
                               "barrier": TEACHER_BARRIER, "color_cone": TEACHER_COLOR_CONE,
                               "vehicle_width_m": TEACHER_VEHICLE_WIDTH_M,
                               "vehicle_height_m": TEACHER_VEHICLE_HEIGHT_M},
        "skipped_run_prefixes": list(SKIP_RUN_PREFIXES),
        "textnav": {"images": len(manifest_records), "splits": dict(split_counts), "empty_frames": empty,
                    "boxes": {"vehicle": total[0], "cone": total[1], "barrier": total[2]}},
        "parking_v2": {"train": len(train) - split_counts["train"], "val": len(val) - split_counts["val"]},
        "skipped": dict(skipped), "records": manifest_records,
    }
    (workdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"训练集 {len(train)} 张，验证集 {len(val)} 张；文本导航 {dict(split_counts)}，"
          f"空背景帧 {empty}，框数 {dict(manifest['textnav']['boxes'])}")

    # 联系表：优先展示含车辆/锥桶的样本与若干纯背景街道帧。
    shown = [r for r in manifest_records if r["labels"]][:9] + [r for r in manifest_records if not r["labels"]][:3]
    samples = []
    for record in shown[:12]:
        folder = "val_tn" if record["split"] == "val" else "train_tn"
        image_path = workdir / f"images/{folder}/{record['name']}.png"
        lines = (workdir / f"labels/{folder}/{record['name']}.txt").read_text(encoding="utf-8").splitlines()
        samples.append((image_path, lines, (480, 640)))
    if samples:
        _preview(samples, workdir / "preview_train.jpg")
        print(f"样本联系表：{workdir / 'preview_train.jpg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
