"""构建文本导航视觉评测集 dataset.json（只读历史运行，不修改原工程）。

弱标签来源（均独立于待评测的多视角后端）：
- dec20_silver：12/20 碰撞轮的车辆框由旧 YOLOX 链路（perception.yolo + _project_box + 建筑过滤）标注；
- clean_street：无车/无路障的干净行驶帧，车辆与路障标注为空；真实锥桶框由现有颜色检测器
  （detect_obstacles + 建筑过滤）标注，用于粗测锥桶召回；
- synthetic：合成横障（4 类 × 4/8/14 m）在评测时按 physics 投影现场生成，标注为 ROI 与期望类别。

用法::

    python -B -m vision_bench.build_dataset
    python -B -m vision_bench.build_dataset --original-runs ../文本导航与规范停车/runs
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from navigation.vehicle_gate import VehicleGate  # noqa: E402
from perception.camera import GroundProjection  # noqa: E402
from perception.obstacle_vision import detect_obstacles  # noqa: E402
from perception.vehicle_stream import _project_box  # noqa: E402
from perception.yolo import VehicleDetector  # noqa: E402
from vision_bench.common import image, rotate_view, xywh_to_xyxy  # noqa: E402

DEFAULT_ORIGINAL = ROOT.parent / "文本导航与规范停车" / "runs"
SYNTHETIC_KINDS = ("银色波形护栏", "银灰横栏", "纯橙挡板", "红白挡板")
SYNTHETIC_DEPTHS = (4, 8, 14)
CLEAN_RUNS = (
    # (root_key, run, [(glob, cam_id, view, front)])
    ("original", "20261224_163400_933532", [
        ("yolo_0_*.png", "0", 0, True), ("obstacle_*.png", "0", 0, True),
        ("yolo_1_*.png", "1", 1, False), ("yolo_-1_*.png", "2", -1, False)]),
    ("original", "20261224_141917_403170", [
        ("yolo_0_*.png", "0", 0, True), ("obstacle_*.png", "0", 0, True),
        ("yolo_1_*.png", "1", 1, False), ("yolo_-1_*.png", "2", -1, False)]),
    ("original", "20261222_145346_158819", [
        ("yolo_0_*.png", "0", 0, True), ("obstacle_*.png", "0", 0, True),
        ("yolo_1_*.png", "1", 1, False), ("yolo_-1_*.png", "2", -1, False)]),
    ("local", "20261224_170457_671528", [
        ("yolo_0_*.png", "0", 0, True), ("obstacle_*.png", "0", 0, True),
        ("side_1_*.png", "1", 1, False), ("side_-1_*.png", "2", -1, False)]),
)
_TIME = re.compile(r"_(-?\d+(?:\.\d+)?)\.png$")


def _utf8():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _telemetry(folder):
    path = Path(folder) / "telemetry.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig") as file:
        return [(float(r["t_s"]), float(r["x_m"]), float(r["y_m"]), float(r["yaw_deg"]))
                for r in csv.DictReader(file)]


def _pose_at(rows, t):
    _, x, y, ori = min(rows, key=lambda r: abs(r[0] - t))
    return x, y, -math.radians(ori)


class _Run:
    """单个运行目录的标定、楼栋、位姿与门控缓存。"""

    def __init__(self, folder):
        self.folder = Path(folder)
        opening = _read(self.folder / "opening.json")
        self.cameras = {str(cam["id"]): cam for cam in opening["sensor"]["ego_rgb_cams"]}
        car = opening["main_vehicle"]
        self.ego_size = (float(car["length"]), float(car["width"]))
        self.gate = VehicleGate(_read(self.folder / "static.json").get("buildings") or [])
        self.telemetry = _telemetry(self.folder)

    def view(self, cam_id, time_s, image_shape):
        camera = self.cameras[cam_id]
        pose = _pose_at(self.telemetry, time_s)
        front = cam_id == "0"
        if not front:
            camera, pose = rotate_view(camera, pose, image_shape)
        camera = dict(camera)
        camera["frame_shape"] = list(image_shape)
        return camera, pose, front


def _yolox_vehicles(detector, image_pixels, camera, pose, gate, ego_size):
    """旧 YOLOX 链路的车辆框（dec20_silver 的弱标签）。"""
    boxes = detector(image_pixels)
    model = GroundProjection.from_camera(camera, image_pixels.shape)
    items = []
    for box in boxes:
        item, _ = _project_box(box, model, image_pixels.shape, front=True, ego_size=ego_size)
        if item is not None:
            items.append(item)
    visible, _ = gate.filter(pose, camera, items)
    return [d for d in visible if d.kind == "parked_car"]


def _color_labels(image_pixels, camera, pose, gate):
    """现有颜色/几何检测器的锥桶与路障框（clean_street 的弱标签）。"""
    items = detect_obstacles(image_pixels, camera, vehicle_cues=False)
    visible, _ = gate.filter(pose, camera, items, roadblocks=True)
    cones, barriers = [], []
    for item in visible:
        record = {"box": xywh_to_xyxy(item.box), "kind": item.kind,
                  "forward": round(item.forward, 2), "right": round(item.right, 2),
                  "confidence": round(item.confidence, 3)}
        if item.kind == "cone":
            cones.append(record)
        elif item.kind in ("barrier", "guardrail"):
            barriers.append(record)
    return cones, barriers


def build_dec20(original_runs, detector):
    entries = []
    if not original_runs.is_dir():
        print(f"原工程 runs 目录不存在，跳过 dec20_silver: {original_runs}")
        return entries
    for folder in sorted(p for p in original_runs.iterdir()
                         if p.is_dir() and p.name.startswith(("20261220_19", "20261220_20"))):
        try:
            result = _read(folder / "result.json")
        except (OSError, ValueError):
            continue
        if not (result.get("reason") and "碰撞" in result["reason"]):
            continue
        run = _Run(folder)
        candidates = {}
        for path in sorted(list(folder.glob("before_*.png")) + list(folder.glob("obstacle_*.png"))):
            match = _TIME.search(path.name)
            if not match or path.name.endswith("_marked.png"):
                continue
            t = round(float(match.group(1)), 4)
            candidates.setdefault(t, path)
        labeled = []
        for t in sorted(candidates):
            path = candidates[t]
            pixels = image(path)
            camera, pose, _ = run.view("0", t, pixels.shape)
            cars = [d for d in _yolox_vehicles(detector, pixels, camera, pose, run.gate, run.ego_size)
                    if d.forward <= 15.0]
            if cars:
                labeled.append((t, path.name, cars))
        if not labeled:
            continue
        count = min(5, len(labeled))
        picks = sorted({round(i * (len(labeled) - 1) / max(1, count - 1)) for i in range(count)}) \
            if count > 1 else [0]
        for index in picks:
            t, name, cars = labeled[index]
            cars = sorted(cars, key=lambda d: d.forward)
            labels = [{"box": [round(v, 1) for v in xywh_to_xyxy(d.box)],
                       "forward": round(d.forward, 2), "right": round(d.right, 2),
                       "confidence": round(d.confidence, 3), "source": "yolox"} for d in cars]
            entries.append({
                "id": f"dec20_silver/{folder.name}/{name}", "suite": "dec20_silver",
                "root": "original", "run": folder.name, "image": name,
                "view": 0, "cam_id": "0", "front": True, "time_s": t,
                "labels": {"vehicle": labels, "cone": [], "barrier": []},
            })
        print(f"dec20 {folder.name}: {len(labeled)} 帧有车，抽取 {len(picks)} 帧")
    return entries


def build_clean(original_runs, local_runs):
    entries = []
    roots = {"original": original_runs, "local": local_runs}
    for root_key, run_name, patterns in CLEAN_RUNS:
        folder = roots[root_key] / run_name
        if not (folder / "opening.json").is_file():
            print(f"clean_street 跳过缺失运行 {root_key}/{run_name}")
            continue
        run = _Run(folder)
        seen, frames = set(), []
        for pattern, cam_id, view, front in patterns:
            for path in sorted(glob.glob(str(folder / pattern))):
                name = Path(path).name
                match = _TIME.search(name)
                if not match or "_marked" in name:
                    continue
                t = round(float(match.group(1)), 4)
                key = (cam_id, t)
                if key in seen:
                    continue
                seen.add(key)
                frames.append((t, Path(path), cam_id, view, front))
        frames.sort(key=lambda item: (item[0], item[3]))
        added = 0
        for t, path, cam_id, view, front in frames:
            pixels = image(path)
            camera, pose, _ = run.view(cam_id, t, pixels.shape)
            cones, barriers = _color_labels(pixels, camera, pose, run.gate)
            entries.append({
                "id": f"clean_street/{run_name}/{path.name}", "suite": "clean_street",
                "root": root_key, "run": run_name, "image": path.name,
                "view": view, "cam_id": cam_id, "front": front, "time_s": t,
                "labels": {"vehicle": [], "cone": cones, "barrier": barriers},
            })
            added += 1
        print(f"clean_street {root_key}/{run_name}: {added} 帧")
    return entries


def main(argv=None):
    _utf8()
    parser = argparse.ArgumentParser(description="构建文本导航视觉评测集 dataset.json")
    parser.add_argument("--original-runs", type=Path, default=DEFAULT_ORIGINAL, help="原工程 runs 目录（只读）")
    parser.add_argument("--local-runs", type=Path, default=ROOT / "runs", help="第二版 runs 目录")
    parser.add_argument("--output", type=Path, default=ROOT / "vision_bench" / "dataset.json")
    args = parser.parse_args(argv)
    original, local = args.original_runs.resolve(), args.local_runs.resolve()

    print("加载旧 YOLOX 检测器用于 dec20_silver 弱标注……")
    detector = VehicleDetector()
    detector.warmup()
    entries = build_clean(original, local)
    entries.extend(build_dec20(original, detector))
    dataset = {
        "version": 1,
        "description": "文本导航多视角视觉评测集：dec20_silver（银色小车/横停车）、clean_street（干净街道误报）、synthetic（合成横障）",
        "roots": {"original": "原工程 runs 目录（--original-runs）", "local": "第二版 runs 目录"},
        "synthetic": {
            "reference_root": "original", "reference_run": "20261224_163400_933532",
            "kinds": list(SYNTHETIC_KINDS), "depths_m": list(SYNTHETIC_DEPTHS),
        },
        "entries": entries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dataset, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    suites = {}
    for entry in entries:
        suites[entry["suite"]] = suites.get(entry["suite"], 0) + 1
    labelled = sum(len(e["labels"]["vehicle"]) for e in entries)
    print(f"已写入 {args.output}：{suites}，车辆框弱标注 {labelled} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
