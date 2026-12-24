"""从带车辆标签的训练帧合成"贴脸被裁切"的近距车辆增广样本。

把已标注车辆按仿射放大 1.5–2.4 倍并平移到画面下半部/左侧，使车辆局部被底边或左缘裁切，
同时把多边形标签一起变换、裁剪到画面范围，写入 images/train_tn 与 labels/train_tn，
并把新路径追加到 <workdir>/train.txt。只读已有训练图像，不涉及评测运行。

用法（第二版目录，CPU 环境）::

    python -B -m vision_training.augment_closeups --workdir D:/AiC-textnav-training --copies 4
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon, box

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEED = 4341


def _read_lines(path):
    return [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _clip_polygon(points, width=640, height=480):
    poly = Polygon(points)
    if not poly.is_valid:
        poly = poly.buffer(0)
    clipped = poly.intersection(box(0, 0, width, height))
    if clipped.is_empty or clipped.area < 12.0:
        return None
    if clipped.geom_type != "Polygon":
        clipped = max(getattr(clipped, "geoms", [clipped]), key=lambda g: g.area)
        if clipped.geom_type != "Polygon":
            return None
    coords = list(clipped.exterior.coords)[:-1]
    if len(coords) < 3:
        return None
    return np.asarray(coords, dtype=float)


def main(argv=None):
    parser = argparse.ArgumentParser(description="合成近距被裁切车辆增广样本")
    parser.add_argument("--workdir", type=Path, default=Path("D:/AiC-textnav-training"))
    parser.add_argument("--copies", type=int, default=4)
    args = parser.parse_args(argv)
    workdir = args.workdir.resolve()
    image_dir, label_dir = workdir / "images/train_tn", workdir / "labels/train_tn"
    rng = random.Random(SEED)
    sources = []
    for label_path in sorted(label_dir.glob("*.txt")):
        lines = _read_lines(label_path)
        if any(int(parts[0]) == 0 for parts in lines):
            image_path = image_dir / (label_path.stem + ".png")
            if image_path.is_file():
                sources.append((image_path, lines))
    print(f"含车辆标签的训练帧 {len(sources)}，每帧生成 {args.copies} 个近距增广")
    created = 0
    for image_path, lines in sources:
        pixels = cv2.imdecode(np.fromfile(str(image_path), np.uint8), cv2.IMREAD_COLOR)
        if pixels is None:
            continue
        h, w = pixels.shape[:2]
        polygons = []
        for parts in lines:
            cls = int(parts[0])
            pts = np.asarray([float(v) for v in parts[1:]], dtype=float).reshape(-1, 2) * [w, h]
            polygons.append((cls, pts))
        vehicle_boxes = [(pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
                         for cls, pts in polygons if cls == 0]
        for copy in range(args.copies):
            x1, y1, x2, y2 = rng.choice(vehicle_boxes)
            scale = rng.uniform(1.5, 2.4)
            # 目标：放大后车辆中心落在画面左/中下方，底边可越过画面下沿形成裁切。
            target_cx = rng.uniform(90.0, 420.0)
            target_bottom = rng.uniform(420.0, 540.0)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            tx, ty = target_cx - scale * cx, target_bottom - scale * y2
            # 仅保留以该车辆所在区域为中心的平移，避免把远处车辆放大后贴到不相关位置。
            matrix = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float64)
            canvas = cv2.warpAffine(pixels, matrix, (w, h), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)
            out_lines = []
            for cls, pts in polygons:
                moved = pts * [scale, scale] + [tx, ty]
                clipped = _clip_polygon(moved, w, h)
                if clipped is None:
                    continue
                norm = clipped / np.array([w, h])
                out_lines.append(f"{cls} " + " ".join(f"{px:.6f} {py:.6f}" for px, py in norm))
            if not any(line.startswith("0 ") for line in out_lines):
                continue
            name = f"close_{image_path.stem}_{copy}"
            cv2.imencode(".png", canvas)[1].tofile(str(image_dir / (name + ".png")))
            (label_dir / (name + ".txt")).write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            created += 1
    # 重建 train.txt：停车区第二版旧域列表 + 当前 images/train_tn 全部图片。
    manifest = json.loads((workdir / "manifest.json").read_text(encoding="utf-8"))
    current = (workdir / "train.txt").read_text(encoding="utf-8").splitlines()
    pv2 = [line for line in current if "train_tn" not in line.replace("\\", "/")]
    tn = sorted(str(p) for p in image_dir.glob("*.png"))
    (workdir / "train.txt").write_text("\n".join(pv2 + tn) + "\n", encoding="utf-8")
    print(f"新增近距增广 {created} 张；train.txt 现有 {len(pv2) + len(tn)} 张（文本导航 {len(tn)}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
