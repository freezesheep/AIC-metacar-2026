"""从第二版目录执行 python -B -m surface.train 训练；追加 --test 评估保留集。"""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from time import perf_counter

import cv2
import numpy as np

from . import SurfaceModel, features, _BINS
from .dataset import HERE, IGNORE, build, load_dataset, load_example


def fit(samples):
    """拟合分层颜色纹理直方图，在邻近特征格做核平滑，低支持和高歧义格拒判。"""
    counts = np.zeros((4, int(np.prod(_BINS))), np.float32)
    observed = np.zeros((2, 4), dtype=np.int64)
    for ex in samples:
        if ex["split"] != "train":
            continue
        image, labels = load_example(ex)
        idx = features(image)
        valid = labels != IGNORE
        y = labels[valid]
        observed[int(ex["synthetic"])] += np.bincount(y, minlength=4)
        np.add.at(counts, (y, idx[valid]), .12 if ex["synthetic"] else 1.)
    if np.any(observed[0] == 0):
        raise ValueError("实采数据中缺少标签")
    # 空间按 tone / span / R / G / B 排列，按轴平滑，边缘不做环绕。
    density = counts.reshape((4, *_BINS))
    for axis, alpha in enumerate([.045, .045, .075, .075, .075], 1):
        src = np.moveaxis(density, axis, 0)
        smooth = (1 - 2 * alpha) * src
        smooth[1:] += alpha * src[:-1]
        smooth[:-1] += alpha * src[1:]
        density = np.moveaxis(smooth, 0, axis)

    support = density.sum(axis=0)
    # 误把车身放入地面比遗漏少量地面代价高。车身类和稀有白线增权。
    scores = density * np.asarray([4., 1., 1.5, 4.], np.float32)[:, None, None, None, None, None]
    labels = np.argmax(scores, axis=0).astype(np.uint8)
    reject = (support < .65) | (scores.max(axis=0) < .72 * scores.sum(axis=0))
    labels[reject] = 0
    path = HERE / "surface.npz"
    np.savez_compressed(path, labels=labels, version=1)
    return {"real_pixels": observed[0].tolist(), "synthetic_pixels": observed[1].tolist(),
            "model_sha256": sha256(path.read_bytes()).hexdigest(), "model_bytes": path.stat().st_size}


def evaluate(model, samples, split):
    if split not in ("val", "test"):
        raise ValueError(split)
    cm = np.zeros((4, 4), np.int64)
    per_frame = {}
    durations = []
    for ex in samples:
        if ex["split"] != split:
            continue
        image, y = load_example(ex)
        camera_id = int(ex["image"][-6:-4])
        mask = model.predict(image, camera_id)
        valid = y != IGNORE
        frame = np.bincount(y[valid] * 4 + mask[valid], minlength=16).reshape(4, 4)
        cm += frame
        per_frame[ex["image"]] = frame.tolist()
        for _ in range(4):
            start = perf_counter()
            model.predict(image, camera_id)
            durations.append((perf_counter() - start) * 1000)
    correct = cm.diagonal()
    return {"frames": len(per_frame), "annotated_pixels": int(cm.sum()), "confusion_truth_by_prediction": cm.tolist(),
            "precision": (correct / np.maximum(cm.sum(0), 1)).round(5).tolist(),
            "recall": (correct / np.maximum(cm.sum(1), 1)).round(5).tolist(),
            "iou": (correct / np.maximum(cm.sum(0) + cm.sum(1) - correct, 1)).round(5).tolist(),
            "predict_ms_p50_p95": np.percentile(durations, [50, 95]).round(3).tolist(),
            "frame_confusions": per_frame}


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="训练定稿后只读权重，评估测试集")
    mode.add_argument("--rebuild", action="store_true", help="从原记录、标注与训练素材重新生成数据集并训练")
    args = parser.parse_args()
    if args.rebuild:
        build()
    samples = load_dataset()
    if args.test:
        report = {"model_sha256": sha256((HERE / "surface.npz").read_bytes()).hexdigest()}
        split = "test"
    else:
        report = fit(samples)
        report["samples"] = dict(Counter("synthetic" if ex["synthetic"] else ex["split"] for ex in samples))
        split = "val"

    report.update({"opencv": cv2.__version__, "numpy": np.__version__, "split": split})
    report.update(evaluate(SurfaceModel(), samples, split))
    (HERE / f"{split}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report.pop("frame_confusions")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
