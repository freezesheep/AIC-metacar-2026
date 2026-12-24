"""文本导航视觉回归评测：在 dataset.json 上跑当前多视角感知的检测阶段，输出指标并按阈值判定。

评测复用实时链路的同一段代码（perception.multiview._infer：模型推理 → 地面投影 →
几何门控 → 建筑遮挡过滤），不模拟多帧投票与规划。用法::

    python -B -m vision_bench.evaluate
    python -B -m vision_bench.evaluate --suite clean_street
    python -B -m vision_bench.evaluate --original-runs ../文本导航与规范停车/runs
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from examples.probe_obstacles import artificial  # noqa: E402
from navigation.vehicle_gate import VehicleGate  # noqa: E402
from perception.multiview import MultiViewDetector, _Frame, _infer  # noqa: E402
from vision_bench.build_dataset import _Run  # noqa: E402
from vision_bench.common import image, iou, match_boxes, xywh_to_xyxy  # noqa: E402

DEFAULT_ORIGINAL = ROOT.parent / "文本导航与规范停车" / "runs"
BLOCKING_IOU = 0.3  # 银色小车/阻挡车（弱标注）命中阈值
VEHICLE_IOU = 0.5   # 一般车辆框匹配阈值
CONE_IOU = 0.3      # 锥桶框匹配阈值
SYNTHETIC_IOU = 0.3


def _utf8():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _predictions(detector, run, entry, folder):
    pixels = image(folder / entry["image"])
    camera, pose, front = run.view(entry["cam_id"], entry["time_s"], pixels.shape)
    frame = _Frame(entry["time_s"], entry["time_s"], pose, camera, pixels, front,
                   run.ego_size if front else None)
    _, visible, _, _, elapsed, _ = _infer(detector, run.gate, frame)
    preds = [{"kind": d.kind, "subtype": d.subtype, "box": xywh_to_xyxy(d.box),
              "confidence": round(d.confidence, 3), "forward": round(d.forward, 2),
              "right": round(d.right, 2)} for d in visible]
    return preds, elapsed


def evaluate_dec20(entries, detector, roots, caches):
    """12/20 碰撞轮：弱标注含碎片框，因此以帧级"任一标注车辆被命中"为主指标。

    框级精确率/召回只作参考（YOLOX 碎片框与漏标会拉低它们）。
    """
    frames = frame_hits = frame_total = veh_tp = veh_gt = veh_extra = 0
    cone_preds = barrier_preds = missing = 0
    misses, extras = [], []
    for entry in entries:
        folder = roots[entry["root"]] / entry["run"]
        if not (folder / entry["image"]).is_file():
            missing += 1
            continue
        run = caches.setdefault((entry["root"], entry["run"]), _Run(folder))
        preds, _ = _predictions(detector, run, entry, folder)
        gt = entry["labels"]["vehicle"]
        pred_v = [p for p in preds if p["kind"] == "parked_car"]
        cone_preds += sum(1 for p in preds if p["kind"] == "cone")
        barrier_preds += sum(1 for p in preds if p["kind"] in ("barrier", "guardrail"))
        frames += 1
        if gt:
            frame_total += 1
            best = max((iou(p["box"], g["box"]) for p in pred_v for g in gt), default=0.0)
            if best >= BLOCKING_IOU:
                frame_hits += 1
            else:
                misses.append({"image": entry["id"], "best_iou": round(best, 3),
                               "gt_boxes": [[round(v) for v in g["box"]] for g in gt],
                               "pred_boxes": [[round(v) for v in p["box"]] for p in pred_v],
                               "pred_confs": [p["confidence"] for p in pred_v]})
        matched, extra, _ = match_boxes([p["box"] for p in pred_v], [g["box"] for g in gt], VEHICLE_IOU)
        veh_tp += len(matched)
        veh_gt += len(gt)
        veh_extra += len(extra)
        for index in extra:
            extras.append({"image": entry["id"], **pred_v[index]})
    return {"frames": frames, "missing": missing, "frame_hits": frame_hits, "frame_total": frame_total,
            "vehicle_tp": veh_tp, "vehicle_gt": veh_gt, "vehicle_extra": veh_extra,
            "cone_preds": cone_preds, "barrier_preds": barrier_preds,
            "frame_misses": misses, "extra_vehicles": extras[:30]}


def evaluate_clean(entries, detector, roots, caches):
    stats = {"frames": 0, "missing": 0, "front_frames": 0, "side_frames": 0,
             "vehicle_preds": 0, "barrier_preds": 0, "cone_preds": 0,
             "cone_hits": 0, "cone_labeled": 0, "cone_extra": 0}
    fps = []
    for entry in entries:
        folder = roots[entry["root"]] / entry["run"]
        if not (folder / entry["image"]).is_file():
            stats["missing"] += 1
            continue
        run = caches.setdefault((entry["root"], entry["run"]), _Run(folder))
        preds, _ = _predictions(detector, run, entry, folder)
        stats["frames"] += 1
        stats["front_frames" if entry["front"] else "side_frames"] += 1
        veh = [p for p in preds if p["kind"] == "parked_car"]
        bars = [p for p in preds if p["kind"] in ("barrier", "guardrail")]
        cones = [p for p in preds if p["kind"] == "cone"]
        stats["vehicle_preds"] += len(veh)
        stats["barrier_preds"] += len(bars)
        stats["cone_preds"] += len(cones)
        for p in veh + bars:
            fps.append({"image": entry["id"], "view": entry["view"], **p})
        labels = entry["labels"]["cone"]
        stats["cone_labeled"] += len(labels)
        matched, extra, _ = match_boxes([p["box"] for p in cones], [g["box"] for g in labels], CONE_IOU)
        stats["cone_hits"] += len(matched)
        stats["cone_extra"] += len(extra)
    stats["fps"] = fps[:40]
    return stats


def evaluate_synthetic(dataset, detector, roots, caches):
    spec = dataset["synthetic"]
    folder = roots[spec["reference_root"]] / spec["reference_run"]
    opening = _read(folder / "opening.json")
    camera = opening["sensor"]["ego_rgb_cams"][0]
    gate = VehicleGate([])
    cases = []
    for kind in spec["kinds"]:
        for depth in spec["depths_m"]:
            canvas, roi = artificial(kind, depth, camera)
            _, visible, _, _, _, _ = _infer(detector, gate, _Frame(0.0, 0.0, (0.0, 0.0, 0.0), camera, canvas, True, (4.8, 2.0)))
            bars = [v for v in visible if v.kind == "barrier"]
            best = max(bars, key=lambda v: iou(xywh_to_xyxy(v.box), roi), default=None)
            hit = best is not None and iou(xywh_to_xyxy(best.box), roi) >= SYNTHETIC_IOU
            cases.append({"kind": kind, "depth_m": depth, "hit": bool(hit),
                          "subtype": best.subtype if hit else "", "confidence": round(best.confidence, 2) if hit else None,
                          "all": [(v.kind, v.subtype, round(v.confidence, 2)) for v in visible]})
    return {"cases": cases}


def check_gates(report, thresholds):
    failures = []
    dec = report["suites"].get("dec20_silver")
    if dec is not None:
        gate = thresholds.get("dec20_silver", {})
        if dec["frame_total"] == 0:
            failures.append("dec20_silver 没有可评测图片（缺少 --original-runs 或历史素材？）")
        recall = dec["frame_hits"] / dec["frame_total"] if dec["frame_total"] else 0.0
        if recall < gate.get("min_frame_recall", 1.0):
            failures.append(f"dec20_silver 车辆帧命中 {dec['frame_hits']}/{dec['frame_total']} 低于要求")
        if dec["barrier_preds"] > gate.get("max_barrier_fp", 0):
            failures.append(f"dec20_silver 路障预测 {dec['barrier_preds']} 超过上限")
    clean = report["suites"].get("clean_street")
    if clean is not None:
        gate = thresholds.get("clean_street", {})
        if clean["frames"] == 0:
            failures.append("clean_street 没有可评测图片（缺少 --original-runs 或 --local-runs？）")
        if clean["vehicle_preds"] > gate.get("max_vehicle_fp", 0):
            failures.append(f"clean_street 车辆误报 {clean['vehicle_preds']} 超过上限 {gate.get('max_vehicle_fp', 0)}")
        if clean["barrier_preds"] > gate.get("max_barrier_fp", 0):
            failures.append(f"clean_street 路障误报 {clean['barrier_preds']} 超过上限 {gate.get('max_barrier_fp', 0)}")
        if clean["cone_hits"] < gate.get("min_cone_hits", 0):
            failures.append(f"clean_street 锥桶命中 {clean['cone_hits']} 低于下限 {gate.get('min_cone_hits', 0)}")
    syn = report["suites"].get("synthetic")
    if syn is not None:
        index = {(c["kind"], c["depth_m"]): c for c in syn["cases"]}
        for kind, depth in thresholds.get("synthetic", {}).get("required_hits", []):
            case = index.get((kind, depth))
            if case is None or not case["hit"]:
                failures.append(f"synthetic 必需命中缺失：{kind} @ {depth} m")
    return failures


def summarize(report, thresholds):
    print("=" * 78)
    dec = report["suites"].get("dec20_silver")
    if dec is not None:
        g = thresholds.get("dec20_silver", {})
        print(f"[dec20_silver] 帧 {dec['frames']}（缺图 {dec['missing']}）  车辆帧命中 {dec['frame_hits']}/{dec['frame_total']} "
              f"(要求 ≥{g.get('min_frame_recall', 1.0):.0%})  参考：车辆框匹配 {dec['vehicle_tp']}/{dec['vehicle_gt']} "
              f"@IoU{VEHICLE_IOU}，额外车辆预测 {dec['vehicle_extra']}  锥桶预测 {dec['cone_preds']}  路障预测 {dec['barrier_preds']}")
        for miss in dec["frame_misses"][:10]:
            print(f"    漏检 {miss['image']}  最大IoU {miss['best_iou']}  GT {miss['gt_boxes']}  预测 {miss['pred_boxes']} 置信 {miss['pred_confs']}")
    clean = report["suites"].get("clean_street")
    if clean is not None:
        g = thresholds.get("clean_street", {})
        print(f"[clean_street] 帧 {clean['frames']}（缺图 {clean['missing']}；前视 {clean['front_frames']} / 侧视 {clean['side_frames']}）  "
              f"车辆误报 {clean['vehicle_preds']}（上限 {g.get('max_vehicle_fp', 0)}）  "
              f"路障误报 {clean['barrier_preds']}（上限 {g.get('max_barrier_fp', 0)}）  "
              f"锥桶预测 {clean['cone_preds']}，与颜色标注匹配 {clean['cone_hits']}/{clean['cone_labeled']}（下限 {g.get('min_cone_hits', 0)}），额外 {clean['cone_extra']}")
        for fp in clean["fps"][:12]:
            print(f"    误报 {fp['image']}  view={fp['view']}  {fp['kind']}/{fp['subtype'] or '-'}  conf={fp['confidence']}  "
                  f"box={[round(v) for v in fp['box']]}  fwd={fp['forward']} right={fp['right']}")
    syn = report["suites"].get("synthetic")
    if syn is not None:
        print("[synthetic] 合成横障（命中显示 子类/置信度，未中显示 -）")
        for kind in sorted({c["kind"] for c in syn["cases"]}, key=lambda k: [c["kind"] for c in syn["cases"]].index(k)):
            cols = []
            for case in [c for c in syn["cases"] if c["kind"] == kind]:
                cols.append(f"{case['depth_m']}m: " + (f"{case['subtype']}/{case['confidence']:.2f}" if case["hit"] else "-"))
            print(f"    {kind:<8} " + "   ".join(cols))
    if report["failures"]:
        print("回归失败：")
        for failure in report["failures"]:
            print(f"  - {failure}")
    else:
        print("回归通过：全部门限满足")
    print("=" * 78)


def main(argv=None):
    _utf8()
    parser = argparse.ArgumentParser(description="文本导航视觉回归评测")
    parser.add_argument("--dataset", type=Path, default=ROOT / "vision_bench" / "dataset.json")
    parser.add_argument("--thresholds", type=Path, default=ROOT / "vision_bench" / "thresholds.json")
    parser.add_argument("--original-runs", type=Path, default=DEFAULT_ORIGINAL)
    parser.add_argument("--local-runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--suite", choices=("all", "dec20_silver", "clean_street", "synthetic"), default="all")
    parser.add_argument("--report", type=Path, default=ROOT / "logs" / "vision_bench" / "report.json")
    parser.add_argument("--seg-model", type=Path, default=None,
                        help="用候选 ONNX 代替 models/parking.onnx（按文件实际 sha256 校验）")
    parser.add_argument("--relax-gates", action="store_true",
                        help="诊断用：停用贴楼体/裁剪上沿/最小尺寸几何门控，测模型自身的域适应程度")
    args = parser.parse_args(argv)
    if args.seg_model is not None:
        import hashlib
        args.seg_model = args.seg_model.resolve()
        config.SEG_MODEL = args.seg_model
        config.SEG_SHA256 = hashlib.sha256(args.seg_model.read_bytes()).hexdigest()
    if args.relax_gates:
        config.VEHICLE_WALL_CLEARANCE_M = 0.0
        config.BARRIER_WALL_CLEARANCE_M = 0.0
        # 负余量使 y1 <= 裁剪上沿 + 余量 永不成立，从而停用"框顶贴裁剪上沿"规则。
        config.VEHICLE_TOP_CROP_MARGIN_PX = -10_000
        config.VEHICLE_MIN_HEIGHT_M = 0.0
        config.VEHICLE_MIN_WIDTH_M = 0.0
        config.BARRIER_MAX_DEPTH_M = 1e9
        config.BARRIER_SIZE_LIMIT_M = {key: (1e9, 1e9) for key in config.BARRIER_SIZE_LIMIT_M}
    dataset = _read(args.dataset)
    thresholds = _read(args.thresholds) if args.thresholds.is_file() else {}
    roots = {"original": args.original_runs.resolve(), "local": args.local_runs.resolve()}
    entries = dataset["entries"]
    detector = MultiViewDetector()
    detector.warmup()
    caches, report = {}, {
        "created": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(args.dataset.name), "suites": {},
        "config": {"seg_model": str(config.SEG_MODEL), "relax_gates": bool(args.relax_gates),
                   "vehicle_wall_clearance_m": config.VEHICLE_WALL_CLEARANCE_M,
                   "barrier_wall_clearance_m": config.BARRIER_WALL_CLEARANCE_M},
        "models": {"seg": config.SEG_MODEL.name, "seg_sha256": config.SEG_SHA256,
                   "obstacle_sha256": config.OBSTACLE_SHA256, "tiny_cone_sha256": config.TINY_CONE_SHA256},
    }
    try:
        if args.suite in ("all", "dec20_silver"):
            report["suites"]["dec20_silver"] = evaluate_dec20(
                [e for e in entries if e["suite"] == "dec20_silver"], detector, roots, caches)
        if args.suite in ("all", "clean_street"):
            report["suites"]["clean_street"] = evaluate_clean(
                [e for e in entries if e["suite"] == "clean_street"], detector, roots, caches)
        if args.suite in ("all", "synthetic"):
            report["suites"]["synthetic"] = evaluate_synthetic(dataset, detector, roots, caches)
    finally:
        detector.close()
    # 只对本次实际评测的套件判定门限。
    applicable = {key: value for key, value in thresholds.items() if key in report["suites"]}
    report["failures"] = check_gates(report, applicable)
    report["thresholds"] = applicable
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    summarize(report, applicable)
    print(f"报告：{args.report}")
    return 1 if report["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
