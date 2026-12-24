"""离线复核第二版改动前后的推理耗时和检测一致性。不会连接平台。"""
import argparse
from contextlib import closing
from itertools import zip_longest
import json

import cv2
import numpy as np

from corpus import ROOT, RUNS, ART, read, dump
from detector import Detector
from evaluate import iou
from evaluate_upgrade import clean_audit, score
from main import replay

BASE = ART/"temporal_baseline"


def compare_runs(before, current):
    """比较同源、同时间、未重复的观测。旧预测只作对照，不能代替标注。"""
    summary = read(current/"summary.json")
    old = read(before/"summary.json")
    if any(summary[k] != old[k] for k in ("source", "frames", "time_s")):
        raise ValueError("两轮回放不是同一段采集")
    a_count = b_count = paired = fresh = warnings = 0
    deltas = []
    times = []
    with (before/"frames.jsonl").open(encoding="utf8") as a, (current/"frames.jsonl").open(encoding="utf8") as b:
        for i, (x,y) in enumerate(zip_longest(a,b)):
            if x is None or y is None:
                raise ValueError("回放长度不一致")
            prev, now = json.loads(x), json.loads(y)
            if any(prev[k] != now[k] for k in ("frame","time_s","fresh_cameras")):
                raise ValueError(f"回放第 {i} 组不同步")
            warnings += int(bool(now["warnings"]))
            if i and len(now["fresh_cameras"]) == 4:
                times.append(now["timing"]["total_ms"])
            for key in now["fresh_cameras"]:
                fresh += 1
                bs = now["detections"][key].copy()
                b_count += len(bs)
                for obj in prev["detections"][key]:
                    a_count += 1
                    match, index = max(((iou(obj, p), j) for j,p in enumerate(bs)
                                        if (obj["label"],obj.get("subtype")) == (p["label"],p.get("subtype"))),
                                       default=(0,None))
                    if match >= .5:
                        paired += 1
                        deltas.append(max(abs(u-v) for u,v in zip(obj["xyxy"],bs.pop(index)["xyxy"])))
    if i+1 != summary["frames"] or len(times) != summary["all_four_new"]["n"]:
        raise ValueError("摘要与实际记录不符")
    if times:
        np.testing.assert_allclose(np.percentile(times,[50,95]),
                                   [summary["all_four_new"][k] for k in ("p50_ms","p95_ms")],atol=.0051)
    return dict(summary=summary, before_cpu=old["all_four_new"], fresh_images=fresh, warnings=warnings,
                old_detections=a_count, current_detections=b_count, matched=paired,
                coordinate_delta_p99_px=round(float(np.percentile(deltas,99)),4) if deltas else None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=["cpu","torch"],default="cpu")
    parser.add_argument("--replay",action="store_true",help="重跑两轮采集，输出到 artifacts 下独立目录")
    args=parser.parse_args()
    cv2.setNumThreads(1)
    out=ART/("temporal_"+args.device)
    inputs=sorted(p for p in BASE.glob("20*") if p.is_dir())
    if not inputs:
        raise FileNotFoundError("缺少改动前的第二版检测记录")
    rows=[]
    for name in ("boxes","blind","new","final"):
        rows.extend(clean_audit(name) if name in ("new","final") else read(ROOT/"audit"/(name+".json")))
    if len({r["image"] for r in rows})!=len(rows):
        raise ValueError("标注集图片名重复")
    with closing(Detector(device=args.device)) as model:
        audit,_=score(rows,model)
    result = dict(audit=audit, runs={})
    for src in inputs:
        name=read(src/"summary.json")["source"]
        current=out/name
        if args.replay:
            replay(RUNS/name,current,device=args.device,every=0)
        elif not (current/"summary.json").exists():
            current=ROOT/"output"/src.name
        if read(current/"summary.json")["device"] != args.device:
            raise ValueError("没有指定设备的回放，请增加 --replay")
        result["runs"][name]=compare_runs(src,current)
    dump(out/"checks.json",result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
