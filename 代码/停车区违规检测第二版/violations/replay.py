"""读取两次原始四目实录。按记录时序推理，无平台调用，旧驾驶轨迹并未执行本次命令。"""
import argparse
from functools import partial
import json
from time import perf_counter

import cv2

from corpus import ART, RUNS, SPLITS, read, dump, image
from patrol import Patrol
from patrol.replay import _photos, _violations, _records
from .mission import Mission


def run(folder, device, cached=False):
    data=read(RUNS/folder/"static.json")
    regions=data["vla_extension"]["regions"]
    # 全部历史相机帧按顺序复算。同步 OCR 便于核对，每帧耗时不等于实时异步耗时。
    engine=Patrol(regions,device=device,mission_factory=partial(Mission,synchronous=True))
    target=ART/"violations"
    if cached:
        target=target/"cached"
    target.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    rows=[]
    try:
        step=dict(zip(SPLITS["test"],(2,25)))[folder]
        records=_records(folder,step) if cached else _photos(folder)
        for sample,meta,data,_ in records:
            if cached:
                photos={str(d["id"]):image(RUNS/folder/d["file"]) for d in sample["images"]
                        if str(d["id"]) in meta["fresh_cameras"]}
                out=engine.drive(sample,meta,data,frames=photos)
            else:
                out=engine.step(sample,data)
            route=out["route"]
            state=out["inspection"]
            rows.append(dict(frame=meta["frame"],t=round(meta["time_s"],3),
                             coverage=round(route["coverage"],3),status=out["plan"]["status"],
                             revision=route["revision"],task=route["reason"],target=route.get("review_mark"),
                             pending=state["pending"],cars=len(state["cars"]),
                             direct=[c["report_id"] for c in state["cars"] if c["report_id"]],
                             preview=out["report"]["ids"],safe_to_send=state["safe_to_send"],
                             faults=list(_violations(out,sample["main_vehicle"]))))
            if len(rows)%150==0:
                print(folder,len(rows),rows[-1]["direct"],flush=True)
        mission=engine.mission
        # 被中止的场景也导出最后的离线候选。不会把预览记为已提交。
        mission._finish()
        summary=mission.snapshot()
        summary.update(source=folder,device=device,mode="open_loop",cached_detection=cached,submitted=False,
                       frames=len(rows),seconds=round(perf_counter()-start,2),
                       control_faults=sum(bool(r["faults"]) for r in rows),
                       safe_to_send_frames=sum(r["safe_to_send"] for r in rows),
                       blocked_frames=sum(r["status"]=="blocked" for r in rows),
                       coverage=rows[-1]["coverage"])
        dump(target/(folder+".json"),summary)
        with (target/(folder+".jsonl")).open("w",encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=stream)
        print(folder,summary["frames"],summary["preview"]["ids"],summary["control_faults"],
              [(c["mark"],c["center"],c["reason"],c["report_id"]) for c in summary["cars"]],flush=True)
        if summary["control_faults"]:
            raise AssertionError("发现异常控制")
    finally:
        engine.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--cached",action="store_true",help="复用已保存的目标跟踪与地面，编号仍从原图识别")
    parser.add_argument("--run",choices=SPLITS["test"])
    args=parser.parse_args()
    cv2.setNumThreads(1)
    for folder in [args.run] if args.run else SPLITS["test"]:
        run(folder,args.device,args.cached)
