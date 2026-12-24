"""直接运行即可回放打包的 23 组四路测试画面。不会启动比赛或开车。"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from corpus import ROOT, RUNS, dump, image, read, save_img
from pipeline import Perception
from viewer import write_viewer

SOURCE = ROOT / "demo"  # 可改成另一个含 samples 和 frames 的采集目录
THREADS = 4
DEVICE = "auto"
SAVE_EVERY = 1


def replay(folder, out, *, start=0, stop=None, every=SAVE_EVERY, device=DEVICE, threads=THREADS,
           plan=False, goal=None, park_from=None):
    files=[f for f in sorted((folder/"samples").glob("*.json")) if f.stem.isdigit()
           and int(f.stem)>=start and (stop is None or int(f.stem)<stop)]
    if not files:
        raise ValueError(f"没有匹配的样本 {folder}")
    if every<0 or threads<1:
        raise ValueError("every 应不小于 0，threads 应大于 0")
    cv2.setNumThreads(1)
    start_init=perf_counter()
    engine=Perception(threads=threads,device=device)
    init_s=perf_counter()-start_init
    out.mkdir(parents=True,exist_ok=True)
    times=[]
    fresh=[]
    moving=0
    duplicate=0
    warnings=0
    entries=[]
    with ExitStack() as stack:
        stack.callback(engine.close)
        log=stack.enter_context((out/"frames.jsonl").open("w",encoding="utf-8"))
        if plan:
            from planning.replay import PlanLog
            plans=PlanLog(out,goal,park_from)
            stack.callback(plans.close)
        for i,f in enumerate(files):
            sample=read(f)
            frames={}
            for r in sample["images"]:
                p=(folder/r["file"]).resolve()
                if not p.is_relative_to(folder.resolve()):
                    raise ValueError(f"非法图像相对路径 {p}")
                if p.is_file():
                    frames[str(r["id"])]=image(p)
            result=engine.process(sample,frames)
            result["frame"]=int(f.stem)
            log.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+"\n")
            if i:
                times.append(result["timing"]["total_ms"])
                if len(result["fresh_cameras"])==4:
                    fresh.append(times[-1])
            else:
                first_ms=result["timing"]["total_ms"]
            moving+=int(any(t["motion"]=="moving" for t in result["tracks"]))
            duplicate+=int(not result["fresh_cameras"])
            warnings+=int(bool(result["warnings"]))
            if plan:
                plans.record(sample,result,engine.fusion.grid,bool(every and i%every==0))
            if every and i%every==0:
                save_img(out/"preview"/(f.stem+".jpg"),engine.render(frames,result))
                save_img(out/"grid"/(f.stem+".png"),engine.fusion.grid)
                entries.append(dict(file=f.stem,time=result["time_s"],tracks=result["tracks"],
                                    fresh=len(result["fresh_cameras"]),ms=result["timing"]["total_ms"],
                                    device=engine.detector.device))
    def latency(values):
        return {"n":len(values),"p50_ms":round(float(np.median(values)),2),
                "p95_ms":round(float(np.percentile(values,95)),2)} if values else {"n":0}
    summary=dict(source=folder.name,frames=len(files),time_s=result["time_s"],device=engine.detector.device,threads=threads,
                 init_s=round(init_s,3),first_ms=first_ms,
                 all_duplicate_groups=duplicate,groups_with_moving_tracks=moving,warning_groups=warnings,
                 after_first=latency(times),all_four_new=latency(fresh))
    dump(out/"summary.json",summary)
    write_viewer(out,entries)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print("回放输出",out)
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=SOURCE,help="采集目录绝对路径，或旧 runs 下的轮次目录名")
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--stop",type=int,help="结束帧号，不包含")
    p.add_argument("--every",type=int,default=SAVE_EVERY,help="每隔几组保存预览及栅格，0 只写 JSON")
    p.add_argument("--threads",type=int,default=THREADS)
    p.add_argument("--device",choices=["auto","cpu","torch","cuda"],default=DEVICE)
    p.add_argument("--perception-only",action="store_true",help="只运行感知")
    p.add_argument("--goal",type=float,nargs=2,metavar=("X","Y"),help="局部引导点的世界坐标，米")
    p.add_argument("--park-from",type=int,help="自指定帧开始请求就近停靠，仍需逐帧评估")
    args=p.parse_args()
    src=args.run if args.run.is_dir() else RUNS/args.run
    suffix="" if (args.start,args.stop,args.every)==(0,None,1) else f"_{args.start}_{args.stop or 'end'}_step{args.every}"
    if args.goal is not None:
        suffix+=f"_goal_{args.goal[0]}_{args.goal[1]}"
    if args.park_from is not None:
        suffix+=f"_park_{args.park_from}"
    replay(src.resolve(),ROOT/"output"/(src.resolve().name+suffix),start=args.start,stop=args.stop,
           every=args.every,device=args.device,threads=args.threads,plan=not args.perception_only,
           goal=args.goal,park_from=args.park_from)
