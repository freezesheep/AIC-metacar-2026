"""同一输入比较运动预测。执行 python -B -m fusion.evaluate_motion。"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from artifacts.temporal_baseline.fusion.tracking import Tracker as OldTracker
from . import Fusion
from .forecast import HORIZONS
from .geometry import Camera, Observation, rotation
from .tracking import Tracker, combine

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent/"artifacts"/"temporal_baseline"
RUNS = HERE.parent.parent/"停车区违规检测"/"runs"
SCENES = ("straight","turn","braking","accelerating","reverse","intermittent","outlier","stationary","restart")


def reference(name, t):
    """合成场景世界位置真值。倒车表示速度方向反转，不推测车身朝向或挡位。"""
    if name=="stationary":
        return np.zeros(2)
    if name=="turn":
        angle=.50*t
        return 5.4*np.array((math.sin(angle),1.-math.cos(angle)))
    if name=="braking":
        # 1.7 秒后从 4 m/s 匀减速到零，之后保持。
        dt = max(0.,min(4.,t-1.7))
        x = 4.*min(1.7,t)+4.*dt-.5*dt**2
    elif name=="accelerating":
        dt=max(0.,min(4.,t-1.5))
        x = .35*t+.46*dt**2+3.68*max(0.,t-5.5)
    elif name=="reverse":
        dt=max(0.,min(3.,t-2.))
        x = 1.8*min(t,2.)+1.8*dt-.60*dt**2-1.8*max(0.,t-5.)
    elif name=="restart":
        dt=max(0.,min(1.8,t-2.8))
        x=.65*dt**2+2.34*max(0.,t-4.6)
    else:
        x = 2.65*t
    return np.array([x,0.])


class Errors:
    def __init__(self):
        self.errors=defaultdict(list)

    def add(self,dt,truth,before,after):
        def at(item):
            return next(v["xy_m"] for v in item["predictions"] if v["dt_s"]==dt)
        self.errors[dt].append([math.dist(at(item),truth) for item in [before,after]])

    def summary(self):
        def describe(data):
            a=np.asarray(data,dtype=float)
            return dict(n=len(data),baseline_m=round(float(a[:,0].mean()),4),
                        updated_m=round(float(a[:,1].mean()),4)) if data else dict(n=0)
        return dict(ade=describe([e for val in self.errors.values() for e in val]),
                    **{str(dt):describe(self.errors[dt]) for dt in HORIZONS})


def synthetic(trials):
    report={}
    all_errors=Errors()
    for num,scene in enumerate(SCENES):
        errors=Errors()
        counts=Counter()
        for seed in range(trials):
            rng=np.random.default_rng(1137 + 1000*num+seed)
            base,updated=OldTracker(),Tracker()
            angle=rng.uniform(-math.pi,math.pi)
            c,s=math.cos(angle),math.sin(angle)
            # 旋转、镜像和平移轨迹，随机改变速度尺度、时间间隔与传感噪声。
            axis=np.array([[c,-s],[s,c]]) @ np.diag([1.,rng.choice([-1.,1.])])
            shift=rng.uniform(-15.,15.,size=2)
            scale=rng.uniform(.83,1.17)
            noise=rng.uniform(.06,.18)
            def truth(t):
                return shift+scale*axis @ reference(scene,t)
            t=0.
            while t<8.:
                partial=(scene=="intermittent" and 5.7<t<6.3)
                absent=(scene=="intermittent" and (1.9<t<2.45 or 4.7<t<5.25))
                pos=truth(t)+rng.normal(0.,noise if not partial else .60,size=2)
                if scene=="outlier" and abs(t-4.1)<.13:
                    pos+=axis @ [1.25,-.95]
                def step(tracker):
                    obs=Observation(pos.copy(),"vehicle",.89,noise*1.25 if not partial else 1.35,
                                    {"0" if t<4. else "1"},partial)
                    result=tracker.update([] if absent else [obs],t)
                    return next((o for o in result if o["id"]==1),None)
                a,b=step(base),step(updated)
                if t>=1.:
                    counts["evaluated"]+=1
                    if a is None or b is None:
                        counts["unpaired"]+=1
                    else:
                        for dt in HORIZONS:
                            for output in (errors,all_errors):
                                output.add(dt,truth(t+dt),a,b)
                        counts["baseline_moving"]+=int(a["motion"]=="moving")
                        counts["updated_moving"]+=int(b["motion"]=="moving")
                t+=rng.uniform(.16,.27)
        report[scene]={**errors.summary(),**counts}
    return dict(trials_per_scene=trials,overall=all_errors.summary(),scenes=report)


def measurements(sample,row):
    """独立取自框底测量，避免将滤波器外推的自身输出当未来参考。"""
    pose=sample["pose_gnss"]
    ego=np.array([pose["pos_x"],pose["pos_y"]])
    images={str(r["id"]):r for r in sample["images"]}
    valid=[]
    for cfg in sample["sensor"]["ego_rgb_cams"]:
        key=str(cfg["id"])
        if key not in row["fresh_cameras"]:
            continue
        camera=Camera(cfg,ego,rotation(pose),images[key])
        for box in row["detections"][key]:
            if box["label"]!="vehicle":
                continue
            o=camera.project_box(box)
            if o is not None and not o.partial and o.sigma<1.25 and o.confidence>=.5:
                valid.append(o)
    return combine(valid)


def nearest(tracks,xy):
    choices=sorted((math.dist(o["xy_m"],xy),o["id"],o) for o in tracks
                   if o["label"]=="vehicle" and o["confirmed"] and not o["partial"]
                   and o["missed_s"]==0.)
    if not choices or choices[0][0]>.85 or (len(choices)>1 and choices[1][0]<1.70):
        return None
    return choices[0][2]


def replay(file):
    """旧检测固定。用旧轨迹 ID 连接相邻观测，目标为未来下一次可见完整框的实际投影。"""
    directory=RUNS/file.parent.name.split("_0_end_")[0]
    fusion=Fusion()
    tracks=defaultdict(list)
    modes=Counter()
    hashes={}
    count=0
    for line in file.read_text(encoding="utf-8").splitlines():
        row=json.loads(line)
        sample=json.loads((directory/"samples"/f"{row['frame']:05}.json").read_text(encoding="utf-8"))
        # 使用当时实际的逐镜头更新记录重放。相机压缩文件的哈希不一定等于解码像素摘要。
        for image in sample["images"]:
            key=str(image["id"])
            if key in row["fresh_cameras"]:
                hashes[key] = str(row["frame"])
            image["sha256"] = hashes[key]
        out=fusion.update(sample,row["detections"])
        if out["warnings"]:
            raise RuntimeError(out["warnings"])
        for item in out["tracks"]:
            if item["label"]=="vehicle":
                modes[item["prediction_model"]]+=1
        for hit in measurements(sample,row):
            old=nearest(row["tracks"],hit.xy)
            new=nearest(out["tracks"],hit.xy)
            if old is None:
                continue
            tracks[old["id"]].append((row["time_s"],hit.xy,old,new))
        count+=1
    errors=Errors()
    dynamic=Errors()
    stationary=Errors()
    skipped=0
    for group in tracks.values():
        for i,(now,xy,old,new) in enumerate(group):
            for dt in HORIZONS:
                # 仅在预测时刻前后有相距不超过 0.68 s 的两次独立原始观测时进行插值。
                pair=next(((left,right) for left,right in zip(group[i:],group[i+1:])
                         if left[0]<=now+dt<=right[0] and 1e-4<right[0]-left[0]<=.68),None)
                if pair is None or pair[1][0]-pair[0][0]<=1e-4:
                    continue
                if new is None:
                    skipped+=1
                    continue
                (a,first,*_),(b,last,*_)=pair
                target=first+(last-first)*((now+dt-a)/(b-a))
                errors.add(dt,target,old,new)
                if math.dist(target,xy)>1.2*dt:
                    dynamic.add(dt,target,old,new)
                elif math.dist(target,xy)<.3*dt:
                    stationary.add(dt,target,old,new)
    return dict(groups=count,unpaired=skipped,all=errors.summary(),displacing=dynamic.summary(),
                little_displacement=stationary.summary(),motion_modes=modes)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--trials",type=int,default=12)
    args=parser.parse_args()
    result=dict(synthetic=synthetic(args.trials),
                real_projection_proxy={p.parent.name:replay(p) for p in sorted(BASELINE.glob("20*/frames.jsonl"))})
    for key,metrics in result["synthetic"]["scenes"].items():
        print(key,metrics["ade"],"t2",metrics["2.0"],"unpaired",metrics.get("unpaired",0))
    print("overall",result["synthetic"]["overall"])
    for name,metrics in result["real_projection_proxy"].items():
        print(name,metrics["all"],metrics["displacing"],metrics["little_displacement"]["ade"],metrics["motion_modes"],metrics["unpaired"])
    (HERE/"motion_metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
