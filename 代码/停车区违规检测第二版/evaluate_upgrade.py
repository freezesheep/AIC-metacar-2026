"""用完全相同的图像、标注和阈值比较本次改动前后。保留新集上每个未匹配的框。"""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from corpus import ART, DATA, ROOT, WEIGHTS, read, dump, image, save_img
from detector import Detector
from evaluate import compare, metrics
from evaluate_obstacles import check_partitions


def clean_audit(name):
    audit=ROOT/"audit"
    check_partitions()
    inventory={r["sha256"]:r["split"] for r in read(DATA/"inventory.json")}
    for split in ("train","val"):
        assert all(inventory[d]==split for d in read(DATA/f"tiny_{split}.json")["source_sha256"])
    seen={hashlib.sha256((audit/"images"/r["image"]).read_bytes()).hexdigest()
          for f in ("boxes","blind") for r in read(audit/(f+".json"))}
    seen.update(hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/"demo"/"frames").glob("*.png"))
    seen.update(r["image_sha256"] for r in read(ROOT/"surface"/"dataset"/"manifest.json"))
    if name=="final":
        seen.update(hashlib.sha256((audit/"images"/r["image"]).read_bytes()).hexdigest()
                    for r in read(audit/"new.json"))
    data=read(audit/(name+".json"))
    for row in data:
        sha=hashlib.sha256((audit/"images"/row["image"]).read_bytes()).hexdigest()
        if sha in seen or inventory.get(sha)!="test":
            raise ValueError(f"评测图不独立 {row['image']}")
        seen.add(sha)
    return data


def score(rows,engine,preview=None):
    details=[]
    small_gt=small_hits=0
    times=[]
    panels=[]
    for i in range(0,len(rows),4):
        batch=rows[i:i+4]
        ims={r["image"]:image(ROOT/"audit"/"images"/r["image"]) for r in batch}
        t=perf_counter()
        det=engine.predict(ims)
        if i:
            times.append((perf_counter()-t)*1000)
        for row in batch:
            key=row["image"]
            regular=[o for o in row["objects"] if not o.get("tiny")]
            tiny=[o for o in row["objects"] if o.get("tiny")]
            detail=compare(regular,det[key])
            # 较大路锥先匹配。未分配预测再检查额外的小路锥，保证不双计。
            extra=compare(tiny,detail["false_positives"]+detail["ignored"])
            # 确认匹配了额外 6–9 px 目标的框，不再算入常规未匹配框。
            detail["false_positives"]=extra["false_positives"]
            detail["ignored"]=extra["ignored"]
            small_gt+=len(tiny)
            small_hits+=len(extra["matches"])
            details.append(dict(image=key,objects=regular,**detail,tiny=tiny,tiny_matches=extra["matches"]))
            if preview:
                im=ims[key].copy()
                for objs,color in ((detail["false_positives"],(255,150,30)),
                                   ([m["prediction"] for m in detail["matches"]],(60,235,83)),
                                   (detail["missed"],(15,16,255)),
                                   ([m["prediction"] for m in extra["matches"]],(40,234,245))):
                    for o in objs:
                        x,y,r,b=np.rint(o["xyxy"]).astype(int)
                        cv2.rectangle(im,(x,y),(r-1,b-1),color,2)
                cv2.putText(im,Path(key).stem,(5,210),0,.7,(35,35,35),2)
                panels.append(cv2.resize(im[180:420],(432,162)))
    if preview:
        for offset in range(0,len(panels),12):
            canvas=np.full((4*162,3*432,3),24,np.uint8)
            for i,p in enumerate(panels[offset:offset+12]):
                u,v=(i%3)*432,(i//3)*162
                canvas[v:v+162,u:u+432]=p
            save_img(ART/f"{preview}_{1+offset//12}.jpg",canvas)
    scores=metrics(details)
    scores["extra_tiny_cone"]=dict(gt=small_gt,matched=small_hits,
                                   recall=round(small_hits/small_gt,4) if small_gt else None)
    return dict(images=len(rows),results=scores,detector_median_ms=round(float(np.median(times)),2)),details


def main():
    cv2.setNumThreads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument("--final",action="store_true",help="使用保留的最终复核组")
    name="final" if parser.parse_args().final else "new"
    baseline=read(ART/"baseline_v2"/"model.json")
    assert baseline["sha256"]==read(WEIGHTS/"model.json")["sha256"]
    data=clean_audit(name)
    old=Detector(specialist=False,deduplicate=False)
    new=Detector()
    a,arows=score(data,old)
    b,brows=score(data,new,name)
    dump(ART/f"{name}_comparison.json",dict(iou=.50,original=a,updated=b,
         segmentation=baseline["sha256"],specialist=read(WEIGHTS/"obstacles.json")["sha256"],
         tiny=read(WEIGHTS/"tiny_cones.json")["sha256"]))
    dump(ART/f"{name}_details.json",dict(original=arows,updated=brows))
    print("原模型",a,flush=True)
    print("改进后",b,flush=True)


if __name__=="__main__":
    main()
