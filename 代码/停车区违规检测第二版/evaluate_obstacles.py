"""评估五类障碍物。训练、选模和跨角度检查按不同的前景视角与背景 SHA 划分。"""
import argparse
from collections import Counter

import cv2
import numpy as np

from corpus import ART,DATA,WEIGHTS,read,image,dump,save_img
from obstacle_data import STORE
from obstacles import ObstacleDetector,TYPES,overlap


def check_partitions():
    inv={r["image"]:r for r in read(DATA/"inventory.json")}
    seen,assets=set(),{}
    for split in ["train","angles","contrast","val","check"]:
        rows=read(STORE/(split+".json"))
        current={r["sha256"] for r in rows}
        files={f for r in rows for f in r["assets"]}
        assert len(current)==len(rows) and not (seen & current)
        for r in rows:
            src=inv[r["source"]]
            assert src["sha256"]==r["sha256"]
            assert src["split"]==("train" if split in ("train","angles","contrast") else "val")
        seen.update(current)
        assets[split]=files
    assert not (assets["train"] | assets["angles"] | assets["contrast"]) & (assets["val"] | assets["check"])
    assert not assets["val"] & assets["check"]


def assess(split):
    check_partitions()
    model=ObstacleDetector()
    rows=read(STORE/(split+".json"))
    truth=Counter()
    matched=Counter()
    extra=Counter()
    panels=[]
    for start in range(0,len(rows),8):
        batch=rows[start:start+8]
        ims={r["stem"]:image(STORE/"images"/split/(r["stem"]+".jpg")) for r in batch}
        detections=model.predict(ims,tiles=True)
        for row in batch:
            key=row["stem"]
            im=ims[key]
            preds=detections[key]
            gt=row["objects"]
            used=set()
            truth.update(o["subtype"] for o in gt)
            for p in preds:
                c=p["subtype"]
                score,j=max(((overlap(g["xyxy"],p["xyxy"]),j) for j,g in enumerate(gt)
                             if j not in used and g["subtype"]==c),default=(0,None))
                if score>=.50:
                    used.add(j)
                    matched[c]+=1
                    color=(60,240,65)
                else:
                    extra[c]+=1
                    color=(255,140,18)
                x,y,r,b=np.rint(p["xyxy"]).astype(int)
                cv2.rectangle(im,(x,y),(r,b),color,1)
                cv2.putText(im,c,(max(0,min(x,270)),max(y-3,14)),0,.38,color,1,cv2.LINE_AA)
            for j,g in enumerate(gt):
                if j not in used:
                    x,y,r,b=g["xyxy"]
                    cv2.rectangle(im,(x,y),(r,b),(30,25,250),2)
            if len(panels)<15 and int(key[-4:])%11==0:
                panels.append(im)
            row["detections"]=preds
    results={}
    for k in TYPES:
        tp,fp,n=matched[k],extra[k],truth[k]
        results[k]=dict(gt=n,matched=tp,unmatched=fp,recall=round(tp/n,4) if n else None,
                        precision=round(tp/(tp+fp),4) if tp+fp else None)
    dump(ART/f"objects_{split}.json",dict(images=len(rows),iou=.50,results=results,
         sha256=read(WEIGHTS/"obstacles.json")["sha256"],details=rows))
    save_img(ART/f"objects_{split}.jpg",np.vstack([np.hstack(panels[i:i+3]) for i in range(0,len(panels)-2,3)]))
    print(results)


if __name__=="__main__":
    cv2.setNumThreads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=("check","val"),default="check")
    assess(p.parse_args().split)
