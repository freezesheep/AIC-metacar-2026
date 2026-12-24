"""使用独立的逐图框标注检查部署模型。精度按类别、IoU 0.5、置信度降序一对一匹配。"""
from pathlib import Path
import argparse
import hashlib

import cv2
import numpy as np

from corpus import ROOT, ART, DATA, NAMES, WEIGHTS, dump, read, image, save_img
from detector import Detector, CONFIDENCE
from obstacles import SCORES

MIN_WIDTH = dict(vehicle=20, cone=10, barrier=10)


def width(o):
    return o["xyxy"][2]-o["xyxy"][0]


def iou(a,b):
    l,t,r,d = a["xyxy"]
    x,y,u,v = b["xyxy"]
    inter = max(0,min(r,u)-max(l,x))*max(0,min(d,v)-max(t,y))
    return inter/((r-l)*(d-t)+(u-x)*(v-y)-inter+1e-10)


def compare(objects, predictions):
    used=set()
    extra=[]
    ignored=[]
    matches=[]
    for p in sorted(predictions,key=lambda o:-o["confidence"]):
        score,j=max(((iou(p,g),k) for k,g in enumerate(objects)
                     if g["label"]==p["label"] and k not in used),default=(0,None))
        # 接近宽度下限的预测先尝试匹配真值；未命中且落在标注范围外的不算误报。
        if score>=.5:
            used.add(j)
            matches.append(dict(index=j,iou=round(score,3),prediction=p))
        elif width(p)>=MIN_WIDTH[p["label"]]:
            extra.append(p)
        else:
            ignored.append(p)
    return dict(matches=matches,false_positives=extra,ignored=ignored,
                missed=[o for i,o in enumerate(objects) if i not in used])


def metrics(rows):
    summary={}
    groups={c:(lambda o,c=c:o["label"]==c) for c in NAMES}
    groups.update(vehicle_40px=lambda o:o["label"]=="vehicle" and width(o)>=40,
                  silver=lambda o:o.get("silver",False),
                  silver_40px=lambda o:o.get("silver",False) and width(o)>=40)
    for name,accept in groups.items():
        tp=sum(accept(row["objects"][m["index"]]) for row in rows for m in row["matches"])
        fn=sum(accept(o) for row in rows for o in row["missed"])
        score=dict(gt=tp+fn,matched=tp,missed=fn,recall=round(tp/(tp+fn),4) if tp+fn else None)
        if name in NAMES:
            fp=sum(accept(o) for row in rows for o in row["false_positives"])
            score.update(false_positives=fp,precision=round(tp/(tp+fp),4) if tp+fp else None)
        summary[name]=score
    return summary


def run(rows,detector,load):
    for j in range(0,len(rows),4):
        group=rows[j:j+4]
        predictions=detector.predict({r["image"]:load(r) for r in group})
        for r in group:
            r.update(compare(r["objects"],predictions[r["image"]]))
    return metrics(rows)


def assess(blind=False):
    audit=ROOT/"audit"
    prefix="blind" if blind else "audit"
    rows=read(audit/("blind.json" if blind else "boxes.json"))
    inventory={r["sha256"]:r for r in read(DATA/"inventory.json")}
    used={r["sha256"] for r in read(DATA/"manifest.json")}
    if (DATA/"augmentation.json").exists():
        by_path={r["image"]:r["sha256"] for r in inventory.values()}
        for r in read(DATA/"augmentation.json"):
            used.add(r["sha256"])
            used.update(by_path[p] for p in r["foreground"])
    if blind:
        used.update(hashlib.sha256((audit/"images"/r["image"]).read_bytes()).hexdigest()
                    for r in read(audit/"boxes.json"))
        used.update(hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/"demo"/"frames").glob("*.png"))
    def load(r):
        p=audit/"images"/r["image"]
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        meta=inventory[digest]
        if meta["split"]!="test" or meta["image"].split("/")[0]!=r["image"].split("/")[0] or digest in used:
            raise ValueError("测试集发生变化或与训练、验证重叠")
        used.add(digest)
        return image(p)
    detector=Detector()
    scored=run(rows,detector,load)
    summary=dict(images=len(rows),iou=.50,confidence=CONFIDENCE,min_width=MIN_WIDTH,zoom=detector.zoom,
                 input_hw=[detector.height,detector.width],sha256=read(WEIGHTS/"model.json")["sha256"],
                 obstacle_thresholds=SCORES,obstacle_sha256=read(WEIGHTS/"obstacles.json")["sha256"],
                 results=scored)
    dump(ART/f"{prefix}_summary.json",summary)
    dump(ART/f"{prefix}_details.json",rows)
    print(scored)
    panels=[]
    for row in rows:
        im=image(audit/"images"/row["image"])
        for group,ink in (([m["prediction"] for m in row["matches"]],(40,240,100)),
                          (row["missed"],(10,40,255)),(row["false_positives"],(240,135,30))):
            for obj in group:
                x,y,r,b=np.rint(obj["xyxy"]).astype(int)
                cv2.rectangle(im,(x,y),(r-1,b-1),ink,2)
        cv2.putText(im,Path(row["image"]).stem,(8,199),0,.6,(25,25,25),2)
        panels.append(cv2.resize(im[162:],(440,219),interpolation=cv2.INTER_AREA))
    for i in range(0,len(panels),12):
        grid=np.zeros((219*4,440*3,3),np.uint8)
        for j,im in enumerate(panels[i:i+12]):
            u,v=(j%3)*440,(j//3)*219
            grid[v:v+219,u:u+440]=im
        save_img(ART/f"{prefix}_{i//12+1}.jpg",grid)


def validation(synthetic=False):
    # 仅在独立的验证轮确定部署尺寸。该轮车辆标注为教师伪标签。
    rows=[]
    for m in read(DATA/"manifest.json"):
        if m["split"]!="val" or bool(m["sprites"]) != synthetic:
            continue
        name=m["stem"]
        objs=[]
        for line in (DATA/"labels"/"val"/(name+".txt")).read_text().splitlines():
            c,*v=map(float,line.split())
            p=np.asarray(v).reshape(-1,2)*[640,320]+[0,160]
            obj={"label":NAMES[int(c)],"xyxy":p.min(0).tolist()+p.max(0).tolist()}
            if width(obj)>=MIN_WIDTH[obj["label"]]:
                objs.append(obj)
        rows.append(dict(image=name,objects=objs))
    def load(r):
        return cv2.copyMakeBorder(image(DATA/"images"/"val"/(r["image"]+".png")),160,0,0,0,cv2.BORDER_CONSTANT)
    if synthetic:
        result=run(rows,Detector(),load)
        dump(ART/"synthetic_summary.json",dict(images=len(rows),results=result))
        print(result)
        return
    choices={}
    for size in (448,512,640,"512_zoom"):
        side=512 if size=="512_zoom" else size
        detector=Detector(size=(side//2,side),zoom=size=="512_zoom")
        choices[size]=run(rows,detector,load)
        print(size,choices[size]["vehicle"],choices[size]["cone"],flush=True)
    dump(ART/"val_resolution.json",choices)


if __name__=="__main__":
    cv2.setNumThreads(1)
    p=argparse.ArgumentParser()
    p.add_argument("--val",action="store_true")
    p.add_argument("--synthetic",action="store_true")
    p.add_argument("--blind",action="store_true")
    args=p.parse_args()
    if args.val or args.synthetic:
        validation(args.synthetic)
    else:
        assess(args.blind)
