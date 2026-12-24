"""车辆采用 COCO 实例分割伪标注。真实路锥由筛选后的条带候选生成近似轮廓。"""
import hashlib
import random
import cv2
import numpy as np
from corpus import ART, DATA, RUNS, SEED, WEIGHTS, configure, dump, image, read, save_img

# 对 mine.py 接触表逐项目视剔除车漆、车灯、阴影、重复的小框和无法辨别的残片。
REJECT = {0,1,4,11,14,25,27,30,40,42,44,47,53,54,55,56,60,61,62,63,64,65,74,80,82,83,88,
          100,103,115,120,123,124,127,131,137,138,139,140,141,142,144,147,148,149,152,161,
          172,175,206,217,218,231,233,235,261,270}


def select():
    rows = {r["image"]:r for r in read(DATA / "inventory.json") if r["split"] != "test"}
    mined = read(ART / "mined.json")
    candidates = read(ART / "candidates.json")
    expected="ad8d267122ad5c7a0fb11c42cc42260ffd24907a9d60eb1380746ca08e7927ac"
    digest=hashlib.sha256((ART/"candidates.json").read_bytes()).hexdigest()
    if digest!=expected or [(p,b) for p,boxes,_ in mined for b in boxes] != [tuple(item) for item in candidates]:
        raise ValueError("候选发生变动，请根据 mined_*.jpg 重新审核")
    cones = {}
    for idx, (p,b) in enumerate(candidates):
        if idx in REJECT:
            continue
        x,t,r,y=b
        h=min(y-t,round((r-x)*1.72))
        w=max(r-x,round(h*.78))
        cx=(x+r)//2
        poly=[[cx-w//2, y], [cx-w//3, y-h//2], [cx-w//6, y-h],
              [cx+w//6, y-h], [cx+w//3,y-h//2], [cx+w//2,y]]
        cones.setdefault(p,[]).append(np.clip(poly,[0,0],[639,479]).tolist())
    dump(DATA / "cone_reviews.json",cones)
    # 优先取近距离同框、视野边缘截断和银灰车出现的场景。
    chosen = {p for p,r in rows.items() if r.get("selected")}
    rng=random.Random(SEED)
    for split,n,extra in [("train",120,118),("val",30,28)]:
        picks=[p for p in cones if rows[p]["split"]==split]
        chosen.update(rng.sample(picks,min(n,len(picks))))
        near=sorted([(score,p) for p,_,score in mined if rows[p]["split"]==split and score>3500],reverse=True)
        chosen.update(p for _,p in near[:extra//2])
        chosen.update(p for _,p in rng.sample(near,min(len(near),extra//2)))
    return [{**rows[p], "cones":cones.get(p,[])} for p in sorted(chosen)]


def annotate():
    configure()
    import torch
    from ultralytics import YOLO
    from ultralytics import settings
    settings.update({"sync":False, "wandb":False,"comet":False, "mlflow":False,"clearml":False})
    path=WEIGHTS/"yolo11m-seg.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest()!="eb9a06f63e2206c35d68d839b08c362429ebecf933ad54c1ad68b2fd001c17cf":
        raise ValueError("教师模型校验失败")
    model=YOLO(str(path))
    rows=select()
    gpu=torch.cuda.is_available()
    print("images",len(rows),"cuda",gpu, flush=True)
    examples=[]
    for i in range(0,len(rows),8):
        batch=rows[i:i+8]
        images=[image(RUNS/record["image"])[160:].copy() for record in batch]
        results=model.predict(images,device=0 if gpu else "cpu",imgsz=960,half=gpu,verbose=False,
                              classes=[2,5,7],conf=.14,iou=.55,agnostic_nms=True,retina_masks=True)
        for j,(row,result,im) in enumerate(zip(batch,results,images)):
            row["cars"]=[]
            if result.masks is not None:
                for seg,conf in zip(result.masks.xy,result.boxes.conf.cpu().tolist()):
                    if len(seg)<3: continue
                    poly=cv2.approxPolyDP(seg.astype("float32"),.75,True).reshape(-1,2)
                    x,y,w,h=cv2.boundingRect(poly)
                    if (w<11 or h<5 or y>196 or y+h<78 or y>143 or
                        cv2.contourArea(poly)<48 or (w<24 and conf<.24)):
                        continue
                    row["cars"].append(dict(polygon=(np.rint(poly).astype(int)+[0,160]).tolist(),
                                            score=round(conf,4)))
                    cv2.polylines(im,[poly.astype("int32")],True,(0,255,0),1)
            if (i+j)%23==0:
                examples.append(cv2.resize(im[48:288],(336,126)))
        if i%80==0:
            print(i,len(rows),flush=True)
    dump(DATA/"annotated.json",rows)
    save_img(ART/"teacher.jpg",np.vstack([np.hstack(examples[i:i+4]) for i in range(0,len(examples)-3,4)]))
    print("vehicle",sum(len(r["cars"]) for r in rows),"cone",sum(len(r["cones"]) for r in rows),flush=True)


if __name__ == "__main__":
    annotate()
