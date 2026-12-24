"""第二阶段。只从训练区的实采前景重采样困难姿态，在空背景中改变距离和相对位置。"""
import random

import cv2
import numpy as np

from corpus import ART, DATA, RUNS, SEED, dump, image, read, save_img
from build_dataset import CUT, contour


def foregrounds(rows):
    groups={"front":[],"side":[],"cone":[]}
    backgrounds=[]
    for row in rows:
        if row["split"]!="train":
            continue
        if not row["cars"] and not row["cones"]:
            backgrounds.append(row)
            continue
        im=image(RUNS/row["image"])
        for category,polygons in enumerate(([o["polygon"] for o in row["cars"] if o["score"]>.52],row["cones"])):
            for coords in polygons:
                poly=np.asarray(coords,np.int32)
                x,y,w,h=cv2.boundingRect(poly)
                if x<=1 or x+w>=639 or y+h>=478 or h<(12 if category else 15) or w<10:
                    continue
                part=im[y:y+h,x:x+w].copy()
                mask=np.zeros((h,w),np.uint8)
                cv2.fillPoly(mask,[poly-[x,y]],255)
                if category==0:
                    hsv=cv2.cvtColor(part,cv2.COLOR_BGR2HSV)
                    red=((hsv[:,:,0]<8)|(hsv[:,:,0]>142))&(hsv[:,:,1]>95)
                    if red[mask>0].mean()>.08 or not .87<w/h<3.8:
                        continue
                    tag="front" if w/h<=2 else "side"
                else:
                    tag="cone"
                groups[tag].append((row["image"],part,mask))
    return groups,backgrounds


def extend():
    rng=random.Random(SEED+1)
    cv2.setNumThreads(1)
    groups,bg=foregrounds(read(DATA/"annotated.json"))
    print({k:len(v) for k,v in groups.items()},flush=True)
    index={row["image"]:row for row in read(DATA/"inventory.json")}
    previews=[]
    rows=[]
    # 仅使用能看到车身轮廓或反光带的训练实例。左右边界截断和遮挡单独覆盖。
    for i in range(240):
        base=rng.choice(bg)
        im=image(RUNS/base["image"])
        parts=[]
        picked=[]
        plan=rng.choice([("front","cone"),("front","side","cone"),("front","front"),
                         ("cone","cone","cone"),("side","front"),("front","cone","cone")])
        center=rng.randint(40,600)
        layers=[]
        for tag in plan:
            source,part,mask=rng.choice(groups[tag])
            h=rng.randint(11,33) if tag=="cone" else rng.choice([rng.randint(15,48),rng.randint(21,95)])
            h=min(h,round(1.5*part.shape[0]))
            w=round(h*part.shape[1]/part.shape[0]*rng.uniform(.88,1.22))
            cx=rng.randint(1,639) if rng.random()<.6 else int(np.clip(center+rng.randint(-65,65),4,636))
            y=round(240+h*rng.uniform(*((2.05,2.95) if tag=="cone" else (1.08,1.27))))
            layers.append((y,cx,h,w,tag,part,mask,source))
        for y,cx,h,w,tag,part,mask,source in sorted(layers,key=lambda z:z[0]):
            if rng.random()<.5:
                part=part[:,::-1]
                mask=mask[:,::-1]
            x=cx-w//2
            u,r=max(0,x),min(640,x+w)
            a=cv2.resize(mask,(w,h),interpolation=cv2.INTER_LINEAR)[:,u-x:r-x]
            fg=cv2.resize(part,(w,h),interpolation=cv2.INTER_LINEAR)[:,u-x:r-x].astype(np.float32)
            fg=fg*rng.uniform(.84,1.16)+rng.uniform(-8,10)
            alpha=a[:,:,None].astype(np.float32)/255
            patch=im[y-h:y,u:r]
            patch[:]=np.clip(patch*(1-alpha)+alpha*fg,0,255)
            visible=np.zeros(im.shape[:2],np.uint8)
            visible[y-h:y,u:r]=a>96
            for _,m in parts:
                m[visible>0]=0
            parts.append((int(tag=="cone"),visible))
            picked.append(source)
        lines=[]
        for label,m in parts:
            p=contour(m[CUT:])
            if p is not None:
                lines.append(str(label)+" "+" ".join(f"{a:.6f}" for a in (p/[640,320]).ravel()))
        stem=f"augment_{i:04}"
        save_img(DATA/"images"/"train"/(stem+".png"),im[CUT:])
        (DATA/"labels"/"train"/(stem+".txt")).write_text("\n".join(lines),encoding="utf-8")
        assert all(index[f]["split"]=="train" for f in [base["image"],*picked])
        rows.append(dict(stem=stem,split="train",source=base["image"],sha256=base["sha256"],foreground=picked))
        if i%15==0:
            previews.append(cv2.resize(im[205:405],(320,100)))
    save_img(ART/"augmentation.jpg",np.vstack([np.hstack(previews[i:i+4]) for i in range(0,16,4)]))
    dump(DATA/"augmentation.json",rows)
    (DATA/"refine.txt").write_text((DATA/"train.txt").read_text()+"".join(
        f"./images/train/{r['stem']}.png\n" for r in rows),encoding="utf-8")
    (DATA/"refine.yaml").write_text("train: refine.txt\nval: val.txt\nnames: [vehicle, cone, barrier]\n",encoding="utf-8")


if __name__=="__main__":
    extend()
