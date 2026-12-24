"""用实采照片、可见轮廓与多角度透明图构造 YOLO 实例分割数据集。"""
from collections import Counter
import random

import cv2
import numpy as np

from corpus import ART, DATA, NAMES, RUNS, SEED, SPRITES, dump, image, read, save_img

CUT = 160  # 640x480 图像上方天空，保留地平线上方 80px
SYNTHETIC = {"train": 336, "val": 64}


def sprites():
    assets = {s: {i: [] for i in range(3)} for s in SYNTHETIC}
    for p in sorted(SPRITES.glob("*/*.png")):
        family = int(p.parent.name[:2])
        kind = int(p.name[:2])
        if family == 1 and kind in (1,2,3,4,5):
            # 同款轿车的所有车漆都在训练，合成验证单独使用两厢车
            label, val = 0, kind == 5
        elif family == 2 and kind in (1,3,8):
            label, val = 1, kind == 3
        elif family == 2 and kind in (2,4,5):
            label, val = 2, kind == 4
        else:
            continue
        rgba = image(p, cv2.IMREAD_UNCHANGED)
        x,y,w,h = cv2.boundingRect((rgba[:,:,3]>15).astype(np.uint8))
        assets["val" if val else "train"][label].append((p.name, rgba[y:y+h,x:x+w]))
    return assets


def contour(mask):
    # YOLO 一行一个实例多边形，遮挡后保留最大的可见连通片
    contours, _ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    region = max(contours,key=cv2.contourArea)
    if cv2.contourArea(region)<22:
        return None
    poly = cv2.approxPolyDP(region, .65, True).reshape(-1,2)
    return poly if len(poly)>=3 else None


def paste(im, parts, objects, rng, assets):
    names=[]
    # 从远到近，在地面放置相邻或部分遮挡的多个实例。
    center = rng.randint(25,615)
    near = rng.randint(305,416)
    for y,c in sorted((rng.randint(282,near),cls) for cls in objects):
        name, sprite = rng.choice(assets[c])
        h = round((y-240)*rng.uniform(*[(.67,.92),(.26,.46),(.41,.74)][c]))
        w = round(h*sprite.shape[1]/sprite.shape[0]*rng.uniform(.85,1.32))
        if w<5: continue
        offset = rng.randint(-104,104) if rng.random()<.61 else rng.randint(-320,320)
        cx = max(8,min(632,center+offset))
        u,v = cx-w//2,y-h
        rgba = cv2.resize(sprite,(w,h),interpolation=cv2.INTER_AREA)
        x0,x1 = max(0,u),min(640,u+w)
        rgba = rgba[:,x0-u:x1-u]
        a = rgba[:,:,3:4].astype(np.float32)/255
        color = rgba[:,:,:3]*rng.uniform(.74,1.35) + rng.uniform(-7,20)
        cv2.ellipse(im,(cx,y-1),(max(3,w//2),max(2,h//10)),0,0,360,(58,54,57),-1,cv2.LINE_AA)
        patch=im[v:y,x0:x1]
        patch[:] = np.clip(patch*(1-a)+color*a,0,255)
        m = np.zeros(im.shape[:2],np.uint8)
        m[v:y,x0:x1] = a[:,:,0]>.27
        for _,other in parts:
            other[m>0]=0
        parts.append((c,m))
        names.append(name)
    return names


def build():
    cv2.setNumThreads(1)
    rng=random.Random(SEED)
    assets=sprites()
    examples=[]
    meta=[]
    counts={}
    inventory = {r["image"]:r for r in read(DATA/"inventory.json")}
    for split in SYNTHETIC:
        base = [r for r in read(DATA/"annotated.json") if r["split"]==split]
        stats = Counter()
        rows = base + rng.choices(base,k=SYNTHETIC[split])
        for i,row in enumerate(rows):
            source=inventory[row["image"]]
            assert source["split"]==split and source["sha256"]==row["sha256"]
            im=image(RUNS/row["image"])
            parts=[]
            for cls,polys in enumerate(([obj["polygon"] for obj in row["cars"]],row["cones"])):
                for poly in polys:
                    m=np.zeros(im.shape[:2],np.uint8)
                    cv2.fillPoly(m,[np.array(poly,np.int32)],1)
                    parts.append((cls,m))
            synth = i>=len(base)
            names=[]
            if synth:
                plan=[(1,2),(1,1,1),(2,2),(0,1,2),(0,1),(1,1,2)][i%6]
                names=paste(im,parts,plan,rng,assets[split])
            im=im[CUT:].copy()
            stem=f"{'mix' if synth else 'real'}_{i:04d}"
            save_img(DATA/"images"/split/(stem+".png"),im)
            lines=[]
            for cls,m in parts:
                poly=contour(m[CUT:])
                if poly is None: continue
                coords=(poly/[640,480-CUT]).ravel()
                lines.append(str(cls)+" "+" ".join(f"{v:.6f}" for v in coords))
                stats[NAMES[cls]]+=1
                cv2.polylines(im,[poly],True,[(80,255,65),(255,150,40),(190,60,230)][cls],1)
            target=DATA/"labels"/split/(stem+".txt")
            target.parent.mkdir(exist_ok=True,parents=True)
            target.write_text("\n".join(lines),encoding="utf-8")
            stats["synth" if synth else "real"]+=1
            stats["empty"]+=int(not lines)
            meta.append(dict(split=split,stem=stem,source=row["image"],sha256=row["sha256"],sprites=names))
            if synth and split=="train" and (i-len(base))%20==0:
                examples.append(cv2.resize(im,(400,200)))
        counts[split]=dict(stats)
        print(split,stats,flush=True)
        # 显式清单，防止上次构建遗留图片混入下一次训练
        (DATA/(split+".txt")).write_text("".join(f"./images/{split}/{r['stem']}.png\n"
                                       for r in meta if r["split"]==split), encoding="utf-8")
    dump(DATA/"manifest.json",meta)
    dump(DATA/"counts.json",counts)
    (DATA/"data.yaml").write_text("train: train.txt\nval: val.txt\nnames: [vehicle, cone, barrier]\n",encoding="utf-8")
    save_img(ART/"synthesis.jpg",np.vstack([np.hstack(examples[j:j+4]) for j in range(0,16,4)]))


if __name__=="__main__":
    build()
