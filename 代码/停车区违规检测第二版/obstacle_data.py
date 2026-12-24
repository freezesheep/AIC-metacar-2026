"""生成独立路障检测集。实采原图只读，材质角度与背景按组分配。"""
from collections import Counter
import random

import cv2
import numpy as np

from corpus import ART, DATA, RUNS, SPRITES, SEED, dump, image, read, save_img

STORE = DATA/"road_objects"
CLASSES = ("cone", "water_barrier", "guardrail", "fence", "warning_board")
CATEGORY = {1:0, 3:0, 8:0, 2:1, 4:2, 5:3, 7:3, 9:4}
SIZES = {"train":1100, "val":155, "check":205, "angles":440, "contrast":392}


def assets(split):
    available={i:[] for i in range(len(CLASSES))}
    for kind,cl in CATEGORY.items():
        files=sorted((SPRITES/"02_路障与隔离设施").glob(f"{kind:02}*.png"))
        # 第三个角度从本轮训练与选模中完全排除，留作跨视角检查。
        for n in {"train":[0,1],"val":[3],"check":[2]}[split]:
            f=files[n]
            obj=image(f,cv2.IMREAD_UNCHANGED)
            x,y,w,h=cv2.boundingRect((obj[:,:,3]>15).astype(np.uint8))
            available[cl].append((f.name,obj[y:y+h,x:x+w]))
    return available


def real_cones(im,polys):
    """根据已目视筛选的条带重新贴合锥身。减少细长候选框把背景算入锥桶。"""
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    seeds=cv2.inRange(hsv,(4,86,90),(17,255,255))
    found=[]
    for poly in polys:
        x,y,w,h=cv2.boundingRect(np.array(poly,np.int32))
        left=max(0,x-w//3)
        top=max(240,y-h//3)
        a=seeds[top:min(y+h+2,480),left:min(x+w+w//3,640)]
        pts=cv2.findNonZero(a)
        if pts is None or len(pts)<5:
            continue
        dx,dy,dw,dh=cv2.boundingRect(pts)
        l,t=left+dx,top+dy
        if dh<4 or dw<3:
            continue
        bbox=(max(0,l-1),max(0,t-1),min(640,l+dw+1),min(480,t+dh+max(1,dh//9)))
        if not any(abs(l-b[0])<w*.5 for b in found):
            found.append(bbox)
    return found


def to_mask(h,w,box):
    x,y,r,b=box
    m=np.zeros((h,w),np.uint8)
    m[max(0,y):max(0,b),max(0,x):max(0,r)]=1
    return m


def sample_sprite(rng,items,cl,h):
    name,s=rng.choice(items[cl])
    # 避免正侧面极细警示板经缩放后只剩一条线。
    if s.shape[1]/s.shape[0]<.30 and len(items[cl])>1:
        name,s=items[cl][-1]
    aspect=s.shape[1]/s.shape[0]
    fx=rng.uniform(.85,1.38)
    if cl==0:
        fx=rng.uniform(1.00,2.65)
    w=max(4,round(h*aspect*fx))
    if w>275:
        h=max(8,round(h*275/w))
        w=275
    part=cv2.resize(s,(w,h),interpolation=cv2.INTER_AREA)
    if rng.random()<.5:
        part=part[:,::-1].copy()
    color=part[:,:,:3].astype(np.float32)
    if cl in (1,3,4) and rng.random()<.38:
        tint=cv2.cvtColor(part[:,:,:3],cv2.COLOR_BGR2HSV)
        tint[:,:,0]=(tint[:,:,0].astype(int)+rng.choice((6,12,17,103,0)))%180
        color=cv2.cvtColor(tint,cv2.COLOR_HSV2BGR).astype(np.float32)
    color=color*rng.uniform(.61,1.38)+rng.uniform(-9,25)
    if cl==0:
        color[:,:,1]*=rng.uniform(.88,1.28)
    elif cl==2 and rng.random()<.5:
        color*=rng.uniform(.65,1.05)
    part[:,:,:3]=np.clip(color,0,255)
    return name,part


def compose(im,items,classes,parts,rng):
    H,W=im.shape[:2]
    center=rng.randrange(40,W-40)
    layers=[]
    for cl in classes:
        h=round(2**rng.uniform(2.65,5.6)) if cl==0 else round(2**rng.uniform(4.0,6.35))
        name,sprite=sample_sprite(rng,items,cl,h)
        offset=rng.uniform(-100,100) if rng.random()<.65 else rng.uniform(-W/2,W/2)
        cx=int(np.clip(center+offset,5,W-5))
        h,w=sprite.shape[:2]
        bottom=min(H-1,32+round(h*rng.uniform(*[(1.95,2.86),(1.98,2.8),(1.52,2.05),(1.04,1.8),(1.0,1.28)][cl])))
        layers.append((bottom,cx,cl,name,sprite))
    names=[]
    for b,cx,c,name,part in sorted(layers,key=lambda t:t[0]):
        h,w=part.shape[:2]
        x=cx-w//2
        t=b-h
        l=max(0,x)
        r=min(W,x+w)
        patch=part[:,l-x:r-x]
        alpha=patch[:,:,3:4].astype(np.float32)/255.
        mask=np.zeros((H,W),np.uint8)
        mask[t:b,l:r]=alpha[:,:,0]>.24
        if np.count_nonzero(mask)<14:
            continue
        shadow=np.zeros((H,W),np.uint8)
        cv2.ellipse(shadow,(cx,b-1),(w//2,max(1,h//14)),0,0,360,1,-1)
        im[shadow>0]=(im[shadow>0]*rng.uniform(.4,.80)).astype(np.uint8)
        roi=im[t:b,l:r]
        roi[:]=np.clip(patch[:,:,:3]*alpha+roi*(1-alpha),0,255)
        for _,other in parts:
            other[mask>0]=0
        parts.append((c,mask))
        names.append(name)
    return names


def build(split,rows,cones):
    rng=random.Random(SEED+list(SIZES).index(split))
    items=assets("train" if split in ("angles","contrast") else split)
    if split in ("angles","contrast"):
        from angled_assets import varied_views
        extra=varied_views()
        items[2]=extra[4]
        items[0]+=extra[1]
        items[1]+=extra[2]
    if split=="contrast":
        # 加入车身、车窗和车顶牌作为负样本，隔离栏不应靠灰色或条纹判定。
        # 只用训练素材的 SUV 与三种轿车。两厢车保留给合成验证。
        vehicles=[p for p in sorted((SPRITES/"01_车辆与行人").glob("*.png"))
                  if int(p.name[:2])<=4]
        silver=[p for p in vehicles if p.name.startswith("04")]
    known=[r for r in rows if r["image"] in cones]
    others=[r for r in rows if r["image"] not in cones]
    rng.shuffle(known)
    rng.shuffle(others)
    total=SIZES[split]
    manifest=[]
    examples=[]
    counts=Counter()
    H,W=224,384
    for i in range(total):
        real=i<len(known)
        row=known[i] if real else others[i-len(known)]
        src=row["image"]
        full=image(RUNS/src)
        boxes=real_cones(full,cones[src]) if real else []
        u=rng.randint(0,640-W)
        if boxes:
            u=int(np.clip(boxes[0][0]-rng.randint(35,W-35),0,640-W))
        im=full[208:208+H,u:u+W].copy()
        decoys=[]
        if split=="contrast":
            for _ in range(rng.choice([1,1,2])):
                path=rng.choice(silver if rng.random()<.65 else vehicles)
                decoys.append(path.name)
                layer=image(path,-1)
                x,t,d,e=cv2.boundingRect((layer[:,:,3]>15).astype(np.uint8))
                h=rng.randint(20,142)
                w=round(h*d/e*rng.uniform(.83,1.28))
                layer=cv2.resize(layer[t:t+e,x:x+d],(w,h),interpolation=cv2.INTER_AREA)
                top=rng.randint(33,48)
                l=rng.randint(-w//3,W-w//2)
                x0=max(0,l)
                x1=min(W,l+w)
                crop=layer[:,x0-l:x1-l]
                alpha=crop[:,:,3:4]/255.
                target=im[top:top+h,x0:x1]
                target[:]=np.clip(target*(1-alpha)+alpha*crop[:,:,:3]*rng.uniform(.78,1.5),0,255)
                if rng.random()<.58:
                    cx=l+w//2
                    b=top-rng.randint(0,3)
                    plate=max(5,int(h*.46))
                    cv2.rectangle(im,(cx-plate//2,b-plate//3),(cx+plate//2,b),(35,178,211),-1)
                    cv2.putText(im,"B-"+str(rng.randrange(10,99)),(cx-plate//2,b),0,plate/95.,(38,39,41),1)
        parts=[(0,to_mask(H,W,(l-u,t-208,r-u,b-208))) for l,t,r,b in boxes]
        names=[]
        if not real and i%10!=0:
            # 距离、朝向、截断、邻近遮挡随机化，锥桶同时覆盖远景和近景。
            plan=[i%5] if i%5 else [rng.randint(1,4)]
            if i%3!=1:
                plan.append(0)
            if i%2:
                plan.append(rng.randint(0,4))
            if i%7==0:
                plan.extend([0,0])
            if split=="angles":
                plan=[[2,2],[2,0],[2],[0,1],[2,3,0],[4,0],[2,1]][i%7]
            if split=="contrast":
                plan=[[],[],[2],[1,0],[0],[3],[4,0],[]][i%8]
            names=compose(im,items,plan,parts,rng)
            if i%5==0:
                im=cv2.GaussianBlur(im,(3,3),rng.uniform(.35,.8))
        stem=f"{split}_{i:04d}"
        save_img(STORE/"images"/split/(stem+".jpg"),im)
        lines=[]
        objects=[]
        for c,mask in parts:
            x,y,w,h=cv2.boundingRect(mask)
            if w<4 or h<4 or cv2.countNonZero(mask)<14:
                continue
            coords=((x+w/2)/W,(y+h/2)/H,w/W,h/H)
            lines.append(str(c)+" "+" ".join(f"{a:.7f}" for a in coords))
            objects.append(dict(subtype=CLASSES[c],xyxy=[x,y,x+w,y+h]))
            counts[CLASSES[c]]+=1
            cv2.rectangle(im,(x,y),(x+w-1,y+h-1),(0,255,140),1)
        if not lines:
            counts["empty"]+=1
        f=STORE/"labels"/split/(stem+".txt")
        f.parent.mkdir(exist_ok=True,parents=True)
        f.write_text("\n".join(lines),encoding="utf-8")
        manifest.append(dict(stem=stem,source=src,sha256=row["sha256"],offset=[u,208],assets=names,decoys=decoys,objects=objects))
        if i%max(1,(total//18))==0 and len(examples)<18:
            examples.append(cv2.resize(im,(320,186)))
    save_img(ART/f"road_objects_{split}.jpg",np.vstack([np.hstack(examples[j:j+3]) for j in range(0,18,3)]))
    dump(STORE/(split+".json"),manifest)
    print(split,len(rows),counts,flush=True)


def main():
    cv2.setNumThreads(1)
    rows=read(DATA/"inventory.json")
    cones=read(DATA/"cone_reviews.json")
    training=[r for r in rows if r["split"]=="train"]
    val=[r for r in rows if r["split"]=="val"]
    # 两组验证背景均来自旧验证轮。额外跨视角检查与本轮训练、选模背景完全分离。
    build("train",training,cones)
    build("val",val[::2],cones)
    build("check",val[1::2],cones)
    extend()
    contrast()


def extend():
    old={r["sha256"] for r in read(STORE/"train.json")}
    rows=[r for r in read(DATA/"inventory.json") if r["split"]=="train" and r["sha256"] not in old]
    build("angles",rows,read(DATA/"cone_reviews.json"))
    (STORE/"data.yaml").write_text("train: images/train\nval: images/val\nnames: ["+", ".join(CLASSES)+"]\n",encoding="utf-8")
    (STORE/"angles.yaml").write_text("train: [images/train, images/angles]\nval: images/val\nnames: ["+", ".join(CLASSES)+"]\n",encoding="utf-8")


def contrast():
    old={r["sha256"] for s in ("train","angles") for r in read(STORE/(s+".json"))}
    rows=[r for r in read(DATA/"inventory.json") if r["split"]=="train" and r["sha256"] not in old]
    build("contrast",rows,{})
    (STORE/"contrast.yaml").write_text("train: [images/train, images/angles, images/contrast]\nval: images/val\nnames: ["+", ".join(CLASSES)+"]\n",encoding="utf-8")


if __name__=="__main__":
    main()
