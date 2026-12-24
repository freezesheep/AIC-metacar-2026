"""专门学习实拍路锥缩小时的局部外观，输出前景概率、中心偏移、宽高。"""
import hashlib
import random

import cv2
import numpy as np

from corpus import DATA, RUNS, SEED, WEIGHTS, ART, read, image, dump, save_img
from obstacle_data import real_cones
from tiny_cones import crop,SIDE


def training_candidates(im):
    """固定挖掘训练负样本时的色块窗口；部署时还能用局部对比度提出候选。"""
    band=cv2.cvtColor(im[242:279],cv2.COLOR_BGR2HSV)
    hot=cv2.inRange(band,(3,65,75),(17,255,255))
    _,_,stats,_=cv2.connectedComponentsWithStats(cv2.dilate(hot,np.ones((3,3),np.uint8)))
    points=[]
    for x,y,w,h,n in sorted(stats[1:],key=lambda s:-int(s[4])):
        if n<9 or w>21 or h>24:
            continue
        a,b=int(x+w//2),int(y+242+h//2)
        if all(abs(u-a)>=4 or abs(v-b)>=4 for u,v in points):
            points.append((a,b))
        if len(points)==7:
            break
    return points

# 对照 distant_*.jpg 逐图选出原尺寸远景实例。数值是相对候选中心的修正量以及大致可见宽高。
DISTANT=[(102,0,1,9,8),(116,1,0,8,7),(123,3,2,10,8),(125,2,1,10,9),
         (131,2,2,12,10),(133,2,1,11,10),(189,2,3,9,9),(197,1,2,9,10),
         (199,2,2,8,10),(500,1,2,10,10),(512,1,-1,9,8),(521,2,-2,9,8),
         (522,-3,-1,10,8),(526,3,2,12,10),(839,1,1,9,7),(840,1,1,9,7),
         (843,2,2,9,8),(844,1,3,9,8),(845,2,1,10,9),(846,2,1,11,9),
         (848,2,1,11,10),(853,2,1,9,7),(861,2,1,10,9),(864,2,1,11,9),
         (868,2,1,11,10),(900,1,3,8,10),(903,2,1,9,10),(905,2,2,9,9),
         (911,1,3,9,10),(913,1,1,8,9),(916,2,1,7,9),(917,2,2,7,9),
         (918,3,1,7,9),(990,2,1,7,7),(991,1,1,8,7),(993,1,2,8,7)]


def actual_distant():
    path=DATA/"distant_candidates.json"
    if hashlib.sha256(path.read_bytes()).hexdigest()!="86a3a61171340339a63f35868fefea6dcbb480d747abf2b39f4d31bdd5c07edd":
        raise ValueError("重建候选发生变化，需要更新训练选区")
    items=read(path)
    out={}
    for idx,dx,dy,w,h in DISTANT:
        name,u,v=items[idx]
        x,y=u+dx,v+dy
        out[name]=(x-w//2,y-h//2,x+(w+1)//2,y+(h+1)//2)
    return out


def make(split):
    rng=random.Random(SEED+int(split=="val"))
    reviews=read(DATA/"cone_reviews.json")
    distant=actual_distant() if split=="train" else {}
    rows=[r for r in read(DATA/"inventory.json") if r["split"]==split]
    pos,targets,neg=[],[],[]
    sources=set()
    for row in rows:
        name=row["image"]
        if name not in reviews and name not in distant:
            continue
        im=image(RUNS/name)
        sources.add(row["sha256"])
        for l,t,r,b in ([distant[name]] if name in distant else real_cones(im,reviews[name])):
            if min(r-l,b-t)<6 or l<=1 or r>=639:
                continue
            # 按比例缩放真锥桶及周围背景。相机噪声、偏心、横向透视拉伸与光照分别随机化。
            for _ in range(84 if name in distant else 36):
                dh=rng.uniform(5.,min(15.,(b-t)*1.3))
                if name in distant:
                    dh=(b-t)*rng.uniform(.9,1.12)
                dw=np.clip(dh*(r-l)/(b-t)*rng.uniform(.87,1.14),4,16)
                u,v=(r+l)/2,(b+t)/2
                dx,dy=rng.uniform(-4,4),rng.uniform(-4,4)
                sx,sy=dw/(r-l),dh/(b-t)
                m=np.array([[sx,0,12+dx-sx*u],[0,sy,12+dy-sy*v]])
                patch=cv2.warpAffine(im,m,(SIDE,SIDE),borderMode=cv2.BORDER_REPLICATE)
                if rng.random() < (.24 if name in distant else .6):
                    patch=cv2.GaussianBlur(patch,(3,3),rng.uniform(.27,.8))
                patch=np.clip(patch*rng.uniform(.80,1.2)+rng.uniform(-12,12),0,255).astype(np.uint8)
                if rng.random()<.5:
                    dx=-dx
                    patch=patch[:,::-1]
                pos.append(patch)
                targets.append([1.,dx/8,dy/8,dw/16,dh/16])
    # 用无锥桶候选的早期轮、真实车窗与反光车灯等建立负样本。验证时避开已标注锥桶。
    rows=[r for r in rows if r["image"] not in reviews and
          (split=="val" or r["image"].startswith(("20261220_","20261222_122247")))]
    rng.shuffle(rows)
    for row in rows[:1200 if split=="train" else 350]:
        im=image(RUNS/row["image"])
        samples=training_candidates(im)
        # 验证中的未标注区域可能存在路锥，负样本仅用于检查，不能当精确误报率。
        for x,y in samples[:7]+[(rng.randrange(640),rng.randrange(244,276)) for _ in range(2)]:
            neg.append(crop(im,x,y))
        sources.add(row["sha256"])
    y=np.array(targets+[[0]*5 for _ in neg],np.float32)
    x=np.stack(pos+neg)
    dump(DATA/f"tiny_{split}.json",dict(source_sha256=sorted(sources),positive=len(pos),negative=len(neg)))
    print(split,len(pos),len(neg),flush=True)
    if split=="train":
        sample=rng.sample(pos,60)+rng.sample(neg,60)
        board=np.vstack([np.hstack(sample[i:i+12]) for i in range(0,120,12)])
        save_img(ART/"tiny_examples.png",cv2.resize(board,None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST))
    return x,y


def train():
    import torch
    from torch import nn
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    def batch(split):
        x,y=make(split)
        return torch.tensor(x,device="cuda").permute(0,3,1,2).float()/255,torch.tensor(y,device="cuda")
    x,y=batch("train")
    v,w=batch("val")
    model=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.BatchNorm2d(16),nn.SiLU(),
            nn.Conv2d(16,24,3,stride=2,padding=1),nn.BatchNorm2d(24),nn.SiLU(),
            nn.Conv2d(24,32,3,stride=2,padding=1),nn.BatchNorm2d(32),nn.SiLU(),
            nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Flatten(),nn.Linear(32*6*6,64),
            nn.SiLU(),nn.Dropout(.12),nn.Linear(64,5)).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,22,eta_min=.00015)
    history=[]
    for epoch in range(22):
        model.train()
        for idx in torch.randperm(len(x),device=x.device).split(160):
            z=model(x[idx])
            gt=y[idx]
            loss=nn.functional.binary_cross_entropy_with_logits(z[:,0],gt[:,0])
            delta=nn.functional.smooth_l1_loss(z[:,1:],gt[:,1:],reduction="none",beta=.1)
            objective=loss+3*(delta*gt[:,:1]).sum()/(gt[:,0].sum()*4+1.)
            opt.zero_grad()
            objective.backward()
            opt.step()
        decay.step()
        model.eval()
        with torch.no_grad():
            out=model(v)
            sel=(out[:,0].sigmoid()>.96)
            history.append(dict(epoch=epoch+1,positive_hits=int(sel[w[:,0]==1].sum()),
                          negative_hits=int(sel[w[:,0]==0].sum())))
    class Export(nn.Module):
        def __init__(self,model):
            super().__init__()
            self.model=model
        def forward(self,x):
            z=self.model(x)
            return torch.cat([z[:,:1].sigmoid(),z[:,1:]],1)
    path=WEIGHTS/"tiny_cones.onnx"
    torch.onnx.export(Export(model.cpu()).eval(),torch.zeros(1,3,24,24),str(path),
          input_names=["patches"],output_names=["estimate"],opset_version=17,
          dynamic_axes={"patches":{0:"batch"},"estimate":{0:"batch"}})
    dump(WEIGHTS/"tiny_cones.json",dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),epochs=22,seed=SEED))
    dump(ART/"tiny_training.json",history)
    print(history[-1])


if __name__=="__main__":
    train()
