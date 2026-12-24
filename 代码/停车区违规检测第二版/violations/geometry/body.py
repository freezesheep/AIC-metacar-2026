"""以多视角车辆边缘切线估计静止车身。角度为世界坐标逆时针弧度。"""
from collections import defaultdict, deque
import math

import numpy as np

from fusion.geometry import Camera, rotation


def axes(angle):
    c,s=math.cos(angle),math.sin(angle)
    return np.array([[c,s],[-s,c]])


def vertices(center, length, width, yaw):
    if not np.isfinite([*center,length,width,yaw]).all() or min(length,width)<=0:
        raise ValueError("车身或区域几何参数无效")
    return np.asarray(center)+np.array([[1.,1.],[-1.,1.],[-1.,-1.],[1.,-1.]])*[length/2,width/2]@axes(yaw)


def _fit(center,views):
    # 两个相反方向的观测仍可能无法区分车长与车宽。
    if len(views)<4:
        return None
    positions=np.array([v[0] for v in views])
    dirs=center-positions
    dirs/=np.maximum(.001,np.linalg.norm(dirs,axis=1,keepdims=True))
    if np.linalg.eigvalsh(dirs.T@dirs/len(dirs))[0]<.12:
        return None
    normals=np.vstack([v[1] for v in views])
    offsets=np.sum(normals*np.repeat(positions-center,2,axis=0),axis=1)
    keep=np.repeat(np.prod(offsets.reshape(-1,2),axis=1)<0,2)
    if keep.sum()<8:
        return None
    normals=normals[keep]*np.sign(offsets[keep,None])
    y=abs(offsets[keep])
    # 对半圈内的方向批量求解矩形支持函数 n·中心偏移 + a|n·u| + b|n·v|。
    angles=np.arange(0.,math.pi,math.pi/90.)
    c,s=np.cos(angles),np.sin(angles)
    basis=np.stack(((c,-s),(s,c)),axis=-1).transpose(1,2,0)
    support=np.abs(normals@basis)
    design=np.concatenate((np.broadcast_to(normals,support.shape),support),axis=2)
    weight=np.ones(support.shape[:2])
    ridge=.005*len(y)
    prior=np.array([0.,0.,2.12,.93])
    for _ in range(3):
        lhs=design.transpose(0,2,1)*weight[:,None,:]
        rhs=lhs@y+ridge*prior
        fit=np.linalg.solve(lhs@design+ridge*np.eye(4),rhs[...,None])[...,0]
        residual=abs((design@fit[...,None])[...,0]-y)
        weight=.15/np.maximum(.15,residual)
    dx,dy,length,width=fit.T*np.array([[1.],[1.],[2.],[2.]])
    # 航向不明时接近正方形的拟合常来自遮挡，不能据此判压线。
    valid=((length>=3.2)&(length<=6.2)&(width>=1.2)&(width<=2.6)
           &(length>1.55*width)&(np.hypot(dx,dy)<1.25))
    loss=np.where(valid,np.minimum(residual,.45).mean(axis=1),np.inf)
    i=int(np.argmin(loss))
    if loss[i]>.24:
        return None
    # 多个朝向的投影残差相差约 1 cm 时，车头位置仍可相差数十厘米。
    # 以半车长投影差作为附加的边界不确定度，避免误把短时的斜向解当成压线证据。
    nearby=angles[loss<=loss[i]+.01]
    ambiguity=float(np.max(np.abs(np.sin(nearby-angles[i])))*length[i]*.5)
    if ambiguity>.50:
        return None
    mid=center+fit[i,:2]
    width_min=max(1.55,width[i])
    # 分割边框和圆角车身有系统误差，重复采样不能让轮廓不确定性趋零。
    error=max(.16,ambiguity,float(np.median(residual[i])))+(width_min-width[i])/2
    return vertices(mid,length[i],width_min,angles[i]),float(error),int(keep.sum()//2)


class Outlines:
    def __init__(self):
        self.bins=defaultdict(lambda: deque(maxlen=128))
        self.serial=0
        self.cache={}

    def observe(self,sample,perception):
        metadata={str(m["id"]):m for m in sample.get("images",())}
        boxes=perception.get("detections",{})
        if not boxes:
            return
        fresh=set(map(str,perception.get("fresh_cameras",boxes)))
        pose=sample["pose_gnss"]
        ego=np.array([pose["pos_x"],pose["pos_y"]])
        for info in sample.get("sensor",{}).get("ego_rgb_cams",()):
            key=str(info["id"])
            if key not in fresh or not boxes.get(key):
                continue
            cam=Camera(info,ego,rotation(pose),metadata.get(key,{}))
            for b in boxes[key]:
                if b["label"]!="vehicle" or b["confidence"]<.55:
                    continue
                obs=cam.project_box(b)
                if obs is None or obs.partial or obs.sigma>1.5:
                    continue
                x0,y0,x1,y1=b["xyxy"]
                # 取左右边缘在车身中部的视线，排除明显遮挡的小碎片。
                if x1-x0<18 or y1-y0<12:
                    continue
                uv=np.array([[1.,(cam.cx-x)/cam.fx,(cam.cy-(y0+y1)*.5)/cam.fy] for x in (x0,x1)])
                rays=(uv@cam.axes.T)[:,:2]
                normals=rays[:,::-1]*[-1,1]
                normals/=np.maximum(.001,np.linalg.norm(normals,axis=1,keepdims=True))
                self.serial+=1
                tile=tuple(np.floor(obs.xy/2).astype(int))
                self.bins[tile].append((tuple(cam.origin[:2]),normals,tuple(obs.xy),self.serial))

    def estimate(self,car,center):
        # 视线归属需要车心位置吻合，避免用相邻车或截断的框拟合车身。
        mark=car.get("mark",tuple(center))
        key=(mark,tuple(center.round(1)))
        old=self.cache.get(mark)
        x,y=np.floor(center/2).astype(int)
        nearby=[self.bins[i,j] for i in range(x-1,x+2) for j in range(y-1,y+2)
                if (i,j) in self.bins]
        serial=max((items[-1][3] for items in nearby),default=0)
        if old and old[0]==key and old[1]==serial:
            return old[-1]
        views=[]
        pos=tuple(center)
        for v in sorted((v for items in nearby for v in items),key=lambda v:v[3]):
            if math.dist(v[2],pos)>1.4 or math.dist(v[0],pos)>13.5:
                continue
            if any(math.dist(v[0],p[0])<.16 for p in views):
                continue
            views.append(v)
        # 均匀保留不同方向。只取最近几帧会在离开目标后丢失此前的另一面。
        if len(views)>56:
            views=[views[j] for j in np.linspace(0,len(views)-1,56).astype(int)]
        signature=tuple(v[3] for v in views)
        result=old[-1] if old and old[0]==key and old[2]==signature else _fit(center,views)
        self.cache[mark]=(key,serial,signature,result)
        return result
