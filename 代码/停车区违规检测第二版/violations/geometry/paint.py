"""累计 BEV 白色标线。停车大区仅限定搜索位置，不能充当单个车位。"""
from dataclasses import dataclass
import math

import cv2
import numpy as np
from fusion.geometry import CENTER,RESOLUTION

from .body import axes, vertices


@dataclass
class Zone:
    name: str
    center: np.ndarray
    size: np.ndarray
    yaw: float
    visual: bool=False

    @classmethod
    def sdk(cls,item,index):
        center=np.array([item["pos_x"],item["pos_y"]],float)
        size=np.array([item["length"],item["width"]],float)
        yaw=-math.radians(float(item.get("ori_z",0.)))
        if not np.isfinite([*center,*size,yaw]).all() or size.min()<=0:
            raise ValueError("区域尺寸、中心或方向无效")
        return cls(str(item.get("id",index)),center,size,yaw)

    @property
    def single(self):
        return 3.8<=max(self.size)<=7.2 and 1.9<=min(self.size)<=3.6

    @property
    def polygon(self):
        return vertices(self.center,*self.size,self.yaw)

    def local(self,xy):
        return (xy-self.center)@axes(self.yaw).T

    def margin(self,xy):
        return float(np.min(self.size/2-np.abs(self.local(xy))))


def _peaks(strength,minimum):
    # 二次累积时同一根漆线可能占数列，合并后取加权中心。
    high=cv2.dilate(strength.astype(np.float32)[None,:],np.ones((1,7),np.uint8))[0]
    peaks=np.flatnonzero((strength>=minimum)&(strength>=high-.0001))
    if not len(peaks):
        return []
    result=[]
    for group in np.split(peaks,np.where(np.diff(peaks)>3)[0]+1):
        idx=np.arange(max(0,group[0]-2),min(len(strength),group[-1]+3))
        result.append(int(round(np.average(idx,weights=strength[idx]))))
    return result


def _pairs(peaks,low,high):
    for i,a in enumerate(peaks):
        for b in peaks[i+1:]:
            if b-a>high:
                break
            if b-a>=low:
                yield a,b


def _rectangles(score):
    # 10 格/米。要求两条长边和两条端线均有多帧白线证据，拒绝黄网格和孤立划痕。
    if min(score.shape)<19 or score.shape[0]<38:
        return
    xpeaks=_peaks(score.sum(axis=0),12.)
    ypeaks=_peaks(score.sum(axis=1),12.)
    span=score.shape[0]-17
    # 单排停车位的两端应接近停车排边界。用实测端线确定位置。
    if 38<=span<=72:
        ypeaks=[j for j in ypeaks if j<16 or j>span]
    for x0,x1 in _pairs(xpeaks,19,36):
        for y0,y1 in _pairs(ypeaks,38,72):
            sides=[score[y0+3:y1-2,max(0,x-2):x+3].max(axis=1).mean() for x in (x0,x1)]
            ends=[score[max(0,y-2):y+3,x0+2:x1-1].max(axis=0).mean() for y in (y0,y1)]
            if min(sides)>=.28 and min(ends)>=.57:
                yield np.array([x0+x1,y0+y1])*.05,np.array([x1-x0,y1-y0])*.10,sum(sides+ends)


class Markings:
    def __init__(self,zone):
        self.zone=zone
        self.origin=-zone.size/2-.8
        shape=tuple(np.ceil(-self.origin[::-1]*20).astype(int)+1)
        self.hits=np.zeros(shape,np.float32)
        self.visible=np.zeros(shape,np.float32)
        self.slots=[]
        self.first=None
        self.views=0
        self.last=-math.inf

    def add(self,ground,frame):
        # 可见区域只选当前新观测的 3 类点，标线记忆不写入静态障碍层。
        ego,now=frame.origin,frame.now
        if self.zone.margin(ego)<-16.:
            return
        ex=axes(self.zone.yaw)
        start=frame.local(self.zone.center+self.origin@ex)
        transform=np.vstack((ex@frame.rot*.1,start)).T[::-1]/(-RESOLUTION)
        transform[:,2]+=CENTER
        layer=cv2.warpAffine(ground,transform,self.hits.shape[::-1],
                             flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
        white=layer==3
        self.visible+=(layer>=1)&(layer<=3)
        if white.sum()<3:
            return
        self.hits+=white
        self.views+=1
        if self.first is None:
            self.first=ego.copy()
        if self.views<3 or now-self.last<.55 or math.dist(self.first,ego)<.50:
            return
        self.last=now
        # 间距 0.2 m 的离散采样在相邻帧间有亚栅格偏移，邻域合并时限制单点权重。
        spread=cv2.GaussianBlur(self.hits,(5,5),1.)
        seen=cv2.GaussianBlur(self.visible,(5,5),1.)
        # 归一化可见次数，避免多次经过后把零星亮点累积成整条漆线。
        score=np.where(spread>=1.,np.minimum(1.,spread/(.44*seen+1.)),0.)
        candidates=[]
        # 单排以短边为车位纵深，宽场地则允许双向候选。
        row=3.8<=min(self.zone.size)<=7.2<max(self.zone.size)
        for swap in ((self.zone.size[0]<self.zone.size[1],) if row else (False,True)):
            for xy0,size,quality in _rectangles(score.T if swap else score):
                if swap:
                    xy0,size=xy0[::-1],size[::-1]
                local=xy0+self.origin
                if (np.abs(local)>self.zone.size/2).any():
                    continue
                center=self.zone.center+local@axes(self.zone.yaw)
                slot=Zone(f"white-{self.zone.name}-{round(xy0[0]*10)}-{round(xy0[1]*10)}",
                          center,size,self.zone.yaw,True)
                candidates.append((quality,slot))
        slots=[]
        for _,slot in sorted(candidates,key=lambda row:-row[0]):
            if any(cv2.intersectConvexConvex(slot.polygon.astype(np.float32),
                                            x.polygon.astype(np.float32))[0]>.85 for x in slots):
                continue
            slots.append(slot)
        self.slots=slots
