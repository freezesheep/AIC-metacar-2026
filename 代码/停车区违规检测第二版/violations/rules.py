"""第二版违停几何判定。仅对独立静止证据通过的车辆调用 classify。"""
import math

import cv2
import numpy as np

from fusion.geometry import CENTER, RESOLUTION, SIZE
from planning.field import Frame
from .geometry.body import Outlines, vertices
from .geometry.paint import Markings, Zone


HALF_PAINT=.075                 # 停车线中心至边缘的距离，米
MARKING_ERROR=.14              # BEV 网格离散和多次投影误差
_idx=np.arange(SIZE)-CENTER
_VISIBLE=(_idx[:,None]**2+_idx**2)<=(15./RESOLUTION)**2


def _overlap(zone,footprint,inset=0.):
    # 在局部坐标计算，避免世界坐标较大时 float32 的绝对精度损失。
    extent=zone.size-2.*inset
    if np.min(extent)<=0.:
        return 0.
    region=vertices(np.zeros(2),*extent,0.).astype(np.float32)
    area,_=cv2.intersectConvexConvex(zone.local(footprint).astype(np.float32),region)
    return max(float(area),0.)


def _footprint(car,center,sigma,outlines):
    if car.get("polygon") is not None:
        polygon=np.asarray(car["polygon"],float)
        if (polygon.ndim!=2 or polygon.shape[1]!=2 or len(polygon)<3
                or not np.isfinite(polygon).all()
                or not cv2.isContourConvex((polygon-center).astype(np.float32))):
            raise ValueError("需有效的凸车身轮廓")
        return polygon,sigma,"polygon",0
    if all(car.get(k) is not None for k in ("length_m","width_m","yaw_rad")):
        return vertices(center,car["length_m"],car["width_m"],car["yaw_rad"]),sigma,"pose",0
    fit=outlines.estimate(car,center)
    if fit is not None:
        body,error,count=fit
        # 多角度视线独立求中心，保留标定误差和高不确定性的定位误差。
        return body,max(error,sigma-.28),"silhouettes",count
    return None,sigma,"center",0


class Rules:
    def __init__(self,regions):
        self.bans=[]
        self.normal=[]
        self.rows=[]
        for index,item in enumerate(regions):
            kind=item.get("type")
            if kind not in (0,1):
                continue
            zone=Zone.sdk(item,index)
            if kind==1:
                self.bans.append(zone)
            else:
                self.normal.append(zone)
                if not zone.single:
                    self.rows.append(Markings(zone))
        self.outlines=Outlines()
        self.time=None

    @property
    def slots(self):
        return [z for z in self.normal if z.single]+[z for row in self.rows for z in row.slots]

    def update(self,sample,perception,grid):
        frame=Frame(sample)
        if self.time is not None and frame.now<=self.time:
            return
        if perception.get("warnings") or not perception.get("fresh_cameras",True):
            return
        self.time=frame.now
        self.outlines.observe(sample,perception)
        if not self.rows or grid is None:
            return
        if grid.shape!=(SIZE,SIZE):
            raise ValueError("车位恢复使用第二版局部地面栅格")
        ground=np.where(_VISIBLE,grid,0)
        for row in self.rows:
            row.add(ground,frame)

    def classify(self,car):
        center=np.asarray(car["center"],float)
        sigma=float(car.get("sigma_m",0.))
        if center.shape!=(2,) or not np.isfinite([*center,sigma]).all() or sigma<0:
            raise ValueError("车心坐标或误差无效")
        if car.get("motion")=="moving":
            return dict(violation=None,reason="移动车辆不参与停车判定",body_source="moving")
        for z in self.bans:
            if z.margin(center)>sigma:
                return dict(violation=True,reason="占用禁停区",body_source="center",fit_views=0,
                            region_id=z.name,clearance_m=None,uncertainty_m=round(sigma,4),polygon=None)
        body,error,source,count=_footprint(car,center,sigma,self.outlines)
        def result(decision,reason,zone=None,clearance=None):
            return dict(violation=decision,reason=reason,body_source=source,fit_views=count,
                        region_id=zone.name if zone else None,
                        clearance_m=None if clearance is None else round(clearance,4),
                        uncertainty_m=round(error,4),
                        polygon=None if body is None else body.round(4).tolist())

        # 禁停区中部只需可信车心。靠近边界时需车身轮廓在误差带之外仍相交。
        near_ban=None
        for z in self.bans:
            if body is not None and _overlap(z,body,error)>.001:
                return result(True,"占用禁停区",z)
            if ((body is None and z.margin(center)>=-sigma) or
                    (body is not None and _overlap(z,body,-error)>.001)):
                near_ban=z

        if body is None:
            if near_ban:
                return result(None,"禁停区边界仍需复查",near_ban)
            return result(None,"车身多视角不足")
        area=cv2.contourArea((body-center).astype(np.float32))
        slots=[(s,s.margin(body),_overlap(s,body)) for s in self.slots
               if s.margin(center)>-3.-error]
        hits=[s for s,_,_ in slots if _overlap(s,body,error)>.10*area]
        # 对未被完整恢复的相邻车位，不能仅凭伸入已知车位的小部分断言越界。
        candidates=[row for row in slots if row[2]>.10*area]
        if candidates:
            best,margin,_=max(candidates,key=lambda row:row[1])
            err=error+(MARKING_ERROR if best.visual else 0.)
            if margin>HALF_PAINT+err:
                if near_ban:
                    return result(None,"禁停区边界仍需复查",near_ban)
                return result(False,"完全位于单车位内",best,margin)
            if margin+err<=HALF_PAINT+1e-7:
                if len(hits)>=2:
                    return result(True,"跨车位停车",best,margin)
                if not best.visual or best.margin(center)>err:
                    return result(True,"越界停车" if margin<-HALF_PAINT else "压线停车",best,margin)
            return result(None,"临近车位线仍需复查",best,margin)

        if near_ban:
            return result(None,"禁停区边界仍需复查",near_ban)
        blocks=[r.zone for r in self.rows if _overlap(r.zone,body)>.10*area]
        if blocks:
            block=max(blocks,key=lambda z:z.margin(body))
            margin=block.margin(body)
            # 大区只有外框，无法用车位线校正共同的绝对定位偏差。
            error=max(error,sigma)
            if margin<-error:
                return result(True,"超出正常停车区边界",block,margin)
            return result(None,"缺少单车位边界",block,margin)
        return result(None,"未关联到停车区")
