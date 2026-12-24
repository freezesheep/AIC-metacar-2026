"""世界坐标下滚动规划巡检路线。区域表示观察目标，通行许可由局部栅格给出。"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from planning.field import forecast, TIMES, RESOLUTION, CENTER


@dataclass(frozen=True)
class Options:
    cruise_mps: float = 3.70
    sight_m: float = 9.0
    spacing_m: float = 5.0
    beam: int = 16
    memory_s: float = 12.

    def __post_init__(self):
        if (not all(math.isfinite(x) and x>0 for x in vars(self).values())
                or self.cruise_mps>3.9 or not isinstance(self.beam,int) or self.sight_m<=2.4):
            raise ValueError("巡检参数无效，巡航速度应在 0 到 3.9 m/s 之间")


def targets(regions, cfg):
    # 规则区可以平移/旋转，也可有多个同类型区域。保留靠近边缘的观测点。
    points=[]
    for r in regions:
        if r.get("type") not in (0,1):
            continue
        length,width=float(r["length"]),float(r["width"])
        x,y=float(r["pos_x"]),float(r["pos_y"])
        a=-math.radians(float(r.get("ori_z",0.)))
        if (not np.isfinite([length,width,x,y,a]).all() or min(length,width)<=0
                or max(length,width)>500):
            raise ValueError("停车区的尺寸、中心或角度无效")
        c,s=math.cos(a),math.sin(a)
        def axis(edge):
            n=math.ceil(edge/cfg.spacing_m)
            return edge*((np.arange(n)+.5)/n-.5)
        xy=np.stack(np.meshgrid(axis(length),axis(width)),axis=-1).reshape(-1,2)
        points.append(xy@np.array([[c,s],[-s,c]])+[x,y])
    if not points:
        raise ValueError("缺少可巡检停车区域，拒绝盲行")
    return np.unique(np.vstack(points).round(5),axis=0)


# 以 6 m 长的直线和圆弧扩展候选。每 1.5 m 复查障碍，输出间距 0.5 m。
K=np.array([0.,-.065,.065,-.115,.115,-.15,.15])
LENGTH=6.


def arcs(k, distance):
    angle=k*distance
    return distance*np.sinc(angle/np.pi),distance*np.sinc(angle/(2*np.pi))*np.sin(angle/2.)


MX,MY=arcs(K[:,None],np.arange(1,5)*1.5)


def expand(origin,yaw,actions):
    xy=[np.asarray(origin)]
    station=np.arange(.5,LENGTH+.1,.5)
    for k in K[np.asarray(actions,int)]:
        c,s=math.cos(yaw),math.sin(yaw)
        dx,dy=arcs(k,station)
        xy.extend(xy[-1]+np.column_stack((dx*c-dy*s,dx*s+dy*c)))
        yaw+=k*LENGTH
    return np.array(xy)


def _nearest(points, xy):
    return np.square(points[:,0]-xy[...,0,None])+np.square(points[:,1]-xy[...,1,None])


def _alignment(x, y, a, unseen, points):
    dx,dy=points[:,0]-x[:,None],points[:,1]-y[:,None]
    d=np.hypot(dx,dy)
    # 最后几个散点需要提前掉头。计入当前朝向，避免在目标背面反复画小圈。
    angle=(dx*np.cos(a[:,None])+dy*np.sin(a[:,None]))/np.maximum(.1,d)
    return np.where(unseen,d+6.*(1.-angle),1e5).min(axis=1)


def survey(frame,points,solids,movers,cfg,*,read_xy=(),compact=False):
    """束搜索保留若干不同的巡检顺序，用累计覆盖、转向、净空和行驶距离排名。"""
    x,y=frame.origin.reshape(2,1)
    a=np.array([frame.yaw])
    pending=np.ones((1,len(points)),bool)
    unread=np.ones((1,len(read_xy)),bool)
    histories=np.empty((1,0),int)
    penalty=np.zeros(1)
    last_k=np.zeros(1)
    best=None
    best_cost=np.inf
    partial=None
    partial_cost=np.inf
    # 大地图只对有限深度展开，接近尾端后依据真实未覆盖点继续规划。
    horizon=min(54,12+math.ceil(len(points)*.51+math.sqrt(_nearest(points,frame.origin).min())/6))
    for depth in range(horizon):
        parent=np.repeat(np.arange(len(x)),len(K))
        choice=np.tile(np.arange(len(K)),len(x))
        k=K[choice]
        c,s=np.cos(a[parent,None]),np.sin(a[parent,None])
        xs=x[parent,None]+c*MX[choice]-s*MY[choice]
        ys=y[parent,None]+c*MY[choice]+s*MX[choice]
        xx,yy=xs[:,-1],ys[:,-1]
        aa=a[parent]+LENGTH*k
        cost=penalty[parent]+.45*np.abs(k)+1.8*np.abs(k-last_k[parent])
        if len(solids):
            gap=np.hypot(xs[:,:,None]-solids[:,0],ys[:,:,None]-solids[:,1])-solids[:,2]
            margin=gap.min(axis=(1,2))
            cost+=np.clip(1.4-margin,0.,2.)*.53+np.maximum(0.,-margin)*9.+(margin<0.)*8.
        if movers and depth*LENGTH<cfg.cruise_mps*TIMES[-1]:
            eta=(depth*LENGTH+np.arange(1,5)*1.5)/max(1.,cfg.cruise_mps)
            arrival=eta+max(0.,cfg.cruise_mps-frame.speed)*.32
            idx=np.rint(arrival/TIMES[1]).astype(int).clip(0,len(TIMES)-1)
            for pred,line,sigma,weight in movers:
                distance=np.minimum(np.hypot(xs-pred[idx,0],ys-pred[idx,1]),
                                    np.hypot(xs-line[idx,0],ys-line[idx,1]))
                risk=np.maximum(0.,5.6+np.minimum(sigma[idx],2.)-distance)
                risk[:,arrival>TIMES[-1]]=0.
                cost+=(risk*np.exp(-eta/6.)).max(axis=1)*2.*weight
        # 覆盖由实际帧另行确认。搜索中略收紧视距，给追踪误差留余地。
        close=_nearest(points,np.column_stack((xx,yy)))
        mid=_nearest(points,np.column_stack((xs[:,1],ys[:,1])))
        nearest=np.minimum(close,mid)
        before=pending[parent]
        pending=before & (nearest>(cfg.sight_m-.75)**2)
        if compact:
            # 一段弧既没有观测收益又远离剩余区域时增加代价。保留向外绕障的可行解。
            distance=np.sqrt(np.where(before,nearest,np.inf).min(axis=1))
            cost+=np.clip((distance-cfg.sight_m)*.16,0.,2.)
        if len(read_xy) and depth<5:
            # 路过时从侧面读号。只比较近期几个弧段，不把车心当成必达点。
            near=np.minimum(_nearest(read_xy,np.column_stack((xx,yy))),
                            _nearest(read_xy,np.column_stack((xs[:,1],ys[:,1]))))
            unread=unread[parent] & ~((near>=4.8**2)&(near<=8.2**2))
            cost+=.85*unread.sum(axis=1)
        n=pending.sum(axis=1)
        proximity=_alignment(xx,yy,aa,pending,points)
        score=cost+n*3.+np.where(n==0,0.,proximity*.26)
        # 搜索深度耗尽时只保留有收益的前缀，避免为一个暂时不可达的点空转。
        merit=n*6.+cost+depth*.65+np.where(n==0,0.,proximity*.20)
        top=merit.argmin()
        if merit[top]<partial_cost:
            partial=np.append(histories[parent[top]],choice[top])
            partial_cost=merit[top]
        finished=np.flatnonzero(n==0)
        if len(finished):
            i=finished[cost[finished].argmin()]
            value=cost[i]+depth+1
            if value<best_cost:
                best=np.append(histories[parent[i]],choice[i])
                best_cost=value
        if best is not None and (depth+2+cost.min()>=best_cost or not n.any()):
            break
        # 避免束中全部是几乎重合的转角组合。
        order=np.argsort(np.where(n,score,np.inf))
        relative=frame.local(np.column_stack((xx,yy)))
        bins=np.rint(np.column_stack((relative/2.5,(aa-frame.yaw)/.48))).astype(int)
        _,first=np.unique(bins[order],axis=0,return_index=True)
        take=order[np.sort(first)[:cfg.beam]]
        take=take[n[take]>0]
        if not len(take):
            break
        histories=np.column_stack((histories[parent[take]],choice[take]))
        pending=pending[take]
        if len(read_xy) and depth<5:
            unread=unread[take]
        x,y,a=xx[take],yy[take],aa[take]
        last_k=k[take]
        penalty=cost[take]
    return expand(frame.origin,frame.yaw,best if best is not None else partial)


class Inspector:
    def __init__(self,regions,config=None):
        self.cfg=config or Options()
        regions=list(regions)
        self.points=targets(regions,self.cfg)
        self.seen=np.zeros(len(self.points),bool)
        self._can_defer=np.ones_like(self.seen)
        self._zones=[]
        index={tuple(p):j for j,p in enumerate(self.points)}
        for region in regions:
            if region.get("type") in (0,1):
                indices=np.array([index[tuple(p)] for p in targets([region],self.cfg)])
                if region["type"]==0:
                    self._can_defer[indices]=False
                else:
                    self._zones.append(indices)
        self.distant=np.zeros_like(self.seen)
        self._views={}
        self.last_gain=None
        self._progress=None
        self._planned_marks=set()
        self.memory={}
        self.path=None
        self.index=self.revision=0
        self.replanned=-math.inf
        self.blocked_since=None
        self.last_progress=None
        self.encounters={}

    def deferrable(self):
        # 每个独立区域至少实际靠近一次，大区覆盖率不能掩盖另一片完全没看过的区域。
        mask=self.distant & ~self.seen & self._can_defer
        for indices in self._zones:
            if not self.seen[indices].any():
                mask[indices]=False
        return mask

    def _distant_views(self,frame,rel,distance,visible,grid):
        """只记录实拍有地面、无遮挡的独立远景，永远不把远景写入近距覆盖。"""
        if grid is None or not self._can_defer.any():
            return
        far=(visible & ~self.seen & self._can_defer & (distance>self.cfg.sight_m)
             & (distance<=min(16.,1.8*self.cfg.sight_m)))
        idx=np.flatnonzero(far)
        if not len(idx):
            return
        # 2.6 m 方窗内至少一半是可见地面。射线穿过车、路障或误差带均不采信。
        uv=np.rint(CENTER-rel[idx]/RESOLUTION).astype(int)
        rays=np.rint(CENTER-rel[idx,None,:]*np.linspace(.32,.95,28)[None,:,None]/RESOLUTION).astype(int)
        blocked=(grid[rays[:,:,0],rays[:,:,1]]>=4).any(axis=1)
        for j,(r,c),occluded in zip(idx,uv,blocked):
            patch=grid[r-6:r+7,c-6:c+7]
            if np.any(patch>=4):
                # 新占用优先于先前的空地证据。
                self.distant[j]=False
                self._views.pop(j,None)
                continue
            if occluded or self.distant[j] or np.count_nonzero(patch)*2<patch.size:
                continue
            now=frame.now
            if j not in self._views:
                self._views[j]=(frame.origin.copy(),now,now,1)
                continue
            origin,start,last,count=self._views[j]
            if now-last<.15:
                continue
            self._views[j]=(origin,start,now,count+1)
            if count+1>=4 and now-start>=.8 and math.dist(origin,frame.origin)>=2.5:
                self.distant[j]=True

    def _observations(self,frame,perception,grid):
        now=frame.now
        self.memory={i:v for i,v in self.memory.items() if 0<=now-v[0]<self.cfg.memory_s}
        movers=[]
        self.encounters={i:v for i,v in self.encounters.items() if now-v[0]<6.}
        matched={m.track_id:m for m in perception.get("traffic_matches",())}
        observed={}
        for obj in perception["tracks"]:
            key=obj["id"]
            label=obj["label"]
            if label=="vehicle" and obj.get("motion")=="moving":
                self.memory.pop(key,None)
                if key in matched:
                    observed[key]=forecast(obj)[0]
                else:
                    movers.append((key,(*forecast(obj),1.)))
            elif (obj.get("confirmed",True) and not obj.get("partial") and not obj.get("missed_s")
                  and (label!="vehicle" or obj.get("motion")=="stationary")):
                r={"vehicle":2.57,"cone":.22,"barrier":obj.get("occupancy_radius_m",.85)}[label]
                pad=min(.6,float(obj.get("sigma_m",.35))*.6)
                self.memory[key]=(now,*obj["xy_m"],r+frame.width/2+.83+pad)
        for key,m in matched.items():
            xy,sigma=m.predict(now)
            # 将实测和环线预测作为同一次相遇，避免换号后重复加权或连续改道。
            movers.append((("route",m.loop.name,m.encounter),
                           (xy,observed.get(key,xy),sigma,m.confidence(now))))
        solids=np.array([v[1:] for v in self.memory.values()],float).reshape(-1,3)
        # 上游明确给出的禁行块也应改变全局走向。压缩为约 2 m 间隔的边界点。
        # 不将黄色地面、白线或仅有预测的车辆写进静态地图。
        if grid is not None:
            mask=grid==7
            if not perception["tracks"]:
                mask|=grid==4
            if mask.any():
                small=cv2.dilate(mask.astype(np.uint8),np.ones((11,11),np.uint8))[::10,::10]
                row,col=np.nonzero(small)
                xy=frame.world((CENTER-np.column_stack((row,col))*10)*RESOLUTION)
                solids=np.vstack((solids,np.column_stack((xy,np.full(len(xy),frame.width/2+1.35)))))
        if not perception.get("warnings"):
            # 仅累积确实经过且对应方向有新图的几何采样点，不推断 OCR 结果。
            rel=frame.local(self.points)
            distance=np.linalg.norm(rel,axis=1)
            view=np.rint(np.arctan2(rel[:,1],rel[:,0])/(math.pi/2)).astype(int)%4
            fresh=set(map(str,perception.get("fresh_cameras",())))
            visible=np.array([i in fresh for i in "0231"])[view]
            self.seen |= visible & (distance<=self.cfg.sight_m) & (distance>=2.4)
            if fresh:
                self._distant_views(frame,rel,distance,visible,grid)
        return solids,movers

    def _read_targets(self,frame,cars,perception):
        # 仅考虑前方仍能顺路经过的目标。驶过以后不为读号单独掉头。
        candidates=[c["center"] for c in cars if not c.get("report_id") or c.get("conflict")]
        for obj in perception["tracks"]:
            if (obj["label"]=="vehicle" and obj.get("motion")=="stationary"
                    and obj.get("confirmed") and not obj.get("partial") and not obj.get("missed_s")
                    and obj.get("sigma_m",math.inf)<=1.
                    and all(math.dist(obj["xy_m"],c["center"])>2.25 for c in cars)):
                candidates.append(obj["xy_m"])
        if not candidates:
            return ()
        xy=np.asarray(candidates,float)
        local=frame.local(xy)
        distance=np.linalg.norm(local,axis=1)
        return xy[(local[:,0]>0.) & (distance>=7.) & (distance<24.)]

    def update(self, frame, perception, grid=None, *, mission=None):
        now=frame.now
        solids,movers=self._observations(frame,perception,grid)
        if mission is not None:
            override=mission.guide(self,frame,perception,solids,movers)
            if override is not None:
                return override
        reason="follow"
        stuck=self.blocked_since is not None and now-self.blocked_since>1.4
        if self.seen.all():
            return self._result("complete",None)
        cars=mission.cars if mission is not None else ()
        marks={c["mark"] for c in cars}
        progress=(int(self.seen.sum()),len(cars),sum(bool(c.get("report_id")) for c in cars))
        if self._progress!=progress:
            self.last_gain=now
            self._progress=progress
        pending=~self.seen
        if self.path is None:
            reason="initial"
        else:
            line=self.path[self.index:self.index+26]
            d=np.linalg.norm(line-frame.origin,axis=1)
            shift=int(d.argmin())
            self.index+=shift
            if shift>0:
                self.last_progress=now
            line=self.path[self.index:self.index+47:2]
            elapsed=now-self.replanned
            if len(line)<=2 or d.min()>5.:
                reason="unvisited" if len(line)<=2 else "deviation"
            elif (stuck or now-self.last_progress>4.) and elapsed>=2.:
                reason="stalled"
            elif elapsed>=1. and len(solids):
                ahead=line[3:]
                margin=np.sqrt(_nearest(solids,ahead))-solids[:,2]
                if (margin<0.).any():
                    reason="obstacle"
            if movers and elapsed>=.55 and reason=="follow":
                # 在看到相遇的弯道之前就可改道。超过预测末端不再拿终点当静止障碍。
                line=self.path[self.index:self.index+81:2]
                eta=np.arange(len(line))/max(frame.speed,2.6)
                idx=np.minimum(len(TIMES)-1,np.rint(eta/TIMES[1]).astype(int))
                for key,(pred,straight,sigma,weight) in movers:
                    route_match=isinstance(key,tuple)
                    if (not route_match and elapsed<1.25) or weight<.12:
                        continue
                    dist=np.minimum(np.linalg.norm(line-pred[idx],axis=1),
                                    np.linalg.norm(line-straight[idx],axis=1))
                    # 已处理的同一辆车平行驶过时保持选定一侧。明显转向或接近仍可打断。
                    basis=pred if route_match else straight
                    vel=basis[5]-basis[0]
                    old=self.encounters.get(key)
                    if old is not None and now-old[0]<1.25:
                        # 第一次发现允许提前改道，随后给车辆时间完成转向。
                        # 同一来车弯中换号或改变切向时仍逐帧做局部碰撞检查。
                        continue
                    repeated=(old is not None and np.linalg.norm(old[1]-vel)<1.1)
                    near=(eta>=1.5)&(eta<=(TIMES[-1] if route_match else 6.))
                    if not near.any():
                        continue
                    gap=dist[near].min()
                    if repeated and gap>=old[2]-1.2:
                        continue
                    if np.any(near&(dist<4.7+np.minimum(1.5,sigma[idx])-(1.-weight))):
                        reason="traffic"
                        self.encounters[key]=(now,vel,gap)
                        break
            if cars and reason=="follow" and elapsed>=2. and frame.speed>.5:
                # 沿旧线有位移不代表巡检有进展。前方一段也无收益时，重新比较可行方向。
                ahead=self.path[self.index+4:self.index+47:4]
                if len(ahead):
                    if marks-self._planned_marks:
                        targets_xy=self._read_targets(frame,cars,perception)
                        if len(targets_xy) and (_nearest(targets_xy,ahead).min(axis=0)>8.2**2).any():
                            reason="sticker"
                        else:
                            self._planned_marks=marks
                    if (reason=="follow" and now-self.last_gain>1.8 and
                            _nearest(self.points[pending],ahead).min()>self.cfg.sight_m**2):
                        reason="no_gain"
        if reason!="follow":
            self._planned_marks=marks
            read_xy=self._read_targets(frame,cars,perception) if cars else ()
            # 通常保持连续扫过相邻区域。只有引导线开始空跑或即将错过读号位置时，
            # 才把已远观的空点排到盲区后面，防止在正常扫掠时拆散相邻的目标。
            refocus=reason in ("no_gain","sticker") or (bool(cars) and now-self.last_gain>1.8)
            if refocus:
                priority=pending & ~self.deferrable()
                if priority.any():
                    pending=priority
            proposed=survey(frame,self.points[pending],solids,[m for _,m in movers],self.cfg,
                            read_xy=read_xy,compact=refocus)
            if reason=="sticker":
                # 只为确实能多读到的近程目标改线。旧引导若更好就保留，避障重排不受限制。
                def opportunities(path):
                    d2=_nearest(read_xy,path[:49:2])
                    return ((d2>=4.8**2)&(d2<=8.2**2)).any(axis=0).sum()
                if opportunities(proposed)<=opportunities(self.path[self.index:]):
                    reason="follow"
            if reason!="follow":
                self.path=proposed
                self.revision+=1
                self.replanned=self.last_progress=now
                self.index=0
        line=self.path[self.index:self.index+52]
        if len(line)<44:
            # 尾段巡检以实际看到最后一个点为准。短引导线保持末切线，
            # 避免前视点突然变成停车目标。停车仍需独立确认。
            tail=line[-1]+np.arange(1,45-len(line))[:,None]*(line[-1]-line[-2])
            line=np.vstack((line,tail))
        return self._result(reason,line)

    def _result(self,reason,line):
        done=line is None
        limit=self.cfg.cruise_mps
        if not done:
            seg=np.diff(line,axis=0)
            heading=np.unwrap(np.arctan2(seg[:,1],seg[:,0]))
            curvature=np.abs(np.diff(heading))/.5
            if len(curvature):
                v2=1.5/np.maximum(.01,curvature)
                limit=min(limit,float(np.sqrt(np.min(v2+2.5*np.maximum(0.,np.arange(len(v2))*.5-2.)))))
        return dict(reason=reason,revision=self.revision,complete=done,
                    covered=int(self.seen.sum()),total=len(self.points),coverage=float(self.seen.mean()),
                    remaining_m=0. if done else (len(self.path)-1-self.index)*.5,
                    speed_limit_mps=round(limit,3),memory=len(self.memory),
                    path_xy=[] if done else line.round(5).tolist())

    def feedback(self,now,plan):
        if plan["status"]=="blocked" and not plan["debug"].get("sensor_gap"):
            if self.blocked_since is None:
                self.blocked_since=now
        else:
            self.blocked_since=None
