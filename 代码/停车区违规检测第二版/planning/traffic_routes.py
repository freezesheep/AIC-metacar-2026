"""历史相机拟合的环线。短时实测检查车身，待确认来车和长期外推仅给选路提示。"""
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path

import numpy as np

from .field import TIMES


@dataclass(frozen=True)
class Loop:
    name: str
    x: float
    y: float
    width: float
    height: float
    radius: float
    speed: float
    offset: float

    @property
    def length(self):
        return 2*(self.width+self.height-4*self.radius)+math.tau*self.radius

    def point(self, s):
        """左下圆角西侧切点为起点，沿顺时针方向按米采样。"""
        r=self.radius
        a,b=self.height-2*r,self.width-2*r
        u=np.mod(np.asarray(s,float),self.length)
        half=u>=self.length/2
        u=np.where(half,u-self.length/2,u)
        first=np.clip((u-a)/r,0.,math.pi/2)
        straight=np.clip(u-a-r*math.pi/2,0.,b)
        second=np.maximum(0.,(u-a-b)/r-math.pi/2)
        dx=r*(1.-np.cos(first)+np.sin(second))+straight
        dy=np.minimum(u,a)+r*(np.sin(first)+np.cos(second))
        return np.stack((self.x+np.where(half,self.width-dx,dx),
                         self.y+np.where(half,self.height-dy,dy)),axis=-1)


@dataclass(frozen=True)
class Match:
    loop: Loop
    track_id: int
    stamp: float
    station: float
    speed: float
    error: tuple
    sigma: float
    encounter: int
    measured_speed: float
    source: str = "observed"

    def confidence(self, now):
        if self.source=="memory":
            # 已用持续运动校准过的轨迹，在跨越一个停车区后仍需有足够权重。
            return .80*max(0.,1.-((now-self.stamp)/TrafficRoutes.memory_s)**3)
        return .78 if self.source=="approach" else 1.

    def separation(self, other, now):
        if self.loop!=other.loop:
            return math.inf
        a=self.station+(now-self.stamp)*self.speed
        b=other.station+(now-other.stamp)*other.speed
        return abs(math.remainder(a-b,self.loop.length))

    def predict(self, now):
        age=now-self.stamp
        dt=TIMES+age
        if self.source=="memory":
            # 长时外推从多帧校准的进度出发，不能把最后一帧速度噪声积分几十秒。
            xy=self.loop.point(self.station+self.speed*dt)
            return xy,self.sigma+.12*age+.20*TIMES
        # 实测位置是起点。随着时间推进，逐渐消除投影横向误差。
        phase=math.remainder(self.loop.offset+self.loop.speed*self.stamp-self.station,
                             self.loop.length)
        # 只有时钟和视觉在约一秒行程内相符才逐渐引入周期信息。
        weight=.60*min(1.,max(0.,(3.-abs(phase))/1.5))*(1.-np.exp(-dt/1.3))
        station=self.station+self.speed*dt+weight*(phase+(self.loop.speed-self.speed)*dt)
        xy=self.loop.point(station)
        xy+=np.exp(-dt[:,None]/1.6)*self.error
        sigma=self.sigma+.24*dt+.45*age
        return xy,sigma


class TrafficRoutes:
    """只有本轮连续运动证据能建立可跨长遮挡的路线记忆。"""
    coast_s=1.20
    memory_s=24.

    def __init__(self, regions):
        self._clear()
        self.paths=[]
        self.scene=None
        # 坐标是历史实测世界坐标。场地位置、尺寸、朝向改变后不再适用。
        geometry=sorted((r["type"],r["pos_x"],r["pos_y"],r["length"],r["width"],r.get("ori_z",0.))
                        for r in regions if r.get("type") in (0,1))
        if len(geometry)!=2 or not np.allclose(geometry,[(0,26.2,0.,30.,6.,0.),
                                                        (1,26.2,26.1,40.,40.,0.)],atol=.01):
            return
        path=Path(__file__).with_name("traffic_routes.json")
        if not path.is_file():
            return
        data=json.loads(path.read_text(encoding="utf-8"))
        self.scene=data["scene"]
        for params in data["loops"]:
            loop=Loop(**params)
            s=np.arange(0.,loop.length,.10)
            xy=loop.point(s)
            tangent=(loop.point(s+.1)-loop.point(s-.1))/.2
            self.paths.append((loop,s,xy,tangent))

    def _clear(self):
        self.parking_loops={}
        self.last=None
        self.clear_motion()

    def clear_motion(self):
        """缺帧后丢弃过期的运动状态，但保留本场已观测到的通行路线。"""
        self.active=[]
        self.recent={}
        self.evidence={}
        self.memory={}

    def _approach(self, obj, now, pos, sigma):
        """限于规划的试探性速度。短窗口需要上游线索，长窗口需连贯位移。"""
        if (obj.get("motion")!="unknown" or sigma>1.5
                or obj.get("confidence",1.)<.55):
            return None
        history=self.recent.setdefault(obj["id"],[])
        if not history or now>history[-1][0]:
            history.append((now,pos,sigma))
        if len(history)<2:
            # 规划线程可能跳过第一帧。上游的暂定速度已经过多帧位移检查。
            v=obj.get("tentative_vxy_mps")
            if v is not None and obj.get("full_hits",0)>=2 and obj.get("age_s",0.)>=.18:
                return np.asarray(v)
            return None
        stamp,start,noise=history[0]
        dt=now-stamp
        delta=pos-start
        travel=math.hypot(*delta)
        v=obj.get("tentative_vxy_mps")
        if (v is not None and dt>=.15 and travel>.65 and np.dot(v,delta)>0.):
            return np.asarray(v)
        if (len(history)<3 or dt<.45 or travel<max(.85,.68*math.hypot(noise,sigma))
                or (pos-history[-2][1])@delta<-.2*travel):
            return None
        return delta/dt

    def _match(self, obj, now):
        pos=np.array(obj["xy_m"])
        sigma=float(obj.get("sigma_m",.5))
        if not obj.get("confirmed") or not np.isfinite(pos).all() or not 0.<=sigma<=1.5:
            return None
        moving=obj.get("motion")=="moving"
        velocity=(np.asarray(obj.get("vxy_mps",(0.,0.))) if moving
                  else self._approach(obj,now,pos,sigma))
        if velocity is None:
            return None
        speed=math.hypot(*velocity)
        if not .8<=speed<=5.5:
            return None
        trusted=moving and 1.4<=speed<=4.6 and sigma<=1.45
        best=None
        for loop,s,xy,tangent in self.paths:
            dist2=(xy[:,0]-pos[0])**2+(xy[:,1]-pos[1])**2
            i=int(dist2.argmin())
            distance=math.sqrt(dist2[i])
            cosine=float(velocity@tangent[i])/speed
            if distance>1.65 or cosine<.60:
                continue
            # 始终先投影至真实观测，时钟不能把另一条路上的车辆拉回环线。
            phase=math.remainder(loop.offset+loop.speed*now-s[i],loop.length)
            if not trusted and (cosine<.78 or distance>1.25 or
                                (abs(phase)>5.5 and not moving)):
                continue
            score=distance+1.5*(1.-cosine)+.03*min(abs(phase),4.)
            if best is None or score<best[0]:
                v=loop.speed+.30*(speed-loop.speed) if trusted else loop.speed
                best=score,Match(loop,obj["id"],now,float(s[i]),v,tuple(pos-xy[i]),
                                 max(.35,sigma)+.25*distance,obj["id"],speed,
                                 "observed" if trusted else "approach")
        return best[1] if best else None

    def _remember(self, m):
        """用最近一段实测弧长估计进度，屏蔽单帧误匹配和可能的静止投影漂移。"""
        key=(m.loop.name,m.encounter)
        group=self.evidence.setdefault(key,[])
        if not group or m.stamp>group[-1].stamp:
            group.append(m)
        if len(group)<4 or m.stamp-group[0].stamp<.75:
            return
        loop=m.loop
        dt=np.array([q.stamp-group[0].stamp for q in group])
        ds=np.array([math.remainder(q.station-group[0].station,loop.length) for q in group])
        slope=float(np.dot(dt-dt.mean(),ds-ds.mean())/np.sum((dt-dt.mean())**2))
        if not .6*loop.speed<slope<1.45*loop.speed or np.std(ds-slope*dt)>.72:
            self.memory.pop(key,None)
            return
        # 整场禁停需比短时外推更强的证据。保留路线几何，不保留目标位置或相位。
        if len(group)>=6 and dt[-1]>=1.5 and ds[-1]>=4.:
            self.parking_loops[loop.name]=loop
        # 若整段都慢于或快于标称值且证据持续，速度偏差也会进入外推。
        speed=loop.speed
        values=np.array([q.measured_speed for q in group])
        # 弯前几帧加速或框底漂移不能变成整段遮挡期的匀速偏差。
        consistent=np.mean((values-speed)*np.sign(slope-speed)>.15)>=.75
        if (dt[-1]>=2. and consistent and abs(slope-speed)>.30 and abs(np.median(values)-slope)<.22
                and np.std(ds-slope*dt)<.32):
            speed+=.8*(slope-speed)
        station=group[0].station+float(np.median(ds+speed*(dt[-1]-dt)))
        phase=math.remainder(loop.offset+loop.speed*m.stamp-station,loop.length)
        if abs(phase)<2. and speed==loop.speed:
            station+=.55*phase
        self.memory[key]=replace(m,source="memory",speed=speed,station=station,error=(0.,0.))

    def _contradicted(self, obj, previous):
        """弯道处投影偏出中心线一两米很常见。区分不够精确与明确驶离。"""
        if not obj.get("confirmed"):
            return False
        if obj.get("motion")=="stationary":
            return True
        if obj.get("motion")!="moving" or obj.get("sigma_m",.5)>1.5:
            return False
        for loop,_,xy,tangent in self.paths:
            if loop==previous.loop:
                x,y=obj["xy_m"]
                d2=(xy[:,0]-x)**2+(xy[:,1]-y)**2
                i=int(d2.argmin())
                return d2[i]>3.**2 or tangent[i]@obj["vxy_mps"]<.3
        return True

    def update(self, scene, now, perception):
        if scene!=self.scene or not self.paths:
            self._clear()
            return ()
        if self.last is not None and now<self.last:
            self._clear()
        self.last=now
        if perception.get("warnings"):
            self.clear_motion()
            return ()
        self.recent={k:[q for q in v if now-q[0]<=1.65] for k,v in self.recent.items()
                     if now-v[-1][0]<=.8}
        self.evidence={k:[q for q in v if now-q.stamp<=9.] for k,v in self.evidence.items()
                       if now-v[-1].stamp<=self.coast_s}
        self.memory={k:m for k,m in self.memory.items() if now-m.stamp<self.memory_s}
        old=[m for m in self.active if 0.<=now-m.stamp<=self.coast_s]
        fresh={o["id"]:o for o in perception["tracks"] if o["label"]=="vehicle"
               and not o.get("partial") and not o.get("missed_s")}
        matches=[]
        for obj in fresh.values():
            m=self._match(obj,now)
            # 可靠反证立即撤销同一目标的外推。运动尚未确认时仍可保留历史线索。
            if obj.get("motion")!="unknown":
                self.recent.pop(obj["id"],None)
                prior={(q.loop.name,q.encounter) for q in old if q.track_id==obj["id"]}
                for key,q in list(self.memory.items()):
                    if ((q.track_id==obj["id"] or key in prior) and
                            (q.loop!=m.loop if m else self._contradicted(obj,q))):
                        self.memory.pop(key)
                        self.evidence.pop(key,None)
            if m is None:
                continue
            # 镜头切换可以换号。沿环线连续才视作同一次相遇，不能合并同环远处另一台车。
            prev=min(old,key=lambda q:m.separation(q,now),default=None)
            if prev is not None and m.separation(prev,now)<3.:
                m=replace(m,encounter=prev.encounter)
            else:
                # 长遮挡后可能换号。相同方向、同环且与旧进度接近才接续。
                prev=min(self.memory.values(),key=lambda q:m.separation(q,now),default=None)
                if prev is not None and m.separation(prev,now)<min(5.8,2.5+.24*(now-prev.stamp)):
                    m=replace(m,encounter=prev.encounter)
            matches.append(m)
        # 新帧已重新定位的目标不再保留同编号的旧进度。
        updated={q.track_id for q in matches}
        for m in old:
            if (m.track_id not in fresh or (m.source=="approach"
                    and m.track_id not in updated
                    and fresh[m.track_id].get("motion")=="unknown"
                    and now-m.stamp<.45)):
                matches.append(m)
        self.active=[]
        for m in sorted(matches,key=lambda a:(-a.stamp,a.source!="observed",a.sigma)):
            # 只去除重复路线预测，原始视觉实体仍全部交给占用检查。
            if any(m.separation(q,now)<3. for q in self.active):
                continue
            self.active.append(m)
            key=(m.loop.name,m.encounter)
            if key in self.memory and self.memory[key].track_id!=m.track_id:
                self.memory[key]=replace(self.memory[key],track_id=m.track_id)
            if m.source=="observed" and m.stamp==now:
                self._remember(m)
        out=list(self.active)
        for key,m in self.memory.items():
            if any((q.loop.name,q.encounter)==key or m.track_id==q.track_id
                   or m.separation(q,now)<3. for q in self.active):
                continue
            out.append(m)
        return tuple(out)
