"""按同一世界时钟构建短时占用。局部坐标 x 向前，y 向左。"""
import math
from typing import NamedTuple

import cv2
import numpy as np

from fusion.geometry import CENTER, RESOLUTION, SIZE

DT = .20
STEPS = 30                  # 6 秒，含制动后备段
GUARD = 20                  # 最迟停车后再看 4 秒
TIMES = np.arange(STEPS + GUARD + 1) * DT
DISCS = 4
_ROW,_COL=np.indices((SIZE,SIZE))
_FORWARD=(CENTER-_ROW)*RESOLUTION
_LEFT=(CENTER-_COL)*RESOLUTION


def parking_visible(grid,frame):
    """车身周围四向必须有实际路面证据，车体标记与填补历史不能作为驻车证据。"""
    road=(grid>=1)&(grid<=3)
    for axis,other,extent,span in ((_FORWARD,_LEFT,frame.length/2,frame.width/2),
                                   (_LEFT,_FORWARD,frame.width/2,frame.length/2)):
        for sign in (-1.,1.):
            band=((sign*axis>extent+.25)&(sign*axis<extent+3.)&
                  (np.abs(other)<max(1.5,span+.6)))
            if not band.any() or np.count_nonzero(road&band)<.18*np.count_nonzero(band):
                return False
    return True


def pending_approach(frame, tracks, age=0.):
    """短时位移已表明追近，正式判动前只暂缓授权，不写入永久通道。"""
    for obj in tracks:
        velocity = obj.get("tentative_vxy_mps")
        if (velocity is None or obj.get("label") != "vehicle" or obj.get("motion") != "unknown"
                or not obj.get("confirmed") or obj.get("full_hits", 0) < 2
                or obj.get("missed_s", 0.) + age > .55):
            continue
        vx, vy = np.asarray(velocity) @ frame.rot
        speed = math.hypot(vx, vy)
        if not 1.1 <= speed <= 6.:
            continue
        x, y = frame.local(obj["xy_m"])
        x, y = x + age*vx, y + age*vy
        if x*vx + y*vy >= 0.:
            continue
        # 沿来车朝向投影车长和车宽，排除从旁边平行经过的车辆。
        length, width = obj.get("length_m", 4.82), obj.get("width_m", 2.18)
        reach = .5*(frame.length + (abs(vx)*length + abs(vy)*width)/speed) + .3
        span = .5*(frame.width + (abs(vx)*width + abs(vy)*length)/speed) + .3
        if any(abs(x+t*vx) < reach and abs(y+t*vy) < span for t in (0., .5, 1., 1.5, 2.)):
            return True
    return False


def pixels(xy):
    return np.rint(CENTER - xy[..., ::-1] / RESOLUTION).astype(np.int32)


class Frame:
    def __init__(self, sample):
        pose = sample["pose_gnss"]
        self.origin = np.array([pose["pos_x"], pose["pos_y"]], float)
        self.yaw = -math.radians(pose["ori_z"])
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.rot = np.array([[c,-s],[s,c]])
        car = sample["main_vehicle"]
        self.length = float(car.get("length",4.814))
        self.width = float(car.get("width",2.18))
        self.speed = abs(float(car.get("speed",0.)))
        self.now = float(sample["scene_status"]["used_time"])
        if (min(self.length,self.width)<=0 or
                not np.isfinite([*self.origin,self.yaw,self.length,self.width,self.speed,self.now]).all()):
            raise ValueError("主车位置、时刻、速度或尺寸无效")
        self.radius = math.hypot(.5*self.width, .5*self.length/DISCS)
        self.axial = self.length*((np.arange(DISCS)+.5)/DISCS-.5)

    def local(self, xy):
        return (np.asarray(xy)-self.origin) @ self.rot

    def world(self, xy):
        return np.asarray(xy) @ self.rot.T + self.origin


class Traffic:
    """只在有运动证据的目标上生成来车走廊。短时失联沿用最后一次运动观测。"""
    def __init__(self):
        self.memory = {}
        self.previous = {}
        self.continuations = {}
        self.passages = []

    def split(self, tracks, now):
        static, active = [], {}
        self.passages = [p for p in self.passages if 0.<=now-p[0]<=20.]
        self.memory = {k:v for k,v in self.memory.items() if 0 <= now-v[0] <= 1.65}
        self.previous = {k:v for k,v in self.previous.items() if 0 <= now-v[0] <= .65}
        self.continuations = {k:v for k,v in self.continuations.items() if 0 <= now-v[0] <= .85}
        for obj in tracks:
            k = obj["id"]
            if obj["label"] != "vehicle":
                static.append(obj)
                continue
            v = np.asarray(obj.get("vxy_mps",[0.,0.]),float)
            if obj.get("motion")=="moving" and math.hypot(*v)>.12:
                active[k]=obj
                # 换镜头、裁边时单帧的远期位置可能突跳。以相同绝对时刻比较，
                # 不能因一个更乐观的位置立刻放弃已有来车轨迹。
                if k in self.previous:
                    stamp,old=self.previous[k]
                    if (old.get("partial") or obj.get("partial") or old.get("cameras")!=obj.get("cameras")):
                        prev=forecast(old)[0]
                        curr=forecast(obj)[0]
                        j=round((now-stamp)/DT)
                        if math.dist(prev[8+j],curr[8])>1.65 and k not in self.continuations:
                            self.continuations[k]=(stamp,old)
                self.previous[k]=(now,obj)
                if not obj.get("partial") and obj.get("missed_s",0.)<=.001:
                    if k in self.memory and obj.get("confirmed",True):
                        when,prev=self.memory[k]
                        a,b=np.asarray(prev["xy_m"]),np.asarray(obj["xy_m"])
                        dt=now-when
                        # 仅保留已观测并有速度印证的走廊，绝不把远期预报写成永久禁区。
                        if (0.<dt<=.8 and (b-a)@v>0. and np.linalg.norm(b-a)<dt*6.+.55
                                and min(obj["sigma_m"],prev["sigma_m"])<1.):
                            self.passages.append((now,a,b,float(obj.get("width_m",2.18))))
                    self.memory[k]=(now,obj)
            elif obj.get("motion")=="stationary" and not obj.get("partial") and not obj.get("missed_s"):
                self.memory.pop(k,None)
                self.previous.pop(k,None)
                self.continuations.pop(k,None)
                static.append(obj)
            else:
                # 最新的不确定观测仍代表可能的实体，不能仅留下向前移动的虚影。
                static.append(obj)
        for k,(stamp,old) in self.previous.items():
            if k not in active and k not in self.continuations:
                self.continuations[k]=(stamp,old)
        for k,(stamp,old) in self.memory.items():
            if k in active:
                continue
            dt = now-stamp
            active[k]={**old,"xy_m":np.asarray(old["xy_m"])+dt*np.asarray(old["vxy_mps"]),
                       "sigma_m":old["sigma_m"]+.65*dt,"predictions":[],
                       "missed_s":dt,"partial":True}
        moving=list(active.values())
        for stamp,old in self.continuations.values():
            dt=now-stamp
            centers,_,sigma=forecast(old)
            def position(t):
                return [float(np.interp(t,TIMES,col)) for col in centers.T]
            # 遮挡只消耗预测时域，不把旧轨迹重新从零时刻外推。
            moving.append(dict(old,xy_m=position(dt),missed_s=dt,partial=True,continuation=True,
                               predictions=[dict(dt_s=t,xy_m=position(dt+t),
                                                 sigma_m=float(np.interp(dt+t,TIMES,sigma)))
                                            for t in (.5,1.,2.)]))
        return static, moving


class Crossings(NamedTuple):
    paths: list
    provisional: int
    lines: list
    passing: list


def crossing_paths(frame, tracks, exposed_ids=(), route_ids=()):
    """横穿车可能在到达本车通道前转入。转向假设只用于比较可行解。"""
    paths=[]
    provisional=0
    crossing_lines=[]
    passing=[]
    for obj in tracks:
        if obj["label"]!="vehicle" or obj.get("missed_s",0.)>.35:
            continue
        if obj.get("id") in exposed_ids:
            # 本车已在这辆来车的通道内，不能把暂时的横向分量解释为
            # “停在原地等横穿”。已测运动和路线占用仍逐时刻做车身检查。
            continue
        tentative=obj.get("motion")!="moving"
        velocity=obj.get("tentative_vxy_mps" if tentative else "vxy_mps")
        if velocity is None:
            continue
        speed=math.hypot(*velocity)
        if not 1.1<=speed<=6.:
            continue
        pos=frame.local(obj["xy_m"])
        heading=np.asarray(velocity)@frame.rot/speed
        along=-float(pos@heading)
        normal=np.array([-heading[1],heading[0]])
        across=-float(pos@normal)
        # 未知场地或偏离环线时也要比较迎面接近的暂定轨迹。按两车闭合速度
        # 估算交会位置，不把并行车、远离车辆或仅见一次的目标当成来车。
        if (tentative and obj.get("id") not in route_ids and obj.get("confirmed")
                and obj.get("full_hits",0)>=3 and obj.get("motion")=="unknown"
                and heading[0]<-.90 and pos[0]>0.):
            meet=pos[0]/(frame.speed-speed*heading[0])
            if meet<=6. and abs(pos[1]+meet*speed*heading[1])<3.6:
                paths.append(pos+TIMES[:,None]*speed*heading)
                provisional+=1
                continue
        if (pos[0]<1. or abs(across)>19. or along<.4
                or along>speed*6. or abs(heading[1])<.42):
            continue
        # 还在横穿通道外时，不能把“抢在对方前面穿过去”当作唯一出路。
        # 对方可能提速，主车也需要油刹响应时间。已在通道内时仍允许主动脱离。
        limit=max(7.5,5.+frame.speed*.7+frame.speed**2/3.8)
        if abs(heading[1])>.68 and across*normal[0]<0. and 3.7<abs(across)<limit:
            crossing_lines.append((-np.sign(across)*normal,abs(across),
                                   along/(speed+.75),(along+4.8)/max(.5,speed-.65)))
        # 远处近似垂直的横穿车方向只需偏几度，推算的通道就可能从车头前
        # 移到车身上。额外核对垂直穿越，不因这种晃动突然恢复给油。
        if (abs(heading[1])>.9 and heading[1]*pos[1]<0. and abs(pos[1])>5.
                and 3.7<pos[0]<limit and abs(across)<=3.7):
            crossing_lines.append((np.array([1.,0.]),pos[0],abs(pos[1])/(speed+.75),
                                   (abs(pos[1])+4.8)/max(.5,speed-.65)))
        if tentative:
            # 暂定运动只用于及早减速，不用两帧位置推断转弯方向。
            paths.append(pos+TIMES[:,None]*speed*heading)
            provisional+=1
            continue
        # 模拟立刻转入和再前进一小段后转入。四分之一圆后沿切线直行。
        # 真实的匀速、实测转弯和误差带仍由 SpaceTime 逐时刻硬检查。
        if abs(across)<3.:
            continue
        radius=4.8
        # 对方接近转弯入口时，优先从它身后通过。只在前向走廊确有交汇
        # 可能且我车来得及侧移时施加方向偏好，不能靠它覆盖实测碰撞约束。
        if (pos[0]>6. and abs(across)<17. and abs(heading[1])>.60
                and along<radius+speed*1.8 and pos[0]<6.+(speed+frame.speed)*2.6):
            passing.append(heading)
        travel=TIMES*min(6.,speed+min(.6,speed*.25))
        for delay in (0.,.9):
            start=speed*delay
            arc=np.clip(travel-start,0.,radius*math.pi/2)
            forward=np.minimum(travel,start)+radius*np.sin(arc/radius)
            side=radius*(1.-np.cos(arc/radius))+np.maximum(0.,travel-start-arc)
            paths.append(pos+forward[:,None]*heading+np.sign(across)*side[:,None]*normal)
    return Crossings(paths,provisional,crossing_lines,passing)


def forecast(track):
    """短时服从预测点，之后按末段切线衰减转向，另留匀速假设。"""
    pos = np.asarray(track["xy_m"],float)
    vel = np.asarray(track["vxy_mps"],float)
    sigma0 = max(.08,float(track.get("sigma_m",.5)))
    knots = [(0.,*pos,sigma0)]
    for p in track.get("predictions",[]):
        t = float(p["dt_s"])
        if t>knots[-1][0] and t<=TIMES[-1]:
            knots.append((t,*p["xy_m"],max(sigma0,float(p.get("sigma_m",sigma0+.65*t)))))
    a = np.asarray(knots,float)
    if not np.isfinite(a).all() or not np.isfinite(vel).all():
        raise ValueError("来车预测数据无效")
    straight = pos + TIMES[:,None]*vel
    xy = np.column_stack([np.interp(TIMES,a[:,0],a[:,i]) for i in (1,2)])
    tail = (a[-1,1:3]-a[-2,1:3])/(a[-1,0]-a[-2,0]) if len(a)>1 else vel
    past = np.maximum(0.,TIMES-a[-1,0])
    xy += past[:,None]*tail
    sigma = np.interp(TIMES,a[:,0],a[:,3]) + past*max(.48,min(1.4,track.get("velocity_sigma_mps",.65)))
    sigma = np.maximum.accumulate(np.maximum(sigma, sigma0+.24*TIMES))
    if track.get("partial") or track.get("missed_s",0.)>.2:
        sigma += .32
    return xy,straight,sigma


def polygons(xy, angle, half_l, half_w):
    c,s = np.cos(angle),np.sin(angle)
    u = np.column_stack((c,s))*np.broadcast_to(half_l,len(c))[:,None]
    v = np.column_stack((-s,c))*np.broadcast_to(half_w,len(c))[:,None]
    return pixels(xy[:,None,:]+np.stack([u+v,u-v,-u-v,-u+v],axis=1))


def fill(stack, polygons_, value):
    for layer,poly in zip(stack,polygons_):
        cv2.fillConvexPoly(layer,poly,value)


class SpaceTime:
    """layers[t,v,u] 的 1 为误差带，2 为来车占用，3 为静态障碍。"""
    def __init__(self, frame, road, static, movers, grid, passages=(), matches=(), *, parking_loops=()):
        self.frame = frame
        self.known = road["known"]
        self.paint = road["paint"]
        self.solid = road["forbidden"].astype(np.uint8)
        self.weak = np.zeros_like(self.solid)
        self.no_park = np.zeros_like(self.solid)
        if passages:
            pairs=pixels(frame.local([[a,b] for _,a,b,_ in passages]))
            for (a,b),(_,_,_,width) in zip(pairs,passages):
                cv2.line(self.no_park,tuple(a),tuple(b),1,math.ceil((width+.9)/RESOLUTION))
        # 本场验证过的环线只限制静止位置，仍允许行驶穿越，不创造不存在的移动实体。
        for loop in parking_loops:
            line=pixels(frame.local(loop.point(np.arange(0.,loop.length,1.))))
            cv2.polylines(self.no_park,[line],True,1,math.ceil((2.18+.9)/RESOLUTION))
        # 距离变换输出像素，车身覆盖圆半径为米。
        self.park_lane=(cv2.distanceTransform(1-self.no_park,cv2.DIST_L2,5)*RESOLUTION<=frame.radius+.15
                        if passages or parking_loops else np.zeros_like(self.no_park,dtype=bool))
        # 4 是融合模块确认的实体中心，5 已包含位置误差，不能再次当作整个实体膨胀。
        if not static and not movers:
            self.solid[grid==4] = 1
        for obj in static:
            label = obj["label"]
            sigma = max(0.,obj.get("sigma_m",.45))
            radius = {"cone":.22,"barrier":obj.get("occupancy_radius_m",.85),
                      "vehicle":2.57}[label]
            uv = tuple(pixels(frame.local(obj["xy_m"])))
            weak = not obj.get("confirmed",True) and (obj.get("partial") or obj.get("confidence",1.)<.52)
            pad = min(.55 if label=="vehicle" else .38,sigma*.60)
            cv2.circle(self.weak, uv, math.ceil((radius+pad+min(sigma,1.2))/RESOLUTION),1,-1)
            if weak and obj.get("missed_s",0.)>.25:
                continue
            if weak and obj.get("partial"):
                # 仅见图像边缘时投影代表可见近边，不能把整段护栏的半对角线
                # 向车内重复扩张。保留碰撞核心，外圈仍计入代价且不能批准驻车。
                radius={"vehicle":1.25,"barrier":.32,"cone":.22}[label]
                pad=.12
            cv2.circle(self.solid,uv,math.ceil((radius+pad)/RESOLUTION),1,-1)
        self.solid[[0,-1],:]=1
        self.solid[:,[0,-1]]=1
        self.static_distance = cv2.distanceTransform(1-self.solid,cv2.DIST_L2,5)*RESOLUTION
        self.weak_distance = cv2.distanceTransform(1-self.weak,cv2.DIST_L2,3)*RESOLUTION
        self.hazards=[]
        self.continuations=sum(bool(o.get("continuation")) for o in movers)
        shape=(len(TIMES),SIZE,SIZE)
        self.layers=np.zeros(shape,np.uint8)
        # 扩张后的层供主车车身覆盖圆中心直接查询。先绘制软代价，再绘制硬占用，避免覆盖。
        self.envelope=np.zeros(shape,np.uint8)
        items=[]
        # 保留实测转向与匀速两套占用。匹配成功时再逐时刻检查沿路线转弯的车身，
        # 包括停车后的后备时域。没有证据时不把整条环路画成禁区。
        self.route_paths=[]
        self.route_confidence=[]
        exposed_ids=set()
        branches=[(obj,forecast(obj)) for obj in movers]
        for m in matches:
            xy,sigma=m.predict(frame.now)
            local=frame.local(xy)
            self.route_paths.append(local)
            self.route_confidence.append(m.confidence(frame.now))
            if m.source!="observed":
                # 待确认和长遮挡只影响选路，不添加虚构车身、不撤销横穿约束。
                continue
            # 仅在未来六秒内来车中心线会扫过当前车身时取消该车的等待偏好。
            # 其他来车的横穿约束不受影响。
            d=local[:STEPS+1]
            dx=np.maximum(np.abs(d[:,0])-frame.length/2,0.)
            dy=np.maximum(np.abs(d[:,1])-frame.width/2,0.)
            if np.min(dx*dx+dy*dy)<1.1**2:
                exposed_ids.add(m.track_id)
            branches.append((dict(id=m.track_id,route=m.loop.name,missed_s=frame.now-m.stamp),
                             (xy,xy,sigma)))
        self.crossings=crossing_paths(frame,static+movers,exposed_ids,
                                      {m.track_id for m in matches if m.source!="memory"})
        for obj,(xy,line,sigma) in branches:
            length=float(obj.get("length_m",4.82))
            width=float(obj.get("width_m",2.18))
            for j,centers in enumerate((xy,line)):
                if j and (xy is line or np.max(np.abs(xy-line))<.14):
                    continue
                vel=np.gradient(centers,DT,axis=0)
                speed=np.linalg.norm(vel,axis=1)
                yaw=np.arctan2(vel[:,1],vel[:,0])
                for k in np.flatnonzero(speed<.1):
                    yaw[k]=yaw[k-1] if k else math.atan2(*obj.get("vxy_mps",(0.,0.))[::-1])
                if not j:
                    self.hazards.append(dict(id=obj["id"],length_m=length,width_m=width,
                        coast=bool(obj.get("partial") or obj.get("missed_s")),
                        points=[dict(t_s=round(float(t),2),xy_m=p.round(3).tolist(),
                                     sigma_m=round(float(e),3),yaw_rad=round(float(a),5))
                                for t,p,e,a in zip(TIMES,xy,sigma,yaw)]))
                    if "route" in obj:
                        self.hazards[-1]["route"]=obj["route"]
                # 长轴按速度补半个时间步，侧向由误差和转向扩展，远期不把整个场地封死。
                reach=.5*length + .5*DT*speed + .12
                side=.5*width+.12
                zone={}
                self.hazards[-1].setdefault("zones",[]).append(zone)
                items.append((frame.local(centers),yaw-frame.yaw,reach,side,sigma,zone))
        self.bodies=items
        for value,along,lateral,cap in ((1,.95,.63,2.45),(2,.49,.30,1.14),(3,.14,.12,.40)):
            for xy,yaw,reach,side,sigma,zone in items:
                hl = reach + np.minimum(along*sigma,cap*1.6)
                hw = side + np.minimum(lateral*sigma,cap)
                if value<3:
                    footprint=polygons(xy,yaw,hl,hw)
                    zone["hard" if value==2 else "soft"]=frame.world(
                        (CENTER-footprint[...,::-1])*RESOLUTION).round(3).tolist()
                    fill(self.layers,footprint,value)
                r=frame.radius+.15
                # 圆与矩形的闵可夫斯基和，四角使用外切八边形，避免过度封死转弯空间。
                cut=(2.-math.sqrt(2.))*r
                u=np.column_stack((np.cos(yaw),np.sin(yaw)))
                v=np.column_stack((-np.sin(yaw),np.cos(yaw)))
                a,b=u*(hl+r)[:,None],v*(hw+r)[:,None]
                corners=np.stack((a+b-cut*v,a+b-cut*u,b-a+cut*u,b-a-cut*v,
                                  -a-b+cut*v,-a-b+cut*u,a-b-cut*u,a-b+cut*v),axis=1)
                fill(self.envelope,pixels(xy[:,None,:]+corners),value)
        self.layers[:,self.solid!=0]=3
        self.future=None
        if items:
            # 逐层逆推，同一帧内的像素连续访问，保持 future 与 envelope 的寻址一致。
            self.future=np.empty_like(self.envelope)
            self.future[-1]=self.envelope[-1]
            for j in range(len(TIMES)-2,-1,-1):
                np.maximum(self.future[j+1],self.envelope[j],out=self.future[j])

    def exact_escape(self,x,y,heading,speed,indices):
        """仅在栅格无解时用分离轴复核。四个覆盖圆在斜向接近时会多占用角落空间。"""
        safe=indices
        for centers,angles,reach,side,sigma,_ in self.bodies:
            if not len(safe):
                break
            # 刹停后位置一直保持到最后一层，不能只检查行驶时段。
            j=np.minimum(np.arange(len(TIMES)),STEPS)
            a=heading[safe][:,j]
            dx=x[safe][:,j]-centers[:,0]
            dy=y[safe][:,j]-centers[:,1]
            # 两车各自的扫掠距离计入纵向，侧向留出转向扫掠及投影误差。
            velocity=speed[safe][:,j]
            l=.5*self.frame.length+.5*DT*velocity+.10
            w=.5*self.frame.width+.13
            hl=reach+np.minimum(.64,.14*sigma)
            hw=side+np.minimum(.40,.12*sigma)
            c,s=np.cos(a),np.sin(a)
            u,v=np.cos(angles),np.sin(angles)
            dot=np.abs(c*u+s*v)
            cross=np.abs(c*v-s*u)
            separated=((np.abs(c*dx+s*dy)>l+dot*hl+cross*hw) |
                       (np.abs(c*dy-s*dx)>w+cross*hl+dot*hw) |
                       (np.abs(u*dx+v*dy)>hl+dot*l+cross*w) |
                       (np.abs(u*dy-v*dx)>hw+cross*l+dot*w))
            safe=safe[separated.all(axis=1)]
        return safe

    def overlay(self):
        out=np.full((SIZE,SIZE,3),(39,31,23),np.uint8)
        out[self.known]=(82,72,57)
        out[self.paint>0]=(73,116,150)
        out[self.paint>.45]=(160,158,147)
        out[self.no_park>0]=(102,76,105)
        out[self.weak>0]=(87,73,96)
        out[self.solid>0]=(75,84,218)
        return out
