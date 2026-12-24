"""向前行驶的有限时域轨迹格。所有动作同时搜索转向、速度和停车时机。"""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .field import DT, TIMES, STEPS, CENTER, SIZE, RESOLUTION


@dataclass(frozen=True)
class Tuning:
    cruise_mps: float = 2.70
    max_speed_mps: float = 3.10
    accel_mps2: float = 1.45
    brake_mps2: float = 1.90
    max_lateral_mps2: float = 1.85
    radius_m: float = 5.5
    curvature_rate: float = .32
    park_confirm_s: float = 1.0
    axle_offset_m: float = 0.0       # 沿用旧回放的点模型时为零
    brake_delay_s: float = 0.0
    realtime: bool = False

    def __post_init__(self):
        if not isinstance(self.realtime, bool):
            raise ValueError("实时规划开关应为布尔值")
        if (not all(math.isfinite(x) and (x>=0 if name in ("axle_offset_m","brake_delay_s") else x>0)
                    for name,x in vars(self).items() if name!="realtime")):
            raise ValueError("规划参数必须为正且有限")
        if self.cruise_mps > self.max_speed_mps:
            raise ValueError("巡航速度超过上限")


T = TIMES[:STEPS+1]


def rollouts(frame, cfg, initial, bearing, previous=None, reference=None, mode="full"):
    # 相同转向幅度下尝试不同的回正距离和反打角，不要求车道线或固定车道宽度。
    # 简单路况只减少相似转向和速度的组合，左右方向、跟线、旧轨迹与完整制动尾段均保留。
    if mode=="launch":
        strengths,turns,returns=(.53,1.),(4.5,6.3),(2.,4.6)
    elif mode=="cruise":
        strengths,turns,returns=(.26,.53,1.),(2.8,4.5,6.3),(1.,3.4,5.2)
    else:
        strengths,turns=(.26,.53,.78,1.),(2.8,4.5,6.3)
        returns=(.1,1.,2.,2.7,3.4,4.,4.6,5.2,5.8,6.5)
    curves = [(0.,1.,0.)]
    for side in (-1.,1.):
        for strength in strengths:
            curves.append((side*strength,15.,0.))
            for length in turns:
                for counter in (-1.,0.):
                    curves.append((side*strength,length,counter))
    curves.append((np.clip(2.*math.sin(bearing)*cfg.radius_m/8.,-1.,1.),6.,0.))
    straight_count=len(curves)
    # 可在任意航向接续一次变道。用反打、回正两个独立阶段控制出弯角。
    for side in (-1.,1.):
        for length in returns:
            curves.append((side,length,0.))
    # 末段全部保留可制动到零的后备路径。停车、侧移后停车与等待再出发同时比较。
    # 直道使用直道限速。每一步的可用曲率仍受横向加速度限制。
    vmax = cfg.max_speed_mps
    cruise=min(vmax,cfg.cruise_mps)
    stop_at=max(.2, T[-1]-math.ceil(vmax/(DT*cfg.brake_mps2))*DT)
    targets=(cruise,vmax,.75*cruise,.48*cruise,.25*cruise)
    if mode=="launch":
        targets=(cruise,.75*cruise,.48*cruise,.25*cruise)
    stops=(0.,1.2,2.4) if mode!="full" else (0.,.6,1.2,1.8,2.4,3.0,3.6)
    profiles = [(v,stop_at,0.) for v in targets]
    profiles += [(vmax,min(s,stop_at),0.) for s in stops]
    if mode=="full":
        profiles += [(cruise,stop_at,wait) for wait in (1.2,2.4)]
    target,cutoff,wait = np.asarray(profiles).T
    speeds=np.empty((len(target),len(T)))
    speeds[:,0]=frame.speed
    for j,t in enumerate(T[:-1]):
        demand=np.where((t>=cutoff-1e-6)|(t<wait-1e-6),0.,target)
        speeds[:,j+1]=speeds[:,j]+np.clip(demand-speeds[:,j],-cfg.brake_mps2*DT,cfg.accel_mps2*DT)
    velocity=np.repeat(speeds,len(curves),axis=0)
    ds=(velocity[:,1:]+velocity[:,:-1])*(DT*.5)
    s=np.cumsum(ds,axis=1)
    mid=s-ds*.5
    strength,length,counter=np.tile(np.asarray(curves),(len(target),1)).T[:,:,None]
    requested=strength/cfg.radius_m*np.where(mid<length,1.,np.where(mid<2.*length,counter,0.))
    return_phase=(np.arange(len(velocity))%len(curves)>=straight_count)[:,None] & (mid>=length)
    target_yaw=np.clip(bearing,-1.,1.)
    if previous is not None:
        tail_v,tail_k=previous
        # 旧的后半段也必须在新位置、速度和最新障碍下重建并重新通过全部检查。
        v=np.empty(len(T))
        v[0]=frame.speed
        for j in range(STEPS):
            v[j+1]=v[j]+np.clip(tail_v[j+1]-v[j],-cfg.brake_mps2*DT,cfg.accel_mps2*DT)
        n=len(target)
        vextra=np.vstack((v,speeds))
        velocity=np.vstack((velocity,vextra))
        ds=np.vstack((ds,(vextra[:,1:]+vextra[:,:-1])*(DT*.5)))
        requested=np.vstack((requested,np.broadcast_to(tail_k,(n+1,STEPS))))
        return_phase=np.vstack((return_phase,np.zeros((n+1,STEPS),bool)))
    if reference is not None:
        # 为每种速度额外生成一条按行驶里程跟随全局曲线的轨迹。横向偏差和
        # 航向误差由后轴纯追踪逐步消除。其余自由转向候选保留用于临时避让。
        n=len(speeds)
        ds_ref=(speeds[:,1:]+speeds[:,:-1])*(DT*.5)
        preview=3.6+.26*speeds[:,:-1]
        station=np.cumsum(ds_ref,axis=1)-ds_ref+preview
        r_s,rx,ry=reference.T
        fx=np.interp(station,r_s,rx)
        fy=np.interp(station,r_s,ry)
        px=np.full(n,-cfg.axle_offset_m)
        py=np.zeros(n)
        velocity=np.vstack((velocity,speeds))
        ds=np.vstack((ds,ds_ref))
        requested=np.vstack((requested,np.zeros_like(ds_ref)))
        return_phase=np.vstack((return_phase,np.zeros_like(ds_ref,dtype=bool)))
    steering = np.zeros_like(requested)
    prev=np.full(len(velocity),initial)
    heading=np.zeros_like(prev)
    rate=cfg.curvature_rate*DT
    for j in range(STEPS):
        # 计入方向盘回正还需要的距离，避免已经侧移后反复左右摆动。
        error=target_yaw-heading-.5*prev*np.abs(prev)*velocity[:,j]/cfg.curvature_rate
        control=np.clip(error/np.maximum(.4,ds[:,j]*1.25),-1./cfg.radius_m,1./cfg.radius_m)
        requested[:,j]=np.where(return_phase[:,j],control,requested[:,j])
        if reference is not None:
            dx,dy=fx[:,j]-px,fy[:,j]-py
            left=dy*np.cos(heading[-n:])-dx*np.sin(heading[-n:])
            pp=2.*left/np.maximum(4.,dx*dx+dy*dy)
            requested[-n:,j]=np.clip(pp,-1./cfg.radius_m,1./cfg.radius_m)
        k=prev+np.clip(requested[:,j]-prev,-rate,rate)
        limit=cfg.max_lateral_mps2/np.maximum(1.,np.maximum(velocity[:,j],velocity[:,j+1])**2)
        prev=steering[:,j]=np.clip(k,-limit,limit)
        if reference is not None:
            angle=heading[-n:]+.5*ds_ref[:,j]*prev[-n:]
            px+=ds_ref[:,j]*np.cos(angle)
            py+=ds_ref[:,j]*np.sin(angle)
        heading+=ds[:,j]*prev
    turn=steering*ds
    yaw=np.cumsum(turn,axis=1)
    psi=yaw-turn*.5
    def zero_start(a):
        return np.column_stack((np.zeros(len(a)), a))
    x=zero_start(np.cumsum(ds*np.cos(psi),axis=1))
    y=zero_start(np.cumsum(ds*np.sin(psi),axis=1))
    if cfg.axle_offset_m:
        x[:,1:]+=cfg.axle_offset_m*(np.cos(yaw)-1.)
        y[:,1:]+=cfg.axle_offset_m*np.sin(yaw)
    return x,y,zero_start(yaw),velocity,steering


def _mode(field,cfg,park,reference):
    """引导线仅用于预判搜索规模。是否安全仍由逐点车身和时空占用检查决定。"""
    if (not cfg.realtime or park or reference is None or field.crossings.paths
            or field.crossings.lines or field.route_paths):
        return "full"
    frame=field.frame
    # 预查车体到刹停点以外的引导线。来车可能从侧后进入，当前车体也要检查。
    stop=frame.speed*cfg.brake_delay_s+frame.speed**2/(2.*cfg.brake_mps2)
    station=np.arange(0.,min(reference[-1,0],max(8.,stop+frame.length)),.4)
    arc,rx,ry=reference.T
    x=np.r_[frame.axial,np.interp(station,arc,rx)]
    y=np.r_[np.zeros_like(frame.axial),np.interp(station,arc,ry)]
    u=np.rint(CENTER-y/RESOLUTION).astype(int).clip(0,SIZE-1)
    v=np.rint(CENTER-x/RESOLUTION).astype(int).clip(0,SIZE-1)
    if ((field.static_distance[v,u] < frame.radius+.65).any()
            or (field.future is not None and field.future[0,v,u].any())
            or field.park_lane[v,u].any()):
        return "full"
    return "launch" if frame.speed<.75 else "cruise"


def search(field,cfg,initial,goal,park,previous=None,reference=None):
    mode=_mode(field,cfg,park,reference)
    path,metrics=_search(field,cfg,initial,goal,park,previous,reference,mode)
    if mode!="full" and (not path or not metrics.get("following_route")
                         or metrics["collision_reject"] or metrics["stop_reject"]
                         or metrics["uncertain_at_rest"] or metrics["soft_overlap"]
                         or path[2]["speed_mps"]<max(.1,field.frame.speed-.3)):
        # 不能凭稀疏搜索判定无路、让行或降低余量。从当前同一帧重新比较所有候选。
        path,metrics=_search(field,cfg,initial,goal,park,previous,reference,"full")
        mode="fallback"
    metrics["search_mode"]=mode
    return path,metrics


def _search(field,cfg,initial,goal,park,previous,reference,mode):
    frame=field.frame
    bearing=math.atan2(goal[1],goal[0])
    x,y,yaw,speed,steer=rollouts(frame,cfg,initial,bearing,previous,reference,mode)
    # 以当前车速、曲率继续行驶时的风险。发生冲突时，在搜索中优先选择早回正的动作。
    turn_conflict=False
    if field.future is not None and abs(initial)>.04 and frame.speed>.25:
        t=T[T<=4.]
        angle=initial*frame.speed*t[:,None]
        px=np.sin(angle)/initial+np.cos(angle)*(frame.axial+cfg.axle_offset_m)-cfg.axle_offset_m
        py=(1.-np.cos(angle))/initial+np.sin(angle)*(frame.axial+cfg.axle_offset_m)
        cu=np.rint(CENTER-py/RESOLUTION).astype(int).clip(0,SIZE-1)
        cv=np.rint(CENTER-px/RESOLUTION).astype(int).clip(0,SIZE-1)
        turn_conflict=bool(field.envelope[np.arange(len(t))[:,None],cv,cu].any())
    # 四个圆覆盖整台矩形车身，各圆的中心都随航向转动，不能只查主车中心。
    u=np.rint(CENTER-(y[...,None]+np.sin(yaw)[...,None]*frame.axial)/RESOLUTION).astype(np.int32)
    v=np.rint(CENTER-(x[...,None]+np.cos(yaw)[...,None]*frame.axial)/RESOLUTION).astype(np.int32)
    u.clip(0,SIZE-1,out=u)
    v.clip(0,SIZE-1,out=v)
    index=v.astype(np.intp)*SIZE+u
    gap=field.static_distance.ravel()[index]-frame.radius
    # 像素舍入和两次采样之间的前进、旋转均留余量。
    clearance=gap.min(axis=(1,2))
    fixed_ok=clearance>.29
    weak=field.weak_distance.ravel()[index]
    parked=speed[:,-1]<.01
    # 栅格空白不是可通行路面。仅允许跨过有周围地面支持的窄盲带。
    known=field.known
    unknown=cv2.distanceTransform((~known).astype(np.uint8),cv2.DIST_L2,3)*RESOLUTION
    blind=unknown.ravel()[index]
    seen_ok=(blind.max(axis=(1,2))<1.35) & (known.ravel()[index].mean(axis=(1,2))>.50)
    stop_now=False
    must_leave=False
    conflict=np.zeros(len(x),bool)
    waiting=np.zeros(len(x),bool)
    risk=np.zeros(len(x))
    core=np.zeros(len(x),bool)
    protected=np.zeros(len(x),bool)
    if field.future is not None:
        space_time=index+np.arange(len(T))[None,:,None]*(SIZE*SIZE)
        danger=field.envelope.ravel()[space_time]
        conflict=(danger>=2).any(axis=(1,2))
        core=(danger>=3).any(axis=(1,2))
        risk=(danger>=1).mean(axis=(1,2))+5.*(danger==2).mean(axis=(1,2))
        # 在任何计划静止时刻，检查从那时到预报末尾的所有占用，包括软误差带。
        swept=field.future.ravel()[space_time].max(axis=2)
        stop_now=bool(swept[0,0])
        must_leave=bool(swept[0,0]>=2)
        stopped=(speed<.18)
        # 原本就静止时允许立即起步脱离。等待一拍或制动到零必须检查停留位置。
        stopped[:,0]=False
        waiting=(stopped & (swept>0)).any(axis=1)
        protected=(stopped & (swept>=2)).any(axis=1)
    lane_block=np.zeros(len(x),bool)
    if field.no_park.any():
        lane=field.park_lane.ravel()[index].any(axis=2)
        # 巡检期间的真实等待也避开旧车辙。仅为刹停后备而添加的远期尾段另行核查来车。
        limit=len(T) if park else int(2./DT)+1
        stop_now=stop_now or bool(lane[0,0])
        must_leave=must_leave or bool(lane[0,0])
        lane_block=((speed[:,1:limit]<.18)&lane[:,1:limit]).any(axis=1)
        waiting |= lane_block
        protected |= lane_block
    # 以额外滑行距离再检查制动后备终点，防止将理想刹停点贴着障碍选取。
    delay_unsafe=np.zeros(len(x),bool)
    if cfg.brake_delay_s:
        extension=(cfg.brake_delay_s*speed.max(axis=1))[:,None]
        last=frame.axial+extension
        bx=x[:,-1,None]+last*np.cos(yaw[:,-1,None])
        by=y[:,-1,None]+last*np.sin(yaw[:,-1,None])
        bu=np.rint(CENTER-by/RESOLUTION).astype(int).clip(0,SIZE-1)
        bv=np.rint(CENTER-bx/RESOLUTION).astype(int).clip(0,SIZE-1)
        delay_unsafe=(field.static_distance[bv,bu]<=frame.radius+.18).any(axis=1)
        delay_unsafe|=(unknown[bv,bu]>=1.35).any(axis=1)
        if field.future is not None:
            rest=np.argmax(speed[:,::-1]>=.18,axis=1)
            reached=np.where(speed.max(axis=1)<.18,0,len(T)-rest).clip(0,len(T)-1)
            delay_unsafe|=(field.future[reached[:,None],bv,bu]>=2).any(axis=1)
    entry=np.zeros(len(x),bool)
    if not park:
        for normal,distance,arrival,depart in field.crossings.lines:
            # 对方抵达前约一个车身距离开始复核，禁止沿横穿通道同向抢行。
            check=min(STEPS,max(1,int((arrival-1.25-cfg.brake_delay_s)/DT)))
            offset=distance-x*normal[0]-y*normal[1]
            end=min(STEPS,math.ceil(depart/DT))
            entry|=(offset[:,check]>-4.5)&(offset[:,check:end+1]<3.7).any(axis=1)
    unsafe=delay_unsafe|entry
    valid=fixed_ok & parked & seen_ok & ~conflict & ~waiting & ~unsafe
    reduced=not valid.any()
    if reduced and mode!="full":
        return None,{}
    if reduced:
        # 足额裕量无解时只允许低余量脱离，绝不放弃物理车身、停车走廊和禁行约束。
        valid=(clearance>.08) & parked & seen_ok & ~core & ~protected & ~unsafe
        # 只有最外层误差带扫过时，不要强行向横穿车辆加速。允许在加宽的
        # 预测车身外暂时让行；正式驻车始终要求三层均通过。
        if must_leave or (park and stop_now):
            valid &= speed[:,2]>.20
    exact=not valid.any() and field.future is not None
    if exact:
        # 没有足额停车空间时只能持续脱离。仍禁止在近期已见走廊或预测实体上等待。
        candidates=(clearance>.08)&parked&seen_ok&~lane_block&~unsafe
        candidates &= ~((speed[:,1:]<.18)&(swept[:,1:]>=3)).any(axis=1)
        candidates &= (speed[:,1:6]>.18).all(axis=1)
        indices=field.exact_escape(x,y,yaw,speed,np.flatnonzero(candidates))
        valid[indices]=True
    metrics=dict(candidates=len(valid),feasible=int(valid.sum()),static_reject=int((~fixed_ok).sum()),
                 turn_branches=len(field.crossings.paths)-field.crossings.provisional,
                 provisional=field.crossings.provisional,
                 retained_predictions=field.continuations,crossing_reject=int(entry.sum()),
                 delay_reject=int(delay_unsafe.sum()),
                 unknown_reject=int((~seen_ok).sum()),collision_reject=int(conflict.sum()),
                 stop_reject=int(waiting.sum()),stop_exposed=stop_now,reduced_margin=reduced,
                 exact_escape=exact,turn_conflict=turn_conflict,must_leave=must_leave,
                 uncertain_at_rest=bool(weak[0,0].min()<=frame.radius+.15))
    if not valid.any():
        return None,metrics
    # 先丢弃冲突解，再在可行解中比较进展、沿线偏差、净空、转向连续性和动态误差。
    delta=np.abs(steer[:,0]-initial)+np.abs(np.diff(steer,axis=1)).sum(axis=1)
    cost=(.24*np.mean(steer**2,axis=1)*cfg.radius_m**2 + 1.05*delta
          +.55*abs(yaw[:,-1]) + 1.7/np.maximum(.20,.28+clearance)
          +1.1*np.maximum(0.,1.8-gap).mean(axis=(1,2))
          +1.2*(weak<frame.radius+.45).mean(axis=(1,2))
          +1.8*blind.mean(axis=(1,2)) + field.paint.ravel()[index].mean(axis=(1,2))
          +13.*risk)
    if park:
        cost+=np.hypot(x[:,-1],y[:,-1])+.55*speed.mean(axis=1)
    else:
        if turn_conflict:
            cost+=2.*np.maximum(0.,np.sign(initial)*steer[:,:6]).sum(axis=1)
        if reference is None:
            d=np.hypot(goal[0]-x,goal[1]-y)
            across=np.abs(math.sin(bearing)*x-math.cos(bearing)*y)
            cost+=d[:,-1]+.45*d.mean(axis=1)+.42*across.mean(axis=1)
            cost+=.55*(1.-np.cos(yaw[:,-1]-bearing))
        else:
            # 按各自驶过的弧长比较，而非追一个会被反复越过的短期目标点。
            arc=np.cumsum((speed[:,1:]+speed[:,:-1])*(DT*.5),axis=1)
            r_s,rx,ry=reference.T
            miss=np.hypot(x[:,1:]-np.interp(arc,r_s,rx),y[:,1:]-np.interp(arc,r_s,ry))
            cost+=1.35*miss.mean(axis=1)+.32*miss[:,-1]-1.2*arc[:,-1]
            cost+=.65*miss[:,:10].mean(axis=1)
            cost-=.50*abs(yaw[:,-1])
        cost+=.85*np.maximum(0.,speed-cfg.cruise_mps).sum(axis=1)
    if field.crossings.paths and not park:
        # 短时侧碰会被整段平均稀释，比较各分支最窄处的间隔。只在合格候选
        # 中排序，假设本身不封路，目标远离后立即恢复正常跟线。
        closest=np.full(len(x),np.inf)
        for branch in field.crossings.paths:
            dx=x-branch[:len(T),0]
            dy=y-branch[:len(T),1]
            closest=np.minimum(closest,np.sqrt(np.min(dx*dx+dy*dy,axis=1)))
        cost+=9.*np.maximum(0.,5.6-closest)
        for heading in field.crossings.passing:
            # 两秒内逐步拉开横向间距，避免先等到车头相对才满舵。
            toward=x[:,10]*heading[0]+y[:,10]*heading[1]
            cost+=4.*np.maximum(0.,toward+3.)
    if field.route_paths:
        # 除了不相撞，还要在弯前拉开余量。比较时间略有偏移的相遇，
        # 后备段结束后按停在终点计算，避免停到几秒后才有车驶过的位置。
        closest_route=np.full(len(x),np.inf)
        route_cost=np.zeros(len(x))
        for branch,confidence in zip(field.route_paths,field.route_confidence):
            # 较旧的预测扩大到达时间范围并逐渐降权，不能单独封路。
            offset=3+int(round(4*(1.-confidence)))
            distance=np.full(len(x),np.inf)
            for shift in (-offset,0,offset):
                i=np.clip(np.arange(len(branch))-shift,0,STEPS)
                d2=(x[:,i]-branch[:,0])**2+(y[:,i]-branch[:,1])**2
                distance=np.minimum(distance,d2.min(axis=1))
            distance=np.sqrt(distance)
            closest_route=np.minimum(closest_route,distance)
            route_cost=np.maximum(route_cost,confidence*np.maximum(0.,5.9-distance))
        cost+=10.*route_cost
    best=int(np.argmin(np.where(valid,cost,np.inf)))
    if field.route_paths:
        metrics["route_gap_m"]=round(float(closest_route[best]),3)
    if field.crossings.paths and not park:
        metrics["crossing_gap_m"]=round(float(closest[best]),3)
    if reference is not None and not park:
        metrics["tracking_error_m"]=round(float(miss[best,:12].mean()),3)
        metrics["following_route"]=bool(not reduced and not stop_now and not turn_conflict
                                        and clearance[best]>.5 and risk[best]<.01
                                        and metrics["tracking_error_m"]<1.2)
    path_xy=frame.world(np.column_stack((x[best],y[best])))
    metrics.update(score=round(float(cost[best]),3),static_clearance_m=round(float(clearance[best]),3),
                   soft_overlap=round(float(risk[best]),4))
    # 0 号候选为当前转向逐渐回正、按巡航速度行驶的参照。
    metrics["nominal_conflict"]=bool(conflict[0] or waiting[0] or not fixed_ok[0])
    profile=[dict(t_s=round(float(t),2),xy_m=p.round(4).tolist(),yaw_rad=round(float(a+frame.yaw),6),
                  speed_mps=round(float(speed[best,j]),4),curvature=round(float(steer[best,max(0,j-1)]),5))
             for j,(p,t,a) in enumerate(zip(path_xy,T,yaw[best]))]
    return profile,metrics
