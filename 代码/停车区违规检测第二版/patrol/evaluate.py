"""离线运行全局巡检、时空避障和执行器闭环。python -B -m patrol.evaluate"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path

import cv2
import numpy as np

from planning.evaluate_scenarios import Actor, Case, World, gap, lerp, rotate
from . import Patrol
from .plant import Plant


OUT=Path(__file__).resolve().parents[1]/"artifacts"/"patrol"
# 公开实录的规则区域，变换后的坐标只提供给算法；独立真值评分使用场地坐标。
ZONES=((0,26.2,0.,30.,6.),(1,26.2,26.1,40.,40.))
OTHER=((0,19.,3.,22.,8.),(1,24.,18.,32.,23.),(1,55.,22.,18.,28.))
CONE=Actor(14.,5.,label="cone")
PARKED=Actor(13.,-.1)
CASES=[
    ("clear",ZONES,(),.12,1.,.16),
    ("parked_cones",ZONES,(PARKED,Actor(13.,9.),Actor(24.,23.,label="cone"),
                           Actor(24.6,23.4,label="cone"),Actor(35.,4.)),.12,1.,.16),
    ("crossing",ZONES,(Actor(15.,-16.,0.,2.6),CONE),.18,.88,.16),
    ("oncoming",ZONES,(Actor(32.,.35,-2.55),Actor(25.,16.)),.14,1.1,.16),
    ("moved",OTHER,(Actor(18.,3.),Actor(22.,12.,label="cone"),Actor(25.,21.)),.22,1.28,.17),
    ("mixed",OTHER,(Actor(13.,18.,0.,-2.4),Actor(19.,2.),Actor(26.,15.),
                    Actor(42.,21.,label="cone"),Actor(34.,8.,label="cone")),.20,.8,.16),
    ("rear",ZONES,(Actor(-22.,.1,3.45),Actor(24.,1.)),.15,1.,.16),
    ("late_cones",ZONES,tuple(Actor(17.+i*.4,5.+i*.75,label="cone") for i in (-1,0,1)),
     .21,.82,.16),
    ("dense",ZONES,(PARKED,Actor(13.,9.),Actor(15.,25.),Actor(35.,4.),Actor(39.,13.),
                    Actor(39.,33.),Actor(31.,39.),Actor(16.,24.),Actor(26.,24.,label="cone"),
                    Actor(25.6,24.7,label="cone")),.12,1.,.16),
    ("after_park",((0,5.,0.,3.,3.),),(Actor(-30.,0.,3.),),.12,1.,.16),
]


def local(w,xy):
    return rotate(xy[0]-w.offset[0],xy[1]-w.offset[1],-w.angle)


def scenario(index):
    cv2.setNumThreads(1)
    name,zones,actors,delay,gain,dt=CASES[index]
    world=World(Case(name,actors,half_road=150.),9801+index)
    regions=[dict(type=kind,pos_x=x,pos_y=y,ori_z=-math.degrees(world.angle),length=l,width=b)
             for kind,u,v,l,b in zones for x,y in [world.xy(u,v)]]
    car=Plant(*world.offset,yaw=world.angle,delay_s=delay,gain=gain,startup_s=2.08,seed=300+index,
              gear=1 if name=="after_park" else 3)
    engine=Patrol(regions)
    frames=[]
    clearance=math.inf
    hits=0
    blocks=0
    path=0.
    times=[]
    moving=[]
    accel=[]
    reasons=Counter()
    last_coverage=0.
    parked=False
    while car.t<130.:
        t=car.t
        x,y=local(world,(car.x,car.y))
        yaw=math.remainder(car.yaw-world.angle,math.tau)
        world.ego=(x,y,yaw,car.speed)
        _,obs,grid=world.inputs(t)
        if name=="late_cones" and x<5.5:
            obs["tracks"]=[]
            grid[(grid==4)|(grid==5)]=1
        out=engine.drive(car.sample(),obs,grid)
        cmd=out["command"]
        plan=out["plan"]
        route=out["route"]
        assert not (cmd["throttle"] and cmd["brake"])
        assert cmd["gear"]!=3 or (plan["park_allowed"] and route["complete"] and abs(car.speed)<=.05)
        assert route["coverage"]>=last_coverage
        last_coverage=route["coverage"]
        times.append(out["total_ms"])
        reasons[route["reason"]]+=1
        a=out["accel_mps2"] or 0.
        accel.append(a)
        if car.speed>.25:
            moving.append(car.speed)
        blocks+=int(plan["status"]=="blocked")
        frames.append(dict(t=round(t,3),x=round(x,3),y=round(y,3),yaw=round(yaw,4),
                           v=round(car.speed,4),a=round(a,4),status=plan["status"],
                           phase=out["phase"],coverage=round(last_coverage,4),
                           revision=route["revision"],reason=route["reason"],
                           route=[[round(z,2) for z in local(world,p)] for p in route["path_xy"][::3]],
                           actors=[[o.label,*[round(z,3) for z in o.state(t)[:3]]] for o in actors]))
        if out["parked"] and (name!="after_park" or car.t>=16.):
            parked=True
            break
        car.step(cmd,dt)
        end=(*local(world,(car.x,car.y)),car.yaw-world.angle,car.speed)
        path+=math.dist(world.ego[:2],end[:2])
        for actor in actors:
            g=min(gap(lerp(world.ego,end,j/10),actor,t+dt*j/10) for j in range(11))
            clearance=min(clearance,g)
            hits+=int(g<=0.)
    summary=dict(seconds=round(car.t,2),distance_m=round(path,1),parked=parked,
                 coverage=last_coverage,mean_mps=round(path/car.t,3),
                 moving_mps=round(float(np.mean(moving)),3) if moving else 0.,
                 max_mps=max(f["v"] for f in frames),min_a=round(min(accel),4),max_a=round(max(accel),4),
                 peak_substep=round(car.peak_accel,4),excess_frames=sum(abs(a)>5. for a in accel),
                 min_gap_m=round(clearance,3) if actors else None,collision_intervals=hits,
                 blocked=blocks,actions=dict(reasons),ms_p50_p95=np.percentile(times,[50,95]).round(3).tolist())
    engine.close()
    if name=="after_park":
        assert any(f["t"]<2.65 and f["phase"]=="parked" for f in frames)
        assert any(f["t"]>2.65 and f["status"]=="reposition" and f["v"]>.5 for f in frames)
    print(name,summary,flush=True)
    points=[[round(z,2) for z in local(world,p)] for p in engine.inspector.points]
    return dict(name=name,summary=summary,points=points,frames=frames)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=list(pool.map(scenario,range(len(CASES))))
    (OUT/"scenarios.json").write_text(json.dumps(dict(cases=data),allow_nan=False,separators=(",",":")),
                                     encoding="utf-8")
    (OUT/"summary.json").write_text(json.dumps({c["name"]:c["summary"] for c in data},indent=2),
                                   encoding="utf-8")
    for c in data:
        row=c["summary"]
        if not row["parked"] or row["collision_intervals"] or row["peak_substep"]>5.:
            raise SystemExit("闭环未通过 "+c["name"])


if __name__=="__main__":
    main()
