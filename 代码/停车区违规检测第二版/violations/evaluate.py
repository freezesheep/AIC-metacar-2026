"""带执行器延迟的离线闭环。只模拟贴纸可读性，实际 OCR 另由 violations.replay 验证。"""
import argparse
from collections import defaultdict
from functools import partial
import math
from types import SimpleNamespace

import cv2
import numpy as np

from corpus import ART, dump
from patrol import Patrol
from patrol.evaluate import Actor, Case, World, local, gap, lerp, Plant
from .mission import Mission
from .report import DEFAULT_IDS, Submission


class Views:
    """模拟清晰、首个角度受遮挡及始终模糊。对照试验固定读号条件。"""
    def __init__(self,world,mode,plates=None):
        self.world=world
        self.mode=mode
        self.plates=plates
        self.results={}
        self.hits=defaultdict(int)
        self.first={}
        self.passed=set()
        self.read_at={}

    def update(self,sample,frames,cars,fresh):
        x,y,_,_=self.world.ego
        now=sample["scene_status"]["used_time"]
        for car in cars:
            m=car["mark"]
            cx,cy=local(self.world,car["center"])
            dx,dy=x-cx,y-cy
            dist=math.hypot(dx,dy)
            if dist>9.2 and m in self.first:
                self.passed.add(m)
            if dist>8.8 or not fresh or now-car["last_s"]>.6:
                continue
            if self.plates is not None:
                # 只在有效视距内给已建档、静止观测充分的模拟车读号。
                if car["static_hits"]>=10 and car["track_id"] in self.plates:
                    self.results[m]=dict(report_id=self.plates[car["track_id"]])
                    self.read_at.setdefault(m,round(now,2))
                continue
            sticker="B-03" if cx<22. else "B-05"
            angle=math.atan2(dy,dx)
            old=self.first.setdefault(m,angle)
            hidden=(self.mode=="blur" or (self.mode in ("retake","mixed") and cx<22.
                      and (m not in self.passed or abs(math.remainder(angle-old,math.tau))<.72)))
            if hidden:
                self.results.setdefault(m,dict(report_id=None,votes={sticker:.28}))
                continue
            self.hits[m]+=1
            if self.hits[m]>=2:
                self.results[m]=dict(report_id=sticker,votes={sticker:float(self.hits[m])})
                self.read_at.setdefault(m,round(now,2))
        return self.results

    def finish(self,cars):
        return self.results

    def close(self):
        pass


class FakeApi:
    def __init__(self):
        self.packets=[]

    def set_vehicle_control(self,cmd,*,vla_extension):
        self.packets.append(vla_extension.model_dump(mode="json",by_alias=True,exclude_none=True))


class CoverageOnly(Mission):
    """离线对照组。只按近距覆盖结束，仍使用同一套避障和上报。"""
    def guide(self,inspector,frame,perception,solids,movers):
        return None


def simulate(mode,index,*,layout=None,shorten=True):
    from metacar import GearMode, VehicleControl
    pool,plates=DEFAULT_IDS,None
    if layout is not None:
        positions,other=layout
        actors=tuple(Actor(*xy) for xy in positions)+other
        pool=tuple(f"A-{n+1:02}" for n in range(len(positions)))
        plates=dict(enumerate(pool,1))
    else:
        actors=() if mode=="empty" else (Actor(14.,9.),Actor(30.,19.))
        if mode=="mixed":
            actors+= (Actor(20.,-16.,0.,2.5),Actor(21.,15.,label="cone"))
    world=World(Case(mode,actors,half_road=120.),921+index)
    x,y=world.xy(22.,13.)
    regions=[dict(type=1,id="zone",pos_x=x,pos_y=y,ori_z=-math.degrees(world.angle),
                  length=31.,width=22.)]
    reader=Views(world,mode,plates)
    policy=Mission if shorten else CoverageOnly
    engine=Patrol(regions,mission_factory=partial(policy,reader=reader,pool=pool,synchronous=True))
    car=Plant(*world.offset,yaw=world.angle,startup_s=2.08,delay_s=.17,gain=1.08,seed=index)
    api=FakeApi()
    sender=Submission(pool=pool)
    dt=.16
    minimum=math.inf
    path=[]
    distance=0.
    first_stop=None
    reported_at=None
    while car.t<120.:
        now=car.t
        world.ego=(*local(world,(car.x,car.y)),car.yaw-world.angle,car.speed)
        _,obs,grid=world.inputs(now)
        sample=car.sample()
        out=engine.drive(sample,obs,grid)
        cmd=VehicleControl(**out["command"])
        msg=SimpleNamespace(main_vehicle=SimpleNamespace(gear=GearMode(car.gear),id=16162,speed=car.speed),
                            scene_status=SimpleNamespace(**sample["scene_status"]))
        if sender.send(api,msg,cmd,out["report"],parked=out["inspection"]["safe_to_send"]):
            reported_at=now
        route=out["route"]
        if route["complete"] and first_stop is None:
            first_stop=round(now,2)
        assert route["reason"] != "review" and "review_mark" not in route
        path.append(dict(t=round(now,3),xy=np.round(world.ego[:2],3).tolist(),
                         speed=round(car.speed,3),gear=car.gear,target=route.get("review_mark"),
                         phase=out["phase"],coverage=round(route["coverage"],3),
                         direct=out["report"]["direct_ids"],pending=out["inspection"]["pending"]))
        if reported_at is not None and now-reported_at>1.:
            break
        car.step(out["command"],dt)
        end=(*local(world,(car.x,car.y)),car.yaw-world.angle,car.speed)
        distance+=math.dist(world.ego[:2],end[:2])
        for actor in actors:
            for j in range(11):
                minimum=min(minimum,gap(lerp(world.ego,end,j/10),actor,now+dt*j/10))
    mission=engine.mission
    summary=dict(case=mode,coverage=route["coverage"],peak_a=round(car.peak_accel,4),
                 gap=round(float(minimum),3) if actors else None,events=mission.snapshot()["events"],
                 read_at=reader.read_at,marks=len(mission.cars),packets=api.packets,
                 time_s=None if reported_at is None else round(reported_at,2),
                 ids=sender.record.get("ids"),direct=out["report"]["direct_ids"],
                 inferred=out["report"]["inferred_ids"],matched=out["report"]["matched_ids"],
                 guesses=out["report"]["guessed_ids"])
    engine.close()
    if layout is not None:
        summary.update(distance_m=round(distance,2),request_s=first_stop,reason=route["reason"])
        assert summary["ids"]==list(pool) and len(api.packets)==1,summary
        assert minimum>0. and car.peak_accel<5. and out["parked"],summary
        return summary
    dump(ART/"violations"/(mode+".json"),dict(summary=summary,path=path))
    print(summary,flush=True)
    return summary


def compare():
    """相同初始姿态和噪声种子。每次运行均按实际控制输出推进位置。"""
    pair=((14.,9.),(30.,19.))
    cases=[("clear",0,pair,()),
           ("crossing",2,pair,(Actor(20.,-16.,0.,2.5),Actor(21.,15.,label="cone"))),
           ("relocated",3,((14.,7.),(18.,14.),(31.,16.)),(Actor(25.,11.,label="cone"),)),
           ("single",7,((15.,11.),),())]
    results={}
    for mode,index,positions,other in cases:
        full,adaptive=[simulate(mode,index,layout=(positions,other),shorten=flag)
                       for flag in (False,True)]
        results[mode]=dict(full=full,adaptive=adaptive)
        print(mode,full["time_s"],adaptive["time_s"],full["distance_m"],adaptive["distance_m"],flush=True)
        assert full["reason"]=="complete" and adaptive["reason"]=="identified"
        assert adaptive["distance_m"]<full["distance_m"] and adaptive["time_s"]<full["time_s"]
    dump(ART/"violations"/"completion_comparison.json",results)


def main():
    cv2.setNumThreads(1)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare",action="store_true",help="对照近距全覆盖和识别后提前安全靠停")
    if parser.parse_args().compare:
        return compare()
    rows=[simulate(mode,i) for i,mode in enumerate(("clear","retake","mixed","blur","empty"))]
    dump(ART/"violations"/"simulation.json",rows)
    for r in rows:
        assert r["coverage"]==1. and len(r["packets"])==1 and r["peak_a"]<5.,r
        assert r["gap"] is None or r["gap"]>0.,r
        assert r["ids"]==([] if r["case"]=="empty" else ["B-03","B-05"]),r
        assert not r["events"],r
        if r["case"] in ("retake","mixed"):
            assert "B-05" in r["direct"] and sorted(r["direct"]+r["matched"])==r["ids"],r
        if r["case"]=="blur":
            assert r["matched"]==r["ids"] and not r["direct"],r


if __name__=="__main__":
    main()
