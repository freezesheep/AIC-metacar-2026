"""第二版离线闭环回归。运行 python -B -m planning.evaluate_scenarios。

按规划的第一小段移动本车，然后从新位姿构造带偏差的跟踪输出。其余车辆按独立
真值行驶，不响应本车。碰撞评分不使用规划器的占用栅格或安全半径。本实验跳过
相机识别、执行器、轮胎和定位延迟，结果不能代替平台实车测试。
"""
import argparse
from collections import Counter
from dataclasses import dataclass, replace
import json
from math import atan2, ceil, cos, degrees, hypot, inf, isfinite, pi, remainder, sin
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


OUTPUT = Path(__file__).resolve().parents[1]/"artifacts"/"spacetime"/"scenarios.json"
SEED = 27103
L, W = 4.814/2., 2.18/2.  # 自车半长和半宽
HOLD = 4.               # 静止后向前检查的秒数
STOP = .08
U, V = np.meshgrid(np.arange(200), np.arange(200))
FWD, LEFT = (100-V)*.2, (100-U)*.2


@dataclass(frozen=True)
class Actor:
    x: float
    y: float
    vx: float = 0.
    vy: float = 0.
    omega: float = 0.
    label: str = "vehicle"

    def state(self, t):
        """恒速或恒转率真值。返回局部固定坐标系的 x,y,航向和速率。"""
        a = atan2(self.vy, self.vx)
        v = hypot(self.vx, self.vy)
        if not self.omega:
            return self.x+self.vx*t, self.y+self.vy*t, a, v
        b = a+self.omega*t
        return (self.x+v/self.omega*(sin(b)-sin(a)),
                self.y+v/self.omega*(cos(a)-cos(b)), b, v)


@dataclass(frozen=True)
class Case:
    name: str
    objects: tuple = ()
    speed: float = 2.
    half_road: float = 7.2
    duration: float = 10.
    park: bool = False
    impossible: bool = False


def scenes(side):
    # 单位 m 和 m/s。对向车、后车与横穿车均在规划开始时可见，遮挡场景中途丢帧。
    return (
        Case("clear", speed=0., duration=6.4),
        Case("rear", (Actor(-16., side*.2, 4.5),), speed=1.2),
        Case("oncoming", (Actor(19., side*.35, -2.6),)),
        Case("crossing", (Actor(8.5, -side*12., 0., side*3.3),)),
        Case("occluded_turn", (Actor(18., side*1.4, -2.65, 0., side*.065),)),
        Case("park_rear", (Actor(-18., side*.1, 3.6),), speed=1.5, park=True, duration=16.),
        Case("park_clear", speed=1.3, duration=5.2, park=True),
        Case("cones", tuple(Actor(9.+k*.45, side*k*.72, label="cone") for k in (-1,0,1))),
        Case("passing_parked", (Actor(10., side*.35),), duration=11.2),
        # 负对照。两侧边界禁止驶出，窄道内无法与对向车并排通过。
        Case("no_escape", (Actor(11., 0., -2.6),), speed=1., half_road=1.6,
             duration=4., impossible=True),
        Case("parallel_traffic", (Actor(-16.,side*.2,4.1),Actor(18.,side*4.,-2.2)),
             speed=1.4, duration=12.),
        Case("cone_and_car", (Actor(10.,side*1.8,label="cone"),Actor(19.,side*.6,-2.4)),
             speed=2., duration=12.),
        Case("park_crossing", (Actor(2.,-side*16.,0.,side*3.),),speed=1.6,park=True,duration=14.),
    )


def rotate(x, y, angle):
    return x*cos(angle)-y*sin(angle), x*sin(angle)+y*cos(angle)


def lerp(a, b, f):
    x,y,r,v = a
    return (x+f*(b[0]-x), y+f*(b[1]-y), r+f*remainder(b[2]-r,2*pi), v+f*(b[3]-v))


class World:
    """旋转和平移只用于给规划器的输入，独立评分使用场地局部坐标。"""

    def __init__(self, case, seed):
        self.case = case
        self.rng = np.random.default_rng(seed)
        self.angle = self.rng.uniform(-pi,pi)
        self.offset = self.rng.uniform(-45.,45.,2)
        self.bias = self.rng.normal(0.,.22,(len(case.objects),2))
        self.ego = (0.,0.,0.,case.speed)
        self.hits = Counter()

    def xy(self,x,y):
        return (self.offset+rotate(x,y,self.angle)).tolist()

    def observations(self,t):
        tracks = []
        for i, actor in enumerate(self.case.objects,1):
            x,y,a,v = actor.state(t)
            if hypot(x-self.ego[0], y-self.ego[1]) > 22.:
                continue
            occlusion = self.case.name == "occluded_turn"
            if occlusion and 2.25 < t < 3.05:
                continue
            partial = occlusion and 1.9 <= t <= 2.25
            sigma = 1.05 if partial else .29 if v else .12
            x,y = (x,y)+self.rng.normal(0.,.23*sigma,2)
            pos = self.xy(x,y)
            bearing = remainder(atan2(y-self.ego[1],x-self.ego[0])-self.ego[2],2*pi)
            camera = "0231"[round(bearing/(pi/2.))%4]
            # 预测只依赖当下的带偏差速度，绝不将未来真实状态传给规划器。
            velocity = np.zeros(2)
            if v:
                err = self.bias[i-1]+self.rng.normal(0.,.10,2)
                velocity = np.array(rotate(v*cos(a)+err[0],v*sin(a)+err[1],self.angle))
            future = []
            if actor.label=="vehicle":
                for dt in (.5,1.,2.):
                    future.append(dict(dt_s=dt, xy_m=(pos+dt*velocity).tolist(),
                                       sigma_m=hypot(sigma,.46*dt,.75*dt*dt)))
            self.hits[i] += int(not partial)
            tracks.append(dict(id=i, label=actor.label, xy_m=pos, vxy_mps=velocity.tolist(),
                               confidence=.87 if not partial else .56, sigma_m=sigma, confirmed=True,
                               motion="moving" if v else "stationary", predictions=future,
                               age_s=2.+t, full_hits=8+self.hits[i], partial=partial, missed_s=0.,
                               last_full_age_s=.4 if partial else 0., cameras=[camera],
                               yaw_rate_rad_s=0., acceleration_mps2=0., velocity_sigma_mps=.46,
                               prediction_model="linear" if v else "stationary"))
        return tracks

    def inputs(self,t):
        ex,ey,h,speed = self.ego
        x,y = self.xy(ex,ey)
        a = h+self.angle
        sample = dict(pose_gnss=dict(pos_x=x, pos_y=y, ori_z=-degrees(a)),
                      main_vehicle=dict(id=1, length=2*L, width=2*W, speed=speed),
                      scene_status=dict(used_time=t, sub_scene_name="synthetic"))
        tracks = self.observations(t)
        inside = np.abs(ey+sin(h)*FWD+cos(h)*LEFT) <= self.case.half_road
        grid = np.ones((200,200),np.uint8)
        grid[(np.abs(FWD)<L) & (np.abs(LEFT)<W)] = 6
        for o in tracks:
            u,v = rotate(o["xy_m"][0]-x,o["xy_m"][1]-y,-a)
            p = (round(100-v/.2),round(100-u/.2))
            r = 2.66 if o["label"]=="vehicle" else .22
            cv2.circle(grid,p,ceil((r+o["sigma_m"])/.2),5,-1)
            if not o["partial"]:
                cv2.circle(grid,p,5 if o["label"]=="vehicle" else 1,4,-1)
        grid[~inside] = 7
        c,s = cos(a),sin(a)
        transform = [[.2*s,-.2*c,x+20*(c-s)],[-.2*c,-.2*s,y+20*(s+c)],[0.,0.,1.]]
        info = dict(uv_to_world=transform,ego_uv=[100,100],m_per_cell=.2,shape=[200,200])
        result = dict(time_s=t, ego_xy_m=[x,y], tracks=tracks, grid=info, warnings=[],
                      fresh_cameras=list("0123"), duplicate_cameras=[])
        return sample, result, grid

    def execute(self,result,dt):
        """只执行重规划间隔内的轨迹。无可用方案时独立模拟直线紧急制动。"""
        a = self.ego
        path = [(0.,a)]
        if result["status"]=="blocked":
            x,y,h,v = a
            step = min(dt,v/2.5)
            d = v*step-1.25*step*step
            if step>0.:
                path.append((step,(x+d*cos(h),y+d*sin(h),h,max(0.,v-2.5*step))))
        else:
            for p in result["path"]:
                t0,old = path[-1]
                t = float(p["t_s"])
                x,y = np.asarray(p["xy_m"])-self.offset
                b = (*rotate(x,y,-self.angle),p["yaw_rad"]-self.angle,p["speed_mps"])
                if not all(isfinite(n) for n in (*b,t)) or t < t0:
                    raise ValueError("轨迹含无效时间或姿态")
                if t == t0:
                    continue
                if t >= dt:
                    path.append((dt,lerp(old,b,(dt-t0)/(t-t0))))
                    break
                path.append((t,b))
        if path[-1][0] < dt-1e-6:
            if path[-1][1][3] > STOP:
                raise ValueError("规划未覆盖执行时段，且末端仍有速度")
            path.append((dt,path[-1][1]))
        self.ego = path[-1][1]
        return path


def gap(ego,actor,t):
    """矩形分离轴间隙（欧氏净距下界）或锥桶到车身的精确净距。"""
    x,y,h,_ = ego
    ax,ay,heading,_ = actor.state(t)
    u,v = rotate(ax-x,ay-y,-h)
    if actor.label=="cone":
        return hypot(max(0.,abs(u)-L),max(0.,abs(v)-W))-.22
    dl,dw = 2.20,1.04
    c,s = abs(cos(heading-h)),abs(sin(heading-h))
    px,py = rotate(ax-x,ay-y,-heading)
    return max(abs(u)-L-c*dl-s*dw,abs(v)-W-c*dw-s*dl,
               abs(px)-dl-c*L-s*W,abs(py)-dw-c*W-s*L)


def sweep(start,end,t0,t1,actor=None,road=inf):
    """基于最大相对位移的区间细分，避免只看离散端点而错过两帧间穿越。

    端点到中点间所有车身点的位移均小于当前间隙时，整段可判为分离。
    仍不确定的区间细分到 1 毫秒，残余不确定性按接触处理。
    """
    def distance(p,t):
        if actor is not None:
            return gap(p,actor,t)
        return road-abs(p[1])-L*abs(sin(p[2]))-W*abs(cos(p[2]))

    motion = (hypot(end[0]-start[0],end[1]-start[1])
              +hypot(L,W)*abs(remainder(end[2]-start[2],2*pi)))
    if actor is not None:
        motion += (t1-t0)*(hypot(actor.vx,actor.vy)+2.5*abs(actor.omega))

    def check(a,b,left,right,limit,d):
        if d<=0. or (d>limit/2. and right-left <= .05):
            return d
        if right-left <= .001:
            return min(d,0.) if d<=limit/2. else d
        mid,tm = lerp(a,b,.5), (left+right)/2.
        dm = distance(mid,tm)
        # 分别保留左右端点，不能把另一侧更小的间隙误用为本侧接触。
        return min(check(a,mid,left,tm,limit/2.,min(distance(a,left),dm)),
                   check(mid,b,tm,right,limit/2.,min(dm,distance(b,right))))

    return check(start,end,t0,t1,motion,min(distance(start,t0),distance(end,t1)))


def stop_conflict(ego,t,objects):
    """在此处保持静止，未来 4 秒是否会被移动真值矩形扫到。"""
    return any(sweep(ego,ego,t,t+HOLD,a)<=0. for a in objects if a.vx or a.vy)


def reference_contact(case):
    """独立参照轨迹首次接触的时间上界。行驶保持初始速度，驻车按 2.5 m/s² 刹停。"""
    def point(t):
        v = case.speed
        if case.park:
            duration = min(t,v/2.5)
            return (duration*(v-1.25*duration),0.,0.,max(0.,v-2.5*t))
        return (v*t,0.,0.,v)
    for k in range(ceil(case.duration/.05)):
        a,b = .05*k,min(case.duration,.05*(k+1))
        if any(sweep(point(a),point(b),a,b,o)<=0. for o in case.objects):
            return round(b,3)
    return None


def run(case,seed,dt,planner):
    world = World(case,seed)
    stats = Counter()
    latencies = []
    min_gap = min_wall = inf
    conflict_s = stopped_s = 0.
    first_blocked = first_action = None
    park_time = None
    unsafe_permission = False
    hit = offroad = False
    t = 0.
    goal = world.xy(0. if case.park else 32.,0.)
    while t<case.duration-1e-6:
        step = min(case.duration-t,dt)
        inputs = world.inputs(t)
        tic = perf_counter()
        result = planner.plan(*inputs,goal_xy=goal,park=case.park)
        latencies.append(1000*(perf_counter()-tic))
        status = result["status"]
        if result.get("park_allowed"):
            if park_time is None:
                park_time=round(t,3)
            unsafe_permission |= (not case.park or world.ego[3]>STOP or
                                  stop_conflict(world.ego,t,case.objects))
        stats[status] += 1
        if status=="blocked" and first_blocked is None:
            first_blocked = round(t,3)
        if status not in ("drive","hold") and first_action is None:
            first_action = round(t,3)
        path = world.execute(result,step)
        for (ta,a),(tb,b) in zip(path,path[1:]):
            min_wall = min(min_wall,sweep(a,b,t+ta,t+tb,road=case.half_road))
            for actor in case.objects:
                min_gap = min(min_gap,sweep(a,b,t+ta,t+tb,actor))
            if max(a[3],b[3]) <= STOP:
                stopped_s += tb-ta
                if stop_conflict(a,t+ta,case.objects):
                    conflict_s += tb-ta
        t += step
        hit,offroad = bool(min_gap<=0.), bool(min_wall<=0.)
        if hit or offroad:
            break
    x,y,_,speed = world.ego
    # 静态路障要求整个车尾越过障碍，不能把停在障碍前计为通过。
    minimum = min(8.,case.duration)
    for actor in case.objects:
        if not actor.vx and not actor.vy:
            minimum = max(minimum,actor.x+L+(.22 if actor.label=="cone" else 2.20))
    reached = (speed<=STOP and status=="hold" and result["park_allowed"]) if case.park else x>=minimum
    terminal_risk = bool(speed<=STOP and stop_conflict(world.ego,t,case.objects))
    safe = not (hit or offroad or conflict_s or terminal_risk or stats["blocked"] or unsafe_permission)
    contact_at = reference_contact(case)
    return dict(name=case.name,seed=seed,negative_control=case.impossible,
                elapsed_s=round(t,3),progress_m=round(x,3),lateral_m=round(y,3),
                final_speed_mps=round(speed,3),min_sat_gap_m=round(min_gap,4) if case.objects else None,
                min_edge_gap_m=round(min_wall,4),contact=hit,offroad=offroad,
                stopped_s=round(stopped_s,3),unsafe_stop_s=round(conflict_s,3),
                terminal_stop_conflict=terminal_risk,reference_contact_s=contact_at,
                first_permission_s=park_time,unsafe_permission=bool(unsafe_permission),
                actions=dict(stats),final_status=status,first_alert_s=first_blocked,first_action_s=first_action,
                progress_goal_m=None if case.park else minimum,
                task_progress=bool(reached),safe_progress=bool(safe and reached),
                plan_p50_ms=round(float(np.median(latencies)),2))


def evaluate(trials=2,dt=.4):
    from . import Planner
    results = []
    for j in range(trials):
        for i,case in enumerate(scenes(1 if j%2==0 else -1)):
            seed=SEED+i+j*1000
            # 两轮原始及镜像布置，其余轮次再改变车速、物体起点和可用路宽。
            if j>=2 and not case.impossible:
                rng=np.random.default_rng(seed+200000)
                varied=[]
                for actor in case.objects:
                    factor=float(rng.uniform(.93,1.07))
                    varied.append(replace(actor,x=actor.x+float(rng.uniform(-.48,.48)),
                                          y=actor.y+float(rng.uniform(-.28,.28)),
                                          vx=actor.vx*factor,vy=actor.vy*factor))
                case=replace(case,objects=tuple(varied),speed=case.speed*float(rng.uniform(.91,1.09)),
                             half_road=case.half_road+float(rng.uniform(-.35,.35)))
            item = run(case,seed,dt,Planner())
            results.append(item)
            print(item["name"],item["progress_m"],item["min_sat_gap_m"],
                  item["unsafe_stop_s"],item["actions"],flush=True)
    feasible = [row for row in results if not row["negative_control"]]
    controls = [row for row in results if row["negative_control"]]
    totals = dict(cases=len(feasible),contacts=sum(r["contact"] for r in feasible),
                  boundary_crossings=sum(r["offroad"] for r in feasible),
                  reference_contacts=sum(r["reference_contact_s"] is not None for r in feasible),
                  unsafe_stops=sum(r["unsafe_stop_s"]>0 or r["terminal_stop_conflict"] for r in feasible),
                  blocked_runs=sum("blocked" in r["actions"] for r in feasible),
                  unsafe_permissions=sum(r["unsafe_permission"] for r in feasible),
                  safe_progress=sum(r["safe_progress"] for r in feasible),
                  negative_controls=len(controls),
                  alerted_controls=sum(r["first_alert_s"] is not None for r in controls),
                  negative_contacts=sum(r["contact"] for r in controls))
    return dict(step_s=dt,hold_check_s=HOLD,trials=trials,summary=totals,runs=results)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials",type=int,default=2)
    parser.add_argument("--dt",type=float,default=.4,choices=(.2,.4))
    args = parser.parse_args()
    if args.trials<1:
        parser.error("--trials 必须为正整数")
    report = evaluate(args.trials,args.dt)
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    OUTPUT.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(report["summary"])
