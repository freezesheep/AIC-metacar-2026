"""19:44 违规检测的局部闭环压力测试。项目根目录用 .venv/Scripts/python.exe -B 运行本文件。
可加 --before --source 旧版源码目录做对照。默认使用项目现行源码，输出 dynamic_after.json。
实际日志只提供主车、终版路径及原相机片段。银车轨迹是平滑重建的压力输入，不是平台真值。
"""
from collections import deque
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import numpy as np
import shapely

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1] / '代码' / '停车区违规检测'
RUN = TASK / 'runs' / '20261223_194411_439493'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--before', action='store_true')
parser.add_argument('--source', type=Path, default=TASK)
args = parser.parse_args() if __name__ == '__main__' else parser.parse_args([])
sys.path[:0] = [str(args.source), str(args.source/'tests')]
from metacar import GearMode
from test_survey_drive import synthetic_scene
from control.loop_drive import LoopDrive
from navigation.feedback import Feedback
from perception.hazards import Hazard
from perception.settings import CAR_LENGTH, CAR_WIDTH
from navigation.site import Size
from navigation import settings as cfg

def read(file):
    return json.loads((RUN/file).read_text(encoding='utf8'))

REGIONS = read('static.json')['vla_extension']['regions']
DETECTION = read('detect.json')
SILVER = Size(CAR_LENGTH, CAR_WIDTH)
STATIC = [tuple(m['center']) for m in DETECTION['markers']]
FIXED = shapely.union_all(shapely.polygons(SILVER.corners(
    [(*p, math.radians(m['heading_deg'])) for p,m in zip(STATIC,DETECTION['markers'])])))
with (RUN/'controls.csv').open(encoding='utf-8-sig') as stream:
    RECORD = list(csv.DictReader(stream))
TIMES = np.array([float(r['t_s']) for r in RECORD])
XY = np.asarray(DETECTION['route'])
ROUTE = np.column_stack((XY, np.unwrap(np.arctan2(*np.gradient(XY,axis=0).T[::-1]))))
HZ = 15
# 源于 tracks_before.json 中的相机估计。近处车底裁切与遮挡会导致轨迹断裂；
# 用事发前后的位置和原车身受推方向平滑补齐，通过改变来车方向和速度评估敏感性。
SITES = {
    'A_东南弯道':(34.,39.5,[
        (33.,46.9,12.1),(35.5,42.,6.2),(37.2,38.8,4.95),(39.5,33.65,3.35),
        (41.8,27.4,4.55),(46.,16.,4.8)]),
    'B_东北迎面':(72.,78.,[
        (70.,32.,42.5),(73.5,41.3,41.45),(74.6,44.1,39.15),(76.,46.,35.5),
        (78.,47.,29.75),(80.6,46.4,24.2),(85.,45.7,10.)]),
    'C_北侧转弯':(99.,103.8,[
        (97.,14.,19.),(99.8,11.,27.),(101.5,11.6,31.8),(102.5,13.5,35.3),
        (103.8,17.05,37.15),(106.,23.45,37.8),(110.,33.,37.)])
}

# 影响的是重建银车的行驶方向与速度。时间缩放围绕原事件时刻进行。
# 另加横穿、直线迎面和斜向后方接近，测试不同相对位置，不将它们当成真实碰撞。
CASES = [
    ('重建',1.,0.,2,0.), ('慢速偏左',.8,6.,1,0.), ('快速',1.2,0.,3,0.),
    ('短时丢帧',1.,0.,2,.55), ('延迟确认',1.,0.,2,0.),
    ('横穿',1.,90.,2,0.), ('正对',1.,180.,2,0.), ('侧后方',1.,18.,2,0.)]

def scenarios(site):
    # 横穿角度需避开已停车辆。银车自身的全程矩形净空另行断言。
    for name,gain,angle,lag,loss in CASES:
        if name=='横穿':
            angle={'A':72.,'B':125.,'C':90.}[site[0]]
        yield name,gain,angle,lag,loss

def sample(t):
    return RECORD[np.argmin(abs(TIMES-t))]

def pose(row):
    return [float(row['x_m']),float(row['y_m']),-math.radians(float(row['yaw_deg']))]

def trajectory(knots,t):
    data = np.asarray(knots)
    tt, xy = data[:,0], data[:,1:]
    vel = np.gradient(xy,tt,axis=0)
    if t<=tt[0] or t>=tt[-1]:
        j=0 if t<=tt[0] else -1
        return xy[j]+(t-tt[j])*vel[j],vel[j]
    i = int(np.searchsorted(tt,t))-1
    dt=tt[i+1]-tt[i]
    u=(t-tt[i])/dt
    delta=xy[i+1]-xy[i]
    a=3.*delta-dt*(2*vel[i]+vel[i+1])
    b=-2.*delta+dt*(vel[i]+vel[i+1])
    return xy[i]+dt*vel[i]*u+a*u*u+b*u**3, vel[i]+(2*a*u+3*b*u*u)/dt

def silver_motion(site, case, *, follow_s=7.):
    t0, tc, knots = SITES[site]
    mode, gain, rotation, lag, dropout = case
    tx = np.arange(round(HZ*(tc+follow_s-t0))+1)/HZ+t0
    anchor, _ = trajectory(knots,tc)
    if mode in ('横穿','正对','侧后方'):
        # 把交点设在主车原计划的前方。避免从第一帧就处于重叠或不可避状态。
        start=sample(t0)
        idx=np.searchsorted(np.r_[0.,np.cumsum(np.linalg.norm(np.diff(XY,axis=0),axis=1))],
                            float(start['progress_m'])+2.*(tc-t0))
        x,y,theta=ROUTE[idx]
        yaw=theta+math.radians(rotation)
        speed=4.4 if mode=='侧后方' else 3.
        direction=speed*np.array([math.cos(yaw),math.sin(yaw)])
        points=[(np.array([x,y])+(t-tc)*direction,direction) for t in tx]
    else:
        a=math.radians(rotation)
        rot=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
        raw=[trajectory(knots,(t-tc)*gain+tc) for t in tx]
        points=[(anchor+rot@(p-anchor),gain*rot@v) for p,v in raw]
    return tx, np.array([[*p,math.atan2(v[1],v[0]),*v] for p,v in points])

def measure(main, other, speeds, times, size):
    bodies=shapely.polygons(size.corners(main))
    traffic=shapely.polygons(SILVER.corners(other))
    gap=shapely.distance(bodies,traffic)
    fixed=shapely.distance(bodies,FIXED)
    idx=int(np.argmin(gap))
    # 给每个停稳姿态单独核对其后 5.5 秒的真实输入扫掠带，防止擦过后才停车也算误停。
    hazard=[i for i in np.flatnonzero(speeds<.1) if shapely.intersects(
        bodies[i],traffic[i:i+1+math.ceil(5.5*HZ)]).any()]
    return dict(gap_m=round(float(gap.min()),3),near_s=round(float(times[idx]),2),
                static_gap_m=round(float(fixed.min()),3),contact=bool(shapely.intersects(bodies,traffic).any()),
                stopped_in_path=bool(hazard),stop_in_path_s=round(len(hazard)/HZ,2),
                min_gap_pose=main[idx].round(2).tolist(),stopped_s=round(float((speeds<.1).sum())/HZ,2))

def simulate(site, case, *, snapshots=None):
    mode,gain,rotation,lag,dropout=case
    t0,tc,knots=SITES[site]
    tx,other=silver_motion(site,case,follow_s=14. if snapshots else 7.)
    if snapshots:
        stamps = [row['t'] for row in snapshots]
    other_clearance=shapely.distance(shapely.polygons(SILVER.corners(other)),FIXED)
    assert min(other_clearance)>0., (site,mode,'来车自身穿过静态车辆')
    _,msg,frames=synthetic_scene()
    # 仅看冲突前后控制，屏蔽比赛倒计时和识别计时策略。
    msg.scene_status.time_limit=300
    drive=LoopDrive(msg, ROUTE.copy())
    nav=Feedback(REGIONS,[])
    drive.enable_feedback(nav,msg)
    traffic=nav.traffic
    tracker=traffic.tracker
    tracker.observe=lambda *a: tracker.snapshot
    nav.stationary=tuple(STATIC)
    row=sample(t0)
    p,car=msg.pose_gnss,msg.main_vehicle
    p.pos_x,p.pos_y,yaw=pose(row)
    p.ori_z=float(row['yaw_deg'])
    car.speed=float(row['speed_mps'])
    car.gear=GearMode.DRIVE
    drive.station=s0=float(row['progress_m'])
    drive.last_progress=(t0,s0)
    drive.last_xy=(p.pos_x,p.pos_y)
    drive.previous=(t0-1/HZ,car.speed,s0,0.)
    drive.started=2.
    drive.first_move=2.5
    drive.steer=float(row['steering_cmd'])
    drive.pedal=float(row['throttle_cmd'])
    drive.ref=car.speed
    queue=deque()
    for j in range(lag,0,-1):
        saved=sample(t0-j/HZ)
        queue.append(tuple(float(saved[k]) for k in ['throttle_cmd','brake_cmd','steering_cmd']))
    x,y=p.pos_x-1.1*math.cos(yaw),p.pos_y-1.1*math.sin(yaw)
    path,speeds,progress=[],[],[]
    seen=-math.inf
    for i,t in enumerate(tx):
        msg.scene_status.used_time=float(t)
        path.append((p.pos_x,p.pos_y,yaw))
        speeds.append(car.speed)
        progress.append(drive.station)
        if snapshots:
            # 只使用当前时刻及之前的原图数据。按本次位姿重新执行冲突判定。
            record = snapshots[int(np.searchsorted(stamps,t,side='right')-1)]
            tracker.snapshot = tuple(Hazard(**h) for h in record['items'])
            nav.stationary = tuple(record['stationary'])
        elif t-seen>=cfg.HAZARD_INTERVAL_S and not (tc-3.1<t<tc-3.1+dropout):
            seen=t
            ax,ay,_,vx,vy=other[i]
            if mode=='延迟确认' and t<tc-2.6:
                tracker.snapshot=(() if t<tc-3.4 else
                                  (Hazard(float(ax),float(ay),2.5,0.,0.,'vehicle',float(t),False,True,211),))
            else:
                tracker.snapshot=(Hazard(float(ax),float(ay),2.5,float(vx),float(vy),'vehicle',float(t),True,True,211),)
        command=drive.update(msg,frames)
        car.gear=command.gear
        queue.append((command.throttle,command.brake,command.steering))
        car.throttle,car.brake,car.steering=queue.popleft()
        v=car.speed
        car.speed=max(0.,v+(180*car.throttle-48*car.brake-.18)/HZ) if car.gear==GearMode.DRIVE else 0.
        ds=(v+car.speed)/(2*HZ)
        turn=-math.tan(.7*car.steering)*ds/2.7
        x+=ds*math.cos(yaw+turn/2)
        y+=ds*math.sin(yaw+turn/2)
        yaw+=turn
        p.pos_x,p.pos_y=x+1.1*math.cos(yaw),y+1.1*math.sin(yaw)
        p.ori_z=-math.degrees(yaw)%360
    path=np.asarray(path)
    metrics=measure(path,other,np.asarray(speeds),tx,drive.size)
    advance=progress[-1]-progress[-1-3*HZ]
    return dict(site=site,case=mode,delay_frames=lag,silver_static_gap_m=round(float(other_clearance.min()),3),
                rotation_deg=rotation,**metrics,
                progress_m=round(drive.station-s0,2),last_3s_m=round(advance,2),
                continues=bool(advance>1. and not drive.reason),reason=drive.reason,
                arrived=bool(drive.reason=='目标制动' and abs(drive.limit-drive.station)<cfg.STOP_TOLERANCE_M),
                peak_accel=round(drive.peak_accel,3),
                events=[(e['time_s'],e['action']) for e in traffic.events],
                trace=np.column_stack((tx,path,other[:,:3],speeds))[::3].round(3).tolist())

def main():
    output=HERE/('dynamic_before.json' if args.before else 'dynamic_after.json')
    if args.before and output.exists() and len(json.loads(output.read_text(encoding='utf8'))['cases'])==len(CASES)*len(SITES):
        raise FileExistsError("已有旧版基准，请勿覆盖")
    results=[]
    for site in SITES:
        for case in scenarios(site):
            row=simulate(site,case)
            print(site,case[0],row["gap_m"],row["static_gap_m"],row["stopped_in_path"],row["continues"],row["reason"],row['events'][:4],flush=True)
            results.append(row)
    report=dict(run=RUN.name,source=str(args.source),hz=HZ,
                assumptions=['主车取分段开场的实测位置、航向、速度、里程、踏板和转向，沿保存的最后版本路线起算。',
                  '停车车身来自原图后验估计，作为已知静止占用。仅保留单辆动态车，未叠加其他交通流、地面遮挡和 OCR。',
                  '银车用投影趋势与前后帧手动平滑重建，横穿、正对和侧后方为额外合成压力输入。提供确认后的位置和速度，短丢帧模式保留旧值。延迟确认在事发前 3.4 秒才发现目标并于事发前 2.6 秒确认运动。',
                  '15 Hz 简化自行车模型，车身矩形逐帧采样。发生重叠后不施加碰撞冲量，后续进度不代表实车可恢复。',
                  '停车压线指主车速度低于 0.1 m/s 时其姿态与银车随后 5.5 秒内任一轮廓相交。继续行驶指末 3 秒推进超过 1 米且无故障停车。'],
                trace_columns=['t','x','y','yaw_rad','other_x','other_y','other_yaw_rad','speed_mps'],
                knots=SITES,variants={site:list(scenarios(site)) for site in SITES},
                contacts=sum(r['contact'] for r in results),stopped_in_path=sum(r['stopped_in_path'] for r in results),
                continues=sum(r['continues'] for r in results),arrived=sum(r['arrived'] for r in results),
                safe_progress=sum(not r['contact'] and r['static_gap_m']>0. and (r['continues'] or r['arrived']) for r in results),
                cases=results)
    output.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')

if __name__=='__main__':
    main()
