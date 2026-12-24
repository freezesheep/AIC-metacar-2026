"""静态车辆和临时障碍的前视合成检查。与平台断开，使用项目的 Python 环境直接运行。"""
from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import shapely

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1] / "代码" / "停车区违规检测"
sys.path[:0] = [str(TASK), str(TASK/"tests")]
sys.dont_write_bytecode = True

from test_hazards import road, sample
from test_survey_drive import synthetic_scene
from perception.camera import Camera
from perception.hazards import HazardTracker
from perception.vehicle import find_cars
from control.loop_drive import LoopDrive
from navigation.feedback import Feedback
from navigation.connector import sample_segments
from platform_api import observation


def render(row, layout, *, textured=False):
    """前视静态平面投影。轮廓、玻璃、轮胎和白条沿用项目单元测试的颜色。"""
    frame = road()
    model = Camera(row["sensor"]["ego_rgb_cams"][0], row["pose_gnss"], frame.shape)
    if textured:
        # 浅灰地面接缝随车身位姿改变，用于区分“图像完全重复”和“未检测到目标”。
        for edge in model.project([(x, 3.) for x in range(3, 51)]):
            if np.isfinite(edge).all() and 0 < edge[0] < 639 and 242 < edge[1] < 410:
                u, v = map(round, edge)
                cv2.line(frame, (u-4, v), (u+4, v), (154, 164, 164))
    for kind, x, y in sorted(layout, key=lambda v: v[1], reverse=True):
        vehicle = kind not in ("cone", "fence")
        # 模拟正对镜头的侧车身，车底取近侧的接地点。
        foot = np.array([x-(.925 if vehicle else 0.), y])
        depth = float((foot-model.origin[:2]) @ model.forward)
        if depth < .5:
            continue
        u, bottom = map(round, model.project([foot])[0])
        px = model.fx/depth
        if kind == "cone":
            w, h = max(1, round(.23*px)), max(2, round(.72*px))
            cv2.fillConvexPoly(frame, np.int32([[u-w,bottom], [u+w,bottom],[u,bottom-h]]), (5,93,240))
            d = max(1,w//2)
            cv2.line(frame, (u-d,bottom-h//2), (u+d,bottom-h//2), (235,235,235), max(1,h//9))
        elif kind == "fence":
            w, h = round(1.2*px), round(.85*px)
            for i in range(6):
                fill = (5,55,240) if i%2 == 0 else (235,235,235)
                cv2.rectangle(frame,(u-w+i*w//3,bottom-h),(u-w+(i+1)*w//3-1,bottom),fill,-1)
        else:
            w,h,r = round(2.3*px),round(1.68*px),max(1,round(.27*px))
            body = {"silver":(148,138,125),"red":(20,20,172),"blue":(190,15,15),"green":(23,154,23)}[kind]
            cv2.rectangle(frame,(u-w,bottom-h),(u+w,bottom-r),body,-1)
            cv2.rectangle(frame,(u-3*w//4,bottom-h+1),(u+3*w//4,bottom-h+h//3),(91,51,23),-1)
            for p in (u-2*w//3,u+2*w//3):
                cv2.circle(frame,(p,bottom-r),r,(48,28,21),-1)
    return frame, model


def visual(layout, drift=0., *, textured=False):
    tracker = HazardTracker()
    matched, located, extras = set(), set(), set()
    flags, first_hit = set(), set()
    for i in range(9):
        row = sample(i*.2, x=i*.30)
        visible = [(k,x,y+drift*i*.2 if k == "silver" else y) for k,x,y in layout]
        frame, cam = render(row, visible, textured=textured)
        hits = tracker.observe(row, {"front":frame})
        cues = find_cars(frame, cam)
        # 距离门限按相机估计车心和地面点分别检查。每个时刻一对一匹配。
        usable = [h for h in hits if h.confirmed]
        pairs = []
        for j,(k,x,y) in enumerate(visible):
            kind = {"cone":"barrier", "fence":"barrier", "silver":"vehicle"}.get(k, "parked")
            if any(h.kind == kind and math.dist((h.x,h.y),(x,y)) <= (.90 if kind=="barrier" else 1.50)
                   for h in hits):
                first_hit.add(j)
            for m,h in enumerate(usable):
                dist = math.dist((h.x,h.y),(x,y))
                if h.kind==kind and dist<=(.90 if kind=="barrier" else 1.50):
                    pairs.append((dist,j,m))
            if kind=="parked" and any(not c["coarse"] and math.dist(c["center"],(x,y))<=1.5 for c in cues):
                located.add(j)
        seen, used = set(), set()
        for _,j,m in sorted(pairs):
            if j in seen or m in used:
                continue
            seen.add(j)
            used.add(m)
            if usable[m].moving:
                flags.add(j)
        extras.update(h.track_id for m,h in enumerate(usable) if m not in used)
        matched.update(seen)
    return dict(objects=layout, detected_indices=sorted(first_hit), confirmed_indices=sorted(matched), moving_indices=sorted(flags),
                static_body_cue_indices=sorted(located), unmatched_confirmed_track_count=len(extras))


def drive_case(layout, *, textured=False):
    """合成前视图送入实际控制循环，侧后方为无障碍路面。15 Hz、两帧踏板转向延迟。"""
    _,msg,frames = synthetic_scene()
    drive = LoopDrive(msg, sample_segments((-.15,0.,0.),[(45.,0.)])[:,:3])
    nav = Feedback([],[])
    drive.enable_feedback(nav,msg)
    car,pose = msg.main_vehicle,msg.pose_gnss
    x,y,yaw = pose.pos_x-1.1,pose.pos_y,0.
    delay = deque([(0.,0.,0.)]*2)
    positions, costs, first_hit = [], [], {}
    obstacles = []
    for k,a,b in layout:
        if k=="cone":
            obstacles.append(shapely.Point(a,b).buffer(.23))
        elif k=="fence":
            obstacles.append(shapely.box(a-.1,b-1.2,a+.1,b+1.2))
        else:
            obstacles.append(shapely.box(a-.925,b-2.3,a+.925,b+2.3))
    for step in range(15*50):
        msg.scene_status.used_time = step/15
        frames[0].frame,_ = render(observation(msg),layout,textured=textured)
        start = perf_counter()
        cmd = drive.update(msg,frames)
        costs.append(1000*(perf_counter()-start))
        for j, (kind, a, b) in enumerate(layout):
            label = "barrier" if kind in ("cone","fence") else "parked"
            if any(h.kind == label and h.confirmed and math.dist((h.x,h.y),(a,b)) <=
                   (.90 if label == "barrier" else 1.5) for h in nav.traffic.items):
                first_hit.setdefault(j, round(pose.pos_x,2))
        positions.append((pose.pos_x,pose.pos_y,yaw))
        if drive.parked:
            break
        car.gear = cmd.gear
        delay.append((cmd.throttle,cmd.brake,cmd.steering))
        car.throttle,car.brake,car.steering = delay.popleft()
        v = car.speed
        car.speed = max(0., v+(180*car.throttle-48*car.brake-.18)/15)
        ds = (v+car.speed)/30
        turn = -math.tan(.7*car.steering)*ds/2.7
        x += ds*math.cos(yaw+turn/2)
        y += ds*math.sin(yaw+turn/2)
        yaw += turn
        pose.pos_x,pose.pos_y = x+1.1*math.cos(yaw),y+1.1*math.sin(yaw)
        pose.ori_z = -math.degrees(yaw)%360
    bodies = shapely.polygons(drive.size.corners(positions))
    clearance = [round(float(shapely.distance(bodies,h).min()),3) for h in obstacles]
    return dict(objects=layout, textured=textured, complete=drive.result()["completed"], reason=drive.reason,
                duration_s=round(step/15,3), body_clearance_m=min(clearance), clearance_by_object_m=clearance,
                ego_x_first_confirmed_m=first_hit,
                route_m=round(drive.limit,2), actual_end_x=round(pose.pos_x,2),
                actions=[e["action"] for e in nav.traffic.events],
                update_p95_ms=round(float(np.percentile(costs,95)),2),update_max_ms=round(max(costs),2),
                frames_over_66ms=sum(ms>1000/15 for ms in costs), frames=len(costs))


def main():
    single = {}
    for kind in ("red","blue","green","silver","cone","fence"):
        layouts = [[(kind,x,y)] for x in (10.,15.,20.) for y in (-4.,0.,4.)]
        cases = [visual(layout) for layout in layouts]
        single[kind] = dict(tests=len(cases), detected=sum(bool(c["detected_indices"]) for c in cases),
                            confirmed=sum(bool(c["confirmed_indices"]) for c in cases),
                            located=sum(bool(c["static_body_cue_indices"]) for c in cases),
                            false_motion=sum(bool(c["moving_indices"]) for c in cases),
                            false_motion_at=[c["objects"][0][1:] for c in cases if c["moving_indices"]],
                            misses=[c["objects"] for c in cases if not c["confirmed_indices"]])
    mixed = {
        "spread":[("red",11,-5),("silver",11,5),("cone",13,-1.6),("cone",13,1.6),("fence",12,0)],
        "behind_parked":[("red",10,0),("cone",15,0),("fence",17,0)],
        "partly_behind":[("red",10,0),("silver",13,3.8),("cone",12,-4)],
        "nearby_cones":[("cone",14,-.55),("cone",14,0),("cone",14,.55)],
        "independent_cones":[("cone",14,-1.8),("cone",14,0),("cone",14,1.8)],
        "two_fences":[("fence",13,-2),("fence",13,2)],
    }
    track = {k:visual(v) for k,v in mixed.items()}
    track["crossing"] = visual([("silver",12.,-2.)], drift=2.5)
    for k in ("cone","fence","silver"):
        track["textured_20m_"+k] = visual([(k,20.,0.)], textured=True)
    trials = {
        "staggered":[("cone",17,0),("cone",24,-3),("cone",29,0)],
        "shift_last":[("cone",17,0),("cone",24,-3),("cone",29,1.5)],
        "three_cones":mixed["independent_cones"],
        "two_fences":mixed["two_fences"],
        "paint_and_cone":[("red",18,-.5),("cone",20,3)],
        "paint_mirror":[("blue",18,.5),("cone",20,-3)],
        "behind_parked":mixed["behind_parked"],
    }
    cycles = {k:drive_case(v) for k,v in trials.items()}
    cycles["textured_staggered"] = drive_case(trials["staggered"], textured=True)
    result = dict(sample_model="Synthetic 640x480 front camera. Single/mixed trials use 9 frames at 5 Hz. "
                  "Closed loop checks one 45 m straight with 2-frame latency, no OCR, scoring or platform.",
                  single=single, mixed=track, closed_loop=cycles)
    (HERE/"vision_results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    main()
