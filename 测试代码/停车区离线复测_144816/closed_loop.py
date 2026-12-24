"""本机离线闭环。沿用原控制器和场地，15 Hz，两帧踏板与转向响应延迟。
车辆观测用有限视距的理想坐标。锥桶可切换到相机投影和原实时检测器。无 SDK 连接或提交。
"""
import json
import math
from pathlib import Path
import sys
from collections import deque, Counter
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import shapely

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1] / "代码" / "停车区违规检测"
sys.path[:0] = [str(TASK), str(TASK / "tests")]
from test_survey_drive import synthetic_scene
from test_capture import scene
from metacar import GearMode
from patrol import begin_loop
from navigation import settings as cfg
from navigation.site import Size
from perception.camera import Camera
from perception.hazards import Hazard, HazardTracker
from perception.settings import CAR_WIDTH, CAR_LENGTH
from platform_api import observation

RUN = TASK / "runs" / "20261222_144816_716331"
def read(name):
    return json.loads((RUN / name).read_text(encoding="utf8"))

ORIGINAL = read("detect.json")["markers"]
CARS = [tuple(m["center"]) for m in ORIGINAL]
MOVED = [(17., 0.), (20., 12.), (24., 28.), (34., 0.), (33., 18.), (35., 36.)]
DENSE = [(17., 0.), (23., 23.), (23., 29.), (34., 0.), (29., 23.), (29., 29.)]
CONES = [(23., -6.), (21., 16.5), (26., 39.1)]
HZ = 15
CONE_RADIUS = .35
CONE_HEIGHT = .85
CLEAR_COLOR = (140, 155, 160)


class Inputs:
    """坐标模式只发布可见、已进入探测范围的目标，开场无法获得全图。"""
    def __init__(self, cars, cones, radius, camera_cones):
        self.cars, self.cones, self.radius = cars, cones, radius
        self.camera = HazardTracker() if camera_cones else None
        self.count = Counter()
        self.first = {}
        self.snapshot = ()
        self.last = -1.
        self.car_shapes = shapely.polygons(Size(CAR_LENGTH, CAR_WIDTH).corners(
            [(x, y, math.radians(m["heading_deg"])) for (x,y),m in zip(cars, ORIGINAL)]))

    def visible(self, ego, xy, own=None):
        if math.dist(ego, xy) > self.radius:
            return False
        # 视线被别的车辆截断时，不把遮挡后的目标直接交给控制器。
        mask = shapely.intersects(self.car_shapes, shapely.LineString([ego, xy]))
        if own is not None:
            mask[own] = False
        return not mask.any()

    def draw(self, msg, frames):
        """四路标定相机，按地面接触点和投影尺寸生成带反光带的橙锥。"""
        p = msg.pose_gnss
        ego = p.pos_x, p.pos_y
        visible = [xy for xy in self.cones if self.visible(ego, xy)]
        for f, cam in zip(frames, msg.sensor.ego_rgb_cams):
            f.frame[:] = CLEAR_COLOR
            if not visible:
                continue
            eye = Camera(cam.model_dump(), p.model_dump(), f.frame.shape)
            for xy in visible:
                ray = np.asarray(xy) - eye.origin[:2]
                z = float(ray @ eye.forward)
                if z < 1.:
                    continue
                u, v = map(round, eye.project([xy])[0])
                w = max(1, round(CONE_RADIUS*eye.fx/z))
                h = max(2, round(CONE_HEIGHT*eye.fy/z))
                cv2.fillConvexPoly(f.frame, np.int32([[u,v-h],[u-w,v],[u+w,v]]), (5,93,240))
                cv2.line(f.frame, (u-w//2,v-h//2), (u+w//2,v-h//2), (235,235,235), max(1,h//12))

    def observe(self, sample, frames, stationary=()):
        t = sample["scene_status"]["used_time"]
        if t <= self.last:
            return self.snapshot
        self.last = t
        pose = sample["pose_gnss"]
        ego = pose["pos_x"], pose["pos_y"]
        seen = []
        for i, xy in enumerate(self.cars):
            if self.visible(ego, xy, i):
                self.count[i] += 1
                seen.append(Hazard(*xy, cfg.PARKED_RADIUS_M, 0., 0., "parked", t,
                                   False, self.count[i] >= 2, 1000+i))
        if self.camera:
            seen.extend(self.camera.observe(sample, frames))
        else:
            for j, xy in enumerate(self.cones):
                if self.visible(ego, xy):
                    self.count[100+j] += 1
                    seen.append(Hazard(*xy, CONE_RADIUS, 0., 0., "barrier", t,
                                       False, self.count[100+j] >= 2, 2000+j))
        for h in seen:
            if h.kind != "barrier" or not h.confirmed:
                continue
            for j, xy in enumerate(self.cones):
                if math.dist((h.x,h.y), xy) <= 1.:
                    self.first.setdefault(j, (round(t, 2), round(math.dist(ego,xy), 2)))
        self.snapshot = tuple(seen)
        return self.snapshot


def run(name, cars, cones=(), radius=17., camera=False, *, actual_first=False, periodic=False, regions=None):
    static = scene(regions or read("static.json")["vla_extension"]["regions"])
    _, msg, frames = synthetic_scene()
    cam_type = type(msg.sensor.ego_rgb_cams[0])
    msg.sensor.ego_rgb_cams = [cam_type.model_validate(c, by_name=True)
                               for c in read("samples/00000.json")["sensor"]["ego_rgb_cams"]]
    obs = Inputs(cars, cones, radius, camera)
    if camera:
        obs.draw(msg, frames)
    first = obs.observe(observation(msg), {f.id: f.frame for f in frames})
    start = perf_counter()
    if actual_first:
        # 只复用原图开场。后续位姿已经改变，后续观测改为按视距和遮挡生成。
        from patrol import decode
        row = read("samples/00000.json")
        files = {im["id"]: im["file"] for im in row["images"]}
        for f in frames:
            f.frame = decode(RUN, files[f.id])
        drive, patrol = begin_loop(static, msg, frames)
        for f in frames:
            f.frame[:] = CLEAR_COLOR
    else:
        with patch.object(HazardTracker, "observe", return_value=first):
            drive, patrol = begin_loop(static, msg, frames)
    startup = (perf_counter()-start)*1000
    nav = patrol.feedback
    tr = nav.traffic
    tr.tracker = obs
    car, p = msg.main_vehicle, msg.pose_gnss
    x, y, yaw = p.pos_x-1.1, p.pos_y, 0.
    queued = deque([(0., 0., 0.)]*2)
    poses, times, speeds, work, edits = [], [], [], [], []
    initial = drive.points[:,:2].copy()
    events = 0
    for k in range(HZ*msg.scene_status.time_limit):
        t = msg.scene_status.used_time = k/HZ
        if camera and t-tr.scanned >= cfg.HAZARD_INTERVAL_S:
            obs.draw(msg, frames)
        # 车辆被多次观测后允许巡检规划使用其位置，绝不传入尚未看到的停车点。
        fixed = tuple(point for i,point in enumerate(cars) if obs.count[i] >= 3)
        if periodic and drive.station-nav.last_check >= cfg.GUIDANCE_STEP_M:
            nav.last_check = drive.station
            nav.stationary = fixed
            nav.sightings = drive.station, fixed
        elif not periodic and fixed != nav.stationary:
            nav.stationary = fixed
            nav.sightings = drive.station, fixed
        poses.append([p.pos_x,p.pos_y,yaw])
        times.append(t)
        speeds.append(car.speed)
        start = perf_counter()
        cmd = drive.update(msg, frames)
        ms = (perf_counter()-start)*1000
        work.append(ms)
        for e in tr.events[events:]:
            if e['action'] in ("绕行", "更换停车点", "绕行受阻", "让行", "恢复"):
                edits.append(dict(e, frame_ms=round(ms,2)))
        events = len(tr.events)
        if drive.parked:
            break
        car.gear = cmd.gear
        queued.append((cmd.throttle,cmd.brake,cmd.steering))
        car.throttle,car.brake,car.steering=queued.popleft()
        v = car.speed
        car.speed = max(0., v+(180*car.throttle-48*car.brake-.18)/HZ) if car.gear==GearMode.DRIVE else 0.
        ds = (v+car.speed)/(2*HZ)
        turn = -math.tan(.7*car.steering)*ds/2.7
        x += ds*math.cos(yaw+turn/2)
        y += ds*math.sin(yaw+turn/2)
        yaw += turn
        p.pos_x,p.pos_y = x+1.1*math.cos(yaw),y+1.1*math.sin(yaw)
        p.ori_z = -math.degrees(yaw)%360
    poses = np.asarray(poses)
    bodies = shapely.polygons(drive.size.corners(poses))
    body_gaps = shapely.distance(bodies, shapely.union_all(obs.car_shapes))
    cone_gaps = shapely.distance(bodies,shapely.MultiPoint(cones))-CONE_RADIUS if cones else None
    gap = float(body_gaps.min()) if not cones else min(float(body_gaps.min()),float(cone_gaps.min()))
    last = drive.result()
    lengths = np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1)
    near = [min((math.dist(pose[:2],point) for pose in poses[::5] if obs.visible(pose[:2],point,i)),
                default=None) for i,point in enumerate(cars)]
    approach = [round(d,2) if d is not None else None for d in near]
    stopped = "已驻车" if last['parked'] else ("持续让行" if tr.holding else "未驻车")
    if gap < .001:
        stopped="发生几何重叠"
    return dict(case=name, vehicle_xy=cars, cones=cones, radius_m=radius, cone_sensor="合成相机" if camera else "坐标",
                start_ms=round(startup,2), start_kind=nav.plan["kind"], initial_m=round(nav.original_m,2),
                final_m=round(float(drive.limit),2), travel_m=round(float(lengths.sum()),2),
                at_s=round(t,2), result=stopped, reason=last["reason"], completed=last["completed"],
                poses_in_clearance=int((body_gaps<cfg.BODY_MARGIN_M).sum()),
                min_vehicle_gap=round(float(body_gaps.min()),3),
                min_cone_gap=None if not cones else round(float(cone_gaps.min()),3),
                min_gap=round(gap,3), margin_ok=gap>=cfg.BODY_MARGIN_M,
                park_clear=bool(tr.avoidance.park_here and drive.parked),
                sighted_cars=len(fixed), nearest_visible_m=approach, confirmed_cones=len(obs.first),
                cone_first_s_and_m=obs.first, detours=sum(e["action"]=="绕行" for e in edits),
                reroutes=nav.reroutes, cone_center_dist_m=[round(float(np.linalg.norm(poses[:,:2]-pt, axis=1).min()),3) for pt in cones],
                max_abs_accel=round(float(drive.peak_accel),3),
                p95_ms=round(float(np.percentile(work,95)),2), peak_ms=round(max(work),2),
                frames_over_budget=sum(ms>1000/HZ for ms in work), frames=len(work),
                events=edits, start_path=initial[::4].round(3).tolist(),
                actual_path=poses[::4,:2].round(3).tolist(), end_xy=poses[-1,:2].round(2).tolist())


CASES = [
    ("原位置", CARS),
    ("六车移位", MOVED),
    ("原位置加三锥", CARS, CONES),
    ("移位加三锥", MOVED, CONES),
    ("密集布车加三锥", DENSE, CONES),
    ("移位加三锥短视距", MOVED, CONES, 9.),
    ("原位置加三锥相机", CARS, CONES, 17., True),
    ("移位加三锥相机", MOVED, CONES, 17., True),
]


if __name__ == "__main__":
    results = []
    for case in CASES:
        out = run(*case)
        print({k:v for k,v in out.items() if k not in ("events","start_path","actual_path","vehicle_xy","cones")},flush=True)
        results.append(out)
    (HERE/"closed_results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")

