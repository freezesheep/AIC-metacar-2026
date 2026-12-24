"""python -B -m patrol.evaluate_loops

模拟已有巡检路线上的短时相遇。只初始化实跑片段首帧的位姿和引导线，此后由
规划和执行器闭环决定路线。真值与观测分离，跳过相机、OCR、平台和碰撞响应。
假设平地无遮挡路面，无其他交通参与者。报告的 gap_m 是矩形分离轴间隙。
"""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import math

import cv2
import numpy as np

from planning.evaluate_scenarios import Actor, sweep, stop_conflict
from . import Patrol
from .control import DRIVE
from .plant import Plant
from .realtime import Follower, Solution, Source, Timing


REGIONS = [dict(type=0, pos_x=26.2, pos_y=0., length=30., width=6.),
           dict(type=1, pos_x=26.2, pos_y=26.1, length=40., width=40.)]
# 09:47 #400 和 09:13 #560 的已有引导线，重规划可随时替换。
EAST = [(46.69, 8.81), (48.26, 11.34), (48.57, 14.30), (47.56, 17.10),
        (45.44, 19.18), (42.88, 20.75), (40.32, 22.32), (37.93, 24.13), (35.94, 26.36)]
NORTH = [(37.94, 28.27), (36.09, 30.63), (33.86, 32.63), (31.58, 34.59),
         (29.31, 36.54), (27.03, 38.50), (24.66, 40.32), (21.78, 41.08), (18.86, 40.52)]


@dataclass(frozen=True)
class Trial:
    name: str
    speed: float = 2.85
    shift: float = 0.
    warm: bool = False
    blind: float = 0.
    turn: bool = False
    delay: float = .11
    lag: int = 2


TRIALS = (
    Trial("east"),
    Trial("east_warm", warm=True),
    Trial("east_fast", 3.1, .45, True, delay=.17, lag=3),
    Trial("east_slow", 2.6, -.45, True, delay=.08),
    Trial("east_blind", warm=True, blind=2.7),
    Trial("blind_fast", 3.25, .55, True, blind=3., delay=.18, lag=3),
    Trial("blind_full", warm=True, blind=9.),
    Trial("bend", 2.95, turn=True),
    Trial("bend_blind", 2.75, .45, blind=1.5, turn=True),
    Trial("bend_fast", 3.25, -.6, turn=True, delay=.2, lag=3),
    Trial("parked", 0.),
)


class Bend:
    """独立构造北行、四分之一圆、东行。角速度上界供 sweep 细分。"""
    label = "vehicle"
    vy = 0.

    def __init__(self, speed, shift):
        self.vx, self.omega, self.shift = speed, speed/4.55, shift

    def state(self, t):
        d = self.vx*(t-37.24)
        a = min(math.pi/2, max(0., d/4.55))
        return (12.35+4.55*(1.-math.cos(a))+max(0., d-4.55*a),
                32.15+self.shift+min(0., d)+4.55*math.sin(a), math.pi/2-a, self.vx)


def track(key, xy, velocity, motion, sigma, age):
    return dict(id=key, label="vehicle", xy_m=xy, vxy_mps=velocity, confidence=.87,
                confirmed=True, partial=False, missed_s=0., sigma_m=sigma, motion=motion,
                age_s=age, full_hits=2+int(age*4), cameras=["0"], predictions=[])


def observation(case, car, actor, elapsed, rng):
    x, y, angle, v = actor.state(car.t)
    if elapsed < case.blind or math.hypot(x-car.x, y-car.y) > 30.:
        return []
    # 东侧远处投影压缩距离，接近后偏差减小，视觉迟至约第 2.3 秒才正式判动。
    age = elapsed-case.blind
    bias = 0. if case.turn or not v else max(0., 3.6-1.5*elapsed)
    sigma = .32+.15*bias
    pos = ([x-.17, y-bias]+rng.normal(0., .12*sigma, 2)).tolist()
    moving = v and age >= (1.25 if case.turn else 2.25)
    state = "moving" if moving else "unknown" if v else "stationary"
    scale = v if case.turn else v*min(1., .48+.27*max(0., age-2.25))
    velocity = ([scale*math.cos(angle), scale*math.sin(angle)]+rng.normal(0., .08, 2)).tolist()
    obj = track(61, pos, velocity if moving else [0., 0.], state, sigma, age)
    if v and not moving and .15 <= age <= .65:
        obj["tentative_vxy_mps"] = [-.4, 2.1] if case.turn else [.5, -1.8]
    return [obj]


def scenario(case):
    cv2.setNumThreads(1)
    rng = np.random.default_rng(2809)
    if case.turn:
        start, x, y, angle, speed, guide = 35.69, 37.63, 28.62, 110.3, 3.11, NORTH
        actor = Bend(case.speed, case.shift)
    else:
        start, x, y, angle, speed, guide = 25.16, 46.95, 9.20, 48.36, 3.47, EAST
        actor = Actor(46.1+case.shift, 24.8+case.speed*28.8, 0., -case.speed)
    car = Plant(x, y, math.radians(angle), speed, DRIVE, case.delay, seed=23)
    car.t = start
    timing = Timing()
    engine = Patrol(REGIONS, timing=timing)
    follower = Follower(timing, lambda: car.t)
    engine.inspector.path = np.column_stack([np.interp(np.arange(49), np.arange(9)*6, col)
                                             for col in np.array(guide).T])
    engine.inspector.last_progress = start
    if case.warm:
        # 约 16 秒前的西侧带噪观测，切镜头后目标换号。只预热感知记忆。
        scene = car.sample()["scene_status"]["sub_scene_name"]
        for t in np.arange(5., 8.9, .2):
            obs = track(3, [6.4+.11*math.sin(t*4), 14.+t*2.81], [.02, 2.76], "moving", .42, t-4.)
            engine.traffic_routes.update(scene, t, dict(tracks=[obs]))
        for t in np.arange(9., start, .2):
            engine.traffic_routes.update(scene, t, dict(tracks=[]))
    grid = np.ones((200, 200), np.uint8)
    pending, cameras = deque(), deque()
    active = latest = first_match = first_detour = first_source = None
    clearance = math.inf
    distance = stopped = exposed = 0.
    try:
        for tick in range(180):
            t = car.t
            source = Source(tick+1, 0, t, car.sample())
            if tick % 2 == 0:
                tracks = observation(case, car, actor, tick/20., rng)
                obs = dict(time_s=t, ego_xy_m=[car.x, car.y], fresh_cameras=list("0123"),
                           tracks=tracks, warnings=[])
                plan = engine.prepare(source.sample, obs, grid)
                pending.append((tick+case.lag, Solution(source, plan, dict.fromkeys("0123", t))))
                cameras.append((tick+1, (source, obs)))
            if pending and pending[0][0] <= tick:
                _, active = pending.popleft()
            if cameras and cameras[0][0] <= tick:
                _, latest = cameras.popleft()
            out = follower.follow(source, active, latest, {})
            if active:
                matches = out["plan"]["debug"].get("route_matches", ())
                if first_match is None and matches:
                    first_match = round(t, 2)
                    first_source = matches[0].get("source")
                if first_detour is None and out["route"]["reason"] == "traffic":
                    first_detour = round(t, 2)
            before = car.x, car.y, car.yaw, car.speed
            if abs(car.speed) < .1:
                stopped += .05
                if stop_conflict(before, t, [actor]):
                    exposed += .05
            car.step(out["command"], .05)
            after = car.x, car.y, car.yaw, car.speed
            distance += math.dist(before[:2], after[:2])
            clearance = min(clearance, sweep(before, after, t, car.t, actor))
            if clearance <= 0.:
                break
    finally:
        engine.close()
    # 已有西侧连续观测时，应在东侧重新出现前就规避。冷启动下也应在正式判动前预警。
    if case.warm:
        forecast_ok = first_source == "memory" and first_detour is not None and first_detour < start+1.
    elif case.speed:
        forecast_ok = (first_source == "approach" and first_match is not None
                       and first_match < start+case.blind+(1.25 if case.turn else 2.25))
    else:
        forecast_ok = not stopped and first_match is None
    passed = (clearance > 0. and not exposed and distance > 10. and car.peak_accel <= 5.
              and forecast_ok)
    return dict(name=case.name, passed=passed, gap_m=round(clearance, 3), distance_m=round(distance, 2),
                stopped_s=round(stopped, 2), exposed_s=round(exposed, 2), match_t=first_match,
                source=first_source, forecast_ok=forecast_ok, detour_t=first_detour,
                peak_mps2=round(car.peak_accel, 2))


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(scenario, TRIALS))
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    raise SystemExit(int(not all(r["passed"] for r in rows)))
