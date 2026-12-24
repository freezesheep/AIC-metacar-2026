"""python -B -m patrol.evaluate_delay

复用巡检场景和独立车模。仿真时钟上推迟整份规划的可见时刻，再叠加执行器迟滞。
输入是带偏差的合成轨迹，跳过图像、OCR 和平台通信。实测规划耗时仅作参考，
不推进仿真时钟，避免机器负载改变驾驶轨迹。
"""
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path

import cv2
import numpy as np

from planning.evaluate_scenarios import Case, World, stop_conflict, sweep
from . import Patrol
from .control import DRIVE, PARKING
from .realtime import Follower, Solution, Source, Timing
from .evaluate import CASES, local
from .plant import Plant


OUTPUT = Path(__file__).resolve().parents[1]/"artifacts"/"async"/"delay.json"
TIMING = Timing()


def scenario(index):
    cv2.setNumThreads(1)
    name, zones, actors, actuator_s, gain, _ = CASES[index]
    # 15/20 Hz 控制，7.5/10 Hz 规划。每轮组合两种处理延迟，均在软过期前换新。
    hz, lag = ((15, 2), (20, 3), (15, 3), (20, 4))[index % 4]
    dt = 1./hz
    world = World(Case(name, actors, half_road=150.), 9801+index)
    regions = [dict(type=kind, pos_x=x, pos_y=y, ori_z=-math.degrees(world.angle),
                    length=length, width=width)
               for kind, u, v, length, width in zones for x, y in [world.xy(u, v)]]
    restart = name == "after_park"
    car = Plant(*world.offset, yaw=world.angle, delay_s=actuator_s, gain=gain,
                startup_s=2.08, seed=300+index, gear=DRIVE if restart else PARKING)
    engine = Patrol(regions, timing=TIMING)
    control = Follower(TIMING, lambda: car.t)

    def state():
        return (*local(world, (car.x, car.y)), math.remainder(car.yaw-world.angle, math.tau),
                car.speed)

    pending, observations = deque(), deque()
    latest = active = first_park = departed = None
    clearance = math.inf
    contacts = 0
    coverage = distance = peak_speed = 0.
    parked = False
    times, ages, accels = [], [], []
    actions = Counter()
    guards = Counter()
    try:
        for tick in range(130*hz):
            t, sample = car.t, car.sample()
            frame = Source(tick+1, 0, t, sample)
            world.ego = state()
            if tick % 2 == 0:
                _, obs, grid = world.inputs(t)
                if name == "late_cones" and world.ego[0] < 5.5:
                    obs["tracks"] = []
                    grid[(grid == 4) | (grid == 5)] = 1
                prepared = engine.prepare(sample, obs, grid)
                times.append(prepared["total_ms"])
                times_by_camera = dict.fromkeys(obs["fresh_cameras"], t)
                pending.append((tick+lag, Solution(frame, prepared, times_by_camera)))
                observations.append((tick+lag//2, (frame, obs)))
            # 排队的结果只用于模拟传输时间，不能提前把新规划交给控制器。
            while pending and pending[0][0] <= tick:
                _, active = pending.popleft()
            while observations and observations[0][0] <= tick:
                _, latest = observations.popleft()
            metrics = {}
            out = control.follow(frame, active, latest, metrics)
            if "guard" in metrics:
                guards[metrics["guard"]] += 1
            plan = out["plan"]
            if active is not None:
                ages.append(t-active.src.t)
                coverage = out["route"]["coverage"]
                actions[plan["status"]] += 1
            cmd = out["command"]
            if cmd["throttle"] and cmd["brake"]:
                raise ValueError("油门制动冲突")
            if out["parked"] or (cmd["gear"] == PARKING and car.gear != PARKING):
                if (not plan.get("park_allowed") or not out["route"]["complete"]
                        or abs(car.speed) > .05 or stop_conflict(world.ego, t, actors)):
                    raise ValueError(f"{name} {t:.3f} s 驻车条件不满足")
            peak_speed = max(peak_speed, car.speed)
            accels.append(out["accel_mps2"] or 0.)
            if out["parked"]:
                if first_park is None:
                    first_park = t
                if not restart or t >= 16.:
                    parked = True
                    break
            if (restart and first_park is not None and departed is None and
                    plan["status"] == "reposition" and car.speed > .5):
                departed = t
            car.step(cmd, dt)
            end = state()
            distance += math.dist(world.ego[:2], end[:2])
            for actor in actors:
                gap = sweep(world.ego, end, t, car.t, actor)
                clearance = min(clearance, gap)
                contacts += int(gap <= 0.)
    finally:
        engine.close()
    passed = (parked and coverage == 1. and not contacts and car.peak_accel <= 5.
              and (not restart or (first_park < 2.65 and departed is not None)))
    row = dict(name=name, passed=bool(passed), control_hz=hz, plan_hz=hz/2,
               source_delay_s=round(lag*dt, 4), actuator_delay_s=actuator_s,
               actuator_jitter_s=car.jitter_s, gain=gain, plans=len(times), controls=len(accels),
               plan_age_ms_p50_p95_max=np.percentile(np.array(ages)*1000, [50, 95, 100]).round(3).tolist(),
               measured_plan_ms_p50_p95=np.percentile(times, [50, 95]).round(3).tolist(),
               seconds=round(car.t, 3), coverage=coverage, distance_m=round(distance, 3),
               peak_speed_mps=round(peak_speed, 4), peak_substep_mps2=round(car.peak_accel, 4),
               excess_frames=sum(abs(a) > 5. for a in accels), collision_intervals=contacts,
               min_gap_m=round(clearance, 4) if actors else None, parked=parked,
               first_park_s=None if first_park is None else round(first_park, 3),
               departed_s=None if departed is None else round(departed, 3), actions=dict(actions), guards=dict(guards))
    print(name, row["passed"], row["coverage"], row["min_gap_m"], row["peak_substep_mps2"], flush=True)
    return row


def main():
    with ProcessPoolExecutor(max_workers=3) as pool:
        cases = list(pool.map(scenario, range(len(CASES))))
    summary = dict(cases=len(cases), passed=sum(c["passed"] for c in cases),
                   collisions=sum(c["collision_intervals"] > 0 for c in cases),
                   parked=sum(c["parked"] for c in cases),
                   peak_substep_mps2=max(c["peak_substep_mps2"] for c in cases),
                   min_gap_m=min(c["min_gap_m"] for c in cases if c["min_gap_m"] is not None))
    report = dict(mode="synthetic_tracks_simulated_delays", brake_delay_s=TIMING.brake_delay(2.),
                  restart_brake_delay_s=TIMING.brake_delay(0.),
                  summary=summary, cases=cases)
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(summary)
    if summary["passed"] != len(cases):
        raise SystemExit("延迟回归未通过 " + ", ".join(c["name"] for c in cases if not c["passed"]))


if __name__ == "__main__":
    main()
