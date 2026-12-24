"""只读历史样本，复用离线感知与栅格，验证第二版单步决策。用 python -B -m patrol.replay。

原始车辆仍按当时的指令行驶，下一帧不会响应本次输出。回放不能证明闭环避碰、
加速度达标或巡检完成。默认统计 drive，--images 包括感知，均排除文件读取、校验及写盘。
"""
from collections import Counter
import argparse
import json
import math
from time import perf_counter

import numpy as np

from corpus import ART, ROOT, RUNS, SPLITS, dump, read, image


def _photos(run):
    folder=RUNS/run
    snapshots=sorted((folder/"samples").glob("*.json"))
    if not snapshots:
        raise FileNotFoundError(folder/"samples")
    for i,path in enumerate(snapshots):
        sample=read(path)
        frames={str(r["id"]):image(folder/r["file"]) for r in sample["images"]}
        yield sample,{"frame":int(path.stem),"time_s":sample["scene_status"]["used_time"]},frames,i==len(snapshots)-1


def _records(run, step):
    path = ROOT / "output" / f"{run}_0_end_step{step}" / "frames.jsonl"
    with np.load(ART / "spacetime" / f"{run}.npz", allow_pickle=False) as data:
        grids = data["grid"]
    if not len(grids):
        raise ValueError(f"{run} 无栅格数据")
    with path.open(encoding="utf-8-sig") as stream:
        for i, (line, grid) in enumerate(zip(stream, grids, strict=True)):
            perception = json.loads(line)
            number = perception["frame"]
            sample = read(RUNS / run / "samples" / f"{number:05}.json")
            meta = perception["grid"]
            counts = np.bincount(grid.ravel(), minlength=len(meta["counts"]))
            pose = sample["pose_gnss"]
            if (number != i or sample["scene_status"]["used_time"] != perception["time_s"]
                    or math.dist((pose["pos_x"], pose["pos_y"]), perception["ego_xy_m"]) > .002
                    or list(grid.shape) != meta["shape"] or counts.tolist() != meta["counts"]):
                raise ValueError(f"{run} 第 {number} 帧样本与感知栅格不一致")
            yield sample, perception, grid, i == len(grids)-1


def _plain(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _violations(out, car):
    try:
        json.dumps(out, allow_nan=False, default=_plain)
    except ValueError:
        yield "non_finite"
    cmd, plan = out["command"], out["plan"]
    if cmd["gear"] not in (1, 3) or not (0 <= cmd["throttle"] <= 1 and 0 <= cmd["brake"] <= 1
                                       and -1 <= cmd["steering"] <= 1):
        yield "invalid_command"
    if cmd["throttle"] > 0 and cmd["brake"] > 0:
        yield "both_pedals"
    if cmd["throttle"] > 0 and (car["gear"] != 1 or cmd["gear"] != 1
                                or plan["status"] == "blocked" or not plan["path"]):
        yield "unsafe_throttle"
    retained = car["gear"] == 3 and plan["status"] == "blocked" and not out["parked"]
    if cmd["gear"] == 3 and not retained and (not plan["park_allowed"] or plan["status"] != "hold"
                             or abs(car["speed"]) > .05 or plan["debug"]["stop_exposed"]):
        yield "invalid_park"
    if out["parked"] and (cmd["gear"] != 3 or car["gear"] != 3):
        yield "unconfirmed_park"


def _bounds(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return None
    return dict(min=round(float(min(values)), 4), max=round(float(max(values)), 4))


def replay(run, step, images=False, device="cpu"):
    from patrol import Patrol

    regions = read(RUNS / run / "static.json")["vla_extension"]["regions"]
    engine = Patrol(regions,device=device)
    if images:
        from pipeline import Perception
        engine.vision=Perception(device=device)
    actions, phases, errors = Counter(), Counter(), Counter()
    blocked_causes = Counter()
    times, speeds, targets, observed_accels = [], [], [], []
    keyframes = []
    previous = None
    blocked = longest = episodes = parks = changed = 0
    try:
        records=_photos(run) if images else _records(run,step)
        for sample, perception, grid, last in records:
            start = perf_counter()
            out = engine.step(sample,grid) if images else engine.drive(sample, perception, grid)
            elapsed = (perf_counter() - start) * 1000.
            times.append(elapsed)
            plan, route = out["plan"], out["route"]
            state = (route["revision"], plan["status"])
            actions[plan["status"]] += 1
            phases[out["phase"]] += 1
            parks += int(out["command"]["gear"] == 3)
            if plan["status"] == "blocked":
                episodes += int(blocked == 0)
                blocked += 1
                longest = max(longest, blocked)
                debug = plan["debug"]
                if debug.get("sensor_gap"):
                    cause = "sensor_gap"
                elif debug["static_reject"] == debug["candidates"]:
                    cause = "static_margin"
                elif debug["unknown_reject"] == debug["candidates"]:
                    cause = "road_visibility"
                elif debug["collision_reject"] == debug["candidates"]:
                    cause = "moving_occupancy"
                else:
                    cause = "combined_constraints"
                blocked_causes[cause] += 1
            else:
                blocked = 0
            changed += int(previous is not None and state[0] != previous[0])
            issues = list(_violations(out, sample["main_vehicle"]))
            errors.update(issues)
            speeds.append(out["target_mps"])
            targets.append(out["target_accel_mps2"])
            observed_accels.append(out["accel_mps2"])
            if previous != state or issues or last or perception["frame"] % 50 == 0:
                entry = dict(frame=perception["frame"], time_s=perception["time_s"],
                             status=plan["status"], phase=out["phase"], drive_ms=round(elapsed, 2),
                             issues=issues)
                if "non_finite" not in issues:
                    entry.update(revision=route["revision"], coverage=route["coverage"],
                                 reason=route.get("reason"), plan_reason=plan.get("reason"),
                                 speed_mps=sample["main_vehicle"]["speed"], target_mps=out["target_mps"],
                                 target_accel_mps2=out["target_accel_mps2"], command=out["command"])
                keyframes.append(entry)
            previous = state
    finally:
        engine.close()
    return dict(run=run, input=device if images else "cached", frames=len(times),
                plan_status=dict(actions), phases=dict(phases),
                blocked_frames=actions["blocked"], blocked_episodes=episodes, longest_blocked_frames=longest,
                revision_changes=changed, park_commands=parks, violation_count=sum(errors.values()),
                blocked_signals=dict(blocked_causes),
                violations=dict(errors), target_mps=_bounds(speeds), target_accel_mps2=_bounds(targets),
                historical_accel_mps2=_bounds(observed_accels),
                drive_ms=dict(zip(("p50", "p95", "max"), np.percentile(times, [50, 95, 100]).round(2).tolist())),
                keyframes=keyframes)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images",action="store_true",help="逐组重新推理原始四路图像，耗时包括感知")
    parser.add_argument("--device",default="cpu")
    args=parser.parse_args()
    results = []
    for run, step in zip(SPLITS["test"], (2, 25), strict=True):
        row = replay(run, step, args.images, args.device)
        results.append(row)
        print({k: v for k, v in row.items() if k != "keyframes"}, flush=True)
    report = dict(mode="open_loop", runs=results,
                  frames=sum(r["frames"] for r in results),
                  violation_count=sum(r["violation_count"] for r in results))
    path=ART / "patrol" / ("images.json" if args.images else "replay.json")
    dump(path, json.loads(json.dumps(report, default=_plain, allow_nan=False)))
    if report["violation_count"]:
        raise SystemExit(f"存在决策异常，详见 {path}")


if __name__ == "__main__":
    main()
