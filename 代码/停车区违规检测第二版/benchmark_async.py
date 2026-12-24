"""第二版实录开环压测。只读存档，模拟 SDK 收发，不连接仿真器。"""
import argparse
from collections import Counter
from contextlib import closing
import csv
from functools import partial
from io import StringIO
import json
from pathlib import Path
from time import perf_counter, sleep
from types import SimpleNamespace

import cv2
import numpy as np
from metacar import CameraFrame, RegionInfo, SimCarMsg

from corpus import ART, RUNS, SPLITS, dump, image, read
from live_patrol import run, runtime
from pipeline import Perception


class FullLoad(Perception):
    """压测时每组均重算四路网络。重复照片仍由 Fusion 去重，不能多算巡检和编号票数。"""
    def process(self, sample, frames):
        self._cache.clear()
        result = super().process(sample, frames)
        repeated = set(result["duplicate_cameras"])
        result["fresh_cameras"] = [k for k in result["fresh_cameras"] if k not in repeated]
        return result


class Replay:
    def __init__(self, folder, hz):
        region_data = read(folder/"static.json")["vla_extension"]["regions"]
        regions = [RegionInfo.model_validate(r, by_name=True) for r in region_data]
        self.static = SimpleNamespace(vla_extension=SimpleNamespace(regions=regions))
        self.sent = 0
        self.data = []
        self.offsets = []
        captures = {}
        cache = {}
        for path in sorted((folder/"samples").glob("*.json")):
            s = read(path)
            s["sensor"]["v2x_cams"] = []
            m = SimCarMsg.model_validate(dict(s, trajectory=[], obstacles=[], traffic_light_groups=[]),
                                         by_name=True)
            images = []
            for b in s["images"]:
                if b["file"] not in cache:
                    cache[b["file"]] = image(folder/b["file"])
                images.append(CameraFrame(str(b["id"]), cache[b["file"]]))
            captures[round(m.scene_status.used_time, 4)] = m, images
        self.captures = len(captures)
        if not captures:
            raise ValueError("存档没有可回放的照片")
        self.live_archive = not (folder/"controls.csv").is_file()
        if self.live_archive:
            self._from_live(folder.with_suffix(".jsonl"), captures, hz)
            return
        # 保持原行驶时间，未拍照的时刻用最近一组照片。油门和转角沿用该组的回显。
        with (folder/"controls.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        ts = np.array([float(r["t_s"]) for r in rows])
        ticks = np.arange(ts[0], ts[-1], 1/hz) if hz else ts
        times = sorted(captures)
        x, y, yaw, speed = np.array([[float(row[k]) for row in rows]
                                     for k in ("x_m", "y_m", "yaw_deg", "speed_mps")])
        yaw = np.unwrap(yaw, period=360.)
        for t in ticks:
            j = np.searchsorted(times, round(t, 4), side="right")-1
            if j < 0:
                continue
            m, images = captures[times[j]]
            msg = m.model_copy(deep=True)
            msg.scene_status.used_time = float(t)
            pose, car = msg.pose_gnss, msg.main_vehicle
            row = rows[np.searchsorted(ts, t, side="right")-1]
            pose.pos_x, pose.pos_y, pose.ori_z, car.speed = (
                float(np.interp(t, ts, v)) for v in (x, y, yaw, speed))
            car.gear = type(car.gear)[row["gear_echo"]]
            car.brake = float(row["brake_echo"])
            self.data.append((msg, images))

    def _from_live(self, log, captures, hz):
        """第二版日志保留实际到帧节拍。缺图期间只复用过去的照片，底盘取逐帧回显。"""
        if hz:
            raise ValueError("第二版 JSONL 回放使用原始到帧节拍，请去掉 --hz")
        times = sorted(captures)
        elapsed = 0.
        with log.open(encoding="utf-8-sig") as stream:
            for line in stream:
                r = json.loads(line)
                elapsed += r.get("frame_wall_ms", 0.) / 1000.
                if "frame_seq" not in r:
                    continue
                j = np.searchsorted(times, round(r["t"], 4), side="right")-1
                if j < 0:
                    continue
                m, images = captures[times[j]]
                msg = m.model_copy(deep=True)
                msg.scene_status.used_time = r["t"]
                pose, car = msg.pose_gnss, msg.main_vehicle
                pose.pos_x, pose.pos_y, pose.ori_z = r["x"], r["y"], r["yaw"]
                car.gear, car.speed = type(car.gear)(r["gear"]), r["speed_mps"]
                car.throttle, car.brake, car.steering = r["throttle"], r["brake"], r["steering"]
                self.data.append((msg, images))
                self.offsets.append(elapsed)
        if not self.data:
            raise ValueError("日志和照片没有可配对的遥测")

    def get_scene_static_data(self):
        return self.static

    def main_loop(self):
        times = self.offsets or [m.scene_status.used_time for m, _ in self.data]
        start = perf_counter()-times[0]
        for t, (msg, images) in zip(times, self.data):
            sleep(max(0., start+t-perf_counter()))
            yield msg, images

    def set_vehicle_control(self, cmd, *, vla_extension=None):
        if vla_extension is not None or cmd.throttle and cmd.brake:
            raise ValueError("压测禁止提交或同时使用油门和刹车")
        self.sent += 1


def stats(values):
    if not values:
        return None
    return dict(zip(("p50", "p95", "max"), np.percentile(values, (50, 95, 100)).round(3).tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "torch", "cpu"), default="auto")
    parser.add_argument("--folder", type=Path, default=RUNS/SPLITS["test"][0])
    parser.add_argument("--serial", action="store_true", help="同一批遥测的同步对照，只用于离线测量")
    parser.add_argument("--hz", type=float, default=0, help="0 保留原时序，正值插值遥测并强制四路网络满载")
    args = parser.parse_args()
    if args.hz and (args.serial or not 1 <= args.hz <= 60):
        parser.error("满载压测仅适用于异步，输入频率范围为 1–60 Hz")
    cv2.setNumThreads(1)
    api = Replay(args.folder, args.hz)
    log = StringIO()
    model = FullLoad if args.hz else Perception
    with closing(model(device=args.device)) as vision:
        device = vision.detector.device
        hardware = device
        if device == "torch":
            import torch
            hardware = torch.cuda.get_device_name(0)
        print(f"{hardware}，{api.captures} 组照片，{len(api.data)} 帧遥测，离线模拟收发", flush=True)
        factory = runtime(vision)
        if args.serial:
            from patrol import Patrol
            factory = partial(Patrol, **factory.keywords)
        run(api, factory, log, device)
    events = list(map(json.loads, log.getvalue().splitlines()))
    rows = [r for r in events if "step_ms" in r]
    plans = {r["plan_seq"]: r for r in rows if "plan_seq" in r}
    for r in rows:
        if r["phase"] == "fault":
            raise RuntimeError(r.get("reason", "后台任务失败"))
    if (events[-1]["log_drops"] or len(rows) != len(api.data) or len(rows) != api.sent
            or (not args.serial and not plans)):
        raise RuntimeError("控制或规划不完整")
    summary = dict(source=args.folder.name, hardware=hardware, device=device, stress_hz=args.hz,
                   input_frames=len(rows), captures=api.captures, commands=api.sent,
                   serial=args.serial, steps_over_50ms=sum(r["step_ms"] > 50 for r in rows),
                   phases=dict(Counter(r["phase"] for r in rows)),
                   guards=dict(Counter(r["guard"] for r in rows if r.get("guard"))),
                   vision_drops=max(r.get("vision_drops", 0) for r in rows),
                   planning_drops=max(r.get("planning_drops", 0) for r in rows))
    summary["step_ms"] = stats([r["step_ms"] for r in rows])
    suffix = "_"+args.folder.name if api.live_archive else ""
    if args.serial:
        dump(ART/"async"/f"serial_{device}{suffix}.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    summary["distinct_plans"] = len(plans)
    summary["search_modes"] = dict(Counter(r["debug"].get("search_mode", "unknown") for r in plans.values()))
    summary["restart_checks"] = dict(Counter(r["restart_check"] for r in rows if "restart_check" in r))
    summary["local_ms"] = stats([r["plan"]["planning_ms"] for r in plans.values()])
    summary["stale_front_age_s"] = stats([r["front_age_s"] for r in rows if r["phase"] == "stale_camera"])
    for key in ("control_ms", "frame_wall_ms", "plan_age_s", "plan_wall_s"):
        summary[key] = stats([r[key] for r in rows if key in r])
    for key in ("pipeline_ms", "vision_ready_ms", "plan_wait_ms", "total_ms"):
        summary[key] = stats([r[key] for r in plans.values()])
    summary["four_camera_ms"] = stats([r["vision"]["total_ms"] for r in plans.values()
                                       if args.hz or r["fresh_count"] == 4])
    name = f"replay_{device}_{args.hz:g}hz" if args.hz else f"replay_{device}"
    dump(ART/"async"/(name+suffix+".json"), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
