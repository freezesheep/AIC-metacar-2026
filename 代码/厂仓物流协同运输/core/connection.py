"""SDK 连接与逐局日志。禁止误接其它题。"""

import hashlib
import json
import time
from datetime import datetime

from metacar_multiagent import ScenarioAPIError, ScenarioTaskAPI

from core.modes import PROFILES, identify
from core.world import CFG, ROOT, pretty

SUCCESS = {"Complete", "Completed"}
TERMINAL = SUCCESS | {"Failed", "TimedOut", "Cancelled", "Canceled", "Aborted", "Ended"}


def digest():
    h = hashlib.sha256()
    for pattern in [
        "*.py",
        "config/*.json",
        "core/*.py",
        "control/*.py",
        "planning/*.py",
        "requirements.txt",
    ]:
        for p in sorted(ROOT.glob(pattern)):
            h.update(p.relative_to(ROOT).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def encode(x):
    if hasattr(x, "model_dump"):
        return x.model_dump(mode="json", by_alias=True)
    if hasattr(x, "tolist"):
        return x.tolist()
    raise TypeError(type(x).__name__)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, default=encode)


class Log:
    def __init__(self):
        self.requested_mode = self.mode = "2+2"
        self.wait_seconds = 0.0
        self.skipped_connections = 0
        self.dir = ROOT / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.dir.mkdir(parents=True)
        self.f = (self.dir / "run.log").open("w", encoding="utf-8", buffering=1)
        self.track = (self.dir / "trace.jsonl").open("w", encoding="utf-8", buffering=1)
        self.t0 = time.monotonic()
        self.code = digest()
        self.events = []
        self.final_events_read = False
        self.actions = []
        self.seq = 0
        self.peaks = {}
        self.shifts = []
        self.active_shifts = {}
        self.transport = {}
        self.lastzone = {}
        self.objs = set()
        self.overruns = 0
        self.stale_holds = 0
        self.unobserved = 0
        self.command_conflicts = 0
        self.cargo_nontransport_frames = 0
        self.uturns = []
        self.reverse_entries = []
        self.scan_windows = []
        self.timing = {}
        self.rechecks = 0
        self.distances = {}
        self.say(CFG["version"], self.dir.name, self.code[:12])
        self.say("日志目录", self.dir)
        self.save("version.json", {"version": CFG["version"], "sha256": self.code, "config": CFG})

    def say(self, *items):
        msg = f"{time.monotonic() - self.t0:6.2f} " + " ".join(str(a) for a in items)
        print(msg, file=self.f)
        print(msg, flush=True)

    def save(self, name, obj):
        (self.dir / name).write_text(dump(obj), encoding="utf8")

    def read_events(self, api):
        for ev in api.get_events(self.seq):
            if ev.sequence <= self.seq:
                continue
            self.seq = ev.sequence
            self.events.append(ev.model_dump(mode="json"))
            self.say(
                "平台事件", ev.elapsed_seconds, ev.event_type, ev.message, ev.vehicle_id, ev.object_id
            )
            self.save("events.json", self.events)

    def monitor(self, cars):
        for c in cars:
            z = c.zone
            mode = (z["road"], z["mode"]) if z else None
            if self.lastzone.get(c.id) != mode:
                self.say(
                    c.name, "限速切换", z if z else "驶离", pretty(c.p), round(abs(c.v) * 3.6, 2), "km/h"
                )
                self.lastzone[c.id] = mode
            p = self.peaks.setdefault(
                c.name,
                {
                    "max_kmh": 0.0,
                    "reverse_max_kmh": 0.0,
                    "marked_max_kmh": 0.0,
                    "over_15_5_samples": 0,
                    "over_limit_samples": 0,
                    "max_target_kmh": 0.0,
                    "at_50_samples": 0,
                    "full_throttle_samples": 0,
                },
            )
            val = round(abs(c.v) * 3.6, 3)
            p["max_kmh"] = max(p["max_kmh"], val)
            if c.v < 0:
                p["reverse_max_kmh"] = max(p["reverse_max_kmh"], val)
            p["max_target_kmh"] = max(p["max_target_kmh"], round(c.speed * 3.6, 2))
            p["at_50_samples"] += int(val >= 49.5)
            p["full_throttle_samples"] += int(c.speed > 12 and c.throttle >= 0.99)
            if z and z["mode"] == "区内":
                if val > z["limit"] and val > p["marked_max_kmh"]:
                    self.say("限速区超出标值", c.name, z["road"], val, "km/h", pretty(c.p), c.why)
                p["marked_max_kmh"] = max(p["marked_max_kmh"], val)
                p["over_15_5_samples"] += int(val > 15.5)
                p["over_limit_samples"] += int(abs(c.v) * 3.6 > z["limit"])

    def measure_stops(self, cars, controls, now):
        for c in cars:
            if c.cargo:
                continue
            prev = self.active_shifts.get(c.id)
            if not c.mission or c.mission[0] != "settle":
                if prev:
                    prev["end_s"] = round(now, 3)
                    prev["end_mps"] = round(float(c.v), 3)
                    self.active_shifts.pop(c.id)
                continue
            if not prev:
                prev = {
                    "car": c.name,
                    "key": c.mission[1],
                    "start_s": round(now, 3),
                    "start_mps": round(float(c.v), 3),
                    "room_m": round(c.remaining, 2),
                    "moving_peak_brake": 0.0,
                    "emergency_frames": 0,
                    "min_remaining_m": round(c.remaining, 2),
                }
                self.shifts.append(prev)
                self.active_shifts[c.id] = prev
            if abs(c.v) >= 0.12:
                prev["moving_peak_brake"] = max(
                    prev["moving_peak_brake"], round(controls[c.id].brake, 3)
                )
                prev["emergency_frames"] += int(c.hard_brake or controls[c.id].brake >= 0.99)
            prev["min_remaining_m"] = min(prev["min_remaining_m"], round(c.remaining, 2))

    def sample(self, now, ts, cars, commands, lights, objects, latency, sig):
        data = []
        for c in cars:
            cmd = commands[c.id]
            data.append(
                {
                    "name": c.name,
                    "xy": pretty(c.p),
                    "heading": round(c.h, 4),
                    "v": round(c.v, 3),
                    "target": round(c.speed, 3),
                    "zone": c.zone,
                    "cap": round(c.permitted, 3),
                    "job": c.goal,
                    "mission": c.mission,
                    "reverse": c.rev,
                    "sensor_age_s": round(getattr(c, "sensor_age", 0.0), 4),
                    "pose_age_s": round(getattr(c, "pose_age", 0.0), 4),
                    "hard_brake": bool(c.hard_brake),
                    "signal_distances_m": self.distances.get(c.id, {}),
                    "vehicle_state": c.state,
                    "feedback": c.feedback,
                    "reason": c.why,
                    "remaining": round(c.remaining, 2),
                    "error": round(c.offset, 2),
                    "stop": c.stop_info,
                    "boundary": c.boundary_info,
                    "accel": round(c.accel, 3),
                    "boost": round(c.boost, 3),
                    "cmd": [
                        round(cmd.throttle, 3),
                        round(cmd.brake, 3),
                        round(cmd.steering, 4),
                        cmd.gear.value,
                    ],
                }
            )
        nearby = [
            (o.kind, o.key, pretty(o.p), pretty(o.vel))
            for o in objects
            if o.kind not in ("cone", "fence", "guardrail")
        ]
        used = {k for c in cars if c.path for k, s in c.path.lights if -4.0 < s - c.path.s[c.idx] < 82.0}
        signs = {
            r: (lights[r].color, round(lights[r].seconds_until_change, 2)) for r in used if r in lights
        }
        print(
            dump(
                {
                    "t": round(now, 3),
                    "phase": ts.phase,
                    "intersection_owner": ts.intersection_owner,
                    "transport": self.transport,
                    "signals": ts.verified_signal_count,
                    "roadblock_active": ts.roadblock_active,
                    "scan_active": sig.active,
                    "marker_xy": pretty(sig.marker) if sig.marker is not None else None,
                    "patrol_xy": pretty(sig.moving) if sig.moving is not None else None,
                    "scan_vehicle": sig.scan_car,
                    "checkpoint_vehicle": sig.check_car,
                    "cars": data,
                    "lights": signs,
                    "obstacles": nearby,
                    "latency": round(latency, 3),
                    "timing": self.timing,
                }
            ),
            file=self.track,
        )

    def finish(self, reason, ts, sig, speeds):
        self.save("events.json", self.events)
        self.save("actions.json", self.actions)
        delivered = {
            v["berth"]
            for v in self.transport.values()
            if v["delivered"] and v["released"] and v["berth"]
        }
        result = {
            "version": CFG["version"],
            "sha256": self.code,
            "mode": self.mode,
            "requested_mode": self.requested_mode,
            "wait_seconds": round(self.wait_seconds, 2),
            "skipped_connections": self.skipped_connections,
            "base": "V2.10.0" if self.mode == "2+2" else "V1 单信号车调度",
            "stage": ("A→B→C优先、空闲车并行O、C确认后派F、环岛互斥及泊位交付"
                      if self.mode == "2+2" else "A→B→C→F、独立O、环岛互斥及泊位交付"),
            "transport": self.transport,
            "haul_decisions": getattr(self, "haul_decisions", []),
            "key_stops": self.shifts,
            "released_count": sum(v["released"] for v in self.transport.values()),
            "delivered_count": len(delivered),
            "receipts_complete": bool(
                sig and sig.complete and len(delivered) == (1 if self.mode == "1+1" else 2)
            ),
            "checkpoint_vehicle": sig.check_car if sig else None,
            "scan_vehicle": sig.scan_car if sig else None,
            "scan_granted": sig.scanned if sig else False,
            "roadblock_id": sig.block if sig else None,
            "roadblock_xy": pretty(sig.marker) if sig and sig.marker is not None else None,
            "closed_roads": sorted(sig.closed) if sig else [],
            "result": reason,
            "seconds": round(time.monotonic() - self.t0, 2) if ts is not None else 0.0,
            "run": self.dir.name,
            "platform_phase": ts.phase if ts else None,
            "verified": ts.verified_signal_count if ts else None,
            "known": {k: pretty(q) for k, q in sig.known.items()} if sig else {},
            "control_stalls": self.overruns,
            "stale_vehicle_holds": self.stale_holds,
            "initial_unsampled_vehicle_frames": self.unobserved,
            "all_braking_while_below_cruise": self.command_conflicts,
            "cargo_nontransport_frames": self.cargo_nontransport_frames,
            "uturns": self.uturns,
            "reverse_entries": self.reverse_entries,
            "scan_windows": self.scan_windows,
            "idle_rechecks": self.rechecks,
            "peaks": self.peaks,
            "acceleration_events": sum(e["event_type"] == "excessive_acceleration" for e in self.events),
            "speed_zone_events": sum(e["event_type"] == "speed_zone_violation" for e in self.events),
            "events": self.events,
            "final_events_read": self.final_events_read,
            "actions": self.actions,
            "signs": speeds.signs if speeds else {},
        }
        self.save("summary.json", result)
        self.say(
            "本轮结束",
            reason,
            "确认数",
            result["verified"],
            "已交付泊位",
            result["delivered_count"],
            "平台限速扣分事件",
            result["speed_zone_events"],
        )
        self.say("运行记录", self.dir)
        self.f.close()
        self.track.close()


def open_listener(port):
    # 一个启动周期只绑定一次。关闭旧局通道时保留监听和已排队的新连接。
    return ScenarioTaskAPI(listen=True, port=port, listen_timeout=None, timeout=6.0).start_listening()


def connect(port, listener, mode, log):
    """只读核验候选工单和首次状态，确认可运行后才交给控制循环。"""
    scenario, count = PROFILES[mode]
    started = time.monotonic()
    previous = None
    last_notice = started
    log.say(
        "等待元动力厂仓物流训练场景连接" if listener is not None else "主动连接场景",
        f"127.0.0.1:{port}，已锁定 {mode}（{scenario}）。请启动对应新局，持续等待不限时，Ctrl+C 取消。",
    )
    try:
        while True:
            api = (
                listener.new_channel()
                if listener is not None
                else ScenarioTaskAPI(port=port, timeout=6.0)
            )
            accepted = False
            try:
                api.connect()
                task = api.announced_task or api.get_task()
                actual = identify(task)
                if actual != mode:
                    raise ValueError(f"收到 {actual}（{task.scenario_id}），与所选模式不符")
                state = api.get_task_state()
                if state.phase in TERMINAL:
                    raise ValueError(f"{scenario} 场景已结束（{state.phase}），请关闭旧局并启动新局")
                if not state.phase.strip():
                    raise ValueError("场景尚未提供任务阶段")
                if state.total_destination_count not in (0, count):
                    raise ValueError("工单交付数量与所选模式不匹配")
                accepted = True
                return api, task, state
            except (ScenarioAPIError, OSError, ValueError) as exc:
                reason = str(exc).strip().rstrip("。")
            finally:
                if not accepted:
                    api.close()

            log.skipped_connections += 1
            now = time.monotonic()
            if reason != previous or now - last_notice >= 10.0:
                log.say(
                    f"跳过连接，{reason}。继续等待 {mode} 新局，"
                    f"已等待 {now - started:.1f} 秒，累计跳过 {log.skipped_connections} 次。"
                )
                previous, last_notice = reason, now
            if listener is None:
                time.sleep(1.0)
    finally:
        log.wait_seconds = time.monotonic() - started
