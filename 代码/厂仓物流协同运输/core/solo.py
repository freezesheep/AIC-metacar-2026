"""V1 双车共享观测、分区搜索和动态交接。"""

import numpy as np
from metacar_multiagent import ScenarioCommandError

from core.cycle import Cycle
from core.mission import Signals, hint_shape, key_field
from core.safety import safe_speed
from core.scheduler import Scheduler
from core.transport import Transport
from core.world import CFG, dist, pos
from planning.cargo import adjust_bends, clear
from planning.reverse_entry import valid as valid_entry
from planning.global_planner import to_signal
from planning.local_planner import make_path
from planning.patrol import checkpoint_path, exit_access
from planning.rolling import missed_key


class SoloCycle(Cycle):
    """当前能交互的车辆优先读取现场铭牌，保留另一辆车的最低刷新频率。"""

    def order(self, cars, sig, t):
        order = super().order(cars, sig, t)
        if any(c.id not in self.seen or t - self.seen[c.id] > 0.55 for c in order):
            return order
        return sorted(order, key=lambda c: not getattr(c, "reading_now", False))


class SoloSignals(Signals):
    """B 只允许用本车当前观测的铭牌。A、C、F 和 O 沿用信号车权限。"""

    @property
    def remaining(self):
        return self._remaining if hasattr(self, "_remaining") else super().remaining

    def observe(self, ts, obs, cars):
        super().observe(ts, obs, cars)
        states = {self.names[x.object_id]: x.state.lower() for x in ts.shared_task_objects
                  if x.object_id in self.names}
        waiting = [k for k in self.ids if states.get(k) != "verified"]
        if len(waiting) == 3 - self.confirmed:
            waiting.sort(key=lambda k: states.get(k) not in ("ready", "key_visible"))
            self._remaining = waiting
        else:
            self._remaining = super().remaining
        if self.confirmed >= 3:
            return
        for o in obs:
            if o.vehicle_id not in cars or not cars[o.vehicle_id].cargo:
                continue
            for x in o.visible_objects:
                if x.object_id not in self.names:
                    continue
                if x.position is not None:
                    self.remember(x.object_id, pos(x.position), cars[o.vehicle_id].name)
                elif x.relative_position is not None:
                    self.remember(
                        x.object_id, pos(o.position) + pos(x.relative_position), cars[o.vehicle_id].name
                    )

    def submit(self, api, obs, cars, now):
        if self.pending is not None and now - self.pending > 5:
            self.pending = None
        if not self.remaining or self.remaining[0] != "B" or self.pending is not None:
            return super().submit(api, obs, cars, now)
        oid = self.ids["B"]
        for ob in obs:
            c = cars.get(ob.vehicle_id)
            if not c or not c.cargo or now < self.retry.get(oid, 0):
                continue
            for obj in ob.visible_objects:
                if (
                    obj.object_id != oid
                    or obj.state.lower() != "key_visible"
                    or not 0 <= obj.distance_m <= CFG["key_m"]
                ):
                    continue
                key, fmt = key_field(obj.hint or "", "B")
                if not key:
                    continue
                try:
                    ack = api.interact(c.id, oid, "submit_key", {"key": key})
                    granted, info = bool(ack.granted), ack.message
                except ScenarioCommandError as exc:
                    granted, info = False, str(exc)
                record = {
                    "t": round(now, 3),
                    "car": c.name,
                    "action": "submit_key",
                    "target": "B",
                    "granted": granted,
                    "distance": round(obj.distance_m, 2),
                    "format": fmt,
                    "hint_shape": hint_shape(obj.hint),
                    "message": info.replace(obj.hint, "[已隐藏]").replace(key, "[已隐藏]"),
                }
                self.log.actions.append(record)
                self.log.say("运输车顺路确认", record)
                self.retry[oid] = now + 0.5
                if granted:
                    self.pending = now
                return True
        return super().submit(api, obs, cars, now)


class SoloTransport(Transport):
    """搜索期间沿用运输调度的 haul 状态，交接后正常选入口。"""


def _right_of_way(c, other, lights):
    # 只解除来自另一辆静止红灯车的未来路径预占。真实车身、动态障碍和红灯保护照常执行。
    if not c.path or not other.path or c.rev or other.rev or abs(other.v) > 0.22:
        return False
    if max(c.sensor_age, other.sensor_age) > 0.6 or max(c.pose_age, other.pose_age) > 0.30:
        return False
    if abs(c.u @ other.u) > 0.8 or dist(c.p, other.p) > 60:
        return False
    for rid, x in other.path.lights:
        remain = x - (other.path.s[-1] - other.remaining) - other.dim[0] / 2
        lamp = lights.get(rid)
        if not (0.3 < remain < 18 and lamp and lamp.color == "red"):
            continue
        for own, s in c.path.lights:
            ahead = s - (c.path.s[-1] - c.remaining)
            lamp = lights.get(own)
            if -24 < ahead < 36 and ((lamp and lamp.color == "green") or (own, s) in c.path.cleared):
                return True
    return False


def solo_speed(c, lights, objects, m, wait=999.0):
    peer = getattr(c, "relay_peer", None)
    if peer and wait < 80 and _right_of_way(c, peer, lights):
        wait = 999.0
    return safe_speed(c, lights, objects, m, wait)


class SoloScheduler(Scheduler):
    """两车协同搜索，实测位置优先，交互失败时由信号车接手。"""

    def __init__(self, m, cars, log):
        super().__init__(m, cars, log)
        if len(self.patrols) != 1 or len(cars) != 2:
            raise ValueError("双车模式需要一辆运输车和一辆信号车")
        self.scout = self.patrols[0]
        self.truck = next(c for c in self.cars if c.cargo)
        self.scout.relay_peer = self.truck
        self.truck.relay_peer = self.scout
        self.targets = {}
        self.narrow = {r for gate in m.gates for r, *_ in m.nearest(gate, None, 1.95, n=2)}
        self.extend_at = {}
        self.progress = {}
        self.scout_min = self.front.minimum.copy()
        self.b_failed = False
        self.probe = None
        self.probes = None
        self.probe_retry = {}
        self.read_since = None
        self.released = False
        self.next_o = 0.0
        self.o_target = None
        self.signal_target = None
        self.wait_event = None

    def idle(self, c, now, why="等待新任务", pause=0.0):
        self.targets.pop(c.id, None)
        super().idle(c, now, why, pause)

    def start_probe(self, sig, now):
        c = self.scout
        label = sig.remaining[0]
        q = sig.known.get(label)
        for key, access in self.probes:
            if q is None and (sig.confirmed, key) in self.checked_branches:
                continue
            if now < self.probe_retry.get(key, 0):
                continue
            if q is not None and not access.contains(q):
                continue
            if q is None and (len(sig.known) < 2 and self.front.search_age < 80):
                continue
            if q is None and max(self.scout_min[self.front.mask[key]]) < 25:
                continue
            if set(access.chain) & (self.m.closed | self.m.avoid | self.m.stop | set(c.banned)):
                continue
            route = access.reachable(self.m, c, access.probe)
            if not route or not clear(self.m, c, route[1]):
                self.probe_retry[key] = now + 6
                continue
            self.targets.pop(c.id, None)
            self.probe = (key, access)
            self.plan(c, ("branch", "approach"), route[1], "驶向支路探查入口", now)
            return True
        return False

    def advance_probe(self, sig, now):
        c = self.scout
        key, access = self.probe
        state = c.mission[1]
        label = sig.remaining[0] if sig.remaining else None
        q = sig.known.get(label)
        if state == "approach" and (not label or (q is not None and not access.contains(q))
                                    or set(c.path.roads) & self.m.closed):
            self.idle(c, now, "更新支路目标")
            self.probe = None
            return
        if state in ("read", "exit") and set(c.path.roads) & self.m.closed:
            self.idle(c, now, "支路已封闭，重新选路")
            self.probe = None
            self.probe_retry[key] = now + 15
            return
        if c.remaining > 0.86 or abs(c.v) >= 0.12:
            if self.stalled(c, now):
                self.probe_retry[key] = now + 12
                self.probe = None
            return
        if state == "approach":
            full = access.track(self.m, c)
            if full and valid_entry(self.m, c, full):
                path = access.aim(self.m, c, full, q) if q is not None else full
                if path and valid_entry(self.m, c, path):
                    self.read_since = None
                    path.backin = True
                    self.probe_path = path
                    self.plan(c, ("branch", "read"), path, "支路倒入探查", now, True)
                    return
        elif state == "read":
            if q is None:
                self.checked_branches.add((sig.confirmed, key))
            if q is not None and dist(c.p, q) <= CFG["key_m"]:
                if self.read_since is None:
                    self.read_since = now
                if now - self.read_since < 2:
                    return
            path = exit_access(self.m, c, access, self.probe_path)
            if not path or not clear(self.m, c, path):
                c.goal = "等待支路出口净空"
                return
            self.plan(c, ("branch", "exit"), path, "沿已验证支路驶出", now)
            return
        self.probe = None
        self.probe_retry[key] = now + 15
        self.front.finish(key, now)
        self.idle(c, now, "支路复核后重新调度")

    def search(self, c, label, now):
        # 按真实车道可达性和沿途新增覆盖排序。运输车经过的区域仍允许信号车复核。
        front = self.front
        peer = c.relay_peer
        reserved = self.targets.get(peer.id)
        unseen = front.minimum > 25
        fresh = front.active_min > 25
        weights = 9 * unseen + 5 * fresh + 4 * (self.scout_min > 25)
        if c.cargo:
            weights = 10 * unseen + 6 * fresh
        gain = {k: float(weights[mask].sum()) for k, mask in front.mask.items()}
        if reserved:
            gain[reserved] = 0
        penalties = {r: 600 for r in self.narrow} if c.cargo else {}
        choices = []
        for key, band in front.bands.items():
            if key in (reserved, self.targets.get(c.id)) or now - band.visited < 12:
                continue
            for rid in key.split("/"):
                dead_end = rid in self.m.culdesac
                if dead_end:
                    continue
                if not self.m.roads[rid].successor_ids:
                    continue
                lane = self.m.lanes[rid][0]
                end = lane[int(len(lane) * 0.66)]
                if dist(end, c.p) < 9 or dist(end, self.m.center) < 26:
                    continue
                if c.cargo and self.m.checkpoint is not None and dist(end, self.m.checkpoint) < 55:
                    continue
                route = self.m.search(c, end, 1.2, goalroad=rid, ban=c.banned, penalties=penalties)
                if not route:
                    continue
                cost, roads, _, _ = route
                along = {front.sections[r] for r in roads[1:-1] if r in front.sections} - {key}
                reward = gain[key] + 0.65 * sum(gain[k] for k in along)
                # 环岛各辐射方向等权，优先核查尚未覆盖的连接路段，随时间转为全图搜索。
                delta = np.abs(band.mid - self.m.center)
                if min(delta) < 12 and 90 < max(delta) < 150 and gain[key] > 40:
                    reward += max(0, 850 - 5 * self.front.search_age)
                if c.cargo and rid in self.narrow:
                    continue
                score = cost + 65 * band.attempts + 120 * (reserved in along) - reward
                choices.append((score, key, route))
        for _, key, route in sorted(choices, key=lambda row: row[0]):
            path = make_path(self.m, c, route)
            if c.cargo:
                path = adjust_bends(self.m, c, path)
            if not clear(self.m, c, path):
                continue
            previous = self.targets.get(c.id)
            if previous:
                if path.s[-1] < c.remaining + 20 or path.u[0] @ c.u < 0.97:
                    continue
                if dist(path.at(min(8, c.remaining)), c.path.at(c.path.s[c.idx] + min(8, c.remaining))) > 1.1:
                    continue
                self.front.finish(previous, now)
            self.targets[c.id] = key
            self.progress[c.id] = (now, c.p.copy())
            job = ("haul", "survey") if c.cargo else ("search", key)
            self.plan(c, job, path, "分区搜索" + label, now)
            return
        c.next_plan = now + 2.0

    def monitor(self, c, now):
        key = self.targets.get(c.id)
        if not key:
            return
        blocked = bool(set(c.path.roads) & self.m.closed)
        if c.cargo:
            blocked |= bool(set(c.path.roads) & self.m.checkpoint_roads)
        if c.cargo:
            blocked |= bool(set(c.path.roads[1:]) & set(c.banned))
        sig = self.signals
        pending = [k for k in sig.remaining if k not in sig.known]
        if (not blocked and pending and 6 < c.remaining < 16 + c.v * c.v / 4.2
                and c.v > 1 and now >= self.extend_at.get(c.id, 0)
                and (c.cargo or (sig.remaining[0] not in sig.known and len(sig.known) < 2))):
            self.extend_at[c.id] = now + 3
            self.search(c, pending[0], now)
            if self.targets.get(c.id) != key:
                return
        arrived = c.remaining < 0.86 and abs(c.v) < 0.14
        since, origin = self.progress[c.id]
        if dist(c.p, origin) > 25 or c.why.startswith(("灯控", "车队让行", "窄口会车等待")):
            self.progress[c.id] = (now, c.p.copy())
        elif now - since > 20 and abs(c.v) < 0.25:
            blocked = True
        if blocked or arrived:
            self.front.finish(key, now)
            self.idle(c, now, "搜索结束或道路受阻，重新分区")
        elif not self.stalled(c, now):
            return
        elif c.cargo:
            self.front.finish(key, now)
        self.targets.pop(c.id, None)

    def truck_job(self, sig, now):
        c = self.truck
        if self.released:
            return
        c.banned = {road: t for road, t in c.banned.items() if t > now}
        self.monitor(c, now)
        q = sig.known.get("B")
        active = sig.remaining and sig.remaining[0] == "B" and q is not None
        if c.mission == ("haul", "via_B"):
            if not active:
                self.idle(c, now, "B 已确认")
            elif (dist(q, self.b_target) > 0.5 or now > self.b_deadline
                  or set(c.path.roads) & (self.m.closed | self.m.checkpoint_roads)
                  or self.stalled(c, now)):
                self.idle(c, now, "B 路线失效，信号车接手")
                self.b_failed = True
            else:
                if c.remaining < 1 and abs(c.v) < 0.2:
                    self.b_deadline = min(self.b_deadline, now + 2)
                return
        if active and not self.b_failed and sig.pending is None:
            self.b_failed = True
            route = self.m.search(c, q, CFG["key_m"] - 0.15, ban=c.banned)
            if route and route[0] < min(220, dist(self.scout.p, q) + 45) and dist(c.p, q) > 4:
                path = adjust_bends(self.m, c, make_path(self.m, c, route))
                if clear(self.m, c, path) and dist(path.xy[-1], q) < CFG["key_m"]:
                    self.targets.pop(c.id, None)
                    self.b_target = q.copy()
                    self.b_deadline = now + min(55, 15 + path.s[-1] / 4)
                    self.plan(c, ("haul", "via_B"), path, "运输车确认实测 B", now)
                    return
        unknown = [k for k in sig.remaining if k not in sig.known]
        if not unknown or now >= CFG["task_seconds"] - 180:
            self.targets.pop(c.id, None)
            self.released = True
            self.plan(c, ("haul", "prepare"), None, "转入运输调度", now)
        elif c.id not in self.targets:
            if c.mission != ("haul", "survey"):
                self.plan(c, ("haul", "survey"), None, "等待可达搜索路线", now)
            if abs(c.v) < 0.2 and now >= c.next_plan:
                self.search(c, unknown[0], now)

    def checkpoint(self, c, sig, now):
        # 扫描后本侧可能封路。优先在 A 和 B 之间经外圈通过 O，
        # 首次无路可走时保留 B 之后的入口，并以平台的 O 事件为准。
        if sig.check_car or self.m.checkpoint is None or sig.confirmed < 1:
            return False
        if now < self.next_o:
            return False
        path = checkpoint_path(self.m, c)
        if path and clear(self.m, c, path):
            self.o_target = self.m.checkpoint.copy()
            self.wait_event = None
            self.plan(c, ("patrol", "O"), path, "外圈通过O后接下一任务", now)
            return True
        self.next_o = now + 2.0
        return False

    def dispatch(self, sig, now, traffic=(), lights=None):
        self.lights = lights or {}
        self.signals = sig
        c = self.scout
        if not self.initialized:
            self.initial(sig, now)
        self.front.update([car for car in self.cars if not car.stale], sig.confirmed)
        if not c.stale:
            np.minimum(self.scout_min, np.linalg.norm(self.front.samples - c.p, axis=1), out=self.scout_min)
        if self.probes is None:
            self.probes = list(self.branches(c))
        for car in self.cars:
            car.reading_now = bool(sig.remaining and sig.remaining[0] in sig.known
                                   and dist(car.p, sig.known[sig.remaining[0]]) < 12)
        self.monitor(c, now)
        self.truck_job(sig, now)
        if c.id in self.side_jobs:
            self.side_step(c, sig, now)
            return
        if (c.id in self.targets and len(sig.known) >= 2 and sig.remaining
                and sig.remaining[0] not in sig.known and now >= self.next_retry):
            self.next_retry = now + 2
            if self.start_probe(sig, now):
                return
        if self.probe:
            self.advance_probe(sig, now)
            return
        if self.stage != sig.confirmed:
            self.stage = sig.confirmed
            self.started_at = now
        self.front.search_age = now - self.started_at
        c.banned = {road: t for road, t in c.banned.items() if t > now}
        stopped = abs(c.v) < 0.14
        arrived = c.remaining < 0.86 and stopped
        if c.path and sig.closed.intersection(c.path.roads):
            self.idle(c, now, "已收到封路回执，保持在开放侧")
        if c.mission and c.mission[0] == "signal" and c.mission[1] not in sig.remaining[:1]:
            if c.path and not stopped:
                self.settle(c, c.mission[1], now)
            else:
                self.idle(c, now, "信号已确认")
        if c.mission and c.mission[0] == "settle":
            if not stopped:
                return
            self.idle(c, now, "完成打卡后减速")
        if c.mission == ("patrol", "O"):
            if (
                not sig.check_car
                and self.m.checkpoint is not None
                and self.o_target is not None
                and dist(self.m.checkpoint, self.o_target) > 0.5
            ):
                self.idle(c, now, "O位置改变，重算入口")
                return
            if not arrived:
                self.stalled(c, now)
                return
            if not sig.check_car:
                if self.wait_event is None:
                    self.wait_event = now
                if now - self.wait_event < CFG["idle_recheck_s"]:
                    return
            self.idle(c, now, "已驶过O，复核后续任务")
        assisting = self.truck.mission == ("haul", "via_B")
        if (not sig.remaining or assisting) and c.id in self.targets:
            self.targets.pop(c.id)
            self.idle(c, now, "切换任务")
        if assisting:
            if not c.mission and stopped:
                self.checkpoint(c, sig, now)
            return
        if not sig.remaining:
            if not c.mission and stopped and self.checkpoint(c, sig, now):
                return
            if not self.ready_to_stop(sig):
                self.patrol_jobs(sig, now)
            return
        label = sig.remaining[0]
        q = sig.known.get(label)
        if c.mission and c.mission[0] == "signal":
            if q is not None and self.signal_target is not None and dist(q, self.signal_target) > 0.5:
                self.idle(c, now, "信号位置变化，重新规划")
            elif arrived and q is not None:
                if dist(c.p, q) < CFG["key_m"]:
                    if self.read_since is None:
                        self.read_since = now
                    if now - self.read_since < 3 or sig.pending is not None:
                        c.goal = "等候现场铭牌回执 " + label
                        return
                    self.read_since = None
                    self.idle(c, now, "铭牌未返回，复核接近路线", 0.5)
                    self.search(c, label, now)
                    self.next_retry = now + 5
                    return
                if c.path:
                    retry = missed_key(self.m, c, c.path, q)
                    if retry:
                        self.plan(c, ("signal", label), retry[0], "补读" + label, now, retry[1])
                        return
                self.idle(c, now, "调整打卡方向", 0.25)
                return
            else:
                self.stalled(c, now)
                return
        if not c.mission and (not stopped or now < c.next_plan):
            return
        if not c.mission and (q is None or sig.confirmed == 2) and self.checkpoint(c, sig, now):
            return
        if not c.mission and self.start_probe(sig, now):
            return
        if q is not None and now >= self.next_retry:
            candidate = to_signal(self.m, c, q)
            self.next_retry = now + 0.35
            if self.try_side_entry(c, sig, now, candidate):
                self.targets.pop(c.id, None)
                return
            if candidate:
                _, path, rev = candidate
                if (not rev or stopped) and (path is None or clear(self.m, c, path)):
                    self.targets.pop(c.id, None)
                    self.read_since = None
                    self.signal_target = q.copy()
                    self.plan(c, ("signal", label), path, "信号车确认" + label, now, rev)
                    return
        if not c.mission and c.next_plan <= now:
            self.search(c, label, now)
