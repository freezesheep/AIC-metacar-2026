"""信号车搜索、打卡与 F/O 调度。运输车只接受环岛与泊位任务。"""

from itertools import permutations, product

from core.world import CFG, dist, left, pretty
from core.safety import rear_clear
from planning.access import Access, guard_access
from planning.approach import approach_scan, corridors, signal_corridor
from planning.cargo import clear, projected, rebuild, open_corner
from planning.coordination import TrafficMemory
from planning.exploration import Frontiers
from planning.global_planner import brake_before_reverse, short_reverse, to_signal
from planning.local_planner import blend, make_path, smooth
from planning.patrol import (
    park_maneuver, parking_obstructs, parking_pullout, checkpoint_path,
    crossing_clear,
    exit_access,
    scan_corridor,
    scan_window,
)
from planning.reverse_entry import Entry, open_entry, dead_end_exit
from planning.reverse_entry import valid as valid_entry
from planning.rolling import missed_key, through_key
from planning.topology import Path, closest
from planning import truck_turn
from planning.uturn import forward_turn, traffic_alert, turn_candidate, turn_target
from planning.haul_routes import estimate
from planning.speed import SpeedMap


class Scheduler:
    def __init__(self, m, cars, log):
        self.m = m
        self.cars = list(cars.values())
        self.patrols = [c for c in self.cars if not c.cargo]
        self.dual = len(self.patrols) == 2
        for car in self.cars:
            car.dual = self.dual
        self.front = Frontiers(m)
        self.route_speed = SpeedMap(m) if self.dual else None
        self.log = log
        self.next_retry = 0.0
        self.stamp = None
        self.stage = -1
        self.initialized = False
        self.haul = False
        self.side_jobs = {}
        self.idle_since = {}
        self.recheck_at = {}
        self.last_stage = {}
        self.entry_hold = {}
        self.local_retry = {}
        self.next_handoff = 0
        self.traffic = ()
        self.branch_options = None
        self.branch_retry = {}
        self.checked_branches = set()
        self.frontier = corridors(m, self.front)
        self.access = guard_access(m, self.frontier.get("B"))
        self.dock_paths = {}
        self.destinations = {}
        self.unsuitable = {}
        self.signal_retry = {}
        self.guard_approach = {}
        self.return_target = {}
        self.started_at = 0.0
        self.unserved = {}
        self.last_alert = -10.0
        self.still_since = None
        self.last_watch = -10.0
        self.rescues = 0
        self.watch_goal = None
        self.waiting_for_o = None
        self.retried_o = False
        self.patrol_targets = {}
        self.patrol_start = None
        self.turn_checks = {}
        self.queue_alerts = {}
        self.fleet_ids = {c.id for c in self.cars}
        self.turns = []
        self.log.uturns = self.turns
        self.back_in = {}
        self.log.reverse_entries = []
        self.log.scan_windows = []
        self.signals = None
        self.haul_exits = {}
        self.haul_paths = {}
        self.traffic_memory = TrafficMemory(self.fleet_ids, self.m) if self.dual else None
        for car in self.cars:
            car.traffic_memory = self.traffic_memory
            car.moving_roads = set()

    def bike_gap(self, c, traffic):
        # 两轮车从侧路进入同一车道后，前车可能在下个红灯前被追尾。在汇入口前让行。
        if not c.path or c.rev or c.ring_granted:
            return 999.0
        p = c.path
        start = p.s[c.idx]
        gap = 999.0
        for obj in traffic:
            if obj.kind != "two_wheeler" or dist(c.p, obj.p) > 36:
                continue
            speed = float(obj.vel @ obj.vel) ** 0.5
            if speed < 0.6 or abs(obj.vel @ c.u) > 0.55 * speed:
                continue
            for dt in range(1, 11):
                i, lateral = closest(p.xy[c.idx:c.idx + 100], obj.p + dt * obj.vel)
                j = i + c.idx
                ahead = p.s[j] - start
                if lateral > 3.0 or not 3 < ahead < 34:
                    continue
                if dt > ahead / max(abs(c.v), 2) + 6:
                    continue
                # 车辆已在分岔内时由逐帧避碰接管，不能在冲突点停车等待。
                room = ahead - c.dim[0] / 2 - 5
                if room > -1.5 and not any(0 < x - start < room for _, x in p.lights):
                    gap = min(gap, max(0.0, room))
                break
        return gap

    def avoid_traffic(self, traffic, now):
        # 在路口选择分支前就排除前方被占的道路。当前所在道路交给逐帧避碰处理。
        for c in self.cars:
            if c.delivered or c.scan_parked or c.patrol_finished:
                continue
            c.moving_roads.clear()
            current = {r for r, *_ in self.m.nearest(c.p, c.u, 3, n=2)}
            for obj in traffic:
                if obj.key in self.fleet_ids or dist(obj.p, c.p) > 65:
                    continue
                if obj.kind.lower() not in ("suv", "car", "truck", "bus", "vehicle", "roadblock",
                                            "motorcycle", "two_wheeler", "bike", "bicycle", "rider", "van", "box_truck"):
                    continue
                if obj.kind != "two_wheeler" and obj.vel @ c.u > 1.5 and abs(obj.vel @ left(c.u)) < 0.6:
                    continue
                for r, *_ in self.m.nearest(obj.p, None, 1.8, n=2):
                    if r not in current:
                        if self.dual and obj.vel @ obj.vel > .35**2:
                            # 运动目标会离开，仅用于候选排序与实时避让，避免把唯一入口封死。
                            c.moving_roads.add(r)
                            continue
                        c.banned[r] = now + 5.0
                        if (obj.kind == "two_wheeler" and not c.cargo and c.mission
                                and c.mission[0] == "search" and c.path and r in c.path.roads):
                            # 临时禁行供下次选路使用。行驶中清空轨迹会触发零目标满刹。
                            if not self.dual or abs(c.v) < 0.15:
                                self.front.finish(c.mission[1], now)
                                self.idle(c, now, "避开两轮车占用路段")


    def yield_to_traffic(self, sig, now):
        """只从已停稳的同一直线路段后退一次，结束后恢复原任务及停止线。"""
        for c in self.cars:
            if c.scan_parked or c.patrol_finished or c.delivered or c.stale or (sig.complete and not c.cargo):
                continue
            p = c.path
            if not p:
                continue
            resume = getattr(p, "yield_resume", None)
            if resume:
                old, index, mission, goal = resume
                if abs(c.v) > .1 or (c.remaining > .45 and now - c.hold < 7
                                    and not set(p.roads) & self.m.closed):
                    continue
                # 恢复位姿附近的索引，不从原道路起点重新跟踪。
                c.path_to(old, goal)
                c.idx = max(0, index-22)
                c.advance()
                c.mission = mission
                c.hold = c.lastmove = now
                self.log.say("短倒结束，复核原路线", c.name, pretty(c.p))
                continue
            if (c.rev or c.ring_granted or not c.mission or c.sensor_age > .30 or c.pose_age > .20
                    or c.mission[0] not in ("search", "signal", "haul", "patrol")
                    or c.mission[0] == "haul" and c.mission[1] not in ("stage", "drive")
                    or c.mission[0] == "patrol" and c.mission[1] not in ("O", "approach")
                    or hasattr(p, "turn") or abs(c.v) >= .10 or not c.why.startswith("避让")
                    or c.remaining < 12 or abs(c.offset) > .22 or now < getattr(c, "yield_until", 0.)):
                c.yield_blocker = None
                continue
            # 普通同向排队不触发倒车。只对同一处持续确认的迎面或侧向堵塞退让。
            near = next((o for o in self.traffic if o.key != c.id and c.why.endswith(":" + o.key)
                         and 0 < (o.p - c.p) @ c.u < 11
                         and abs((o.p - c.p) @ left(c.u)) < (c.dim[1] + o.width) / 2 + .55
                         and o.vel @ c.u < .25 and abs(o.vel @ left(c.u)) < .7), None)
            if (not near or near.kind in ("person", "pedestrian", "rider", "bike", "two_wheeler", "bicycle")
                    or near.direction @ c.u > .65 and near.vel @ c.u >= -.25
                    or near.key in self.fleet_ids and (near.direction @ c.u > -.5 or c.id < near.key)):
                c.yield_blocker = None
                continue
            if getattr(c, "yield_blocker", None) != near.key:
                c.yield_blocker, c.yield_since = near.key, now
            if now - c.yield_since < 1.0:
                continue
            s = p.s[c.idx]
            length = 3.6
            if (s < length + c.dim[0]/2 or dist(c.p,self.m.center)<34
                    or any(abs(x-s) < length+c.dim[0] for _,x in p.lights)
                    or any(dist(c.p,z) < length+c.dim[0]+2 for z in self.m.lines.values())
                    or sig.marker is not None and dist(c.p,sig.marker)<22):
                continue
            j = int(p.s.searchsorted(s-length))
            if (max(p.k[j:c.idx+5]) > .008 or c.u @ p.u[c.idx] < .999
                    or hasattr(p, "yielded") and abs(p.yielded-s)<18):
                continue
            lane = self.m.nearest(c.p, c.u, 1.3, n=1)
            if not lane:
                continue
            rid, li = lane[0][:2]
            road = self.m.lanes[rid][li]
            if (rid in self.m.closed | self.m.stop | self.m.prohibit | self.m.avoid
                    or self.m.angles[rid] > 3 or (c.p-road[0]) @ c.u < length+c.dim[0]/2+.7
                    or (road[-1]-c.p) @ c.u < c.dim[0]/2+.5):
                continue
            back = Path([c.p, c.p-length*c.u], [rid])
            if (not clear(self.m,c,back) or len(self.m.boundaries.hits(back.xy,back.u,c.dim,.22)[0])
                    or not rear_clear(c,self.traffic,length)):
                continue
            p.yielded = s
            c.yield_until = now + 24
            back.yield_resume = (p,c.idx,c.mission,c.goal)
            self.plan(c, ("haul" if c.cargo else "escape", "yield"), back, "短倒让出冲突区", now, True)

    def initial(self, sig, now):
        self.initialized = True
        self.homes = {c.id: c.p.copy() for c in self.patrols}
        self.axis_paths = {}
        self.axis_exit = set()
        if self.dual:
            for i, c in enumerate(sorted(self.patrols, key=lambda car: car.name)):
                c.half = 1 if i == 0 else -1
                c.foreign = {rid for rid, lanes in self.m.lanes.items()
                             if not self.front.owns(c, lanes[0][len(lanes[0])//2])}
                self.log.say("搜索分区", c.name, "上半区" if c.half > 0 else "下半区",
                             "共享中轴Y", round(self.m.center[1],2), "±10米")
        # 运输调度器随后联合选择两个入口。单独验证信号流程时，运输车不移动。
        for c in self.cars:
            if c.cargo:
                self.plan(
                    c, ("haul", "prepare"), None, "待分配环岛入口" if self.haul else "原位待命", now
                )
        if len(self.patrols) != 2:
            return
        # 首轮分头检查两侧开口。区域代号只用于选择进出方式，不提供信号坐标。
        names = [k for k in sig.remaining if k not in sig.known and k in self.frontier][:2]
        if not names or any(k in sig.known for k in sig.remaining):
            return
        jobs = {}
        for c in self.patrols:
            for label in names:
                band = self.frontier[label]
                if self.dual and not self.front.owns(c, band.mid):
                    continue
                # 未看到铭牌前优先沿开放半幅正向探查，两侧都可观测。
                result = signal_corridor(self.m, c, band, label, None)
                if result and clear(self.m, c, result[1]) and max(result[1].k) <= c.par["curvature"]:
                    cost, p = result
                    p.first_pass = True
                    jobs[c.id, label] = (cost, ("search", band.key), p, "顺行观察双向车道 " + band.key)
                    continue
                if label == "B" and self.access:
                    entry = self.access.reachable(self.m, c, self.access.probe)
                    if entry:
                        jobs[c.id, label] = (entry[0], ("entry", "B"), entry[1], "护栏支路开口准备")
                        continue
                if label == "A" and result:
                    step = open_entry(self.m, c, band, result[1])
                    if step:
                        jobs[c.id, label] = (step.approach.s[-1] + 60, ("entry", "A"),
                                             step, "备用开口探查")
        groups = []
        for team in permutations(self.patrols, len(names)):
            options = [jobs.get((car.id, name)) for car, name in zip(team, names)]
            if all(options):
                groups.append((sum(v[0] for v in options), team, options))
        if groups:
            _, team, options = min(groups, key=lambda g: g[0])
            for c, name, (_, key, p, goal) in zip(team, names, options):
                if key == ("entry", "A"):
                    step = p
                    if step:
                        self.back_in[c.id] = step
                        step.record = {
                            "car": c.name,
                            "road": step.access.road,
                            "chain": step.access.chain,
                            "start_s": None,
                            "max_error_m": 0.0,
                            "peak_kmh": 0.0,
                            "result": "准备",
                            "approach_m": round(float(step.approach.s[-1]), 1),
                        }
                        self.log.reverse_entries.append(step.record)
                        self.log.say(
                            "比较开口路线",
                            c.name,
                            "顺行估时",
                            round(step.direct, 1),
                            "顶路倒入估时",
                            round(step.seconds, 1),
                        )
                        key, p, goal = ("entry", "A"), step.approach, "直行至外侧探查开口"
                if self.dual and key[0] == "search" and c.half < 0:
                    self.axis_paths[c.id] = p
                self.plan(c, key, p, goal, now)
            self.log.say(
                "信号车首轮比较",
                [(round(float(value), 1), [v.name for v in team]) for value, team, _ in groups],
            )

    def handle_reverse_entry(self, c, sig, now):
        job = self.back_in[c.id]
        a = job.access
        band = self.frontier["A"]
        q = sig.known.get("A")
        stopped = abs(c.v) < 0.12 and c.remaining < 0.85
        rec = job.record
        if c.rev:
            rec["max_error_m"] = max(rec["max_error_m"], round(abs(float(c.offset)), 3))
            rec["peak_kmh"] = max(rec["peak_kmh"], round(-3.6 * float(c.v), 2))

        def finish(why, covered=False):
            rec["result"] = why
            rec["end_s"] = round(now, 3)
            self.log.say("顶路倒入结束", dict(rec))
            self.back_in.pop(c.id)
            if covered:
                self.front.finish(band.key, now)
            self.idle(c, now, why)
            self.next_retry = now

        if sig.confirmed:
            if job.state == "return":
                if stopped or self.stalled(c, now):
                    finish("A已确认，已驶回顶路", True)
                return
            if c.rev and c.path and job.state in ("target", "backing"):
                # 收到回执时车辆仍在倒车，先沿当前直段制动。停稳后才能反向复用轨迹。
                rec.setdefault("accepted_s", round(now, 3))
                if abs(c.v) >= 0.12:
                    self.settle(c, "A", now)
                    return
                path = exit_access(self.m, c, a, c.path)
                if path:
                    self.plan(c, ("leave", "A"), path, "A已确认，正向驶回顶路", now)
                    job.state = "return"
                    return
            finish("A已确认", True)
            return
        if job.state == "return":
            if stopped or self.stalled(c, now):
                finish("探查后已退出，继续搜索", True)
            return
        if not job.available(self.m, c) or c.path is None:
            finish("入口不可用，重新规划")
            return
        other = next((r for r in band.key.split("/") if r != a.road), None)
        across = (
            q is not None
            and not a.contains(q)
            and other
            and min(closest(l, q)[1] for l in self.m.lanes[other]) < 2.4
        )
        if job.state == "approach":
            if (
                "B" in sig.known
                and not a.contains(sig.known["B"])
                and dist(c.p, sig.known["B"]) < CFG["observe_m"]
            ):
                direct = self.signal_route(c, sig.known["B"])
                if (
                    direct
                    and direct[0] < 40
                    and not any(v.mission == ("signal", "B") for v in self.patrols)
                ):
                    finish("顶路已发现B，保存位置并等待开放")
                    self.plan(c, ("signal", "B"), direct[1], "信号B 顶路接近", now, direct[2])
                    return
            if q is not None and not a.contains(q):
                direct = self.signal_route(c, q)
                if direct and direct[0] < dist(q, c.p) + 35:
                    finish("已看见沿途A，直接接近")
                    self.plan(c, ("signal", "A"), direct[1], "信号A 顺行通过", now, direct[2])
                    return
                if not across:
                    finish("A出现在其他街区，重新选路")
                    i, d = closest(job.forward.xy, c.p)
                    if (
                        "B" not in sig.known
                        and d < 0.5
                        and job.forward.u[i] @ c.u > 0.99
                        and clear(self.m, c, job.forward)
                    ):
                        self.plan(c, ("search", band.key), job.forward, "沿原进场走廊继续补搜", now)
                        c.idx = i
                        c.advance()
                    return
            if not stopped:
                if self.stalled(c, now):
                    finish("顶路受阻，重新选路")
                return
            if c.stale or c.sensor_age > 0.45 or c.pose_age > 0.3:
                return
            if across:
                job.state = "restore"
            else:
                job.full = a.track(self.m, c)
                if not job.full or not valid_entry(self.m, c, job.full):
                    finish("开口净空或对齐不足，改走顺行")
                    return
                probe = job.target(self.m, c, a.probe)
                if probe is None:
                    finish("无法进入探测范围，改走顺行")
                    return
                rec.update(start_s=round(now, 3), stop_xy=pretty(c.p))
                job.state = "backing"
                self.plan(c, ("probe", "A"), probe, "外侧开口倒入探查", now, True)
                stopped = False
        if job.state == "backing":
            # 开口内可能是另一枚铭牌。附近队友已定位当前目标时，保留本车的短倒入轨迹。
            local = next((k for k in sig.remaining[1:] if k in sig.known and a.contains(sig.known[k])), None)
            nearby = q is not None and any(v.id != c.id and dist(v.p, q) < 40 and not v.rev for v in self.patrols)
            if local and nearby and not a.contains(q):
                point = sig.known[local]
                target = job.target(self.m, c, point)
                if target is not None and target.s[-1] > c.path.s[c.idx] + 0.3:
                    idx = c.idx
                    self.back_in.pop(c.id)
                    self.side_jobs[c.id] = (job, local)
                    job.state = "read"
                    target.entered = True
                    self.plan(c, ("side", local), target, "就近倒入记录点" + local, now, True)
                    c.idx = min(idx, len(target.xy) - 1)
                    c.advance()
                    return
            if q is not None and (a.contains(q) or across):
                target = job.target(self.m, c, q)
                if target is not None and target.s[-1] > c.path.s[c.idx] + 0.3:
                    idx = c.idx
                    self.plan(c, ("signal", "A"), target, "信号A 倒入通过", now, True)
                    c.idx = min(idx, len(c.path.xy) - 1)
                    c.advance()
                    rec.update(visible_s=round(now, 3), key_xy=pretty(q))
                    job.state = "target"
                elif across:
                    # 先驶到支路内的直段停车，之后沿已检验的圆弧正向驶出，绝不斜跨黄实线。
                    job.state = "withdraw"
                    rec["other_side"] = True
                else:
                    finish("更新A位置，重新派车")
                    return
            elif stopped:
                leave = exit_access(self.m, c, a, job.full)
                if leave and clear(self.m, c, leave):
                    self.plan(c, ("leave", "A"), leave, "探查完毕，驶回开放道路", now)
                    job.state = "return"
                    return
                finish("已覆盖A区，继续补搜", True)
                return
        if job.state == "target":
            if q is None or dist(q, rec["key_xy"]) > 0.5:
                finish("A位置改变，重新派车")
                return
            if stopped:
                if dist(c.p, q) <= 3:
                    c.goal = "等待A回执"
                    if sig.pending is not None or now - c.lastmove < 5:
                        return
                retry = missed_key(self.m, c, c.path, q)
                if retry:
                    self.plan(c, ("signal", "A"), retry[0], "信号A 原车道补读", now, retry[1])
                    return
                finish("A未确认，重算接近路线")
                return
        if job.state == "withdraw":
            if not getattr(c.path, "withdrawing", False):
                cut = max(6.0, (c.p - a.origin) @ a.axis + abs(c.v) * 0.8 + c.v * c.v / 4.0 + 1.0)
                j = closest(c.path.xy, a.origin + a.axis * cut)[0]
                short = Path(c.path.xy[: j + 1], c.path.roads)
                short.withdrawing = short.backin = True
                c.path = short
                c.advance()
                return
            if stopped:
                leave = exit_access(self.m, c, a, job.full)
                if not leave:
                    finish("开口受阻，改走开放道路")
                    return
                self.plan(c, ("entry", "A"), leave, "A在另一侧，先正向驶回顶路", now)
                job.state = "restore"
                return
        if job.state == "restore" and stopped:
            path = job.before_fork(self.m, c, other)
            if path is None:
                finish("无法沿顶路退回，改走开放道路")
                return
            self.plan(c, ("probe", "A"), path, "退至分岔前重新顺行接近A", now, True)
            job.state = "redirect"
            return
        if job.state == "redirect" and stopped:
            finish("已回到分岔前，顺行接近A")
            return
        if self.stalled(c, now):
            finish("倒入受阻，重新规划")

    def handle_access(self, c, sig, now):
        kind, label = c.mission
        if kind == "entry" and sig.remaining and sig.remaining[0] in sig.known:
            current = sig.remaining[0]
            q = sig.known[current]
            if dist(q, c.p) < CFG["observe_m"] and not self.access.contains(q):
                direct = self.signal_route(c, q)
                if (
                    direct
                    and direct[0] < 45
                    and not any(v.mission == ("signal", current) for v in self.cars if v.id != c.id)
                ):
                    self.plan(c, ("signal", current), direct[1], "信号" + current, now, direct[2])
                    return
        if kind in ("entry", "probe"):
            # 护栏支路按几何匹配，铭牌文字不决定进出方式。
            on_branch = next(
                (k for k in sig.remaining if k in sig.known and self.access.contains(sig.known[k])), None
            )
            if on_branch and on_branch != label:
                label = on_branch
                c.mission = (kind, label)
                self.log.say("支路发现其他记录点", c.name, label)
            elif (
                kind == "entry"
                and label == "B"
                and label in sig.known
                and "A" not in sig.known
                and "A" in self.frontier
                and dist(sig.known["B"], self.frontier["A"].mid) < 32
            ):
                # B 出现在另一辆车的搜索区，仍要核实未探测的护栏支路。
                label = "A"
                c.mission = (kind, label)
            elif kind == "entry" and label in sig.known and not on_branch and sig.remaining[0] not in sig.known:
                # 其他车辆已找到原目标，仍须完成本支路的现场观测。
                label = sig.remaining[0]
                c.mission = (kind, label)
            elif kind == "entry" and label in sig.known and not on_branch:
                # 若目标在开放车道，立即截取正在走的路径，避免先驶过再绕回。
                if c.path is not None:
                    result = self.signal_route(c, sig.known[label])
                    if result and result[0] < 85:
                        self.plan(c, ("signal", label), result[1], "信号" + label, now, result[2])
                        return
                self.idle(c, now, "目标在开放车道，重新匹配")
                self.next_retry = now
                return
        q = sig.known.get(label)
        across = (self.dual and kind == "probe" and q is not None
                  and not self.access.contains(q) and dist(c.p, q) < CFG["observe_m"]
                  and any(self.m.data[r][idx][1][j] @ self.access.axis > 0.95
                          for r, idx, j, _ in self.m.nearest(q, None, 2.6, n=4)))
        if kind == "probe" and not across and q is not None and not self.access.contains(q) and sig.remaining and sig.remaining[0] not in sig.known:
            label = sig.remaining[0]
            c.mission = (kind, label)
            q = None
        if label not in sig.remaining and kind != "leave":
            self.idle(c, now, "已确认" + label)
            return
        settled = abs(c.v) < 0.12 and c.remaining < 0.85
        if kind == "entry" and settled:
            route = self.access.track(self.m, c)
            if not route:
                self.log.say("支路入口未满足净空或对齐条件", c.name, pretty(c.p))
                self.idle(c, now, "换入口", 1.0)
                self.next_retry = now
                return
            self.guard_approach[c.id] = c.path
            self.dock_paths[c.id] = route
            if q is not None and not self.access.contains(q):
                self.idle(c, now, "目标在另一侧，重算入口")
                self.next_retry = now
                return
            target = self.access.probe if q is None else q
            p = self.access.aim(self.m, c, route, target)
            if p is not None:
                self.plan(
                    c,
                    ("probe" if q is None else "signal", label),
                    p,
                    "护栏支路倒车探测" if q is None else f"信号{label} 支路对位",
                    now,
                    True,
                )
                return
            self.idle(c, now, "支路停车点不可用", 1.0)
            return
        if kind == "probe":
            full = self.dock_paths[c.id]
            # 另一半幅发现当前目标时，先收短倒入段，再从原开口退出。
            if sig.remaining and c.id in self.guard_approach:
                active = sig.remaining[0]
                point = sig.known.get(active)
                if (point is not None and not self.access.contains(point)
                        and dist(c.p, point) <= CFG["observe_m"]
                        and not any(v.mission == ("signal", active) for v in self.patrols if v != c)):
                    label, q = active, point
                    self.return_target[c.id] = active
                    c.mission = (kind, active)
            if q is not None and not getattr(c.path, "leaving", False):
                target = self.access.aim(self.m, c, full, q)
                if target is not None and target.s[-1] > c.path.s[c.idx] + 0.4:
                    # 保留已走过的弧长，不能从轨迹最前端重新寻找车辆。
                    idx = c.idx
                    self.plan(c, ("signal", label), target, f"信号{label} 支路对位", now, True)
                    c.idx = min(idx, len(target.xy) - 1)
                    c.advance()
                    return
                if dist(c.p, q) < 2.7:
                    self.plan(c, ("signal", label), None, f"信号{label} 等待开放", now)
                    c.hold = now
                    return
                # 目标在另一半幅，先停车，再沿原轨迹退出，绝不跨过中线。
                if not settled:
                    if c.path.s[c.idx] < 10:
                        return
                    braking = abs(c.v) * 0.65 + c.v * c.v / (2 * CFG["decel"]) + 1
                    end = min(c.path.s.searchsorted(c.path.s[c.idx] + braking), len(c.path.xy) - 1)
                    shorter = Path(c.path.xy[: end + 1], c.path.roads)
                    shorter.leaving = True
                    c.path = shorter
                    c.advance()
            if settled:
                if q is None and now - c.lastmove < 0.65:
                    c.goal = "B区等待开放"
                    return
                exit_path = Path(c.path.xy[: c.idx + 1][::-1], self.access.chain)
                if self.access.valid(self.m, c, exit_path) and not set(exit_path.roads) & sig.closed:
                    self.plan(c, ("leave", label), exit_path, "沿支路原路退出", now)
                    return
        if kind == "leave" and settled:
            active = self.return_target.pop(c.id, None)
            approach = self.guard_approach.pop(c.id, None)
            if approach and active in sig.remaining[:1] and active in sig.known:
                if self.back_to_fork(c, approach, active, sig.known[active], now):
                    return
            if "B" in self.frontier:
                self.front.finish(self.frontier["B"].key, now)
            self.idle(c, now, "改走开放车道")
            self.next_retry = now
            return
        self.stalled(c, now)

    def back_to_fork(self, c, approach, label, q, now):
        """在已经驶过的无灯直道上退回分岔，校验转弯后的完整读码路径。"""
        if c.stale or not CFG["allow_reverse_a"]:
            return False
        m = self.m
        goals = {r for r, *_ in m.nearest(q, None, CFG["key_m"])}
        # 开口弯道与目标之间可能还有一小段直线连接道。
        entries = goals | {r for r in m.edges if m.angles[r] < 4 and goals.intersection(m.edges[r])}
        job = Entry(self.access, approach, 0, 0, None)
        for road in sorted(entries):
            back = job.before_fork(m, c, road)
            if not back:
                continue
            start = projected(c, back.xy[-1], c.u)
            start.path = None
            direct = to_signal(m, start, q)
            if not direct or direct[2] or direct[0] > 130 or not clear(m, start, direct[1]):
                continue
            self.dock_paths.pop(c.id, None)
            job.state = "redirect"
            self.side_jobs[c.id] = (job, label)
            self.plan(c, ("side", label), back, "退回分岔后转入记录点" + label, now, True)
            return True
        return False

    def continue_axis(self, sig, now):
        """首轮观测时就在护栏前决定下一段，只有前向出口不安全才走原回退方案。"""
        missing = [k for k in sig.remaining if k not in sig.known]
        for c in self.patrols:
            old = self.axis_paths.get(c.id)
            if (not old or c.rev or c.stale or c.id in self.side_jobs or c.id in self.back_in
                    or now < getattr(c, "axis_retry", 0.) or c.id in self.axis_exit
                    or c.mission and c.mission[0] not in ("search", "settle")):
                continue
            if c.mission and c.mission[0] == "search" and not getattr(c.path, "first_pass", False):
                continue
            i, gap = closest(old.xy, c.p)
            if gap > 3.8 or c.u @ old.u[i] < .985 or old.s[-1] - old.s[i] > 45:
                continue
            current = sig.remaining[0]
            q = sig.known.get(current)
            if q is not None and closest(old.xy, q)[1] < 4.5:
                continue
            other = next(v for v in self.patrols if v is not c)
            # 下一点已经在前方，按前车的进度接近，避免提前越过后再倒车。
            if c.path is old or not c.mission:
                if (len(sig.remaining) >= 2 and sig.remaining[1] in sig.known
                        and other.mission == ("signal", current) and other.path and not other.stale
                        and other.remaining < 125 and now - other.lastmove < CFG["stall_s"]):
                    j, d = closest(old.xy, sig.known[sig.remaining[1]])
                    ahead = float(old.s[j] - old.s[i])
                    if d < 4.5 and ahead >= -CFG["local_reverse_m"]:
                        if c.path is old:
                            # 领车还在等灯时，预留灯控时间。过了投影也不突然加速驶离读取范围。
                            wait = 8. if other.why.startswith("灯控") else 0.
                            old.pace_until = (float(old.s[j]), min(40., other.remaining / 3.8 + wait + 2.))
                        else:
                            c.next_plan = now + .25
                        return
            if not missing:
                continue
            near = self.m.nearest(c.p, c.u, 1.35, n=1)
            if not near or near[0][0] != old.roads[-1] or old.s[-1]-old.s[i] > 30:
                continue
            # 进入中央支路前，先比较 492 的右转出口与退回外围的代价。
            c.axis_retry = now + 1.
            if self.branch_options is None:
                self.branch_options = list(self.branches(c))
            for key, access in self.branch_options:
                if (key in self.front.covered or key in self.front.reserved_by_peer(c)
                        or not self.front.owns(c, access.probe)):
                    continue
                for rid in key.split("/"):
                    if rid not in self.m.culdesac or rid in self.m.avoid:
                        continue
                    lane = self.m.lanes[rid][0]
                    end = lane[closest(lane, access.probe)[0]]
                    res = self.m.search(c, end, 1.5, goalroad=rid, ban=set(c.banned) | self.front.outer)
                    if not res or res[1][0] != old.roads[-1]:
                        continue
                    p = open_corner(self.m, c, make_path(self.m, c, res))
                    if (not p or p.s[-1] > 330 or not dead_end_exit(
                            self.m, projected(c, p.xy[-1], p.u[-1]))):
                        continue
                    # O 必须让出搜索路权，不能迫使信号车为避开低优先级预约退回外围。
                    if (other.mission != ("patrol", "O")
                            and self.front.planned_sections(p.roads[1:]) & self.front.reserved_by_peer(c)):
                        continue
                    p.local_probe = True
                    self.axis_exit.add(c.id)
                    self.plan(c, ("search", key), p, "护栏前顺行右转，接续中央支路", now)
                    return

    def protect_turn(self, sig, now):
        """前一信号由队友推进时，在分岔之前保留下一点的短掉头机会。"""
        if len(sig.remaining) < 2:
            return
        current, label = sig.remaining[:2]
        q = sig.known.get(label)
        if q is None:
            return
        for c in self.patrols:
            rolling = (c.mission and c.mission[0] == "search" and getattr(c.path, "first_pass", False)
                       and not c.rev and c.remaining < 22 and not getattr(c.path, "yield_resume", None))
            if ((not rolling and (c.mission or abs(c.v) >= .12)) or c.stale or c.id in self.side_jobs
                    or c.id in self.back_in or not self.front.owns(c, q) or dist(c.p, q) > 55
                    or self.last_stage.get(c.id) == label or now < getattr(c, "turn_retry", 0.)):
                continue
            if rolling and current in sig.known and dist(c.p, sig.known[current]) < 50:
                continue
            peer = next(v for v in self.patrols if v is not c)
            if (peer.stale or not peer.path or not peer.mission
                    or peer.mission[0] not in ("search", "signal", "probe", "side", "entry")
                    or current in sig.known and peer.mission[1] != current):
                continue
            near = self.m.nearest(q, None, 3.2, n=1)
            band = self.front.bands.get(self.front.sections.get(near[0][0])) if near else None
            c.turn_retry = now + .45
            turn = forward_turn(self.m, c, band, q)
            if not turn or not clear(self.m, c, turn[1]):
                continue
            full = turn[1]
            # 未开放前只到目标上游，禁止提前越过再倒回。分段点必须在掉头完成之后。
            j = int(full.s.searchsorted(full.s[-1] - 6.))
            if full.s[j] < full.turn[2] + 6.:
                continue
            p = rebuild(full, full.xy[:j+1])
            if not clear(self.m, c, p):
                continue
            self.last_stage[c.id] = label
            p.turn, p.after_unlock = full.turn, full
            p.next_key = q.copy()
            if rolling:
                self.front.finish(c.mission[1], now)
            self.plan(c, ("stage", label), p, "驶向掉头入口，提前对准" + label, now)
            self.log.say("短掉头候选", c.name, label, turn[1].turn[0], round(float(turn[1].s[-1]), 1))
            return

    def checkpoint_exit(self, c, sig, direct, now):
        # 必经点在双向横路上。把通过 O 后接近下一已知点的时间也算进来，
        # 避免去 O 少走一个街区，却在 O 后沿反方向绕大圈。
        if not self.dual or not direct or not sig.remaining:
            return direct
        q = next((sig.known[k] for k in sig.remaining[1:]
                  if k in sig.known and self.front.owns(c, sig.known[k])
                  and self.front.zone(sig.known[k]) == 0), None)
        if q is None or (q - self.m.checkpoint) @ direct.u[-1] > 0:
            return direct
        mirror = self.m.checkpoint - 12 * direct.u[-1]
        exits = self.m.nearest(mirror, -direct.u[-1], 2.6, n=1)
        if not exits:
            return direct
        result = self.m.search(c, mirror, 2.6, goalroad=exits[0][0], ban=c.banned)
        if not result:
            return direct
        alternate = make_path(self.m, c, result)
        if (alternate.s[-1] > direct.s[-1] + 210
                or alternate.u[-1] @ direct.u[-1] > -.9
                or set(alternate.roads) & self.m.closed):
            return direct
        if max(alternate.k) > c.par["curvature"]:
            alternate = rebuild(alternate, blend(alternate.xy, 3.2))
        i, gap = closest(alternate.xy, self.m.checkpoint)
        if (gap > 2.35 or max(alternate.k) > c.par["curvature"]
                or not clear(self.m,c,alternate)
                or len(self.m.boundaries.hits(alternate.xy,alternate.u,c.dim,.18)[0])):
            return direct
        alternate.slow.append((alternate.s[i],3.0))

        def total(p):
            future = projected(c,p.xy[-1],p.u[-1])
            future.path, future.rev = None, False
            onward = self.signal_route(future,q)
            if not onward or not onward[1] or onward[2]:
                return float("inf")
            return sum(estimate(self.m,self.route_speed,leg).seconds for leg in (p,onward[1]))

        before, after = total(direct), total(alternate)
        if after + 6 < before and after < CFG["task_seconds"] - now - 30:
            self.log.say("比较O出口及后续路线", c.name, "预计秒", round(before,1), round(after,1))
            return alternate
        return direct

    def checkpoint_during_exit(self, c, other, sig, now):
        """护栏后还有长距离进场时，比较 O→下一点与原地等候的时间。"""
        if (len(sig.remaining) != 2 or not self.access or not other.rev
                or other.remaining > 65 or now - other.lastmove > 3
                or not all(k in sig.known for k in sig.remaining)):
            return False
        label, following = sig.remaining
        q, later = sig.known[label], sig.known[following]
        if (not self.access.contains(q) or not self.front.owns(other, q)
                or not self.front.owns(c, later) or dist(c.p, later) > 55):
            return False
        c.checkpoint_retry = now + 3.
        future = projected(other, other.path.xy[-1], -other.path.u[-1])
        future.path, future.rev = None, False
        future.banned = other.banned.copy()
        entry = self.access.reachable(self.m, future, q)
        if not entry or not clear(self.m, future, entry[1]):
            return False
        approach = entry[1]
        # 留出倒出、进场、支路对位和退出所需的时间。不能为 O 放弃短途的下一点。
        start = projected(future, approach.xy[-1], approach.u[-1])
        track = self.access.track(self.m, start)
        dock = self.access.aim(self.m, start, track, q) if track else None
        if not dock:
            return False
        budget = (other.remaining / 2.5 + estimate(self.m, self.route_speed, approach).seconds
                  + 2 * dock.s[-1] / 2.5)
        p = self.checkpoint_exit(c, sig, checkpoint_path(self.m, c), now)
        if not p or not clear(self.m, c, p) or self.traffic_memory.route_cost(c, p, limit=60) >= 22:
            return False
        after = projected(c, p.xy[-1], p.u[-1])
        after.path, after.rev, after.banned = None, False, c.banned.copy()
        onward = self.signal_route(after, later)
        if not onward or not onward[1] or onward[2]:
            return False
        eta = sum(estimate(self.m, self.route_speed, leg).seconds for leg in (p, onward[1]))
        if eta > min(budget, CFG["task_seconds"] - now - 95):
            return False
        # 只允许错时同向借用连接段，绝不能迎面占用倒出区。
        shared = self.front.planned_sections(p.roads) & self.front.planned_sections(
            list(other.path.roads) + list(approach.roads))
        for r in p.roads:
            if self.front.sections.get(r) not in shared:
                continue
            if r not in approach.roads:
                return False
            i, _ = closest(p.xy, self.m.lanes[r][0][0])
            j, _ = closest(approach.xy, self.m.lanes[r][0][0])
            if p.s[i] - approach.s[j] < 2. * other.remaining + 25.:
                return False
        # 预约只绑定这一次撤出，堵塞、坐标变化或换轨时立即失效。
        other.path.next_entry = (label, q.copy(), approach, now + other.remaining / 1.6 + 3.)
        self.plan(c, ("patrol", "O"), p, "队友退出后进支路，并行通过O再接" + following, now)
        return True

    def parallel_checkpoint(self, sig, now):
        # 已分配当前记录点并完成补搜派单后，才允许空闲车并行通过 O。
        if (not self.dual or not sig.confirmed or not sig.remaining or sig.check_car
                or self.m.checkpoint is None or any(c.mission == ("patrol", "O") for c in self.patrols)):
            return
        current = sig.remaining[0]
        for c in self.patrols:
            if (c.mission or c.stale or abs(c.v) >= .12 or c.id in self.side_jobs
                    or c.id in self.back_in or now < getattr(c, "checkpoint_retry", 0)):
                continue
            other = next(v for v in self.patrols if v is not c)
            if not other.path or other.stale or not other.mission:
                continue
            if other.mission[0] == "escape" and self.checkpoint_during_exit(c, other, sig, now):
                return
            if current in sig.known:
                if (other.mission[1] != current or other.mission[0] not in ("signal","side","entry","probe")
                        or now - other.lastmove > CFG["stall_s"]):
                    continue
            elif (other.mission[0] != "search" or not getattr(other.path, "local_probe", False)
                  or now - other.lastmove > CFG["stall_s"]):
                continue
            if any(k in sig.known and dist(c.p, sig.known[k]) < 85 for k in sig.remaining):
                continue
            c.checkpoint_retry = now + 2.
            p = checkpoint_path(self.m, c)
            if not p or not clear(self.m, c, p):
                continue
            p = self.checkpoint_exit(c, sig, p, now)
            shared = self.front.planned_sections(p.roads[1:]) & self.front.reserved_by_peer(c)
            if (shared or (sig.confirmed < 2 and p.s[-1] > 420)
                    or self.traffic_memory.route_cost(c, p, limit=60) >= 22):
                continue
            self.plan(c, ("patrol", "O"), p, "空闲车并行通过必经点O", now)
            return

    def patrol_jobs(self, sig, now):
        """扫描和 O 互不依赖。先分配能沿 C 侧安全通道抵达 F 的信号车。"""
        patrol = [c for c in self.cars if not c.cargo]
        if self.patrol_start is None:
            self.patrol_start = now
        for name, q, done in (("O", self.m.checkpoint, sig.check_car), ("F", sig.marker, sig.scanned)):
            if done or q is None:
                continue
            old = self.patrol_targets.setdefault(name, q.copy())
            if dist(q, old) <= 0.5:
                continue
            self.patrol_targets[name] = q.copy()
            replace = {"O"} if name == "O" else {"gate", "approach", "F"}
            if name == "O":
                self.retried_o, self.waiting_for_o = False, None
            for car in patrol:
                if car.mission and car.mission[0] == "patrol" and car.mission[1] in replace:
                    self.idle(car, now, name + "位置更新，重新接近")
        for c in patrol:
            if getattr(c.path, "patrol_recovery", None):
                continue
            if c.mission and c.mission[0] == "search":
                self.idle(c, now, "信号阶段结束")
            if not c.mission or c.mission[0] != "patrol":
                continue
            label = c.mission[1]
            stopped = c.remaining < 0.8 and abs(c.v) < 0.16
            if label == "gate" and (
                stopped or (CFG["predict_scan"] and c.remaining < 2.1 and abs(c.v) < 3.25)
            ):
                c.patrol_wait = stopped
                if self.dual and stopped and sig.marker is not None and now - c.hold > CFG["idle_recheck_s"]:
                    # 偏离入口时让备用车接手。仍在有效入口的车必须等巡逻车驶离。
                    onward = scan_corridor(self.m, c, sig.marker)
                    if not onward or onward[2]:
                        self.idle(c, now, "扫码入口偏离，重选车辆", 3.0)
                        continue
                window = scan_window(sig, c)
                if window or crossing_clear(sig, c):
                    plan = scan_corridor(self.m, c, sig.marker)
                    if plan and not plan[2]:
                        self.plan(c, ("patrol", "F"), plan[0], "信号车进入扫码黄标", now, plan[1])
                        event = {
                            "car": c.name,
                            "t": round(now, 3),
                            "xy": pretty(sig.moving),
                            **(window or {"phase": "近侧已通过"}),
                        }
                        self.log.scan_windows.append(event)
                        self.log.say("巡逻车通行窗口", event)
                continue
            if label == "exit" and stopped:
                self.idle(c, now, "已退出B支路")
            elif label == "F" and stopped:
                if (self.dual and not sig.scanned and sig.marker is not None
                        and dist(c.p, sig.marker) > sig.scan_radius):
                    self.idle(c, now, "尚未进入扫码范围，重新对位", 2.0)
                else:
                    c.path_to(None, "F扫描已确认" if sig.scanned else "在黄标内等待扫描回执")
            elif label == "O" and stopped:
                if self.dual and sig.check_car:
                    self.idle(c, now, "O已确认，重新参与扫码调度")
                    continue
                c.path_to(None, "O已由平台确认" if sig.check_car else "等待O平台事件")
                if sig.scanned and not sig.check_car and not self.retried_o:
                    if self.waiting_for_o is None:
                        self.waiting_for_o = now
                    elif now - self.waiting_for_o >= CFG["idle_recheck_s"]:
                        self.retried_o = True
                        retry = checkpoint_path(self.m, c)
                        if retry:
                            self.log.say("未收到O回执，沿开放道路重新接近一次", c.name)
                            self.plan(c, ("patrol", "O"), retry, "信号车复核必经点O", now)
                        else:
                            self.log.say("未收到O回执，未找到安全回路，保持路口外停车", c.name)
            elif label in ("pullout", "clear_wait"):
                if not sig.check_car or not any(v.mission and v.mission[1] in ("gate", "F", "approach") for v in patrol):
                    if stopped:
                        self.idle(c, now, "复核未完成任务")
                continue
            elif label == "approach" and stopped:
                self.idle(c, now, "已到达扫码进口")
            elif c.path and (not c.rev or (self.dual and label == "gate")):
                self.stalled(c, now)
        if (
            now - self.patrol_start < 1.6
            and not sig.scanned
            and (sig.marker is None or any(not c.mission and abs(c.v) > 0.18 for c in patrol))
        ):
            # 等待 C 回执后的首份黄标及两车停稳，避免把扫码车误派去 O。
            return
        free = [c for c in patrol if not c.mission and now >= c.next_plan]
        if not free or sig.complete:
            return
        if self.dual and not sig.scanned and any(
            v.id in self.side_jobs and v.rev and scan_corridor(self.m, v, sig.marker) for v in patrol
        ):
            return
        assigned = {c.mission[1] for c in patrol if c.mission and c.mission[0] == "patrol"}
        need_scan = not sig.scanned and not (assigned & {"gate", "F", "approach", "parked_F"})
        if need_scan and sig.marker is not None:
            corridors = []
            for c in free:
                if self.dual and (c.stale or abs(c.v) >= .18):
                    continue
                result = scan_corridor(self.m, c, sig.marker)
                if result:
                    p, rev, gate = result
                    # 先清空不能分流的出环车道，其次选无需换向且即将畅通的路径。
                    blocking = any(r in p.roads for chain in self.haul_exits.values() for r in chain)
                    delay = self.traffic_memory.route_cost(c, p) if self.dual else 0.
                    rank = (not blocking, delay + dist(c.p, sig.marker)/(3. if rev else 6.))
                    corridors.append((rank, c, result))
            if corridors:
                _, c, (p, rev, gate) = min(corridors, key=lambda row: row[0])
                if not gate and dist(c.p, sig.marker) > 15.0 and not crossing_clear(sig, c):
                    # 重新规划时可能已在等待点，仍要先判断巡逻车的方向。
                    p, rev, gate = None, False, True
                self.plan(
                    c,
                    ("patrol", "gate" if gate else "F"),
                    p,
                    "信号车前往扫码等待点" if gate else "信号车进入扫码黄标",
                    now,
                    rev,
                )
                free.remove(c)
                need_scan = False
        if need_scan and sig.marker is not None:
            # B、C 连续回执时，刚通过标记的车可能仍在直达扫描通道上制动。
            # 若这一车能直达，暂缓给另一车派远程绕行，保留其通往 O 的唯一路线。
            if any(
                c.mission
                and c.mission[0] == "settle"
                and now - c.hold < 4.5
                and scan_corridor(self.m, c, sig.marker) is not None
                for c in patrol
            ):
                return
            # 先给决定运输开放时间的 F 选择成本最低的可达入口，再分配 O，避免由车辆返回顺序决定分工。
            approaches = []
            for c in free:
                if (
                    abs(c.v) > 0.18
                    or exit_access(self.m, c, self.access, self.dock_paths.get(c.id)) is not None
                ):
                    continue
                route = approach_scan(self.m, c, sig.marker)
                if route:
                    risk = self.traffic_memory.route_cost(c, route[1]) if self.dual else 0.
                    approaches.append((route[0] + risk, c, route[1]))
            if approaches:
                _, c, p = min(approaches, key=lambda a: a[0])
                self.plan(c, ("patrol", "approach"), p, "信号车到达扫码入口", now)
                free.remove(c)
        for c in free:
            if c.mission or abs(c.v) > 0.18:
                continue
            # 在护栏前打卡的车辆必须先沿经过验证的原路径驶出。
            p = exit_access(self.m, c, self.access, self.dock_paths.get(c.id))
            if p is not None:
                self.plan(c, ("patrol", "exit"), p, "驶出B支路，准备前往O", now)
                continue
            if not sig.check_car and "O" not in assigned:
                p = checkpoint_path(self.m, c)
                if p:
                    self.plan(c, ("patrol", "O"), p, "信号车经外圈通过必经点O", now)
                    assigned.add("O")
                    continue
            if not c.mission:
                c.next_plan = now + 2.0

    def plan(self, c, key, path, label, now, rev=False):
        if c.scan_parked or c.patrol_finished:
            return
        if c.cargo != (key[0] == "haul"):
            raise ValueError("运输车只执行运输，信号车只执行信号与巡逻任务")
        c.patrol_wait = False
        if (
            key[0] == "signal"
            and self.signals
            and self.signals.remaining
            and key[1] == self.signals.remaining[0]
            and "补读" not in label
            and not getattr(path, "short_reverse", False)
        ):
            branch = self.back_in[c.id].access if c.id in self.back_in else self.access
            path = through_key(self.m, c, path, self.signals.known.get(key[1]), rev, key[1], branch)
            if path and hasattr(path, "through"):
                self.log.say(
                    "行进读码",
                    c.name,
                    key[1],
                    "预留",
                    round(float(path.s[-1] - path.through[0]), 2),
                    "米",
                )
        if (self.dual and key == ("patrol", "F") and path and self.signals
                and self.signals.marker is not None):
            path.scan_target = self.signals.marker.copy()
            path.scan_radius = self.signals.scan_radius
        c.path_to(path, label, rev)
        c.mission = key
        if self.dual:
            self.front.reserve(self.cars, self.side_jobs)
        self.idle_since.pop(c.id, None)
        self.recheck_at.pop(c.id, None)
        c.hold = now
        c.lastmove = now
        c.next_plan = now
        msg = [c.name, label]
        if path is not None:
            msg.extend(
                [
                    pretty(path.xy[-1]),
                    round(float(path.s[-1]), 1),
                    "米",
                    self.m.turns(path.roads),
                    "次转弯",
                    list(path.roads),
                ]
            )
        self.log.say("分配", *msg)

    def settle(self, c, label, now):
        """在已校验的原轨迹上减速，收到回执不会清掉转向或提前切换挡位。"""
        if c.mission != ("settle", label):
            c.hold = now
            self.log.say(
                "打卡后减速", c.name, label, "实速", round(c.v, 2), "剩余", round(c.remaining, 2)
            )
        c.mission = ("settle", label)
        c.goal = label + "已确认，沿原轨迹减速"
        c.patrol_wait = False
        c.lastmove = now

    def idle(self, c, now, why="等待新任务", pause=0.0):
        if c.scan_parked or c.patrol_finished:
            return
        c.patrol_wait = False
        c.path_to(None, why)
        c.mission = None
        if self.dual:
            self.front.reserve(self.cars, self.side_jobs)
        c.next_plan = now + pause
        c.lastmove = now

    def stalled(self, c, now):
        if not c.path:
            return False
        if abs(c.v) > 0.25 or c.why.startswith(("灯控", "车队让行", "窄口会车等待")):
            c.lastmove = now
        if now - c.lastmove < CFG["stall_s"]:
            return False
        if (self.dual and c.mission and c.mission[0] in ("signal", "side")
                and c.why.startswith(("避让", "倒入前等待")) and now - c.lastmove < CFG["branch_wait_s"]):
            return False
        if c.rev and self.access and self.access.road in c.path.roads:
            self.log.say("倒车遇阻，保留对位路线，继续检测净空", c.name, pretty(c.p), c.why)
            c.lastmove = now
            return False
        self.log.say("受阻后重规划", c.name, pretty(c.p), c.goal, c.why)
        if c.why.startswith(("避让", "实线保护")):
            p = c.path
            near = self.m.nearest(p.at(p.s[c.idx] + 7.0), c.u, 5, n=1)
            if near and near[0][0] not in [x[0] for x in self.m.nearest(c.p, c.u, 2.0, n=1)]:
                c.banned[near[0][0]] = now + 22.0
        if c.mission and c.mission[0] == "search":
            self.front.finish(c.mission[1], now)
        self.idle(c, now, "重新选路", 0.2)
        self.next_retry = 0.0
        return True

    def branches(self, c):
        # 找出朝外车道及其无灯控出口。沿出口倒入探查，保持可正向撤出的车身朝向。
        if not CFG["allow_reverse_a"]:
            return
        m = self.m
        for key, band in self.front.bands.items():
            roads = key.split("/")
            if not m.culdesac.intersection(roads):
                continue
            for rid in roads:
                if rid in m.culdesac or m.length[rid] < 30 or m.angles[rid] > 3:
                    continue
                lane, headings = m.data[rid][0]
                for turn in m.edges[rid]:
                    if not 70 < m.angles[turn] < 110:
                        continue
                    for stage in m.edges[turn]:
                        chain = (rid, turn, stage)
                        if stage not in m.data or m.angles[stage] > 3 or m.length[stage] < 23:
                            continue
                        out, h = m.data[stage][0]
                        stop = out[closest(out, out[0] + 8 * h[0])[0]]
                        access = Access(rid, lane[-1], -headings[-1], min(45, m.length[rid] - 5),
                                        m.roads[rid].lanes[0].width, chain, stop, h[0], band.mid)
                        v = projected(c, stop, h[0])
                        for limit in (access.limit, 28.0, 18.0, 12.0):
                            access.limit = min(access.limit, limit)
                            access.probe = access.origin + min(access.limit - 1, 20) * access.axis
                            path = access.track(m, v)
                            if path and valid_entry(m, v, path):
                                yield key, access
                                break

    def upper_access(self, sig, now):
        # 东侧中轴未发现铭牌时，先验证通向北侧的整条路线。直接右转可能被
        # 收窄实线和锥桶封住，只有本区确无直连时才允许借一个边缘连接段。
        band = self.frontier.get("A")
        if not band or sig.remaining[0] in sig.known or any(
                closest(band.points, q)[1] < 12 for q in sig.known.values()):
            return
        for c in self.patrols:
            if (c.half < 0 or c.mission or c.stale or c.id in self.axis_exit
                    or abs(c.v)>.12 or now < c.next_plan or closest(band.points, c.p)[1] > 10):
                continue
            turn = None
            future = c
            if c.u[0] < -.97:
                for road in band.key.split("/"):
                    lane = self.m.lanes[road][0]
                    if lane[-1][0] <= lane[0][0]:
                        continue
                    result = forward_turn(self.m,c,band,lane[int(.78*len(lane))])
                    if result and clear(self.m,c,result[1]):
                        turn = result[1]
                        future = projected(c,turn.xy[-1],turn.u[-1])
                        break
            options = []
            skip = self.front.covered | self.front.reserved_by_peer(c) | self.front.occupied_sections(c,2)
            for rid, key in self.front.sections.items():
                if (key in skip or rid in self.front.outer or rid in self.m.culdesac
                        or self.front.zone(self.front.bands[key].mid) != 1):
                    continue
                lane = self.m.lanes[rid][0]
                goal = lane[int(.74*len(lane))]
                if dist(goal, future.p) > 160:
                    continue
                route = self.m.search(future, goal, 1.2, goalroad=rid, ban=c.foreign | set(c.banned))
                if not route or len(set(route[1]) & self.front.outer)>1:
                    continue
                p = make_path(self.m,future,route)
                if p.s[-1]>300 or max(p.k)>c.par["curvature"] or not clear(self.m,future,p):
                    continue
                # 优先由外向内走到首个纵向通道，保留后续出口。
                options.append((p.s[-1]+2*abs(goal[1]-self.m.center[1])+abs(goal[0]-self.m.center[0]),key,p))
            if options:
                _,key,p = min(options,key=lambda a:a[0])
                if turn:
                    self.plan(c,("escape","north"),turn,"中轴东口掉头后转入上半区",now)
                else:
                    self.axis_exit.add(c.id)
                    self.plan(c,("search",key),p,"本区入口接回上半区 "+key,now)
                return

    def lower_access(self, sig, now):
        # 中轴西口前方有锥桶和收窄实线。只沿已验证的无灯入口撤回分岔，
        # 再沿本半区的第一条开放横路探查。不得绕经对方半区。
        if self.branch_options is None:
            self.branch_options = list(self.branches(self.patrols[0]))
        for c in self.patrols:
            if c.half > 0 or c.mission or c.stale or abs(c.v) > 0.12 or now < c.next_plan:
                continue
            if not any(label not in sig.known or self.front.zone(sig.known[label]) < 0
                       for label in sig.remaining):
                continue
            old = self.axis_paths.get(c.id)
            if old and len(sig.remaining) > 1:
                q = sig.known.get(sig.remaining[1])
                if (q is not None and dist(c.p, q) < CFG["local_reverse_m"]
                        and closest(old.xy, q)[1] < 4.5 and any(
                            v is not c and v.mission == ("signal", sig.remaining[0])
                            and v.path and now - v.lastmove < CFG["stall_s"] for v in self.patrols)):
                    continue
            if old:
                i, gap = closest(old.xy, c.p)
                if gap < 4 and c.u @ old.u[i] > 0.97:
                    # 取入弯前的直道切点。覆盖两侧车道后保留一次安全退出机会。
                    bends = [j for j in range(i) if old.k[j] > .04]
                    if bends:
                        j = bends[-1]
                        while j > 0 and old.k[j] > .015:
                            j -= 1
                        j = max(0, j-32)
                        xy = old.xy[j:i+1][::-1]
                        distance = old.s[i] - old.s[j:i+1][::-1]
                        if 20 < distance[-1] < 85 and not any(old.s[j] <= x <= old.s[i] for _, x in old.lights):
                            # 记录点可能位于同向另一车道。先沿车身方向退，再平滑合流。
                            straight = c.p - distance[:,None]*c.u
                            blend = smooth(distance/min(21.,max(9.,old.s[i]-old.s[bends[-1]]-3)))
                            back = Path(straight + blend[:,None]*(xy-straight), old.roads[-5:][::-1])
                            if valid_entry(self.m,c,back) and back.u[0] @ c.u < -0.96:
                                back.backin = True
                                # 近点尚未开放时保持低速倒车，下一点开放后由分岔接回。
                                if (len(sig.remaining)>1 and sig.remaining[1] in sig.known
                                        and closest(xy,sig.known[sig.remaining[1]])[1]<4.5
                                        and any(v.mission==("signal",sig.remaining[0]) for v in self.patrols)):
                                    back.near_key = True
                                self.plan(c, ("escape","axis"), back, "从中轴原入口退出至本区分岔", now, True)
                                return
            # 前序车进入确认流程后，西口一旦转往南侧就要绕大圈才能回来。
            # 只允许一次短距离接近，驶到上游直道仍未开放就继续退出，不占点等候。
            if old and len(sig.remaining) > 1:
                first, second = sig.remaining[:2]
                q = sig.known.get(second)
                runner = next((v for v in self.patrols if v is not c and not v.stale
                               and v.mission == ("signal", first) and v.path), None)
                if (runner and runner.remaining < 130 and q is not None
                        and self.front.zone(q) == 0 and closest(old.xy,q)[1] < 4.5
                        and self.last_stage.get(c.id) != second and 38 < dist(c.p,q) < 85):
                    result = self.signal_route(c, q)
                    if result and result[1] and not result[2]:
                        p = result[1]
                        j = int(p.s.searchsorted(p.s[-1]-13))
                        if (32 < p.s[-1] < 90 and j > 8 and max(p.k[j-8:j+1]) < .02
                                and not p.lights and set(p.roads) <= set(old.roads)):
                            prefix = Path(p.xy[:j+1], p.roads)
                            if clear(self.m,c,prefix):
                                prefix.axis_stage = True
                                self.last_stage[c.id] = second
                                self.plan(c, ("stage",second), prefix, "保留中轴近端入口"+second, now)
                                return
            for key, access in self.branch_options:
                if (not self.front.owns(c, access.probe) or key in self.front.covered
                        or key in self.front.reserved_by_peer(c)):
                    continue
                for rid in key.split("/"):
                    if rid not in self.m.culdesac or rid in self.m.avoid:
                        continue
                    lane = self.m.lanes[rid][0]
                    end = lane[closest(lane, access.probe)[0]]
                    current = self.m.nearest(c.p, c.u, 3, n=1)
                    if not current or current[0][0] not in self.front.outer:
                        continue
                    # 仅起点接入支路允许占用外围，内部探查不允许转往外围。
                    res = self.m.search(c,end,1.5,goalroad=rid,ban=c.banned)
                    if not res:
                        continue
                    p = make_path(self.m,c,res)
                    if (p.s[-1] > 360 or max(p.xy[:,1]) > max(c.p[1]+1, self.m.center[1]+10) or not clear(self.m,c,p)
                            or not dead_end_exit(self.m,projected(c,p.xy[-1],p.u[-1]))):
                        continue
                    p.local_probe = True
                    self.plan(c, ("search",key), p, "本区入口直达中央支路",now)
                    return

    def probe_missing(self, sig, now):
        missing = [k for k in sig.remaining if k not in sig.known]
        if (not missing or self.side_jobs
                or (sig.remaining[0] in sig.known and not self.dual)
                or (self.front.search_age < 45 and len(sig.known) < 2) or not self.patrols):
            return
        if self.branch_options is None:
            self.branch_options = list(self.branches(self.patrols[0]))
        options = []
        for key, access in self.branch_options:
            if (sig.confirmed, key) in self.checked_branches or self.branch_retry.get(key, 0) > now:
                continue
            if any(v.mission == ("search", key) and v.path for v in self.patrols):
                continue
            if key in self.front.covered or max(self.front.active_min[self.front.mask[key]]) < 25:
                continue
            self.branch_retry[key] = now + 3
            for c in self.patrols:
                if (self.dual and c.mission and c.mission[0] == "search" and c.path
                        and getattr(c.path, "first_pass", False) and c.remaining > 12):
                    continue
                if c.id in self.back_in or c.stale or c.rev or c.mission and c.mission[0] != "search":
                    continue
                if self.dual:
                    if not self.front.owns(c,access.probe) or key in self.front.reserved_by_peer(c):
                        continue
                    if c.mission == ("search", key):
                        continue
                    shared = self.front.occupied_sections(c, 1)
                    busy = self.front.occupied_sections(c, 2)
                    fees = {r: 180 for r, section in self.front.sections.items() if section in shared}
                    blocked = {r for r, section in self.front.sections.items() if section in busy}
                    blocked.update(self.front.outer | c.foreign)
                    for section in self.front.reserved_by_peer(c):
                        blocked.update(section.split("/"))
                    blocked.difference_update(r for r, *_ in self.m.nearest(c.p, c.u, 2.5, n=2))
                    if set(access.chain) & (self.m.closed | set(c.banned)):
                        continue
                    route = self.m.search(c, access.stop, 1.8, goalroad=access.chain[-1],
                                          ban=blocked | set(c.banned), penalties=fees)
                    result = (route[0], make_path(self.m, c, route)) if route else None
                else:
                    result = access.reachable(self.m, c, access.probe)
                if result and clear(self.m, c, result[1]):
                    options.append((result[0], key, c, access, result[1]))
        if options:
            _, key, c, access, path = min(options, key=lambda row: row[0])
            label = missing[0]
            self.branch_retry[key] = now + 60
            self.side_jobs[c.id] = (Entry(access, path, 0, 0, None), label)
            self.plan(c, ("side", label), path, "探查尚未覆盖的支路", now)

    def signal_route(self, c, q):
        direct = to_signal(self.m, c, q)
        if not self.dual or c.cargo or c.rev:
            return direct
        if direct and direct[1] is None:
            return direct
        # 先比较实际轨迹时间。路权、信号灯、车身净空均在候选生成阶段检查。
        options = []
        if direct:
            cost, p, rev = direct
            if not p.roads or p.roads[-1] not in self.m.culdesac or dead_end_exit(
                    self.m, projected(c, p.xy[-1], p.u[-1])) is not None:
                options.append((estimate(self.m, self.route_speed, p).seconds, direct))
        back = short_reverse(self.m, c, q)
        if back:
            options.append((3 + back.s[-1] / 2.5, (float(back.s[-1]), back, True)))
        if dist(c.p, q) <= 85 and not (direct and hasattr(direct[1], "turn")):
            near = self.m.nearest(q, None, 3.2, n=1)
            if near:
                band = self.front.bands.get(self.front.sections.get(near[0][0]))
                turn = forward_turn(self.m, c, band, q)
                if turn and clear(self.m, c, turn[1]):
                    seconds, p = turn
                    options.append((seconds, (float(p.s[-1]), p, False)))
        if not options:
            return None
        shortest = min(p.s[-1] for _, (_, p, _) in options)
        # 开口掉头与短倒可用时，禁止为了减少转弯次数选择整圈绕行。
        legal = [item for item in options if item[1][1].s[-1] <= shortest*1.30]
        return min(legal, key=lambda item: item[0] + self.traffic_memory.route_cost(c, item[1][1]))[1]

    def branch_target(self, c, q, now):
        # 记录点在断头路的开放半幅时，先验证倒入和正向撤离，再评估跨区接近。
        if self.branch_options is None:
            self.branch_options = list(self.branches(c))
        for key, access in self.branch_options:
            if not access.contains(q) or self.local_retry.get((c.id, key), 0) > now:
                continue
            if set(access.chain) & (self.m.closed | self.m.stop | self.m.prohibit | self.m.avoid):
                continue
            near = dist(c.p, access.stop) < 1.2 and c.u @ access.heading > 0.985
            if near and abs(c.v) > 0.12:
                continue
            v = c if near else projected(c, access.stop, access.heading)
            full = access.track(self.m, v)
            if not full:
                continue
            job = Entry(access, None, 0, 0, None, full)
            target = job.target(self.m, v, q)
            if not target or not valid_entry(self.m, v, target):
                continue
            job.seconds = 3 + target.s[-1] / 3.5
            if not near:
                route = self.m.search(c, access.stop, 1.8, goalroad=access.chain[-1],
                                      ban=c.banned, penalties=c.route_fees)
                if not route:
                    continue
                path = make_path(self.m, c, route)
                if not clear(self.m, c, path):
                    continue
                job.seconds += estimate(self.m, self.route_speed, path).seconds
                job.approach = path
            return job
        return None

    def try_side_entry(self, c, sig, now, direct, compare=False):
        # 只从本车可达的无灯控开口倒入，禁止横穿实线或反向穿过路口。
        label = sig.remaining[0]
        q = sig.known[label]
        if (c.rev or c.stale or c.id in self.back_in or dist(c.p, q) > 75
                or direct and direct[0] < dist(c.p, q) + 45):
            return False
        nearest = self.m.nearest(q, None, 3.0, n=4)
        keys = {self.front.sections[r] for r, *_ in nearest if r in self.front.sections}
        for key in sorted(keys):
            job = open_entry(self.m, c, self.front.bands[key], direct[1] if direct else None, q)
            if job:
                if compare:
                    return job
                self.side_jobs[c.id] = (job, label)
                self.plan(c, ("side", label), job.approach, "前往记录点侧向开口", now)
                return True
        return False

    def branch_conflict(self, c, path):
        # 两轮车从支路深处迎面驶来时，不能在它将要通过的弯道内原地等待。
        for obj in self.traffic:
            if obj.kind not in ("two_wheeler", "bike", "motorcycle") or dist(c.p, obj.p) > 38:
                continue
            if (obj.p - c.p) @ obj.vel >= 0:
                continue
            for t in range(9):
                i, gap = closest(path.xy, obj.p + t * obj.vel)
                if gap < 2.5 and obj.vel @ path.u[i] < -0.6:
                    return True
        return False

    def side_step(self, c, sig, now):
        job, label = self.side_jobs[c.id]
        q = sig.known.get(label)
        if self.dual and job.state == "read" and c.path and c.rev:
            if label in sig.remaining and (c.patrol_wait or self.branch_conflict(c, c.path)):
                c.patrol_wait = True
                if abs(c.v) >= 0.12:
                    return
                path = exit_access(self.m, c, job.access, c.path)
                if clear(self.m, c, path):
                    self.plan(c, ("side", label), path, "退出两轮车通道，等待重新倒入", now)
                    job.state = "retry"
                    return
                c.patrol_wait = False
                if self.branch_conflict(c, c.path):
                    c.patrol_wait = True
                    return
            # 倒入途中才读到铭牌时，及时截短探测路径，留出前进撤离的时间。
            if q is not None and label in sig.remaining[:1] and dist(c.path.xy[-1], q) > 2.7:
                target = job.target(self.m, c, q)
                if target:
                    j = closest(target.xy, q)[0]
                    end = max(2, int(target.s.searchsorted(target.s[j] - 1.3)))
                    short = Path(target.xy[:end + 1], target.roads)
                    room = short.s[-1] - c.path.s[c.idx]
                    if (room > abs(c.v) * 0.6 + c.v**2 / (2 * CFG["decel"])
                            and dist(short.xy[-1], q) < 2.3 and clear(self.m, c, short)):
                        short.backin = short.entered = True
                        self.plan(c, ("side", label), short, "倒入就近读取" + label, now, True)
                        c.idx = closest(short.xy, c.p)[0]
                        c.advance()
            if not sig.remaining and not sig.scanned and scan_corridor(self.m, c, sig.marker):
                if abs(c.v) < 0.12:
                    self.side_jobs.pop(c.id)
                    self.idle(c, now, "C点直行接续F")
                else:
                    c.patrol_wait = True
                return
            if label not in sig.remaining and abs(c.v) < 0.12:
                path = exit_access(self.m, c, job.access, c.path)
                if clear(self.m, c, path):
                    self.plan(c, ("side", label), path, "已确认，正向撤出支路", now)
                    job.state = "exit"
                    return
        # 临时占道只影响倒入时机；正式封路仍立即放弃该入口。
        permanent = self.m.closed | self.m.stop | self.m.avoid | self.m.prohibit
        unavailable = (bool(set(job.access.chain) & permanent) if self.dual
                       else not job.available(self.m, c))
        if (not c.path and job.state != "retry") or (c.path and set(c.path.roads) & self.m.closed) or (
                job.state in ("approach", "retry") and unavailable):
            self.idle(c, now, "开口不可用，重选路线")
        elif abs(c.v) >= 0.12 or c.remaining > 0.85:
            if not self.stalled(c, now):
                return
        elif job.state == "redirect" and label in sig.remaining[:1] and q is not None:
            direct = self.signal_route(c, q)
            if direct and not direct[2] and clear(self.m, c, direct[1]):
                self.side_jobs.pop(c.id)
                self.plan(c, ("signal", label), direct[1], "从分岔就近确认" + label, now)
                return
        elif job.state in ("approach", "retry") and (label in sig.remaining[:1]
                or self.dual and label in sig.remaining and q is None):
            job.full = job.access.track(self.m, c)
            if self.dual and job.full and (
                    not job.available(self.m, c) or self.branch_conflict(c, job.full)):
                since = self.entry_hold.setdefault(c.id, now)
                if now - since < CFG["branch_wait_s"]:
                    c.goal = "保留原入口，复核两轮车净空"
                    return
                self.entry_hold.pop(c.id, None)
                self.side_jobs.pop(c.id)
                key = self.front.sections.get(job.access.road)
                self.local_retry[c.id, key] = now + 5
                self.signal_retry[c.id, label] = now + 5
                self.idle(c, now, "入口持续占用，比较备用入口", 1.0)
                return
            self.entry_hold.pop(c.id, None)
            target = job.target(self.m, c, q) if q is not None else job.full
            if target and not valid_entry(self.m, c, target):
                target = None
            if target:
                target.backin = True
                self.plan(c, ("side", label), target, "倒入开口读取记录点", now, True)
                job.state = "read"
                return
        elif job.state == "read":
            if q is None:
                self.checked_branches.add((sig.confirmed, self.front.sections.get(job.access.road)))
            if label in sig.remaining[:1] and now - c.lastmove < 4:
                return
            path = exit_access(self.m, c, job.access, c.path)
            if path and clear(self.m, c, path):
                self.plan(c, ("side", label), path, "读取后正向驶出", now)
                job.state = "exit"
                return
        self.side_jobs.pop(c.id)
        self.idle(c, now, "复核记录点，继续调度", 0.3)

    def target_jobs(self, sig, now):
        assigned = {label for _, label in self.side_jobs.values()}
        for car in self.patrols:
            resume = getattr(car.path, "yield_resume", None)
            if resume and resume[2][0] == "signal":
                assigned.add(resume[2][1])
            if car.mission and car.mission[0] in ("probe", "leave") and car.id in self.return_target:
                assigned.add(self.return_target[car.id])
            else:
                self.return_target.pop(car.id, None)
        for c in self.cars:
            if getattr(c.path, "patrol_recovery", None):
                if c.mission and c.mission[0] == "signal":
                    assigned.add(c.mission[1])
                continue
            if c.mission and c.mission[0] in ("signal", "entry", "probe", "brake"):
                label = c.mission[1]
                if label not in sig.remaining:
                    self.idle(c, now)
                else:
                    assigned.add(label)
        # 已知坐标不代表开放。锁定点不取得车辆所有权。
        for label in (sig.remaining[:1] if self.dual else sig.remaining):
            if label not in sig.known or label in assigned:
                continue
            # 未找到前序点时留出车辆补搜，避免为锁定的 C 横穿地图。
            if any(k not in sig.known for k in sig.remaining if k < label):
                continue
            q = sig.known[label]
            for peer in self.patrols:
                planned = getattr(peer.path, "next_entry", None)
                if (planned and planned[0] == label and dist(planned[1], q) < .4
                        and now < planned[3] and now - peer.lastmove < 3 and not peer.stale
                        and not set(planned[2].roads) & (self.m.closed | set(peer.banned))):
                    return
            # 已经撤出护栏的探测车很快能接手另一半幅，避免两辆信号车同时横穿地图换岗。
            if (
                any(
                    v.mission == ("leave", label)
                    and v.path
                    and v.remaining < 35
                    and now - v.lastmove < CFG["stall_s"]
                    for v in self.cars
                )
                and min(
                    (dist(v.p, q) for v in self.patrols if v.mission != ("leave", label)),
                    default=float("inf"),
                )
                > CFG["observe_m"]
            ):
                continue
            since = self.unserved.setdefault(label, now)
            rescue = label == sig.remaining[0] and now - since >= 4.0
            options = []
            for i, c in enumerate(self.patrols):
                if label != sig.remaining[0] and self.signal_retry.get((c.id, label), 0) > now:
                    continue
                if label == sig.remaining[0] and self.signal_retry.get((c.id, label), 0) > now and dist(c.p, q) < 3:
                    continue
                if getattr(c.path, "patrol_recovery", None):
                    continue
                # 仅限预备的 O/F 无权阻止当前 ABC 派单；换向前必须先完成撤出。
                if self.dual and (c.stale or self.signal_retry.get((c.id, label), 0) > now
                                  or c.mission and c.mission[0] == "escape"):
                    continue
                if c.next_plan > now and dist(c.p, q) > CFG["observe_m"]:
                    continue
                settling = c.mission and c.mission[0] == "settle"
                if c.mission and c.mission[0] in ("entry", "probe", "leave"):
                    continue
                if settling and (not self.dual or c.rev or not c.path or c.v < .12
                                 or c.path.roads and c.path.roads[-1] in self.m.culdesac):
                    continue
                if (self.dual and self.front.zone(q)==0 and dist(c.p,q)>100 and now-since<14
                        and any(v is not c and not v.stale and dist(v.p,q)<42
                                for v in self.patrols)):
                    continue
                if (self.dual and self.front.zone(q) == 0
                        and any(v is not c and not v.stale and v.mission and v.path
                                and v.mission[0] == "escape" and now-v.lastmove < 10
                                and (v.mission[1] == "axis" and abs(v.path.xy[0][0]-q[0])<60
                                     or c.mission and c.mission[0]=="stage" and c.mission[1]!=label)
                                for v in self.patrols)):
                    continue
                if not self.dual and not rescue and c.mission and c.mission[0] == "patrol" and dist(c.p, q) > 32:
                    continue
                if c.mission and c.mission[0] == "signal" and c.mission[1] < label:
                    continue
                if c.id in self.side_jobs or c.id in self.back_in:
                    continue
                if self.dual and not self.front.owns(c, q):
                    continue
                # 已驶过分岔时，完成近端未见区的探测再折返，避免将整段入口走两遍。
                if (self.dual and c.mission and c.mission[0]=="search"
                        and getattr(c.path,"local_probe",False) and 1 < c.remaining < 205
                        and dist(c.p,q)>100 and any(k not in sig.known for k in sig.remaining)
                        and now-c.hold < 85 and now < CFG["task_seconds"]-180):
                    continue
                # 开放时已在读取区内，保留向前的观察窗口。SDK 在行驶中也能提交。
                if (self.dual and not c.rev and c.path and getattr(c.path, "first_pass", False)
                        and c.mission and c.mission[0] == "search" and c.remaining > 1.
                        and getattr(c.path, "rolling_label", None) != label
                        and .15 < c.v < 2. and dist(c.p, q) < min(2.9, CFG["key_m"])
                        and abs((q - c.p) @ left(c.u)) < 2.):
                    c.path.rolling_label = label
                    c.path.pace_until = (float(c.path.s[c.idx]), 1.)
                    c.mission, c.goal = ("signal", label), "行进读取刚开放的" + label
                    c.hold = c.lastmove = now
                    self.unserved.pop(label, None)
                    return
                result = self.signal_route(c, q)
                if settling:
                    # 回执到达时车还在行进，只有可平滑衔接的同向路线能替换制动段。
                    if not result or not result[1] or result[2]:
                        continue
                    onward = result[1]
                    if (onward.s[-1] > 355 or c.u @ onward.u[0] < .985
                            or dist(onward.xy[0], c.p) > .9 or c.remaining < 0.
                            or any(dist(c.path.at(c.path.s[c.idx]+d), onward.at(d)) > .7
                                   for d in (1., min(5., c.remaining)))):
                        continue
                if self.dual and not c.rev and not settling:
                    if c.mission and c.mission[0] in ("search", "stage"):
                        stop = brake_before_reverse(self.m, c, q)
                        if stop:
                            seconds = 4 + c.v / CFG["decel"] + dist(stop.xy[-1], q) / 2.5
                            options.append((seconds, i, c, stop, False, "brake"))
                    branch = self.branch_target(c, q, now)
                    if branch:
                        options.append((branch.seconds, i, c, branch, True, "side"))
                if (self.dual and now - since < 7 and result and result[0] > 120
                        and any(v.path and v.mission and v.mission[0] == "search"
                                and dist(v.p, q) < CFG["observe_m"] + 2 for v in self.patrols)):
                    continue
                if label == sig.remaining[0] and self.dual and not settling:
                    job = self.try_side_entry(c, sig, now, result, compare=True)
                    if job:
                        options.append((job.seconds + 4, i, c, job, True, "side"))
                elif not settling and label == sig.remaining[0] and self.try_side_entry(c, sig, now, result):
                    options.clear()
                    assigned.add(label)
                    break
                if result is None:
                    if self.access and self.access.contains(q):
                        entry = self.access.reachable(self.m, c, q)
                        if entry:
                            old = self.axis_paths.get(c.id)
                            if (self.dual and old and entry[1].s[-1]>200 and closest(old.xy,q)[1]<10
                                    and closest(old.xy,c.p)[1]<3 and dist(c.p,q)<40
                                    and (c.mission and getattr(c.path,"first_pass",False)
                                         or not c.mission and now-since<10)):
                                continue
                            cost = entry[0] + 46.0
                            if self.dual:
                                cost = estimate(self.m, self.route_speed, entry[1]).seconds + 20
                            options.append((cost, i, c, entry[1], False, "entry"))
                    continue
                cost, path, rev = result
                if self.dual:
                    if rev:
                        cost = 3 + path.s[-1] / 2.5
                    else:
                        cost = estimate(self.m, self.route_speed, path).seconds if path else 0
                        cost += CFG["turn_green_s"] / 2 if hasattr(path, "turn") else 0
                    cost += self.traffic_memory.route_cost(c, path)
                    if path:
                        if path.roads and path.roads[-1] in self.m.culdesac:
                            cost += 24  # 正向驶入后需额外倒出
                        cost += 5 * len(self.front.planned_sections(path.roads[1:-1])
                                        & self.front.reserved_by_peer(c))
                if c.mission and c.mission[0] == "signal":
                    cost += 12 if self.dual else 75.0
                if c.mission and c.mission[0] == "search" and label != sig.remaining[0]:
                    cost += 10 if self.dual else 60
                options.append((cost, i, c, path, rev, "signal"))
            if label in assigned:
                continue
            if not options:
                if now - self.last_alert >= 6.0:
                    self.log.say(
                        "目标未派车",
                        label,
                        pretty(q),
                        "最近距离",
                        round(min((dist(c.p, q) for c in self.patrols), default=float("inf")), 2),
                        "米，重查其它入口和可用车辆",
                    )
                    self.last_alert = now
                continue
            # 只在同一目标、同一可行性条件下比距离，计入支路倒入的末段。
            if self.dual:
                def distance(option):
                    p = option[3]
                    if option[5] == "side":
                        return (p.approach.s[-1] if p.approach else 0.) + dist(p.access.stop, q)
                    if option[5] == "entry":
                        return p.s[-1] + dist(p.xy[-1], q)
                    if option[5] == "brake":
                        return p.s[-1] + dist(p.xy[-1], q)
                    return p.s[-1] if p else 0.
                short = min(map(distance, options))
                options = [o for o in options if distance(o) <= max(short * 1.3, short + 3)]
                if short > 180 and now - since < 40:
                    # 刚确认上一点的车还在短距离撤出，不能立刻把同一任务派给远处车辆。
                    for peer in self.patrols:
                        if (not peer.path or peer.stale or not peer.mission
                                or peer.mission[0] not in ("escape","leave","settle")
                                or peer.remaining > 80 or not self.front.owns(peer, q)
                                or now - peer.lastmove >= CFG["stall_s"]):
                            continue
                        future = projected(peer, peer.path.xy[-1],
                                           peer.path.u[-1] * (-1 if peer.rev else 1))
                        future.path, future.rev = None, False
                        # 前一回执可能在行驶中到达。把必需的倒出段提前计入下一次派车。
                        retreat = 0.
                        if peer.mission[0] == "settle":
                            out = dead_end_exit(self.m, future)
                            if out:
                                future = projected(peer, out.xy[-1], -out.u[-1])
                                future.path, future.rev = None, False
                                retreat = out.s[-1]
                        route = self.signal_route(future, q)
                        length = route[1].s[-1] if route and route[1] else float("inf")
                        if not route and self.access and self.access.contains(q):
                            entry = self.access.reachable(self.m, future, q)
                            if entry:
                                length = entry[1].s[-1] + dist(entry[1].xy[-1], q)
                        # 另一车还保有后续点的短入口时，先等当前车完成一小段撤出。
                        protect = any(k in sig.known and dist(car.p, sig.known[k]) < 55
                                      for k in sig.remaining[1:] for car in self.patrols if car is not peer)
                        if (1.05 if protect else 1.30) * (peer.remaining + retreat + length) < short:
                            return
            # 中轴是共用区。已有一车正接近下一点时，保持分工，除非换车明显更快。
            def rank(option):
                seconds, i, car = option[:3]
                if self.dual and car.mission and car.mission[0]=="stage" and car.mission[1]!=label:
                    seconds += CFG["handoff_gain_s"]
                return seconds, i
            cost, _, c, path, rev, kind = min(options, key=rank)
            if kind == "brake":
                self.plan(c, ("brake", label), path, "同车道制动后复核倒车" + label, now)
                return
            if kind == "side":
                self.side_jobs[c.id] = (path, label)
                if path.approach is None:
                    path.state = "retry"
                    self.plan(c, ("side", label), None, "原入口复核" + label, now)
                    self.side_step(c, sig, now)
                else:
                    self.plan(c, ("side", label), path.approach, "比较后选择支路入口" + label, now)
                assigned.add(label)
                self.unserved.pop(label, None)
                continue
            self.plan(
                c, (kind, label), path, ("支路入口" if kind == "entry" else "信号") + label, now, rev
            )
            self.unserved.pop(label, None)
            assigned.add(label)

    def handoff(self, sig, now):
        # 已选路线持续受阻，或刚驶出支路的空车有大幅更短的同区路线，才接管。
        if now < self.next_handoff or not sig.remaining:
            return
        label = sig.remaining[0]
        owner = next((v for v in self.patrols if v.mission == ("signal", label)), None)
        if (not owner or not owner.path or owner.rev or owner.remaining < 10 or sig.pending is not None
                or abs(owner.v) > .15 or hasattr(owner.path, "turn")
                or owner.why.startswith(("灯控", "车队让行", "窄口", "换挡", "避让", "倒入"))):
            return
        self.next_handoff = now + 1.
        if now - owner.lastmove < 8 and owner.remaining < 180:
            return
        other = next(v for v in self.patrols if v is not owner)
        if other.mission or other.stale or abs(other.v) > 0.15 or label not in sig.known:
            return
        if not self.front.owns(other, sig.known[label]):
            return
        result = self.signal_route(other, sig.known[label])
        if not result or not result[1]:
            return
        _, route, reverse = result
        current = estimate(self.m, self.route_speed, owner.path).seconds
        current *= owner.remaining / max(1., owner.path.s[-1])
        alternate = 3 + route.s[-1] / 2.5 if reverse else estimate(self.m, self.route_speed, route).seconds
        if now - owner.lastmove < 8 and route.s[-1] > .70 * owner.remaining:
            return
        if current - alternate >= CFG["handoff_gain_s"]:
            self.idle(owner, now, "可用车辆接手更短路线")
            self.plan(other, ("signal", label), route, "就近接管" + label, now, reverse)
            self.log.say("接管预计节省", label, round(current - alternate, 1))

    def recover_idle(self, sig, now):
        # 单车计时，队友行驶不会清零。合规等灯、正在让行及回执等待均有任务归属。
        for c in self.patrols:
            if c.mission or c.stale or abs(c.v) > 0.15:
                self.idle_since.pop(c.id, None)
                continue
            age = now - self.idle_since.setdefault(c.id, now)
            if now < self.recheck_at.get(c.id, 0):
                continue
            self.recheck_at[c.id] = now + (1 if age < 5 else 3)
            near = self.m.nearest(c.p, c.u, 2.0, n=1)
            if near and near[0][0] in self.m.culdesac:
                back = dead_end_exit(self.m, c)
                if back:
                    self.plan(c, ("escape", near[0][0]), back, "退出断头车道后重新派单", now, True)
                    continue
            if age < CFG["idle_plan_s"]:
                continue
            self.next_retry = now
            c.next_plan = now
            if age >= 5:
                self.branch_retry = {k: t for k, t in self.branch_retry.items()
                                     if t > now and any(job.access.road in k.split("/")
                                                       for job, _ in self.side_jobs.values())}
            if age >= 8:
                label = sig.remaining[0]
                owner = next((v for v in self.patrols if v.mission and v.mission[1] == label), None)
                if not owner:
                    self.unserved[label] = now - 8
                c.goal = "复核可行入口" if not owner else "复核补搜和并行任务"
                self.log.say("单车复查", c.name, round(age, 1), label, owner and owner.name,
                             "未定位", [k for k in sig.remaining if k not in sig.known],
                             "当前路段", near and near[0][0], "临时禁行", sorted(c.banned))

    def stage_next(self, sig, now):
        # 有确认进度且已无补搜任务时，空车只接近下一点的上游，不能停车守未开放铭牌。
        if len(sig.remaining) < 2:
            return
        current, label = sig.remaining[:2]
        if any(k not in sig.known for k in sig.remaining[1:]):
            return
        probing = current not in sig.known
        if probing and not sig.check_car and not sig.confirmed:
            return
        owner = next((v for v in self.patrols if v.mission in (("signal", current), ("side", current))
                      and v.path and not v.stale and (abs(v.v) > 0.15 or now - v.lastmove < 4)), None)
        if not owner and sig.check_car and (not probing or len(sig.remaining) == 2 and self.side_jobs):
            owner = next((v for v in self.patrols if v.path and v.mission and not v.stale
                          and v.mission[0] in ("entry","leave","escape","probe")), None)
        if not owner and probing:
            # 仅余一个未知点，队友已驶入独立探查支路。补搜车可沿本区上游接近下一点，
            # 在正常搜索仍有空白、队友受阻或需要掉头时不提前占用它。
            owner = next((v for v in self.patrols if v.mission and v.mission[0] == "search"
                          and getattr(v.path, "local_probe", False) and not v.stale
                          and 0 < v.remaining < 145 and abs(v.v) > .15), None)
        if not owner or (owner.remaining > 250 and not sig.check_car):
            return
        for c in self.patrols:
            if (c.mission or c.stale or abs(c.v) > 0.15 or now < c.next_plan
                    or self.last_stage.get(c.id) == label):
                continue
            q = sig.known[label]
            if not self.front.owns(c,q):
                continue
            result = self.signal_route(c, q)
            # 护栏支路的目标在路网外，只预接到开口上游，不提前倒入。
            if not result and self.access and self.access.contains(q):
                entry = self.access.reachable(self.m, c, q)
                if entry:
                    result = (entry[0], entry[1], False)
            if not result or not result[1] or result[2]:
                continue
            p = result[1]
            if probing and getattr(owner.path, "local_probe", False):
                if (p.s[-1] > 340 or self.front.planned_sections(p.roads[1:])
                        & self.front.reserved_by_peer(c)):
                    continue
            if (hasattr(p, "turn") or p.s[-1] < 50
                    or (not sig.check_car and p.s[-1] > 350)
                    or (sig.check_car and estimate(self.m,self.route_speed,p).seconds > CFG["task_seconds"]-now-30)
                    or (self.front.planned_sections(p.roads[1:]) & self.front.reserved_by_peer(c)
                        and now - self.idle_since.get(c.id, now) < 5)):
                continue
            # 选路口外的直道切点，保留所有经过的停止线。
            for margin in (18, 25, 35, 45, 55, 65, 80, 95):
                i = int(p.s.searchsorted(p.s[-1] - margin))
                if (p.s[i] < 20 or max(p.k[i-20:i+20]) > 0.012
                        or any(abs(x-p.s[i]) < 14 for _, x in p.lights)):
                    continue
                road = self.m.nearest(p.xy[i], p.u[i], 1.6, n=1)
                if not road or road[0][0] in self.m.culdesac or self.m.length[road[0][0]] < 30:
                    continue
                lamps = [(r, p.stop_geometry[r][2]) for r, x in p.lights if x < p.s[i]]
                prefix = Path(p.xy[:i+1], p.roads, lamps)
                prefix.slow = [(x, h) for x, h in p.slow if x < p.s[i]]
                if len(prefix.lights) == len(lamps) and clear(self.m, c, prefix):
                    self.last_stage[c.id] = label
                    self.plan(c, ("stage", label), prefix, "接近下一开放入口" + label, now)
                    return

    def watch(self, sig, now):
        # 区分合规等灯、现场等回执和真正无派单。所有恢复路径仍通过同一组安全检查。
        label = sig.remaining[0] if sig.remaining else ("O" if sig.scanned else "F")
        if self.watch_goal != label or any(abs(c.v) > 0.18 for c in self.cars):
            self.still_since = None
            self.watch_goal = label
        if self.still_since is None:
            self.still_since = now
        if (
            now - self.still_since < CFG["idle_recheck_s"]
            or now - self.last_watch < CFG["idle_recheck_s"]
        ):
            return
        self.last_watch = now
        q = self.m.checkpoint if label == "O" else sig.block_xy if label == "F" else sig.known.get(label)
        active = next(
            (
                c
                for c in self.cars
                if c.mission
                and c.path
                and c.why.startswith("灯控")
                and (
                    c.mission[1] == label
                    or (c.mission[0] == "search" and label in sig.remaining)
                )
            ),
            None,
        )
        if active:
            self.log.say("全车静止复查", label, "保留灯控停车", active.name)
            return
        if label != "F" and q is not None and any(dist(c.p, q) <= CFG["key_m"] for c in self.patrols):
            self.log.say("全车静止复查", label, "已在打卡范围，核查铭牌状态和回执")
            self.next_retry = now
            return
        self.rescues += 1
        self.log.say(
            "全车静止复查",
            label,
            "重新评估入口、让行与备用车",
            [(c.name, c.why, round(dist(c.p, q), 2) if q is not None else None) for c in self.cars],
        )
        self.next_retry = now
        if label in ("F", "O"):
            if self.dual:
                for c in self.patrols:
                    if not c.mission:
                        c.next_plan = now
                    elif c.mission == ("patrol", "O") and not c.path:
                        if sig.check_car or now - c.hold > CFG["idle_recheck_s"]:
                            self.idle(c, now, "重新核查O与扫码入口")
            return
        self.unserved[label] = now - 5.0
        for c in self.patrols:
            if not c.mission:
                c.next_plan = now
            elif (
                c.mission == ("signal", label)
                and not c.rev
                and (c.path is None or c.why == "车队让行" or now - c.lastmove > CFG["stall_s"])
            ):
                self.idle(c, now, "重新选择打卡入口")

    def park_at_scan(self, sig):
        """F 是本局终点。按实际到点车辆锁定，等待扫码回执期间仍保留观测。"""
        if not self.dual or sig.remaining:
            return
        for c in self.patrols:
            if c.scan_parked:
                continue
            confirmed = sig.scanned and sig.scan_car == c.id
            reached = (
                sig.marker is not None
                and (sig.active or sig.scanned or c.mission == ("patrol", "F"))
                and dist(c.p, sig.marker) <= sig.scan_radius
            )
            if not (confirmed or reached):
                continue
            self.side_jobs.pop(c.id, None)
            self.back_in.pop(c.id, None)
            self.dock_paths.pop(c.id, None)
            c.path_to(None, "到达F，原地驻车")
            c.mission = ("patrol", "parked_F")
            c.scan_parked = True
            c.speed = 0.0
            c.patrol_wait = False
            self.log.say("F终点驻车", c.name, pretty(c.p), "已确认" if confirmed else "等候扫描回执")

    def parking_constraints(self):
        roads = {r for chain in self.haul_exits.values() for r in chain}
        paths = [(truck.dim, p) for truck in self.cars if truck.cargo
                 for p in self.haul_paths.get(truck.id, ())]
        return roads, paths

    def clear_parking(self, c, now, roads, paths):
        """只在不可安全驻车的位置做一次收尾清路；已扫码的车辆不重新派单。"""
        if c.scan_parked or c.patrol_finished:
            return False
        if c.mission == ("patrol", "pullout") and c.path:
            if abs(c.v) >= .12:
                c.lastmove = now
                return True
            if c.remaining > .65 and now - c.lastmove < CFG["stall_s"] and not self.m.closed.intersection(c.path.roads):
                return True
            self.idle(c, now, "清路后复核驻车点")
        if abs(c.v) >= .12:
            return False
        if now < getattr(c, "parking_retry", 0.):
            return True
        blocked = parking_obstructs(self.m, c, roads, paths)
        if not blocked and getattr(c, "cleared_once", False):
            return False
        move = parking_pullout(self.m, c, self.traffic, roads, self.traffic_memory,
                               self.signals.marker, paths)
        if move:
            p, reverse = move
            c.cleared_once = True
            self.plan(c, ("patrol", "pullout"), p, "让出运输通道及动态车流后驻车", now, reverse)
            return True
        if blocked:
            c.parking_retry = now + 1.
            if c.mission != ("patrol", "clear_wait"):
                self.plan(c, ("patrol", "clear_wait"), None, "运输出口占用，等待安全清路", now)
            return True
        return False

    def finish_patrols(self, now):
        """ABC、O、F 均已确认。取消常规派单，在原地停车并持续监测。"""
        roads, paths = self.parking_constraints()
        for c in self.patrols:
            if not c.patrol_finished:
                if (c.mission == ("patrol", "O") and c.path and c.remaining > .8
                        and now - c.lastmove < CFG["stall_s"]):
                    # O 回执在路口内返回，沿已验证轨迹完成最后的驶离段。
                    if abs(c.v) >= .12:
                        c.lastmove = now
                    continue
                if self.clear_parking(c, now, roads, paths):
                    continue
                if c.path and abs(c.v) >= .12 and not c.scan_parked:
                    c.mission = ("patrol", "stopping")
                    c.goal = "信号任务完成，沿原轨迹减速"
                    c.patrol_wait = False
                    continue
                c.patrol_finished = True
                c.next_plan = now
                self.side_jobs.pop(c.id, None)
                self.back_in.pop(c.id, None)
                self.log.say("信号任务完成，就地驻车", c.name, pretty(c.p))
            if getattr(c.path, "parking_threat", None):
                if abs(c.v) >= .12 or (c.remaining > .55 and now - c.hold < 6.
                                        and not self.m.closed.intersection(c.path.roads)):
                    continue
                self.log.say("避险结束，重新驻车", c.name, pretty(c.p))
                c.next_plan = now + .5
            if c.mission != ("patrol", "parked_F" if c.scan_parked else "parked") or c.path:
                c.path_to(None, "信号车原地驻车监测")
                c.mission = ("patrol", "parked_F" if c.scan_parked else "parked")
                c.patrol_wait = False
            if now < c.next_plan:
                continue
            c.next_plan = now + .15
            move = park_maneuver(self.m, c, self.traffic, roads, self.traffic_memory, paths)
            if move:
                p, reverse = move
                c.path_to(p, "驻车避险短移", reverse)
                c.mission = ("patrol", "avoid")
                c.hold = now
                self.log.say("驻车预测冲突", c.name, p.parking_threat, "倒车" if reverse else "前移",
                             round(float(c.remaining), 1), "米")

    def ready_to_stop(self, sig):
        if self.dual:
            return sig.complete and all(
                v.patrol_finished and not v.path and abs(v.v) < .12 for v in self.patrols
            )
        # O 的回执可能在路口内返回，先驶离路口。黄标处也走完最后的低速对位段。
        return sig.complete and not any(
            c.mission in (("patrol", "O"), ("patrol", "F"))
            and c.path
            and (c.remaining > 0.8 or abs(c.v) > 0.16)
            for c in self.cars
        )

    def record_turn(self, c, now, lights):
        p = c.path
        if not p or not hasattr(p, "turn"):
            return
        gate, entry, leave, radius = p.turn
        progress = p.s[-1] - c.remaining
        if progress < entry or getattr(p, "turn_done", False):
            return
        if not hasattr(p, "passage"):
            lamp = lights.get(gate)
            p.passage = {
                "car": c.name,
                "gate": gate,
                "radius_m": round(float(radius), 2),
                "entry_s": round(float(now), 3),
                "exit_s": None,
                "color": getattr(lamp, "color", "unknown"),
                "green_remaining_s": round(float(getattr(lamp, "seconds_until_change", 0.0)), 2),
                "max_error_m": 0.0,
            }
            self.turns.append(p.passage)
            self.log.say("车心进入掉头开口", dict(p.passage))
        item = p.passage
        item["max_error_m"] = max(item["max_error_m"], round(abs(float(c.offset)), 3))
        if progress >= leave:
            p.turn_done = True
            item["exit_s"] = round(float(now), 3)
            self.log.say("掉头回正", dict(item))

    def consider_turn(self, sig, now, traffic, lights):
        if not sig.remaining or not CFG["allow_patrol_uturn"]:
            return
        label = sig.remaining[0]
        q = sig.known.get(label)
        for c in self.patrols:
            if c.mission != ("signal", label) or not c.path or c.rev or q is None:
                continue
            near = self.m.nearest(q, None, 3.5, n=1)
            if not near:
                continue
            band = self.front.bands.get(self.front.sections.get(near[0][0]))
            if band is None:
                continue
            if hasattr(c.path, "turn") or now < self.turn_checks.get(c.id, 0.0):
                continue
            risk = traffic_alert(self.m, c, traffic, lights, self.fleet_ids)
            if risk:
                # 探测车可能只在一个采样区间看到横向来车。留出驶离窄口、重新对齐的时间。
                self.queue_alerts[c.id] = (now + 8.0, c.path, risk)
            alert = self.queue_alerts.get(c.id)
            if not alert or alert[0] < now or alert[1] is not c.path:
                if not self.dual or dist(c.p, q) > 85:
                    continue
                risk = None
            else:
                risk = alert[2]
            self.turn_checks[c.id] = now + 0.65
            if self.dual:
                candidate = forward_turn(self.m, c, band, q)
                if not candidate:
                    continue
                cost, path = candidate
                budget = estimate(self.m, self.route_speed, c.path).seconds * (
                    c.remaining / max(0.1, c.path.s[-1]))
                if cost + 1 < budget + (CFG["queue_delay_s"] if risk else 0):
                    self.plan(c, c.mission, path, "经开放路口掉头接近" + label, now)
                continue
            result = turn_candidate(self.m, c, band, q)
            if not result:
                continue
            cost, path, budget = result
            self.log.say(
                "比较开口路线",
                c.name,
                risk,
                "原路线含排队",
                round(budget, 1),
                "开口回转",
                round(cost, 1),
                "入口",
                path.turn[0],
                "半径",
                round(path.turn[-1], 2),
            )
            path = turn_target(self.m, c, path, 0, q)
            if not clear(self.m, c, path):
                continue
            self.plan(c, c.mission, path, "按实测车道接近" + label, now)
            self.turn_checks[c.id] = float("inf")

    def dispatch(self, sig, now, traffic=(), lights=None):
        self.traffic = traffic
        if self.dual:
            self.traffic_memory.update(traffic, now)
        self.lights = lights or {}
        self.signals = sig
        if sig.pending is not None and now - sig.pending > 5:
            sig.pending = None
        if not self.initialized:
            self.initial(sig, now)
        self.park_at_scan(sig)
        if self.dual:
            for car in self.patrols:
                if car.path and (car.why.startswith("实线保护") or getattr(car.path, "patrol_recovery", None)):
                    truck_turn.recover_patrol_turn(self, car, sig, now, traffic)
            self.yield_to_traffic(sig, now)
        if self.dual and sig.complete:
            for c in self.cars:
                c.banned = {k: v for k, v in c.banned.items() if v > now}
            self.finish_patrols(now)
            return
        for patrol in self.patrols:
            self.record_turn(patrol, now, lights or {})
        self.consider_turn(sig, now, traffic, lights or {})
        if self.ready_to_stop(sig) and not self.haul:
            return
        if not sig.complete:
            self.watch(sig, now)
        # 长时间驻守的车辆占用本车道，下一辆车在进入该路段前就改走其它通道。
        occupied = {}
        for other in self.cars:
            if not other.path and abs(other.v) < 0.2 and other.mission:
                near = self.m.nearest(other.p, other.u, 2.2, n=1)
                if near and len(self.m.lanes[near[0][0]]) == 1:
                    occupied[other.id] = near[0][0]
        for c in self.cars:
            c.occupied = {r for vid, r in occupied.items() if vid != c.id}
        if self.ready_to_stop(sig):
            for c in self.cars:
                c.banned = {k: v for k, v in c.banned.items() if v > now}
            return
        observers = self.cars if self.dual else self.patrols
        self.front.update([c for c in observers if not c.stale], sig.confirmed)
        if self.dual:
            self.front.reserve(self.cars, self.side_jobs)
            for car in self.patrols:
                busy = self.front.occupied_sections(car, 2)
                peer = self.front.reserved_by_peer(car)
                seen = self.front.occupied_sections(car, 1)
                car.route_fees = {
                    r: (140 if k in busy else 75 if k in peer else 30 if k in seen else 0)
                    for r, k in self.front.sections.items()
                }
                if self.front.owns(car, car.p):
                    for rid in car.foreign:
                        car.route_fees[rid] = car.route_fees.get(rid, 0) + 420
        self.front.search_age = now - self.started_at if self.stage == sig.confirmed else 0.0
        if self.stage != sig.confirmed:
            self.stage = sig.confirmed
            self.started_at = now
            for car in self.cars:
                if sig.remaining and car.mission == ("signal", sig.remaining[0]):
                    car.hold = now
        for c in self.cars:
            c.banned = {k: v for k, v in c.banned.items() if v > now}
            if (c.cargo or c.scan_parked or getattr(c.path, "yield_resume", None)
                    or getattr(c.path, "patrol_recovery", None)):
                continue
            if getattr(c.path, "pace_until", None):
                c.path.pace_until = None
            if c.id in self.side_jobs:
                job, label = self.side_jobs[c.id]
                if (self.dual and sig.remaining and label != sig.remaining[0]
                        and job.state in ("read", "approach", "retry")
                        and sig.remaining[0] in sig.known
                        and job.access.contains(sig.known[sig.remaining[0]])
                        and not any(v is not c and v.mission == ("signal", sig.remaining[0])
                                    for v in self.patrols)):
                    self.side_jobs[c.id] = (job, sig.remaining[0])
                    c.mission = ("side", sig.remaining[0])
                self.side_step(c, sig, now)
                if c.id not in self.side_jobs:
                    self.entry_hold.pop(c.id, None)
                continue
            if c.path and set(c.path.roads) & sig.closed:
                self.idle(
                    c,
                    now,
                    "F 扫描已确认，保持停车"
                    if sig.scanned and c.mission == ("patrol", "F")
                    else "公开封路重规划",
                )
            if (self.dual and c.mission and c.mission[0] == "stage" and sig.remaining
                    and getattr(c.path, "next_key", None) is not None):
                label = c.mission[1]
                if label in sig.remaining[:1] and label in sig.known and dist(c.path.next_key, sig.known[label]) < .4:
                    # 保留已经过的停止线及掉头进度，不在路口中间重新起算一条整圈路线。
                    full = c.path.after_unlock
                    crossed = {r for r, _ in c.path.cleared}
                    full.cleared.update((r, x) for r, x in full.lights if r in crossed)
                    c.path = full
                    c.idx = closest(full.xy, c.p)[0]
                    c.advance()
                    c.mission, c.goal = ("signal", label), "接续确认信号" + label
                    c.lastmove = c.hold = now
                    self.next_retry = now
                elif label in sig.remaining[1:]:
                    if c.path.s[c.idx] > c.path.turn[2] + 3.:
                        peer = next(v for v in self.patrols if v is not c)
                        c.path.pace_until = (c.path.s[-1], min(35., peer.remaining/5. + 1.))
            if self.dual and c.mission and c.mission[0] == "stage" and not sig.remaining:
                self.idle(c, now, "记录点已确认，交接扫描任务")
            if c.id in self.back_in:
                self.handle_reverse_entry(c, sig, now)
                continue
            if self.dual and c.mission and c.mission[0] == "brake":
                label = c.mission[1]
                if abs(c.v) < 0.12:
                    back = short_reverse(self.m, c, sig.known[label]) if label in sig.remaining[:1] else None
                    if back:
                        self.plan(c, ("signal", label), back, "同车道短倒补读" + label, now, True)
                    else:
                        self.idle(c, now, "停车后重算目标入口")
                        self.next_retry = now
                continue
            if self.dual and c.mission and c.mission[0] in ("escape", "stage"):
                if c.mission == ("stage", sig.remaining[0] if sig.remaining else None):
                    # 保留行驶轨迹直到目标规划接手，防止行驶中清空轨迹。
                    self.next_retry = now
                if c.remaining < 0.85 and abs(c.v) < 0.15:
                    self.idle(c, now, "已撤出支路" if c.mission[0] == "escape" else "重新核实下一入口")
                    self.next_retry = now
                else:
                    self.stalled(c, now)
                continue
            if c.mission and c.mission[0] == "settle":
                if abs(c.v) < 0.12:
                    self.idle(c, now, "已确认" + c.mission[1])
                    self.next_retry = now
                continue
            if c.mission and c.mission[0] in ("entry", "probe", "leave"):
                self.handle_access(c, sig, now)
                continue
            if c.mission and c.mission[0] == "patrol":
                if sig.remaining and c.mission[1] in ("pullout", "clear_wait"):
                    if abs(c.v) < .12 and (c.remaining < .7 or not c.path):
                        self.idle(c, now, "已避开路口，复核记录点")
                        self.next_retry = now
                    else:
                        self.stalled(c, now)
                    continue
                if sig.remaining and c.mission[1] == "O":
                    if c.remaining < 0.8 and abs(c.v) < 0.16:
                        if sig.check_car and (self.dual or "C" not in sig.known):
                            self.idle(c, now, "已通过O，可继续补盲")
                        else:
                            c.path_to(None, "O已确认，等待扫描" if sig.check_car else "等待O平台事件")
                    else:
                        self.stalled(c, now)
                continue
            if c.mission and c.mission[0] == "signal":
                label = c.mission[1]
                if label not in sig.remaining:
                    if c.path and getattr(c.path, "first_pass", False):
                        c.path.pace_until = None
                    if c.rev and c.id in self.dock_paths and c.path:
                        self.dock_paths[c.id] = c.path
                    if c.path and abs(c.v) >= 0.12:
                        self.settle(c, label, now)
                    else:
                        self.idle(c, now, "已确认" + label)
                    continue
                if label != sig.remaining[0] and (self.dual or (
                        not c.path and (now - c.hold > 18 or sig.remaining[0] not in sig.known))):
                    self.idle(c, now, "保存后续点位，继续补搜")
                    continue
                q = sig.known[label]
                if getattr(c.path, "rolling_label", None) == label:
                    if now - c.hold > 1.2 and sig.pending is None:
                        # 已过窗口只能重算一次，不能反复把同一枚铭牌当成刚开放。
                        c.mission = ("search", self.front.sections[c.path.roads[-1]])
                        self.next_retry = now
                        continue
                    c.path.pace_until = (float(c.path.s[c.idx]), 1.)
                prior = self.destinations.get(c.id)
                if prior and prior[0] == label and dist(prior[1], q) > 0.5:
                    self.log.say("目标位置有变，重算", c.name, label, pretty(q))
                    self.idle(c, now, "更新记录点")
                    self.next_retry = now
                    self.destinations.pop(c.id, None)
                    continue
                self.destinations[c.id] = (label, q.copy())
                if dist(c.p, q) < 2.6 and abs(c.v) < 0.15 and c.path:
                    c.path_to(None, "信号" + label + " 等待开放")
                    c.hold = now
                elif c.path and c.remaining < 0.85 and abs(c.v) < 0.18:
                    if dist(c.p, q) <= 3.0:
                        c.path_to(None, "信号" + label + " 等待确认")
                        c.hold = now
                    else:
                        retry = missed_key(self.m, c, c.path, q)
                        if retry:
                            self.plan(
                                c,
                                ("signal", label),
                                retry[0],
                                "信号" + label + " 原车道补读",
                                now,
                                retry[1],
                            )
                            continue
                        self.log.say("信号点距离仍偏大", label, pretty(c.p), round(dist(c.p, q), 2))
                        self.idle(c, now, pause=2.0)
                        self.next_retry = 0.0
                elif not c.path and label == sig.remaining[0] and now - max(c.hold, c.lastmove) > 4.0:
                    if sig.pending is not None and now - sig.pending < 5:
                        c.goal = "信号" + label + " 等待有效回执"
                        continue
                    self.log.say("等待铭牌超时", c.name, label, pretty(c.p), round(dist(c.p, q), 2))
                    self.signal_retry[c.id, label] = now + 8
                    self.idle(c, now, pause=0.3)
                    self.next_retry = 0.0
            elif (
                c.mission
                and c.mission[0] == "search"
                and c.path
                and c.remaining < 0.95
                and abs(c.v) < 0.25
            ):
                self.front.finish(c.mission[1], now)
                self.idle(c, now)
            self.stalled(c, now)
        if not sig.remaining:
            # 支路撤出只占用执行车辆，另一辆可并行驶向 F 或 O。
            if self.side_jobs and not self.dual:
                return
            self.patrol_jobs(sig, now)
            if self.dual and sig.check_car and any(v.mission and v.mission[1] in ("F","gate","approach") for v in self.patrols):
                roads, paths = self.parking_constraints()
                for v in self.patrols:
                    if not v.mission or v.mission in (("patrol", "pullout"), ("patrol", "clear_wait")):
                        self.clear_parking(v, now, roads, paths)
            return
        for c in self.cars:
            if c.mission or c.cargo or c.id not in self.dock_paths or abs(c.v) > 0.18:
                continue
            route = exit_access(self.m, c, self.access, self.dock_paths[c.id])
            if route:
                self.plan(c, ("leave", "B"), route, "从护栏支路退出后继续搜索", now)
        # 锁定点仅共享位置，下一帧按平台回执推进。
        if self.dual:
            self.protect_turn(sig, now)
            self.continue_axis(sig, now)
            self.recover_idle(sig, now)
            self.handoff(sig, now)
        stamp = (sig.confirmed, tuple((k, pretty(q)) for k, q in sig.known.items()))
        if now >= self.next_retry or self.stamp != stamp:
            self.target_jobs(sig, now)
            self.next_retry = now + 1.0
            self.stamp = stamp
        if self.dual:
            self.stage_next(sig, now)
            self.upper_access(sig,now)
            self.lower_access(sig,now)
        self.probe_missing(sig, now)
        self.assign_search(sig, now)
        self.parallel_checkpoint(sig, now)
        if self.dual:
            # 暂无独立任务时也要让开路口和运输通道，保留下一帧的接单资格。
            for v in self.patrols:
                if (v.mission or v.path or v.stale or abs(v.v) >= .12
                        or v.id in self.side_jobs or v.id in self.back_in
                        or now < getattr(v, "next_pullout", 0.)):
                    continue
                v.next_pullout = now + 1.
                if v.id == sig.check_car:
                    self.clear_parking(v, now, *self.parking_constraints())
                elif now - self.idle_since.get(v.id, now) >= 1.:
                    roads, paths = self.parking_constraints()
                    move = parking_pullout(self.m, v, self.traffic, roads, self.traffic_memory,
                                           sig.marker, paths)
                    if move:
                        path, reverse = move
                        # 必须保留已知点的短入口。禁止为了清路越过未开放的点。
                        if any(k in sig.known and closest(path.xy, sig.known[k])[1] < 3.
                               for k in sig.remaining):
                            continue
                        self.plan(v, ("patrol", "pullout"), path, "先让开通道，途中复核信号", now, reverse)

    def assign_search(self, sig, now):
        jobs = {c.mission[1] for c in self.cars if c.mission and c.mission[0] == "search"}
        missing = [k for k in sig.remaining if k not in sig.known]
        if not missing:
            if self.dual:
                # 已有搜索路线继续驶至合法出口，随时可以被已开放任务接管。
                return
            for c in self.patrols:
                if c.mission and c.mission[0] == "search":
                    self.idle(c, now, "所有点位已定位")
            return
        if self.dual:
            self.front.reserve(self.cars, self.side_jobs)
        shared = set()
        for car in self.cars:
            if car.path:
                shared.update(self.front.planned_sections(car.path.roads))
        free = [c for c in self.patrols if c.mission is None and not c.stale and now >= c.next_plan]
        # 队友进入长支路，当前车在首轮搜索结束前就检查有无合适的补搜出口。
        long_entry = self.dual and any(v.mission == ("entry", sig.remaining[0]) and v.path
                                      and v.remaining > 240 and not v.stale for v in self.patrols)
        if long_entry:
            for c in self.patrols:
                if (c.mission and c.mission[0] == "search" and getattr(c.path, "first_pass", False)
                        and not c.stale and not c.rev and now >= c.next_plan and c.remaining < 15
                        and not getattr(c.path, "pace_until", None)
                        and any(k in sig.known and dist(c.p, sig.known[k]) < 35
                                for k in sig.remaining[1:])):
                    free.append(c)
        if not free:
            return
        # 枚举两辆信号车的组合并消除重复，减少相向搜索。
        tables = []
        for c in free:
            skip = {k for (car, k), expiry in self.unsuitable.items() if car == c.id and expiry > now}
            candidates = self.front.candidates(c, jobs | skip, shared, now)
            if self.dual:
                pending = [sig.known[k] for k in sig.remaining if k in sig.known]
                # 尚有近端任务时，不能为了补搜把车送入回不来的单行路。
                # 若已锁定下一个点，先验证新终点能以短路线接回它。
                nearby = next((q for q in pending if dist(c.p, q) < 45), None)
                if nearby is not None:
                    usable = []
                    for item in candidates[:5]:
                        leg = item[2]
                        r, lane, j, _ = leg[-1]
                        xy, u = self.m.data[r][lane]
                        after = projected(c, xy[j], u[j])
                        after.path, after.rev, after.banned = None, False, c.banned.copy()
                        route = self.m.search(after, nearby, 3.6, ban=self.front.outer | set(c.banned))
                        if route and leg[0] + route[0] < 180:
                            usable.append(item)
                        elif (long_entry and len(sig.remaining) == 3
                              and nearby is not sig.known.get(sig.remaining[0]) and dist(after.p, nearby) < 125):
                            # 搜索本身仍禁入外围。回到已知点的通行路线按实长核验，
                            # 不把分区、历史覆盖等代价当成米数。
                            back = self.signal_route(after, nearby)
                            if (back and back[1] and not back[2] and back[1].s[-1] < 165
                                    and not self.front.planned_sections(back[1].roads[1:])
                                    & self.front.reserved_by_peer(c)):
                                usable.append(item)
                    candidates = usable
            tables.append(candidates[:5] + [(1e6 if self.dual else 2000.0, None, None)])
        best_cost = float("inf")
        chosen = ()
        for row in product(*tables):
            ids = [a[1] for a in row if a[1]]
            if len(ids) != len(set(ids)):
                continue
            value = sum(a[0] for a in row)
            if len(row) == 2 and all(item[2] for item in row):
                first, second = (self.front.planned_sections(item[2][1]) for item in row)
                if self.dual and first & second:
                    continue
                value += (320 if self.dual else 90) * len(first & second)
            if value < best_cost:
                best_cost = value
                chosen = row
        for c, (_, k, res) in zip(free, chosen):
            if not res:
                if not c.mission:
                    c.goal = "暂无未预约的可达搜索路段，复核入口"
                c.next_plan = now + 2.0
                continue
            p = make_path(self.m, c, res)
            if self.dual:
                p = open_corner(self.m, c, p) or p
            hits = self.m.boundaries.profile(p, c)
            if hits:
                # 规划失败不算覆盖。排除引起压线的转弯连接道并重算同一目标。
                rid = hits[0][1][0]
                seq = res[1]
                pos = seq.index(rid) if rid in seq else 1
                skip = next((j for j in reversed(seq[1 : pos + 1]) if self.m.angles[j] > 40), rid)
                if skip in seq[1:-1]:
                    c.banned[skip] = now + 65.0
                c.next_plan = now + 0.5
                self.unsuitable[c.id, k] = now + 30.0
                self.log.say("拒绝压线路径", c.name, k, hits[0], "绕开", skip)
                avoid = set(c.banned)
                if self.dual:
                    avoid.update(self.front.outer | c.foreign)
                    for section in self.front.reserved_by_peer(c):
                        avoid.update(section.split("/"))
                    avoid.difference_update(r for r, *_ in self.m.nearest(c.p, c.u, 2.5, n=2)
                                            if r not in c.banned)
                alternate = self.m.search(c, p.xy[-1], 4.0, ban=avoid)
                if not alternate:
                    continue
                if self.dual and (alternate[0] > max(180, 1.6 * res[0])
                        or self.front.planned_sections(alternate[1][1:]) & self.front.occupied_sections(c, 2)):
                    continue
                p = make_path(self.m, c, alternate)
                if self.m.boundaries.profile(p, c):
                    continue
            if not clear(self.m, c, p):
                self.unsuitable[c.id, k] = now + 12
                c.next_plan = now + 0.3
                continue
            if self.dual:
                self.front.reserve(self.cars, self.side_jobs)
                if self.front.planned_sections(p.roads[1:]) & self.front.reserved_by_peer(c):
                    continue
            if c.mission and c.mission[0] == "search":
                if p.u[0] @ c.u < .98 or dist(p.xy[0], c.p) > 1.0:
                    continue
                self.front.finish(c.mission[1], now)
            self.plan(c, ("search", k), p, "覆盖未知路段 " + k, now)
