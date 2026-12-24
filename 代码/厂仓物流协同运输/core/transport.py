"""运输车提前就位，串行持有环岛授权，分配不同的精确泊位并交付。"""

from itertools import permutations, product

from metacar_multiagent import ScenarioCommandError

from core.world import CFG, dist, left, pretty
from planning.cargo import Bay, axis, clear, passage, stop
from planning.haul_routes import Routes, estimate
from planning.patrol import vacate_lane
from planning.topology import Path, closest
from planning.truck_turn import rejoin, safe_arc


class Transport:
    def __init__(self, task, team):
        self.team = team
        team.haul = True
        self.exit_wait = {}
        self.m = team.m
        self.log = team.log
        self.routes = Routes(self.m)
        self.trucks = [c for c in team.cars if c.cargo]
        self.allowed = set(task.allowed_actions)
        self.intersection = next(
            (o.object_id for o in task.shared_task_objects if o.object_type == "intersection"), None
        )
        self.arms = {}
        self.bays = {}
        self.bay_specs = {}
        self.jobs = {}
        self.ready = {}
        self.shared_south = False
        self.priority = None
        self.delivery_routes = {}
        self.since = {}
        self.timestamps = {c.id: {} for c in self.trucks}
        self.retry = {}
        self.backups = {}
        self.recoveries = {}
        self.recovered = {}
        self.lease = None
        self.owner = ""
        self.state = {}
        self.log.transport = self.state
        self.log.haul_decisions = []
        self.refresh(task)

    def refresh(self, ts, now=0.0):
        for o in ts.shared_task_objects:
            if o.object_type == "intersection":
                self.intersection = o.object_id
            if o.object_type != "berth" or o.position is None or o.orientation is None:
                continue
            if o.information_level_index < 3 and str(o.information_level).lower() != "lv3":
                continue
            spec = (
                o.position.x,
                o.position.y,
                o.orientation.z,
                o.orientation_unit,
                o.length_m,
                o.width_m,
                frozenset(self.m.closed),
                frozenset(self.m.checkpoint_roads),
            )
            if spec == self.bay_specs.get(o.object_id):
                continue
            self.bay_specs[o.object_id] = spec
            b = Bay.from_object(self.m, o)
            self.bays.pop(o.object_id, None)
            self.routes.post.clear()
            for truck in self.trucks:
                job = self.jobs.get(truck.id)
                if not job or job.id != o.object_id or truck.delivered:
                    continue
                self.backups.pop(truck.id, None)
                self.delivery_routes.pop(truck.id, None)
                self.team.haul_paths.pop(truck.id, None)
                if b:
                    self.jobs[truck.id] = b
                else:
                    self.jobs.pop(truck.id, None)
                if truck.passed:
                    self.plan(truck, "depart", None, "泊位更新，重新规划", now)
                    self.retry.pop(("drive", truck.id), None)
            if not b:
                self.log.say("未找到安全泊位入口，等待更新", o.object_id)
            if b:
                self.bays[b.id] = b
                self.log.say("精确泊位", b.id, pretty(b.q), "入口道路", b.approach)
        self.owner = getattr(ts, "intersection_owner", None)
        # 公开精确泊位后才预留后续路线。F 和 O 选停点时可看到运输车的必经通道。
        if self.team.dual and self.bays:
            for truck in self.trucks:
                if truck.id not in self.arms or truck.passed:
                    continue
                arm = self.arms[truck.id]
                job = self.jobs.get(truck.id)
                if job and truck.id in self.team.haul_paths:
                    continue
                self.team.haul_paths[truck.id] = tuple(
                    leg.path for bay in ((job,) if job else self.bays.values())
                    if (leg := self.routes.downstream(truck, arm, bay))
                )

    def assign_arm(self, truck, arm):
        self.arms[truck.id] = arm
        if self.team.dual:
            self.team.haul_exits[truck.id] = self.routes.exit_roads(arm)
            self.team.haul_paths.pop(truck.id, None)
            self.exit_wait.pop(truck.id, None)

    @property
    def complete(self):
        return (
            len(self.trucks) in (1, 2)
            and all(c.passed and c.delivered for c in self.trucks)
            and len({b.id for b in self.jobs.values()}) == len(self.trucks)
        )

    def status(self, c):
        a = self.arms.get(c.id)
        b = self.jobs.get(c.id)
        return {
            "vehicle_id": c.id,
            "stage": c.mission[1] if c.mission and c.mission[0] == "haul" else c.goal,
            "arm": a.arm if a else None,
            "exit": a.opposite_arm if a else None,
            "owner": self.owner,
            "entry_granted": "grant" in self.timestamps[c.id],
            "authorized_now": c.ring_granted,
            "times_s": dict(self.timestamps[c.id]),
            "released": c.passed,
            "berth": b.id if b else None,
            "delivered": c.delivered,
            "error_m_m_deg": [round(x, 4) for x in b.error(c)] if b else None,
            "inside": b.fits(c) if b else False,
        }

    def plan(self, c, state, p, why, now, rev=False):
        self.timestamps[c.id][state] = round(float(now), 3)
        self.team.plan(c, ("haul", state), p, why, now, rev)
        self.since.pop(c.id, None)
        if state == "drive" and p:
            if p.roads:
                self.delivery_routes[c.id] = tuple(p.roads)
            if self.team.dual:
                self.team.haul_paths[c.id] = (p,)
        if self.team.dual and state in ("done", "prepare"):
            self.team.haul_exits.pop(c.id, None)
            self.team.haul_paths.pop(c.id, None)

    def still(self, c, now, dwell):
        if abs(c.v) > 0.09:
            self.since.pop(c.id, None)
            return False
        return now - self.since.setdefault(c.id, now) >= dwell

    def south_route(self, choice):
        # 地图的屏幕下方对应 S。只能由 SDK 给出的对侧入口申请，不能在环内换出口。
        _, arm, leg = choice
        if arm.arm != "N" or arm.opposite_arm != "S":
            return False
        blocked = self.m.closed | self.m.checkpoint_roads | self.m.prohibit
        if blocked.intersection(self.routes.exit_roads(arm)) or leg.path.s[-1] < 16:
            return False
        # 后车排队点必须在停止线上游的直道，且整车已经驶离上一个路口。
        p = leg.path
        j = int(p.s.searchsorted(p.s[-1] - 16.))
        return (max(p.k[j:]) < .035 and not any(x > p.s[-1]-18 for _, x in p.lights))

    def queue_at_entry(self):
        """按实际到线顺序排队，避免先到车辆反被后车挡住。"""
        for c in self.trucks:
            c.queue_gap = 0.
        if not self.shared_south:
            return
        pending = [c for c in self.trucks if not c.passed and c.id in self.arms]
        if len(pending) != 2 or len({self.arms[c.id].arm for c in pending}) != 1:
            return
        if any(not c.mission or c.mission[1] not in ("stage", "wait", "grant", "cross")
               for c in pending):
            return
        leader, follower = sorted(pending, key=lambda c: (c.mission[1] == "stage", c.remaining, c.id))
        if follower.mission != ("haul", "stage") or not follower.path:
            return
        if leader.mission == ("haul", "cross") and leader.path:
            if leader.path.s[leader.idx] >= leader.dim[0] + 5.:
                return
        # 在跟车刹车距离之外设置单独的排队目标，前车起步后才允许后车补位。
        follower.queue_gap = max(12., (leader.dim[0] + follower.dim[0]) / 2 + 6.)

    def joint_stage(self, sig, now):
        """优先串行从北口入环、南口出环，不可达时沿用双入口比较。"""
        if (
            len(self.trucks) != 2
            or self.arms
            or self.lease
            or self.ready
            or any(c.passed for c in self.trucks)
        ):
            return
        if now < self.retry.get("joint", 0.0):
            return
        self.retry["joint"] = now + 2.0
        delay = 0.0 if sig.scanned else 40.0 + 30.0 * len(sig.remaining)
        reserved = [
            v.p for v in self.team.patrols if v.mission and v.mission[0] == "signal" and not v.path
        ]
        groups = [
            self.routes.approaches(t, list(self.bays.values()), set(), delay, reserved)
            for t in self.trucks
        ]
        south = [next((choice for choice in group if self.south_route(choice)), None)
                 for group in groups] if self.team.dual else []
        if south and all(south):
            self.shared_south = True
            for truck, (_, arm, leg) in zip(self.trucks, south):
                self.assign_arm(truck, arm)
                self.plan(truck, "stage", leg.path, "北口排队，授权后从南口驶出", now)
            self.queue_at_entry()
            self.log.say("双车串行北进南出", self.routes.exit_roads(south[0][1]),
                         [(t.name, round(t.remaining, 1), t.queue_gap) for t in self.trucks])
            return
        self.shared_south = False
        # 只在已经通过运输路线校验的候选中扩大覆盖，避免为搜索误掉交付时间。
        front = self.team.front
        assigned = set()
        for patrol in self.team.patrols:
            if patrol.path:
                assigned.update(front.planned_sections(patrol.path.roads))
        need_search = any(label not in sig.known for label in sig.remaining)
        blind = {k for k, mask in front.mask.items() if max(front.minimum[mask]) > 26} - assigned
        ranked = []
        for x in groups[0]:
            for y in groups[1]:
                if x[1].arm == y[1].arm:
                    continue
                p, q = x[2], y[2]
                overlap = sum(self.m.length[r] for r in set(p.path.roads).intersection(q.path.roads))
                cost = (
                    max(x[0], y[0])
                    + 0.30 * (x[0] + y[0])
                    + 0.42 * max(p.seconds, q.seconds)
                    + 4.0 * (p.turns + q.turns)
                    + 0.12 * overlap
                )
                if need_search:
                    coverage = front.planned_sections(p.path.roads + q.path.roads) & blind
                    cost -= min(12.0, 2.0 * len(coverage))
                # 先按双向路段去重。若入口改变会导致整段长绕行，则保留短路线并错峰。
                a, b = (front.planned_sections(leg.path.roads) for leg in (p, q))
                common = len(a & b) + len(a & assigned) + len(b & assigned)
                ranked.append((p.path.s[-1] + q.path.s[-1], common, cost, x, y))
        if not ranked:
            return
        bound = 1.30 * min(r[0] for r in ranked)
        ranked.sort(key=lambda r: (r[0] > bound, r[1], r[2]))
        self.log.say(
            "环岛联合比较",
            [t.name for t in self.trucks],
            [(x[1].arm, y[1].arm, shared, round(float(cost), 1)) for _, shared, cost, x, y in ranked],
        )
        for truck, (_, arm, leg) in zip(self.trucks, ranked[0][-2:]):
            self.assign_arm(truck, arm)
            self.log.say("候场预计", truck.name, arm.arm, leg.info())
            self.plan(truck, "stage", leg.path, f"前往环岛{arm.arm}口候场", now)

    def stage(self, c, sig, now):
        if now < self.retry.get(c.id, 0.0):
            return
        taken = {
            arm.arm
            for vid, arm in self.arms.items()
            if vid != c.id and not next(t.passed for t in self.trucks if t.id == vid)
        }
        # 还未开放的记录点和 F 扫描与候场并行，仅把估计等待时间用于选路。
        delay = 0.0 if sig.scanned else 40.0 + 30.0 * len(sig.remaining) + 23.0 * bool(taken)
        reserved = [
            v.p
            for v in self.team.cars
            if not v.cargo
            and abs(v.v) < 0.2
            and v.mission
            and v.mission[0] in ("signal", "probe", "patrol")
        ]
        if "C" in sig.known and not sig.scanned:
            reserved.append(sig.known["C"])
        choices = self.routes.approaches(c, list(self.bays.values()),
                                         set() if self.shared_south else taken, delay, reserved)
        if self.shared_south:
            south = [r for r in choices if self.south_route(r)]
            choices = south or [r for r in choices if r[1].arm not in taken]
        self.retry[c.id] = now + 2.0
        if not choices:
            self.log.say("未找到净空合格的候场路径", c.name, pretty(c.p), "保留待命并重查")
            return
        _, arm, route = choices[0]
        self.assign_arm(c, arm)
        self.log.say(
            "环岛入口比较",
            c.name,
            "时间评分",
            [(a.arm, round(t, 1), round(leg.seconds, 1), leg.turns) for t, a, leg in choices],
        )
        self.plan(c, "stage", route.path, f"前往环岛{arm.arm}口候场", now)

    @staticmethod
    def junction_risk(legs, departures, forecasts):
        # 进口编号不同也可能共用同一个转弯口。按照实际等灯后的通过时刻比较。
        if len(legs) != 2:
            return 0.
        crossings = []
        for leg, departure, forecast in zip(legs, departures, forecasts):
            points = []
            waited = 0.
            for (rid, travel, speed), light in zip(leg.arrivals, forecast.waits):
                waited += light["wait_s"]
                line = next(s for r, s in leg.path.lights if r == rid)
                points.append((leg.path.at(line + 9.), departure + travel + waited + 9./max(2., speed)))
            crossings.append(points)
        return max((max(0., 7. - abs(t - u)) * 3.
                    for q, t in crossings[0] for z, u in crossings[1] if dist(q, z) < 16.), default=0.)

    def pair(self, now):
        if (
            len(self.bays) < len(self.trucks)
            or self.jobs
            or not self.arms
            or now < self.retry.get("pair", 0.0)
        ):
            return
        self.retry["pair"] = now + 2.0
        active = [c for c in self.trucks if c.id in self.arms]
        if not active or (len(active) != len(self.trucks) and not self.ready):
            return
        eta = [0.0 if c.id in self.ready else max(0.0, c.remaining) / 7.0 for c in active]
        orders = [i for i, c in enumerate(active) if c.id in self.ready]
        if not orders:
            orders = [min(range(len(active)), key=lambda i: eta[i])]
        crossing = [self.routes.duration(c, self.arms[c.id]) for c in active]
        if any(dt is None for dt in crossing):
            return
        proposals = []
        for group in permutations(self.bays.values(), len(active)):
            options = [self.routes.options(c, self.arms[c.id], b) for c, b in zip(active, group)]
            if not all(options):
                continue
            for first in orders:
                # 两车可同时到线。第二车只等前车完全出环并释放，出环后的两段行程重叠计算。
                departures = [
                    now + max(dt, 0.0 if i == first else eta[first] + crossing[first]) + crossing[i]
                    for i, dt in enumerate(eta)
                ]
                for legs in product(*options):
                    forecasts = [
                        self.routes.clock.arrival(leg, start, now)
                        for leg, start in zip(legs, departures)
                    ]
                    end = [dt + pred.duration for dt, pred in zip(departures, forecasts)]
                    overlap = (
                        0.0
                        if len(legs) < 2
                        else sum(
                            self.m.length[r] for r in set(legs[0].path.roads) & set(legs[1].path.roads)
                        )
                    )
                    # 主目标是最后一车交付。临界绿灯、额外急弯、已有追尾记录的队列及共用路段另计。
                    cost = [
                        finish - now + pred.risk + leg.risk
                        for finish, pred, leg in zip(end, forecasts, legs)
                    ]
                    traffic = [self.routes.traffic_cost(c, leg.path, start, now, prediction)
                               for c, leg, start, prediction in zip(active, legs, departures, forecasts)]
                    conflict = self.junction_risk(legs, departures, forecasts) if self.team.dual else 0.
                    # 把风险单独计入总排名，防止较快的那辆车的冲突被最慢车的时间掩盖。
                    rank = (max(cost) + .08 * sum(cost) + 1.3 * sum(l.turns for l in legs)
                            + .06 * overlap + sum(traffic) + conflict)
                    blocked = {v.name: key for v, leg in zip(active, legs)
                               if (key := self.routes.exit_blocker(v, self.arms[v.id], leg.path))}
                    common = set()
                    if len(legs) == 2 and self.team.dual:
                        sections = self.team.front.planned_sections
                        common = sections(legs[0].path.roads) & sections(legs[1].path.roads)
                    proposal = {
                        "first": active[first].name,
                        "blocked_exits": blocked,
                        "shared_sections": sorted(common),
                        "rank": round(float(rank), 3),
                        "traffic_cost_s": [round(float(t), 2) for t in traffic],
                        "junction_cost_s": round(float(conflict), 2),
                        "finish_s": round(float(max(end)), 2),
                        "legs": [
                            {
                                "car": c.name,
                                "arm": self.arms[c.id].arm,
                                "bay": b.id,
                                "exit_s": round(float(start), 2),
                                "finish_s": round(float(finish), 2),
                                "turns": leg.turns,
                                "roads": list(leg.path.roads),
                                "forecast": forecast.info(),
                            }
                            for c, b, leg, start, finish, forecast in zip(
                                active, group, legs, departures, end, forecasts
                            )
                        ],
                    }
                    proposals.append(
                        (
                            rank,
                            self.ready.get(active[first].id, now),
                            group,
                            legs,
                            active[first].id,
                            proposal,
                        )
                    )
        if not proposals:
            self.log.say("已公开泊位，但对侧出口的可达路线不足，等待重算")
            return
        # 先找出口真正畅通、双向道路不重复的组合。全部受阻仍保留任务，但不申请入环。
        proposals.sort(key=lambda p: (len(p[-1]["blocked_exits"]),
                                       p[-1]["first"] in p[-1]["blocked_exits"],
                                       len(p[-1]["shared_sections"]), p[0], p[1]))
        _, _, group, legs, self.priority, best = proposals[0]
        if best["blocked_exits"]:
            self.log.say("出口车身冲突，暂缓相关车辆", best["blocked_exits"])
        self.log.haul_decisions.append({"t": round(now, 3), "plans": [p[-1] for p in proposals]})
        self.log.say(
            "环岛通行与泊位预计",
            [(p[-1]["first"], [x["bay"] for x in p[-1]["legs"]], p[-1]["finish_s"]) for p in proposals],
        )
        self.log.say("优先申请环岛", best["first"])
        for c, b, t in zip(active, group, legs):
            self.jobs[c.id] = b
            self.delivery_routes[c.id] = tuple(t.path.roads)
            if self.team.dual:
                self.team.haul_paths[c.id] = (t.path,)
            self.log.say(
                "泊位分配",
                c.name,
                self.arms[c.id].arm,
                "→",
                self.arms[c.id].opposite_arm,
                b.id,
                t.info(),
            )

    def assign_rest(self):
        if len(self.jobs) != 1 or len(self.bays) != 2:
            return
        for c in self.trucks:
            if c.id not in self.jobs and c.id in self.arms:
                bay = next(
                    b for b in self.bays.values() if b.id not in {v.id for v in self.jobs.values()}
                )
                leg = self.routes.downstream(c, self.arms[c.id], bay)
                if leg:
                    self.jobs[c.id] = bay
                    if self.team.dual:
                        self.delivery_routes[c.id] = tuple(leg.path.roads)
                        self.team.haul_paths[c.id] = (leg.path,)
                    self.log.say("泊位分配", c.name, bay.id)

    def call(self, api, c, act, oid, d, now):
        if not c.cargo or not oid or act not in self.allowed or now < self.retry.get((c.id, act), 0.0):
            return False
        self.retry[c.id, act] = now + 1.5
        try:
            ack = api.interact(c.id, oid, act)
            ok = bool(ack.granted)
            msg = ack.message
        except ScenarioCommandError as exc:
            ok = False
            msg = str(exc)
        arm = self.arms[c.id]
        rec = {
            "t": round(now, 3),
            "action": act,
            "car": c.name,
            "object_id": oid,
            "distance": round(float(d), 3),
            "target": oid if act == "deliver" else arm.arm + "→" + arm.opposite_arm,
            "message": msg,
            "granted": ok,
            "owner_before": self.owner,
            "xy": pretty(c.p),
        }
        if act == "deliver":
            rec["error_m_m_deg"] = [round(v, 4) for v in self.jobs[c.id].error(c)]
        self.log.actions.append(rec)
        self.log.say("运输交互", rec)
        return ok

    def at_line(self, c, a):
        u = axis(self.m, a)
        delta = stop(a) - c.p
        forward = delta @ u
        front = abs(c.u @ u) * c.dim[0] / 2 + abs(c.u @ left(u)) * c.dim[1] / 2
        return bool(
            c.u @ u > 0.985
            and abs(delta @ left(u)) < 0.58
            and 0.25 < forward - front < 1.85
            and forward < self.m.length[a.inbound_road_id] - 0.25
        )

    def exited(self, c, a):
        lane = self.m.lanes[a.exit_road_id][0]
        u = axis(self.m, a)
        x = (c.p - lane[0]) @ u
        back = c.dim[0] / 2 * abs(c.u @ u) + c.dim[1] / 2 * abs(c.u @ left(u))
        return bool(
            c.u @ u > 0.98
            and abs((c.p - lane[0]) @ left(u)) < 0.65
            and back + 0.4 < x < self.m.length[a.exit_road_id]
            and (c.p - self.m.center) @ u - back > 6.0
        )

    def wait_for_exit(self, c, arm, leg, arc, now):
        """申请通行前复核下游。入口外等待能让另一车先过，不占用环岛授权。"""
        if not self.team.dual:
            return False
        reserved = self.team.haul_paths.get(c.id)
        path = reserved[0] if reserved else leg.path
        blocker = self.routes.exit_blocker(c, arm, path)
        # 首车通过期间，第二车的下游可能新增驻车。分岔后有短替代路线时先换路。
        if blocker and now >= self.retry.get(("exit", c.id), 0.):
            self.retry["exit", c.id] = now + 1.
            for option in self.routes.options(c, arm, self.jobs[c.id]):
                if not self.routes.exit_blocker(c, arm, option.path):
                    path = option.path
                    self.team.haul_paths[c.id] = (path,)
                    self.delivery_routes[c.id] = tuple(path.roads)
                    self.log.say("入环前避开占道路线", c.name, blocker, option.info())
                    blocker = None
                    break

        memory = self.routes.memory

        # if not blocker and memory:
        #     delay = self.routes.duration(c, arm)
        #     limit = self.routes.exit_limit(arm, path)
        #
        #     if (any(dist(q,c.p)<7.0)
        #         for _, xy, _ in memory.live.values()
        #         for q in xy[:16]
        #             and memory.route_cost(c,arc)>=22) :
        #             blocker = "环岛来车"
        #
        #     # if memory.route_cost(c, arc) >= 22:
        #     #     blocker = "在途车辆即将穿过环岛"
        #     elif delay and limit and memory.route_cost(c, path, delay=delay, limit=limit):
        #         # 周期预估仅用于错峰，不可用缺少新观测的历史记录永久封住单出口。
        #         prev = self.exit_wait.get(c.id)
        #         if not prev or prev[0] != "周期车流" or now - prev[1] < 8.:
        #             blocker = "周期车流"
        if not blocker:
            self.exit_wait.pop(c.id, None)
            return False
        if self.exit_wait.get(c.id, (None,))[0] != blocker:
            self.log.say("入环前让行", c.name, arm.arm, "出口", arm.opposite_arm, blocker)
            self.exit_wait[c.id] = (blocker, now)
        c.goal = f"入口等候，出口通道占用 {blocker}"
        return True

    def dispatch_lease(self, api, ts, sig, now):
        if self.lease:
            c = next(t for t in self.trucks if t.id == self.lease)
            a = self.arms[c.id]
            c.ring_granted = self.owner == c.id
            if not c.ring_granted:
                c.goal = "等待平台确认本车通行权"
                return
            if c.mission == ("haul", "grant"):
                path = passage(self.m, c, a)
                if clear(self.m, c, path):
                    self.plan(c, "cross", path, f"已授权环岛{a.arm}进{a.opposite_arm}出", now)
                return
            if (
                c.mission == ("haul", "cross")
                and self.exited(c, a)
                and self.call(api, c, "release", self.intersection, dist(c.p, self.m.center), now)
            ):
                c.passed = True
                c.ring_granted = False
                self.lease = None
                self.ready.pop(c.id, None)
                self.plan(c, "depart", None, "已释放，规划泊位路径", now)
                self.depart(c, now)
            return
        if self.owner != "" or not sig.scanned or sig.remaining or str(ts.phase).lower() != "transport":
            return
        for vid in sorted(self.ready, key=lambda k: (k != self.priority, self.ready[k])):
            c = next(t for t in self.trucks if t.id == vid)
            a = self.arms[vid]
            if (vid not in self.jobs or c.stale or getattr(c, "queue_gap", 0.)
                    or not self.at_line(c, a) or abs(c.v) > 0.09):
                continue
            if now < self.retry.get((vid, "request_entry"), 0.0):
                continue
            arc = passage(self.m, c, a)
            if not clear(self.m, c, arc):
                continue
            leg = self.routes.downstream(c, a, self.jobs[vid])
            if not leg or self.wait_for_exit(c, a, leg, arc, now):
                continue
            if self.call(api, c, "request_entry", self.intersection, dist(c.p, stop(a)), now):
                self.lease = c.id
                self.plan(c, "grant", None, "入口已获准，等待归属确认", now)
            return

    def depart(self, c, now):
        if c.id not in self.jobs or now < self.retry.get(("drive", c.id), 0.0):
            return
        b = self.jobs[c.id]
        target = b.target(self.m)
        # 临时占道与平台封路分开。若唯一出口有慢车，保持可制动的跟随路线，
        # 不因对向或正在驶离的车辆把出口整条删掉。封路和车身检查始终生效。
        candidates = self.routes.alternatives(c, b.approach, target, b,
                                             skip=() if self.team.dual else c.banned)
        candidates = self.routes.avoid_busy(c, b, candidates, c.banned)
        peer = set()
        if self.team.dual:
            for truck in self.trucks:
                if truck is not c and not truck.delivered:
                    peer.update(self.delivery_routes.get(truck.id, ()))
        peer_sections = self.team.front.planned_sections(peer) if self.team.dual else set()
        ranked = []
        for leg in candidates:
            if self.routes.exit_blocker(c, self.arms[c.id], leg.path):
                continue
            f = self.routes.clock.arrival(leg, now, now)
            risk = self.routes.traffic_cost(c, leg.path, now, now, f)
            overlap = sum(self.m.length[r] for r in peer.intersection(leg.path.roads))
            cost = f.duration + f.risk + leg.risk + 1.3 * leg.turns + risk + .10 * overlap
            common = peer_sections & self.team.front.planned_sections(leg.path.roads) if peer_sections else ()
            ranked.append(((risk >= 22., len(common), cost), leg, f, risk))
        if not ranked:
            self.retry["drive", c.id] = now + .75
            self.log.say("出环后无安全路径", c.name, b.id, pretty(c.p))
            return
        _, route, forecast, risk = min(ranked, key=lambda row: row[0])
        self.log.say("出环复核", c.name, b.id, len(candidates), "条", forecast.info(),
                     "动态冲突代价秒", round(risk, 2))
        self.plan(c, "drive", route.path, f"驶向{b.id}并对线", now)

    def dock(self, api, c, now):
        b = self.jobs[c.id]
        if not c.passed or not self.still(c, now, CFG["park_dwell_s"]):
            return
        if b.fits(c):
            if self.call(api, c, "deliver", b.id, dist(c.p, b.q), now):
                c.delivered = True
                self.plan(c, "done", None, b.id + "已交付", now)
            return
        if self.backups.get(c.id, 0) >= 2 or now < self.retry.get(("align", c.id), 0.0):
            return
        self.retry["align", c.id] = now + 4.0
        x, y, yaw = b.error(c)
        self.log.say("泊位复核", c.name, b.id, "纵横误差及航向", [round(v, 3) for v in (x, y, yaw)])
        if abs(yaw) > 12 or abs(y) > 1.4 or abs(x) > 3:
            return
        # 先退至已检验的停车通道，再以低速重新校正横误差与航向。
        back = b.retreat(self.m, c)
        if back is None:
            return
        self.backups[c.id] = self.backups.get(c.id, 0) + 1
        self.plan(c, "adjust", back, "泊位复位", now, True)

    def worthwhile(self, c, route, now):
        if not getattr(c, "dual", False):
            return True
        p = c.path
        # 只对尚未驶过的路段估时，保留前方限速、窄口和红灯代价。
        if c.idx >= len(p.s) - 1:
            return False
        # 已通过的道路不能触发弯中重规划。相同出口的短后缀不算绕行。
        seq = p.roads
        new = route.path.roads
        if not new or list(new) == list(seq[-len(new):]):
            return False
        if (max(p.k[max(0,c.idx-14):c.idx+42]) > 0.032
                or abs(c.offset) > 0.45 or c.u @ route.path.u[0] < 0.98):
            return False
        s = p.s[c.idx]
        tail = Path(p.xy[c.idx:], ())
        tail.lights = [(rid, x - s) for rid, x in p.lights if x > s]
        tail.slow = [(x - s, h) for x, h in p.slow if x + h > s]
        direct = estimate(self.m, self.routes.speed, tail).seconds
        wait = min(25.0, 5.0 + max(0.0, now - getattr(c, "blocked_since", now)))
        current_risk = self.routes.traffic_cost(c, p, now, now, index=c.idx)
        other_risk = self.routes.traffic_cost(c, route.path, now, now)
        if other_risk > 0 and other_risk >= current_risk:
            return False
        wait += min(30., current_risk - other_risk)
        budget = CFG["task_seconds"] - now - (5 if c.passed else 30)
        if route.seconds > min(direct + wait, budget) or route.path.s[-1] > c.remaining * 1.30:
            self.log.say("保留原路线并让行", c.name, "剩余/绕行米", round(c.remaining),
                         round(route.path.s[-1]), "预计秒", round(direct), round(route.seconds))
            return False
        return True

    def retreat_from_edge(self, c, now):
        # 车辆停稳且感知新鲜时，预先验证后退与二次切入。每处最多两次。
        p = c.path
        if (not getattr(c, "dual", False) or not c.passed or c.mission != ("haul", "drive")
                or c.rev or c.stale or abs(c.v)>0.1 or c.sensor_age > 0.35 or c.pose_age > 0.25
                or c.remaining < 12 or now < self.retry.get(("retreat", c.id), 0)):
            return False
        self.retry["retreat", c.id] = now + 1
        key = (c.id, min(p.roads, key=lambda r: closest(self.m.lanes[r][0], c.p)[1]))
        if self.recovered.get(key, 0) >= 2:
            return False
        back = safe_arc(self.m, c, p, c.idx, self.team.traffic)
        if not back:
            self.log.say("回退暂不可行，持续检查出口与动态净空", c.name, pretty(c.p))
            return False
        self.recovered[key] = self.recovered.get(key, 0) + 1
        self.recoveries[c.id] = (p, c.idx)
        self.plan(c, "recover", back, "低速倒车调整出弯方向", now, True)
        return True

    def finish_recovery(self, c, now):
        original, index = self.recoveries.pop(c.id)
        path = rejoin(self.m, c, original, index, c.p, c.u)
        if path is None or (self.m.closed | self.m.checkpoint_roads).intersection(original.roads):
            self.plan(c, "depart", None, "回退后按实测位置重新选路", now)
            self.retry.pop(("drive", c.id), None)
        else:
            self.plan(c, "drive", path, "重新对准出口车道", now)

    def check_blocked(self, c, now):
        if abs(c.v) > 0.12 or not c.why.startswith(("避让", "实线保护")):
            c.blocked_since = now
        if (c.why.startswith("实线保护") and abs(c.v) < 0.1 and now - c.lastmove > 1
                and self.retreat_from_edge(c, now)):
            return
        # 只在入口前或出环后尝试改道，红灯、授权及车队等待均不触发。
        if getattr(c, "queue_gap", 0.) and c.remaining < c.queue_gap + 10:
            return
        remaining = c.path.xy[c.idx:]
        blocked = {r for r in set(c.path.roads[1:-1]) & set(c.banned)
                   if closest(remaining, self.m.lanes[r][0][len(self.m.lanes[r][0])//2])[1] < 5}
        if blocked and now >= getattr(c, "detour_at", 0):
            c.detour_at = now + 2
            bay = self.jobs.get(c.id) if c.passed else None
            goal = bay.target(self.m) if bay else c.path.xy[-1]
            # 先在拓扑上排除无解和整圈绕行，避免反复计算无法采用的长曲线。
            probe = self.m.search(c, goal, 1.25, goalroad=c.path.roads[-1], ban=c.banned,
                                  turn_weight=.15, penalties=self.routes.costs)
            route = None
            bound = c.remaining * 1.30 if self.team.dual else c.remaining * 1.35 + 25
            if probe and sum(self.m.length[r] for r in probe[1][1:-1]) <= bound:
                route = self.routes.find(c, c.path.roads[-1], goal, bay, skip=c.banned)
            if route and not blocked.intersection(route.path.roads) and self.worthwhile(c, route, now):
                self.plan(c, c.mission[1], route.path, "避开前方占道车辆", now)
                return
        if abs(c.v) > 0.12 or not c.why.startswith(("避让", "实线保护")):
            c.lastmove = now
            return
        if now - c.lastmove < 3.0 or c.remaining < 12:
            return
        c.lastmove = now
        p = c.path
        near = {r[0] for r in self.m.nearest(c.p, c.u, 3)}
        ahead = p.at(p.s[c.idx] + 7.0)
        candidates = self.m.nearest(ahead, c.u, 5, n=2)
        rid = next((r for r, *_ in candidates if r in p.roads and r not in near), None)
        if rid is None or rid == p.roads[-1]:
            return
        c.banned[rid] = now + 22.0
        bay = self.jobs.get(c.id) if c.passed else None
        goal = bay.target(self.m) if bay else p.xy[-1]
        route = self.routes.find(c, p.roads[-1], goal, bay, skip=c.banned)
        if route and rid not in route.path.roads and self.worthwhile(c, route, now):
            self.log.say("运输途中受阻，改道", c.name, c.why, rid)
            self.plan(c, c.mission[1], route.path, c.goal, now)

    def unblock_exit(self, sig, now):
        if self.team.dual and sig.complete:
            # 终点只响应实际逼近的障碍，运输车的静态规划线不能唤醒驻车。
            return
        active = [t for t in self.trucks if t.path and t.mission == ("haul", "drive")]
        for c in self.team.cars:
            if c.cargo or c.scan_parked:
                continue
            if c.mission == ("patrol", "clear") and c.remaining < 0.8 and abs(c.v) < 0.12:
                self.team.idle(c, now, "已让出运输通道")
            if not active or c.path or abs(c.v) > 0.1 or not sig.scanned:
                continue
            if (
                c.mission
                and c.mission != ("patrol", "F")
                and not (c.mission == ("patrol", "O") and sig.check_car)
            ):
                continue
            if now < self.retry.get(("clear", c.id), 0.0):
                continue
            if not any(closest(t.path.xy[t.idx : t.idx + 190], c.p)[1] < 3.15 for t in active):
                continue
            self.retry["clear", c.id] = now + 4.0
            option = vacate_lane(self.m, c, active, sig.marker)
            if option:
                p, rev = option
                self.team.plan(c, ("patrol", "clear"), p, "让出运输车出口", now, rev)

    def advance(self, api, ts, sig, now):
        self.routes.clock.observe(getattr(self.team, "lights", {}), now)
        self.routes.observe_traffic(self.team, now)
        self.refresh(ts, now)
        self.joint_stage(sig, now)
        self.queue_at_entry()
        for c in self.trucks:
            if not c.mission or c.mission[0] != "haul":
                self.plan(c, "prepare", None, "运输车独立选择入口", now)
            state = c.mission[1]
            if (
                c.path
                and (self.m.closed | self.m.checkpoint_roads).intersection(c.path.roads)
                and state in ("stage", "drive")
            ):
                self.plan(c, "depart" if c.passed else "prepare", None, "封路重算", now)
                self.ready.pop(c.id, None)
                state = c.mission[1]
            if c.path and state in ("stage", "drive"):
                if state == "drive" and c.id in self.team.haul_exits:
                    limit = self.routes.exit_limit(self.arms[c.id], c.path)
                    if c.path.s[c.idx] > limit + c.dim[0]:
                        self.team.haul_exits.pop(c.id, None)
                self.check_blocked(c, now)
            if state == "recover":
                # 状态更新可能发生在倒车中途。停车后从实测位姿验证，禁止沿封路继续。
                if (self.m.closed | self.m.checkpoint_roads).intersection(c.path.roads):
                    self.recoveries.pop(c.id, None)
                    self.plan(c, "depart", None, "回退通道封闭，停车重算", now)
                    continue
                if c.remaining < 0.45 and abs(c.v) < 0.1 and not c.stale:
                    self.finish_recovery(c, now)
                continue
            if state == "prepare":
                self.stage(c, sig, now)
            elif state == "stage":
                arm = self.arms[c.id]
                if (not c.queue_gap and self.at_line(c, arm)
                        and self.still(c, now, CFG["entry_dwell_s"])):
                    self.plan(c, "wait", None, f"{arm.arm}口已停稳，等待扫描和授权", now)
                    self.ready[c.id] = now
            elif state == "depart":
                self.depart(c, now)
            elif state == "drive" and c.remaining < 0.85 and abs(c.v) < 0.12:
                self.plan(c, "dock", None, "核验泊位车身和停稳时间", now)
            elif state == "dock":
                self.dock(api, c, now)
            elif state == "adjust" and c.remaining < 0.8 and abs(c.v) < 0.09:
                b = self.jobs[c.id]
                p = b.realign(self.m, c)
                if p:
                    self.plan(c, "drive", p, "重试泊位对线", now)
        if sig.scanned and self.ready and self.owner == "" and str(ts.phase).lower() == "transport":
            self.pair(now)
            self.assign_rest()
        self.dispatch_lease(api, ts, sig, now)
        self.unblock_exit(sig, now)
        for c in self.trucks:
            self.state[c.name] = self.status(c)
