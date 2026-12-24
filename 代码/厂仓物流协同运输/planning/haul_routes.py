"""先比较通往各个进口的时间，再比较对侧出口到各个已公开泊位的可行时间。"""

from dataclasses import dataclass

import numpy as np

from core.world import CFG, norm, pretty, ring_speed
from planning.cargo import (
    adjust_bends,
    approach_point,
    axis,
    clear,
    exit_point,
    passage,
    projected,
)
from planning.lights import LightClock, timing
from planning.local_planner import make_path
from planning.speed import SpeedMap
from planning.topology import Path, closest


@dataclass
class Trip:
    path: Path
    seconds: float
    turns: int
    motion: float = 0.0
    arrivals: tuple = ()
    risk: float = 0.0
    options: tuple = ()
    evaluated: bool = False

    def info(self):
        return {
            "seconds": round(self.seconds, 2),
            "distance_m": round(float(self.path.s[-1]), 2),
            "turns": self.turns,
            "lights": len(self.path.lights),
            "roads": list(self.path.roads),
        }


def queue_cost(p):
    """只对实测追尾位置同向、同一停止线前的排队增加代价。保留唯一可达路线。"""
    total = 0.0
    for risk in CFG.get("queue_risks", ()):
        for _, stop_s in p.lights:
            # 仅在进入停止线前 15 米内匹配，换地图、反向或平行路不会整段禁行。
            i, gap = closest(p.xy, np.asarray(risk["center"]))
            if (
                gap < risk["radius_m"]
                and -0.5 < stop_s - p.s[i] < 15.0
                and p.u[i] @ risk["heading"] > 0.85
            ):
                total += risk["cost_s"]
                break
    return total


def estimate(m, speeds, p):
    # 曲率、窄口、限速及停车给出速度上界，再沿弧长进行前向加速和反向制动约束。
    s = p.s
    v2 = np.minimum(CFG["cruise"] ** 2, np.maximum(2.25**2, 1.15 / np.maximum(p.k, 1.0e-5)))
    for start, end, _, limit, _ in speeds.intervals(p):
        block = (s >= start - 8.0) & (s <= end + 8.0)
        v2[block] = np.minimum(v2[block], (min(CFG["zone_target_kmh"], limit - 0.2) / 3.6) ** 2)
    for t, half in p.slow:
        slow = np.abs(s - t) < half + 12.0
        v2[slow] = np.minimum(v2[slow], 2.95**2)
    v2[0] = v2[-1] = 0.0
    v2 = np.minimum.accumulate(v2 - 4.0 * s) + 4.0 * s
    v2 = np.minimum.accumulate((v2 + 4.2 * s)[::-1])[::-1] - 4.2 * s
    v = np.sqrt(np.maximum(v2, 0.01))
    sec = float(np.sum(2 * np.diff(s) / (v[1:] + v[:-1])))
    turns = m.turns(p.roads)
    return Trip(p, sec + len(p.lights) * 8.0 + turns * 2.0 + queue_cost(p), turns)


class Routes:
    def __init__(self, m):
        self.m = m
        self.speed = SpeedMap(m)
        self.clock = LightClock(m)
        self.post = {}
        self.projections = {}
        self.closed = set()
        self.costs = {k: m.length[k] * 1.6 for k in self.speed.static}
        self.fixed = {o.id for o in m.fixed}
        self.traffic = {}
        self.busy = set()
        self.memory = None
        self.now = 0.
        self.occupants = {}

    def exit_roads(self, arm):
        """由环岛出口沿唯一后继取到首个分岔，包含分岔前的整段直路。"""
        roads = [arm.exit_road_id]
        while True:
            following = [r for r in self.m.edges[roads[-1]] if r in self.m.lanes
                         and r not in self.m.closed and r not in self.m.prohibit]
            if len(following) != 1 or following[0] in roads:
                return tuple(roads)
            roads.append(following[0])

    def exit_limit(self, arm, path):
        chain = self.exit_roads(arm)
        if not path.roads or path.roads[0] not in chain:
            return 0.
        # 转弯前后可能已借道绕锥桶，以实际轨迹截取，不能只检查道路中心线。
        end = self.m.lanes[chain[-1]][0][-1]
        return float(path.s[closest(path.xy, end)[0]])

    def exit_blocker(self, c, arm, path):
        """检查实际扫掠车身。固定驻车检查整程，其它停驶车辆检查不可分流段。"""
        if not self.occupants or not getattr(c, "dual", False):
            return None
        limit = self.exit_limit(arm, path)
        for key, (q, u, dim, parked) in self.occupants.items():
            if key == c.id or not parked and not limit:
                continue
            end = None if parked else int(path.s.searchsorted(limit, side='right'))
            delta, h = q - path.xy[:end], path.u[:end]
            n = np.column_stack((-h[:, 1], h[:, 0]))
            a, b = c.dim[0] / 2, c.dim[1] / 2
            x, y = dim[0] / 2, dim[1] / 2
            ca, sa = np.abs(h @ u), np.abs(n @ u)
            # 两车的四根投影轴都重合才拦截，平行对向车及相邻候场车辆不封路。
            hit = ((np.abs(np.sum(delta * h, axis=1)) <= a + x*ca + y*sa + .45)
                   & (np.abs(np.sum(delta * n, axis=1)) <= b + x*sa + y*ca + .32)
                   & (np.abs(delta @ u) <= x + a*ca + b*sa + .45)
                   & (np.abs(delta[:, 1]*u[0] - delta[:, 0]*u[1]) <= y + a*sa + b*ca + .32))
            if hit.any():
                return key
        return None

    def observe_traffic(self, team, now):
        """短时保存四车共享的障碍观测。候场、出环和行驶中均用本局数据。"""
        if not team.dual:
            return
        self.memory = getattr(team, "traffic_memory", None)
        self.now = now
        parked = {v.id for v in team.patrols if v.scan_parked or v.patrol_finished}
        for obj in team.traffic:
            if obj.key in self.fixed or obj.key in team.fleet_ids and obj.key not in parked:
                continue
            old = self.traffic.get(obj.key)
            still = old and now - old[2] < .9 and norm(obj.p - old[0].p) < .35 and norm(obj.vel) < .25
            self.traffic[obj.key] = (obj, old[1] if still else now, now, obj.key in parked)
        self.traffic = {k: rec for k, rec in self.traffic.items() if now - rec[2] < 1.4}
        # 清路中的队友仍占用出口，须等车尾离开后再允许同队车辆进入。
        self.occupants = {
            v.id: (v.p, v.u, v.dim, abs(v.v) < .25 and (v.id in parked or v.delivered))
            for v in team.cars
        }
        self.busy = set()
        for obj, since, stamp, parked_now in self.traffic.values():
            if obj.key not in team.fleet_ids and norm(obj.vel) < .25:
                self.occupants[obj.key] = (obj.p, obj.direction, (obj.length, obj.width), False)
            # 在分岔前生成绕开占用道路的候选。真实阻挡与否仍按车身及到达时间判断。
            if parked_now or now - since > .6 or norm(obj.vel) > .25:
                for t in (0., 2.):
                    q = obj.p + (t + now - stamp) * obj.vel
                    self.busy.update(r for r, *_ in self.m.nearest(q, None, 1.95, n=2))

    def traffic_cost(self, c, p, start, now, forecast=None, index=0):
        """按车身宽度和将到达该段的时刻衡量冲突。移走的车不永久封路。"""
        if not getattr(c, "dual", False):
            return 0.
        predicted = self.memory.route_cost(c, p, delay=max(0., start-now), start=index) if self.memory else 0.
        if not self.traffic:
            return predicted
        sample = slice(index, None, 3)
        xy, axis = p.xy[sample], p.u[sample]
        side = np.column_stack((-axis[:, 1], axis[:, 0]))
        if hasattr(p, "travel_seconds"):
            eta = p.travel_seconds[sample] - p.travel_seconds[index] + max(0., start-now)
        else:
            eta = (p.s[sample] - p.s[index]) / max(4., abs(c.v)) + max(0., start-now)
        if forecast:
            for item in forecast.waits:
                if item["wait_s"] > 0:
                    line = next((s for r, s in p.lights if r == item["road"]), None)
                    if line is not None:
                        eta[p.s[sample] >= line] += item["wait_s"]
        total = 0.
        for obj, since, stamp, parked in self.traffic.values():
            delta = obj.p + (now-stamp)*obj.vel - xy
            ca = np.abs(axis @ obj.direction)
            sa = np.abs(side @ obj.direction)
            length = (c.dim[0] + obj.length*ca + obj.width*sa)/2 + 1.1
            width = (c.dim[1] + obj.length*sa + obj.width*ca)/2 + .55
            along = np.sum(delta * axis, axis=1)
            across = np.sum(delta * side, axis=1)
            occupied = (np.abs(along) <= length) & (np.abs(across) <= width)
            if norm(obj.vel) < .25:
                if occupied.any():
                    # 长时间停留和任务结束后的信号车优先绕开。
                    total += 240. if parked else 55. if now - since > 2 else 12.
                continue
            # 移动车辆只在短预测窗内外推。视野以外不能预先断定某条路畅通。
            ahead, lateral = axis @ obj.vel, side @ obj.vel
            dt = np.minimum(eta, 6.)
            hit = ((eta <= 7.) & (np.abs(along + ahead*dt) <= length + .6*np.abs(ahead))
                   & (np.abs(across + lateral*dt) <= width + .6*np.abs(lateral)))
            if hit.any():
                total += 27. if np.any(ahead[hit] < -.5) else 15.
            elif (occupied & (eta < 12.)).any():
                total += 4.
        return max(total, predicted)

    def avoid_busy(self, c, bay, options, extra=()):
        """动态候选独立于静态缓存。出口只有一条时保留合规的等待和跟车路径。"""
        if not options or not getattr(c, "dual", False):
            return options
        primary = options[0].path
        blocked = (self.busy | set(extra)).intersection(primary.roads[1:-1])
        # 唯一出口只能错峰，不能从路网删除，否则会连分岔后的可行替代路线也一并排除。
        for arm in self.m.arms:
            if primary.roads and primary.roads[0] == arm.exit_road_id:
                blocked.difference_update(self.exit_roads(arm))
                break
        if not blocked or any(not blocked.intersection(t.path.roads) for t in options):
            return options
        target = bay.target(self.m)
        trial = self.m.search(c, target, 1.25, goalroad=bay.approach, ban=blocked,
                              turn_weight=.15, penalties=self.costs)
        bound = min(t.path.s[-1] for t in options) * 1.30
        if not trial or sum(self.m.length[k] for k in trial[1][1:-1]) > bound:
            return options
        detour = self.find(c, bay.approach, target, bay, skip=blocked)
        if not detour or detour.path.s[-1] > bound:
            return options
        detour.motion, detour.arrivals = timing(detour.path, self.speed, c.dim[0]/2, c)
        detour.risk = queue_cost(detour.path)
        return (*options, detour)

    def find(self, c, rid, q, bay=None, skip=()):
        m = self.m
        if not c.cargo or rid in m.closed:
            return None
        selected = None
        seen = set()
        ban = set(skip)
        # 同时比较少弯路径和考虑限速、灯控成本的路径。失败时排除不安全的转向。
        for weight in (1.0, 0.15, 0.22):
            res = m.search(
                c,
                q,
                1.25,
                goalroad=rid,
                ban=ban,
                turn_weight=weight,
                penalties=self.costs if weight != 1.0 else None,
            )
            if not res:
                break
            key = tuple(res[1])
            if key in seen:
                break
            seen.add(key)
            p = adjust_bends(m, c, make_path(m, c, res))
            trial = bay.finish(m, c, p) if bay else p
            if trial is not None and clear(m, c, trial):
                t = estimate(m, self.speed, trial)
                if selected is None or t.seconds < selected.seconds:
                    selected = t
                if weight != 1.0:
                    break
            else:
                hits = m.boundaries.profile(p, c)
                point = p.at(hits[0][0]) if hits else q
                bad = min(
                    (k for k in key[1:-1] if m.angles[k] > 40),
                    key=lambda k: norm(m.lanes[k][0][-1] - point),
                    default=None,
                )
                if bad is None:
                    break
                ban.add(bad)
        return selected

    def downstream(self, c, arm, bay):
        if self.closed != self.m.closed:
            self.post.clear()
            self.closed = set(self.m.closed)
        key = (arm.arm, bay.id, pretty(bay.q), pretty(bay.u), c.dim, frozenset(self.m.checkpoint_roads))
        if key not in self.post:
            v = projected(c, exit_point(self.m, arm), axis(self.m, arm))
            self.post[key] = self.find(v, bay.approach, bay.target(self.m), bay)
        return self.post[key]

    def alternatives(self, c, road, target, bay, skip=(), primary=None):
        """避免逐边穷举。以灯控进口为分支，再用新路径的车身包络复核可行性。"""
        primary = primary or self.find(c, road, target, bay, skip)
        if not primary:
            return ()
        candidates = [primary]
        seen = {tuple(primary.path.roads)}
        # 除灯控外也尝试避开需要横移借道的锥桶窄口，先用拓扑长度筛掉整圈绕行。
        branches = [rid for rid, _ in primary.path.lights[:3]]
        if getattr(c, "dual", False):
            for s, half in primary.path.slow:
                if half >= 2 or len(branches) >= 5:
                    continue
                z = primary.path.at(s)
                near = self.m.nearest(z, None, 4.5, n=4)
                rid = next((r for r, *_ in near if r in primary.path.roads[1:-1]), None)
                if rid and rid not in branches:
                    branches.append(rid)
        for rid in branches:
            if rid in (primary.path.roads[0], road):
                continue
            # 先丢弃明显的全图绕行，再做较慢的扫掠校验。
            ban = set(skip) | {rid}
            probe = self.m.search(
                c, target, 1.25, goalroad=road, ban=ban, turn_weight=0.15, penalties=self.costs
            )
            if not probe or tuple(probe[1]) in seen:
                continue
            bound = (1.30 * primary.path.s[-1] if getattr(c, "dual", False)
                     else 1.65 * primary.path.s[-1] + 45.0)
            if sum(self.m.length[k] for k in probe[1][1:-1]) > bound:
                continue
            other = self.find(c, road, target, bay, skip=ban)
            if other and tuple(other.path.roads) not in seen and other.path.s[-1] <= bound:
                candidates.append(other)
                seen.add(tuple(other.path.roads))
        for trip in candidates:
            if not trip.motion:
                trip.motion, trip.arrivals = timing(trip.path, self.speed, 0.5 * c.dim[0], c)
                trip.risk = queue_cost(trip.path)
        return tuple(candidates)

    def options(self, c, arm, bay):
        primary = self.downstream(c, arm, bay)
        if not primary:
            return ()
        if not primary.evaluated:
            v = projected(c, exit_point(self.m, arm), axis(self.m, arm))
            options = self.alternatives(v, bay.approach, bay.target(self.m), bay, primary=primary)
            primary.options = options[1:]
            primary.evaluated = True
        choices = (primary,) + primary.options
        if self.busy and getattr(c, "dual", False):
            v = projected(c, exit_point(self.m, arm), axis(self.m, arm))
            return self.avoid_busy(v, bay, choices)
        return choices

    def duration(self, c, arm):
        virtual = projected(c, approach_point(self.m, c, arm), axis(self.m, arm))
        p = passage(self.m, virtual, arm)
        if not p:
            return None
        # 计入从静止加速、末段收速、请求归属反馈与交接耗时。
        cap = ring_speed(c)
        return float(p.s[-1]) / cap + 0.5 * cap / 1.3 + 0.48 + c.cycle_s

    def unknown_exit_cost(self, c, arm):
        """未公布精确泊位时，按 O 一侧可到达的道路尽头估计较不利的两条行程。"""
        m = self.m
        if m.checkpoint is None:
            return 0.0
        key = (arm.arm, c.dim, frozenset(m.closed), pretty(m.checkpoint))
        if key not in self.projections:
            z = exit_point(m, arm)
            virtual = projected(c, z, axis(m, arm))
            destinations = []
            for k, lanes in m.lanes.items():
                lane = lanes[0]
                if m.edges[k] or k in m.avoid or m.angles[k] > 5:
                    continue
                if (lane[-1] - lane[0]) @ (m.checkpoint - m.center) <= 0:
                    continue
                if (lane[-1] - m.checkpoint) @ (m.checkpoint - m.center) < 0:
                    continue
                route = self.find(virtual, k, lane[-1])
                if route:
                    destinations.append(route.seconds)
            slow = sorted(destinations, reverse=True)[:2]
            self.projections[key] = sum(slow) / len(slow) if slow else norm(m.checkpoint - z) / 8.0
        return self.projections[key]

    def approaches(self, c, bays, taken, delay=0.0, reserved=()):
        m = self.m
        result = []
        for arm in m.arms:
            if arm.arm in taken:
                continue
            q = approach_point(m, c, arm)
            leg = self.find(c, arm.inbound_road_id, q, skip=c.banned)
            if not leg or any(closest(leg.path.xy, q)[1] < 2.8 for q in reserved):
                continue
            virtual = projected(c, q, axis(m, arm))
            arc = passage(m, virtual, arm)
            if not clear(m, c, arc):
                continue
            jobs = [self.downstream(c, arm, b) for b in bays]
            if jobs and not any(jobs):
                continue
            if jobs:
                after = min(t.seconds for t in jobs if t)
            else:
                after = self.unknown_exit_cost(c, arm)
            # 等待扫描时可以并行行驶，略偏好早到且转弯少的路线。
            cost = (
                max(leg.seconds, delay) + float(arc.s[-1]) / 2.9 + after + 0.1 * leg.seconds + leg.turns
                + self.traffic_cost(c, leg.path, self.now, self.now)
            )
            result.append((cost, arm, leg))
        if not bays and result:
            # 对未知泊位的预测不能压倒眼前的通行成本。优先保留当前就近直达的入口。
            best = min(leg.seconds for _, _, leg in result)
            if best < 55.0:
                result = [
                    (value + 0.65 * max(0.0, leg.seconds - best - 18.0), a, leg)
                    for value, a, leg in result
                ]
        return sorted(result, key=lambda x: x[0])
