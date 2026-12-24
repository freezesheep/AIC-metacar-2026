"""从搜索区朝外的半幅和相连弯道反推顶路停车位置。倒入时按本局观测收短路线。"""

from dataclasses import dataclass

import numpy as np

from core.world import CFG, dist, left
from planning.access import Access
from planning.cargo import clear, projected
from planning.haul_routes import estimate
from planning.local_planner import smooth
from planning.speed import SpeedMap
from planning.topology import Path, closest


@dataclass
class Entry:
    access: Access
    approach: Path
    seconds: float
    direct: float
    forward: Path
    full: Path | None = None
    state: str = "approach"
    record: dict | None = None

    def available(self, m, c):
        chain = set(self.access.chain)
        return not c.cargo and not chain.intersection(
            m.closed | m.stop | m.avoid | m.prohibit | set(c.banned)
        )

    def target(self, m, c, q):
        a = self.access
        if self.full is None or not self.available(m, c) or not a.contains(q):
            return None
        # 仅修改未驶过的直段。横移不能穿过中央实线，车身与路缘还要再做一次全程核验。
        s = (self.full.xy - a.origin) @ a.axis
        j = closest(self.full.xy, q)[0]
        if j < 3 or s[j] < 0:
            return None
        end = min(len(s), j + 2)
        xy = self.full.xy[:end].copy()
        start = max(0.0, float((c.p - a.origin) @ a.axis) + 0.8)
        span = min(16.0, float(s[end - 1]) - start)
        n = left(a.axis)
        if span > 2:
            bound = min(1.55, a.width / 2 - c.dim[1] / 2 - 0.45, 0.012 * span**2)
            if bound <= 0:
                return None
            dy = np.clip((q - a.origin) @ n, -bound, bound)
            xy += smooth((s[:end] - start) / span)[:, None] * dy * n
        p = Path(xy, self.full.roads)
        if dist(xy[-1], q) > 2.84 or not valid(m, c, p):
            return None
        p.backin = True
        return p

    def before_fork(self, m, c, other):
        # 只有已越过分岔后才看到对面铭牌，才沿刚才的直道退回转入点之前。
        approach = self.approach
        turns = [
            r
            for r in approach.roads
            if any(other in m.edges.get(k, []) and 70 < m.angles.get(k, 0) < 110 for k in m.edges[r])
        ]
        if not turns or abs(c.v) > 0.12 or c.u @ self.access.heading < 0.993:
            return None
        src = turns[-1]
        q = m.lanes[src][0][-1] - self.access.heading * 7.0
        roads = approach.roads[approach.roads.index(src) :]
        if set(roads) & (m.stop | m.prohibit | m.closed | m.avoid | set(c.banned)) or any(
            m.angles[r] > 3 for r in roads
        ):
            return None
        delta = q - c.p
        if not 15 < -delta @ c.u < 52 or abs(delta @ left(c.u)) > 1.15:
            return None
        p = Path([c.p, q], roads[::-1])
        if not valid(m, c, p):
            return None
        p.backin = True
        return p


def valid(m, c, p):
    return (
        not c.cargo
        and not set(p.roads) & (m.stop | m.closed | m.prohibit | m.avoid | set(c.banned))
        and clear(m, c, p)
        and max(p.k) < c.par["curvature"] * 0.98
        and not len(m.boundaries.hits(p.xy, p.u, c.dim, 0.28)[0])
    )


def open_entry(m, c, band, forward, target=None):
    if not CFG["allow_reverse_a"] or c.cargo or band is None or c.rev or (not forward and target is None):
        return None
    off = m.closed | m.stop | m.prohibit | m.avoid | set(c.banned)
    speed = SpeedMap(m)
    direct = estimate(m, speed, forward).seconds if forward else float("inf")
    choices = []
    for road in band.key.split("/"):
        if road in off or m.angles[road] > 3 or m.length[road] < 26:
            continue
        lanes = m.lanes[road]
        origin = np.mean([l[-1] for l in lanes], axis=0)
        axis = -m.data[road][0][1][-1]
        if target is None and axis @ (m.center - band.mid) < 0:
            continue
        width = sum(l.width for l in m.roads[road].lanes)
        limit = min(52.0, float(m.length[road]) - 4.2)
        probe = origin + axis * np.clip((band.mid - origin) @ axis, 10.0, limit - 1.0)
        for turn in m.edges[road]:
            if turn in off or not 70 < m.angles.get(turn, 0) < 110:
                continue
            for stage in m.edges[turn]:
                if stage in off or stage not in m.data or m.angles[stage] > 3 or m.length[stage] < 23:
                    continue
                lane, h = m.data[stage][0]
                if abs(h[0] @ axis) > 0.02 or h[0] @ c.u < 0.96:
                    continue
                stop = lane[closest(lane, lane[0] + 6.0 * h[0])[0]]
                access = Access(road, origin, axis, limit, width, (road, turn, stage), stop, h[0], probe)
                if target is not None and not access.contains(target):
                    continue
                result = access.reachable(m, c, probe)
                if not result:
                    continue
                approach = result[1]
                if (
                    m.turns(approach.roads)
                    or set(approach.roads) & off
                    or approach.lights
                    or not clear(m, c, approach)
                    or approach.u[-1] @ h[0] < 0.995
                ):
                    continue
                car = projected(c, approach.xy[-1], approach.u[-1])
                route = access.track(m, car)
                if not route or not valid(m, c, route):
                    continue
                part = access.aim(m, car, route, probe if target is None else target)
                if not part or (target is not None and not valid(m, car, part)):
                    continue
                # 计入倒车低速弯、换挡、感知探测及可能需要再次变向的成本。
                seconds = estimate(m, speed, approach).seconds + estimate(m, speed, part).seconds + 7.5
                if seconds + 1.5 < direct:
                    choices.append(Entry(access, approach, seconds, direct, forward))
    return min(choices, key=lambda item: item.seconds, default=None)


def dead_end_exit(m, c):
    # 从封口半幅按反向拓扑退至横路，停车后再以正挡接入主路。
    if c.cargo or c.stale or abs(c.v) >= 0.12:
        return None
    blocked = m.stop | m.closed | m.avoid | m.prohibit | set(c.banned)
    for rid, index, _, _ in m.nearest(c.p, c.u, 1.4, blocked, n=2):
        if rid not in m.culdesac or m.angles[rid] > 3:
            continue
        lane, h = m.data[rid][index]
        length = float((c.p - lane[0]) @ h[0])
        if not 10 < length < 50 or h[0] @ c.u < 0.99:
            continue
        for turn in m.roads:
            if rid not in m.edges[turn] or not 70 < m.angles[turn] < 110:
                continue
            for stage in m.roads:
                chain = (rid, turn, stage)
                if (turn not in m.edges[stage] or set(chain) & blocked
                        or m.length[stage] < 23 or m.angles[stage] > 3 or stage in m.culdesac):
                    continue
                x, u = m.data[stage][0]
                stop = x[-1] - 8 * u[-1]
                access = Access(rid, lane[0], h[0], length, m.roads[rid].lanes[index].width,
                                chain, stop, -u[-1], c.p)
                forward = access.track(m, projected(c, stop, -u[-1]))
                if not forward:
                    continue
                shift = smooth(1 - (forward.s[-1] - forward.s) / min(14., length))
                back = Path((forward.xy + shift[:, None] * (c.p-forward.xy[-1]))[::-1], chain)
                if (valid(m, c, back) and back.u[0] @ c.u < -0.98
                        and all(closest(back.xy, z)[1] > 6 for z in m.lines.values())):
                    back.backin = True
                    return back
    return None
