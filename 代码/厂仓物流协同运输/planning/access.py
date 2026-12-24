"""有护栏的断头支路只作短程对位，不把它开放为通行捷径。"""

from dataclasses import dataclass

import numpy as np

from core.world import dist, left, norm, pos, unit
from planning.local_planner import make_path, smooth
from planning.topology import Path, closest


@dataclass
class Access:
    road: str
    origin: np.ndarray
    axis: np.ndarray
    limit: float
    width: float
    chain: tuple
    stop: np.ndarray
    heading: np.ndarray
    probe: np.ndarray

    def contains(self, q):
        # 不允许从另一侧横穿实线。只处理护栏与出口之间同一半幅的对象。
        return (
            0 <= (q - self.origin) @ self.axis <= self.limit + 1.5
            and abs((q - self.origin) @ left(self.axis)) <= self.width / 2 + 0.15
        )

    def reachable(self, m, c, q):
        if c.cargo or not self.contains(q) or set(self.chain) & (c.banned.keys() | m.closed):
            return None
        res = m.search(c, self.stop, 1.8, goalroad=self.chain[-1], ban=c.banned)
        if not res:
            return None
        p = make_path(m, c, res)
        if m.boundaries.profile(p, c):
            return None
        return res[0], p

    def track(self, m, c):
        # 反向沿无灯控的出口圆弧进支路。起步前按实车位置重新计算切点和车身余量。
        if (
            c.cargo
            or abs(c.v) > 0.12
            or c.u @ self.heading < 0.985
            or dist(c.p, self.stop) > 1.25
            or set(self.chain) & m.closed
        ):
            return None
        a = -self.heading
        b = self.axis
        # 倒车转向时车头会向弯外扫。直段末端先向弯内收 0.38 米，消除停车横差。
        shift = float((self.stop - c.p) @ b) + 0.38
        vertex = c.p + a * ((self.origin - c.p) @ a) + b * shift
        span = float((vertex - c.p) @ a)
        outside = float((self.origin - vertex) @ b)
        if abs(a @ b) > 0.03 or outside < 2 or span < 8:
            return None
        for radius in (8.4, 7.9, 7.45):
            if radius < 1.05 / c.par["curvature"] or radius > span - 1:
                continue
            t = np.linspace(0, np.pi / 2, 75)[:, None]
            arc = vertex + radius * ((np.sin(t) - 1) * a + (1 - np.cos(t)) * b)
            end = self.origin + self.limit * b
            straight = span - radius
            if 6 * abs(shift) / straight**2 > 0.92 * c.par["curvature"]:
                continue
            t0 = np.linspace(0, 1, 32, endpoint=False)[:, None]
            lead = c.p + straight * t0 * a + smooth(t0) * shift * b
            route = Path(np.vstack([lead, arc, end]), self.chain[::-1])
            if self.valid(m, c, route):
                return route
        return None

    def valid(self, m, c, p):
        if m.boundaries.profile(p, c) or set(self.chain) & m.closed:
            return False
        # 静态护栏和围挡按朝向检查，锥桶和实时障碍还会由每帧控速再次核验。
        for obj in m.fixed:
            z = pos(obj.position)
            if closest(p.xy, z)[1] > max(obj.width_m, obj.length_m) + 5:
                continue
            u = unit(-np.radians(obj.orientation_degrees.z))
            rel = p.xy - z
            clearance = np.column_stack(
                [
                    np.maximum(0, np.abs(rel @ u) - obj.length_m / 2),
                    np.maximum(0, np.abs(rel @ left(u)) - obj.width_m / 2),
                ]
            )
            if np.min(np.linalg.norm(clearance, axis=1)) < 0.5 * norm(c.dim) + 0.3:
                return False
        return True

    def aim(self, m, c, route, q):
        if not self.contains(q):
            return None
        n = left(self.axis)
        lateral = float((q - self.origin) @ n)
        margin = self.width / 2 - c.dim[1] * 0.5 - 0.30
        along = min(self.limit, float((q - self.origin) @ self.axis) + 0.15)
        dest = self.origin + along * self.axis
        index = closest(route.xy, dest)[0]
        xy = route.xy[: index + 1].copy()
        if len(xy) < 2:
            return None
        # 过弯后才调整横向位置，让目标落在读码半径内。
        shift = np.clip(lateral, -min(1.5, margin), min(1.5, margin))
        progress = (xy - self.origin) @ self.axis
        xy += smooth(progress / 12.0)[:, None] * shift * n
        if dist(xy[-1], q) > 2.8:
            return None
        p = Path(xy, route.roads)
        return p if self.valid(m, c, p) else None


def guard_access(m, region):
    if region is None:
        return None
    # 从护栏占用的道路向下游找一段直道、无灯控转弯和合法的停车准备位置。
    for obj in m.hard:
        if obj.category != "guardrail":
            continue
        z = pos(obj.position)
        for rid in sorted(m.avoid):
            ll = m.lanes.get(rid, [])
            if not ll or min(closest(x, z)[1] for x in ll) > 2.2:
                continue
            origin = np.mean([x[-1] for x in ll], axis=0)
            axis = ll[0][0] - ll[0][-1]
            axis /= max(1e-6, norm(axis))
            if abs((region.mid - origin) @ left(axis)) > 9 or dist(region.mid, z) > 38:
                continue
            u = unit(-np.radians(obj.orientation_degrees.z))
            extent = (abs(u @ axis) * obj.length_m + abs(left(u) @ axis) * obj.width_m) * 0.5
            limit = float((z - origin) @ axis - extent - 5.0)
            if not 10 < limit < 52:
                continue
            for out in m.edges[rid]:
                if out not in m.data or m.data[out][0][1][0] @ axis > -0.98:
                    continue
                for turn in m.edges[out]:
                    if not 70 < m.angles.get(turn, 0) < 110:
                        continue
                    for stage in m.edges[turn]:
                        chain = (rid, out, turn, stage)
                        if (
                            set(chain[1:]) & (m.avoid | m.prohibit)
                            or set(chain) & m.stop
                            or stage not in m.data
                            or m.length[stage] < 6.5
                        ):
                            continue
                        lane, h = m.data[stage][0]
                        if abs(h[0] @ axis) > 0.02 or h[0] @ h[-1] < 0.99:
                            continue
                        stop = lane[min(8, len(lane) - 2)]
                        # 需要足够的回正直段。若下一段仍笔直且没有灯控，延长准备距离。
                        for nxt in m.edges[stage]:
                            if (
                                nxt not in m.data
                                or nxt in (m.stop | m.avoid | m.prohibit)
                                or m.length[nxt] < 18
                                or m.angles[nxt] > 3
                            ):
                                continue
                            ext, dirs = m.data[nxt][0]
                            if dist(lane[-1], ext[0]) < 0.5 and dirs[0] @ h[0] > 0.998:
                                chain = chain + (nxt,)
                                stop = ext[min(11, len(ext) - 2)]
                                break
                        probe = origin + axis * min(limit - 1.0, float((region.mid - origin) @ axis))
                        width = sum(l.width for l in m.roads[rid].lanes)
                        return Access(rid, origin, axis, limit, width, chain, stop, h[0], probe)
    return None
