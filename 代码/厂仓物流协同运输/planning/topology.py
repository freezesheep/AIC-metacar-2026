"""从 SDK 车道中心线生成有向路网，支持任意起终点投影和拓扑动态封路。"""

import heapq
import itertools
import math

import numpy as np

from core.world import dist, left, norm, pos
from planning.boundary import Boundaries


def arclength(xy):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]


def resample(points, step=0.30):
    xy = np.asarray(points, dtype=float)
    s = arclength(xy)
    t = np.linspace(0, s[-1], max(2, math.ceil(s[-1] / step) + 1))
    return np.column_stack([np.interp(t, s, xy[:, k]) for k in (0, 1)])


def directions(xy):
    d = np.gradient(xy, axis=0)
    return d / np.maximum(1e-6, np.linalg.norm(d, axis=1)[:, None])


def closest(xy, p):
    d = xy - p
    sq = d[:, 0] ** 2 + d[:, 1] ** 2
    i = int(sq.argmin())
    return i, float(sq[i] ** 0.5)


class Path:
    def __init__(self, points, roads=(), lights=(), label=""):
        self.xy = resample(points)
        self.s = arclength(self.xy)
        self.u = directions(self.xy)
        self.roads = roads
        self.label = label
        self.lights = []
        self.stop_geometry = {}
        self.cleared = set()
        for rid, points_at_line in lights:
            pts = np.asarray(points_at_line)
            if pts.ndim == 1:
                i, d = closest(self.xy, pts)
                if d < 8:
                    self.lights.append((rid, self.s[i]))
                    self.stop_geometry[rid] = (pts, self.u[i], pts)
                continue
            # 按有限停止线与行驶轨迹的交点算里程。弯道上停止线的中点可能离车道中心很远。
            a, b = pts[0], pts[-1]
            width = norm(b - a)
            if width < 0.01:
                continue
            mid = (a + b) * 0.5
            n = left((b - a) / width)
            projection = (self.xy - mid) @ n
            lateral = (self.xy - mid) @ left(n)
            hits = np.flatnonzero((np.abs(lateral) <= width / 2 + 1.5) & (np.abs(projection) < 0.35))
            if len(hits):
                # 180° 回转会在出路口时第二次穿过停止线的几何延长段，只登记首次入场。
                first = (
                    np.split(hits, np.flatnonzero(np.diff(hits) > 1) + 1)[0]
                    if hits[-1] - hits[0] > 5
                    else hits
                )
                i = first[np.argmin(np.abs(projection[first]))]
            elif abs(projection[-1]) < 6 and abs(lateral[-1]) < width / 2 + 2:
                i = len(self.xy) - 1
            else:
                continue
            if self.u[i] @ n < 0:
                n = -n
            t = self.s[i] + (mid - self.xy[i]) @ n / max(0.25, self.u[i] @ n)
            self.lights.append((rid, float(t)))
            self.stop_geometry[rid] = (mid, n, pts)
        # 用跨越数米的航向变化估算转弯半径
        h = np.unwrap(np.arctan2(self.u[:, 1], self.u[:, 0]))
        self.k = np.abs(np.interp(self.s + 2, self.s, h) - np.interp(self.s - 2, self.s, h)) / 4
        self.slow = []

    def at(self, t):
        if t >= self.s[-1]:
            return self.xy[-1] + (t - self.s[-1]) * self.u[-1]
        i = max(0, int(self.s.searchsorted(t)) - 1)
        return self.xy[i] + (t - self.s[i]) * self.u[i]

    def near(self, p, i=0):
        a = max(0, i - 6)
        return a + closest(self.xy[a : i + 65], p)[0]


class Map:
    def __init__(self, scene, task):
        self.scene = scene
        self.roads = {r.id: r for r in scene.roads if r.driving_type.value == 1 and r.lanes}
        self.stop = {a.road_id for a in scene.traffic_signal_approaches}
        self.arms = scene.junction_arms
        self.center = next(
            pos(o.position) for o in task.shared_task_objects if o.object_type == "intersection"
        )
        self.checkpoint = next(
            (
                pos(o.position)
                for o in task.shared_task_objects
                if o.object_type == "checkpoint" and o.position is not None
            ),
            None,
        )
        self.lanes = {}
        self.length = {}
        self.edges = {}
        self.data = {}
        self.lines = {}
        self.avoid = set()
        self.closed = set()
        self.round = set()
        self.culdesac = set()
        self.fixed = list(scene.static_objects)
        self.gates = [pos(o.position) for o in self.fixed if o.category == "cone"]
        self.hard = [o for o in self.fixed if o.category != "cone"]
        for rid, r in self.roads.items():
            ll = []
            for l in r.lanes:
                xy = resample([pos(x) for x in l.path_points], 0.7)
                ll.append(xy)
            self.lanes[rid] = ll
            self.length[rid] = max(0.1, arclength(ll[0])[-1])
            self.edges[rid] = r.successor_ids
            if rid in self.stop and r.stop_line:
                self.lines[rid] = np.mean([pos(x) for x in r.stop_line], axis=0)
            if min(dist(self.center, x) for x in (ll[0][0], ll[0][-1])) < 22.6:
                self.round.add(rid)
            self.data[rid] = [(x, directions(x)) for x in ll]
        # 避免运输车在搜索/预备途中抢先触发 O 的一次性事件。
        self.set_checkpoint(self.checkpoint)
        self.boundaries = Boundaries(self.roads)
        self.angles = {}
        for rid, lanes in self.data.items():
            heading = lanes[0][1]
            self.angles[rid] = math.degrees(math.acos(float(np.clip(heading[0] @ heading[-1], -1, 1))))
        self.prohibit = set(self.round)
        for o in self.hard:
            z = pos(o.position)
            for rid, ll in self.lanes.items():
                if min(closest(x, z)[1] for x in ll) < (7 if o.category == "fence" else 2.2):
                    self.avoid.add(rid)
        self.fences = [pos(o.position) for o in self.hard if o.category == "fence"]
        impassable = self.avoid | self.prohibit
        # 不把无法继续向前的支路作为常规搜索捷径。
        while True:
            dead = {
                k for k, v in self.edges.items() if k not in impassable and not (set(v) - impassable)
            }
            if not dead:
                break
            self.culdesac.update(dead)
            impassable.update(dead)
        self.index()

    def index(self):
        pts = []
        ids = []
        angles = []
        lanes = []
        offset = []
        for rid, ll in self.data.items():
            for l, (x, u) in enumerate(ll):
                pts.extend(x)
                angles.extend(u)
                ids.extend([rid] * len(x))
                lanes.extend([l] * len(x))
                offset.extend(range(len(x)))
        self.xy = np.array(pts)
        self.ids = ids
        self.dir = np.array(angles)
        self.li = lanes
        self.off = offset
        grid = {}
        for i, pt in enumerate(self.xy):
            key = (math.floor(pt[0] / 16), math.floor(pt[1] / 16))
            grid.setdefault(key, []).append(i)
        self.grid = grid

    def set_checkpoint(self, q):
        self.checkpoint = q
        self.checkpoint_roads = {
            r
            for r, ll in self.lanes.items()
            if q is not None and any(closest(lane, q)[1] <= 3.2 for lane in ll)
        }

    def nearest(self, z, u=None, cut=3.0, extra=(), n=8):
        slots = [
            self.grid.get((x, y), [])
            for x in range(math.floor((z[0] - cut) / 16), math.floor((z[0] + cut) / 16) + 1)
            for y in range(math.floor((z[1] - cut) / 16), math.floor((z[1] + cut) / 16) + 1)
        ]
        sel = np.array([j for slot in slots for j in slot], dtype=int)
        if not len(sel):
            return []
        d = np.linalg.norm(self.xy[sel] - z, axis=1)
        if u is not None:
            cos = self.dir[sel] @ u
            d += 5 * (1 - cos)
            d[cos < 0.2] = 1e5
        seen = set()
        out = []
        for local in np.argsort(d):
            if d[local] > cut:
                break
            j = sel[local]
            r = self.ids[j]
            if r in seen or r in self.avoid or r in extra:
                continue
            seen.add(r)
            out.append((r, self.li[j], self.off[j], float(d[local])))
            if len(out) >= n:
                break
        return out

    def close(self, obj):
        new = set(obj.road_ids)
        new.update(k for k, r in self.roads.items() if any(l.id in obj.lane_ids for l in r.lanes))
        self.closed.update(new)
        self.avoid.update(new & self.roads.keys())
        return new

    def turn_cost(self, c, rid):
        angle = self.angles[rid]
        if angle < 28:
            return 0.0
        return (240 if c.cargo else 26) * (angle / 90) ** 1.4

    def turns(self, seq):
        return sum(self.angles[k] > 40 for k in seq)

    def search(self, c, z, cut=2.85, goalroad=None, ban=(), penalties=None, turn_weight=1.0):
        # A* 对多个可到达的停车位置同时松弛。交叉路口按进口关联信号灯。
        ban = self.prohibit | self.avoid | set(ban) | getattr(c, "occupied", set())
        if c.cargo:
            ban |= self.checkpoint_roads
        start = self.nearest(c.p, c.u, 9, ban, 4)
        ends = self.nearest(z, None, cut, ban, 12)
        if goalroad:
            ends = [a for a in ends if a[0] == goalroad]
        goals = {e[0]: e for e in ends}
        if not goals or not start:
            return None
        best = 1e10
        result = None
        q = []
        cost = {}
        for a in start:
            rid, l, j, d = a
            if d > start[0][3] + 1.3:
                continue
            if rid in goals and goals[rid][2] > j:
                b = goals[rid]
                value = dist(z, c.p) + 4 * (d + b[3])
                if value < best:
                    result = (value, [rid], a, b)
                    best = value
            startcost = dist(self.lanes[rid][l][-1], c.p) + d * 7
            for nxt in self.edges[rid]:
                if nxt not in self.roads or nxt in ban:
                    continue
                heapq.heappush(q, (startcost, startcost, nxt, [rid], a))
        while q:
            f, g, rid, route, a = heapq.heappop(q)
            if f >= best or cost.get(rid, 1e10) <= g:
                continue
            cost[rid] = g
            g += self.turn_cost(c, rid) * turn_weight
            seq = route + [rid]
            if rid in goals:
                b = goals[rid]
                value = g + dist(self.lanes[rid][b[1]][0], z) + 4 * b[3]
                if value < best:
                    best = value
                    result = (value, seq, a, b)
            h = g + self.length[rid] + (16 if rid in self.lines else 0) + (penalties or {}).get(rid, 0)
            for nxt in self.edges[rid]:
                if nxt in ban or nxt not in self.roads or h >= cost.get(nxt, 1e10):
                    continue
                heapq.heappush(q, (h + dist(z, self.lanes[nxt][0][0]), h, nxt, seq, a))
        return result

    def route(self, c, res):
        _cost, seq, _a, b = res
        # 倒推车道选择，兼顾多车道合流和下一条道路的连续性
        chosen = [b[1]]
        for rid, nxt in reversed(list(itertools.pairwise(seq))):
            q = self.lanes[nxt][chosen[-1]][0]
            chosen.append(
                min(range(len(self.lanes[rid])), key=lambda l: dist(self.lanes[rid][l][-1], q))
            )
        chosen.reverse()
        pts = []
        lights = []
        exits = []
        for k, rid in enumerate(seq):
            lane = self.lanes[rid][chosen[k]]
            i = closest(lane, c.p)[0] if k == 0 else 0
            j = b[2] + 1 if k == len(seq) - 1 else len(lane)
            if rid in self.lines:
                lights.append((rid, np.array([pos(x) for x in self.roads[rid].stop_line])))
            fragment = lane[i:j]
            if len(fragment) and pts and dist(pts[-1], fragment[0]) > 1.25:
                # 多车道进出口用 12 米缓变过渡，不沿接缝横向跳变。
                prev = np.array(pts)
                delta = fragment[0] - prev[-1]
                along = directions(lane)[0]
                lateral = delta - along * (delta @ along)
                if norm(lateral) < 4.7 and abs(delta @ along) < 1.5:
                    s = arclength(prev)
                    incoming = prev[-1] - prev[max(0, int(s.searchsorted(s[-1] - 9.0)))]
                    if len(self.lanes[rid]) > len(
                        self.lanes[seq[k - 1]]
                    ) or incoming @ along < 0.96 * norm(incoming):
                        exits.append((len(pts), lateral))
                    else:
                        t = np.clip(1 - (s[-1] - s) / 15.0, 0, 1)
                        pts = list(prev + (t * t * (3 - 2 * t))[:, None] * lateral)
            pts.extend(fragment)
        if len(pts) < 2:
            pts = [c.p, pts[-1] if pts else c.p + c.u * 0.01]
        pts = np.array(pts)
        for first, delta in exits:
            # 转弯后才换道，保持弯道切点与上游车道对齐。
            s = arclength(pts[first:])
            t = np.clip((s - 2.6) / 13.8, 0, 1)
            pts[first:] -= (1 - t * t * (3 - 2 * t))[:, None] * delta
        return pts, seq, lights
