"""从本局路网提取双向道路区间，按覆盖情况滚动派车。没有信号坐标表。"""

from dataclasses import dataclass

import numpy as np

from core.world import CFG, dist, norm


@dataclass
class Band:
    key: str
    mid: np.ndarray
    vertical: bool
    points: np.ndarray
    region: str = ""
    attempts: int = 0
    visited: float = -1e6


class Frontiers:
    def __init__(self, m):
        self.m = m
        self.bands = {}
        # 双向车道有独立 ID，按共同断面聚合，避免两车从相反方向重复搜。
        pairs = []
        for rid, ll in m.lanes.items():
            if rid in m.avoid or rid in m.prohibit:
                continue
            a, b = np.mean([np.array([x[0], x[-1]]) for x in ll], axis=0)
            length = norm(b - a)
            if length < 19.0 or min(abs(a - b)) > 1.5:
                continue
            vert = abs(b[0] - a[0]) > abs(b[1] - a[1])
            mid = (a + b) * 0.5
            group = next((g for g in pairs if g[0] == vert and dist(g[1], mid) < 9.0), None)
            if group is None:
                group = (vert, mid, [])
                pairs.append(group)
            group[2].append((rid, a, b))
        north = max(v[1][0] for v in pairs if v[0])
        south = min(v[1][0] for v in pairs if v[0])
        ring = m.center
        for vert, _, rr in pairs:
            mid = np.mean([(a + b) * 0.5 for _, a, b in rr], axis=0)
            length = max(norm(b - a) for _, a, b in rr)
            direction = np.array([1.0, 0.0]) if vert else np.array([0.0, 1.0])
            knots = (
                mid
                + np.linspace(-length * 0.43, length * 0.43, max(3, int(np.ceil(length / 5)) + 1))[:, None]
                * direction
            )
            region = ""
            if vert and abs(mid[0] - north) < 14:
                region = "A"
            elif vert and abs(mid[0] - south) < 14:
                region = "B"
            elif not vert and abs(mid[0] - ring[0]) < 9 and mid[1] < ring[1]:
                region = "C"
            key = "/".join(rid for rid, _, _ in rr)
            self.bands[key] = Band(key, mid, vert, knots, region)
        self.sections = {r: k for k in self.bands for r in k.split("/")}
        self.outer = set()
        for axis in (0, 1):
            parallel = [b for b in self.bands.values() if b.vertical == bool(axis)]
            if not parallel:
                continue
            low, high = min(b.mid[axis] for b in parallel), max(b.mid[axis] for b in parallel)
            for b in parallel:
                if min(b.mid[axis]-low, high-b.mid[axis]) < 5:
                    self.outer.update(b.key.split("/"))
        self.samples = np.vstack([b.points for b in self.bands.values()])
        self.owner = np.array([b.key for b in self.bands.values() for _ in b.points])
        self.mask = {k: self.owner == k for k in self.bands}
        self.minimum = np.full(len(self.samples), np.inf)
        self.active_min = self.minimum.copy()
        self.stage = -1
        self.search_age = 0.0
        self.ever = set()
        self.visitors = {k: set() for k in self.bands}
        self.claims = {}
        self.patrol_claims = {}
        self.covered = set()

    def zone(self, point):
        # 俯视图纵坐标对应世界 Y；中轴两侧各半个路口宽度共享。
        dy = float(point[1] - self.m.center[1])
        return 0 if abs(dy) <= 10 else (1 if dy > 0 else -1)

    def owns(self, c, point):
        return not getattr(c, "half", 0) or self.zone(point) in (0, c.half)

    def reserve(self, cars, side_jobs=None):
        # 每辆车在一个双向路段只计一次。已取消路线释放预约，实际经过的路段保留。
        self.patrol_claims = {k: set() for k in self.bands}
        # 两辆运输车按要求共用北口。运货历史不能永久封锁尚未实际探查的道路。
        patrol_ids = {v.id for v in cars if not v.cargo}
        self.claims = {k: ids & patrol_ids for k, ids in self.visitors.items()}
        for c in cars:
            roads = list(c.path.roads) if c.path else []
            if c.cargo and roads and c.idx > 0:
                current = self.m.nearest(c.p, c.u, 2., n=1)
                if current and current[0][0] in roads:
                    roads = roads[roads.index(current[0][0]):]
            if side_jobs and c.id in side_jobs:
                # 到入口只是第一段，倒入及正向撤出也会占用同一断面。
                roads.extend(side_jobs[c.id][0].access.chain)
            for key in self.planned_sections(roads):
                self.claims[key].add(c.id)
                if not c.cargo and not c.stale:
                    self.patrol_claims[key].add(c.id)

    def reserved_by_peer(self, c):
        return {k for k, ids in self.patrol_claims.items() if ids - {c.id}}

    def occupied_sections(self, c, count):
        return {k for k, ids in self.claims.items() if len(ids - {c.id}) >= count}

    def update(self, cars, stage):
        if stage != self.stage:
            # 未解锁时可能不显示铭牌。开放后仍能重新搜索。
            self.stage = stage
            self.active_min.fill(np.inf)
        for c in cars:
            if getattr(c, "dual", False):
                for r, *_ in self.m.nearest(c.p, None, 2.1, n=1):
                    if r in self.sections:
                        self.visitors[self.sections[r]].add(c.id)
                # 运输车参与道路避让，不用其轨迹代替信号车扫描。
                if c.cargo or c.sensor_age > 0.8 or c.pose_age > 0.5:
                    continue
            d = np.linalg.norm(self.samples - c.p, axis=1)
            np.minimum(self.minimum, d, out=self.minimum)
            np.minimum(self.active_min, d, out=self.active_min)
        radius = CFG["observe_m"] - 5
        self.covered = {k for k in self.bands if np.all(self.minimum[self.mask[k]] <= radius)}
        self.ever.update(np.unique(self.owner[self.minimum < 25.0]))

    def coverage(self):
        return round(100 * float(np.mean(self.minimum <= 26)), 1)

    def planned_sections(self, roads):
        return {self.sections[r] for r in roads if r in self.sections}

    def candidates(self, c, reserved, shared, now):
        """按有向路线计算新增观测收益。运输车计划经过的路段只降低优先级。"""
        if c.cargo:
            return []
        radius = CFG["observe_m"] - 5
        scores = {}
        for key, band in self.bands.items():
            mask = self.mask[key]
            unseen = np.count_nonzero(self.minimum[mask] > radius)
            fresh = np.count_nonzero(self.active_min[mask] > radius)
            scores[key] = (8 * unseen + 4 * fresh) * (0.65 if key in shared else 1)
        dual = getattr(c, "dual", False)
        # 同一断面的两个方向共享历史覆盖与队友路线。去已知目标仍走独立规划。
        covered = {k for k in self.bands if np.all(self.minimum[self.mask[k]] <= radius)}
        penalties = {
            r: (225 if k in shared else 0) + (85 if k in covered else 0)
            for r, k in self.sections.items()
        } if dual else None
        busy = self.occupied_sections(c, 2) if dual else set()
        avoid = set(c.banned)
        for key in busy:
            avoid.update(key.split("/"))
        # 已在该路段的车辆允许正常驶离。
        current = {r for r, *_ in self.m.nearest(c.p, c.u, 2.5, n=2)}
        avoid = (avoid - current) | set(c.banned)
        if dual:
            reserved = reserved | self.reserved_by_peer(c) | self.covered
            avoid.update(self.outer - current)
            avoid.update(getattr(c, "foreign", set()) - current)
            for k in self.reserved_by_peer(c):
                avoid.update(set(k.split("/")) - current)
        ranked = []
        for key, band in self.bands.items():
            if dual and (not self.owns(c, band.mid) or self.outer.intersection(key.split("/"))):
                continue
            if key in reserved or key in busy or now - band.visited < 12:
                continue
            best = None
            for rid in key.split("/"):
                if rid in self.m.culdesac or rid in self.m.closed:
                    continue
                lane = self.m.lanes[rid][0]
                end = lane[int(0.72 * len(lane))]
                if dist(end, c.p) < 10 or dist(end, self.m.center) < 26:
                    continue
                route = self.m.search(c, end, 1.2, goalroad=rid, ban=avoid, penalties=penalties)
                if not route:
                    continue
                cost, roads, _, _ = route
                along = self.planned_sections(roads[1:-1]) - {key}
                extra = min(160, sum(scores[k] for k in along - reserved))
                overlap = len(along & reserved)
                value = (cost + 65 * band.attempts + 80 * overlap
                         + 18 * self.m.turns(roads) - scores[key] - 0.55 * extra)
                if dual:
                    value += 300 * (key in shared) + 180 * (key in covered)
                    value += 100 * len(along & covered)
                    # 先走近端有效区间，避免用很长的未来覆盖抵消实际行驶代价。
                    value += 1.5 * max(0., cost - 180.)
                    if key not in covered and abs(band.mid[1] - self.m.center[1]) < 12:
                        value -= 260
                if best is None or value < best[0]:
                    best = (value, key, route)
            if best:
                ranked.append(best)
        if dual:
            fresh = [row for row in ranked if row[1] not in covered | shared]
            # 已覆盖路段只允许借道，不再次作为搜索目的地。
            ranked = fresh or ranked
        return sorted(ranked, key=lambda row: row[0])

    def finish(self, key, now):
        band = self.bands[key]
        band.attempts += 1
        band.visited = now
