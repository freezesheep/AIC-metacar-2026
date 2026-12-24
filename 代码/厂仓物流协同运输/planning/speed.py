"""从 RoadInfo.traffic_sign_type 建立限速路段，并在局部轨迹上提前降速。"""

from math import sqrt

import numpy as np
from metacar import ObstacleType, TrafficSignType

from core.world import cruise_speed, CFG, dist, left, norm, pretty
from planning.topology import closest


class SpeedMap:
    def __init__(self, m):
        self.m = m
        self.limits = {
            rid: float(CFG["zone_sign_kmh"])
            for rid, r in m.roads.items()
            if r.traffic_sign_type == TrafficSignType.SPEED_LIMIT_SIGN
        }
        self.static = set(self.limits)
        self.signs = {}
        self.revision = 0
        self.pairs = {}
        for rid in self.static:
            a, b = m.lanes[rid][0][[0, -1]]
            self.pairs[rid] = {
                r
                for r in self.static
                if dist(m.lanes[r][0][0], b) < 9 and dist(m.lanes[r][0][-1], a) < 9
            }

    def catalog(self):
        return [
            {
                "road": rid,
                "kmh": self.limits[rid],
                "from_xy": pretty(self.m.lanes[rid][0][0]),
                "to_xy": pretty(self.m.lanes[rid][0][-1]),
                "reverse": sorted(self.pairs.get(rid, ())),
            }
            for rid in sorted(self.limits)
        ]

    def observe(self, obstacles):
        # 牌面由局部感知读取。静态模型只有标志类型，初值取题面 15 km/h。
        for o in obstacles:
            if o.type != ObstacleType.SPEED_LIMIT_SIGN or o.id in self.signs:
                continue
            try:
                kmh = float((o.extra_info or "").split("|")[1])
                if not 0 < kmh <= 120:
                    continue
            except (ValueError, IndexError):
                continue
            p = np.array([o.pos_x, o.pos_y])
            near = sorted((min(closest(ll, p)[1] for ll in self.m.lanes[k]), k) for k in self.static)
            if near and near[0][0] <= 13:
                rid = near[0][1]
            else:
                cand = self.m.nearest(p, cut=12)
                rid = cand[0][0] if cand else None
            self.signs[o.id] = {"position": pretty(p), "limit": kmh, "road": rid}
            if rid:
                for r in self.pairs.get(rid, set()) | {rid}:
                    value = min(kmh, self.limits.get(r, CFG["zone_sign_kmh"]))
                    if self.limits.get(r) != value:
                        self.limits[r] = value
                        self.revision += 1
            yield self.signs[o.id]

    def intervals(self, path):
        # 即使截短路线或重新规划，也按几何相交给当前轨迹重新标区。
        intervals = []
        for rid, kmh in self.limits.items():
            for lane, obj in zip(self.m.lanes[rid], self.m.roads[rid].lanes):
                a, b = lane[[0, -1]]
                u = (b - a) / max(norm(b - a), 1e-6)
                d = path.xy - a
                s = d @ u
                # 横移避障可能占据同一断面的另一条车道，反向同样受限。
                contact = (
                    (s >= -0.3)
                    & (s <= norm(b - a) + 0.3)
                    & (np.abs(d @ left(u)) < obj.width * 0.5 + 1.25)
                )
                if not np.any(contact):
                    continue
                indices = np.flatnonzero(contact)
                for block in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
                    mid = block[len(block) // 2]
                    # 两个方向分别判定，合并时保留行进方向的道路名称。
                    forward = path.u[mid] @ u > 0
                    intervals.append(
                        (float(path.s[block[0]]), float(path.s[block[-1]]), rid, kmh, forward)
                    )
        intervals.sort(key=lambda z: (z[0], not z[4]))
        return intervals

    def update(self, c):
        cruise = cruise_speed(c)
        c.zone = None
        c.permitted = cruise
        path = c.path
        if path is None:
            return
        if not self.static:
            c.permitted = CFG["zone_target_kmh"] / 3.6
            c.zone = {"road": "未标注", "mode": "区内", "distance": 0.0, "limit": CFG["zone_sign_kmh"]}
            return
        # 即便刚出区就改道，也保留上一段的车尾保护距离。
        last = getattr(c, "last_mark", None)
        if last is not None:
            point, road, limit = last
            if dist(point, c.p) <= CFG["zone_pad_m"] + c.dim[0] / 2 + 0.5:
                c.permitted = min(
                    c.permitted, CFG["zone_target_kmh"] / 3.6, max(0.1, (limit - 0.2) / 3.6)
                )
                c.zone = {"road": road, "mode": "区内", "distance": None, "limit": limit}
            else:
                c.last_mark = None
        if getattr(path, "speed_revision", -1) != self.revision:
            path.speed_ranges = self.intervals(path)
            path.speed_revision = self.revision
        progress = path.s[-1] - c.remaining
        # 牌面、评分区与所标道路起点可能相差数米，另留半个车长覆盖前后悬。
        pad = CFG["zone_pad_m"] + c.dim[0] / 2
        for begin, end, road, limit, forward in path.speed_ranges:
            if progress > end + pad:
                continue
            if begin <= progress <= end:
                c.last_mark = (c.p.copy(), road, limit)
            goal = min(CFG["zone_target_kmh"], limit - 0.2) / 3.6
            goal = max(0.1, goal)
            d = begin - progress - pad
            start = max(cruise, abs(c.v))
            preview = max(
                CFG["preview_m"], (start**2 - goal**2) / (2 * CFG["preview_decel"]) + 0.45 * start
            )
            # 用实车速度预估控制与传动响应期间的位移，不能等车头抵达边界才追目标。
            delay_pad = max(0.0, c.cycle_s - 0.16) * 2
            # 低频下接近边界时增加约一个到两个周期的稳定段，给控制和传动留出时间。
            if c.cycle_s > 0.17:
                delay_pad += min(0.65, 1.85 * c.cycle_s)
            effective = d - (1.5 + delay_pad) * abs(c.v)
            if effective > preview:
                continue
            # 速度平方按剩余距离线性插值，达到实际边界前已稳定在目标速度。
            v = sqrt(goal * goal + max(0.0, effective) / preview * max(0.0, cruise**2 - goal**2))
            if v < c.permitted or (abs(v - c.permitted) < 1e-5 and forward):
                c.permitted = v
                c.zone = {
                    "road": road,
                    "mode": "区内" if d <= 0 else "预减速",
                    "distance": round(float(begin - progress), 2),
                    "limit": limit,
                }
