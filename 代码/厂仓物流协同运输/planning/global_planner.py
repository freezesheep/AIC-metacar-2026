"""将观测到的信号投影到可达车道，近距离保持当前通路，禁止穿越封闭区。"""

import numpy as np

from core.world import CFG, dist, left, norm
from planning.cargo import clear, open_corner
from planning.local_planner import make_path, smooth
from planning.topology import Path, closest
from planning.uturn import turn_target


def trim_to_signal(p, start, q, half_width):
    i, d = closest(p.xy[start:], q)
    i += start
    if i <= start or d > 3.75:
        return None
    end = min(len(p.xy) - 1, i + 1)
    xy = p.xy[start : end + 1].copy()
    # 如果铭牌靠近道路中心线，允许在本车道的小范围内向目标靠拢。
    n = left(p.u[i])
    dy = (q - xy[-1]) @ n
    margin = max(0.0, 1.75 - half_width - 0.16)
    shift = np.clip(dy, -margin, margin) if abs(dy) > 2.25 else 0.0
    if shift:
        s = p.s[start : end + 1]
        span = min(14.0, s[-1] - s[0])
        max_shift = min(margin, 0.014 * span**2)
        xy += (
            smooth((s - s[-1] + span) / max(0.5, span))[:, None]
            * np.clip(shift, -max_shift, max_shift)
            * n
        )
    # 靠车道外侧的铭牌按投影截断纵向余量。车宽安全余量和全程实线检查仍有效。
    if shift and dist(xy[-1], q) > 2.90:
        xy[-1] += np.clip((q - xy[-1]) @ p.u[i], -0.22, 0.22) * p.u[i]
    if dist(xy[-1], q) > 2.96:
        return None
    lamps = [(r, p.stop_geometry[r][2]) for r, s in p.lights if p.s[start] - 0.1 <= s <= p.s[end] + 5.5]
    out = Path(xy, p.roads, lamps)
    # 截取原路线时，保留窄口的观察区及尚未越过的停止线。
    if len(out.lights) != len(lamps):
        return None
    if hasattr(p, "corner_gate") and p.corner_gate[0] in out.stop_geometry:
        rid, end_s = p.corner_gate
        if p.s[end] < end_s:
            return None
        out.corner_gate = (rid, float(out.s[closest(out.xy, p.at(end_s))[0]]))
    out.slow = [(s - p.s[start], h) for s, h in p.slow if p.s[start] - 10 <= s <= p.s[end] + 10]
    return out


def align_lane(m, c, path, q):
    # 同一方向的相邻车道可在虚线处提前变道。保留原灯控、实线和静态净空检查。
    if (not getattr(c, "dual", False) or not path or hasattr(path, "turn")
            or dist(path.xy[-1], q) < 1.0 or path.s[-1] < 12):
        return path
    near = m.nearest(q, path.u[-1], 1.85, m.closed | m.stop | m.prohibit, n=1)
    if not near or len(m.lanes[near[0][0]]) < 2:
        return path
    rid, lane, j, _ = near[0]
    u = m.data[rid][lane][1][j]
    n = left(u)
    shift = float((q - path.xy[-1]) @ n)
    span = min(20.0, float(path.s[-1]))
    tail = path.s >= path.s[-1] - span
    if abs(shift) > min(3.6, 0.012 * span**2) or np.min(path.u[tail] @ u) < 0.99:
        return path
    xy = path.xy + smooth((path.s - path.s[-1] + span) / span)[:, None] * shift * n
    p = Path(xy, path.roads, [(r, path.stop_geometry[r][2]) for r, _ in path.lights])
    if (len(p.lights) != len(path.lights) or max(p.k) > c.par["curvature"]
            or not clear(m, c, p)):
        return path
    p.slow = [(p.s[closest(p.xy, path.at(s))[0]], h) for s, h in path.slow]
    if hasattr(path, "corner_gate"):
        rid, end_s = path.corner_gate
        if end_s + 4. > path.s[-1] - span:
            return path
        p.corner_gate = (rid, float(p.s[closest(p.xy, path.at(end_s))[0]]))
    return p


def short_reverse(m, c, q):
    """仅在同一开放直车道内后退。用整个倒车段校验停止线、车身与路缘。"""
    if c.cargo or c.rev or c.stale or abs(c.v) > 0.12:
        return None
    delta = q - c.p
    length = -float(delta @ c.u)
    if not 0.5 < length <= CFG["local_reverse_m"] or abs(delta @ left(c.u)) > 2.2:
        return None
    end = c.p - length * c.u
    off = m.closed | m.prohibit | m.stop | set(c.banned)
    for rid, lane, j, _ in m.nearest(c.p, c.u, 1.2, off, n=2):
        line, heading = m.data[rid][lane]
        i, gap = closest(line, end)
        if (m.angles[rid] > 2 or gap > 1.15 or i >= j or heading[j] @ c.u < 0.998
                or dist(line[0], end) < c.dim[0] * 0.5 + 1 or dist(end, m.center) < 28):
            continue
        back = Path([c.p, end], [rid])
        if any(closest(back.xy, z)[1] < 8 for z in m.lines.values()):
            continue
        if clear(m, c, back) and not len(m.boundaries.hits(back.xy, back.u, c.dim, 0.2)[0]):
            back.backin = back.short_reverse = True
            return back
    return None


def brake_before_reverse(m, c, q):
    # 只有实际制动终点仍在同一条直车道内，才允许中止巡航换挡。
    if c.rev or c.v <= 0.12 or c.path is None or c.stale or (q-c.p) @ c.u >= -0.5:
        return None
    length = max(2., 1.0 + c.v * (0.65 + c.act_delay) + c.v**2 / (2*CFG["decel"]))
    if length + dist(c.p, q) > CFG["local_reverse_m"] or c.remaining < length:
        return None
    p = c.path
    end = int(p.s.searchsorted(p.s[c.idx] + length))
    if end >= len(p.s) or np.min(p.u[c.idx:end+1] @ c.u) < 0.999:
        return None
    if any(p.s[c.idx]-5 <= x <= p.s[end]+8 for _, x in p.lights):
        return None
    from planning.cargo import projected
    future = projected(c, p.xy[end], p.u[end])
    future.banned = c.banned
    back = short_reverse(m, future, q)
    if back is None:
        return None
    stop = Path(p.xy[c.idx:end+1], back.roads)
    if clear(m, c, stop):
        return stop
    return None


def to_signal(m, c, q):
    if c.cargo:
        return None
    d = dist(c.p, q)
    if d <= 2.97 and abs(c.v) < 0.2:
        return (0.0, None, False)
    if c.path is not None and not c.rev:
        if hasattr(c.path, "turn"):
            p = turn_target(m, c, c.path, c.idx, q)
        else:
            p = trim_to_signal(c.path, c.idx, q, c.dim[1] * 0.5)
        if p and (p.s[-1] < d + 28 or hasattr(p, "turn")) and clear(m, c, p):
            p = align_lane(m, c, p, q)
            return (float(p.s[-1]), p, False)
    # 短距离过点修正，限同车道、前后净空和本车可见范围。全程不跨停止线。
    delta = q - c.p
    dx = delta @ c.u
    lateral = abs(delta @ left(c.u))
    if not getattr(c, "dual", False) and -6.0 < dx < -0.5 and lateral < 2.3 and abs(c.v) < 0.25:
        goal = c.p + dx * c.u
        if all(dist(z, c.p) > 10 for z in m.lines.values()) and dist(goal, m.center) > 28:
            back = Path([c.p, goal])
            if clear(m, c, back):
                return (-dx + 4.0, back, True)
    variants = []
    dual = getattr(c, "dual", False)
    fees = getattr(c, "route_fees", None)
    moving = getattr(c, "moving_roads", set())
    memory = getattr(c, "traffic_memory", None)
    # 分区与避让不能把 300 米的通路变成整圈绕行。保留同一地图上不加分区代价的候选。
    seen = set()
    for cutoff in (2.7, 3.72):
        rules = [(set(c.banned), fees)]
        if dual and fees:
            rules.append((set(c.banned), None))
        if dual and moving:
            rules.append((set(c.banned) | moving, fees))
        for ban, penalties in rules:
            res = m.search(c, q, cutoff, ban=ban, penalties=penalties)
            if not res:
                continue
            key = (tuple(res[1]), res[3][:3])
            if key in seen:
                continue
            seen.add(key)
            p = make_path(m, c, res)
            path = trim_to_signal(p, 0, q, c.dim[1] * 0.5)
            if dual and path:
                # 探查过的中央支路变成当前目标后，仍可使用已验证的护栏右转入口。
                path = open_corner(m, c, path) or path
            if path and clear(m, c, path):
                variants.append((res[0], path, False))
        if variants and min(item[1].s[-1] for item in variants) < d + 22:
            break
    # 最便宜的中心线可能隔着实线，或在近端弯道被阻断。改查附近可达的其它车道。
    if not variants:
        for rid, *_ in m.nearest(q, cut=3.7, n=4):
            banned = set(c.banned)
            for _ in range(3):
                res = m.search(c, q, 3.72, goalroad=rid, ban=banned, turn_weight=0.5,
                               penalties=getattr(c, "route_fees", None))
                if not res:
                    break
                raw = make_path(m, c, res)
                p = trim_to_signal(raw, 0, q, c.dim[1] / 2)
                if p is None:
                    break
                if dual:
                    p = open_corner(m, c, p) or p
                if clear(m, c, p) and dist(p.xy[-1], q) < 2.96:
                    variants.append((res[0], p, False))
                    break
                hits = m.boundaries.profile(p, c)
                z = p.at(hits[0][0]) if hits else q
                bad = min(
                    (k for k in p.roads[1:-1] if m.angles[k] > 40),
                    key=lambda k: norm(m.lanes[k][0][-1] - z),
                    default=None,
                )
                if bad is None:
                    break
                banned.add(bad)
    if not variants:
        return None
    if dual:
        shortest = min(p.s[-1] for _, p, _ in variants)

        def score(item):
            p = item[1]
            shared = sum((fees or {}).get(r, 0.) for r in p.roads[1:-1])
            risk = memory.route_cost(c, p) if memory else 0.
            return p.s[-1] + 9 * m.turns(p.roads) + 6 * risk + min(80., shared)

        _, path, rev = min((a for a in variants if a[1].s[-1] <= 1.30 * shortest), key=score)
        path = align_lane(m, c, path, q)
        return float(path.s[-1]), path, rev
    cost, path, rev = min(variants, key=lambda x: x[0])
    return cost, align_lane(m, c, path, q), rev
