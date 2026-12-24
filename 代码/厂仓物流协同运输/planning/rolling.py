"""让已开放的铭牌成为路径途经点。仅在本半幅直段有可用制动空间时延伸。"""

import numpy as np

from core.world import CFG, dist, left
from planning.cargo import clear
from planning.topology import Path, closest


def through_key(m, c, p, q, reverse, label, access=None):
    if not CFG["rolling_keys"] or c.cargo or p is None or q is None or not p.roads or p.s[-1] < 3.0:
        return p
    if dist(p.xy[-1], q) > CFG["key_m"] or hasattr(p, "through"):
        return p
    d = -1 if reverse else 1
    road = p.roads[-1]
    if road not in m.data or road in m.stop | m.closed | m.prohibit or m.angles[road] > 3:
        return p
    if getattr(c, "dual", False) and road in m.culdesac:
        return p
    if road in m.avoid and (not access or road != access.road):
        return p
    lane, u = min(m.data[road], key=lambda row: closest(row[0], p.xy[-1])[1])
    axis = u[0] * d
    if axis @ p.u[-1] < 0.988 or u[0] @ u[-1] < 0.999:
        return p
    end = lane[0 if reverse else -1]
    gap = (end - p.xy[-1]) @ axis - c.dim[0] * 0.5 - 1.4
    if reverse and access and access.road == road:
        gap = min(gap, access.limit - (p.xy[-1] - access.origin) @ access.axis)
    # 倒入支路和 C 后通常需要换向，留行驶中的读码窗口和制动距离，不能把支路当作通路。
    extra = min(float(gap), 5.5 if reverse or label == "C" else 15.0)
    if getattr(c, "dual", False) and len(m.lanes[road]) > 1:
        # 多车道读取后保留向另一车道变道和绕开路口锥桶的直线空间。
        extra = min(extra, max(0., float(gap) - 19.))
    if extra < 1.3:
        return p
    lamps = [(r, p.stop_geometry[r][2]) for r, _ in p.lights]
    for length in (extra, extra * 0.55):
        if length < 1.25:
            break
        res = Path(np.vstack([p.xy, p.xy[-1] + axis * length]), p.roads, lamps)
        if not clear(m, c, res) or len(res.lights) != len(p.lights):
            continue
        tail = res.s >= p.s[-1] - 0.8
        if len(m.boundaries.hits(res.xy[tail], res.u[tail], c.dim, 0.12)[0]):
            continue
        res.slow = list(p.slow)
        for prop in ("turn", "backin", "corner_gate"):
            if hasattr(p, prop):
                setattr(res, prop, getattr(p, prop))
        res.through = (float(p.s[-1]), q.copy())
        return res
    return p


def missed_key(m, c, p, q):
    # 未收到确认时，只在本车道安全停稳后才允许沿直段补读。
    if p is None or not hasattr(p, "through") or abs(c.v) > 0.15 or dist(c.p, q) > 17:
        return None
    end = p.at(p.through[0])
    delta = end - c.p
    along = delta @ c.u
    if abs(along) < 0.3 or abs(delta @ left(c.u)) > 0.6 or dist(end, q) > 2.96:
        return None
    if any(dist(c.p, z) < 22 or dist(end, z) < 8 for z in m.lines.values()):
        return None
    correction = Path([c.p, end], [p.roads[-1]])
    if not clear(m, c, correction):
        return None
    return correction, along < 0
