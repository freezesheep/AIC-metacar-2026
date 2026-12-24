"""从公开拓扑找信号搜索走廊和扫码等待点的备用入口。"""

from copy import copy

import numpy as np

from core.world import dist, left, pos
from planning.cargo import clear, projected, open_corner
from planning.local_planner import make_path
from planning.patrol import scan_corridor
from planning.topology import closest


def corridors(m, front):
    # 优先纵穿中央主干道，上下两侧分开搜索。其余路段按覆盖率补搜。
    out = {}
    for label in "ABC":
        options = [x for x in front.bands.values() if x.region == label]
        if options:
            out[label] = min(options, key=lambda b: abs(b.mid[1] - m.center[1]))
    return out


def signal_corridor(m, c, band, label, next_band):
    """比较首轮信号进场方向、可继续行驶的路段以及沿途转弯。"""
    if c.cargo:
        return None
    choices = []
    for road in band.key.split("/"):
        lanes = m.lanes[road]
        opposite = label == "A" and (lanes[0][-1] - lanes[0][0]) @ (band.mid - m.center) < 0
        result = m.search(c, band.mid, 6.5, goalroad=road)
        if not result:
            continue
        cost, seq, start, end = result
        # 目标尚未出现时，把可能需要绕回另一半幅的额外时间计入成本，不封死某个方向。
        if opposite and not getattr(c, "dual", False):
            cost += 4 * m.length[road]
        if getattr(c, "dual", False):
            # 未知目标先比较双向观察成本，优先少灯、少冲突的入口。
            cost += 18 * sum(r in m.lines for r in seq)
        lane = end[1]
        if len(seq) >= 3 and len(lanes) > 1:
            prev = m.lanes[seq[-3]][0][-1]
            lane = min(range(len(lanes)), key=lambda i: dist(lanes[i][0], prev))
        candidates = [lane]
        if (getattr(c, "dual", False) and len(lanes) > 1
                and any(o.category == "guardrail" and dist(band.mid, pos(o.position)) < 38
                        for o in m.hard)):
            # 按开放道路的行驶方向找护栏旁最右车道。区域和每局的 A/B/C 标识相互独立。
            normal = left(lanes[0][-1] - lanes[0][0])
            rightmost = min(range(len(lanes)), key=lambda i: lanes[i][len(lanes[i]) // 2] @ normal)
            if rightmost != lane:
                candidates.insert(0, rightmost)
        for lane in candidates:
            j = min(len(lanes[lane]) - 9, end[2] + 20) if label != "C" else end[2]
            j = min(j, len(lanes[lane]) - 1)
            if dist(lanes[lane][j], m.center) < 29:
                j = min(end[2], len(lanes[lane]) - 1)
            path = make_path(m, c, (cost, seq, start, (road, lane, j, 0.0)))
            if m.boundaries.profile(path, c):
                continue
            if getattr(c, "dual", False) and (max(path.k) > c.par["curvature"] or not clear(m, c, path)):
                continue
            break
        else:
            continue
        if label == "A" and next_band is not None:
            future = projected(c, path.xy[-1], path.u[-1])
            onward = m.search(future, next_band.mid, 6.5)
            cost += 0.25 * onward[0] if onward else 400
        choices.append((cost, path))
    return min(choices, key=lambda x: x[0]) if choices else None


def approach_scan(m, c, q, preparing=False):
    """从远处驶到同轴的开放车道。备用路线也必须先到等待点，再观察巡逻车。"""
    if c.cargo or q is None:
        return None
    choices = []
    for rid, ll in m.lanes.items():
        if rid in m.avoid | m.prohibit | m.stop or m.angles[rid] > 5:
            continue
        for lane in ll:
            # 离黄标至少 28 米，避开巡逻车环线与路口转弯区。
            delta = np.abs(lane - q)
            possible = np.flatnonzero(
                (delta.min(axis=1) < 2.5) & (delta.max(axis=1) > 28.0) & (delta.max(axis=1) < 68.0)
            )
            if preparing:
                if rid not in m.culdesac or (lane[-1] - lane[0]) @ (lane[0] - q) <= 0:
                    continue
                possible = np.flatnonzero((delta.min(axis=1) < 2.5) &
                                          (delta.max(axis=1) > 55) & (delta.max(axis=1) < 95))
            possible = possible[(possible >= 10) & (possible < len(lane) - 10)]
            if not len(possible):
                continue
            j = possible[np.argmin(delta[possible].max(axis=1))]
            z = lane[j]
            if dist(c.p, z) < 2.0:
                continue
            res = m.search(c, z, 1.5, goalroad=rid, ban=c.banned)
            if res:
                choices.append(res)
    for res in sorted(choices, key=lambda r: r[0]):
        p = make_path(m, c, res)
        if getattr(c, "dual", False):
            # 最短接近路径可能在前一个路口压线。排除导致冲突的连接弯道，再试同一入口。
            banned = set(c.banned)
            for _ in range(4):
                p = open_corner(m, c, p) or p
                hits = m.boundaries.profile(p, c)
                if not hits and closest(p.xy, q)[1] >= 21 and clear(m, c, p):
                    break
                conflict = p.at(hits[0][0]) if hits else q
                turn = min((r for r in p.roads[1:-1] if m.angles[r] > 40 and r not in banned),
                           key=lambda r: closest(m.lanes[r][0], conflict)[1], default=None)
                if turn is None:
                    p = None
                    break
                banned.add(turn)
                alt = m.search(c, p.xy[-1], 1.5, goalroad=p.roads[-1], ban=banned)
                if not alt:
                    p = None
                    break
                res = alt
                p = make_path(m, c, res)
            else:
                continue
            if p is None:
                continue
        elif closest(p.xy, q)[1] < 21.0 or m.boundaries.profile(p, c):
            continue
        if preparing:
            return res[0], p
        endpoint = copy(c)
        endpoint.p, endpoint.u = p.xy[-1], p.u[-1]
        onward = scan_corridor(m, endpoint, q)
        if onward and onward[2]:
            return res[0], p
    return None
