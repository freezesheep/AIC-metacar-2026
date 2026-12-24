"""信号车在普通灯控十字路口的单次前进掉头。只在开口内合成局部圆弧。"""

import numpy as np

from core.world import CFG, dist, left, norm, pos
from planning.cargo import clear
from planning.haul_routes import estimate
from planning.local_planner import make_path, smooth
from planning.speed import SpeedMap
from planning.topology import Path, closest


def traffic_alert(m, c, traffic, lights, fleet):
    """根据分岔前的灯态和共享交通判断下一进口的排队风险。"""
    if not c.path or c.rev or c.cargo:
        return None
    s = c.path.s[-1] - c.remaining
    for rid, stop_s in c.path.lights:
        gap = stop_s - s
        if not 42 < gap < 215:
            continue
        lamp = lights.get(rid)
        normal = c.path.stop_geometry[rid][1]
        eta = gap / max(5.5, min(10.0, abs(c.v) + 3))
        if (
            lamp
            and lamp.color in ("yellow", "red")
            and (lamp.color == "yellow" or lamp.seconds_until_change > eta + 3)
        ):
            return rid, "预计排队"
        for o in traffic:
            if o.key in fleet or norm(o.vel) < 2.0 or dist(o.p, m.lines[rid]) > 29:
                continue
            if abs(o.vel @ normal) < 0.6 * norm(o.vel) or o.vel @ normal > max(2.5, c.v):
                return rid, "路口周边有快速车流"
    return None


def open_turns(m, band, c):
    # 入口及出口须在同一路口的相反车道，两侧有横向灯控进口。排除环岛、支路及断路。
    off = m.closed | m.avoid | m.prohibit | set(c.banned)
    for road in band.key.split("/"):
        lanes = m.lanes[road]
        if road in off or len(lanes) < 2 or m.angles[road] > 3:
            continue
        u = m.data[road][0][1][-1]
        n = left(u)
        for gate in m.edges[road]:
            if gate not in m.lines or gate in off or m.angles[gate] > 3:
                continue
            line = m.lines[gate]
            if dist(line, m.center) < 42:
                continue
            neighbors = [r for r, z in m.lines.items() if dist(z, line) < 22 and r not in off]
            if not all(any(sign * m.data[r][0][1][0] @ n > 0.95 for r in neighbors) for sign in (1, -1)):
                continue
            for out in band.key.split("/"):
                if out == road or out in off or m.data[out][0][1][0] @ u > -0.998:
                    continue
                a = min(lanes, key=lambda ll: ll[-1] @ n)[-1]
                b = max(m.lanes[out], key=lambda ll: ll[0] @ n)[0]
                if abs((a - b) @ u) > 0.5 or (b - a) @ n < 8 or (b - a) @ n > 13:
                    continue
                exits = [
                    r
                    for r in m.lanes
                    if out in m.edges[r]
                    and r not in off
                    and m.angles[r] < 3
                    and dist(m.lanes[r][0][-1], b) < 1.0
                ]
                if not exits:
                    continue
                mid = (a + b) / 2
                if not 4 < (line - mid) @ u < 12:
                    continue
                yield road, gate, exits[0], out, a, b, u, n


def local_arc(m, c, geom, aim):
    road, gate, exit_road, out, a, b, u, n = geom
    center = (a + b) / 2
    if aim is not None and closest(m.lanes[out][-1], aim)[1] > 4:
        return
    # 先在外侧车道对齐。进入十字开口后拓宽转弯直径，返回车道时逐步回正。
    result = m.search(c, a - u, 1.45, goalroad=road, ban=c.banned)
    if not result or out in result[1] or gate in result[1]:
        return
    inbound = make_path(m, c, result)
    if not clear(m, c, inbound) or dist(inbound.xy[-1], a) > 2:
        return
    # 停稳后从实际位姿重新起步，已取消的 O 路线不能否决合法的掉头入口。
    if c.path and abs(c.v) >= .12:
        now = c.path.s[c.idx]
        if any(dist(inbound.at(d), c.path.at(now + d)) > 0.8 for d in (2.0, 5.0, 9.0)):
            return
    half = 0.5 * float((b - a) @ n)
    t = np.linspace(0, 1, 70)[:, None]
    theta = np.linspace(0, np.pi, 100)[:, None]
    inner = min(m.lanes[out], key=lambda ll: ll[0] @ n)
    reach = min(m.length[out] - 6, m.length[out] * 0.78)
    offset = (inner[0] - b) @ n if aim is None else np.clip((aim - b) @ n, (inner[0] - b) @ n, 0)
    tail = b - u * (reach * t) + n * offset * smooth(t / min(1.0, 20 / reach))
    lights = [(r, inbound.stop_geometry[r][2]) for r, s in inbound.lights]
    lights.append((gate, np.array([pos(pt) for pt in m.roads[gate].stop_line])))
    margin = CFG["turn_clearance_m"]
    minimum = 1.08 / c.par["curvature"]
    for radius in (max(7.3, minimum), minimum, max(7.6, minimum)):
        span = float((m.lines[gate] - center) @ u) + 5.4
        z = center + u * span
        lead = a + u * (span * t) - n * ((radius - half) * smooth(t))
        arc = z + radius * (np.sin(theta) * u - n * np.cos(theta))
        merge = z + radius * n - u * (span * t) - n * ((radius - half) * smooth(t))
        local = np.vstack((lead, arc[1:], merge[1:], tail[1:]))
        turn = Path(local)
        if max(turn.k) > c.par["curvature"] * 0.98 or len(
            m.boundaries.hits(turn.xy, turn.u, c.dim, margin)[0]
        ):
            continue
        if min(np.linalg.norm(turn.xy - m.center, axis=1)) < 32:
            continue
        # 禁止在封路内部合成捷径。路缘检查之外再核验贴近车身的封闭道路。
        if any(
            min(closest(turn.xy, q)[1] for q in ll) < c.dim[1] / 2 + 1.6
            for r in m.closed
            if r in m.lanes
            for ll in m.lanes[r]
        ):
            continue
        path = Path(np.vstack((inbound.xy, local)), [*inbound.roads, gate, exit_road, out], lights)
        if not clear(m, c, path):
            continue
        path.slow = list(inbound.slow)
        stop = next((s for r, s in path.lights if r == gate), None)
        if stop is None or stop > inbound.s[-1] + span or path.stop_geometry[gate][1] @ u < 0.95:
            continue
        path.turn = (gate, float(stop), float(path.s[closest(path.xy, b)[0]]), radius)
        return path


def turn_target(m, c, p, start, q):
    """先按两半幅的所有车道判断信号在哪一侧，再截取路径。不能只比较两次经过的参考线。"""
    gate, entry, exit_s, radius = p.turn
    first, last = p.roads[-4], p.roads[-1]

    def lane_gap(rid):
        return min(closest(lane, q)[1] for lane in m.lanes[rid])

    incoming = lane_gap(first) <= lane_gap(last)
    road = first if incoming else last
    if lane_gap(road) > 3.2:
        return None
    if incoming:
        stop = int(p.s.searchsorted(entry - 6.0))
        if stop <= start + 2:
            return None
        j = start + closest(p.xy[start:stop], q)[0]
        end = min(stop, j + 1)
        if end <= start + 1:
            return None
        xy = p.xy[start : end + 1].copy()
        n = left(m.data[first][0][1][0])
        # 同向两条车道之间是虚线。横移止于最内侧车道中心，避免靠向黄实线。
        s = p.s[start : end + 1]
        shift = float(np.clip((q - xy[-1]) @ n, 0.0, min(3.5, 0.012 * (s[-1] - s[0]) ** 2)))
        xy += (
            smooth((s - s[-1] + min(19.0, s[-1] - s[0])) / min(19.0, s[-1] - s[0]))[:, None] * shift * n
        )
        if dist(xy[-1], q) > 2.92:
            return None
        lights = [(r, p.stop_geometry[r][2]) for r, t in p.lights if p.s[start] <= t <= p.s[end] + 5.5]
        res = Path(xy, p.roads[:-3], lights)
        res.slow = [(t - p.s[start], h) for t, h in p.slow if p.s[start] <= t <= p.s[end]]
    else:
        # 回正后再向目标车道平移。预设的探测终点不能限制移位后的真实点位。
        j = int(p.s.searchsorted(exit_s))
        if j <= start or j >= len(p.xy) or p.s[start] > entry:
            return None
        u = m.data[last][0][1][0]
        n = left(u)
        a = p.xy[j]
        length = min(m.length[last] - 3.0, float((q - a) @ u) + 0.2)
        if length < 2.0:
            return None
        shift = float(np.clip((q - a) @ n, 0.0, min(3.5, 0.014 * length**2)))
        t = np.linspace(0.0, length, max(3, int(length / 0.28)))[:, None]
        xy = a + t * u + smooth(t / min(20.0, length)) * shift * n
        if dist(xy[-1], q) > 2.92:
            return None
        lights = [(r, p.stop_geometry[r][2]) for r, t in p.lights if t >= p.s[start] - 0.1]
        res = Path(np.vstack((p.xy[start:j], xy)), p.roads, lights)
        line = next((s for r, s in res.lights if r == gate), None)
        if line is None:
            return None
        res.turn = (gate, line, exit_s - p.s[start], radius)
        res.slow = [(t - p.s[start], h) for t, h in p.slow if t >= p.s[start]]
    if not clear(m, c, res) or len(m.boundaries.hits(res.xy, res.u, c.dim, 0.27)[0]):
        return None
    return res


def forward_turn(m, c, band, target):
    """从同一断面的来向车道经开放路口返回。先裁到真实目标，再计算代价。"""
    if (not CFG["allow_patrol_uturn"] or band is None or target is None or c.cargo
            or c.rev or c.stale or dist(c.p, target) > 85):
        return None
    options = []
    for geom in open_turns(m, band, c):
        road, gate, exit_road, out, a, b, u, n = geom
        if c.u @ u < 0.96 or (a - c.p) @ u < max(4, abs(c.v) * 0.65):
            continue
        if min(closest(l, c.p)[1] for l in m.lanes[road]) > 2.4:
            continue
        if min(closest(l, target)[1] for l in m.lanes[out]) > 3.0:
            continue
        if {road, gate, exit_road, out} & getattr(c, "occupied", set()):
            continue
        path = local_arc(m, c, geom, target)
        if path is None:
            continue
        path = turn_target(m, c, path, 0, target)
        if (path is None or not hasattr(path, "turn") or max(path.k) > c.par["curvature"]
                or dist(path.xy[-1], target) > 2.92):
            continue
        # 再按后轴切线检查车头向弯外扫出的部分。
        rear = c.par["rear"]
        if len(m.boundaries.hits(path.xy + rear * path.u, path.u, c.dim, 0.15)[0]):
            continue
        options.append((estimate(m, SpeedMap(m), path).seconds + CFG["turn_green_s"] / 2, path))
    return min(options, key=lambda item: item[0], default=None)


def turn_candidate(m, c, band, target=None):
    if not CFG["allow_patrol_uturn"] or c.cargo or c.rev or c.stale or not c.path or band is None:
        return None
    speeds = SpeedMap(m)
    direct = estimate(m, speeds, c.path).seconds
    used = c.path.s[c.idx] / max(0.1, c.path.s[-1])
    # 把已行驶部分扣除，避免在临近路口时高估原路线。
    budget = (1 - used) * direct + CFG["queue_delay_s"]
    candidates = []
    for geom in open_turns(m, band, c):
        p = local_arc(m, c, geom, target)
        if p:
            seconds = estimate(m, speeds, p).seconds + CFG["turn_green_s"] * 0.5
            if seconds < budget:
                candidates.append((seconds, p, budget))
    return min(candidates, key=lambda x: x[0]) if candidates else None


def conflict(c, objects, turn):
    """入弯前按进入、扫过和回正三个阶段检查移动障碍和车队。"""
    p = c.path
    _, start, end, _ = turn
    lo, hi = p.s.searchsorted([start, end])
    xy = p.xy[lo:hi:3]
    if not len(xy):
        return True
    for obj in objects:
        if obj.key == c.id or dist(obj.p, c.p) > 70:
            continue
        if norm(obj.vel) < 0.1 and obj.kind in ("cone", "fence", "guardrail"):
            continue
        radius = 0.5 * (norm(c.dim) + np.hypot(obj.length, obj.width)) + 0.55
        if (getattr(c, "dual", False) and norm(obj.vel) < .15 and hasattr(p, "turn")
                and not c.rev and turn == p.turn):
            # 别的进口停止线后的车常在外接圆内。逐点检查车身矩形及跟踪余量，
            # 只有四个分离轴都重叠时才等待。对已起步的车保留下面的预测。
            axis = p.u[lo:hi:3]
            normal = np.column_stack((-axis[:, 1], axis[:, 0]))
            du = obj.direction
            dv = left(du)
            ca, sa = np.abs(axis @ du), np.abs(axis @ dv)
            a, b = .5 * c.dim[0], .5 * c.dim[1]
            length, width = obj.length / 2, obj.width / 2
            pad = .85 + abs(c.offset) + 4 * norm(obj.vel)
            delta = obj.p - xy
            overlap = np.abs(np.sum(delta * axis, axis=1)) <= a + length*ca + width*sa + pad
            overlap &= np.abs(np.sum(delta * normal, axis=1)) <= b + length*sa + width*ca + pad
            overlap &= np.abs(delta @ du) <= length + a*ca + b*sa + pad
            overlap &= np.abs(delta @ dv) <= width + a*sa + b*ca + pad
            if overlap.any():
                return True
            continue
        # 对过路来车做短时预测。视野之外仍由每帧碰撞保护把关。
        for dt in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
            if closest(xy, obj.p + obj.vel * dt)[1] < radius:
                return True
    return False
