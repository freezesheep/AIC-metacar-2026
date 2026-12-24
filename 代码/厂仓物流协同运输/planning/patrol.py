"""信号车专用的扫码黄标接近、巡逻车让行和必经点通行规划。"""

import numpy as np

from core.world import CFG, dist, left, norm, pos
from planning.cargo import clear, open_corner
from planning.local_planner import make_path, smooth
from planning.topology import Path, closest


# 除起步和短移，还要检查停稳后同向来车是否仍会追上。
PARK_TIMES = np.arange(0., 8.01, .15)


def parking_overlap(c, obj, length=0., sign=1):
    """分别按偏慢和偏快的低速响应计算本车纵向范围，每帧再用实测速度校验。"""
    t = PARK_TIMES
    delta = obj.p - c.p
    side = left(c.u)
    ca, sa = abs(obj.direction @ c.u), abs(obj.direction @ side)
    a = (c.dim[0] + obj.length * ca + obj.width * sa) / 2
    b = (c.dim[1] + obj.length * sa + obj.width * ca) / 2
    vx, vy = obj.vel @ c.u, obj.vel @ side
    x = sign * (delta @ c.u + vx * t)
    y = delta @ side + vy * t
    margin = a + .35 + abs(vx) * .075
    low = high = 0.
    if length > 0:
        v = min(1.8, max(0., sign*c.v))
        elapsed = np.maximum(t - max(.0, .3 - v*.3), 0.)
        ramp = np.minimum(elapsed, (1.8 - v) / 1.4)
        low = np.minimum(max(0., length - .65),
                         v*ramp + .7*ramp**2 + 1.8*(elapsed - ramp))
        high = np.minimum(length + .1, 2.1 * t)
    return ((np.abs(y) <= b + .32 + abs(vy) * .075)
            & (x >= low - margin) & (x <= high + margin))


def _on_sweep(xy, axis, dim, q, u, size):
    """用两车的纵横轴校验轨迹上的车身和停驻车身，避免把平行邻道一起封死。"""
    delta = xy - q
    a, b = dim[0]/2, dim[1]/2
    x, y = size[0]/2, size[1]/2
    ca = np.abs(axis @ u)
    sa = np.abs(axis @ left(u))
    margin = .48
    return bool(np.any(
        (np.abs(delta @ u) < x + a*ca + b*sa + margin)
        & (np.abs(delta @ left(u)) < y + b*ca + a*sa + margin)
        & (np.abs(np.sum(delta*axis, axis=1)) < a + x*ca + y*sa + margin)
        & (np.abs(delta[:, 0]*axis[:, 1] - delta[:, 1]*axis[:, 0]) < b + y*ca + x*sa + margin)
    ))


def _blocks_freight(m, c, q, u, reserved, haul):
    """已有运输轨迹按真实车身判断。尚未公开泊位时只检查已预约的必经出口。"""
    pending = set(reserved)
    for dim, path in haul:
        if _on_sweep(path.xy, path.u, dim, q, u, c.dim):
            return True
        pending.difference_update(path.roads)
    if not pending:
        return False
    return any(_on_sweep(xy, axis, (t.length_m, t.width_m), q, u, c.dim)
               for t in m.scene.vehicles if t.role == "Cargo"
               for rid in pending for xy, axis in m.data.get(rid, ()))


def parking_obstructs(m, c, reserved=(), haul=()):
    return _blocks_freight(m, c, c.p, c.u, reserved, haul)


def _parking_ok(m, c, q, u, rid, lane, reserved, memory, haul):
    """选较长直路的内部，避开路口连接段、会车窄口、运输车扫掠区和历史车流。"""
    # 无来向道路的起点可以原地驻车，不必向前挪出站位。
    rear_gap = c.dim[0]/2 + (2 if m.roads[rid].predecessor_ids else .25)
    if (rid in reserved or rid in m.stop or m.angles[rid] > 5 or m.length[rid] < 18
            or dist(q, m.center) < 35
            or (q-lane[0]) @ u < rear_gap or (lane[-1]-q) @ u < c.dim[0]/2 + 2
            or any(dist(q, z) < 14 for z in m.gates)):
        return False
    if memory is not None and memory.parking_risk(c, q, u):
        return False
    return not _blocks_freight(m, c, q, u, reserved, haul)


def parking_pullout(m, c, traffic, reserved=(), memory=None, marker=None, haul=()):
    """收尾前仅为不适合驻车的非扫码车寻找最近落点。最多跨一个无灯分岔。"""
    if (c.cargo or c.scan_parked or c.patrol_finished or c.stale or abs(c.v) >= .12
            or c.pose_age > .22 or c.sensor_age > .30):
        return None
    blocked = m.closed | m.prohibit | m.avoid | m.stop
    near = m.nearest(c.p, c.u, 1.65, blocked, n=1)
    if not near:
        return None
    start = near[0]
    rid, index = start[:2]
    lane = m.lanes[rid][index]
    if _parking_ok(m, c, c.p, c.u, rid, lane, reserved, memory, haul):
        return None
    if (rid not in reserved and m.angles[rid] < 3 and c.u @ m.data[rid][index][1][0] > .997):
        # 靠近停止线或窄口但仍在直段，允许在本车道内短倒；退路须全程可见且没有来车。
        nearby = [o for o in traffic if o.key != c.id and dist(c.p, o.p) < 55]
        for length in (3.6, 5.4, 7.2):
            q = c.p - length*c.u
            if (not _parking_ok(m, c, q, c.u, rid, lane, reserved, memory, haul)
                    or marker is not None and dist(q, marker) < 17
                    or any(parking_overlap(c, o, length, -1).any() for o in nearby)):
                continue
            p = Path([c.p, q], [rid])
            if clear(m, c, p) and not len(m.boundaries.hits(p.xy, p.u, c.dim, .2)[0]):
                return p, True
    # 从当前道路沿有向边向前枚举，路口内不倒车，不因找停车位穿过灯控或绕街区。
    blocked = blocked | set(c.banned) | set(getattr(c, "occupied", ())) | set(reserved)
    paths = [([rid], -dist(c.p, lane[0]))]
    choices = []
    while paths:
        seq, before = paths.pop()
        r = seq[-1]
        if m.angles[r] <= 5 and m.length[r] >= 18 and r not in reserved:
            for i, line in enumerate(m.lanes[r]):
                if r == rid and i != index:
                    continue
                for j in range(0, len(line), 6):
                    length = before + dist(line[j], line[0])
                    if not 3.5 < length < 65:
                        continue
                    if marker is not None and dist(line[j], marker) < 17:
                        continue
                    choices.append((length, seq, i, j))
        after = before + m.length[r]
        if after < 59 and len(seq) < 6 and (r == rid or m.length[r] < 30):
            for nxt in m.edges[r]:
                if (nxt in m.lanes and nxt not in blocked and nxt not in seq
                        and m.turns(seq + [nxt]) <= 1):
                    paths.append((seq + [nxt], after))
    for length, seq, i, j in sorted(choices):
        r = seq[-1]
        line, u = m.data[r][i]
        if not _parking_ok(m, c, line[j], u[j], r, line, reserved, memory, haul):
            continue
        p = make_path(m, c, (length, seq, start, (r, i, j, 0.)))
        if (p.lights or c.u @ p.u[0] < .985 or max(p.k) > c.par["curvature"]
                or p.s[-1] > 65 or not clear(m, c, p)
                or len(m.boundaries.hits(p.xy, p.u, c.dim, .2)[0])):
            continue
        if memory is not None and memory.route_cost(c, p) >= 22:
            continue
        if any(o.key != c.id and _on_sweep(p.xy, p.u, c.dim, o.p, o.direction, (o.length, o.width))
               for o in traffic if dist(c.p, o.p) < p.s[-1] + 8):
            continue
        return p, False
    return None


def park_maneuver(m, c, traffic, reserved=(), memory=None, haul=()):
    """驻车后只响应向本车收敛、预计进入车身范围的运动目标。"""
    if (c.cargo or c.stale or abs(c.v) >= .12 or c.pose_age > .22 or c.sensor_age > .30
            or dist(c.p, m.center) < 32):
        return None
    nearby = [o for o in traffic if o.key != c.id and dist(c.p, o.p) <= 55]
    threat = None
    first = len(PARK_TIMES)
    for obj in nearby:
        if norm(obj.vel) < .35 or (obj.p - c.p) @ obj.vel >= 0:
            continue
        hit = np.flatnonzero(parking_overlap(c, obj))
        if len(hit) and hit[0] < first:
            first, threat = int(hit[0]), obj.key
    if threat is None or PARK_TIMES[first] > 4.2:
        return None
    lane = m.nearest(c.p, c.u, 1.35, n=1)
    if not lane:
        return None
    rid, index = lane[0][:2]
    if rid in m.closed | m.prohibit | m.stop | m.avoid or m.angles[rid] > 3:
        return None
    xy, headings = m.data[rid][index]
    if c.u @ headings[0] < .997:
        return None
    # 仅作同车道短移。按起步延迟和低速轨迹检查整个让行过程，不能避前车又碰后车。
    for length in (3.6, 5.4, 7.2):
        for sign in (1, -1):
            end = c.p + sign * length * c.u
            if not _parking_ok(m, c, end, c.u, rid, xy, reserved, memory, haul):
                continue
            if any(parking_overlap(c, obj, length, sign).any() for obj in nearby):
                continue
            p = Path([c.p, end], [rid])
            if (not clear(m, c, p) or len(m.boundaries.hits(p.xy, p.u, c.dim, .2)[0])
                    or any(closest(p.xy, z)[1] < c.dim[0]/2 + 2 for z in m.lines.values())):
                continue
            p.parking_threat = threat
            return p, sign < 0
    return None


def vacate_lane(m, c, trucks, marker):
    """仅在同一直路内前移或后退让出窄口。不得穿越路口、停止线、封路或实线。"""
    roads = m.nearest(c.p, c.u, 1.2, m.stop | m.prohibit | m.closed, n=1)
    if not roads or c.cargo or abs(c.v) > 0.10:
        return None
    rid, index, _, _ = roads[0]
    lane, u = m.data[rid][index]
    if m.angles[rid] > 3 or c.u @ u[0] < 0.998:
        return None
    for distance in (7.0, 10.0, 14.0, 17.0, 20.0):
        for sign in (1, -1):
            q = c.p + c.u * (distance * sign)
            if marker is not None and dist(q, marker) < 16.5:
                continue
            if min((q - lane[0]) @ u[0], (lane[-1] - q) @ u[-1]) < c.dim[0] / 2 + 2:
                continue
            if any(closest(t.path.xy[t.idx :], q)[1] < 3.4 for t in trucks):
                continue
            p = Path([c.p, q], [rid])
            if clear(m, c, p):
                return p, sign < 0
    return None


def freight_stage(m, c):
    """运输车沿自己的横路直行，在外侧路口前的长直路预备。"""
    lanes = []
    for rid, ll in m.lanes.items():
        if rid in m.avoid | m.prohibit | m.stop or m.length[rid] < 38 or m.angles[rid] > 6:
            continue
        for lane in ll:
            z = lane[int(0.67 * len(lane))]
            if abs((z - c.p) @ left(c.u)) > 1.5 or (lane[-1] - lane[0]) @ c.u < 35:
                continue
            # 将靠近 O 的最后一个街区留给通行和绕行，不封住单车道。
            if (z - c.p) @ c.u > 35 and (m.checkpoint is None or (m.checkpoint - z) @ c.u > 90):
                lanes.append((float((z - c.p) @ c.u), rid, z))
    for _, rid, z in sorted(lanes, reverse=True, key=lambda row: row[0]):
        res = m.search(c, z, 2.0, goalroad=rid)
        if not res or m.turns(res[1]):
            continue
        p = make_path(m, c, res)
        if not m.boundaries.profile(p, c) and (
            m.checkpoint is None or closest(p.xy, m.checkpoint)[1] > 20
        ):
            return p
    return None


def exit_access(m, c, access, full):
    if c.cargo or not access or full is None or m.closed.intersection(full.roads):
        return None
    j, d = closest(full.xy, c.p)
    if d > 2.2 or j < 12 or c.u @ full.u[j] > -0.83:
        return None
    points = full.xy[: j + 1][::-1].copy()
    along = full.s[j] - full.s[: j + 1][::-1]
    points += (1.0 - smooth(along / 11.0))[:, None] * (c.p - points[0])
    path = Path(points, access.chain)
    return path if access.valid(m, c, path) else None


def checkpoint_path(m, c):
    """经过 O 再驶离路口。由平台 checkpoint_reached 事件验收。"""
    if c.cargo or m.checkpoint is None:
        return None
    z = m.checkpoint
    banned = set(c.banned)
    for _ in range(4):
        result = m.search(c, z, 3.0, ban=banned)
        if not result:
            return None
        lane = m.lanes[result[3][0]][result[3][1]]
        u = lane[-1] - lane[0]
        beyond = m.search(c, z + 12.0 * u / max(norm(u), 0.01), 3.0, ban=banned)
        if not beyond:
            return None
        p = make_path(m, c, beyond)
        if getattr(c, "dual", False):
            p = open_corner(m, c, p) or p
        idx, gap = closest(p.xy, z)
        hits = m.boundaries.profile(p, c)
        if gap <= 2.35 and not hits:
            p.slow.append((p.s[idx], 3.0))
            return p
        rid = hits[0][1][0] if hits else result[3][0]
        seq = beyond[1]
        last = seq.index(rid) if rid in seq else len(seq) - 1
        turn = next(
            (r for r in reversed(seq[1 : last + 1]) if m.angles[r] > 40 and r not in banned), None
        )
        if not turn:
            return None
        banned.add(turn)
    return None


def scan_corridor(m, c, q):
    """从 C 的开放横路沿原车道倒入黄标一侧。绝不把围挡所在道路用作穿行捷径。"""
    if c.cargo or q is None or dist(c.p, q) < 3.0:
        return None
    delta = q - c.p
    axis = np.zeros(2)
    i = int(np.argmax(abs(delta)))
    axis[i] = np.sign(delta[i])
    n = left(axis)
    length = delta @ axis
    if length > 100 or abs(delta @ n) > 3.0 or abs(axis @ c.u) < 0.96:
        return None
    # 只取同向且共线的车道，临时允许围挡之前、与扫码点相连的短段。
    rev = axis @ c.u < 0
    heading = -axis if rev else axis
    lanes = []
    for rid, ll in m.lanes.items():
        if rid in m.prohibit | m.closed | m.stop or m.angles[rid] > 5:
            continue
        for lane in ll:
            a, b = lane[0], lane[-1]
            if (b - a) @ heading < 0.98 * norm(b - a) or abs((a - c.p) @ n) > 2.4:
                continue
            start, end = sorted(((a - c.p) @ axis, (b - c.p) @ axis))
            if start > length or end < 0:
                continue
            lanes.append((start, end, rid))
    roads = []
    cover = 0.0
    for start, end, rid in sorted(lanes):
        if start > cover + 0.6 or end <= cover:
            continue
        if roads:
            src, dst = (rid, roads[-1]) if rev else (roads[-1], rid)
            if dst not in m.edges[src]:
                continue
        cover = end
        roads.append(rid)
        if cover >= length:
            break
    if cover < length - 0.2 or not roads:
        return None
    # 路障前的锥桶是不可穿越的截面，车身与围挡保持充分距离。
    for obj in m.fixed:
        z = pos(obj.position) - c.p
        if (
            abs(z @ n) < 5.0
            and -1 < z @ axis < length + 5.0
            and (obj.category in ("guardrail", "fence") or z @ axis > length - 12)
        ):
            return None
    s = np.linspace(0, length, int(length / 0.25) + 2)
    # 等待点以前保持本车道，避开对向两轮车。进入黄标时只修正超出 1.25 米的横差。
    shift = float(delta @ n) - np.clip(delta @ n, -1.25, 1.25)
    xy = (
        c.p
        + s[:, None] * axis
        + smooth((s - max(0.0, length - 18.0)) / min(length, 18.0))[:, None] * shift * n
    )
    p = Path(xy, roads)
    if m.boundaries.profile(p, c):
        return None
    if any(closest(p.xy, z)[1] < 24.0 for z in m.fences):
        return None
    if any(closest(p.xy, z)[1] < 2.65 for z in m.gates):
        return None
    if length > 21.0:
        j = int(p.s.searchsorted(length - 18.6))
        return Path(p.xy[: j + 1], roads), rev, True
    return p, rev, False


def scan_window(sig, c):
    """从实时方位和切向速度估计巡逻车下一次抵达近侧通道的最早时间。"""
    if (
        not CFG["predict_scan"]
        or not sig.active
        or sig.moving is None
        or sig.motion is None
        or sig.marker is None
        or c.cargo
        or c.stale
        or c.sensor_age > 0.35
        or c.pose_age > 0.23
        or c.cycle_s > 0.30
    ):
        return None
    gap = dist(c.p, sig.marker)
    if not 16 < gap < 21:
        return None
    outward = (c.p - sig.marker) / gap
    if abs(outward @ c.u) < 0.975 or abs(c.offset) > 0.32:
        return None
    side = left(outward)
    delta = sig.moving - sig.marker
    r = norm(delta)
    v = norm(sig.motion)
    if not (8.6 < r < 16 and 1.0 < v < 3.45):
        return None
    normal = delta @ outward
    # 只在已经绕到背面、轨迹朝远侧或横穿远边时采用新窗口。其余情况等近侧通过。
    if normal > -6.8 or sig.motion @ outward > 0.55:
        return None
    cross = (delta @ outward) * (sig.motion @ side) - (delta @ side) * (sig.motion @ outward)
    if abs(cross) < 0.52 * r * v:
        return None
    theta = np.arctan2(delta @ side, normal)
    arc = (-np.sign(cross) * theta) % (2 * np.pi)
    # 近侧约 10 m。按小半径、较快巡逻车、较慢自车估计，计入两车长度、起步与感知延迟。
    earliest = (arc - 0.50) * 8.85 / max(2.98, v * 1.09)
    need = (gap - 9.25 + c.dim[0] / 2 + 1.85) / 2.05 + 0.9 + c.sensor_age + c.act_delay
    if earliest < need + 0.48:
        return None
    return {
        "phase": "远侧空隙",
        "available_s": round(float(earliest), 2),
        "need_s": round(float(need), 2),
    }


def crossing_clear(sig, c):
    """约 20 米宽的巡逻环线。等巡逻车通过近侧并向远侧驶离后再进入。"""
    if not sig.active or sig.marker is None or sig.moving is None or sig.motion is None:
        return False
    outward = (c.p - sig.marker) / max(0.1, dist(c.p, sig.marker))
    side = left(outward)
    delta = sig.moving - sig.marker
    normal = delta @ outward
    lateral = delta @ side
    if norm(sig.motion) < 0.15:
        return abs(lateral) > 7.0 and dist(c.p, sig.moving) > 10.0
    departing = normal > 6.0 and abs(lateral) > 5.0 and lateral * (sig.motion @ side) > 3.0
    turning = -2.0 < normal < 9.0 and abs(lateral) > 6.5 and sig.motion @ outward < -0.7
    return bool(departing or turning)


def return_route(m, c, home):
    # 出生道没有入边，沿返程车道驶入，末段平滑对准出生点。
    from planning.cargo import rebuild
    from planning.local_planner import blend
    ban = set(c.banned)
    for _ in range(6):
        result = m.search(c, home, 4.5, ban=ban)
        if not result:
            return None
        p = make_path(m, c, result)
        shift = home - p.xy[-1]
        if dist(p.xy[-1], home) > 0.35:
            span = min(16.0, float(p.s[-1]))
            if span < 11 or abs(shift @ p.u[-1]) > 1:
                return None
            p = rebuild(p, p.xy + smooth((p.s - p.s[-1] + span) / span)[:, None] * shift)
        limit = c.par["curvature"]
        if max(p.k) > limit:
            weight = np.zeros_like(p.s)
            for x in p.s[p.k > limit]:
                weight = np.maximum(weight, smooth((15 - np.abs(p.s-x)) / 8))
            for radius in (2.4, 3.2, 4.0):
                candidate = rebuild(p, p.xy + weight[:, None] * (blend(p.xy, radius)-p.xy))
                if max(candidate.k) <= limit and clear(m, c, candidate):
                    p = candidate
                    break
        if clear(m, c, p) and max(p.k) < limit * 1.02:
            p.slow.append((p.s[-1], 6.0))
            return p
        hits = m.boundaries.profile(p, c)
        z = p.at(hits[0][0]) if hits else p.xy[int(np.argmax(p.k))]
        bad = min((r for r in p.roads[1:-1] if m.angles[r] > 35),
                  key=lambda r: closest(m.lanes[r][0], z)[1], default=None)
        if not bad:
            break
        ban.add(bad)
    return None


def escape_scan(m, c, marker, home):
    # 扫描触发封路时本车在封路区内，沿原车道退出至开放端。
    from planning.cargo import projected
    if marker is None or dist(c.p, marker) > 20:
        return None
    for rid in sorted(m.closed):
        if rid not in m.data or m.angles[rid] > 3:
            continue
        for lane, axes in m.data[rid]:
            u = axes[0]
            if c.u @ u < 0.97 or closest(lane, c.p)[1] > 1.6:
                continue
            edge = min((lane[0], lane[-1]), key=lambda z: dist(z, c.p))
            reverse = (edge - c.p) @ u < 0
            direction = -u if reverse else u
            length = float((edge - c.p) @ direction)
            if not 0 < length < 22:
                continue
            for extra in ((37., 40., 34.) if reverse else (1., 3., 5.)):
                end = edge + extra * direction
                near = m.nearest(end, u, 0.9, m.stop | m.prohibit | m.closed, n=1)
                if not near:
                    continue
                s = np.linspace(0., length + extra, 160)
                xy = c.p + s[:, None] * direction + smooth(s / length)[:, None] * (
                    edge - c.p - length * direction)
                p = Path(xy, [near[0][0]])
                if not clear(m, c, p) or any(closest(p.xy, z)[1] < 6 for z in m.lines.values()):
                    continue
                if any(closest(p.xy, z)[1] < 12 for z in m.fences):
                    continue
                if return_route(m, projected(c, end, u), home):
                    return p, reverse
    return None
