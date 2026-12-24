"""运输车进场、授权环岛轨迹和泊位接近。只使用本局有向车道、停止线和泊位姿态。"""

from copy import copy
from dataclasses import dataclass
from math import atan2, radians

import numpy as np

from core.world import CFG, dist, left, norm, pos, unit
from planning.local_planner import smooth
from planning.topology import Path, closest, directions


def stop(arm):
    return np.mean([pos(v) for v in arm.stop_line], axis=0)


def axis(m, arm):
    return directions(m.lanes[arm.inbound_road_id][0])[0]


def approach_point(m, c, arm):
    return stop(arm) - axis(m, arm) * (c.dim[0] * 0.5 + 0.72)


def exit_point(m, arm):
    lane = m.lanes[arm.exit_road_id][0]
    return (lane[0] + lane[-1]) * 0.5


def projected(c, point, heading):
    v = copy(c)
    v.p = point.copy()
    v.u = heading.copy()
    v.v = 0.0
    v.occupied = set()
    v.banned = {}
    v.rear = v.p - v.par["rear"] * v.u
    return v


def passage(m, c, arm):
    """两段右转切弧与一段逆时针环道相切。起终点位于本进口和指定对侧出口。"""
    if not c.cargo:
        return None
    n = -axis(m, arm)
    t = left(n)
    center = m.center
    first = arm.inbound_road_id
    last = arm.exit_road_id
    seq = [first]
    for _ in range(5):
        if last in m.edges[seq[-1]]:
            seq.append(last)
            break
        link = next((k for k in m.edges[seq[-1]] if k in m.round and k not in seq), None)
        if link is None:
            return None
        seq.append(link)
    if seq[-1] != last or set(seq) & m.closed:
        return None
    z = exit_point(m, arm)
    entry = m.lanes[first][0][-1]
    lateral = float((entry - center) @ t)
    if lateral < 0.1 or abs((z - center) @ t - lateral) > 0.5:
        return None
    lanes = m.lanes[seq[1]]
    rings = sorted(dist(l[0], center) for l in lanes)
    width = rings[1] - rings[0] if len(rings) > 1 else 3.5
    inner = rings[0] - width * 0.5
    outer = rings[-1] + width * 0.5
    radius = 1.105 / c.par["curvature"]
    # 车头直行穿过入口开口后再起弯，按实际道路宽度生成切点。
    a = outer - 0.42
    rho = np.hypot(a, lateral + radius) - radius
    if not inner + c.dim[1] / 2 + 0.6 < rho < outer - c.dim[1] / 2 - 0.6:
        return None
    phi = atan2(lateral + radius, a)
    theta = np.linspace(0, np.pi / 2 - phi, 48)
    start = center + a * n + lateral * t
    entry_arc = start - radius * np.sin(theta)[:, None] * n + radius * (1 - np.cos(theta))[:, None] * t
    arc = np.linspace(phi, np.pi - phi, 130)
    circle = center + rho * (np.cos(arc)[:, None] * n + np.sin(arc)[:, None] * t)
    outgoing = entry_arc[::-1].copy()
    outgoing -= 2 * ((outgoing - center) @ n)[:, None] * n
    end = z - 0.22 * n
    if dist(c.p, start) < 0.3 or (c.p - start) @ n <= 0:
        return None
    p = Path(np.vstack([c.p, entry_arc, circle[1:-1], outgoing, end]), seq)
    p.slow = [(0.0, float(p.s[-1]))]
    if m.boundaries.profile(p, c):
        return None
    return p


def offset_gate(m, c, p):
    """急弯后紧接锥桶时，按可达转弯半径生成一对相切的反向圆弧。"""
    for r in p.roads:
        if not 80.0 < m.angles[r] < 100.0:
            continue
        lane = m.lanes[r][0]
        a, b = np.rint(directions(lane)[[0, -1]])
        if left(a) @ b < 0.98:
            continue
        v = lane[0] + a * ((lane[-1] - lane[0]) @ a)
        cone = next((z for z in m.gates if 19.5 < (z - v) @ b < 23.0 and abs((z - v) @ a) < 0.4), None)
        if cone is None:
            continue
        j = closest(p.xy, cone)[0]
        lateral = -(p.xy[j] - v) @ a
        if not 2.5 < lateral < 3.6:
            continue
        radius = 1.0584 / c.par["curvature"]
        counter = 1.08 / c.par["curvature"]
        outward = -0.25
        ang = np.arccos(1.0 - (outward + lateral) / (radius + counter))
        alpha = np.linspace(0, np.pi / 2 + ang, 80)[:, None]
        beta = np.linspace(ang, 0, 32)[:, None]
        lead = 1.13
        t = v + (outward - radius) * a - lead * b
        arc = t + radius * (np.sin(alpha) * a + (1 - np.cos(alpha)) * b)
        center = arc[-1] + counter * (np.cos(ang) * a + np.sin(ang) * b)
        back = center - counter * (np.cos(beta) * a + np.sin(beta) * b)
        i = closest(p.xy, t + lead * b - 9.0 * a)[0]
        if j <= i or (p.xy[j] - back[-1]) @ b < 0.2:
            continue
        f = np.linspace(0, 1, 45, endpoint=False)[:, None]
        line = p.xy[i] + (t + lead * b - p.xy[i]) * f - lead * b * smooth(f)
        q = rebuild(p, np.vstack([p.xy[:i], line, arc, back[1:], p.xy[j:]]))
        p = q
    return p


def swept_bends(m, c, p):
    """后轴跟踪弯道时，车头会向弯外扫。用后轴切线预报并把风险段向弯内微调。"""
    rear = c.par["rear"]
    idx = p.s.searchsorted(np.maximum(0.0, p.s - rear - 0.15))
    curved = np.flatnonzero(p.k > 0.055)
    if not len(curved):
        return p
    j = idx[curved]
    # 大曲率转弯时后轴跟踪存在滞后，车头扫过的范围大于中心线切线预测。
    pad = 0.18
    if getattr(c, "dual", False) and c.cargo:
        pad = 0.46
    risk, _ = m.boundaries.hits(p.xy[j] + rear * p.u[j], p.u[j], c.dim, pad)
    if not len(risk):
        return p
    xy = p.xy.copy()
    for cluster in np.split(curved[risk], np.flatnonzero(np.diff(curved[risk]) > 25) + 1):
        mid = int(np.median(cluster))
        start = max(0, mid - 25)
        end = min(len(p.s) - 1, mid + 25)
        inward = p.u[end] - p.u[start]
        if norm(inward) < 0.25:
            continue
        inward /= norm(inward)
        delta = p.s - p.s[mid]
        scale = smooth((delta + 19.0) / 12.0) * smooth((18.0 - delta) / 12.0)
        section = np.abs(delta) < 21
        for offset in (0.36, 0.52, 0.68):
            proposal = xy + scale[:, None] * inward * offset
            axis = directions(proposal)
            if len(m.boundaries.hits(proposal[section], axis[section], c.dim, 0.14)[0]):
                continue
            j = idx[section]
            if pad > 0.18:
                # 只接受转向能力足够且原风险点净空确有改善的轨迹。
                rot = np.unwrap(np.arctan2(axis[:, 1], axis[:, 0]))
                change = np.abs(rot[14:] - rot[:-14]) / 4.2
                if np.max(change[section[7:-7]], initial=0) > c.par["curvature"] * 1.02:
                    continue
                z = idx[cluster]
                if len(m.boundaries.hits(proposal[z] + rear * axis[z], axis[z], c.dim, pad)[0]):
                    continue
            if len(m.boundaries.hits(proposal[j] + rear * axis[j], axis[j], c.dim, 0.16)[0]):
                continue
            xy = proposal
            break
    out = rebuild(p, xy)
    return out if clear(m, c, out) else p


def adjust_bends(m, c, p):
    """先检查有向图轨迹。窄口合流提前对齐，内侧车角有风险时平移转弯切点。"""
    p = offset_gate(m, c, p)
    if not m.boundaries.profile(p, c):
        return swept_bends(m, c, p)
    xy = p.xy.copy()
    for r in p.roads:
        if not 78 < m.angles[r] < 102:
            continue
        lane = m.lanes[r][0]
        a, b = np.rint(directions(lane)[[0, -1]])
        vertex = lane[0] + a * ((lane[-1] - lane[0]) @ a)
        i, d = closest(xy, vertex)
        if d > 11.0 or not any(abs(s - p.s[i]) < 29 for s, _ in p.line_hits):
            continue
        where = np.abs(p.s - p.s[i]) < 29.0
        if not len(m.boundaries.hits(xy[where], directions(xy)[where], c.dim)[0]):
            continue
        if left(a) @ b < 0:
            # 转弯的两端均收窄时直接接相邻直段的同向切线，不在收窄口横移。
            lo = max(0, i - 95)
            hi = min(len(xy) - 1, i + 95)
            if xy[hi] @ b - xy[i] @ b < 15 or xy[i] @ a - xy[lo] @ a < 15:
                continue
            v = xy[lo] + a * ((xy[hi] - xy[lo]) @ a)
            for radius in (13.25, 12.25, 11.0, 10.0):
                start, _ = closest(xy, v - radius * a)
                end, _ = closest(xy, v + radius * b)
                if not lo < start < end < hi:
                    continue
                theta = np.linspace(0, np.pi / 2, end - start + 1)[:, None]
                patch = xy.copy()
                patch[start : end + 1] = v + radius * ((np.sin(theta) - 1) * a + (1 - np.cos(theta)) * b)
                patch[lo:start] = np.linspace(xy[lo], patch[start], start - lo, endpoint=False)
                patch[end : hi + 1] = np.linspace(patch[end], xy[hi], hi - end + 1)
                if not len(m.boundaries.hits(patch[where], directions(patch)[where], c.dim, 0.22)[0]):
                    xy = patch
                    break
        else:
            s = p.s - p.s[i]
            w = smooth((s + 18.75) / 11.2) * smooth((18.75 - s) / 11.2)
            for before, after in (
                (1.12, -0.2),
                (0.05, 0.82),
                (0.53, 0.53),
                (0.92, 0.24),
                (0.24, 0.92),
                (0.43, 0.43),
                (0.78, 0.0),
                (0.0, 0.78),
            ):
                patch = xy + w[:, None] * (after * a - before * b)
                if not len(m.boundaries.hits(patch[where], directions(patch)[where], c.dim, 0.23)[0]):
                    xy = patch
                    break
    return swept_bends(m, c, rebuild(p, xy))


def rebuild(p, xy):
    q = Path(xy, p.roads, [(k, p.stop_geometry[k][2]) for k, _ in p.lights])
    # 合流修正后，交点可能落在原短停止线的延长线上。仍然必须遵守原进口信号。
    for k, s in p.lights:
        if k in q.stop_geometry:
            continue
        mid, n, pts = p.stop_geometry[k]
        idx = closest(q.xy, p.at(s))[0]
        local = np.arange(max(0, idx - 36), min(len(q.xy), idx + 37))
        i = local[np.argmin(np.abs((q.xy[local] - mid) @ n))]
        q.lights.append((k, float(q.s[i])))
        q.stop_geometry[k] = (mid, n, pts)
    q.lights.sort(key=lambda e: e[1])
    q.slow = [(q.s[closest(q.xy, p.at(s))[0]], h) for s, h in p.slow]
    return q


def clear(m, c, p):
    if p is None or m.boundaries.profile(p, c) or set(p.roads) & m.closed:
        return False
    # 额外校验已知静态物体的有向包围盒，包括窄口两侧的锥桶。
    for o in m.fixed:
        z = pos(o.position)
        if closest(p.xy, z)[1] > max(8.0, o.length_m + o.width_m):
            continue
        f = unit(-radians(o.orientation_degrees.z))
        n = left(f)
        d = p.xy - z
        ca = np.abs(p.u @ f)
        sn = np.abs(p.u @ n)
        a, b = c.dim[0] / 2, c.dim[1] / 2
        x, y = o.length_m / 2, o.width_m / 2
        risk = (np.abs(d @ f) < x + ca * a + sn * b + 0.18) & (
            np.abs(d @ n) < y + sn * a + ca * b + 0.18
        )
        risk &= np.abs(np.sum(d * p.u, axis=1)) < a + x * ca + y * sn + 0.18
        risk &= np.abs(d[:, 0] * p.u[:, 1] - d[:, 1] * p.u[:, 0]) < b + y * ca + x * sn + 0.18
        if np.any(risk):
            return False
    return True


@dataclass
class Bay:
    id: str
    q: np.ndarray
    u: np.ndarray
    length: float
    width: float
    approach: str

    @classmethod
    def from_object(cls, m, obj):
        if not obj.position or obj.length_m <= 0 or obj.width_m <= 0:
            return None
        u = unit(
            -radians(obj.orientation.z) if obj.orientation_unit != "radians" else -obj.orientation.z
        )
        q = pos(obj.position)
        candidates = []
        for r, ll in m.lanes.items():
            if m.edges[r] or r in m.avoid or m.angles[r] > 5:
                continue
            for lane in ll:
                diff = q - lane[-1]
                if norm(diff) < 10 and directions(lane)[-1] @ u > 0.98 and diff @ u >= -1:
                    candidates.append((norm(diff), r))
        if not candidates:
            # 泊位也可能位于贯通直路旁。要求与行驶方向一致，且两端和路口有足够距离。
            blocked = m.stop | m.prohibit | m.checkpoint_roads | m.closed
            for r, index, j, d in m.nearest(q, u, cut=4.5, extra=blocked, n=8):
                lane, heading = m.data[r][index]
                if m.angles[r] > 5 or heading[j] @ u < 0.997:
                    continue
                if (q - lane[0]) @ u < 15 or (lane[-1] - q) @ u < obj.length_m / 2 + 1:
                    continue
                candidates.append((d, r))
        if not candidates:
            return None
        return cls(obj.object_id, q, u, obj.length_m, obj.width_m, min(candidates)[1])

    def target(self, m):
        lanes = m.lanes[self.approach]
        lane = min(lanes, key=lambda l: closest(l, self.q)[1])
        return lane[closest(lane, self.q)[0]]

    def error(self, c):
        d = c.p - self.q
        cos = float(c.u @ self.u)
        sin = float(c.u @ left(self.u))
        return float(d @ self.u), float(d @ left(self.u)), float(np.degrees(atan2(sin, cos)))

    def fits(self, c):
        along, side, yaw = self.error(c)
        cos = abs(c.u @ self.u)
        sin = abs(c.u @ left(self.u))
        a, b = c.dim
        return bool(
            abs(yaw) < 4.0
            and 2 * abs(along) + a * cos + b * sin < self.length - 0.025
            and 2 * abs(side) + b * cos + a * sin < self.width - 0.025
        )

    def realign(self, m, c):
        # 退到泊位通道内，再由 finish 生成新的进场曲线，保留原航向的末段直线。
        length = float((self.q - c.p) @ self.u)
        if length < 12 or c.u @ self.u < 0.98:
            return None
        return self.finish(m, c, Path([c.p, c.p + length * self.u]))

    def retreat(self, m, c):
        # 直退可能触及后方弯道边线。反向轨迹两端与实测车身和通道相切。
        x, y, _ = self.error(c)
        n = left(self.u)
        s = np.linspace(0, 14.5 + x, 72)[:, None]
        t = np.minimum(1.0, s / 9.5)
        heading = -float(c.u @ n) / max(0.1, float(c.u @ self.u))
        for side in (y, 0.0, -0.45, 0.45, -0.72, 0.72):
            shift = (side - y) * smooth(t) + s * heading * (1.0 - t) ** 2
            p = Path(c.p - s * self.u + shift * n)
            if np.max(p.k) > c.par["curvature"] * 0.98 or not clear(m, c, p):
                continue
            end = projected(c, p.xy[-1] + self.u * CFG["arrival"], self.u)
            if self.realign(m, end):
                return p
        return None

    def finish(self, m, c, p):
        # 在直道开口处完成横移，最后保留直线段以稳定航向，制动预留量与控制器相同。
        if p is None:
            return None
        z = self.q + self.u * CFG["arrival"]
        lateral = left(self.u)
        for reach in (22.0, 20.0, 24.0, 18.0):
            i, _ = closest(p.xy, z - reach * self.u)
            d = z - p.xy[i]
            if p.u[i] @ self.u < 0.997 or d @ self.u < 12.0 or abs(d @ lateral) > 6:
                continue
            x = np.linspace(0.0, d @ self.u, 100)[:, None]
            for lead in (4.5, 3.5, 5.5):
                t = np.clip(x / (d @ self.u - lead), 0, 1)
                tail = p.xy[i] + x * self.u + smooth(t) * (d @ lateral) * lateral
                out = rebuild(p, np.vstack([p.xy[:i], tail]))
                if clear(m, c, out):
                    out.slow.append((out.s[-1], 6.0))
                    return out
        return None


def open_corner(m, c, p):
    """护栏出口右转后紧接偏置锥桶。延后转正，从虚线侧通过窄口再平滑汇入。"""
    if c.cargo or not p or len(p.roads) < 4 or set(p.roads) & (m.closed | m.prohibit):
        return None
    turn, mouth, narrow = p.roads[1:4]
    if (turn not in p.stop_geometry or not 78 < m.angles[turn] < 100
            or len(m.lanes[mouth]) != 2 or len(m.lanes[narrow]) != 1):
        return None
    lane = m.lanes[turn][0]
    u, v = np.rint(directions(lane)[[0, -1]])
    if left(u) @ v > -.98 or c.u @ u < .97:
        return None
    cone = next((q for q in m.gates if 2.5 < (q - lane[-1]) @ u < 4.
                 and 2. < (q - lane[-1]) @ v < 5.), None)
    if cone is None:
        return None

    # 前车角越过停止线之前就进入缓弧。通过锥桶后让车尾完全驶离再并回。
    radius = 14.65
    shift = 3.26
    bend = lane[0] + ((cone - lane[0]) @ u + shift) * u
    start = bend - radius * u
    reach = (start - c.p) @ u
    if reach < 7.:
        return None
    t = np.linspace(0., 1., 90)[:, None]
    line = c.p + reach * t * u + ((start - c.p) @ v) * smooth(t * max(1., reach / 19.)) * v
    theta = np.linspace(0., np.pi / 2, 121)[:, None]
    arc = start + radius * (np.sin(theta) * u + (1. - np.cos(theta)) * v)
    enter = cone + 4.8 * v + shift * u
    j, d = closest(p.xy, cone + 21.8 * v)
    delta = p.xy[j] - enter
    if d > .65 or p.u[j] @ v < .997 or (enter - arc[-1]) @ v < 1.:
        return None
    merge = enter + (delta @ v) * t * v + (delta @ u) * smooth(t) * u
    q = rebuild(p, np.vstack([line, arc[1:], merge, p.xy[j+1:]]))
    if (max(q.k) > .97 * c.par["curvature"] or set(q.stop_geometry) != set(p.stop_geometry)
            or not clear(m, c, q)):
        return None

    # 同时检查路径中心与后轴跟踪时车头向外扫过的完整轮廓。
    swept = copy(q)
    swept.xy = q.xy + c.par["rear"] * q.u
    swept.line_dimensions = None
    if (not clear(m, c, swept)
            or any(len(m.boundaries.hits(r.xy, r.u, c.dim, .20)[0]) for r in (q, swept))):
        return None
    # 保存停止线与整车并回本车道的位置，供右转前的动态净空判断使用。
    q.corner_gate = (turn, float(q.s[closest(q.xy, p.xy[j])[0]]))
    q.slow.append((float(q.s[closest(q.xy, cone)[0]]), 1.15))
    return q
