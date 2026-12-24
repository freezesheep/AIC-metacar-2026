"""沿全局路径计算连续横移，在净空不足的断面减速。"""

import numpy as np

from core.world import norm, pos, unit
from planning.topology import Path, arclength, closest, directions, resample


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2 * x)


def blend(xy, radius=1.5):
    w = max(1, round(radius / 0.3))
    t = np.pad(xy, ((w, w), (0, 0)), mode="edge")
    b = np.vstack((np.zeros(2), np.cumsum(t, axis=0)))
    z = (b[2 * w + 1 :] - b[: -2 * w - 1]) / (2 * w + 1)
    z[0] = xy[0]
    z[-1] = xy[-1]
    return z


def widen_turns(m, c, xy, seq):
    # 将小半径的 90° 中心弧改为两侧切线之间可跟踪的圆弧。
    default_radius = 1.04 / c.par["curvature"]
    for rid in seq:
        lane = m.lanes[rid][0]
        if len(lane) < 5:
            continue
        entry, exit = lane[0], lane[-1]
        a, b = lane[1] - entry, exit - lane[-2]
        a, b = a / max(1e-6, norm(a)), b / max(1e-6, norm(b))
        if abs(a @ b) > 0.24:
            continue
        a = np.rint(a)
        b = np.rint(b)
        # 左转遇到出弯锥桶时，多给后轴留转正距离。
        span = exit - entry
        vertex = entry + a * (span @ a)
        radii = [default_radius]
        asymmetric = not c.cargo and a[0] * b[1] - a[1] * b[0] > 0 and span @ a < 6 and 8 < span @ b < 10
        long_entry = (getattr(c, "dual", False) and not c.cargo and 8 < span @ a < 10
                      and 4 < span @ b < 6 and a[0] * b[1] - a[1] * b[0] > 0)
        if long_entry:
            # 长入口短出口左转，向出口同向半幅外移后平滑并回，留足中线净空。
            for radius in (9.0, 8.8, 9.4):
                bend = vertex + 1.25 * a
                i, di = closest(xy, bend - radius * a)
                j, dj = closest(xy, vertex + radius * b)
                if di > 0.4 or dj > 0.4 or j - i < 8 or j + 40 >= len(xy):
                    continue
                t = np.linspace(0, np.pi / 2, j - i + 1)[:, None]
                patch = xy[i:j+41].copy()
                patch[:j-i+1] = bend + radius * ((np.sin(t)-1) * a + (1 - np.cos(t)) * b)
                patch[j-i+1:] += (1 - smooth(np.arange(1, 41) / 40))[:, None] * 1.25 * a
                if not len(m.boundaries.hits(patch, directions(patch), c.dim, 0.25)[0]):
                    xy[i:j+41] = patch
                    break
            continue
        elif (
            not c.cargo
            and a[0] * b[1] - a[1] * b[0] > 0
            and abs(span @ a - span @ b) < 0.6
            and span @ a < 7
        ):
            radii = [8.5, 7.8, 7.25, default_radius]
        elif asymmetric:
            # 短入长出的左转口，在出口切线内提前转正，避免车头外扫至路缘。
            radii = [7.4, 7.65, 7.9, 8.25, 7.25]
        for radius in radii:
            if not (2.0 < span @ a < radius and 2.0 < span @ b and (span @ b < radius or asymmetric)):
                continue
            start = vertex - radius * a
            finish = vertex + radius * b
            i, di = closest(xy, start)
            j, dj = closest(xy, finish)
            if di > 0.8 or dj > 0.8 or j - i < 8:
                continue
            t = np.linspace(0, np.pi / 2, j - i + 1)[:, None]
            arc = start + radius * (np.sin(t) * a + (1 - np.cos(t)) * b)
            if asymmetric and getattr(c, "dual", False) and i >= 40 and j + 40 < len(xy):
                # 短入长出左转。前轮到达出口时，车身朝向仍落后轨迹切线，
                # 先在进口向外让出中线，再提前切入，让右前车角远离外缘。
                window = xy[i-40:j+41].copy()
                window[40:-40] = arc
                ramp = smooth(np.arange(40) / 40)
                w = np.r_[ramp, np.ones(len(arc)), ramp[::-1]][:, None]
                window -= w * (.65 * a + .80 * b)
                # 同时检查中心线和后轴对应的航向，不能用前移切点换取压中线。
                trial = Path(blend(window))
                axes = directions(trial.xy - c.par["rear"] * trial.u)
                if (trial.k.max() < c.par["curvature"] * .97
                        and not len(m.boundaries.hits(trial.xy, trial.u, c.dim, .24)[0])
                        and not len(m.boundaries.hits(trial.xy, axes, c.dim, .24)[0])):
                    xy[i-40:j+41] = window
                    break
            if radius != default_radius and len(m.boundaries.hits(arc, directions(arc), c.dim, 0.15)[0]):
                continue
            xy[i : j + 1] = arc
            break
    return xy


def make_path(m, c, res, parked=()):
    return arrange(m, c, *m.route(c, res), parked)


def arrange(m, c, pts, seq=(), lights=(), parked=()):
    xy = widen_turns(m, c, resample(pts), seq)
    s = arclength(xy)
    u = directions(xy)
    n = np.stack((-u[:, 1], u[:, 0]), axis=1)
    offset = np.zeros(len(s))
    gates = []
    obstructions = [(z, 2.0, 1.15) for z in m.gates] + list(parked)
    for obj in m.hard:
        if obj.category == "guardrail":
            q = pos(obj.position)
            i, d = closest(xy, q)
            if abs(unit(-np.radians(obj.orientation_degrees.z)) @ u[i]) > 0.85:
                obstructions.append((q, obj.width_m, obj.length_m * 0.5))
    for q, w, half in obstructions:
        i, d = closest(xy, q)
        if d > w / 2 + 1.6 or abs((q - xy[i]) @ u[i]) > 2.4:
            continue
        side = (q - xy[i]) @ n[i]
        gap = w / 2 + c.dim[1] / 2 + 0.5
        if abs(side) > gap:
            continue
        shift = side + (gap + 0.37 if side < 0.55 else -gap - 0.37)
        length = 14.5 if c.cargo else 7.0
        # 过渡到临近车道。如果已有横移，保持车身不跳变。
        dt = np.abs(s - s[i])
        weight = smooth((length + half + 1.5 - dt) / length)
        delta = shift * weight
        offset = np.where(abs(delta) > abs(offset), delta, offset)
        gates.append((q, half))
    if len(xy) > 2:
        init = float((c.p - xy[0]) @ n[0])
        offset += (init - offset[0]) * (1 - smooth(s / 14))
        xy = blend(xy + n * offset[:, None], 1.5)
    p = Path(xy, seq, lights)
    for q, half in gates:
        i, d = closest(p.xy, q)
        p.slow.append((p.s[i], half))
    return p
