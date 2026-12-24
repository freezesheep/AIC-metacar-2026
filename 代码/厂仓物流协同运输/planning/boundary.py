"""从本局实线生成空间索引，检查参考路径和当前车身短程预测。"""

import numpy as np
import shapely as shp

from core.world import pos


def boxes(xy, axes, dim, pad=0.09):
    a = axes * (dim[0] * 0.5 + pad)
    b = np.column_stack((-axes[:, 1], axes[:, 0])) * (dim[1] * 0.5 + pad)
    return shp.polygons(np.stack((xy + a + b, xy + a - b, xy - a - b, xy - a + b), axis=1))


class Boundaries:
    def __init__(self, roads):
        segments = []
        self.names = []
        for rid, road in roads.items():
            for lane in road.lanes:
                for marking in (lane.left_border, lane.right_border):
                    if marking.type.value not in (1, 3) or len(marking.path_points) < 2:
                        continue
                    line = shp.LineString([pos(pt) for pt in marking.path_points])
                    if line.length > 0.01:
                        self.names.append((rid, marking.type.value))
                        segments.append(line)
        self.tree = shp.STRtree(segments)

    def hits(self, xy, axis, dim, pad=0.09):
        return self.tree.query(boxes(xy, axis, dim, pad), predicate="intersects")

    def profile(self, p, c):
        if getattr(p, "line_dimensions", None) != tuple(c.dim):
            p.line_dimensions = tuple(c.dim)
            if getattr(p, "edge_retreat", False):
                i, j = self.hits(p.xy, p.u, c.dim, 0.03)
            else:
                i, j = self.hits(p.xy, p.u, c.dim)
            p.line_hits = sorted((float(p.s[a]), self.names[b]) for a, b in zip(i, j))
        return p.line_hits

    def check(self, c):
        p = c.path
        s = p.s[-1] - c.remaining
        d, name = next(
            ((max(0.0, a - s), str(k)) for a, k in self.profile(p, c) if a >= s - 0.2),
            (float("inf"), ""),
        )
        # 用实测航向和横向偏差校正最近数米。偏差没有及时收敛时在实线前停车。
        travel = -c.u if c.rev else c.u
        i = c.idx
        sl = slice(i, i + 22, 2)
        t = p.s[sl] - p.s[i]
        blend = np.exp(-t / 3.6)[:, None]
        delta = (travel - p.u[i])[None, :]
        xy = p.xy[sl] + blend * ((c.p - p.xy[i]) + t[:, None] * delta)
        axes = p.u[sl] + blend * delta
        axes /= np.maximum(np.linalg.norm(axes, axis=1)[:, None], 0.01)
        pad = 0.045
        if getattr(p, "edge_retreat", False) and c.rev and s < 0.5:
            pad = 0.03
        a, b = self.hits(xy, axes, c.dim, pad)
        if len(a):
            n = a.argmin()
            if t[a[n]] < d:
                d, name = float(t[a[n]]), str(self.names[b[n]])
        return d, name
