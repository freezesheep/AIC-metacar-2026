"""根据楼体间隙构造四个直角弯的绕行候选。最终仍需按实际车身复核整条曲线。"""

import math
from collections.abc import Iterator

import config
from navigation.campus import Frame
from navigation.planner import TRACKING_MARGIN_M, sample_segments


def _channels(
    bounds: list[tuple[float, float, float, float]],
    y0: float, y1: float, left: float, right: float, pad: float,
) -> Iterator[float]:
    """寻找纵向跨过指定区间的通道。投影后合并所有不可通行的横坐标区间。"""
    low, high = sorted((y0, y1))
    spans = sorted(
        (x0 - pad, x1 + pad) for x0, bottom, x1, top in bounds
        if top + pad >= low and bottom - pad <= high
    )
    for start, end in spans:
        if left > right:
            return
        if start > right:
            break
        if start > left:
            yield (left + start) / 2
        left = max(left, end)
    if left <= right:
        yield (left + right) / 2


def bypass_segments(solver, pose, goal, lead, tail):
    """起终方向接近时，从阻挡目标进路的楼体两侧找可用通道，绕过楼端再回到目标。"""
    r = config.TURN_RADIUS_M
    turn = math.remainder(goal[2] - pose[2], math.tau)
    if abs(turn) > math.pi / 4:
        return
    prefix = ((lead, 0), (r * abs(turn), math.copysign(1 / r, turn)))
    x, y, _ = sample_segments(pose, prefix)[-1, :3]
    frame = Frame(x, y, goal[2])
    gx, gy = frame.local(*goal[:2])
    if gx < 4 * r + tail:
        return
    site = solver.campus
    pad = site.width / 2 + config.BODY_MARGIN_M + 2 * TRACKING_MARGIN_M
    bounds = [
        frame.to_local_shape(shape).bounds
        for shape in (*site.outlines, *solver.obstacles) if not shape.is_empty
    ]
    barriers = [
        b for b in bounds
        if b[2] > r and b[0] < gx - tail and b[1] - pad <= gy <= b[3] + pad
    ]
    if not barriers:
        return
    near = min(b[0] for b in barriers)
    far = max(b[2] for b in barriers)
    bottom = min(b[1] for b in barriers)
    top = max(b[3] for b in barriers)
    for sign in (-1, 1):
        # 先尝试贴近楼端的通道，再为相邻建筑和圆弧扫掠多留一段距离。
        for extra in (r, 2 * r):
            if sign < 0:
                v = min(bottom - extra, min(0, gy) - 2 * r)
            else:
                v = max(top + extra, max(0, gy) + 2 * r)
            exits = list(_channels(bounds, gy, v, far + pad, gx - tail - r, pad))
            for a in _channels(bounds, 0, v, r, near - pad, pad):
                for b in exits:
                    if b - a < 2 * r:
                        continue
                    arc = math.pi * r / 2
                    yield (
                        *prefix, (a - r, 0), (arc, sign / r),
                        (abs(v) - 2 * r, 0), (arc, -sign / r),
                        (b - a - 2 * r, 0), (arc, -sign / r),
                        (abs(v - gy) - 2 * r, 0), (arc, sign / r), (gx - b - r, 0),
                    )
