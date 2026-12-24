"""功能区内部平行巡检线和纯跟踪控制。输入航向为平台角度，顺时针为正。"""
from __future__ import annotations

import math

import numpy as np

from zone_map import valid_rectangle


STEP_M = .4
RADIUS_M = 6.
EDGE_M = 3.6          # 主车中心至区界，含车身外伸和跟踪误差
CLEARANCE_M = 4.2     # 规划时对静态车辆中心的期望距离，运行中仍需检查车身净空
STRAIGHT_M = 9.5      # 过入口牌杆前不转向
WHEELBASE_M = 2.7
WHEEL_LIMIT_RAD = .70
REAR_OFFSET_M = 1.10
LOOKAHEAD_M = 3.20
CRUISE = 2.75         # 直道目标速度（m/s），银车交会预测也按此速度计算
CORNER = 2.45         # 弯道目标速度（m/s）
# 场内存在环行交通时，将两处掉头和终点移到区内。按入口轴量取，
# 预留两侧的行车空间，避免把掉头的直线段放在银车的行驶线上。
TURN_INSET_M = 2*RADIUS_M + 1.  # 第一处弯外水马还需计入车头外伸和转向滞后
RETURN_EXTRA_M = RADIUS_M / 2


class _Path:
    """局部坐标，X 沿功能区长边或短边向前，Y 向左，角度按数学弧度。"""

    def __init__(self, x, y, angle):
        self.x, self.y, self.angle = x, y, angle
        self.points = [(x, y)]

    def line(self, distance):
        if distance < -1e-6:
            raise ValueError("直道长度不足以连接转弯")
        if distance < 1e-7:
            return
        count = math.ceil(distance / STEP_M)
        dx = math.cos(self.angle) * distance / count
        dy = math.sin(self.angle) * distance / count
        for _ in range(count):
            self.x += dx
            self.y += dy
            self.points.append((self.x, self.y))

    def arc(self, angle):
        if abs(angle) < 1e-7:
            return
        radius = math.copysign(RADIUS_M, angle)
        count = math.ceil(radius * angle / STEP_M)
        cx = self.x - radius * math.sin(self.angle)
        cy = self.y + radius * math.cos(self.angle)
        for _ in range(count):
            self.angle += angle/count
            self.x = cx + radius * math.sin(self.angle)
            self.y = cy - radius * math.cos(self.angle)
            self.points.append((self.x, self.y))

    def turn_to(self, lane):
        # 两个同向 90° 弧与公切线连接，车距更小时不应生成此候选。
        delta = lane - self.y
        quarter = math.copysign(math.pi/2, delta * math.cos(self.angle))
        self.arc(quarter)
        self.line(abs(delta) - 2*RADIUS_M)
        self.arc(quarter)


def _turn_distance(x, y, start, end):
    """点到掉头段的距离。x 为沿原行进方向越过起弯线的距离，可批量计算。"""
    r = RADIUS_M
    # 两个圆心沿 Y 连成一段。起弯线前方的轨迹是该线段外扩 r 的半圈边界。
    low, high = np.minimum(start, end) + r, np.maximum(start, end) - r
    dy = np.maximum(0., np.maximum(low-y, y-high))
    front = abs(np.hypot(x, dy)-r)
    endpoints = np.hypot(x, np.minimum(abs(y-start), abs(y-end)))
    return np.where(x >= 0, front, np.minimum(endpoints, np.hypot(r-x, dy)))


def _outer_turn_cost(x, y, start, end, distance, margin=0.):
    # 弯道外侧目标在转向初段或出弯时更易进入车头前方，留出额外制动预判距离。
    outside = (x > RADIUS_M) | ((x > -RADIUS_M) & ((y-start)*(y-end) > 0))
    return 8*np.maximum(0., 5.7+margin-distance)**2 * outside


def _lanes(y0, bound, first_left, shared=False):
    """枚举两条附加巡检线。窄区退化为一次掉头或直线巡检。"""
    n = min(37, math.ceil(2*bound/1.25) + 1)
    grid = np.linspace(-bound, bound, n)
    if shared:
        # 缺少远处停车车的观测时也不把巡检直道排到银车横向通道上。
        grid = grid[np.abs(grid) <= 2*RADIUS_M+1.5]
    first = [a for a in grid if abs(a-y0) >= 2*RADIUS_M
             and (first_left is None or bool(a > y0) == first_left)]
    pairs = [(a, b) for a in first for b in grid if abs(a-b) >= 2*RADIUS_M
             and abs(b-y0) >= 1.25*RADIUS_M]
    both_sides = [(a, b) for a, b in pairs if (a-y0)*(b-y0) < 0]
    if both_sides:
        pairs = both_sides
    if pairs:
        return np.asarray(pairs).T
    return np.asarray(first), None


def _select(path, x_bound, y_bound, obstacles, first_left, budget_m, shared=False):
    """寻优各巡检线横向位置与两端起弯点。只使用本轮观测，不猜测未见车辆。"""
    y0 = path.y
    first, second = _lanes(y0, y_bound, first_left, shared)
    # 起弯点外还需一个转弯半径。近端掉头必须留在功能区内。
    extent = x_bound - RADIUS_M
    if not len(first) or min(extent, extent-path.x) < 1.:
        path.line(x_bound - path.x)
        return

    # 三个独立维度是巡检线组合、远端起弯位置、近端起弯位置。
    shifts = np.linspace(0., min(7., extent-.5), 8)
    far = extent - shifts[shifts <= extent-path.x-.5][None, :, None]
    # 入口两侧最容易有车。额外允许把回程掉头向区内提前至两个半径的距离。
    if shared:
        # 入口侧银车可能与回程直道并行。多让出半个转弯半径，且两段弧之间
        # 必须留有正向直道，即使远端起弯线已经退到中心前 0.5 米。
        near_shifts = np.linspace(min(RETURN_EXTRA_M, extent+.25), min(2*RADIUS_M, extent+.25), 5)
    else:
        near_shifts = np.linspace(0., min(2*RADIUS_M, extent-.5), 13)
    near = (near_shifts - extent)[None, None, :] if second is not None else -x_bound
    a = first[:, None, None]
    b = second[:, None, None] if second is not None else None
    # 兼顾区界和两条相邻车道之间的最大漏扫距离。靠边急转过多会损失有效直道。
    lines = np.sort(np.array([np.full_like(first, y0), first] +
                             ([second] if second is not None else [])), axis=0)
    gaps = np.vstack((lines[0]+y_bound+EDGE_M, np.diff(lines, axis=0)/2,
                      y_bound+EDGE_M-lines[-1]))
    gap_cost = (gaps.max(axis=0) + .02*(gaps**2).sum(axis=0))[:, None, None]
    # 一个掉头相对两条巡检线的横向间距多走 (π-2)R。时间紧时尽量保住第三条线。
    extra = (math.pi-2)*RADIUS_M
    distance = (far-path.x) + abs(a-y0) + extra + (far-near)
    if b is not None:
        distance = distance + abs(b-a) + extra + (x_bound-near)
    cost = gap_cost + .25*(extent-far + extent+near) + .015*distance
    if budget_m is not None:
        entrance = sum(map(math.dist, path.points, path.points[1:]))
        cost += .35*np.maximum(0., entrance + distance - budget_m)
    for ox, oy in obstacles:
        # 各段分别扣分，第一条直道上暂时绕不开的车不能掩盖后段的可避碰选项。
        first_turn = _turn_distance(ox-far, oy, y0, a)
        distances = [np.hypot(ox-np.clip(ox, path.x, far), oy-y0), first_turn,
                     np.hypot(ox-np.clip(ox, near, far), oy-a)]
        cost += _outer_turn_cost(ox-far, oy, y0, a, first_turn)
        if b is not None:
            second_turn = _turn_distance(near-ox, oy, a, b)
            # 回程提前转弯时，弯外停车车辆仍是远景投影，给后续车心修正留出空间。
            cost += _outer_turn_cost(near-ox, oy, a, b, second_turn, margin=.8 if shared else 0.)
            distances.extend((second_turn,
                              np.hypot(ox-np.clip(ox, near, x_bound), oy-b)))
        for d in distances:
            cost += 80*np.maximum(0., CLEARANCE_M-d)**2
        closest = distances[0]
        for d in distances[1:]:
            closest = np.minimum(closest, d)
        cost += .12*np.maximum(0., closest-6.5)**2

    i, j, k = np.unravel_index(np.argmin(cost), cost.shape)
    path.line(float(far[0, j, 0]) - path.x)
    path.turn_to(float(first[i]))
    if second is None:
        path.line(path.x + x_bound)
    else:
        path.line(path.x - float(near[0, 0, k]))
        path.turn_to(float(second[i]))
        path.line(x_bound - path.x)


def plan_route(region: dict, origin, *, first_left=None, budget_m=None,
               obstacles=(), shared=False) -> list[tuple[float, float]]:
    """由本轮功能区、驻车位姿和已知车辆中心规划。返回世界坐标 (x,y) 序列。

    first_left 指定首个掉头方向，默认自动选择。budget_m 可限制本次巡检里程。
    观测点是用于初选巡检线的软约束，前方车辆和未知障碍仍须实时避让。
    """
    if not valid_rectangle(region) or region.get("type") != 2:
        raise ValueError("目标必须是具有有效边界的功能区")
    if len(origin) != 3 or not all(math.isfinite(v) for v in origin):
        raise ValueError("驻车位姿无效")
    if budget_m is not None and not (math.isfinite(budget_m) and budget_m >= 1.):
        raise ValueError("可用巡检里程不足")
    if first_left is not None and not isinstance(first_left, bool):
        raise ValueError("首转方向须为布尔值或留空")
    # 选择与起始航向最接近的区域轴。平台角与数学角正负相反。
    x, y, yaw = origin
    quarter = round((yaw-region["ori_z"])/90)
    axis = region["ori_z"] + 90*quarter
    a = -math.radians(axis)
    c, s = math.cos(a), math.sin(a)
    cx, cy = region["pos_x"], region["pos_y"]

    def local(px, py):
        if not math.isfinite(px) or not math.isfinite(py):
            raise ValueError("车辆中心坐标无效")
        return (px-cx)*c + (py-cy)*s, (py-cy)*c - (px-cx)*s

    length, width = region["length"], region["width"]
    if quarter % 2:
        length, width = width, length
    if min(length, width) <= 2*EDGE_M or max(length, width) > 2000:
        raise ValueError("区域尺寸不足或超出巡检范围")
    xb, yb = length/2 - EDGE_M, width/2 - EDGE_M
    path = _Path(*local(x, y), math.radians(axis-yaw))
    # 先穿过入口，进入区域后才将航向对正。偏航时检查整个接入段的左右净空。
    align_at = max(STRAIGHT_M, (-xb-path.x)/math.cos(path.angle))
    if align_at > 2*length or path.x >= xb:
        raise ValueError("起点距离或朝向不适合直入目标区")
    path.line(align_at)
    path.arc(-path.angle)
    if path.x > xb or any(abs(py) > yb for _, py in path.points):
        raise ValueError("入口方向无法在区内完成直线接入")
    if shared:
        # 只收紧两端，保留三条横向巡检线及原来的直入段。
        xb = min(xb, max(RADIUS_M+2., xb-TURN_INSET_M))
    _select(path, xb, yb, [local(*p) for p in obstacles], first_left, budget_m, shared)
    points = np.asarray(path.points)
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    total = min(lengths[-1], budget_m) if budget_m is not None else lengths[-1]
    stations = np.linspace(0., total, math.ceil(total/STEP_M) + 1)
    px, py = (np.interp(stations, lengths, values) for values in points.T)
    return list(zip((cx + px*c - py*s).tolist(), (cy + px*s + py*c).tolist()))


class RouteTracker:
    """巡检纯跟踪器。只向前推进局部投影，路线交叉口不会直接跳到最后一段。"""

    def __init__(self, points, start_m=0.):
        self.points = np.asarray(points, dtype=float)
        if (self.points.ndim != 2 or self.points.shape[1] != 2 or len(self.points) < 2
                or not np.isfinite(self.points).all()):
            raise ValueError("巡检路线坐标无效")
        vectors = np.diff(self.points, axis=0)
        self.ds = np.linalg.norm(vectors, axis=1)
        if np.any(self.ds < 1e-6):
            raise ValueError("巡检路线存在相邻重合点")
        self.direction = vectors / self.ds[:, None]
        self.arc = np.r_[0., np.cumsum(self.ds)]
        self.length_m = float(self.arc[-1])
        if not 0 <= start_m <= self.length_m:
            raise ValueError("巡检起始进度超出路线")
        self.progress_m = float(start_m)

    def point_at(self, distance_m):
        """按沿程距离插值。超出首末端时沿对应切线外推，保证终点前仍可跟踪。"""
        i = max(0, min(len(self.ds)-1, int(self.arc.searchsorted(distance_m))-1))
        p = self.points[i] + self.direction[i]*(distance_m-self.arc[i])
        return float(p[0]), float(p[1])

    def track(self, pose, speed, dt):
        if not all(math.isfinite(v) for v in (*pose, speed, dt)) or dt < 0:
            raise ValueError("跟踪位姿、速度或仿真步长无效")
        x, y, yaw = pose
        lo = max(0, int(self.arc.searchsorted(self.progress_m-.8))-1)
        hi = min(len(self.ds), int(self.arc.searchsorted(self.progress_m+max(2., speed*dt+1.))))
        delta = (x, y) - self.points[lo:hi]
        direction = self.direction[lo:hi]
        offsets = np.clip((delta*direction).sum(axis=1), 0., self.ds[lo:hi])
        i = int(np.argmin(((delta-direction*offsets[:, None])**2).sum(axis=1)))
        self.progress_m = max(self.progress_m, float(self.arc[lo+i] + offsets[i]))
        station = self.progress_m
        ux, uy = direction[i]
        cross = float(delta[i, 1]*ux - delta[i, 0]*uy)
        angle = -math.radians(yaw)
        error = math.remainder(math.atan2(uy, ux)-angle, math.tau)
        # 航向顺时针为正，方向盘正值右打。参考点回移至后轴附近。
        c, s = math.cos(angle), math.sin(angle)
        tx, ty = self.point_at(station + LOOKAHEAD_M - REAR_OFFSET_M)
        dx, dy = tx-x + REAR_OFFSET_M*c, ty-y + REAR_OFFSET_M*s
        curvature = 2*(dy*c-dx*s)/max(1., dx*dx+dy*dy)
        steer = -math.atan(WHEELBASE_M*curvature) / WHEEL_LIMIT_RAD
        end = int(self.arc.searchsorted(station+3.5))
        turn = bool(np.any(self.direction[lo:end] @ direction[i] < math.cos(.09)))
        return dict(steering=max(-.85, min(.85, steer)), progress_m=station,
                    remaining_m=self.length_m-station, cross_m=cross,
                    yaw_error_deg=math.degrees(error), turn=turn)
