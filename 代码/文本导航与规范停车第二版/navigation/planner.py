"""在明确给定的范围内，按位置与航向进行 A* 搜索。没有可用空间时拒绝规划。"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
import shapely
from shapely.affinity import affine_transform

import config

STEP = config.GRID_M
RAD = config.TURN_RADIUS_M
ANGLE = math.pi / 4
TRACKING_MARGIN_M = 0.25  # 实时物体另留跟踪误差，整车净空仍按 BODY_MARGIN_M 检查


@dataclass
class Path:
    # 列依次为局部 x、y、数学航向（弧度）、累计弧长、抵达此点的曲率。
    points: np.ndarray
    clearance: float
    expanded: int
    method: str | None = None


@dataclass
class Move:
    dx: int
    dy: int
    heading: int
    points: np.ndarray
    cost: float


def _integrate(x, y, yaw, length, curvature):
    if not curvature:
        return x + length * math.cos(yaw), y + length * math.sin(yaw), yaw
    end = yaw + length * curvature
    return (
        x + (math.sin(end) - math.sin(yaw)) / curvature,
        y + (math.cos(yaw) - math.cos(end)) / curvature,
        end,
    )


def sample_segments(pose, segments):
    """对相切的直线、圆弧按实际弧长采样，泊车与横移绕行共用。"""
    x, y, yaw = pose
    s = 0.0
    rows = [(x, y, yaw, s, 0)]
    for length, curvature in segments:
        if length <= 1e-9:
            continue  # 相切圆弧在浮点运算后可能只剩极短的直线
        n = math.ceil(length / config.PATH_STEP_M)
        for _ in range(n):
            step = length / n
            x, y, yaw = _integrate(x, y, yaw, step, curvature)
            s += step
            rows.append((x, y, yaw, s, curvature))
    return np.asarray(rows)


def tangent_segments(start, goal, lead, tail, first, last, *, radius=None):
    """沿两转向圆的公切线连接两段弧。前后均留直线，弧度取正，曲率携带方向。"""
    r = config.TURN_RADIUS_M if radius is None else radius
    a, b = start[2], goal[2]
    x0 = start[0] + lead * math.cos(a) - first * r * math.sin(a)
    y0 = start[1] + lead * math.sin(a) + first * r * math.cos(a)
    x1 = goal[0] - tail * math.cos(b) - last * r * math.sin(b)
    y1 = goal[1] - tail * math.sin(b) + last * r * math.cos(b)
    dx, dy = x1 - x0, y1 - y0
    d = math.hypot(dx, dy)
    offset = (last - first) * r
    if d < abs(offset) or d < 1e-6:
        return None
    tangent = math.atan2(dy, dx) - math.asin(offset / d)
    sweep1 = first * math.remainder(tangent - a, math.tau)
    sweep2 = last * math.remainder(b - tangent, math.tau)
    if min(sweep1, sweep2) < -1e-6 or max(sweep1, sweep2) > math.radians(145):
        return None
    return (
        (lead, 0),
        (r * max(0, sweep1), first / r),
        (math.sqrt(d * d - offset * offset), 0),
        (r * max(0, sweep2), last / r),
        (tail, 0),
    )


def _door_segments(pose, goal):
    """用实测航向与楼面切线连接门前短路段，不先把车头吸附到栅格航向。"""
    x, y, yaw = pose
    dx, dy = goal[0] - x, goal[1] - y
    along = dx * math.cos(yaw) + dy * math.sin(yaw)
    across = dy * math.cos(yaw) - dx * math.sin(yaw)
    turn = math.remainder(goal[2] - yaw, math.tau)
    if abs(turn) < 1e-8 and abs(across) < 1e-8 and along >= 0:
        yield ((along, 0.0),)
        return

    # 两条切线交于楼前时，沿各自方向从交点退让相同的距离，恰好放入一段圆弧。
    # 尾段长度由几何关系决定，即使不足常规的 4 m，停车点和终向也不移动。
    if abs(math.sin(turn)) > 1e-7:
        after = across / math.sin(turn)
        before = along - after * math.cos(turn)
        trim = RAD * math.tan(abs(turn) / 2)
        if min(before, after) >= trim - 1e-8:
            yield ((max(0.0, before - trim), 0.0),
                   (RAD * abs(turn), math.copysign(1 / RAD, turn)),
                   (max(0.0, after - trim), 0.0))

    # 平行横偏或单弧被挡时，尝试两转向圆之间的内、外公切线。
    # 先争取足够的停车直线，再逐步缩短。禁止在楼前用绕圈消除位姿误差。
    tail = min(config.FINAL_STRAIGHT_M, math.hypot(dx, dy))
    for scale in (1.0, 0.75, 0.5, 0.25, 0.0):
        for radius in (1.5 * RAD, RAD):
            for first, last in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
                parts = tangent_segments(pose, goal, 0.0, scale * tail, first, last, radius=radius)
                if parts and sum(d * abs(k) for d, k in parts) <= math.pi:
                    yield parts


def free_domain(domain, objects):
    if not objects:
        return domain
    return domain.difference(shapely.union_all(objects).buffer(TRACKING_MARGIN_M))


def _shift(offset, radius=RAD):
    """保持进出航向，用反向双圆弧横移。偏移较大时在两弧之间加公切线。"""
    distance = abs(offset)
    if distance < 1e-7:
        return 0.0, ()
    angle = math.acos(max(math.cos(ANGLE), 1 - distance / (2 * radius)))
    straight = max(0.0, distance - 2 * radius * (1 - math.cos(angle))) / math.sin(angle)
    along = 2 * radius * math.sin(angle) + straight * math.cos(angle)
    k = math.copysign(1 / radius, offset)
    return along, ((angle * radius, k), (straight, 0.0), (angle * radius, -k))


def parallel_segments(site, start, end, objects, tail):
    """在目标切线坐标系中计算左右避让幅度，障碍物前后均预留车身长度。"""
    x, y, heading = start
    gx, gy, final = end
    angle = math.remainder(final - heading, math.tau)
    if abs(angle) > ANGLE / 2:
        return
    align = (RAD * abs(angle), math.copysign(1 / RAD, angle))
    x, y, _ = _integrate(x, y, heading, *align)
    c, s = math.cos(final), math.sin(final)
    length = (gx - x) * c + (gy - y) * s
    goal_y = (gy - y) * c - (gx - x) * s
    if length <= tail or abs(goal_y) > 2 * RAD:
        return
    # 外接圆会把能平行通行的窄缝也封掉。此处以车宽生成候选，再逐姿态复核四角。
    guard = site.width / 2 + config.BODY_MARGIN_M + TRACKING_MARGIN_M + 0.30
    half = site.length / 2 + config.BODY_MARGIN_M
    spans = []
    for obj in objects:
        if obj.is_empty:
            continue
        dx, dy = (shapely.get_coordinates(obj) - (x, y)).T
        u, v = dx * c + dy * s, dy * c - dx * s
        if u.max() < 0 or u.min() > length:
            continue
        if v.max() < min(0, goal_y) - guard or v.min() > max(0, goal_y) + guard:
            continue
        spans.append((float(u.min()), float(u.max()), float(v.min()), float(v.max())))
    if not spans:
        # 之前的物体已移开，直接接回原路。
        run, shift = _shift(goal_y)
        if run + tail <= length:
            yield (align, *shift, (length - run, 0))
        return
    first = min(a for a, _, _, _ in spans)
    last = max(b for _, b, _, _ in spans)
    low = min(a for _, _, a, _ in spans)
    high = max(b for _, _, _, b in spans)
    # 近墙一侧可能不可通行，两侧均试。给横移时的车尾和角点额外空间。
    for extra in (0.0, 0.45, 1.0, -0.14):
        offsets = (low - guard - extra, high + guard + extra)
        for offset in sorted(offsets, key=lambda side: abs(side) + abs(goal_y - side)):
            # 远处发现时优先用缓弧提前完成横移，等车尾通过误差带后再回正。
            # 窄处最后尝试缩小额外偏移，车身、跟踪误差与逐点净空要求始终相同。
            for radius in (1.5 * RAD, RAD):
                enter, shift = _shift(offset, radius)
                leave, back = _shift(goal_y - offset, radius)
                available = length - enter - leave - tail
                if available < 0:
                    continue
                if radius > RAD and (first < half + enter or length - last < half + leave + tail):
                    continue
                lead = min(available, max(0.0, first - half - enter))
                hold = min(available - lead, max(0.0, last + half - lead - enter))
                finish = length - lead - enter - hold - leave
                yield (align, (lead, 0), *shift, (hold, 0), *back, (finish, 0))


def parallel_detour(site, pose, goal, objects, domain, prior):
    """从当前姿态重接旧直道的末端。接回后的全部旧点必须重新通过当前地图检查。"""
    joins = []
    if prior is not None and len(prior) > 1 and math.dist(prior[-1, :2], goal[:2]) <= STEP + 1e-6:
        # 规划时车辆可能仍在制动。只在原进度附近匹配，防止跳到回折段。
        limit = np.searchsorted(prior[:, 3], prior[0, 3] + 2 * RAD)
        d = prior[:limit, :2] - pose[:2]
        index = int(np.argmin(np.sum(d * d, axis=1)))
        turns = np.flatnonzero(np.abs(prior[index + 1 :, 4]) > 1e-6)
        if turns.size and turns[0] > 0:
            joint = index + int(turns[0])
            joins.append((prior[joint, :3], site.length / 2, joint))
    # 若物体位置更新导致原绕行弯不再安全，允许直接朝新估计位置绕行并回到门前。
    joins.append((goal, config.FINAL_STRAIGHT_M, None))
    for target, tail, joint in joins:
        for segments in parallel_segments(site, pose, target, objects, tail):
            points = sample_segments(pose, segments)
            if joint is not None and prior is not None:
                rest = prior[joint + 1 :].copy()
                rest[:, 3] += points[-1, 3] - prior[joint, 3]
                points = np.vstack((points, rest))
            try:
                gap = check_body(points, site, domain, measure_domain=True)
            except ValueError:
                continue
            turning = any(d > 0.01 and abs(k) > 0.01 for d, k in segments)
            return Path(points, gap, 0, "passage" if turning and objects else None)
    # 弯中车头可能与出口相差数十度，原地对齐或直接横移均无解。
    # 住宅和任意朝向的园区入口都使用同一套连续位姿候选。
    if objects and prior is not None:
        from navigation.passage import bend_detour

        return bend_detour(site, pose, goal, objects, domain, prior)
    return None


@lru_cache(maxsize=24)
def motion(heading, turn):
    """前进一格，或短直线、相切的 45° 圆弧、短直线。终点严格落回栅格。"""
    yaw = heading * ANGLE
    if turn:
        trim = RAD * math.tan(ANGLE / 2)
        a = STEP * math.ceil(trim / STEP) - trim
        b = STEP * math.sqrt(2) * math.ceil(trim / (STEP * math.sqrt(2))) - trim
        if heading % 2:
            a, b = b, a
        pieces = [(a, 0), (RAD * ANGLE, turn / RAD), (b, 0)]
    else:
        pieces = [(STEP * (math.sqrt(2) if heading % 2 else 1), 0)]
    points = []
    x = y = s = 0.0
    for length, curvature in pieces:
        n = math.ceil(length / config.PATH_STEP_M)
        for _ in range(n):
            x, y, yaw = _integrate(x, y, yaw, length / n, curvature)
            s += length / n
            points.append((x, y, yaw, s, curvature))
    dx, dy = round(x / STEP), round(y / STEP)
    if math.hypot(dx * STEP - x, dy * STEP - y) > 1e-6:
        raise RuntimeError("圆弧端点偏离栅格")
    return Move(dx, dy, (heading + turn) % 8, np.asarray(points), s + 1.5 * abs(turn))


def _swept_cells(free, move):
    """预计算每个起始格能否走完整个动作。检查弧中间经过的格，禁止切角。"""
    cells = np.rint(move.points[:, :2] / STEP).astype(int)
    r = np.max(np.abs(cells))
    kernel = np.zeros((2 * r + 1, 2 * r + 1), np.uint8)
    kernel[r, r] = 1
    kernel[r + cells[:, 1], r + cells[:, 0]] = 1
    return cv2.erode(free, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)


def check_body(points, campus, domain, *, measure_domain=False, reserved=()):
    """按实际车长车宽重建每个姿态的矩形，并为离散采样间的角点运动留界。"""
    forward = np.column_stack((np.cos(points[:, 2]), np.sin(points[:, 2])))
    left = np.column_stack((-forward[:, 1], forward[:, 0]))
    u = forward * (campus.length / 2)
    v = left * (campus.width / 2)
    boxes = shapely.polygons(points[:, None, :2] + np.stack([u + v, -u + v, -u - v, u - v], axis=1))
    curvature = max(1 / RAD, float(np.max(abs(points[:, 4]), initial=0)))
    gap = config.PATH_STEP_M / 2 * (1 + campus.radius * curvature)
    domain_gap = float(shapely.distance(boxes, domain.boundary).min() - gap)
    if not shapely.covers(domain, boxes).all() or domain_gap < config.BODY_MARGIN_M:
        raise ValueError("整车扫掠范围未通过净空检查")
    # 相邻车位线只限制跨位，实际占位车辆仍按完整的障碍净空检查。
    if reserved and shapely.intersects(shapely.union_all(reserved), boxes).any():
        raise ValueError("路线经过其他车位")
    if measure_domain:
        return domain_gap
    return float(shapely.distance(boxes, campus.blocked).min() - gap)


class _Grid:
    """只在给定坐标系中搜索。住宅沿楼面建格，园区沿目标停车朝向建格。"""

    def __init__(self, domain, radius, clearance_weight=0.0, clearance_pref=None):
        # 车身外接圆、取整误差与弧长间隔均计入留量，最后再按整车方向复核。
        pad = (
            radius
            + config.BODY_MARGIN_M
            + STEP / math.sqrt(2)
            + config.PATH_STEP_M / 2
            + 0.02
        )
        center = domain.buffer(-pad, quad_segs=16)
        if center.is_empty:
            raise ValueError("按车身尺寸留出余量后通道过窄")
        x0, y0, x1, y1 = center.bounds
        x0, y0 = math.floor(x0 / STEP), math.floor(y0 / STEP)
        nx, ny = math.ceil(x1 / STEP) - x0 + 1, math.ceil(y1 / STEP) - y0 + 1
        if nx * ny > 2_000_000:
            raise ValueError("局部地图过大，请核对坐标范围")
        self.origin = (x0, y0)
        xx = (np.arange(nx) + x0) * STEP
        yy = (np.arange(ny) + y0) * STEP
        self.free = np.asarray(
            shapely.contains_xy(center, xx[None, :], yy[:, None]), dtype=np.uint8
        ).reshape(ny, nx)
        self.nx, self.ny = nx, ny
        self._moves = {}
        # 基于二维占用图的净距代价场：靠近障碍边界的格点附加代价更高，
        # 使 A* 在可行路线中选择更居中、更远离障碍的路径（“最优路径”）。
        self.clearance_weight = max(0.0, float(clearance_weight))
        pref = config.PLANNER_CLEARANCE_PREF_M if clearance_pref is None else float(clearance_pref)
        if self.clearance_weight > 0.0 and pref > 0.0:
            dist = cv2.distanceTransform(self.free, cv2.DIST_L2, 5) * STEP
            near = np.clip(1.0 - dist / max(STEP, pref), 0.0, 1.0)
            self.penalty = (near ** 2).astype(np.float32)
        else:
            self.penalty = None

    def _options(self, heading):
        if heading not in self._moves:
            moves = [motion(heading, t) for t in (0, 1, -1)]
            self._moves[heading] = [(m, _swept_cells(self.free, m)) for m in moves]
        return self._moves[heading]

    def node(self, x, y, yaw):
        i = round(x / STEP) - self.origin[0]
        j = round(y / STEP) - self.origin[1]
        if not (0 <= j < self.ny and 0 <= i < self.nx and self.free[j, i]):
            raise ValueError("起点或停车候选点缺少整车通行净空")
        return (i, j, yaw)

    def connect(self, start, end, lead, *, limit, weight=1.0):
        costs = {start: 0.0}
        parent = {}
        queue = [(0.0, 0.0, start)]
        expanded = 0
        while queue:
            _, cost, node = heapq.heappop(queue)
            if cost > costs[node]:
                continue
            if node == end:
                break
            expanded += 1
            if expanded > limit:
                raise ValueError("达到搜索上限，保持未确认状态")
            i, j, h = node
            for move, allowed in self._options(h):
                if not allowed[j, i]:
                    continue
                nxt = i + move.dx, j + move.dy, move.heading
                step_cost = move.cost
                if self.penalty is not None:
                    step_cost *= 1.0 + self.clearance_weight * float(self.penalty[nxt[1], nxt[0]])
                next_cost = cost + step_cost
                if next_cost >= costs.get(nxt, math.inf) - 1e-9:
                    continue
                costs[nxt] = next_cost
                parent[nxt] = node, move
                # 欧氏距离与尚需的最少方向变化罚值均为下界。
                turns = abs(nxt[2] - end[2])
                estimate = STEP * math.hypot(nxt[0] - end[0], nxt[1] - end[1]) + 1.5 * min(
                    turns, 8 - turns
                )
                heapq.heappush(queue, (next_cost + weight * estimate, next_cost, nxt))
        else:
            raise ValueError("没有满足净空与转弯半径的连通路线")
        moves = []
        while node != start:
            node, move = parent[node]
            moves.append(move)
        segments = [np.asarray(lead)]
        for move in reversed(moves):
            x, y, _, s, _ = segments[-1][-1]
            segments.append(move.points + [x, y, 0, s, 0])
        return np.concatenate(segments), expanded


class Planner:
    def __init__(self, campus, *, hypothesis=False, obstacles=(), clearance_weight=0.0):
        self.campus = campus
        # 默认 0 保持既有最短路径行为；正式任务入口传入 config.PLANNER_CLEARANCE_WEIGHT。
        self.clearance_weight = float(clearance_weight)
        # 只有显式选择假设模式才能进入楼间推测通道。严格模式排除所有未知格。
        self.domain = campus.geometry if hypothesis else campus.verified.difference(campus.blocked)
        self.obstacles = tuple(obstacles)
        self.domain = free_domain(self.domain, self.obstacles)
        if self.domain.is_empty:
            raise ValueError("没有连续、已核实的行驶空间")
        self._grid = None  # 局部绕行可直接接回原路时不构建全图栅格。

    def route_to_pose(self, goal, *, pose, lead=0.0, tail=10.0, reserved=()):
        """从连续位姿前进至指定位置和朝向。首尾直线以米计，航向为数学角弧度。"""
        if not all(math.isfinite(v) for v in (*pose, *goal, lead, tail)) or min(lead, tail) < 0:
            raise ValueError("泊车位姿或直线长度无效")
        gx, gy, yaw = goal
        c, s = math.cos(yaw), math.sin(yaw)
        # 保留起步直线，随后以圆弧接最近的栅格航向，接入点作为栅格原点。
        relative = pose[2] - yaw
        h = round(relative / ANGLE) % 8
        delta = math.remainder(h * ANGLE - relative, math.tau)
        head = sample_segments(pose, [(lead, 0), (RAD * abs(delta), math.copysign(1 / RAD, delta))])
        x, y = head[-1, :2]
        reserved = tuple(reserved)
        check_body(head, self.campus, self.domain, measure_domain=True, reserved=reserved)

        # 让栅格 +X 精确沿车位轴。格点与轴线最多差半格，在复核直线前用双弧消除，
        # 纵向不足一格的余量并入直线，不把库心取整或把车“挪”到停车点。
        u, v = (gx - x) * c + (gy - y) * s, (gy - y) * c - (gx - x) * s
        ey = STEP * round(v / STEP)
        run, shift = _shift(v - ey)
        ex = STEP * math.floor((u - tail - run) / STEP + 1e-9)
        entry = x + ex * c - ey * s, y + ex * s + ey * c, yaw
        finish = sample_segments(entry, (*shift, (u - ex - run, 0)))
        check_body(finish, self.campus, self.domain, measure_domain=True, reserved=reserved)

        # 其他车位禁止穿越。整车入位阶段只检查是否跨线，不能再把邻位线膨胀 0.5 m。
        area = self.domain.difference(shapely.union_all(reserved)) if reserved else self.domain
        local = affine_transform(area, (c, s, -s, c, -x * c - y * s, x * s - y * c))
        # 限制单次绕行的搜索范围，避免每次规划都栅格化整个园区。
        margin = min(10 * RAD, max(4 * RAD, 0.5 * math.hypot(ex, ey)))
        window = shapely.box(
            min(0, ex) - margin, min(0, ey) - margin, max(0, ex) + margin, max(0, ey) + margin
        )
        grid = _Grid(local.intersection(window), self.campus.radius, self.clearance_weight)
        start, end = grid.node(0, 0, h), grid.node(ex, ey, 0)
        reachable = grid.free.copy()
        cv2.floodFill(reachable, None, start[:2], 2, flags=8)
        if reachable[end[1], end[0]] != 2:
            raise ValueError("起点与入库准备位置不连通")
        # 园区重规划优先及时返回可行解，轻度加权启发项，住宅仍走原始 A*。
        middle, expanded = grid.connect(
            start, end, [(0, 0, h * ANGLE, 0, 0)],
            limit=min(config.MAX_EXPANSIONS, 120_000), weight=1.12,
        )
        middle[:, :2] = middle[:, :2] @ [[c, s], [-s, c]] + (x, y)
        middle[:, 2] += yaw
        middle[:, 3] += head[-1, 3]
        finish[:, 3] += middle[-1, 3]
        points = np.vstack((head, middle[1:], finish[1:]))
        if (
            math.dist(points[-1, :2], goal[:2]) > 1e-6
            or abs(math.remainder(points[-1, 2] - yaw, math.tau)) > 1e-6
        ):
            raise ValueError("入库轨迹终点与车位姿态不符")
        gap = check_body(points, self.campus, self.domain, measure_domain=True, reserved=reserved)
        return Path(points, gap, expanded)

    def _near_door(self, pose, goal):
        """对近端候选逐姿态复核原始车身及已扣除实时障碍余量的通行域。"""
        distance = math.dist(pose[:2], goal[:2])
        for segments in _door_segments(pose, goal):
            # 近乎反向的切线可能在极远处相交。采样前剔除长距离折返，交给常规搜索。
            if sum(length for length, _ in segments) > 2 * distance + 1e-6:
                continue
            points = sample_segments(pose, segments)
            if (math.dist(points[-1, :2], goal[:2]) > 1e-6
                    or abs(math.remainder(points[-1, 2] - goal[2], math.tau)) > 1e-6):
                continue
            try:
                gap = check_body(points, self.campus, self.domain, measure_domain=True)
            except ValueError:
                continue
            return Path(points, gap, 0, "door_approach")
        return None

    def route(self, goal, *, pose=(0.0, 0.0, math.pi / 2), prior=None):
        """pose 是当前园区局部 (x, y, 数学航向弧度)。保留连续起点，不瞬移到栅格中心。"""
        x, y, yaw = pose
        if not all(math.isfinite(v) for v in (*goal, *pose)):
            raise ValueError("规划位姿无效")
        near = math.dist(pose[:2], goal) <= 2 * RAD + config.FINAL_STRAIGHT_M
        # 绕行后也可能从楼栋另一侧接近。近端按当前位姿选择沿楼面的前进方向。
        along = goal[0] - x if near else goal[0]
        if near and abs(along) < 1e-7:
            along = math.cos(yaw)
        direction = 1 if along >= 0 else -1
        final_heading = 0 if direction == 1 else 4
        if near:
            path = self._near_door(pose, (*goal, final_heading * ANGLE))
            if path is not None:
                return path
        if prior is not None or self.obstacles:
            path = parallel_detour(
                self.campus, pose, (*goal, final_heading * ANGLE), self.obstacles, self.domain, prior
            )
            if path is not None:
                return path
        if self.obstacles:
            from navigation.open_campus import OPENING_LEAD_M
            from navigation.passage import passage_path, rejoin_after_turn

            lead_m = max(0.0, OPENING_LEAD_M - y) if abs(x) < 1 and abs(yaw - math.pi / 2) < 0.1 else 0
            target = (*goal, final_heading * ANGLE)
            path = passage_path(self.campus, pose, target, self.obstacles, self.domain,
                                lead=lead_m, tail=config.FINAL_STRAIGHT_M)
            if path is None:
                path = rejoin_after_turn(self.campus, pose, target, self.obstacles, self.domain,
                                         prior, lead=lead_m)
            if path is not None:
                return path
        if self._grid is None:
            self._grid = _Grid(self.domain, self.campus.radius, self.clearance_weight)
        grid = self._grid
        h = round(yaw / ANGLE) % 8
        delta_yaw = math.remainder(h * ANGLE - yaw, math.tau)
        lead = [(x, y, yaw, 0.0, 0.0)]
        # 用最小半径圆弧连接到最近的栅格航向。末尾与 A* 段一并检查整车净空。
        arc = abs(delta_yaw) * RAD
        if arc > 1e-6:
            k = math.copysign(1 / RAD, delta_yaw)
            for s in np.linspace(0, arc, math.ceil(arc / config.PATH_STEP_M) + 1)[1:]:
                lead.append((*_integrate(x, y, yaw, s, k), s, k))
        x, y = lead[-1][:2]
        start = grid.node(x, y, h)
        # 相对栅格偏移在搜索期间保持不变，取整误差已包含在 free 的留量内。
        dx, dy = x - round(x / STEP) * STEP, y - round(y / STEP) * STEP
        # 楼面在局部 +Y 一侧。连续起点的余量只能让终点格远离楼面，
        # 否则二次规划时可能把本来安全的门前终点舍入到墙体保护区。
        gx, gy = goal[0] - dx, goal[1] - max(0.0, dy)
        grid.node(gx, gy, final_heading)
        end = grid.node(gx - direction * config.FINAL_STRAIGHT_M, gy, final_heading)
        points, expanded = grid.connect(start, end, lead, limit=config.MAX_EXPANSIONS)
        # 末段与楼面平行，给减速停车留出直线。终点横坐标不受栅格取整影响。
        delta = (goal[0] - points[-1, 0]) * direction
        steps = math.ceil(delta / config.PATH_STEP_M)
        along = np.linspace(0, delta, steps + 1)[1:]
        last = np.tile(points[-1], (steps, 1))
        last[:, 0] += direction * along
        last[:, 3] += along
        last[:, 4] = 0
        points = np.vstack((points, last))
        if math.dist(goal, points[-1, :2]) > STEP / 2 + max(0.0, -dy) + 1e-6:
            raise RuntimeError("停车候选点与路径端点不符")
        clearance = check_body(points, self.campus, self.domain, measure_domain=True)
        return Path(points, clearance, expanded)
