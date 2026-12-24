"""针对近处车排、护栏和锥桶的前进路线。目标、楼体、车位均使用当前任务的坐标系。"""

from __future__ import annotations

import math

import numpy as np
import shapely

import config
from navigation.planner import (
    TRACKING_MARGIN_M, Path, _integrate, _shift, check_body, parallel_segments,
    sample_segments, tangent_segments,
)

# 每个接回目标、每类曲线的局部试算预算，耗尽后仍可进入原有全局搜索。
BEND_SCREEN_LIMIT = 48
BEND_BODY_CHECK_LIMIT = 5


def _spans(pose, objects):
    """用车头方向的纵、横向投影独立保留每个轮廓，横向左正。"""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    spans = []
    for shape in objects:
        if shape.is_empty:
            continue
        dx, dy = (shapely.get_coordinates(shape) - pose[:2]).T
        x, y = c * dx + s * dy, c * dy - s * dx
        lo, hi, right, left = map(float, (x.min(), x.max(), y.min(), y.max()))
        if hi > -2 and lo < config.OBSTACLE_LOOKAHEAD_M + 3 and right < 10 and left > -10:
            spans.append((lo, hi, right, left))
    return spans


def _prefixes(site, pose, spans, radius, lead):
    """优先保持直行。遇到侵入车道的物体，沿两侧边缘分别产生平移候选。"""
    guard = site.width / 2 + config.BODY_MARGIN_M + TRACKING_MARGIN_M + 0.22
    half = site.length / 2
    overlaps = [a for a in spans if a[1] > 0 and a[2] < guard and a[3] > -guard]
    left = [a for a in spans if a[2] >= guard]
    right = [a for a in spans if a[3] <= -guard]
    # 只用侧面的车辆估算出口。通道中央的锥桶另算横移，不能被并进两侧车排。
    end = max((a[1] for a in left + right), default=0.0)
    clear = max(lead, end + half + 0.4)
    if left and right and not any(a[2] < 0 < a[3] for a in overlaps):
        # 近车常遮住同排后车。两侧同时有车时优先多走一个车长，再开始切向楼栋。
        clear += site.length
    yield pose, (), 0.0, clear, 0.0
    candidates = []
    if left and right:
        center = (min(a[2] for a in left) + max(a[3] for a in right)) / 2
        if 0.25 <= abs(center) <= 1.6:
            candidates.append((center, lead))
    if overlaps:
        first = min(a[0] for a in overlaps)
        group = [a for a in overlaps if a[0] <= first + site.length]
        offsets = (min(a[2] for a in group) - guard, max(a[3] for a in group) + guard)
        for offset in sorted(offsets, key=abs):
            for extra in (0, 0.45):
                side = offset + math.copysign(extra, offset)
                if abs(side) > 7:
                    continue
                run, _ = _shift(side, radius)
                latest = max(lead, first - half - run - 0.3)
                # 靠后开始可让车尾离开夹道，靠前开始可避开弯内的角点。
                for start in (latest, lead):
                    candidates.append((side, start))
    for offset, before in dict.fromkeys(candidates):
        run, shift = _shift(offset, radius)
        prefix = ((before, 0.0), *shift)
        after = pose
        for length, k in prefix:
            after = _integrate(*after, length, k)
        # 夹道出口遇到横梁或锥桶时，过早横移会让车尾贴近两侧实物。
        # 按尚未驶出夹道的距离增加代价，仍允许净空充足的提前绕行。
        early = max(0., end + half - before) if left and right else 0.
        yield after, prefix, before + run, max(0.0, clear - before - run), early


def _routes(site, pose, goal, spans, lead, tail):
    # 仅局部低速绕行使用紧凑半径，预留转向余量，常规规划的设定保持不变。
    physical = config.WHEELBASE_M / math.tan(0.78 * config.MAX_WHEEL_ANGLE_RAD)
    compact = max(physical, min(config.PASSAGE_RADIUS_M, config.TURN_RADIUS_M))
    for radius in dict.fromkeys((max(physical, config.TURN_RADIUS_M), compact)):
        for start, prefix, done, clear, early in _prefixes(site, pose, spans, radius, lead):
            c, s = math.cos(start[2]), math.sin(start[2])
            dx, dy = goal[0] - start[0], goal[1] - start[1]
            along, lateral = dx * c + dy * s, dy * c - dx * s
            delta = math.remainder(goal[2] - start[2], math.tau)
            # 两条轴线相交时，可直穿入口后沿单圆弧直接接入楼前长直道。
            choices = []
            minimum = max(0.0, lead - done)
            if abs(math.sin(delta)) > 0.15:
                trim = radius * math.tan(abs(delta) / 2)
                finish = lateral / math.sin(delta)
                a, b = along - finish * math.cos(delta) - trim, finish - trim
                if a >= minimum and b >= tail:
                    # 单弧相切时两圆圆心重合，不能套用公切线求解器。
                    parts = prefix + ((a, 0), (radius * abs(delta), math.copysign(1 / radius, delta)), (b, 0))
                    yield _cost(parts, clear - a, radius) + early, parts
            # 车排边界有测距误差，转弯起点前后都采样。提前转弯也必须通过扫掠检查。
            for step in (0, 2, -1, -2, 4, -3, -4, -5, -6, -8, -10, 7):
                choices.append((max(minimum, clear + step), tail))
            if tail >= config.PARK_REVIEW_M:
                # 前排车位受楼体和库前直线夹限，可用的转弯窗口有时不足一米。
                upper = min(clear + 2, max(minimum, along + 2 * radius))
                for start_s in np.arange(minimum, upper, 0.5):
                    choices.append((float(start_s), tail))
            choices.append((minimum, tail))
            for a, b in dict.fromkeys(choices):
                if a < minimum - 1e-6:
                    continue
                for first, last in ((1, -1), (-1, 1), (1, 1), (-1, -1)):
                    parts = tangent_segments(start, goal, max(0, a), b, first, last, radius=radius)
                    if not parts:
                        continue
                    segments = prefix + parts
                    yield _cost(segments, clear - a, radius) + early, segments


def _cost(parts, shortfall, radius):
    # 优先让尾部安全驶出车排，再比较路程、转向幅度与半径。
    length = sum(d for d, _ in parts)
    angle = sum(d * abs(k) for d, k in parts)
    return length + 1.6 * angle + 2.5 * max(0, shortfall) + 2 / radius


def _rough_clear(site, inner, pose, parts):
    """先对疏采样车身中心及四角做批量筛查，避免反复对整条长路线测距。"""
    current = pose
    a = site.length * 0.5 * np.array([1, 1, -1, -1, 0])
    b = site.width * 0.5 * np.array([1, -1, 1, -1, 0])
    for length, curve in parts:
        if length <= 1e-6:
            continue
        d = np.linspace(0.0, length, max(2, math.ceil(length / 0.8) + 1))
        x, y, yaw = current
        heading = yaw + d * curve
        c, s = np.cos(heading), np.sin(heading)
        if curve:
            x = x + (s - math.sin(yaw)) / curve
            y = y + (math.cos(yaw) - c) / curve
        else:
            x, y = x + d * c, y + d * s
        current = x[-1], y[-1], heading[-1]
        xx = x[:, None] + c[:, None] * a - s[:, None] * b
        yy = y[:, None] + s[:, None] * a + c[:, None] * b
        if not shapely.contains_xy(inner, xx, yy).all():
            return False
    return True


def _bend_starts(site, pose, prior):
    """沿原弯取多个接出点。按实测位姿积分，禁止直接跳到旧弧上的点。"""
    radius = config.TURN_RADIUS_M
    limit = np.searchsorted(prior[:, 3], prior[0, 3] + 2 * radius)
    offset = pose[:2] - prior[:limit, :2]
    idx = int(np.argmin(np.sum(offset * offset, axis=1)))
    yaw = prior[idx, 2]
    if (math.hypot(*offset[idx]) > site.width / 2 or
            abs(math.remainder(pose[2] - yaw, math.tau)) > math.radians(20)):
        return
    advance = offset[idx, 0] * math.cos(yaw) + offset[idx, 1] * math.sin(yaw)
    progress = prior[idx, 3] + advance
    curves = np.flatnonzero(np.abs(prior[idx + 1:, 4]) > 1e-6)
    if not curves.size:
        return
    entry = idx + int(curves[0])
    lead = max(0.0, prior[entry, 3] - progress)
    if lead > site.length:
        return
    # 曲率列描述抵达该点的动作，不能把相邻反向弧也计入本次转弯。
    k = prior[entry + 1, 4]
    if abs(k) > 1 / radius + 1e-6:
        return
    change = np.flatnonzero(np.abs(prior[entry + 1:, 4] - k) > 1e-6)
    end = entry + int(change[0]) if change.size else len(prior) - 1
    arc = min(2 * radius, prior[end, 3] - progress - lead)
    if abs(abs(k) - 1 / radius) <= 1e-6:  # CSV 中的曲率可能只保留六位
        k = math.copysign(1 / radius, k)
    start = _integrate(*pose, lead, 0)
    for portion in (1.0, 0.75, 0.5, 0.25):
        length = arc * portion
        if length >= config.PATH_STEP_M:
            yield _integrate(*start, length, k), ((lead, 0.), (length, k)), end


def _bend_joins(site, goal, prior, end):
    """弯后有足够长的直道就先尝试接回，当后段受阻时再独立接入终点。"""
    turn = np.flatnonzero(np.abs(prior[end + 1:, 4]) > 1e-6)
    if turn.size and math.dist(prior[-1, :2], goal[:2]) <= config.GRID_M + 1e-6:
        joint = end + int(turn[0])
        if (prior[joint, 3] - prior[end, 3] >= 2 * site.length and
                abs(math.remainder(prior[-1, 2] - goal[2], math.tau)) < 1e-5):
            yield prior[joint, :3], site.length / 2, joint
    yield goal, config.FINAL_STRAIGHT_M, None


def _bend_candidates(site, starts, target, objects, tail, *, tangent):
    """先沿出口切线向两侧让行，狭窄弯内再从各接出点直接作公切线。"""
    for start, prefix, _ in starts:
        if tangent:
            spans = _spans(start, objects)
            routes = _routes(site, start, target, spans, 0., tail)
        else:
            routes = ((_cost(parts, 0., config.TURN_RADIUS_M), parts)
                      for parts in parallel_segments(site, start, target, objects, tail))
        for cost, parts in routes:
            # 相同圆弧在不同接出点拆分会产生大量重复路线，合并后只查一次。
            merged = []
            for length, k in prefix + parts:
                if length <= 1e-8:
                    continue
                if merged and abs(merged[-1][1] - k) < 1e-9:
                    length += merged.pop()[0]
                merged.append((length, k))
            yield cost + sum(d * (1 + 1.6 * abs(k)) for d, k in prefix), merged


def bend_detour(site, pose, goal, objects, domain, prior, *, parking=False, reserved=()):
    """弯中绕行只做有限次局部试算，无法通过完整扫掠检查时交回常规搜索。"""
    if prior is None or len(prior) < 3 or not np.isfinite(prior).all():
        return None
    starts = list(_bend_starts(site, pose, prior))
    if not starts:
        return None
    inner = domain.buffer(-config.BODY_MARGIN_M)
    shapely.prepare(inner)
    starts = [row for row in starts if _rough_clear(site, inner, pose, row[1])]
    if not starts:
        return None
    # 泊车只沿用弯道前缀。库前对正直线和终点均按本帧车位重新生成并校验。
    joins = ([(goal, config.PARK_REVIEW_M, None)] if parking else
             _bend_joins(site, goal, prior, starts[0][2]))
    for target, tail, joint in joins:
        for tangent in (False, True):
            routes = _bend_candidates(site, starts, target, objects, tail, tangent=tangent)
            # 控制局部试算开销。常规搜索不受此处的候选数量限制。
            ordered = sorted(routes, key=lambda row: row[0])
            path = _verified_path(site, pose, target, domain, inner, ordered,
                                  bending=True, prior=prior, joint=joint, reserved=reserved)
            if path is not None:
                return path
    return None


def rejoin_after_turn(site, pose, goal, objects, domain, prior, *, lead):
    """横梁后到原转弯处可能不够回正。尝试绕开后直接汇入弯后的直道。"""
    if prior is None or len(prior) < 3 or math.dist(prior[-1, :2], goal[:2]) > config.PATH_STEP_M * 2:
        return None
    straight = np.abs(prior[:, 4]) <= 1e-6
    # 只考虑弯后的连续长直道，跳过起步直道、末段和过短的过渡段。
    intervals = np.flatnonzero(np.diff(np.r_[False, straight, False])).reshape(-1, 2)
    choices = []
    for start, end in intervals:
        if start == 0 or prior[end - 1, 3] - prior[start, 3] < 2 * site.length:
            continue
        joint = int(np.searchsorted(prior[:, 3], prior[start, 3] + 2 * site.length))
        if joint < end and prior[joint, 3] < prior[-1, 3] - config.FINAL_STRAIGHT_M:
            choices.append(joint)
    for joint in choices[:2]:
        path = passage_path(site, pose, prior[joint, :3], objects, domain, lead=lead, tail=site.length)
        if path is None:
            continue
        rest = prior[joint + 1:].copy()
        rest[:, 3] += path.points[-1, 3] - prior[joint, 3]
        points = np.vstack((path.points, rest))
        try:
            gap = check_body(points, site, domain, measure_domain=True)
        except ValueError:
            continue
        return Path(points, gap, 0, "passage")
    return None


def passage_path(site, pose, goal, objects, domain, *, lead, tail, reserved=()):
    """在外接圆栅格可能封死的夹道中按矩形车身验证。无解交回原有规划器。"""
    spans = _spans(pose, objects)
    if not spans:
        return None
    # 起终点本身无解时，不为同一个车位反复生成绕行方案。
    try:
        entry = (goal[0] - tail * math.cos(goal[2]), goal[1] - tail * math.sin(goal[2]), goal[2])
        anchors = np.array([[*pose[:3], 0, 0], [*entry, 0, 0], [*goal[:3], 0, 0]])
        check_body(anchors, site, domain, measure_domain=True, reserved=reserved)
    except ValueError:
        return None
    # 先用部分姿态快速剔除明显不可行的候选。最终仍逐点验证整车、间隙与邻位。
    routes = sorted(_routes(site, pose, goal, spans, lead, tail), key=lambda row: row[0])
    inner = domain.buffer(-config.BODY_MARGIN_M)
    shapely.prepare(inner)
    return _verified_path(site, pose, goal, domain, inner, routes, reserved=reserved)


def _verified_path(site, pose, goal, domain, inner, routes, *, reserved=(), bending=False,
                   prior=None, joint=None):
    # 弯中跟踪误差更大，优先留足车身余量，超过 0.9 m 后不再为增大间隙绕远。
    weight, cap = (2.0, 0.9) if bending else (1.0, 1.2)
    checks = 0
    seen = set()
    best = None
    for cost, parts in routes:
        if bending and (checks >= BEND_BODY_CHECK_LIMIT or len(seen) >= BEND_SCREEN_LIMIT):
            break
        if best is not None and cost - weight * cap >= best[0]:
            break
        key = tuple((round(d, 3), round(k, 4)) for d, k in parts if d > 1e-6)
        if key in seen:
            continue
        seen.add(key)
        if not _rough_clear(site, inner, pose, parts):
            continue
        points = sample_segments(pose, parts)
        if (math.dist(points[-1, :2], goal[:2]) > (1e-5 if bending else 0.02) or
                abs(math.remainder(points[-1, 2] - goal[2], math.tau)) > 1e-5):
            continue
        if joint is not None:
            rest = prior[joint + 1:].copy()
            rest[:, 3] += points[-1, 3] - prior[joint, 3]
            points = np.vstack((points, rest))
        checks += 1
        try:
            gap = check_body(points, site, domain, measure_domain=True, reserved=reserved)
        except ValueError:
            continue
        score = cost - weight * min(cap, gap)
        if best is None or score < best[0]:
            best = score, Path(points, gap, 0, "passage")
    return best[1] if best else None
