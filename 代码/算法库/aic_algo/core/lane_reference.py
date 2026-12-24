"""沿地图车道中心线重建路径，并在路口开口内连接相邻车道。"""

import logging
import math
from collections import Counter

from .curve_planning import (
    LaneEdges, _PATH_BODY_MARGIN_M, _path_yaw, limiting_path_curvatures, signed_path_curvature,
    opposite_curve_peaks, smooth_reference,
)
from .geometry import PolylinePath

log = logging.getLogger(__name__)

_TURN_BODY_LAG_M = 2.2
_TURN_MAX_YAW_LAG_RAD = 0.26
_SHARP_JOIN_RAD = 0.45
_TURN_LATERAL_MARGIN_M = 0.12
_TURN_SWEEP_GAP_M = 0.12
_EXIT_RECOVERY_M = 10
_EXIT_LATERAL_MARGIN_M = 0.24
_EXIT_SWEEP_GAP_M = 0.18
_EXIT_CURVATURE_BUDGET = 0.195  # 约 5.1 m 半径，给低速回正留舵角余量
_TURN_BRIDGE_OFFSETS = (
    (0.0, 0.0), (0.25, 0.0), (-0.25, 0.0), (0.5, 0.0), (-0.5, 0.0),
    (0.0, 0.8), (0.0, -0.8), (0.3, 0.8), (0.3, -0.8), (-0.3, 0.8), (-0.3, -0.8),
)


def _lane_sections(route, roads, *, include_short_ends=False):
    candidates = []
    for road in roads:
        for lane in getattr(road, "lanes", ()):
            points = getattr(lane, "path_points", ())
            if len(points) < 2:
                continue
            try:
                center = PolylinePath(points)
            except ValueError:
                continue
            first = center.project(*route.points[0]).station_m
            last = center.project(*route.points[-1]).station_m
            # 检查点会截短驶出车道。只在端点邻近、方向和整段匹配都通过时
            # 保留短车道，给最后一个弯提供真实的出口切向和扫掠检查区间。
            short_end = include_short_ends and last - first < 8.0 and any(
                math.dist(center.point_at(s)[:2], endpoint) <= 1.0
                for s, endpoint in ((first, route.points[0]), (last, route.points[-1]))
            )
            min_span = 3.0 if short_end else 8.0
            if last - first < min_span:
                continue
            # 地图车道可能延伸到元素以外。按行驶方向验证中心线在本段路线上的覆盖。
            section = center.slice_stations_raw(first, last)
            count = math.ceil(section.length_m / (0.6 if short_end else 2.0))
            samples = []
            for i in range(count + 1):
                s = section.length_m * i / count
                x, y, yaw = section.point_at(s)
                foot = route.project(x, y)
                aligned = math.cos(foot.heading_rad - yaw) >= 0.85
                samples.append((s, foot.station_m, foot.distance_m, aligned))
            matched = [i for i, (_, _, gap, aligned) in enumerate(samples) if gap <= 2.2 and aligned]
            if len(matched) < 5:
                continue
            begin, end = samples[matched[0]], samples[matched[-1]]
            span = end[1] - begin[1]
            if short_end and begin[1] > 1.0 and end[1] < route.length_m - 1.0:
                continue
            if span < min_span or len(matched) < 0.85 * (matched[-1] - matched[0] + 1):
                continue
            section = section.slice_stations_raw(begin[0], end[0])
            mean_gap = sum(samples[i][2] for i in matched) / len(matched)
            candidates.append((span, mean_gap, begin[1], end[1], section))

    selected = []
    for _, _, start, end, section in sorted(candidates, key=lambda item: (-item[0], item[1])):
        if all(min(end, hi) - max(start, lo) <= 3.0 for lo, hi, _ in selected):
            selected.append((start, end, section))
    return sorted(selected, key=lambda item: item[0])


def _bezier_bridge(a, b, scale, *, end_scale=None):
    x, y, yaw, curvature = a
    ex, ey, eyaw, ecurvature = b
    distance = math.hypot(ex - x, ey - y)
    step = distance * scale / 5.0
    end_step = step if end_scale is None else distance * end_scale / 5.0
    # 端点导数与车道的切向和曲率匹配，车头和车尾转向不会在接缝处跳变。
    u, v = math.cos(yaw), math.sin(yaw)
    eu, ev = math.cos(eyaw), math.sin(eyaw)
    bend = 1.25 * step**2
    controls = (
        (x, y), (x + step * u, y + step * v),
        (x + 2 * step * u - bend * curvature * v,
         y + 2 * step * v + bend * curvature * u),
        (ex - 2 * end_step * eu - 1.25 * end_step**2 * ecurvature * ev,
         ey - 2 * end_step * ev + 1.25 * end_step**2 * ecurvature * eu),
        (ex - end_step * eu, ey - end_step * ev), (ex, ey),
    )
    count = max(10, math.ceil(distance / 0.35))
    points = []
    for i in range(count + 1):
        t = i / count
        weights = [math.comb(5, k) * (1 - t)**(5 - k) * t**k for k in range(6)]
        points.append(tuple(sum(w * p[axis] for w, p in zip(weights, controls)) for axis in (0, 1)))
    return points


def _pose(path, station):
    return (*path.point_at(station)[:2], _path_yaw(path, station),
            signed_path_curvature(path, station))


def straight_to_bend(path, roads, width, length, straight_exit, cruise_mps):
    """前一段按起终点直行，下一段按车道中心行驶。在共同直道上消化小幅横移。"""
    x, y, yaw = straight_exit
    u, v = math.cos(yaw), math.sin(yaw)
    px, py = path.points[0]
    along = (px - x) * u + (py - y) * v
    if abs(along) > 5.0:
        return path
    start = (x + along * u, y + along * v, yaw, 0.0)
    span = min(42.0, max(24.0, 2.6 * cruise_mps), path.length_m - 4.0)
    if span < 24.0:
        return path
    # 只处理同向直道的中心线偏差，保留真正的入口弯和变道。
    for i in range(math.ceil(span) + 1):
        ax, ay, heading = path.point_at(min(i, span))
        if abs((ay - y) * u - (ax - x) * v) > 0.65 or math.cos(heading - yaw) < math.cos(0.09):
            return path
    end = _pose(path, span)
    if math.cos(end[2] - yaw) < math.cos(0.02) or abs(end[3]) > 0.002:
        return path
    points = _bezier_bridge(start, end, 1.0)
    edges = LaneEdges(roads, longitudinal_only=True)
    if edges.cells:
        bridge = PolylinePath(points)
        for (ax, ay), station in zip(points, bridge._cumulative):
            gap = edges.body_clearance(ax, ay, _path_yaw(bridge, station), length / 2, width / 2)
            if gap < _PATH_BODY_MARGIN_M:
                log.info("直行接连续转弯，车身净距不足，保留原参考线")
                return path
    log.info("直行接连续转弯，过渡 %.1f m，横移 %+.2f m", span, (end[1] - y) * u - (end[0] - x) * v)
    return type(path)((*points, *path.slice_stations_raw(span, path.length_m).points[1:]),
                      path.name + "（直行交接）")


def parking_transition(path, roads, width, length, pose, *, arriving):
    """从切出末段提前回正，或从实时位姿平顺接回泊车进场路线。"""
    if path.length_m < 12.0:
        return path
    edges = LaneEdges(roads, longitudinal_only=True, allow_dashed_crossing=True)
    for span in (26.0, 22.0, 18.0, 14.0, 10.0):
        if span >= path.length_m - 0.5:
            continue
        s = path.length_m - span if arriving else span
        anchor = _pose(path, s)
        begin, end = (anchor, pose) if arriving else (pose, anchor)
        direction = math.atan2(end[1] - begin[1], end[0] - begin[0])
        if min(math.cos(direction - p[2]) for p in (begin, end)) < 0.82:
            continue
        points = _bezier_bridge(begin, end, 1.0)
        bridge = PolylinePath(points)
        valid = True
        for i, (x, y) in enumerate(points):
            ref = path.project(x, y)
            if ref.distance_m > 2.0:
                valid = False
                break
            if edges.cells:
                yaw = _path_yaw(bridge, bridge._cumulative[i])
                if edges.body_clearance(x, y, yaw, length / 2, width / 2) < 0.12:
                    valid = False
                    break
        if valid:
            if arriving:
                joined = (*path.slice_stations_raw(0.0, s).points[:-1], *points)
            else:
                joined = (*points, *path.slice_stations_raw(s, path.length_m).points[1:])
            log.info("平行泊车%s，平滑连接 %.1f m，起止航向 %.1f° → %.1f°",
                     "切出回正" if arriving else "进场", span,
                     math.degrees(begin[2]), math.degrees(end[2]))
            return type(path)(joined, path.name + "（泊车交接）")
    log.warning("平行泊车交接未找到满足边界的平滑连接，保留原参考线")
    return path


def _offset_bridge(points, offset, variation):
    """在连接段内调整横向位置，两端的切向和曲率继续匹配车道。"""
    result = []
    for i, (x, y) in enumerate(points):
        ax, ay = points[max(0, i - 1)]
        bx, by = points[min(len(points) - 1, i + 1)]
        yaw = math.atan2(by - ay, bx - ax)
        t = i / (len(points) - 1)
        lateral = 64.0 * (t * (1.0 - t))**3 * (offset + variation * (2.0 * t - 1.0))
        result.append((x - lateral * math.sin(yaw), y + lateral * math.cos(yaw)))
    return result


def _turn_swept_gap(path, station, edges, half_length, half_width, *, x, y, yaw,
                    lateral_margin_m=_TURN_LATERAL_MARGIN_M):
    # 车沿路线移动时车身航向仍可能滞后，需检查车尾内扫和车头外扫。
    lag = math.remainder(_path_yaw(path, max(0.0, station - _TURN_BODY_LAG_M)) - yaw, math.tau)
    lag = max(-_TURN_MAX_YAW_LAG_RAD, min(_TURN_MAX_YAW_LAG_RAD, lag))
    return min(edges.body_clearance(x, y, yaw + k * lag, half_length,
                                    half_width + lateral_margin_m)
               for k in (0.0, 0.5, 1.0))


def _is_sharp_join(left, right):
    turn = math.remainder(_path_yaw(right, 0.0) - _path_yaw(left, left.length_m), math.tau)
    return abs(turn) >= _SHARP_JOIN_RAD


def _ramp_reversals(path):
    """按行驶方向找急转后马上回舵的两段曲率峰，忽略长缓弯和采样噪声。"""
    count = math.ceil(path.length_m / 0.5)
    stations = [i * path.length_m / count for i in range(count + 1)]
    values = limiting_path_curvatures(path, stations, [signed_path_curvature(path, s) for s in stations])
    for i, j in opposite_curve_peaks(stations, values, 14.0):
        peak = max(abs(values[i]), abs(values[j]))
        if peak >= 0.06:
            yield stations[i], stations[j], peak


def _ramp_corridor(path, edges, start, end, half_width):
    """沿原支路横切实测边线。只用中心点约束生成候选，车头、车尾在整段上另验。"""
    count = math.ceil((end - start) / 0.5)
    margin = half_width + _PATH_BODY_MARGIN_M
    sections = []
    for i in range(count + 1):
        s = start + i * (end - start) / count
        x, y, _ = path.point_at(s)
        # 急折处用较长的弦确定横切方向，避免横截面随原来的急转来回翻转。
        ax, ay = path.point_at(s - 5.0)[:2]
        bx, by = path.point_at(s + 5.0)[:2]
        yaw = math.atan2(by - ay, bx - ax)
        bounds = edges.lane_bounds(x, y, yaw, 0.0, open_sides=True)
        if bounds is None or min(map(abs, bounds)) > 5.0:
            right, left = -0.35, 0.35
        else:
            # 开口缺一侧边界时最多向开放侧移动约半个车道，避免改选相邻支路。
            right = max(-1.8, bounds[0] + margin)
            left = min(1.8, bounds[1] - margin)
        sections.append((x, y, -math.sin(yaw), math.cos(yaw), right, left))
    return sections


def _ramp_bridges(path, start, end, sections):
    """在可用横向区间内求平移和前后偏置，保留两端切向和曲率。"""
    nominal = _bezier_bridge(_pose(path, start), _pose(path, end), 1.0)
    yield nominal
    constraints = []
    for i in range(1, len(nominal) - 1):
        t = i / (len(nominal) - 1)
        x, y, nx, ny, right, left = sections[round(t * (len(sections) - 1))]
        side = (nominal[i][0] - x) * nx + (nominal[i][1] - y) * ny
        weight = 64.0 * (t * (1.0 - t))**3
        if weight > 0.08:
            constraints.append(((right - side) / weight, (left - side) / weight, 2.0 * t - 1.0))
    # 对长开口可提前向支路侧靠拢，对晚开口可推迟越过分流点。
    for variation in (0.0, -1.0, 1.0, -2.0, 2.0, -3.0, 3.0):
        low = max(lo - variation * u for lo, _, u in constraints)
        high = min(hi - variation * u for _, hi, u in constraints)
        if low > high + 0.5:
            continue
        offset = max(-1.65, min(1.65, (low + high) / 2))
        if variation or abs(offset) > 0.02:
            yield _offset_bridge(nominal, offset, variation)


def _ramp_quality(local, stations, steering):
    """在同一比较速度下评价峰值曲率与回舵速率，避免靠减速掩盖急转。"""
    curvatures = [signed_path_curvature(local, s, 1.5) for s in stations]
    speed = min(6.0, steering.settings.cruise_speed_mps) if steering else 6.0
    commands = [steering.command(k, speed) if steering else k * 4.0 for k in curvatures]
    # 用约 1.2 m 的距离估计舵速，抑制折线采样误差。
    stride = 4
    rate = max(abs(a - b) for a, b in zip(commands, commands[stride:])) * speed / stations[stride]
    # 额外反打会增加累计转角，即使峰值变小也应计入代价。
    turn = sum(map(abs, curvatures)) * stations[1]
    return max(map(abs, curvatures)), rate, turn


def _ramp_clearance(local, stations, edges, sections, half_length, half_width):
    body_gap = swept_gap = math.inf
    for s in stations:
        x, y, _ = local.point_at(s)
        t = (s - 3.0) / (local.length_m - 6.0)
        if 0.0 < t < 1.0:
            ax, ay, nx, ny, right, left = sections[round(t * (len(sections) - 1))]
            side = (x - ax) * nx + (y - ay) * ny
            if not right <= side <= left:
                return "超出横向区间", (x, y)
        if not edges.cells:
            continue
        yaw = _path_yaw(local, s)
        body = edges.body_clearance(x, y, yaw, half_length, half_width)
        if body < _PATH_BODY_MARGIN_M:
            return "车身净距不足", (x, y)
        swept = _turn_swept_gap(local, s, edges, half_length, half_width, x=x, y=y, yaw=yaw)
        if swept < _TURN_SWEEP_GAP_M:
            return "转弯扫掠不足", (x, y)
        body_gap = min(body_gap, body)
        swept_gap = min(swept_gap, swept)
    return None, (body_gap, swept_gap)


def _corner_bridges(p, q, turn):
    # 允许向弯外展开，避免仅增大圆角时车尾切入内侧路沿。
    for scale in (1.0, 1.15, 1.30, 1.45, 1.60):
        nominal = _bezier_bridge(p, q, scale)
        yield nominal
        for offset in (0.35, 0.70, 1.05):
            yield _offset_bridge(nominal, -math.copysign(offset, turn), 0.0)


def smooth_roundabout_corners(path, roads, width, length, steering):
    """仅重拟合接近转向极限的急弯，沿原支路检查车头、车尾及滞后扫掠。"""
    speed = steering.settings.min_curve_speed_mps
    limit = 0.78 * steering.settings.max_steering
    peaks = []
    for i in range(1, math.ceil(path.length_m / 0.5)):
        s = i * 0.5
        curvature = signed_path_curvature(path, s, 1.5)
        if abs(steering.command(curvature, speed)) < limit:
            continue
        if peaks and s - peaks[-1][1] <= 3.0 and curvature * peaks[-1][2] > 0:
            a, _, old = peaks[-1]
            peaks[-1] = a, s, max((old, curvature), key=abs)
        else:
            peaks.append((s, s, curvature))
    if not peaks:
        return path
    edges = LaneEdges(roads, longitudinal_only=True)
    result, previous = [], 0.0
    for a, b, peak in peaks:
        best = None
        # 分别改变入弯、出弯切点，避免短接缝出现一次接近满舵的曲率尖峰。
        for lead, trail in ((8., 8.), (6., 6.), (8., 5.), (5., 8.), (5., 5.), (3., 3.)):
            start, end = a - lead, b + trail
            if start < previous + 3.0 or end > path.length_m - 3.0:
                continue
            p, q = _pose(path, start), _pose(path, end)
            turn = math.remainder(q[2] - p[2], math.tau)
            if not 0.45 <= abs(turn) <= 2.1 or peak * turn <= 0:
                continue
            sections = _ramp_corridor(path, edges, start, end, width / 2)
            before = path.slice_stations_raw(start - 3.0, start)
            after = path.slice_stations_raw(end, end + 3.0)
            for points in _corner_bridges(p, q, turn):
                local = PolylinePath((*before.points, *points, *after.points))
                count = math.ceil(local.length_m / 0.3)
                stations = [i * local.length_m / count for i in range(count + 1)]
                new_peak, rate, sweep = _ramp_quality(local, stations, steering)
                score = new_peak + 0.025 * rate
                if (new_peak >= 0.96 * abs(peak) or sweep > abs(turn) + 0.25
                        or (best is not None and score >= best[0])):
                    continue
                reason, _ = _ramp_clearance(local, stations, edges, sections, length / 2, width / 2)
                if reason:
                    continue
                dense = (i * local.length_m / (3 * count) for i in range(3 * count + 1))
                reason, gaps = _ramp_clearance(local, dense, edges, sections, length / 2, width / 2)
                if reason:
                    continue
                score += 0.20 * max(0.0, steering.settings.preferred_lane_gap_m - min(gaps))
                if best is None or score < best[0]:
                    best = score, start, end, points, new_peak
        if best is None:
            log.info("环岛急弯 %.1f m 未找到净距充分且曲率更小的连接，保留原线", a)
            continue
        _, start, end, points, new_peak = best
        result.extend(path.slice_stations_raw(previous, start).points)
        result.extend(points[1:])
        previous = end
        log.info("环岛急弯 %.1f–%.1f m，峰值曲率 %.3f → %.3f /m", start, end, abs(peak), new_peak)
    if not result:
        return path
    result.extend(path.slice_stations_raw(previous, path.length_m).points[1:])
    return type(path)(result, f"{path.name}（环岛急弯过渡）")


def smooth_ramp_entries(path, roads, width, length, *, steering=None):
    """按主路和匝道两侧的实际空间寻找可通行的平顺连接。"""
    reversals = list(_ramp_reversals(path))
    if not reversals:
        log.info("匝道入口 | 未检测到短距离反向急弯 | 沿用 %s", path.name)
        return path
    edges = LaneEdges(roads, longitudinal_only=True)
    result = []
    previous = 0.0
    for a, b, peak in reversals:
        best = None
        counts, examples = Counter(), {}
        # 独立选择两端，主路上可提前靠边，不强求匝道一侧有同样长的直线。
        for lead in (22., 17., 13., 10., 7., 5., 3.):
            for trail in (14., 10., 7., 5., 3.):
                start, end = a - lead, b + trail
                if start < previous + 3.0 or end > path.length_m - 3.0:
                    counts["接点空间不足"] += 1
                    continue
                if math.dist(path.point_at(start)[:2], path.point_at(end)[:2]) < 0.9 * (end - start):
                    counts["偏离支路"] += 1
                    continue
                sections = _ramp_corridor(path, edges, start, end, width / 2)
                before = path.slice_stations_raw(start - 3.0, start)
                after = path.slice_stations_raw(end, end + 3.0)
                for points in _ramp_bridges(path, start, end, sections):
                    local = PolylinePath((*before.points, *points, *after.points))
                    count = math.ceil(local.length_m / 0.3)
                    stations = [i * local.length_m / count for i in range(count + 1)]
                    new_peak, rate, turn = _ramp_quality(local, stations, steering)
                    score = new_peak + 0.025 * rate + 0.04 * turn
                    if new_peak >= peak:
                        counts["曲率未改善"] += 1
                        continue
                    if best and score >= best[0]:
                        counts["评分未改善"] += 1
                        continue
                    reason, value = _ramp_clearance(local, stations, edges, sections, length / 2, width / 2)
                    # 对可能入选的路径按不超过 0.10 m 复核，尤其检查分流鼻端和车尾。
                    if not reason and edges.cells:
                        dense = (i * local.length_m / (3 * count) for i in range(3 * count + 1))
                        reason, value = _ramp_clearance(local, dense, edges, sections, length / 2, width / 2)
                    if reason:
                        counts[reason] += 1
                        examples.setdefault(reason, tuple(round(v, 2) for v in value))
                        continue
                    score += 0.08 * max(0.0, 0.4 - min(value))
                    counts["可行"] += 1
                    if not best or score < best[0]:
                        best = score, start, end, points, new_peak, rate, value
        log.info("匝道入口 %.2f–%.2f m | 原峰值曲率 %.4f /m | 候选统计 %s | 首个受限位置 %s",
                 a, b, peak, dict(counts), examples)
        if not best:
            log.warning("匝道入口 %.2f m | 无可用改进，保留原线和曲率限速", a)
            continue
        _, start, end, points, new_peak, rate, (body, swept) = best
        clearance = f"车身净距 {body:.3f} m | 扫掠净距 {swept:.3f} m" if math.isfinite(body) else "无附近边线"
        log.info("匝道入口选用 %.2f–%.2f m | 峰值曲率 %.4f /m | 比较舵速 %.2f /s | %s",
                 start, end, new_peak, rate, clearance)
        result.extend(path.slice_stations_raw(previous, start).points)
        result.extend(points[1:])
        previous = end
    if not result:
        return path
    result.extend(path.slice_stations_raw(previous, path.length_m).points[1:])
    return type(path)(result, f"{path.name}（匝道过渡）")


def _connect(left, right, edges, half_length, half_width, *,
             left_trim, right_trim, preferred_gap, check_turn_sweep=False, exit_recovery=False,
             min_gap=0.12):
    check_turn_sweep = check_turn_sweep and _is_sharp_join(left, right)
    exit_recovery = exit_recovery and check_turn_sweep
    offsets = _TURN_BRIDGE_OFFSETS if check_turn_sweep else ((0.0, 0.0),)
    scales = (1.05, 1.35, 1.50, 1.65) if exit_recovery else (1.05, 1.35, 1.65)
    recovery_m = _EXIT_RECOVERY_M if exit_recovery else 4
    lateral_margin = _EXIT_LATERAL_MARGIN_M if exit_recovery else _TURN_LATERAL_MARGIN_M
    required_gap = _EXIT_SWEEP_GAP_M if exit_recovery else _TURN_SWEEP_GAP_M
    if exit_recovery:
        # 提前扩大转弯半径、在出口前收舵。保留实际余量来区分不足的候选，
        # 若先膨胀整个车身，多条擦线程度不同的路径会同时得到零净距。
        required_gap += lateral_margin
        lateral_margin = 0.0
    best = None
    for a in left_trim:
        start = left.length_m - a
        before = _pose(left, start)
        for b in right_trim:
            after = _pose(right, b)
            distance = math.dist(before[:2], after[:2])
            heading_delta = abs(math.remainder(after[2] - before[2], math.tau))
            if distance < 0.035 and heading_delta < 0.12:
                return start, b, (before[:2], after[:2])
            if not 0.5 <= distance <= 30.0:
                continue
            # 沿两端车道延长采样，防止把接缝附近的车尾、车头扫过位置截掉。
            lead = [left.point_at(start - d)[:2] for d in (4.0, 3.0, 2.0, 1.0)
                    if check_turn_sweep and start >= d]
            trail = [right.point_at(b + d)[:2] for d in range(1, recovery_m + 1)
                     if check_turn_sweep and b + d <= right.length_m]
            variants = [(scale, None, offsets) for scale in scales]
            if exit_recovery:
                direction = math.copysign(1.0, math.remainder(before[2] - after[2], math.tau))
                early = [(direction * o, direction * v)
                         for o, v in ((0.3, -1.4), (0.5, -1.2), (0.6, -1.5), (0.0, -1.0))]
                variants.extend(((1.55, 1.0, early), (1.35, 1.0, early), (1.55, 0.8, early)))
            for scale, end_scale, shifts in variants:
                nominal = _bezier_bridge(before, after, scale, end_scale=end_scale)
                for offset, variation in shifts:
                    points = _offset_bridge(nominal, offset, variation) if offset or variation else nominal
                    bridge = PolylinePath((*lead, *points, *trail))
                    first, last = len(lead), len(lead) + len(points) - 1
                    stations = bridge._cumulative
                    if stations[last] - stations[first] > 1.65 * distance:
                        continue
                    window = stations[max(0, first - 2):last + 3]
                    peak = max(abs(signed_path_curvature(bridge, s, 1.5)) for s in window)
                    score = (peak + 1.8 * max(0.0, peak - 0.16) + 0.0015 * (a + b)
                             + 0.008 * (abs(offset) + abs(variation)))
                    if exit_recovery:
                        # 净距再宽也不能靠超过转向能力的急弯换取。
                        score += 32.0 * max(0.0, peak - _EXIT_CURVATURE_BUDGET)
                    if best is not None and score >= best[0]:
                        continue
                    nominal_end = window[-1]
                    if exit_recovery:
                        # 舵角和横偏在驶出弯道后仍在收敛，检查到接入直道的恢复段。
                        count = max(1, math.ceil((stations[-1] - stations[first]) / 0.45))
                        step = (stations[-1] - stations[first]) / count
                        window = [stations[first] + j * step for j in range(count + 1)]
                    # 先检查弯心。最小净距只会缩小，累计净距不足只会增加；
                    # 已无机会优于当前最优解就跳过其余车身姿态。
                    mid = len(window) // 2
                    ordered_window = window[mid:] + window[:mid] if check_turn_sweep else window
                    gap, swept_gap = math.inf, math.inf
                    recovery_deficit = 0.0
                    for s in ordered_window:
                        x, y, _ = bridge.point_at(s)
                        yaw = _path_yaw(bridge, s)
                        if s <= nominal_end:
                            gap = min(gap, edges.body_clearance(x, y, yaw, half_length, half_width))
                            if gap < min_gap:
                                break
                        if check_turn_sweep and (swept_gap > 0.0 or exit_recovery):
                            swept = _turn_swept_gap(
                                bridge, s, edges, half_length, half_width, x=x, y=y, yaw=yaw,
                                lateral_margin_m=lateral_margin,
                            )
                            swept_gap = min(swept_gap, swept)
                            if exit_recovery:
                                recovery_deficit += max(0.0, required_gap - swept)
                        candidate_score = (score + 0.24 * max(0.0, preferred_gap - gap)
                                           + 3.2 * max(0.0, required_gap - swept_gap)
                                           + 0.85 * recovery_deficit / len(window))
                        if best is not None and candidate_score >= best[0]:
                            break
                    else:
                        best = candidate_score, start, b, points
    return None if best is None else best[1:]


def mapped_lane_reference(route, roads, vehicle_width_m, vehicle_length_m, *,
                          preferred_gap=0.25, check_turn_sweep=False, sections=None,
                          smooth_sections=False):
    """在可识别到同向车道链且可安全连接时返回新的参考线。"""
    selected = _lane_sections(route, roads) if sections is None else sections
    if len(selected) < 2 or sum(hi - lo for lo, hi, _ in selected) < 0.68 * route.length_m:
        return route
    starts, ends, lanes = zip(*selected)
    gaps = (starts[0], *(b - a for a, b in zip(ends, starts[1:])), route.length_m - ends[-1])
    if max(gaps) > 30.0:
        return route
    edges = LaneEdges(roads, longitudinal_only=True)
    if not edges.cells:
        return route
    half_length, half_width = vehicle_length_m / 2.0, vehicle_width_m / 2.0
    anchors = [route.slice_stations_raw(0.0, max(0.6, starts[0])),
               *lanes, route.slice_stations_raw(min(ends[-1], route.length_m - 0.6), route.length_m)]
    # 出口车道后面可能还有直行车道接缝，按最后一个明显转弯来定位。
    exit_join = max((i for i, (left, right) in enumerate(zip(lanes, lanes[1:]), start=1)
                     if check_turn_sweep and _is_sharp_join(left, right)), default=-1)
    result = []
    previous = 0.0
    for i, (left, right) in enumerate(zip(anchors, anchors[1:])):
        # 两端固定在任务检查点。中间的连接可在原车道内前后展开。
        left_trim = (left.length_m,) if i == 0 else tuple(
            s for s in (0.0, 2.0, 4.0, 6.0, 9.0) if s <= left.length_m / 3.0
        )
        right_trim = (right.length_m,) if i == len(anchors) - 2 else tuple(
            s for s in (0.0, 2.0, 4.0, 6.0, 9.0) if s <= right.length_m / 3.0
        )
        if i == exit_join and right.length_m < _EXIT_RECOVERY_M:
            right_trim = (0.0, 1.0, *right_trim[1:])
        bridge = _connect(left, right, edges, half_length, half_width,
                          left_trim=left_trim, right_trim=right_trim, preferred_gap=preferred_gap,
                          check_turn_sweep=check_turn_sweep, exit_recovery=i == exit_join)
        if (bridge is None and smooth_sections and 0 < i < len(anchors) - 2
                and not _is_sharp_join(left, right)):
            # 岔道标线可能比匹配到的车道中心段更长。沿原车道等到开口，
            # 再连接目标车道；候选和最终参考线都检查车身到虚、实线的净距。
            x, y = left.points[-1]
            yaw = _path_yaw(left, left.length_m)
            dx, dy = right.points[0][0] - x, right.points[0][1] - y
            forward = dx * math.cos(yaw) + dy * math.sin(yaw)
            for advance in (4.0, 8.0, 12.0, 16.0, 20.0):
                if advance >= forward:
                    break
                extended = PolylinePath((*left.points, (x + advance * math.cos(yaw),
                                                        y + advance * math.sin(yaw))))
                bridge = _connect(extended, right, edges, half_length, half_width + _TURN_LATERAL_MARGIN_M,
                                  left_trim=(0.0,), right_trim=right_trim, preferred_gap=preferred_gap,
                                  min_gap=_PATH_BODY_MARGIN_M)
                if bridge is not None:
                    left = extended
                    break
        if bridge is None:
            return route
        finish, following, points = bridge
        if finish - previous > 0.5:
            result.extend(left.slice_stations_raw(previous, finish).points)
        result.extend(points)
        previous = following
    label = "分段平滑车道连接" if smooth_sections else "车道中心连接"
    candidate = type(route)(result, f"{route.name}（{label}）")
    # 全线也要检查，避免某条车道的中心线在另一个道路口切过标线。
    for i in range(math.ceil(candidate.length_m / 0.5) + 1):
        s = min(candidate.length_m, i * 0.5)
        x, y, _ = candidate.point_at(s)
        if edges.body_clearance(x, y, _path_yaw(candidate, s), half_length, half_width) < 0.06:
            return route
    return candidate


def _follows_route_interval(center, route, start, end):
    # 按行驶顺序核对整段，包括地图中心线和平台路线各自的中间点。
    count = max(1, math.ceil(max(center.length_m, end - start) / 2.0))
    for i in range(count + 1):
        fraction = i / count
        if math.dist(route.point_at(start + fraction * (end - start))[:2],
                     center.point_at(fraction * center.length_m)[:2]) > 2.5:
            return False
    return True


def _single_lane_reference(route, roads, width, length, sections=None):
    sections = _lane_sections(route, roads) if sections is None else sections
    if len(sections) != 1:
        return None
    start, end, center = sections[0]
    if start > 1.0 or end < route.length_m - 1.0 or any(
        math.dist(center.points[i], route.points[i]) > 1.0 for i in (0, -1)
    ):
        return None
    if not _follows_route_interval(center, route, 0.0, route.length_m):
        return None
    anchored = type(route)((route.points[0], *center.points[1:-1], route.points[-1]),
                           f"{route.name}（整段车道中心线）")
    candidate = smooth_reference(anchored, roads, width, vehicle_length_m=length, preserve_radius=True)
    edges = LaneEdges(roads, longitudinal_only=True)
    count = math.ceil(candidate.length_m / 0.5)
    for i in range(count + 1):
        s = candidate.length_m * i / count
        x, y, _ = candidate.point_at(s)
        gap = edges.body_clearance(x, y, _path_yaw(candidate, s), length / 2, width / 2)
        if not math.isfinite(gap) or gap < _PATH_BODY_MARGIN_M:
            return None
    return candidate


def _keep_lane_interiors(route, prepared, roads, width, length, preferred_gap):
    """整条车道链无法接通时，逐段保留能独立接回原支路的长弧。"""
    edges = LaneEdges(roads, longitudinal_only=True)
    if not edges.cells:
        return route
    result, previous = [], 0.0
    for lo, hi, lane in prepared:
        if min(hi - lo, lane.length_m) < 40.0 or lo < previous:
            continue
        # 在本段之内留出两段相切连接，不改变其他路口的分支和检查点。
        before = route.slice_stations_raw(lo, lo + 4.0)
        after = route.slice_stations_raw(hi - 4.0, hi)
        trims = (12.0, 16.0, 18.0)
        entry = _connect(before, lane, edges, length / 2, width / 2, left_trim=(0.0,),
                         right_trim=trims, preferred_gap=preferred_gap)
        exit_ = _connect(lane, after, edges, length / 2, width / 2, left_trim=trims,
                         right_trim=(0.0,), preferred_gap=preferred_gap)
        if entry is None or exit_ is None:
            continue
        middle = lane.slice_stations_raw(entry[1], exit_[0])
        local = PolylinePath((*before.points, *entry[2], *middle.points, *exit_[2], *after.points))
        if not _follows_route_interval(local, route, lo, hi):
            continue
        # 同时检查两处接缝和内部各点，拒绝为了接回原线而引入的新急弯。
        count = math.ceil(local.length_m / 0.4)
        for j in range(count + 1):
            s = j * local.length_m / count
            x, y, _ = local.point_at(s)
            gap = edges.body_clearance(x, y, _path_yaw(local, s), length / 2, width / 2)
            if gap < 0.12 or abs(signed_path_curvature(local, s, 1.5)) > 0.14:
                break
        else:
            result.extend(route.slice_stations_raw(previous, lo + 4.0).points)
            result.extend((*entry[2], *middle.points, *exit_[2]))
            previous = hi - 4.0
    if not result:
        return route
    result.extend(route.slice_stations_raw(previous, route.length_m).points)
    return type(route)(result, f"{route.name}（局部平滑车道连接）")


def _smooth_lane_sections(route, sections, roads, width, length, preferred_gap, check_turn_sweep):
    """先平滑每段车道，再用同一套整车净距约束连接各段。"""
    if sum(hi - lo for lo, hi, _ in sections) < 0.68 * route.length_m:
        return route
    spans = []
    for lo, hi, center in sections:
        if not _follows_route_interval(center, route, lo, hi):
            continue
        if spans and abs(lo - spans[-1][1]) < 2.5:
            begin, _, previous = spans[-1]
            if (math.dist(previous.points[-1], center.points[0]) < 0.35
                    and math.cos(_path_yaw(previous, previous.length_m) - _path_yaw(center, 0.0)) > 0.99):
                # 同一圆弧跨过地图分段时，滤波窗口也要跨过接点。
                # 否则两段各自的端点延拓会在弯心制造一次先回正再打舵。
                spans[-1] = begin, hi, PolylinePath((*previous.points, *center.points))
                continue
        if spans and lo - spans[-1][1] > 24.0:
            # 同向短开口优先直接相切，避免在长弧中间插入一小截偏离车道的折线。
            _, last, previous = spans[-1]
            direct = (lo - last <= 30.0 and not _is_sharp_join(previous, center)
                      and math.dist(previous.points[-1], center.points[0]) >= 0.5
                      and _follows_route_interval(PolylinePath((previous.points[-1], center.points[0])),
                                                 route, last, lo))
            if not direct:
                begin, end = last + 9.0, lo - 9.0
                spans.append((begin, end, route.slice_stations_raw(begin, end)))
        spans.append((lo, hi, center))

    if not spans:
        return route
    if len(spans) == 1:
        candidate = _single_lane_reference(route, roads, width, length, spans)
        return route if candidate is None else candidate

    prepared = []
    for index, (lo, hi, center) in enumerate(spans):
        # 路线检查点可能偏离地图中心数十厘米。分散到邻近一段车道内，
        # 避免末端为了移回检查点而生出一个极短的急弯。
        points = list(center.points)
        for endpoint, active in ((0, index == 0 and lo < 1.0),
                                 (-1, index == len(spans) - 1 and hi > route.length_m - 1.0)):
            if not active or math.dist(points[endpoint], route.points[endpoint]) > 1.0:
                continue
            dx = route.points[endpoint][0] - points[endpoint][0]
            dy = route.points[endpoint][1] - points[endpoint][1]
            if (check_turn_sweep and endpoint == -1 and center.length_m < _EXIT_RECOVERY_M
                    and math.hypot(dx, dy) <= 0.45 and index > 0
                    and _is_sharp_join(spans[index - 1][2], center)):
                # 出弯后不足一个回正区间时，在连接段完成对齐，末段保留车道切向。
                points = [(x + dx, y + dy) for x, y in points]
                continue
            taper = min(12.0, center.length_m / 2)
            for j, station in enumerate(center._cumulative):
                distance = station if endpoint == 0 else center.length_m - station
                if distance < taper:
                    t = 1.0 - distance / taper
                    weight = t * t * (3.0 - 2.0 * t)
                    points[j] = points[j][0] + weight * dx, points[j][1] + weight * dy
        anchored = PolylinePath(points)
        lane = smooth_reference(anchored, roads, width, vehicle_length_m=length, preserve_radius=True)
        prepared.append((lo, hi, lane))
    candidate = mapped_lane_reference(route, roads, width, length, preferred_gap=preferred_gap,
                                      check_turn_sweep=check_turn_sweep, sections=prepared, smooth_sections=True)
    if candidate is route:
        log.info("车道链未能整段接通，逐段检查可保留的车道内部路线")
        return _keep_lane_interiors(route, prepared, roads, width, length, preferred_gap)
    return candidate


def _signal_turn_reference(route, roads, width, length, sections):
    """用匹配的进出口确定路口开口，在选定支路内拟合一段连续转弯。"""
    if len(sections) != 2:
        return None
    (start, entry, incoming), (exit_s, end, outgoing) = sections
    if (start > 1.0 or end < route.length_m - 1.0 or not 5.0 < exit_s - entry < 45.0
            or not _is_sharp_join(incoming, outgoing)):
        return None
    edges = LaneEdges(roads, longitudinal_only=True)
    if not edges.cells:
        return None
    left = route.slice_stations_raw(0.0, entry)
    right = route.slice_stations_raw(exit_s, route.length_m)
    opening = route.slice_stations_raw(entry, exit_s)
    best = None
    for scale in (1.05, 1.20, 1.35):
        points = _bezier_bridge(_pose(left, left.length_m), _pose(right, 0.0), scale)
        bridge = PolylinePath(points)
        if (any(opening.project(x, y).distance_m > 1.5 for x, y in points)
                or any(bridge.project(x, y).distance_m > 1.5 for x, y in opening.points)):
            continue
        path = type(route)((*left.points, *points, *right.points), f"{route.name}（路口转弯连接）")
        count = math.ceil(path.length_m / 0.4)
        peak = 0.0
        for i in range(count + 1):
            s = path.length_m * i / count
            x, y, _ = path.point_at(s)
            yaw = _path_yaw(path, s)
            if _turn_swept_gap(path, s, edges, length / 2, width / 2,
                               x=x, y=y, yaw=yaw) < _TURN_SWEEP_GAP_M:
                break
            peak = max(peak, abs(signed_path_curvature(path, s, 1.5)))
        else:
            if best is None or peak < best[0]:
                best = peak, path
    return best[1] if best is not None else None


def prepare_road_reference(route, roads, vehicle_width_m, vehicle_length_m, *,
                           preferred_gap=0.25, check_local_curvature=False, check_turn_sweep=False,
                           prefer_single_lane=False, smooth_lane_sections=False, signal_turn=False):
    """优先修复确有尖角的接缝，普通道路沿用带整车净距的平滑。"""
    sections = (_lane_sections(route, roads, include_short_ends=smooth_lane_sections)
                if roads and (prefer_single_lane or smooth_lane_sections or signal_turn) else None)
    if sections and prefer_single_lane:
        candidate = _single_lane_reference(route, roads, vehicle_width_m, vehicle_length_m, sections)
        if candidate is not None:
            return candidate
    if smooth_lane_sections and sections and len(sections) >= 2:
        candidate = _smooth_lane_sections(route, sections, roads, vehicle_width_m, vehicle_length_m,
                                          preferred_gap, check_turn_sweep)
        if candidate is not route:
            return candidate
    smoothed = smooth_reference(
        route, roads, vehicle_width_m, vehicle_length_m=vehicle_length_m,
    )
    if not roads:
        return smoothed

    def peak(path):
        count = math.ceil(path.length_m / 0.5)
        stations = [i * path.length_m / count for i in range(count + 1)]
        curvatures = [signed_path_curvature(path, s) for s in stations]
        if check_local_curvature:
            curvatures = limiting_path_curvatures(path, stations, curvatures)
        return max(map(abs, curvatures))

    before = peak(smoothed)
    if signal_turn and sections:
        candidate = _signal_turn_reference(route, roads, vehicle_width_m, vehicle_length_m, sections)
        if candidate is not None and peak(candidate) <= before:
            return candidate
    if before < 0.14 and not check_turn_sweep:
        return smoothed
    candidate = mapped_lane_reference(
        route, roads, vehicle_width_m, vehicle_length_m, preferred_gap=preferred_gap,
        check_turn_sweep=check_turn_sweep, sections=sections,
    )
    if candidate is route:
        return smoothed
    after = peak(candidate)
    if after < 0.85 * before:
        return candidate
    if check_turn_sweep and after <= max(0.24, 1.10 * before):
        edges = LaneEdges(roads, longitudinal_only=True)
        half_length, half_width = vehicle_length_m / 2.0, vehicle_width_m / 2.0

        def clearance_loss(path):
            loss = 0.0
            for i in range(math.ceil(path.length_m / 0.5) + 1):
                s = min(i * 0.5, path.length_m)
                x, y = path.point_at(s)[:2]
                yaw = _path_yaw(path, s)
                gap = _turn_swept_gap(path, s, edges, half_length, half_width, x=x, y=y, yaw=yaw)
                loss += max(0.0, _TURN_SWEEP_GAP_M - gap)
            return loss

        # 即使全线最大曲率变化很小，只要能给转弯扫掠增加余量，也接受新连接。
        if clearance_loss(candidate) < clearance_loss(smoothed):
            return candidate
    return smoothed
