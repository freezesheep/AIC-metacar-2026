"""在平台车道边线内平滑参考线，构造有符号曲率和逐段速度计划。"""

import math
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass

from .geometry import STEERING_SPEED_LOSS, point_xy, steering_speed_limit_sq

_SAMPLE_M = 0.50
_SMOOTH_RADIUS_M = 11.0
_SMOOTH_TRANSITION_M = 7.0
_CURVATURE_RADIUS_M = 3.0
_SHORT_SPEED_PEAK_M = 10.0
_SMOOTH_SHORT_SPEED_PEAK_M = 14.0
_PATH_BODY_MARGIN_M = 0.25
_MAP_GEOMETRY_TOLERANCE_M = 0.035
_MAX_LANE_OFFSET_M = 0.55
_MAX_CLEARANCE_REPAIR_M = 1.10
_LANE_OFFSET_SMOOTH_M = 16.0
_LANE_TANGENT_RESERVE_M = 0.10
_MODEL_POSITION_MARGIN_M = 0.12
_STEERING_RESPONSE_VARIATION = 0.11
_STEERING_SETTLE_S = 0.08
_STEERING_PLAN_FRACTION = 0.80


def signed_path_curvature(path, station, radius_m=_CURVATURE_RADIUS_M):
    """用一定弧长范围内的三点估计曲率，左转为正。"""
    a, b, c = (path.point_at(s)[:2] for s in (station - radius_m, station, station + radius_m))
    cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
    product = math.dist(a, b) * math.dist(b, c) * math.dist(a, c)
    return 2.0 * cross / product if product > 1e-4 else 0.0


def limiting_path_curvatures(path, stations, broad_curvatures):
    """捕捉较宽估计窗可能平均掉的急弯，用相邻样点抑制折线噪声。"""
    radius = 1.5
    local = [signed_path_curvature(path, s, radius) for s in stations]
    result = list(broad_curvatures)
    for i in range(1, len(local) - 1):
        if min(stations[i], path.length_m - stations[i]) < radius:
            continue
        average = (local[i - 1] + 2.0 * local[i] + local[i + 1]) / 4.0
        result[i] = max((result[i], average), key=abs)
    return result


def opposite_curve_peaks(stations, curvatures, max_span_m):
    """找出短距离内相反的两次转向峰值，忽略长缓弯和采样噪声。"""
    peaks = []
    for i, k in enumerate(curvatures):
        if abs(k) < 0.025:
            continue
        if (peaks and k * curvatures[peaks[-1]] > 0
                and stations[i] - stations[peaks[-1]] <= max_span_m):
            if abs(k) > abs(curvatures[peaks[-1]]):
                peaks[-1] = i
        else:
            peaks.append(i)
    for i, j in zip(peaks, peaks[1:]):
        if curvatures[i] * curvatures[j] < 0 and stations[j] - stations[i] <= max_span_m:
            yield i, j


class LaneEdges:
    """按网格查询平台公开的车道线。"""

    _CELL_M = 6.0

    def __init__(self, roads, *, longitudinal_only=False, allow_dashed_crossing=False):
        self.cells = defaultdict(list)
        seen = set()
        for road in roads:
            for lane in getattr(road, "lanes", ()):
                for border in (getattr(lane, "left_border", None),
                               getattr(lane, "right_border", None)):
                    kind = getattr(getattr(border, "type", None), "name", "")
                    if longitudinal_only and kind in ("STOP_LINE", "ZEBRA_CROSSING"):
                        continue
                    if allow_dashed_crossing and kind == "DASH_LINE":
                        continue
                    points = [point_xy(point) for point in getattr(border, "path_points", ())]
                    for (ax, ay), (bx, by) in zip(points, points[1:]):
                        key = tuple(sorted(((ax, ay), (bx, by))))
                        if key in seen:
                            continue
                        dx, dy = bx - ax, by - ay
                        length_sq = dx * dx + dy * dy
                        if length_sq <= 1e-8:
                            continue
                        seen.add(key)
                        segment = ax, ay, dx, dy, length_sq
                        x0, x1 = sorted((self._cell(ax), self._cell(bx)))
                        y0, y1 = sorted((self._cell(ay), self._cell(by)))
                        for i in range(x0 - 1, x1 + 2):
                            for j in range(y0 - 1, y1 + 2):
                                self.cells[i, j].append(segment)

    @classmethod
    def _cell(cls, coordinate):
        return math.floor(coordinate / cls._CELL_M)

    def clearance(self, point):
        x, y = point
        best = math.inf
        for ax, ay, dx, dy, length_sq in self.cells.get((self._cell(x), self._cell(y)), ()):
            u = ((x - ax) * dx + (y - ay) * dy) / length_sq
            u = min(1.0, max(0.0, u))
            best = min(best, math.hypot(x - ax - u * dx, y - ay - u * dy))
        return best

    def body_clearance(self, x, y, yaw, half_length, half_width):
        """车身矩形到边线线段的保守净距，相交时为零。"""
        ux, uy = math.cos(yaw), math.sin(yaw)
        nearest = math.inf
        for ax, ay, dx, dy, length_sq in self.cells.get((self._cell(x), self._cell(y)), ()):
            px, py = ax - x, ay - y
            along0, side0 = px * ux + py * uy, py * ux - px * uy
            along_delta, side_delta = dx * ux + dy * uy, dy * ux - dx * uy
            along1, side1 = along0 + along_delta, side0 + side_delta
            along_gap = max(min(along0, along1) - half_length, -half_length - max(along0, along1))
            side_gap = max(min(side0, side1) - half_width, -half_width - max(side0, side1))
            normal_gap = (abs(along0 * side_delta - side0 * along_delta)
                          - half_length * abs(side_delta) - half_width * abs(along_delta)) / math.sqrt(length_sq)
            nearest = min(nearest, max(0.0, along_gap, side_gap, normal_gap))
            if nearest == 0.0:
                break
        return nearest

    def lane_bounds(self, x, y, yaw, half_length, *, open_sides=False):
        """取车头至车尾范围内最近的两侧标线，返回局部坐标中的右、左边界。"""
        ux, uy = math.cos(yaw), math.sin(yaw)
        right, left = -math.inf, math.inf
        for ax, ay, dx, dy, _ in self.cells.get((self._cell(x), self._cell(y)), ()):
            along = (ax - x) * ux + (ay - y) * uy
            side = (ay - y) * ux - (ax - x) * uy
            along_step, side_step = dx * ux + dy * uy, dy * ux - dx * uy
            if abs(along_step) <= 1e-6:
                if abs(along) > half_length:
                    continue
                first, last = 0.0, 1.0
            else:
                first, last = sorted(((-half_length - along) / along_step,
                                      (half_length - along) / along_step))
                first, last = max(0.0, first), min(1.0, last)
                if last < first:
                    continue
            near, far = sorted((side + first * side_step, side + last * side_step))
            if near > 0.0:
                left = min(left, near)
            elif far < 0.0:
                right = max(right, far)
            else:
                return None
        if open_sides or -5.0 < right < left < 5.0:
            return right, left
        return None


def _fit_lane_reference(path, edges, half_length, half_width):
    """在车身能通过的区间拟合参考线，为左右两侧平衡跟踪余量。"""
    count = math.ceil(path.length_m / _SAMPLE_M)
    step = path.length_m / count
    stations = [i * step for i in range(count + 1)]
    points = [path.point_at(s)[:2] for s in stations]
    points[0], points[-1] = path.points[0], path.points[-1]
    headings = [_path_yaw(path, s) for s in stations]
    body_gaps = [edges.body_clearance(x, y, yaw, half_length, half_width)
                 for (x, y), yaw in zip(points, headings)]
    normals = [(-math.sin(yaw), math.cos(yaw)) for yaw in headings]
    wanted = [0.0] * len(points)
    corridors = [None] * len(points)
    for i in range(1, count):
        x, y = points[i]
        bounds = edges.lane_bounds(x, y, headings[i], half_length)
        if bounds is None:
            continue
        right, left = bounds
        reserve = min(_PATH_BODY_MARGIN_M + _LANE_TANGENT_RESERVE_M,
                      max(0.0, (left - right) / 2.0 - half_width))
        low = right + half_width + reserve
        high = left - half_width - reserve
        max_offset = _MAX_LANE_OFFSET_M
        if body_gaps[i] < _PATH_BODY_MARGIN_M:
            # 原路线越贴线，越需要在同一条车道内向可通行区中部让出空间。
            needed = max(0.0, low, -high)
            repair = 1.0 - body_gaps[i] / _PATH_BODY_MARGIN_M
            max_offset += repair * (_MAX_CLEARANCE_REPAIR_M - _MAX_LANE_OFFSET_M)
            max_offset = min(_MAX_CLEARANCE_REPAIR_M, max(max_offset, needed))
        low = max(-max_offset, low)
        high = min(max_offset, high)
        if low > high:
            continue
        corridors[i] = bounds
        # 车辆中心靠近可通行区域中点时，左右两侧中较小的余量最大。
        center_offset = (right + left) / 2.0
        wanted[i] = min(high, max(low, center_offset))

    if not any(abs(offset) > 0.01 for offset in wanted):
        return path
    radius = max(1, math.ceil(_LANE_OFFSET_SMOOTH_M / step))
    weights = [0.5 * (1 + math.cos(math.pi * i / radius)) for i in range(radius + 1)]
    offsets = []
    for i in range(count + 1):
        window = range(max(0, i - radius), min(count + 1, i + radius + 1))
        weight_sum = sum(weights[abs(i - j)] for j in window)
        offsets.append(sum(wanted[j] * weights[abs(i - j)] for j in window) / weight_sum)
    # 端点、地图开口和换道接缝固定，附近的偏移连续收敛到零。
    strengths = [1.0 if bounds is not None else 0.0 for bounds in corridors]
    exit_blend_m = 2.0 * half_length
    for _ in range(4):
        result = []
        invalid = []
        for i, ((x, y), (nx, ny)) in enumerate(zip(points, normals)):
            reduction = max(((1.0 - strengths[j]) * weights[abs(i - j)]
                             for j in range(max(1, i - radius), min(count, i + radius + 1))), default=0.0)
            # 入口的横移从上一个任务的航向缓慢展开，末端收回到平台检查点。
            endpoint_fraction = min(1.0, i * step / _LANE_OFFSET_SMOOTH_M,
                                    (count - i) * step / exit_blend_m)
            endpoint_blend = 0.5 * (1.0 - math.cos(math.pi * endpoint_fraction))
            offset = offsets[i] * (1.0 - reduction) * endpoint_blend
            bounds = corridors[i]
            if bounds is not None and not bounds[0] < offset < bounds[1]:
                invalid.append(i)
            result.append((x + nx * offset, y + ny * offset))
        for i, ((x, y), nominal) in enumerate(zip(result, body_gaps)):
            ax, ay = result[max(0, i - 2)]
            bx, by = result[min(count, i + 2)]
            yaw = math.atan2(by - ay, bx - ax)
            gap = edges.body_clearance(x, y, yaw, half_length, half_width)
            if ((nominal > 0.0 and gap <= 0.0)
                    or gap + _MAP_GEOMETRY_TOLERANCE_M < min(_PATH_BODY_MARGIN_M, nominal)):
                invalid.append(i)
        if not invalid:
            return type(path)(result, f"{path.name}（车道内拟合）")
        for i in invalid:
            strengths[i] = 0.0
    return path


def _window_average(samples, radius):
    """等弧长对称滤波，两端镜像延拓，固定任务检查点。"""
    weights = [(1.0 + math.cos(math.pi * i / radius)) / 2.0
               for i in range(-radius + 1, radius)]
    start_x, start_y = samples[0]
    end_x, end_y = samples[-1]
    left = [(2 * start_x - x, 2 * start_y - y) for x, y in reversed(samples[1:radius])]
    right = [(2 * end_x - x, 2 * end_y - y) for x, y in reversed(samples[-radius:-1])]
    padded = left + samples + right
    result = []
    total = sum(weights)
    for i in range(len(samples)):
        window = padded[i:i + len(weights)]
        x = sum(w * x for w, (x, _) in zip(weights, window)) / total
        y = sum(w * y for w, (_, y) in zip(weights, window)) / total
        result.append((x, y))
    result[0], result[-1] = samples[0], samples[-1]
    return result


def smooth_reference(path, roads, vehicle_width_m, *, vehicle_length_m=None, follow_lane_center=True,
                     smoothing_radius_m=None, preserve_radius=False):
    """在车道余量内平滑弯道，靠近边线时逐步减小平滑量。"""
    if len(path.points) <= 2:
        return path
    count = math.ceil(path.length_m / _SAMPLE_M)
    step = path.length_m / count
    samples = [path.point_at(step * i)[:2] for i in range(count + 1)]
    samples[0], samples[-1] = path.points[0], path.points[-1]
    edges = LaneEdges(roads, longitudinal_only=vehicle_length_m is not None,
                      allow_dashed_crossing=not follow_lane_center)
    radius_m = smoothing_radius_m or (_SMOOTH_RADIUS_M if edges.cells else 8.0)
    radius = min(count, max(2, math.ceil(radius_m / step)))
    smoothed = _window_average(samples, radius)
    if preserve_radius:
        # 对中心线直接平均会缩小弯道半径，触发净距约束逐点退回折线。
        # 用第二次平均估计内缩量，消掉一阶偏差，再做原有整车净距检查。
        twice = _window_average(smoothed, radius)
        smoothed = [(2 * x - u, 2 * y - v) for (x, y), (u, v) in zip(smoothed, twice)]

    clearance = [edges.clearance(point) for point in samples]
    safe = vehicle_width_m * 0.5 + 0.15

    def body_gaps(points):
        for i, (x, y) in enumerate(points):
            ax, ay = points[max(0, i - 2)]
            bx, by = points[min(count, i + 2)]
            yaw = math.atan2(by - ay, bx - ax)
            yield edges.body_clearance(x, y, yaw, vehicle_length_m / 2.0, vehicle_width_m / 2.0)

    body_limits = None
    if vehicle_length_m is not None and edges.cells:
        body_limits = [min(_PATH_BODY_MARGIN_M, gap) for gap in body_gaps(samples)]

    def allowed(index, point):
        shift = math.dist(samples[index], point)
        if not math.isfinite(clearance[index]):
            return shift <= 0.35
        # 限制移动距离，避免从边线一侧直接跳到另一侧。
        return (shift <= min(0.60, clearance[index])
                and edges.clearance(point) + 0.015 >= min(safe, clearance[index]))

    offsets = [(sx - x, sy - y) for (x, y), (sx, sy) in zip(samples, smoothed)]
    strengths = [1.0] * len(samples)
    for i, ((x, y), (dx, dy)) in enumerate(zip(samples, offsets)):
        if allowed(i, smoothed[i]):
            continue
        low, high = 0.0, 1.0
        for _ in range(6):
            mid = 0.5 * (low + high)
            if allowed(i, (x + mid * dx, y + mid * dy)):
                low = mid
            else:
                high = mid
        strengths[i] = low

    reach = max(1, math.ceil(_SMOOTH_TRANSITION_M / step))
    taper = [0.5 * (1.0 + math.cos(math.pi * i / reach)) for i in range(reach + 1)]
    smoothed_path = path
    for _ in range(3 if body_limits is None else 4):
        result = []
        for i, ((x, y), (dx, dy)) in enumerate(zip(samples, offsets)):
            nearby = range(max(0, i - reach), min(count + 1, i + reach + 1))
            # 把每个位置因边界而减弱的平滑量平缓传到附近弧长。
            reduction = max((1.0 - strengths[j]) * taper[abs(i - j)] for j in nearby)
            result.append((x + (1.0 - reduction) * dx, y + (1.0 - reduction) * dy))
        invalid = [i for i, point in enumerate(result) if not allowed(i, point)]
        if body_limits is not None:
            invalid.extend(i for i, (gap, required) in enumerate(zip(body_gaps(result), body_limits))
                           if gap + _MAP_GEOMETRY_TOLERANCE_M < required
                           or (gap <= 0.0 < required))
        if not invalid:
            smoothed_path = type(path)(result, f"{path.name}（弯道平滑）")
            break
        for i in invalid:
            strengths[i] = 0.0
    if body_limits is not None and follow_lane_center:
        return _fit_lane_reference(smoothed_path, edges, vehicle_length_m / 2.0, vehicle_width_m / 2.0)
    return smoothed_path


def _path_yaw(path, station):
    ax, ay, _ = path.point_at(station - 0.75)
    bx, by, _ = path.point_at(station + 0.75)
    return math.atan2(by - ay, bx - ax)


@dataclass(frozen=True)
class Bend:
    start_m: float
    end_m: float
    peak_curvature_1pm: float


@dataclass(frozen=True)
class CurveSpeedSettings:
    """速度规划所需的参数，供自带路口或并线控制器的任务使用。"""

    cruise_speed_mps: float
    curve_lateral_accel_mps2: float
    target_drop_rate_mps2: float
    target_rise_rate_mps2: float
    wheelbase_m: float
    wheel_angle_per_steer_rad: float
    max_steering: float
    min_curve_speed_mps: float = 1.0
    steering_slew_per_s: float = 2.5
    smooth_curve_control: bool = False


class OffsetReference:
    """采样实际的横向变道轨迹，并保留它与原车道的里程对应关系。"""

    def __init__(self, base_path, offset_point, name):
        count = math.ceil(base_path.length_m / _SAMPLE_M)
        points, stations = [], []
        for i in range(count + 1):
            station = base_path.length_m * i / count
            point = offset_point(station)
            if not points or math.dist(points[-1], point) >= 1e-3:
                points.append(point)
                stations.append(station)
        self.path = type(base_path)(points, name)
        self.base_stations = stations

    def station_at(self, base_station):
        stations = self.base_stations
        if base_station <= stations[0]:
            return 0.0
        if base_station >= stations[-1]:
            return self.path.length_m
        index = bisect_right(stations, base_station) - 1
        fraction = (base_station - stations[index]) / (stations[index + 1] - stations[index])
        start, end = self.path._cumulative[index:index + 2]
        return start + fraction * (end - start)


def intersection_arrival_samples(plan, station, speed, horizon, step, accel, nominal_speed, limit_at):
    """在每个预测时刻覆盖常规慢速通过与按曲线放行之间的整段位置。"""
    slow_s = planned_s = station
    slow_v, planned_v = min(speed, nominal_speed), speed
    samples = []
    t = step
    while t <= horizon + 1e-9:
        slow_v = min(nominal_speed, slow_v + accel * step)
        slow_s = min(plan.path.length_m, slow_s + slow_v * step)
        road_limit = plan.speed_at(planned_s, plan.path.length_m - planned_s, planned_v)[0]
        planned_v = max(planned_v - plan.settings.target_drop_rate_mps2 * step,
                        min(limit_at(planned_s), road_limit, planned_v + accel * step))
        planned_s = min(plan.path.length_m, planned_s + planned_v * step)
        span = planned_s - slow_s
        count = max(1, math.ceil(abs(span) / 0.5))
        points = [plan.path.point_at(slow_s + span * i / count)[:2] for i in range(count + 1)]
        samples.append((t, points, 0.5 * abs(span) / count))
        t += step
    return samples


class SteeringResponse:
    """根据平台转向响应估算弯中舵角、可行车速和跟踪余量。"""

    def __init__(self, settings):
        self.settings = settings

    def command(self, curvature, speed):
        settings = self.settings
        requested = curvature * (1.0 + STEERING_SPEED_LOSS * speed * speed)
        return -math.atan(settings.wheelbase_m * requested) / settings.wheel_angle_per_steer_rad

    def feasible_speed_sq(self, curvature, limit_sq):
        settings = self.settings
        angle = settings.wheel_angle_per_steer_rad * settings.max_steering * _STEERING_PLAN_FRACTION
        speed_sq = steering_speed_limit_sq(curvature, settings.wheelbase_m, angle)
        return min(limit_sq, max(settings.min_curve_speed_mps**2, speed_sq))

    def transition_speed_sq(self, first_curvature, last_curvature, distance, limit_sq):
        """弯道连接段须给方向盘留出建立舵角的时间。"""
        rate = self.settings.steering_slew_per_s * _STEERING_PLAN_FRACTION

        def feasible(speed_sq):
            speed = math.sqrt(speed_sq)
            turn = self.command(last_curvature, speed) - self.command(first_curvature, speed)
            return abs(turn) * speed <= rate * distance

        if feasible(limit_sq):
            return limit_sq
        low, high = min(limit_sq, self.settings.min_curve_speed_mps**2), limit_sq
        for _ in range(8):
            mid = (low + high) / 2.0
            if feasible(mid):
                low = mid
            else:
                high = mid
        return low

    def lookahead(self, curvature, speed):
        settings = self.settings
        return max(settings.lookahead_min_m,
                   min(settings.lookahead_max_m, 0.35 / max(abs(curvature), 1e-4),
                       settings.lookahead_min_m + settings.lookahead_speed_gain_s * speed))

    def tracking_margin(self, curvature, speed, half_length):
        # 用曲率误差对应的稳态横偏和舵角建立过程中的航向误差留出车身余量。
        lookahead = self.lookahead(curvature, speed)
        offset = 0.5 * lookahead**2 * abs(curvature) * _STEERING_RESPONSE_VARIATION
        yaw_span = abs(curvature) * speed * _STEERING_SETTLE_S
        return _MODEL_POSITION_MARGIN_M + offset + half_length * yaw_span

    def center_preview_s(self, delay_s, speed):
        # 参考线跟踪的是车身中心。以半轴距估计其相对后轴的提前量，
        # 防止短弯在车身中心已提前切入时还叠加完整的转向前馈距离。
        return max(0.0, delay_s - 0.5 * self.settings.wheelbase_m / max(0.1, speed))

    def track_command(self, plan, projection, yaw, speed, *, travel_yaw=None,
                      preview_s=None, slip_gain=0.85, max_slip_rad=0.16, position=None):
        if preview_s is None:
            preview_s = 0.24 if getattr(self.settings, "smooth_curve_control", False) else 0.16
        station = projection.station_m
        preview = station + preview_s * speed
        if position is not None and station == 0.0:
            # 平台可在检查点前切换任务，投影钳在零时需扣掉到起点的距离。
            x0, y0, yaw0 = plan.path.point_at(0.0)
            along = (position[0] - x0) * math.cos(yaw0) + (position[1] - y0) * math.sin(yaw0)
            preview = max(0.0, preview + min(0.0, along))
        curvature = plan.curvature_at(preview)
        lookahead = self.lookahead(curvature, speed)
        if travel_yaw is not None:
            slip = math.remainder(travel_yaw - yaw, math.tau)
            yaw += slip_gain * max(-max_slip_rad, min(max_slip_rad, slip))
        heading_error = math.remainder(_path_yaw(plan.path, station) - yaw, math.tau)
        curvature += (2.0 * math.sin(heading_error) / lookahead
                      - 2.0 * projection.lateral_m / lookahead**2)
        return self.command(curvature, speed)

    def smooth_command(self, target, previous, step_s):
        target = max(-self.settings.max_steering, min(self.settings.max_steering, target))
        max_change = self.settings.steering_slew_per_s * step_s
        change = (target - previous) * -math.expm1(-step_s / 0.08)
        return previous + max(-max_change, min(max_change, change))


class CurvePlan:
    """同一条参考线上的有符号曲率、弯道区间和速度包络。"""

    def __init__(self, path, settings, *, steering=None, roads=(), vehicle_size=None,
                 include_finish=True, cruise_speed_mps=None, allow_dashed_crossing=False):
        self.path = path
        self.settings = settings
        self.steering = steering
        self.include_finish = include_finish
        self.cruise_mps = (settings.cruise_speed_mps if cruise_speed_mps is None
                           else cruise_speed_mps)
        smooth_control = getattr(settings, "smooth_curve_control", False)
        self.brake_preview_s = 0.52 if smooth_control else 0.35
        count = math.ceil(path.length_m / _SAMPLE_M)
        self.step_m = path.length_m / count
        self.stations = [i * self.step_m for i in range(count + 1)]
        self.curvatures = [self._curvature(s) for s in self.stations]
        self.bends = self._bends()
        self.bend_ends = [bend.end_m for bend in self.bends]
        limiting_curvatures = (
            limiting_path_curvatures(path, self.stations, self.curvatures)
            if smooth_control else self.curvatures
        )
        curve_limits = [self.curve_limit_sq(curvature) for curvature in limiting_curvatures]
        if steering is not None:
            curve_limits = [steering.feasible_speed_sq(curvature, limit)
                            for curvature, limit in zip(limiting_curvatures, curve_limits)]
            if smooth_control:
                for i, limit in enumerate(curve_limits):
                    first, last = max(0, i - 2), min(count, i + 2)
                    curve_limits[i] = steering.transition_speed_sq(
                        self.curvatures[first], self.curvatures[last],
                        (last - first) * self.step_m, limit,
                    )
            if roads and vehicle_size is not None:
                edges = LaneEdges(roads, longitudinal_only=True, allow_dashed_crossing=allow_dashed_crossing)
                self._limit_for_tracking(curve_limits, limiting_curvatures, steering, edges, vehicle_size)
        steady_limits = self._suppress_short_speed_peaks(curve_limits, smooth_control)
        span = getattr(settings, "reverse_bend_span_m", 0.0)
        if span > 0:
            # 让 v² 随弧长线性变化。整条线一起下移到满足局部限速，
            # 避免刚过第一个弯心时逐点截断产生先慢后快的补油。
            for first, last in opposite_curve_peaks(self.stations, limiting_curvatures, span):
                start, end = steady_limits[first], steady_limits[last]
                delta = (end - start) / (last - first)
                delta = max(-2 * self.step_m * settings.target_drop_rate_mps2,
                            min(2 * self.step_m * settings.target_rise_rate_mps2, delta))
                indices = range(first, last + 1)
                intercept = min(steady_limits[i] - delta * (i - first) for i in indices)
                for i in indices:
                    limit = max(settings.min_curve_speed_mps**2, intercept + delta * (i - first))
                    steady_limits[i] = min(steady_limits[i], limit)
        limits = [min(limit, self.finish_limit_sq(path.length_m - station))
                  for station, limit in zip(self.stations, steady_limits)]
        # 先从后往前传递减速约束，再从前往后传递加速约束。
        brake_delta = 2.0 * settings.target_drop_rate_mps2 * self.step_m
        for i in range(count - 1, -1, -1):
            limits[i] = min(limits[i], limits[i + 1] + brake_delta)
        self.braking_sq = limits
        self.speed_sq = limits.copy()
        drive_delta = 2.0 * settings.target_rise_rate_mps2 * self.step_m
        for i in range(1, count + 1):
            self.speed_sq[i] = min(self.speed_sq[i], self.speed_sq[i - 1] + drive_delta)

    def _limit_for_tracking(self, limits, curvatures, steering, edges, vehicle_size):
        half_length, half_width = (dimension / 2.0 for dimension in vehicle_size)
        for i, (station, curvature, limit) in enumerate(zip(self.stations, curvatures, limits)):
            if abs(curvature) < 0.002:
                continue
            x, y, _ = self.path.point_at(station)
            yaw = _path_yaw(self.path, station)
            clearance = edges.body_clearance(x, y, yaw, half_length, half_width)
            # 接缝处不可用的走廊由路径几何处理，误差余量仅用于可用的净距。
            if clearance < _PATH_BODY_MARGIN_M or clearance >= steering.tracking_margin(
                    curvature, math.sqrt(limit), half_length):
                continue
            low = min(limit, steering.settings.min_curve_speed_mps**2)
            high = limit
            for _ in range(7):
                mid = (low + high) / 2.0
                if steering.tracking_margin(curvature, math.sqrt(mid), half_length) <= clearance:
                    low = mid
                else:
                    high = mid
            limits[i] = low

    def _suppress_short_speed_peaks(self, limits, smooth_control):
        """相邻急弯之间只有很短的缓弯时，去掉刚补油就减速的局部峰值。"""
        default_span = _SMOOTH_SHORT_SPEED_PEAK_M if smooth_control else _SHORT_SPEED_PEAK_M
        span = getattr(self.settings, "short_speed_peak_m", default_span)
        offset = max(1, math.ceil(span / (2.0 * self.step_m)))
        ranges = [slice(max(0, i - offset), i + offset + 1) for i in range(len(limits))]
        valleys = [min(limits[window]) for window in ranges]
        return [min(limit, max(valleys[window])) for limit, window in zip(limits, ranges)]

    def _curvature(self, station):
        return signed_path_curvature(self.path, station)

    def _bends(self):
        bends = []
        for station, curvature in zip(self.stations, self.curvatures):
            if abs(curvature) < 0.008:
                continue
            if (bends and station - bends[-1].end_m <= 5.0
                    and curvature * bends[-1].peak_curvature_1pm > 0.0):
                previous = bends[-1]
                peak = max((curvature, previous.peak_curvature_1pm), key=abs)
                bends[-1] = Bend(previous.start_m, station, peak)
            else:
                bends.append(Bend(station, station, curvature))
        return [bend for bend in bends if bend.end_m - bend.start_m >= 2.0]

    def next_bend(self, station, horizon):
        index = bisect_right(self.bend_ends, station)
        if index < len(self.bends) and self.bends[index].start_m <= station + horizon:
            return self.bends[index]
        return None

    def signal_turn_exit(self, stop_line, zone_end, direction):
        """从与路口重叠的同向弯道中，找出主要转弯及最后一段大曲率的位置。"""
        if stop_line is None or direction not in ("left", "right"):
            return None
        sign = 1 if direction == "left" else -1
        candidates = [bend for bend in self.bends if bend.end_m >= stop_line
                      and bend.start_m <= zone_end and sign * bend.peak_curvature_1pm > 0]
        if not candidates:
            return None
        bend = max(candidates, key=lambda b: abs(b.peak_curvature_1pm) * (b.end_m - b.start_m))
        release = max(s for s, k in zip(self.stations, self.curvatures)
                      if bend.start_m <= s <= bend.end_m and sign * k >= 0.80 * abs(bend.peak_curvature_1pm))
        return release, bend.end_m

    def _at(self, station, values):
        position = max(0.0, min(len(values) - 1.0, station / self.step_m))
        index = min(len(values) - 2, int(position))
        return values[index] + (position - index) * (values[index + 1] - values[index])

    def curvature_at(self, station):
        return self._at(station, self.curvatures)

    def curve_limit_sq(self, curvature):
        settings = self.settings
        lateral = settings.curve_lateral_accel_mps2
        if math.isinf(lateral):
            angle = settings.wheel_angle_per_steer_rad * settings.max_steering * _STEERING_PLAN_FRACTION
            bound = max(settings.min_curve_speed_mps**2,
                        steering_speed_limit_sq(curvature, settings.wheelbase_m, angle))
        else:
            bound = lateral / max(abs(curvature), 1e-6)
        return min(self.cruise_mps**2, max(settings.min_curve_speed_mps**2, bound))

    def finish_limit_sq(self, remaining):
        if not self.include_finish:
            return self.cruise_mps**2
        settings = self.settings
        if remaining > settings.finish_zone_m:
            return self.cruise_mps**2
        return max(settings.finish_speed_mps**2,
                   2.0 * settings.finish_decel_mps2 * max(0.0, remaining - settings.stop_margin_m))

    def speed_at(self, station, remaining, speed):
        curvature = self.curvature_at(station)
        planned_sq = self._at(station, self.speed_sq)
        # 只提前减速。加速仍由当前位置的弯中限速和正向包络决定。
        response_distance = self.brake_preview_s * max(
            speed, math.sqrt(planned_sq), self.settings.min_curve_speed_mps,
        )
        braking_sq = self._at(station + response_distance, self.braking_sq)
        # 前视点可能已经越过短弯心。检查中间所有采样点，避免先提速一两帧，
        # 随后当前位置又命中同一个速度谷底，重复松油和制动。
        first = bisect_right(self.stations, station)
        end = bisect_right(self.stations, station + response_distance)
        if first < end:
            braking_sq = min(braking_sq, min(self.braking_sq[first:end]))
        target = math.sqrt(min(planned_sq, braking_sq, self.curve_limit_sq(curvature),
                               self.finish_limit_sq(remaining)))
        return target, curvature, braking_sq < planned_sq - 0.05

    def road_target(self, station, remaining, speed):
        """提供道路控制器共用的目标、曲率大小及阶段名称。"""
        target, curvature, braking = self.speed_at(station, remaining, speed)
        if target >= self.cruise_mps - 0.05:
            phase = "巡航"
        elif abs(curvature) >= 0.008 and target**2 >= self._at(station, self.speed_sq) - 0.05:
            phase = "弯道跟踪"
        elif braking or self._at(station, self.braking_sq) <= target**2 + 0.05:
            phase = "弯前减速"
        else:
            phase = "出弯加速"
        return target, abs(curvature), phase
