"""在道路纵横坐标下比较高速车道直行、超越车队和不同回并空隙。"""

import math
from dataclasses import dataclass

from ...core.geometry import steering_speed_limit_sq


@dataclass(frozen=True)
class Traffic:
    key: tuple[int, int]
    along: float             # 相对主车中心的纵向距离，前方为正，单位 m
    lateral: float           # 相对基础路径的横偏，左正，单位 m
    speed: float
    side_speed: float
    extent: float            # 两车在道路纵轴上的半长之和
    width: float             # 两车在道路横轴上的半宽之和


@dataclass(frozen=True)
class MergePlan:
    front: tuple[int, int] | None
    start_m: float           # 直行至横移准备点的距离，含转向准备距离前的等待段
    length_m: float
    entry_speed: float
    acceleration: float
    cost: float
    clearance_m: float
    timed: bool


def shift_profile(u, cosine=False):
    """横移比例及其对归一化进度的导数。余弦曲线可在相同峰值曲率下缩短横移。"""
    if cosine:
        return 0.5 * (1 - math.cos(math.pi * u)), (math.pi / 2) * math.sin(math.pi * u)
    return u * u * (3 - 2 * u), 6 * u * (1 - u)


def _motion(speed, cruise, accel, t, response):
    """加速至巡航或按响应延迟制动，给出 t 时刻的位移和速度。"""
    active = max(0.0, t - response) if accel < 0 else t
    v = min(max(speed, cruise), speed + accel * active)
    ramp = (v - speed) / accel if accel else 0.0
    return speed * (t - active) + v * active + (speed - v) * ramp / 2, v


def _lane_gap(cars, origin, goal, travel, t, distance, v, duration, cfg, response,
              must_pass, remaining, timed):
    """筛掉没有出口的方案。超越只能发生在高速道，切入时要留出制动距离。"""
    front, gap = None, math.inf
    for o in cars:
        before = o.along + o.speed * t - distance
        after = before + o.speed * duration - travel
        side = o.lateral + o.side_speed * t
        end = side + o.side_speed * duration
        if abs(side - origin) < o.width + 0.35 and o.along > 0 and before < o.extent + 0.5:
            return None
        if (0.1 < o.speed < v and side < origin - 0.5 * cfg.lane_width_m
                and before > 0 and after <= 0):
            # 所有同向车均在主车离开高速车道之前超越，包含不与横移轨迹相交的外侧车。
            u = before / (before - after)
            offset = origin + (goal - origin) * shift_profile(u, timed)[0]
            if offset < origin - 0.5 * cfg.lane_width_m + 0.48:
                return None
        if o.key == must_pass and -before < o.extent + cfg.pass_clearance_m:
            return None
        if abs(end - goal) >= o.width + 0.35:
            continue
        if after < 0:
            # 仅要求车身实际进入目标车道时已安全越过，转向起点可以仍在并排。
            # 首次接近和中间车道的净距由下方连续轨迹采样复核。
            if not timed and -before < o.extent + cfg.shift_corridor_back_m:
                return None
            if before + (after - before) * 0.45 > 0 or -after < o.extent + cfg.shift_corridor_back_m:
                return None
        else:
            closing = max(0.0, v - o.speed)
            required = cfg.return_lead_min_gap_m + closing * response + closing**2 / (2 * cfg.target_drop_rate_mps2)
            if min(after, before) - o.extent < required:
                return None
            if o.speed < 0.1 and o.along - o.extent < remaining + cfg.follow_min_gap_m:
                return None
            if after - o.extent < gap:
                front, gap = o, after - o.extent
    return front, gap


def shift_margin(cars, origin, goal, half_length, half_width, start, t, length, speed,
                 *, resolution=0.75, cosine=False):
    """沿实际横移曲线计算车身分离距离下界。交通车采用朝向投影后的外包矩形。

    从道路轴和主车轴两组分离轴取最大值，避免把同时沿纵横两轴移动的车辆
    简化为换道瞬间的一次前后检查。预测只供路线排序，发出转向前再核对世界坐标。
    """
    delta = goal - origin
    # 大于 1.1 m 的净距不再增加评分，远车可跳过密集采样。
    minimum = 1.1
    samples = max(8, math.ceil(length / resolution))
    duration = length / speed
    for o in cars:
        dx = o.along + o.speed * t - start
        dy = o.lateral + o.side_speed * t - origin
        change = o.speed * duration - length
        drift = o.side_speed * duration
        if (min(dx, dx + change) > o.extent + 2 or max(dx, dx + change) < -o.extent - 2
                or min(dy, dy + drift) > max(0., delta) + o.width + 2
                or max(dy, dy + drift) < min(0., delta) - o.width - 2):
            continue
        a, b = o.extent - half_length, o.width - half_width
        for i in range(samples + 1):
            u = i / samples
            x = dx + change * u
            if abs(x) > o.extent + 2:
                continue
            fraction, derivative = shift_profile(u, cosine)
            y = dy + drift * u - delta * fraction
            slope = delta * derivative / length
            cs = 1 / math.hypot(1, slope)
            sn = cs * slope
            side = abs(sn)
            margin = max(abs(x) - a - half_length * cs - half_width * side,
                         abs(y) - b - half_width * cs - half_length * side,
                         abs(x * cs + y * sn) - half_length - a * cs - b * side,
                         abs(y * cs - x * sn) - half_width - b * cs - a * side)
            minimum = min(minimum, margin)
            if minimum < 0.35:
                return minimum
    return minimum


def forecast_merge(cars, cfg, *, speed, cruise, origin, goal, remaining, out_end, min_length,
                   lead, settle, response, half_length, half_width, must_pass, previous):
    """滚动搜索可跟踪的纵向速度、车队空隙和变道时刻，代价以秒计。"""
    delta = abs(goal - origin)
    if delta < 0.5 or not cars or remaining <= lead + settle + min_length:
        return None
    if must_pass is not None and not any(o.key == must_pass for o in cars):
        return None
    profiles = [0.0, -0.6, -cfg.target_drop_rate_mps2]
    if speed + 0.1 < cruise:
        profiles += [min(0.8, cfg.target_rise_rate_mps2), cfg.target_rise_rate_mps2]
    # 高速道本身被截断时，允许判断“起转时并排、真正横移时已超过”的出口。
    timed = any(0 < o.along < remaining and abs(o.lateral - origin) < o.width + 0.35
                and o.speed < cruise * (1 - o.along / remaining) for o in cars)
    curvature_factor = math.pi**2 / 2 if timed else 6.
    scale = math.sqrt(curvature_factor * delta / cfg.curve_lateral_accel_mps2)
    best = None
    # 在近处用更密的时间点，直行足够远时每帧会重新搜索。用一帧内同一组观测比较。
    # 低速超车所需时间更长。远期只比较直行收益，不依赖远期预测直接执行变道。
    horizon = min(30., remaining / max(1., cruise * 0.8)) if not timed else 12.
    for accel in profiles:
        t = 0.
        while t <= horizon:
            distance, v = _motion(speed, cruise, accel, t, response)
            start = distance + lead
            room = remaining - start - settle
            if room < min_length or (accel < 0 and v < 1.0):
                break
            now = t
            if t > 12.0:
                t += 0.4
            elif timed and accel >= 0 and speed > 8:
                # 窄窗口可能短于 0.1 s。按纵向距离采样，避免失配时反复制动。
                t += 0.35 / max(speed, v)
            else:
                t += (0.05 if t < 1.0 else 0.10) if speed > 8 else 0.20
            if distance < out_end or v < 1.0:
                continue
            preferred = max(cfg.lane_change_length_m, v * scale)
            length = min(room, preferred)
            # 短场景允许在空旷路段压缩横移，实际弯速仍受 CurvePlan 约束。
            # 贴近高速道障碍的定时出口则必须能以规划速度执行，不能指望临时降速。
            if timed and length < v * scale:
                continue
            if v * v > steering_speed_limit_sq(curvature_factor * delta / length**2, cfg.wheelbase_m,
                                                0.85 * cfg.max_steering * cfg.wheel_angle_per_steer_rad):
                continue
            start_time = now + lead / v
            slot = _lane_gap(cars, origin, goal, length, start_time, start, v, length / v,
                             cfg, response, must_pass, remaining, timed)
            if slot is None:
                continue
            front, front_gap = slot
            key = front.key if front is not None else None
            tail = remaining - start - length
            exit_speed = cruise if front is None else min(cruise, max(1.0, front.speed))
            cost = start_time + length / v + tail / exit_speed
            cost += max(0., cfg.follow_desired_gap_m - front_gap) / v
            cost += 0.25 * abs(accel) + 3.0 * (1 - length / preferred) + 0.025 * now
            if previous is not None and previous.front != key:
                cost += 0.45
            if best is not None and cost >= best.cost:
                continue
            margin = shift_margin(cars, origin, goal, half_length, half_width,
                                  start, start_time, length, v, cosine=timed)
            if margin < 0.50:
                continue
            # 在相近的到达时间中选前后余量均衡的空隙，避免贴着第一辆车尾部转入。
            cost += max(0., 1.1 - margin) * 1.6
            if best is None or cost < best.cost:
                best = MergePlan(key, distance, length, v, accel, cost, margin, timed)
    return best
