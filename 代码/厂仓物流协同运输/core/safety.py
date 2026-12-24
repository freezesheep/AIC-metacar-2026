"""按路程约束速度，对红黄灯、封路、未授权环岛和预测碰撞停车。"""

from dataclasses import dataclass
from math import radians, sqrt

import numpy as np

from control.tracking import target_speed
from core.world import cruise_speed, CFG, dist, left, norm, pos, ring_speed, unit
from planning.uturn import conflict
from planning.patrol import parking_overlap


@dataclass
class Actor:
    key: str
    p: np.ndarray
    vel: np.ndarray
    length: float
    width: float
    direction: np.ndarray
    kind: str


def measured_size(obj, default=(0., 0.)):
    # 同帧 SDK 目标和障碍条目有时只有一份包含尺寸，按轴补缺。
    def positive(name, fallback):
        value = getattr(obj, name + "_m", None) or getattr(obj, name, 0.)
        return float(value) if value and np.isfinite(value) and value > 0 else fallback
    return positive("length", default[0]), positive("width", default[1])


def actors(m, observations, cars, age=None):
    """同一物体可能由多车观测，并同时出现在 SDK 两个列表中。"""
    out = {}
    for o in m.fixed:
        out[o.id] = Actor(
            o.id,
            pos(o.position),
            np.zeros(2),
            o.length_m,
            o.width_m,
            unit(-radians(o.orientation_degrees.z)),
            o.category,
        )
    timestamps = {}
    # 多车的缓存帧里，同一辆车可能一次只有障碍条目、另一次还有任务对象。
    # 仅复用非零且唯一的对应关系，避免同车被当作一近一远两个障碍。
    aliases = {}
    for ob in observations:
        for x in ob.visible_objects:
            if x.numeric_id and aliases.setdefault(x.numeric_id, x.object_id) != x.object_id:
                aliases[x.numeric_id] = None
    for ob in observations:
        mapped = set()
        by_number = {b.id: b for b in ob.obstacles if b.id}
        lag = min(0.75, (age or {}).get(ob.vehicle_id, 0.0))
        for x in ob.visible_objects:
            if x.object_id in cars:
                # 自车和队友以工单/车辆状态为准，不重复当作 SDK 障碍。
                if x.numeric_id:
                    mapped.add(x.numeric_id)
                continue
            if x.object_type.lower() in (
                "signal",
                "intersection",
                "checkpoint",
                "berth",
                "beacon",
            ):
                continue
            kind = x.object_type.lower()
            if kind in ("sign", "speed_limit", "traffic_signal", "parking_slot"):
                continue
            detail = by_number.get(x.numeric_id)
            if x.position is not None:
                center = pos(x.position)
            elif getattr(x, "relative_position", None) is not None:
                center = pos(ob.position) + pos(x.relative_position)
            elif detail:
                center = np.array([detail.pos_x, detail.pos_y])
            else:
                continue
            stamp = getattr(x, "observed_at_seconds", 0.) or 0.
            if stamp < timestamps.get(x.object_id, 0.):
                if x.numeric_id:
                    mapped.add(x.numeric_id)
                continue
            previous = out.get(x.object_id)
            size = (previous.length, previous.width) if previous else (0., 0.)
            length, width = measured_size(x, measured_size(detail, size))
            if not length or not width:
                if kind in ("pedestrian", "person", "rider", "two_wheeler", "bike", "bicycle"):
                    length, width = length or .7, width or .7
                elif kind in ("suv", "car", "truck", "bus", "vehicle", "van", "roadblock", "box_truck"):
                    length, width = length or 5., width or 2.35
                else:
                    continue
            v = pos(x.velocity) if x.velocity else (
                np.array([detail.vel_x, detail.vel_y]) if detail else np.zeros(2))
            if x.orientation is not None:
                yaw = -x.orientation.z
                heading = unit(yaw if x.orientation_unit == "radians" else radians(yaw))
            elif detail:
                heading = unit(-radians(detail.ori_z))
            elif norm(v) > .2:
                heading = v / norm(v)
            else:
                heading = previous.direction if previous else unit(0.)
            if kind == "roadblock" and norm(v) > .3:
                heading = v / norm(v)
            if x.numeric_id:
                mapped.add(x.numeric_id)
            timestamps[x.object_id] = stamp
            out[x.object_id] = Actor(x.object_id, center + lag*v, v, length, width, heading, kind)
        for b in ob.obstacles:
            if b.id in mapped or b.type.value not in (4, 6, 7, 8, 17, 18, 19, 20, 21, 22, 27, 29):
                continue
            k = aliases.get(b.id) or "sdk" + str(b.id)
            if k in cars:
                continue
            previous = out.get(k)
            if previous:
                fallback = (previous.length, previous.width)
            elif b.type.name in ("CAR", "TRUCK", "BUS", "SPECIAL_VEHICLE"):
                fallback = (5., 2.35)
            else:
                fallback = (.7, .7)
            length, width = measured_size(b, fallback)
            out[k] = Actor(
                k,
                np.array([b.pos_x, b.pos_y]) + lag * np.array([b.vel_x, b.vel_y]),
                np.array([b.vel_x, b.vel_y]),
                length, width,
                unit(-radians(b.ori_z)),
                previous.kind if previous else b.type.name.lower(),
            )
    for c in cars.values():
        out[c.id] = Actor(c.id, c.p, c.v * c.u, *c.dim, c.u, c.name)
    return list(out.values())


def exiting_gate(c, o, planned):
    """已过锥桶、正沿车道回正时，按预计交会时刻复核两车全部轮廓。"""
    p = c.path
    i = c.idx
    s = p.s[i]
    gate = next((x for x, half in p.slow if half < 2 and 0 <= s-x <= 20), None)
    if gate is None or c.rev or c.stale or c.cycle_s > .20 or c.sensor_age > .27 or c.pose_age > .19:
        return False
    j = int(p.s.searchsorted(gate))
    axis = p.u[j]
    tail = p.at(gate + 17.)
    side = left(axis)
    speed = min(c.v, planned, 5.)
    if (speed < 2.8 or c.v > 5.5 or abs(c.offset) > .28 or c.u @ axis < .90
            or abs((tail - p.xy[j]) @ side) < 1.8 or abs((tail - o.p) @ side) < 2.8
            or abs(o.vel @ side) > .16 or o.vel @ axis > -1.5
            or o.direction @ axis > -.98 or o.vel @ o.direction < .95*norm(o.vel)):
        return False
    # 从当前位置到两车完全会车，逐点计算车身投影。车身朝向相对中心轨迹滞后约一段后轴距。
    end = min(i+105, len(p.xy))
    d = p.s[i:end] - s
    fade = np.exp(-d/4.)[:,None]
    xy = p.xy[i:end] + fade * (c.p - p.xy[i])
    u = p.u[p.s.searchsorted(p.s[i:end]-c.par["rear"])]
    u = u + fade * (c.u - u[0])
    u /= np.maximum(.01, np.linalg.norm(u, axis=1)[:,None])
    normal = np.column_stack((-u[:, 1], u[:, 0]))
    # 以当前车速、限速及实测来车速度估算到达区间。
    first = np.maximum(0., d / (c.v + 1.) - .06)
    last = d / (speed - .25) + .08
    delta0 = o.p + first[:, None]*o.vel - xy
    delta1 = o.p + last[:, None]*o.vel - xy
    other = left(o.direction)
    co = np.abs(u @ o.direction)
    si = np.abs(u @ other)
    a, b = c.dim[0]/2, c.dim[1]/2
    l, w = o.length/2, o.width/2

    def room(v):
        # 只有整个时间窗都在同一分离轴的同一侧，才可排除该采样点的冲突。
        x = np.sum(delta0 * v, axis=1)
        y = np.sum(delta1 * v, axis=1)
        return np.maximum(np.minimum(x, y), -np.maximum(x, y))

    gap = np.maximum.reduce([
        room(u) - a - l*co - w*si, room(normal) - b - l*si - w*co,
        room(o.direction) - l - a*co - b*si, room(other) - w - b*co - a*si,
    ])
    return delta0[-1] @ axis < -(a+l+1.) and gap.min() > .45


def clearance(c, obs, planned=float("inf")):
    # 在车身局部坐标与障碍物坐标上分别做投影，处理转弯横摆和错位窄口。
    p = c.path
    i = c.idx
    sl = slice(i, i + 252, 2)
    xy = p.xy[sl]
    along = p.s[sl] - p.s[i]
    front = p.u[sl]
    travel = -c.u if c.rev else c.u
    weight = np.exp(-along / 4.0)[:, None]
    xy = xy + weight * ((c.p - xy[0]) + along[:, None] * (travel - front[0]))
    front = front + weight * (travel - front[0])
    front /= np.maximum(0.01, np.linalg.norm(front, axis=1)[:, None])
    right = np.column_stack((front[:, 1], -front[:, 0]))
    gap = float("inf")
    reason = ""
    for o in obs:
        if o.key == c.id or dist(c.p, o.p) > 80:
            continue
        if (o.p - c.p) @ p.u[i] < -max(3.0, o.length * 0.55) and norm(o.vel) < 0.3:
            continue
        # 同向追来的后车不会成为前方停车目标。保留横穿、倒车与侧向并入的检测。
        if (
            not c.rev
            and (o.p - c.p) @ c.u < -(c.dim[0] + o.length) * 0.5
            and o.vel @ c.u > 0.5
            and (
                abs(o.vel @ left(c.u)) < 0.45
                or (
                    o.vel @ c.u > 0.96 * norm(o.vel)
                    and abs((o.p - c.p) @ left(c.u)) < 1.5
                    and dist(c.p, o.p) > 0.5 * (c.dim[0] + o.length) + 1.0
                )
            )
        ):
            continue
        side = left(o.direction)
        proj = np.abs(front @ o.direction)
        cross = np.abs(front @ side)
        a, b = c.dim[0] * 0.5, c.dim[1] * 0.5
        l, w = o.length * 0.5, o.width * 0.5
        moving = norm(o.vel) > 0.18
        margin = 0.22 if not moving else 0.45
        closing = float(-o.vel @ travel)
        forward = float((o.p - c.p) @ travel)
        lateral = abs((o.p - c.p) @ left(travel))
        if (getattr(c, "dual", False) and not c.rev and forward > 0 and -closing > 1.
                and abs(o.vel @ left(travel)) < .35 and abs(o.direction @ travel) > .99
                and lateral < b + w + .38 and forward < along[-1]
                and np.all(front[along <= forward] @ travel > .993)):
            # 直路稳定跟车使用前后保险杠间距。斜切、弯道和静止车继续做完整轮廓检测。
            rear = l*abs(o.direction @ travel) + w*abs(side @ travel)
            room = max(0., forward - rear - a - .35)
            # 只计入前车紧急制动仍会前移的有限距离，近距离不抵消停车余量。
            credit = min(max(0., room-2.)*.6, closing*closing/12.)
            effective = room + credit - abs(c.v)*min(.6, c.sensor_age + c.act_delay)
            if effective < gap:
                gap, reason = max(0., effective), o.kind + ":" + o.key
            continue
        if getattr(c, "dual", False) and moving and o.kind in ("pedestrian", "person", "rider", "two_wheeler", "bike", "bicycle"):
            # 过街行人可能在路边折返。弯道用前方轨迹而非当前车头方向判断冲突。
            walking = o.kind in ("pedestrian", "person")
            for t in (0.0, 0.8, 1.6, 2.4, 3.2, 4.0):
                delta = o.p + t * o.vel - xy
                j = int(np.argmin(np.sum(delta * delta, axis=1)))
                # 路边行人可能在距车道中心约 3.5 米处折返，转弯时把人行横道两端都纳入预警。
                bending = walking and abs(front[j] @ travel) < 0.94
                radius = b + w + (3.15 if bending else 1.55 if walking else 0.85)
                if norm(delta[j]) > radius or along[j] > max(6, abs(c.v)) * (t + 2.0) + 6:
                    continue
                if j == 0 and delta[0] @ travel < 0:
                    continue
                stop = max(0.0, along[j] - a - l - (2.3 if bending else 1.1 if walking else 0.5))
                if stop < gap:
                    gap, reason = stop, o.kind + ":" + o.key
                break
        vehicle = getattr(c, "dual", False) and moving and o.kind in (
            "truck", "car", "suv", "bus", "van", "box_truck", "vehicle", "roadblock")
        # 已进入窄口的车若能按时回正，就用同步预测替代宽时间窗，保留下方当帧硬碰撞检查。
        leaving = (vehicle and not c.cargo and closing > 1.5 and -a < forward < 40
                   and exiting_gate(c, o, planned))
        if vehicle and not leaving and abs(o.vel @ left(travel)) > 1.0 and -a < forward < 45:
            # 横穿车辆转向时会扫过原冲突点的外侧，预留车头与转弯余量。
            for dt in (0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4., 4.5):
                future = o.p + o.vel * dt - xy
                j = int(np.argmin(np.sum(future * future, axis=1)))
                swept = w*proj[j] + l*cross[j]
                if norm(future[j]) > b + swept + .7 or future[j] @ front[j] < -a:
                    continue
                if along[j] < max(4, abs(c.v)) * (dt + 1.4) + 5:
                    stop = max(0.0, along[j] - a - l*proj[j] - w*cross[j] - 2.0)
                    if stop < gap:
                        gap, reason = stop, o.kind + ":" + o.key
                    break
        # 对向车可能在锥桶前突然借道，提前让出窄口，避免预测轨迹每帧切换。
        if not leaving and closing > 1.5 and 0 < forward < 36 and lateral < b + w + 1.7:
            if any(half < 2 and -8 < x - p.s[i] < forward + 8 for x, half in p.slow):
                stop = max(0.0, forward - a - l - closing * 2.6)
                if stop < gap:
                    gap, reason = stop, o.kind + ":" + o.key
        for t in (0.0, 0.35, 0.7, 1.05, 1.4, 1.8, 2.2, 2.7, 3.2) if moving and not leaving else (0.0,):
            delta = o.p + t * o.vel - xy
            unsafe = np.abs(np.sum(delta * front, axis=1)) < a + l * proj + w * cross + margin
            unsafe &= np.abs(np.sum(delta * right, axis=1)) < b + w * proj + l * cross + margin
            unsafe &= np.abs(delta @ o.direction) < l + a * proj + b * cross + margin
            unsafe &= np.abs(delta @ side) < w + b * proj + a * cross + margin
            if t > 0:
                progress = abs(c.v) * t
                unsafe &= (along >= max(0, progress - 3 - 1.5 * t * t)) & (along < progress + 3 + t * t)
            if np.any(unsafe):
                d = float(along[unsafe][0])
                if d < gap:
                    gap = d
                    reason = o.kind + ":" + o.key
    return gap, reason


def rear_clear(c, objects, length):
    """核对本车尾部将扫过的矩形，并检查后车、横穿车辆在退让期间的位置。"""
    side = left(c.u)
    duration = length / 1.15 + 1.0
    for obj in objects:
        if obj.key == c.id:
            continue
        delta = obj.p - c.p
        along, across = float(delta @ c.u), float(delta @ side)
        cos_yaw, sin_yaw = abs(obj.direction @ c.u), abs(obj.direction @ side)
        depth = (obj.length * cos_yaw + obj.width * sin_yaw) / 2
        width = (obj.width * cos_yaw + obj.length * sin_yaw) / 2
        # 前车由正常的逐帧防碰撞检查处理。后方车辆不能只检查当前位置。
        if along - depth > c.dim[0]/2 + .15 and abs(obj.vel @ side) < .5:
            continue
        lo, hi = 0., duration
        # 在两个投影轴上分别求进入/离开区间，防止高速横穿物体从离散采样之间漏过。
        for x, speed, radius in ((along + length/2, obj.vel @ c.u, (length+c.dim[0])/2+depth+.75),
                                 (across, obj.vel @ side, c.dim[1]/2+width+.55)):
            if abs(speed) < .01:
                if abs(x) > radius:
                    hi = -1.
                    break
                continue
            a, b = sorted(((-radius-x)/speed, (radius-x)/speed))
            lo, hi = max(lo,a), min(hi,b)
        if lo <= hi:
            return False
    return True


def gate_yield(c, objects, gate_s, distance):
    """对向车和本车预计会同时通过借道窄口时，在本车道横移开始前停车。"""
    if c.rev or not 13.5 < distance < 52:
        return False
    p = c.path
    center = p.at(gate_s)
    heading = p.u[min(int(p.s.searchsorted(gate_s)), len(p.u) - 1)]
    side = left(heading)
    if abs((center - p.at(gate_s - 15)) @ side) < 1.5:
        return False
    for actor in objects:
        if actor.key == c.id:
            continue
        approaching = -actor.vel @ heading
        if approaching < 0.55 or abs(actor.vel @ side) > 0.30 * approaching:
            continue
        delta = actor.p - center
        along = delta @ heading
        if getattr(c, "dual", False) and distance < 28:
            # 对向车已越过锥桶但尚未驶过本车，不能提前恢复给油。
            ahead = (actor.p - c.p) @ c.u
            lateral = abs((actor.p - c.p) @ left(c.u))
            if (-(actor.length + c.dim[0]) / 2 < ahead < distance + 4
                    and lateral < 5.0 and actor.vel @ c.u < -0.6):
                return True
        if along < -6.0 or abs(delta @ side) > (actor.width + c.dim[1]) / 2 + 0.65:
            continue
        # 两车任意一方车尾驶离前均需保护。驶过横移起点后保留原先的近场碰撞制动。
        buffer = 9.0 + (c.dim[0] + actor.length) / 2
        last = (distance + buffer) / (2.8 if c.cargo else 3.35)
        first = max(0.0, distance - buffer) / max(abs(c.v), 4.0)
        if along < approaching * last + buffer and along + buffer > approaching * first:
            return True
    return False


def corner_clear(c, objects, gap, line_s):
    """借道右转必须在线前确认窄口净空。转过弯才看见对向车会来不及退出。"""
    p = c.path
    if gap > CFG["stop_margin_m"] + .6 or c.sensor_age > .35 or c.pose_age > .24:
        return False
    # 路口外只能看到借道区的一部分。先观察一段完整穿越时间，红灯等待一并计入。
    # 以有效观测间隔计时，不依赖本局开跑时间、灯周期或特定车辆编号。
    _, end_s = p.corner_gate
    horizon = min(15., (end_s - line_s + c.dim[0]) / 3.2)
    now = getattr(getattr(c, "traffic_memory", None), "now", None)
    last = getattr(p, "corner_sample", None)
    dt = now - last if now and last is not None else c.cycle_s
    p.corner_sample = now
    if dt > .75:
        p.corner_watch = 0.
    dt = min(.4, max(0., dt))
    # 用路径上每个车身的投影检查对向、横穿以及静止在回正区的车辆。
    sl = slice(int(p.s.searchsorted(line_s)), int(p.s.searchsorted(end_s + 3.)), 3)
    xy, u = p.xy[sl], p.u[sl]
    side = np.column_stack((-u[:, 1], u[:, 0]))
    for obj in objects:
        if obj.key == c.id or obj.kind in ("cone", "guardrail", "fence"):
            continue
        if dist(obj.p, c.p) > 50. + norm(obj.vel) * horizon:
            continue
        delta = xy - obj.p
        t = np.clip((delta @ obj.vel) / max(.01, obj.vel @ obj.vel), 0., horizon)
        delta -= t[:, None] * obj.vel
        cos = np.abs(u @ obj.direction)
        sin = np.abs(side @ obj.direction)
        length = (c.dim[0] + obj.length*cos + obj.width*sin)/2 + .85
        width = (c.dim[1] + obj.length*sin + obj.width*cos)/2 + .8
        hit = ((np.abs(np.sum(delta*u, axis=1)) < length)
               & (np.abs(np.sum(delta*side, axis=1)) < width))
        if hit.any():
            p.corner_watch = 0.
            if np.any(hit & (t < .3)):
                p.corner_seen = True
            return False
    p.corner_watch = getattr(p, "corner_watch", 0.) + dt
    # 已实测车辆通过时，仍需连续观测到车尾离开，单帧丢失不能放行。
    return p.corner_watch >= (1.2 if getattr(p, "corner_seen", False) else horizon)


def safe_speed(c, lights, objects, m, wait=999.0):
    p = c.path
    c.stop_info = None
    c.boundary_info = None
    c.hard_brake = False
    c.shift_brake = 0.0
    # 即使当前没有路线，也要同步过期状态，否则空车会被调度器永久排除。
    if c.stale and c.sensor_age < 0.55 and c.pose_age < 0.3:
        c.stale = False
    if c.sensor_age > CFG["sensor_timeout_s"] or c.pose_age > CFG["pose_timeout_s"] or c.stale:
        c.stale = c.hard_brake = True
        c.why = "状态过期" if c.pose_age > CFG["pose_timeout_s"] else "感知过期"
        c.speed = 0.0
        return 0.0
    if not p:
        c.why = c.goal or "等待分配"
        c.speed = 0.0
        return 0.0
    v = abs(c.v)
    vmax = cruise_speed(c)
    reason = "巡航"
    i = c.idx
    s = p.s[-1] - c.remaining

    def cap(val, why):
        nonlocal vmax, reason
        if val < vmax:
            vmax = max(0.0, float(val))
            reason = why

    if (c.rev and c.v > 0.12) or (not c.rev and c.v < -0.12):
        cap(0.0, "换挡停车")
    lag = max(0.0, c.cycle_s - 0.155)
    if lag > 0.0:
        cap(max(3.0, 3.1 / c.cycle_s), "低频控速")
    if c.sensor_budget > 0.4:
        cap(max(1.0, (CFG["observe_m"] - 9.0) / (1.1 + c.sensor_budget)), "感知留距")
    if c.zone:
        cap(c.permitted, c.zone["mode"] + c.zone["road"])
    fast = False
    if c.rev:
        # 倒车上限服从限速、可用直线长度、制动距离及实测车身对齐程度。
        fast = (
            not c.cargo
            and bool(c.mission)
            and (c.mission[0] in ("probe", "signal", "branch", "side") or c.mission == ("patrol", "gate"))
            and not p.lights
            and abs(c.offset) < 0.32
            and c.u @ p.u[i] < -0.99
        )
        low = 1.8 if getattr(p, "parking_threat", None) else CFG["reverse_mps"]
        if c.mission and c.mission[0] == "escape":
            low = 1.4 if getattr(p, "near_key", False) else 2.5
        if getattr(p, "short_reverse", False):
            cap(2.5, "原车道短倒")
        if fast:
            curves = np.flatnonzero(p.k[i : i + 280] > 0.025)
            runway = c.remaining - 3.4
            if len(curves):
                runway = min(runway, p.s[i + curves[0]] - s - 2.8)
            # 直段加速，弯道切点前退到可跟踪速度。低频时增加制动预留。
            bend = (CFG["reverse_turn_mps"] + 0.3) if len(curves) else low
            allowed = sqrt(bend**2 + 2 * CFG["reverse_decel"] * max(0.0, runway - (0.56 + lag) * v))
            cap(
                min(CFG["reverse_straight_kmh"] / 3.6, allowed),
                "倒车直段" if allowed > low else "倒车对位",
            )
        elif (
            not c.cargo
            and c.mission
            and not p.lights
            and abs(c.offset) < 0.32
            and c.u @ p.u[i] < -0.93
            and c.remaining > 3
            and (c.mission[0] in ("probe", "signal", "branch", "side") or c.mission == ("patrol", "F"))
        ):
            cap((CFG["reverse_turn_mps"] + 0.3), "倒车弯道" if c.mission[0] != "patrol" else "黄标接近")
        else:
            cap(low, "倒车对位")
    if getattr(c, "patrol_wait", False):
        cap(0.0, "回正前换挡制动" if c.mission == ("leave", "A") else "等待巡逻车驶离入口")
    cap(
        target_speed(
            c.remaining - CFG["arrival"] - v * lag,
            CFG["reverse_decel"] if fast and c.remaining > 8 else CFG["decel"],
        ),
        "到位",
    )
    if c.mission == ("haul", "stage") and getattr(c, "queue_gap", 0.):
        cap(target_speed(c.remaining - c.queue_gap - v * lag, 1.85), "环岛同口排队")
    if getattr(p, "backin", False) and c.rev and not getattr(p, "entered", False):
        if (
            c.sensor_age > 0.45
            or c.pose_age > 0.3
            or conflict(c, objects, ("", 0.0, min(29.0, p.s[-1]), 0.0))
        ):
            cap(0.0, "倒入前等待净空")
        elif v > 0.12:
            p.entered = True
    if (
        c.mission
        and c.mission[0] == "signal"
        and (not CFG["rolling_keys"] or "补读" in c.goal)
        and c.remaining < 7
    ):
        cap(2.1, "读取铭牌")
    if c.mission == ("patrol", "F") or (c.mission == ("patrol", "gate") and c.remaining < 4):
        cap(2.3, "扫描接近")
        if hasattr(p, "scan_target"):
            # 在黄标入口前平滑减速，保留低速对位，进入后由驻车锁接管。
            remaining = dist(c.p, p.scan_target) - p.scan_radius - v * (lag + c.act_delay)
            cap(max(.52, target_speed(remaining, 1.85)), "扫码驻车减速")
    if getattr(p, "pace_until", None):
        mark, seconds = p.pace_until
        room = max(0., mark - s)
        # 先平缓收油，保持前进。当前序回执到达时调度器在同帧解除约束。
        pace = max(.32, room / max(1., seconds))
        cap(max(pace, (pace**2 + 3.8 * max(0., room - 12.))**.5), "顺行接近下一铭牌")
    if getattr(p, "axis_stage", False):
        cap(2.1, "中轴入口低速接近")
    if getattr(p, "yield_resume", None):
        cap(1.15, "短倒退让")
        if (c.sensor_age > .32 or c.pose_age > .24 or abs(c.offset) > .28
                or m.closed.intersection(p.roads)
                or not rear_clear(c, objects, max(0., c.remaining))):
            cap(0., "倒车后方有风险")
            c.hard_brake = True
    if getattr(p, "patrol_recovery", None):
        cap(.85, "信号车弯道回退")
        if (c.sensor_age > .32 or c.pose_age > .22 or abs(c.offset) > .28
                or m.closed.intersection(p.roads) or not rear_clear(c, objects, max(0., c.remaining))
                or conflict(c, objects, ("", max(0., s), p.s[-1]+.1, 0.))):
            cap(0., "弯道回退净空复核")
            c.hard_brake = True
    if c.mission == ("haul", "recover"):
        cap(0.75, "低速回退校正")
        if (c.sensor_age > 0.35 or c.pose_age > 0.25 or abs(c.offset) > 0.38
                or conflict(c, objects, ("", max(0.,s), p.s[-1]+0.1, 0.))):
            cap(0., "回退净空复核")
    if hasattr(p, "realign_until") and s < p.realign_until:
        cap(1.65 if c.cargo else 2.25, "低速重接出口")
    if getattr(c, "traffic_memory", None) is not None:
        cap(c.traffic_memory.speed_cap(c), "预测来车提前减速")
    if c.mission == ("patrol", "pullout"):
        cap(1.4 if c.rev else 4.2, "短程清路")
        if c.rev and not rear_clear(c, objects, max(0., c.remaining)):
            cap(0., "清路后方有风险")
            c.hard_brake = True
    ku = p.k[i : i + 275]
    bends = np.where(ku > 0.012)[0]
    if len(bends):
        d = p.s[i + bends] - s
        lateral = 1.34 if c.cargo else 1.62
        tracking = 0.
        if (getattr(c, "dual", False) and not c.rev and not c.stale
                and c.sensor_age < .35 and c.pose_age < .24 and c.cycle_s < .19):
            # 依曲率占转向极限的比例、实测跟踪偏差连续收放弯速，急弯保留控制余量。
            faster = CFG["dual_curve_accel"]["Cargo" if c.cargo else "Patrol"]
            weight = np.clip((.98 - ku[bends] / c.par["curvature"]) / .29, 0., 1.)
            tracking = np.clip((.34 - abs(c.offset)) / .19, 0., 1.)
            if hasattr(p, "turn"):
                faster = min(faster, 2.05)
            lateral += tracking * weight * (faster - lateral)
        rv = np.maximum(2.25, np.sqrt(lateral / ku[bends]))
        if getattr(c, "dual", False) and c.mission == ("haul", "drive"):
            tight = ku[bends] > 0.80 * c.par["curvature"]
            # 满舵附近仅在跟踪稳定时小幅提速；有偏差或刚刚倒车回正仍按原上限。
            headroom = 0. if hasattr(p, "realign_until") and s < p.realign_until else tracking
            rv[tight] = np.minimum(rv[tight], 2.65 + .53 * headroom)
        cap(
            float(np.min(np.sqrt(rv**2 + 3.2 * np.maximum(0.0, d - 3.5 - (0.45 + 1.6 * lag) * v)))),
            "弯道",
        )
    crossing = c.cargo and c.mission == ("haul", "cross") and c.ring_granted
    for x, half in p.slow:
        if x - s > -half - 10:
            if half < 2.0 and gate_yield(c, objects, x, x - s):
                cap(target_speed(x - s - 17.5 - v * lag), "窄口会车等待")
            cap_speed = 2.95 if c.cargo else 3.95 if half < 2 else 3.35
            if (getattr(c, "dual", False) and not c.rev and half < 2.0
                    and abs(c.offset) < .28 and c.cycle_s < .16 and c.sensor_age < .28
                    and c.pose_age < .22):
                center = p.at(x)
                if all(o.key == c.id or o.kind == "cone" or dist(o.p, center) > 35 for o in objects):
                    cap_speed += (.60 if c.cargo else .50) * min(1., (.28 - abs(c.offset)) / .15)
            if crossing:
                # 专用授权弧线仍服从上方曲率限制。锥桶窄口及泊位保持低速。
                cap_speed = ring_speed(c)
            cap(
                sqrt(cap_speed**2 + 3.8 * max(0.0, x - s - half - 16 - (0.55 + lag) * v)),
                "窄口",
            )
    for rid, x in p.lights:
        d = x - s
        if d < -3.0 or d > 82.0 or (rid, x) in p.cleared:
            continue
        center, n, _ = p.stop_geometry[rid]
        # 最前车角到停止线法向的有符号距离，斜停时也计入半车宽。
        extension = abs(c.u @ n) * c.dim[0] * 0.5 + abs(c.u @ left(n)) * c.dim[1] * 0.5
        front_gap = float((center - c.p) @ n - extension)
        gap = d - c.dim[0] * 0.5
        if d < 14 and c.u @ n > 0.15:
            gap = min(gap, front_gap)
        sig = lights.get(rid)
        # 先按舒适制动距离接近。到达决策点后按车头越线时间判断，低速起步计入加速过程。
        # SDK 的同步右箭头与圆灯使用同一进口 road_id，右转同样必须有有效绿灯。
        signal_delay = c.act_delay + lag + max(c.sensor_age, c.pose_age)
        braking = CFG["stop_margin_m"] + (0.55 + signal_delay) * v + v * v / (2 * CFG["decel"])
        approach = max(1.0, min(v, vmax))
        need = max(0.0, gap) / approach + 0.35
        if v < 2.0:
            need = max(need, 1.8)
        turning = hasattr(p, "turn") and rid == p.turn[0] and front_gap > 0
        if turning:
            sweep = (p.turn[2] - p.turn[1]) / 3.1
            need = max(need, CFG["turn_green_s"], sweep + 2.0)
        narrow_turn = getattr(p, "corner_gate", (None,))[0] == rid and front_gap > 0
        if narrow_turn:
            # 线前起步按剩余距离和当前实速更新所需绿灯时间，防止刚起步又被固定阈值截停。
            need = (sqrt(v*v + 2.7 * max(0., gap)) - v) / 1.35 + .9
            free = corner_clear(c, objects, gap, x)
        green = bool(
            sig and sig.color == "green" and (not narrow_turn or free)
            and ((not turning and gap > braking + 1.0 and v > 2)
                 or sig.seconds_until_change >= need + signal_delay)
        )
        if (
            turning
            and green
            and gap < 23
            and (c.sensor_age > 0.45 or c.pose_age > 0.30 or conflict(c, objects, p.turn))
        ):
            green = False
        if c.stop_info is None or gap < c.stop_info["gap_m"]:
            c.stop_info = {
                "road": rid,
                "gap_m": round(float(gap), 2),
                "front_m": round(front_gap, 2),
                "color": sig.color if sig else "unknown",
                "allow": green,
                "uturn": bool(turning),
                "corner_wait": bool(narrow_turn and not free),
                "required_s": round(float(need + signal_delay), 2),
            }
        if sig and sig.color == "green" and front_gap <= 0 and d < 4.0:
            p.cleared.add((rid, x))
            continue
        if not green:
            remaining = gap - CFG["stop_margin_m"]
            cap(target_speed(remaining - v * signal_delay), "灯控" + rid)
            if v > 0.18 and remaining < (0.32 + lag) * v + v * v / 7.6:
                c.hard_brake = True
    if getattr(p, "parking_threat", None):
        cap(1.8, "驻车避险")
        # 短移是为了离开横穿车辆的冲突点，不能将未来横穿位置视作静态障碍。
        danger = any(parking_overlap(c, obj, c.remaining, -1 if c.rev else 1).any()
                     for obj in objects if obj.key != c.id and dist(c.p, obj.p) <= 55)
        if (c.sensor_age > .35 or c.pose_age > .25 or m.closed.intersection(p.roads)
                or abs(c.offset) > .3 or danger):
            cap(0., "停车避险净空不足")
            c.hard_brake = True
    if c.mission == ("patrol", "stopping"):
        cap(max(0., v - .53), "信号任务完成减速")
    if c.mission == ("patrol", "clear"):
        cap(1.2, "让出运输通道")
    if c.mission == ("haul", "drive") and c.remaining < 8.0:
        cap(max(0.26, min(1.35, c.remaining * 0.65)), "泊位对线")
    # 只有本车已取得且仍持有平台授权的专用环岛轨迹能够跨越停止线。
    if c.mission == ("haul", "cross") and not crossing:
        cap(0.0, "环岛未获授权")
        c.hard_brake = True
    for arm in () if crossing else m.arms:
        stop = np.mean([pos(x) for x in arm.stop_line], axis=0)
        if dist(stop, c.p) > 75:
            continue
        lane = m.lanes[arm.inbound_road_id][0]
        u = lane[-1] - lane[0]
        u /= max(0.01, norm(u))
        # 环岛另一侧的同向进口在车后，倒车远离环岛时不能把它当作前方停止线。
        if (stop - c.p) @ u < -3.0 and (m.center - c.p) @ p.u[i] < 0:
            continue
        if p.u[i] @ u > 0.75 and abs((stop - c.p) @ left(u)) < 4.0:
            gap = (stop - c.p) @ u - abs(c.u @ u) * c.dim[0] / 2 - abs(c.u @ left(u)) * c.dim[1] / 2
            margin = (
                0.79
                if c.mission == ("haul", "stage") and p.roads and p.roads[-1] == arm.inbound_road_id
                else 1.4
            )
            cap(target_speed(gap - margin - v * lag), "环岛禁止进入")
            if v > 0.2 and gap < (0.27 + lag) * v + v * v / 7.8 + 0.25:
                c.hard_brake = True
    if getattr(p, "parking_threat", None):
        # 短移使用上面的车身扫掠检查，保留对其他新障碍的常规制动。
        objects = [o for o in objects if o.key != p.parking_threat]
    gap, who = clearance(c, objects, min(vmax, target_speed(wait)))
    if getattr(c, "dual", False) and not c.rev and any(
            half < 2 and -9 < x - s < 32 for x, half in p.slow):
        # 在锥桶前已为迎面车制动时，不能因对方变道一帧就再次起步冲入窄口。
        for obj in objects:
            if obj.key == c.id:
                continue
            if obj.key == getattr(c, "gate_hold", None):
                relative = obj.p - c.p
                if (-(c.dim[0] + obj.length)/2 < relative @ c.u < 32
                        and abs(relative @ left(c.u)) < 5. and obj.vel @ c.u < -.35):
                    cap(0., "窄口会车等待")
                    break
                c.gate_hold = None
            if (gap < 1.6 and who.endswith(":" + obj.key) and obj.vel @ c.u < -.9):
                c.gate_hold = obj.key
    else:
        c.gate_hold = None
    if gap < 80:
        # 动态感知半径只有 30 m，近距离突发障碍允许提高制动强度。
        cap(target_speed(gap - 1.55 - v * lag), "避让" + who)
        if v > 0.2 and gap - 0.9 < (0.28 + lag) * v + v * v / 7.8:
            c.hard_brake = True
    line, mark = m.boundaries.check(c)
    if line < 78:
        c.boundary_info = {"mark": mark, "gap_m": round(line, 2)}
        cap(target_speed(line - 1.0 - v * lag), "实线保护" + mark)
        if v > 0.2 and line - 0.35 < (0.28 + lag) * v + v * v / 7.8:
            c.hard_brake = True
    if abs(c.offset) > 0.42:
        cap(2.55, "偏差修正")
    if abs(c.offset) > 0.85:
        cap(1.15, "偏差修正")
    cap(target_speed(wait), "车队让行")
    if abs(c.offset) > 3.1:
        cap(0.0, "跟踪偏差")
    if vmax < 0.08 and c.remaining < 1.1 and not c.patrol_wait:
        reason = "到位"
    if not c.cargo and c.mission and c.mission[0] == "settle":
        # 仅沿刚通过标记的安全轨迹消耗制动余量。遇到外部危险继续执行原来的制动策略。
        ordinary = reason in ("倒车对位", "倒车直段", "倒车弯道", "到位", "巡航", "弯道")
        if ordinary and not c.hard_brake and vmax > 0 and abs(c.offset) < 0.42:
            # 按较弱的名义制动估算所需比例。实车日志中满刹约 7 至 8 m/s²。
            room = c.remaining - CFG["arrival"] - v * max(0.12, c.act_delay + c.cycle_s)
            needed = v * v / (2 * max(0.01, room) * c.par["braking"])
            if room > 0 and needed <= 0.55:
                c.shift_brake = max(CFG["key_brake"], needed)
        if c.shift_brake:
            reason = "打卡后平顺制动"
        elif ordinary:
            reason = "打卡后余量不足"
        vmax = 0.0
    c.why = reason
    c.speed = vmax
    return vmax
