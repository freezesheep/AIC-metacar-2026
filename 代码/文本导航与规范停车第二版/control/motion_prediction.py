"""按实际弯道和两车可达时间窗复核动态冲突。距离使用米，时间使用仿真秒。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from metacar import ObstacleType

import config
from navigation.map_builder import CAR_TYPES, ROAD_USER_TYPES
from navigation.obstacle_map import DYNAMIC_KINDS


@dataclass(frozen=True)
class MotionRisk:
    """仅列出已由本次时空复核接管的对象。其余目标保留原来的几何占用。"""

    track_ids: frozenset[int] = frozenset()
    sdk_indices: frozenset[int] = frozenset()
    gap: float = math.inf
    speed_cap: float = math.inf
    ttc: float = math.inf
    mode: str = "clear"

    @property
    def yielding(self):
        return self.mode != "clear"


class MotionHistory:
    """正式速度估计稳定前，从同一目标的真实位移获取早期预警。只允许额外减速。"""

    def __init__(self):
        self._time = -math.inf
        self._samples = {}
        self._hints = {}

    def update(self, t, tracks):
        if t < self._time:
            self._samples.clear()
            self._hints.clear()
        self._time = t
        samples, hints = {}, {}
        for o in tracks:
            if o.kind not in DYNAMIC_KINDS or o.moving or o.wall_suspect:
                continue
            old = self._samples.get(o.id)
            samples[o.id] = o
            if old is None or old.kind != o.kind:
                continue
            if old.views and o.views and set(old.views).isdisjoint(o.views):
                # 相机交接时接地点可能从车头换到车侧，不能从两处不同车身边缘估算速度。
                continue
            dt = o.last_seen - old.last_seen
            if dt <= 0:
                # 不用同一测量反复外推的位置差计算速度。
                samples[o.id] = old
                if o.id in self._hints:
                    hints[o.id] = self._hints[o.id]
                continue
            if dt > config.VEHICLE_VOTE_GAP_S:
                continue
            if dt < .06 or not o.confirmed:
                samples[o.id] = old
                if o.confirmed and o.id in self._hints:
                    hints[o.id] = self._hints[o.id]
                continue
            dx, dy = o.x - old.x, o.y - old.y
            length = math.hypot(dx, dy)
            if length < max(.15, .75 * dt) or length > 15. * dt:
                if dt < .24:
                    samples[o.id] = old
                continue
            # 横穿时纵深方向噪声很大，按位移方向投影协方差，保留可信横向运动。
            angle = math.atan2(dy, dx)
            variance = sum(
                (a.sigma * math.cos(angle - a.axis_rad)) ** 2
                + (a.minor_sigma * math.sin(angle - a.axis_rad)) ** 2 for a in (old, o)
            )
            if length >= 1.6 * math.sqrt(variance):
                hints[o.id] = dx / dt, dy / dt
            if dt < .24:
                samples[o.id] = old
        self._samples, self._hints = samples, hints

    def hint(self, key):
        return self._hints.get(key)


@dataclass(frozen=True)
class _Actor:
    x: float
    y: float
    vx: float
    vy: float
    heading: float
    a: float  # 朝向上的半长，含当前测量误差
    b: float
    growth: float  # 未来位置误差每秒的扩张量
    age: float = 0.


def _local_velocity(frame, vx, vy):
    c, s = math.cos(frame.angle), math.sin(frame.angle)
    return c * vx + s * vy, c * vy - s * vx


def _from_track(frame, o, velocity, age, provisional):
    vx, vy = velocity
    # Track.shape 已经扫过未来 1.5 秒。先还原单时刻的轮廓，避免把同一位移算两次。
    points = np.asarray([*o.vertices(predict=False), *(o.motion_support or o.support)])
    c, s = math.cos(o.sight_rad), math.sin(o.sight_rad)
    axes = np.array(((c, -s), (s, c)))
    projected = (points - o.xy) @ axes
    # 正式轨迹已按拍摄延迟外推，早期位移提示仍在实测位置。近场保留两者之间的占用。
    offset = age if provisional else -max(0., age - o.unseen_s)
    shift = np.array((vx, vy)) @ axes * offset
    lower = projected.min(axis=0) + np.minimum(0., shift)
    upper = projected.max(axis=0) + np.maximum(0., shift)
    center = (upper + lower) * .5 @ axes.T + o.xy
    a, b = (upper - lower) * .5 + o.radius + 1.6 * o.minor_sigma
    growth = (.28 if provisional else .12) + .20 * age + .02 * math.hypot(vx, vy)
    return _Actor(*frame.local(*center), *_local_velocity(frame, vx, vy), o.sight_rad - frame.angle,
                  float(a), float(b), growth, age)


def _targets(site, msg, tracks, history):
    frame = site.frame
    for i, obj in enumerate(msg.obstacles):
        if obj.type.value in CAR_TYPES:
            if obj.id == msg.main_vehicle.id:
                continue
        elif obj.type.value not in ROAD_USER_TYPES and obj.type != ObstacleType.ROAD_OBSTACLE:
            continue
        if not all(math.isfinite(v) for v in (
                obj.pos_x, obj.pos_y, obj.vel_x, obj.vel_y, obj.ori_z, obj.length, obj.width)):
            continue  # 无效数据仍交由原平台检查抛错
        speed = math.hypot(obj.vel_x, obj.vel_y)
        if speed < .20 or min(obj.length, obj.width) <= 0:
            continue
        yield None, i, _Actor(*frame.local(obj.pos_x, obj.pos_y), *_local_velocity(frame, obj.vel_x, obj.vel_y),
                               -math.radians(obj.ori_z) - frame.angle, obj.length / 2, obj.width / 2, .08)
    # 其他视角/来源对同一辆停放车的静止确认。若某条“移动”轨迹旁边有同类别的静止轨迹，
    # 视为同一辆车的投影漂移（多视角未合并的重复轨迹），不作为移动目标参与预测。
    static_parked = [s for s in tracks
                     if s.confirmed and s.kind == "parked_car" and not s.moving and not s.wall_suspect]

    def shadowed(o):
        return o.kind == "parked_car" and any(
            s.id != o.id and math.dist(o.xy, s.xy) <= config.PARKED_MOTION_SHADOW_M for s in static_parked)

    for o in tracks:
        if not o.confirmed or o.kind not in DYNAMIC_KINDS or o.wall_suspect:
            continue
        stamp_age = msg.scene_status.used_time - o.last_seen
        age = max(o.unseen_s, stamp_age)
        if not (-1e-6 <= stamp_age <= config.YOLO_MAX_AGE_S and 0. <= age <= config.YOLO_MAX_AGE_S):
            continue
        if o.moving:
            if not all(map(math.isfinite, (o.vx, o.vy))) or math.hypot(o.vx, o.vy) < .20:
                continue
            if shadowed(o):
                continue
            yield o.id, None, _from_track(frame, o, (o.vx, o.vy), age, False)
        elif history is not None:
            hint = history.hint(o.id)
            if hint is not None and not shadowed(o):
                yield None, None, _from_track(frame, o, hint, age, True)


class _Corridor:
    """只构建一次前方轨迹。每个弧长位置上解矩形投影重叠的时间区间。"""

    def __init__(self, site, tracker, pose, speed, limits, latency_s):
        self.v, self.decel = speed, max(.05, limits.decel)
        self.delay = config.OBSTACLE_REACTION_S + max(0., latency_s)
        self.braking = self.delay * speed + speed ** 2 / (2 * self.decel)
        self.horizon = min(8., max(3.5, self.delay + speed / self.decel + 1.5))
        length = max(config.OBSTACLE_LOOKAHEAD_M, self.braking + 5.)
        points = tracker.points
        start = np.searchsorted(points[:, 3], tracker.s, side="right")
        end = np.searchsorted(points[:, 3], tracker.s + length, side="right")
        ahead = points[start:end]
        self.d = np.r_[0., ahead[:, 3] - tracker.s]
        poses = np.vstack((pose, ahead[:, :3]))
        self.x, self.y = poses[:, 0], poses[:, 1]
        self.c, self.s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
        self.a, self.b = .5 * site.length, .5 * site.width
        curvature = max(1 / config.TURN_RADIUS_M, np.max(np.abs(ahead[:, 4]), initial=0.))
        self.pad = config.BODY_MARGIN_M + .5 * config.PATH_STEP_M * (1 + site.radius * curvature)
        # 最早按允许加速度走到巡航速度。最晚覆盖弯道减速及短时松油。停车时也要验证起步。
        acceleration = max(.05, limits.accel)
        vmax = max(.1, speed, limits.cruise)
        reach = (vmax ** 2 - speed ** 2) / (2 * acceleration)
        self.early = ((np.sqrt(speed ** 2 + 2 * acceleration * np.minimum(self.d, reach)) - speed)
                      / acceleration + np.maximum(0., self.d - reach) / vmax)
        nominal = np.full_like(self.d, max(speed * .85, .1))
        for bend in getattr(tracker, "bends", ()):
            if bend.start > tracker.s + length:
                break
            inside = (self.d + tracker.s >= bend.start) & (self.d + tracker.s <= bend.end)
            nominal[inside] = np.minimum(nominal[inside], max(.1, bend.speed * .85))
        self.late = np.cumsum(np.diff(self.d, prepend=0.) / nominal) + self.delay
        if speed < .3:
            self.late[:] = self.horizon

    def intervals(self, o):
        # 对车身和障碍各自的两条轴求 |p + v*t| <= r + growth*t，再取四组时间窗的交集。
        dx, dy = o.x - self.x, o.y - self.y
        c, s = math.cos(o.heading), math.sin(o.heading)
        ca, sa = abs(c * self.c + s * self.s), abs(s * self.c - c * self.s)
        along = o.vx * self.c + o.vy * self.s
        side = o.vy * self.c - o.vx * self.s
        p = np.array([dx * self.c + dy * self.s, dy * self.c - dx * self.s,
                      dx * c + dy * s, dy * c - dx * s])
        v = np.array([along, side, np.full_like(dx, o.vx * c + o.vy * s),
                      np.full_like(dx, o.vy * c - o.vx * s)])
        r = np.array([self.a + o.a * ca + o.b * sa, self.b + o.a * sa + o.b * ca,
                      o.a + self.a * ca + self.b * sa, o.b + self.a * sa + self.b * ca]) + self.pad
        # 对轴翻转使速度为正，处理目标不动、相对速度小于误差增长率时的半无限区间。
        p = np.where(v < 0, -p, p)
        v = abs(v)
        lower = (-r - p) / (v + o.growth)
        rate = v - o.growth
        with np.errstate(divide="ignore", invalid="ignore"):
            edge = (r - p) / rate
        enter = np.max(np.maximum(lower, np.where(rate < 0., edge, -np.inf)), axis=0)
        leave = np.min(np.where(rate > 0., edge, np.where((rate == 0.) & (r < p), -np.inf, np.inf)), axis=0)
        return enter, leave, along, side

    def assess(self, actor):
        enter, leave, along, side = self.intervals(actor)
        # 物体已通过和主车早已驶过是两种不同情况。时间窗必须实际重叠。
        pad = .08 + actor.age * .5
        start = np.maximum(np.maximum(enter, self.early - pad), 0.)
        end = np.minimum(np.minimum(leave, self.late + pad), self.horizon)
        conflicts = np.flatnonzero(start <= end)
        # 等待中向前检查一车长，直到实物离开。起步反应时间内即将横穿也继续等候。
        launch_window = self.delay if self.v < .3 else 0.
        now = np.flatnonzero((enter <= launch_window) & (leave >= np.maximum(0., enter)))
        current = float(self.d[now[0]]) if now.size else math.inf
        # 制动范围内若仍有实物，车速预测再乐观也不放行。静止时保留起步净空。
        launch_blocked = self.v < .3 and current <= 2 * self.a
        hard = launch_blocked or current <= max(1.5, self.braking + .8)
        if not conflicts.size and not hard:
            return None
        i = int(conflicts[0]) if conflicts.size else int(now[0])
        gap = float(self.d[i])
        ttc = float(start[conflicts].min()) if conflicts.size else math.inf
        if hard and current < gap:
            gap, i = current, int(now[0])

        parallel = abs(side[i]) <= .35 * abs(along[i])
        if parallel and along[i] > 0. and math.isfinite(current) and not hard:
            # 前车同向时按时距跟随。进入硬制动距离后仍按当前车尾位置制动。
            spacing = min(current, gap)
            cap = max(0., float(along[i]) + .5 * (spacing - 1. - 1.2 * self.v))
            return math.inf, cap, ttc, "follow"

        lag = self.decel * self.delay
        cap = math.sqrt(lag ** 2 + 2 * self.decel * max(0., gap - .45)) - lag
        if parallel and along[i] < 0.:
            mode = "oncoming"
        else:
            mode = "stop" if hard or gap <= self.braking + .8 else "yield"
            # 横穿时约束抵达冲突段的时间，尽量不必停车再起步。
            clear_time = min(self.horizon, float(leave[i])) + .25
            cap = min(cap, max(0., gap - .35) / clear_time)
        if launch_blocked or (gap <= 1.5 and self.v < .3):
            cap = 0.
        return gap, cap, ttc, mode


def predict_motion(site, tracker, pose, msg, limits, tracks=(), *, latency_s=0., history=None):
    """复核前方动态目标，返回交会制动距离和限速。没有动态目标时不采样路线。

    sdk_indices 是 msg.obstacles 的列表下标。只在本帧替代这批对象的静态扫掠，
    不修改融合地图、停车位占用和独立的紧急防撞判断。未稳定的速度只能额外预警。
    """
    track_ids, sdk_indices = set(), set()
    corridor = None
    gap = speed_cap = ttc = math.inf
    mode = "clear"
    for track_id, sdk_index, actor in _targets(site, msg, tracks, history):
        if corridor is None:
            corridor = _Corridor(site, tracker, pose, max(0., msg.main_vehicle.speed), limits, latency_s)
        if sdk_index is not None:
            sdk_indices.add(sdk_index)
        if track_id is not None:
            track_ids.add(track_id)
        risk = corridor.assess(actor)
        if risk is None:
            continue
        distance, cap, time, kind = risk
        if distance < gap or (distance == gap and cap < speed_cap):
            mode = kind
        gap, speed_cap, ttc = min(gap, distance), min(speed_cap, cap), min(ttc, time)
    return MotionRisk(frozenset(track_ids), frozenset(sdk_indices), gap, speed_cap, ttc, mode)
