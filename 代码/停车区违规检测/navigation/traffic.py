"""按整车占用与到达时间检查冲突，绕开静态障碍，区分迎面和横穿来车。"""
from __future__ import annotations

import logging
import math
from dataclasses import replace

import numpy as np
import shapely

from perception.hazards import Hazard, HazardTracker
from perception.settings import CAR_LENGTH, CAR_WIDTH
from . import settings as cfg
from .avoidance import Avoidance, _clearance, _fixed_occupancy
from .connector import direct, sample_segments, search
from .site import path_gap

log = logging.getLogger("parking.traffic")


def _length(path):
    return float(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum())


def _project(h, t):
    dt = max(0., t-h.seen_s) if h.moving else 0.
    return h.x+h.vx*dt, h.y+h.vy*dt


def _route_cost(path, size, blocked):
    """对相同起终点比较长度、累计转角和贴近障碍的程度。硬净空另行检查。"""
    turns = float(abs(np.diff(np.unwrap(path[:, 2]))).sum())
    bodies = shapely.polygons(size.corners(path[::3]))
    # 远处的车身采样对贴障代价贡献为零。只为进入惩罚范围的矩形求精确距离。
    near = shapely.dwithin(blocked, bodies, cfg.DETOUR_CLEARANCE_M)
    tight = np.maximum(0., cfg.DETOUR_CLEARANCE_M-shapely.distance(bodies[near], blocked))
    return _length(path) + 1.4*turns + .28*float(tight.sum()) + 2.*float(tight.max(initial=0.))


def detour(points, arc, station, size, blocked, center, radius, speed, *, allow_search=True,
           wide=False):
    """从剩余路线切出受阻的一段。两侧均尝试相切圆弧，必要时搜索带航向的栅格。"""
    # 本轮绕行的各个入口、出口和回接段使用同一占用几何，复用其空间索引。
    shapely.prepare(blocked)
    start = int(np.searchsorted(arc, station+(0. if wide and speed < .1 else max(.25, .48*speed))))
    stop = int(np.searchsorted(arc, station+cfg.DETOUR_PREVIEW_M+size.length))
    if start >= min(len(points)-1, stop):
        return None
    xy = np.asarray(center)
    mid = start + int(np.linalg.norm(points[start:stop, :2]-xy, axis=1).argmin())
    end = min(len(arc)-1, int(np.searchsorted(arc, arc[mid]+10.+radius)))
    if end <= mid or (not wide and arc[mid]-arc[start] < 2.):
        return None
    goal = points[end]
    # 同时比较多个接回点。避免短接回段在弯道中把车重新带向同一排障碍。
    offsets = (0., 5., 10., 15., cfg.DETOUR_WIDE_M) if wide else (0., 5., 10., 15.)
    exits = sorted({min(len(arc)-1, int(np.searchsorted(arc, arc[end]+extra))) for extra in offsets})
    exits = [i for i in exits if path_gap(points[i:i+1], size, blocked, planning=True)]
    if not exits:
        return None
    budget = arc[exits[-1]]-arc[start]+cfg.DETOUR_MAX_EXTRA_M
    # 前一段绕行可能正在回正。若出口接近直行，优先沿接回方向绕开下一障碍。
    yaw = goal[2] if abs(math.remainder(goal[2]-points[mid, 2], math.tau)) < .6 else points[mid, 2]
    normal = np.array([-math.sin(yaw), math.cos(yaw)])
    best, best_end, best_cost = None, end, math.inf
    # 排名时补齐至同一终点，同时检查接回后的短段，避免绕过一辆又立即被下一辆截停。
    tails = {}
    def consider(path, exit_index):
        nonlocal best, best_end, best_cost
        if _length(path) - (arc[exit_index]-arc[start]) >= cfg.DETOUR_MAX_EXTRA_M:
            return
        if exit_index not in tails:
            tail = points[exit_index:exits[-1]+1]
            tails[exit_index] = (_route_cost(tail, size, blocked)
                                 if path_gap(tail, size, blocked, planning=True) == len(tail)
                                 else math.inf)
        if not math.isfinite(tails[exit_index]):
            return
        # 跨弯抄近路会跳过原有的观察段。按每米采样，允许正常横移，只惩罚大幅偏离。
        reference = shapely.points(points[start:exit_index:6, :2])
        miss = shapely.distance(reference, shapely.LineString(path[:, :2]))
        cost = (_route_cost(path, size, blocked) + tails[exit_index]
                + .55*float(np.maximum(0., miss-3.).sum()))
        if cost < best_cost:
            best, best_end, best_cost = path, exit_index, cost

    for extra in (.45, 1.2):
        offset = size.width/2 + radius + cfg.BODY_MARGIN_M + cfg.TRACKING_MARGIN_M + extra
        for sign in (-1, 1):
            via = np.r_[xy+sign*offset*normal, yaw]
            if not path_gap(via[None, :], size, blocked, planning=True):
                continue
            first = direct(points[start], via, size, blocked)
            if first is None or _length(first) >= budget:
                continue
            for exit_index in exits:
                last = direct(via, points[exit_index], size, blocked)
                if last is None:
                    continue
                consider(np.vstack((first, last[1:])), exit_index)
    if wide or (allow_search and best is None):
        # 侧前方占用可能只挡住下一段弯道。允许直行延后转弯，也可向空侧先转出再接回。
        radius_m = cfg.TURN_RADIUS_M
        for angle in (0., -.42, .42, -.85, .85):
            lead = sample_segments(points[start], [(abs(angle)*radius_m,
                                   math.copysign(1./radius_m, angle)), (2., 0.)])[:, :3]
            if path_gap(lead, size, blocked, planning=True) != len(lead):
                continue
            for exit_index in exits:
                link = direct(lead[-1], points[exit_index], size, blocked)
                if link is not None:
                    consider(np.vstack((lead, link[1:])), exit_index)
    if best is None and allow_search:
        for i in dict.fromkeys((exits[0], exits[-1]) if wide else (exits[0],)):
            path = search(points[start], points[i], size, blocked, max_expansions=1800)
            if path is not None:
                consider(path, i)
    if best is None or path_gap(best, size, blocked, planning=True) != len(best):
        return None
    return start, best_end, best


def _pass_oncoming(nav, station, h, t, blocked):
    """迎面来车要尽早让出通道，并在通过对方车身后再回正。"""
    i = int(np.searchsorted(nav.arc, station+.05))
    if i >= len(nav.points)-1:
        return None
    origin = nav.points[i]
    c, s = math.cos(origin[2]), math.sin(origin[2])
    tangent, normal = np.array([c, s]), np.array([-s, c])
    delta = np.asarray(_project(h, t))-origin[:2]
    along, lateral = delta @ tangent, delta @ normal
    vx, vy = h.vx*c+h.vy*s, h.vy*c-h.vx*s
    if vx >= -.7 or abs(vy) > -.65*vx or along < 2*cfg.TURN_RADIUS_M:
        return None
    radius = cfg.TURN_RADIUS_M
    clearance = nav.size.width/2+h.radius+cfg.DETOUR_CLEARANCE_M+.55
    best, best_cost = None, math.inf
    for sign in (-1, 1):
        # 侧向有偏移时优先从远离来车的方向通过。
        shift = sign*lateral+clearance+max(0., sign*vy)*cfg.PREDICTION_S
        if not .4 < shift < 1.6*radius:
            continue
        angle = math.acos(1.-shift/(2.*radius))
        parallel = max(2., along+nav.size.length/2-2.*radius*math.sin(angle))
        path = sample_segments(origin, [(angle*radius, sign/radius),
                                        (angle*radius, -sign/radius), (parallel, 0.)])[:, :3]
        if path_gap(path, nav.size, blocked, planning=True) < len(path):
            continue
        for extra in (10., 16., 22.):
            j = min(len(nav.arc)-1, int(np.searchsorted(nav.arc, nav.arc[i]+along+extra)))
            link = direct(path[-1], nav.points[j], nav.size, blocked)
            if link is None:
                continue
            candidate = np.vstack((path, link[1:]))
            if _length(candidate)-(nav.arc[j]-nav.arc[i]) > cfg.DETOUR_MAX_EXTRA_M:
                continue
            cost = _route_cost(candidate, nav.size, blocked)-(nav.arc[j]-nav.arc[i])
            if cost < best_cost:
                best_cost, best = cost, (i, j, candidate)
    return best


class Traffic:
    """实例只属于本轮主控制线程。与异步识别队列分离，静止等待时仍更新相机。"""

    def __init__(self):
        self.tracker = HazardTracker()
        self.avoidance = Avoidance()
        self.t = self.scanned = self.last_try = -math.inf
        self.items = ()
        self.still_since = {}
        self.still_origin = {}
        self.visible_since = {}
        self.events = []
        self.holding = False
        self.hold_since = None
        self.last_block = None
        self.clear_since = None
        self._crossings = {}  # 本次让行中仍可能扫过近段路线的来车及最后观测时刻
        self.speed = 0.
        self.gap = math.inf
        self.passing_until = -math.inf
        self.passing_mps = 0.
        self.passing_id = None
        self.xy_yaw = None

    def observe(self, msg, frames, legacy, stationary=()):
        from platform_api import observation

        self.t = t = msg.scene_status.used_time
        p = msg.pose_gnss
        self.xy_yaw = (p.pos_x, p.pos_y, -math.radians(p.ori_z))
        self.speed = max(0., msg.main_vehicle.speed)
        if t-self.scanned >= cfg.HAZARD_INTERVAL_S:
            self.tracker.observe(observation(msg), frames, stationary)
            self.scanned = t
        self.items = self.tracker.snapshot
        if stationary:
            # 斜视车轮在相机切换时会造成车心跳变。只融合已确认、相距很近的静止彩车。
            fused = []
            for h in self.items:
                if h.kind == "parked" and h.confirmed and not h.moving:
                    xy = min(stationary, key=lambda p: math.dist(p, (h.x, h.y)))
                    if math.dist(xy, (h.x, h.y)) < 1.5:
                        h = replace(h, x=.7*xy[0]+.3*h.x, y=.7*xy[1]+.3*h.y,
                                    radius=max(h.radius, cfg.PARKED_RADIUS_M))
                fused.append(h)
            self.items = tuple(fused)
        # 长时间遮挡后仍保留本轮已证实的静止车。实时运动跟踪优先，远景提示不作固定占用。
        for i, xy in enumerate(stationary):
            if not any(h.kind != "barrier" and math.dist(xy, _project(h, t)) < 2.5 for h in self.items):
                self.items += (Hazard(*xy, cfg.PARKED_RADIUS_M, 0., 0., "parked", t,
                                      confirmed=True, track_id=-2-i),)
        # 原有多帧车体运动检测仍是后备，不重复计算同一目标。
        if legacy is not None and not any((h.kind == "vehicle" or h.moving) and
                math.dist(legacy, _project(h, t)) < 3. for h in self.items):
            self.items += (Hazard(*legacy, 2.5, 0., 0., "vehicle", t, moving=True, track_id=-1),)
        # 追踪器保留曾移动过的身份。只有速度和连续位置都稳定，才把长期停住的车纳入绕行。
        origins, since = {}, {}
        for h in self.items:
            if not h.confirmed or math.hypot(h.vx, h.vy) > .2:
                continue
            key, xy = h.track_id, (h.x, h.y)
            anchor = self.still_origin.get(key)
            if anchor is None or math.dist(xy, anchor) > (.5 if h.moving else 1.):
                origins[key], since[key] = xy, t
            else:
                origins[key], since[key] = anchor, self.still_since[key]
        self.still_origin, self.still_since = origins, since
        self.visible_since = {h.track_id: self.visible_since.get(h.track_id, t) for h in self.items}

    def geometry(self, horizon=0., *, sight=False):
        shapes = []
        for h in self.items:
            if sight and h.kind == "parked" and not h.moving:
                continue
            xy = _project(h, self.t)
            end = _project(h, self.t+horizon)
            axis = shapely.Point(xy) if xy == end else shapely.LineString([xy, end])
            shapes.append(axis.buffer(h.radius))
        return shapely.union_all(shapes)

    def _conflicts(self, nav, station):
        if not self.items:
            return []
        i, j = np.searchsorted(nav.arc, [station, station+cfg.DETOUR_PREVIEW_M])
        poses = np.vstack((self.xy_yaw, nav.points[i:j]))
        d = np.r_[0., nav.arc[i:j]-station]
        c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
        # 主车从静止恢复时也需要时间加速。用预计到达时段而非整条路径与银车当前位置相交。
        v = self.speed
        cruise = max(v, cfg.NEAR_MPS)
        ramp = (cruise**2-v**2)/(2.*cfg.ACCEL_MPS2)
        arrival = ((np.sqrt(v**2+2.*cfg.ACCEL_MPS2*np.minimum(d, ramp))-v)/cfg.ACCEL_MPS2
                   + np.maximum(0., d-ramp)/cruise)
        early = np.clip(arrival-.45, 0., cfg.PREDICTION_S)
        slow_arrival = np.maximum(arrival, d/max(1., v))
        stopping = cfg.YIELD_BUFFER_M + cfg.YIELD_RESPONSE_S*v + v*v/(2*cfg.YIELD_DECEL_MPS2)
        risks = []
        for h in self.items:
            x, y = _project(h, self.t)
            dx, dy = x-poses[:, 0], y-poses[:, 1]
            if math.hypot(dx[0], dy[0]) > cfg.DETOUR_PREVIEW_M+nav.size.radius+h.radius and not h.moving:
                continue
            # 在当前制动距离内始终保留真实占用。远处已在驶离的车按会车时间检查。
            velocity = math.hypot(h.vx, h.vy)
            moving = h.moving and h.confirmed and velocity > .2
            checks = (0.,)
            passing = False
            if moving:
                # 已在向空侧驶离时，按实际稳定车速估计交会时刻。减速或失去新鲜观测
                # 就恢复宽时窗，避免用当前静止假设把主车刹停在迎面车道中。
                passing = (h.track_id == self.passing_id and station < self.passing_until
                           and abs(v-self.passing_mps) < .18 and self.t-h.seen_s <= cfg.HAZARD_INTERVAL_S)
                late = np.minimum(cfg.PREDICTION_S, slow_arrival+(
                    cfg.HAZARD_INTERVAL_S if passing else cfg.YIELD_RESPONSE_S))
                checks = (0., early, .5*(early+late), late)
            oriented = moving and velocity >= 1. and h.kind == "vehicle" and self.t-h.seen_s <= .4
            if oriented:
                # 用来车法向投影区分并排通过和横穿。车宽额外留出方向估计误差。
                nx, ny = -h.vy/velocity, h.vx/velocity
                side_extent = (.5*nav.size.length*abs(nx*c+ny*s)
                               + .5*nav.size.width*abs(ny*c-nx*s) + CAR_WIDTH/2 + .45)
            contact = np.zeros(len(d), bool)
            # 规划轨迹需为跟踪误差和采样步长留空间，当前实测车身不再重复扣跟踪裕量。
            margin = np.full(len(d), cfg.BODY_MARGIN_M + .12)
            if h.confirmed and not h.moving:
                margin[0] = cfg.BODY_MARGIN_M
                margin[1:] = cfg.BODY_MARGIN_M + cfg.TRACKING_MARGIN_M + .5*cfg.PATH_STEP_M
            for k, dt in enumerate(checks):
                px, py = dx+h.vx*dt, dy+h.vy*dt
                along = px*c+py*s
                u = np.maximum(abs(along)-nav.size.length/2, 0.)
                lateral_gap = np.maximum(abs(py*c-px*s)-nav.size.width/2, 0.)
                # 仅忽略主车后方、运动方向不构成前方冲突且已驶离的目标。
                hit = (along >= -nav.size.length/2) & (u*u+lateral_gap**2 <= (h.radius+margin)**2)
                if oriented:
                    hit &= abs(px*nx+py*ny) <= side_extent+margin
                    # 车后侧斜向经过时包围圆过宽。用对方真实朝向复核车宽投影。
                    across = abs(py*c-px*s)
                    half = .5*(nav.size.width + CAR_LENGTH*abs(nx*c+ny*s)
                               + CAR_WIDTH*abs(ny*c-nx*s))
                    if dx[0]*c[0]+dy[0]*s[0] < -nav.size.length/2:
                        hit &= (across <= half+margin)
                        hit &= abs(px*nx+py*ny) <= side_extent-.45+margin
                if moving and k == 0:
                    hit &= d <= stopping + .5
                contact |= hit
            if oriented and not passing:
                # 让行时应停在横穿车的通道外。只对双方到达时间重叠的交叉段提前制动，
                # 不能把预计两车相遇的点直接当成主车停车点。
                cross = abs(nx*c+ny*s)
                lane = (abs(dx*nx+dy*ny) <= side_extent+margin) & (cross > .65)
                distance = dy*nx-dx*ny
                # 来车中心已驶过且在车尾后方，不能把已经驶离的部分当作前方通道。
                lane &= (distance >= 0.) | (dx*c+dy*s >= -nav.size.length/2)
                extent = (.5*nav.size.length*abs(ny*c-nx*s)
                          + .5*nav.size.width*cross + h.radius + margin)
                enter = (distance-extent)/velocity
                leave = (distance+extent)/velocity
                overlap = (lane & (enter <= cfg.CROSSING_LOOKAHEAD_S)
                           & (enter <= slow_arrival+.65) & (leave >= np.maximum(0., arrival-.45)))
                if overlap.any():
                    first = int(overlap.argmax())
                    while first > 0 and lane[first-1]:
                        first -= 1
                    contact[first] = True
            if contact.any():
                risks.append((float(d[contact.argmax()]), h))
        return sorted(risks, key=lambda r: r[0])

    def _oncoming(self, nav, station, gap, h):
        """只为持续迎面驶来的银车提前寻路。横穿车保持让行优先。"""
        if h.kind != "vehicle" or not h.moving or not h.confirmed or self.t-h.seen_s > .4:
            return False
        i = min(len(nav.arc)-1, int(np.searchsorted(nav.arc, station+gap)))
        c, s = math.cos(nav.points[i, 2]), math.sin(nav.points[i, 2])
        along, side = h.vx*c+h.vy*s, h.vy*c-h.vx*s
        return along < -.7 and abs(side) < -.65*along

    def _crossing_pending(self, nav, station, risks):
        """刹停改变了本车预计到达时刻，不能据此认定刚才的来车已离开。"""
        watch = set(self._crossings)
        watch.update(h.track_id for gap, h in risks
                     if gap <= cfg.YIELD_BUFFER_M+1.+cfg.YIELD_RESPONSE_S*self.speed
                     and h.kind == "vehicle" and h.confirmed and h.moving)
        if not watch:
            return False
        # 仅复核重新起步能到达的近段，随弯道和改线重算。保留实际观测位置，
        # 不能仅凭短暂遮挡期间的速度外推，推断对方车尾已经通过。
        ahead = min(cfg.DETOUR_PREVIEW_M, cfg.CLEAR_MPS*cfg.PREDICTION_S + .5*nav.size.length)
        i, j = np.searchsorted(nav.arc, [station, station+ahead])
        poses = np.vstack((self.xy_yaw, nav.points[i:j]))
        c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
        for h in self.items:
            if h.track_id not in watch or h.kind != "vehicle":
                continue
            dx, dy = h.x-poses[:, 0], h.y-poses[:, 1]
            margin = h.radius+cfg.BODY_MARGIN_M+cfg.TRACKING_MARGIN_M
            radius = .5*nav.size.width+margin
            speed = math.hypot(h.vx, h.vy)
            if speed <= .2:
                # 来车已停在侧面或已改线绕开时，以当前路径的实际占用为准。
                if (h.track_id in self._crossings and any(r.track_id == h.track_id for _, r in risks)
                        and np.any(dx*dx+dy*dy <= radius**2)):
                    self._crossings[h.track_id] = h.seen_s
                continue
            # 对每个路线采样点求来车最近时刻。弯道上斜向擦过的迎面车横向分量
            # 可能很小，复核它是否正逼近车身（含车头两角），不锁住同向或已错开的车。
            closing = -(dx*h.vx+dy*h.vy)
            dt = np.clip(closing/speed**2, 0., cfg.CROSSING_LOOKAHEAD_S)
            px, py = dx+h.vx*dt, dy+h.vy*dt
            crossing = abs(c*h.vy-s*h.vx) > .65*speed
            swept = px*px+py*py <= radius**2
            approaching = (c*h.vx+s*h.vy < 0.) & (closing > 0.)
            front = np.maximum(abs(px*c+py*s)-.5*nav.size.length, 0.)
            side = np.maximum(abs(py*c-px*s)-.5*nav.size.width, 0.)
            if np.any((crossing & swept) | (approaching & (front*front+side*side <= margin**2))):
                self._crossings[h.track_id] = h.seen_s
            elif h.track_id in self._crossings and closing[np.argmin(dx*dx+dy*dy)] <= 0.:
                self._crossings[h.track_id] = -math.inf
        # 短时失联或速度跳变保留上一观测。直至真正放行前，同一目标重新接近仍要复核。
        return any(self.t-t <= cfg.CLEAR_HOLD_S for t in self._crossings.values())

    def protect(self, nav, station, remaining, target, *, road_blocked=False):
        self.avoidance.predict(self)
        if not road_blocked:
            self.avoidance._resume(self, nav, station)

        def conflicts():
            risks = self._conflicts(nav, station)
            risks.extend(self.avoidance.turn_conflicts(self, nav, station, target))
            return sorted(risks, key=lambda r: r[0])

        risks = conflicts()
        if not risks and not road_blocked and self.avoidance.open_bend(self, nav, station, target):
            target = min(target, nav.bend_mps)
            risks = conflicts()
        # 迎面来车只有在整段会车曲线已求出并通过分时校验后，才能跳过停车位置复核。
        proposal = planned_pass = None
        if risks and not road_blocked and self.t-self.last_try >= cfg.DETOUR_RETRY_S:
            gap, h = risks[0]
            if self._oncoming(nav, station, gap, h) and station >= self.passing_until:
                proposal = _pass_oncoming(nav, station, h, self.t,
                                          nav.forbidden.union(self.geometry(cfg.PREDICTION_S)))
                if proposal is not None:
                    path, arc = self.avoidance._route(nav, station, self, proposal)
                    tracks = self.avoidance.tracks
                    if _clearance(path, arc, max(nav.bend_mps, self.speed), self, nav,
                                  _fixed_occupancy(self, nav, tracks), tracks) is not None:
                        planned_pass = h
                    else:
                        proposal = None
        # 在让行锁定期间也逐帧检查后车和横穿来车。通过验证的短程脱离优先于补拍预算。
        move = self.avoidance.choose(self, nav, station, target, road_blocked, risks, planned_pass)
        if move is not None:
            if self.holding:
                self._event("恢复", station, None, waited_s=round(self.t-self.hold_since, 2),
                            reason="原停车位置存在碰撞风险")
            self.holding = False
            self.hold_since = self.clear_since = self.last_block = None
            self._crossings.clear()
            self.gap = math.inf
            self.passing_until = -math.inf
            nav.phase = move.side
            return move.speed
        if self.avoidance.relocated:
            proposal = planned_pass = None
            risks = conflicts()
            target = min(target, nav.bend_mps)
        if not self.avoidance.finish_blocked and risks and self.t-self.last_try >= cfg.DETOUR_RETRY_S:
            gap, h = risks[0]
            fixed_cone = h.kind == "barrier" and (h.confirmed or
                          self.t-self.visible_since.get(h.track_id, self.t) >= 1.)
            settled = self.t-self.still_since.get(h.track_id, self.t)
            waiting_car = (h.confirmed and h.kind == "vehicle" and
                           settled >= (cfg.MOVING_STOP_S if h.moving else cfg.VEHICLE_STATIC_S))
            parked = h.kind == "parked" and h.confirmed
            oncoming = self._oncoming(nav, station, gap, h) and station >= self.passing_until
            if oncoming or waiting_car or (not h.moving and (fixed_cone or parked)):
                self.last_try = self.t
                wide = (self.hold_since is not None and self.t-self.hold_since >= cfg.WAIT_REPLAN_S
                        and self.speed < .1)
                if oncoming:
                    if h != planned_pass:
                        proposal = None
                else:
                    blocked = nav.forbidden.union(self.geometry(cfg.PREDICTION_S))
                    proposal = detour(nav.points, nav.arc, station, nav.size, blocked,
                                      (h.x, h.y), h.radius, self.speed, wide=wide)
                if proposal is not None:
                    start, end, path = proposal
                    extra = _length(path)-(nav.arc[end]-nav.arc[start])
                    self.passing_until = -math.inf
                    self.last_block = None
                    if oncoming:
                        # 让出迎面车通道时暂停读号降速，按入弯速度和横向加速度限速。
                        self.passing_until = station+math.pi*cfg.TURN_RADIUS_M
                        self.passing_id = h.track_id
                        self.passing_mps = min(cfg.CLEAR_MPS, max(nav.bend_mps, self.speed),
                                               math.sqrt(cfg.TURN_LATERAL_MPS2*cfg.TURN_RADIUS_M))
                    nav.splice(start, end, path, station)
                    self._event("绕行", station, h, extra_m=round(float(extra), 2),
                                wide=wide, oncoming=oncoming,
                                rejoin_m=round(float(nav.arc[start+len(path)-1]), 2))
                    risks = conflicts()
                    target = min(target, self.passing_mps if oncoming else nav.bend_mps)
                elif self.last_block != h.track_id:
                    self.last_block = h.track_id
                    reason = "无可行曲线"
                    if self.holding and self.events and self.events[-1]["action"] == "让行":
                        self.events[-1].update(replan_blocked=reason, replan_time_s=round(self.t, 3))
                        log.info("持续让行期间重新选路受阻，%s", reason)
                    else:
                        self._event("绕行受阻", station, h, reason=reason)

        self.gap = 0. if road_blocked else risks[0][0] if risks else math.inf
        if risks and not road_blocked:
            gap, h = risks[0]
            if (h.kind == "vehicle" and not h.moving and
                    self.t-self.still_since.get(h.track_id, self.t) < cfg.VEHICLE_STATIC_S):
                # 运动尚未判明时为横移留一个转弯半径。等到车头快贴上去再规划就无法前进绕行。
                self.gap = max(0., gap-cfg.TURN_RADIUS_M)
        if self.avoidance.finish_blocked:
            # 只在终点前安全等候，不能直接进入不可撤销的 P 挡流程。
            self.gap = 0. if nav.drive.finishing else min(self.gap, max(0., nav.arc[-1]-station-nav.size.length))
        free = self.gap - cfg.YIELD_BUFFER_M - cfg.YIELD_RESPONSE_S*self.speed
        limit = math.sqrt(2*cfg.YIELD_DECEL_MPS2*max(0., free))
        # 进入停车区间后锁定让行，直至连续多帧无冲突。前车驶离时允许重新起步。
        if free <= .2:
            if not self.holding:
                self.hold_since = self.t
                self._event("让行", station, risks[0][1] if risks else None,
                            gap_m=round(float(self.gap), 2), road_blocked=bool(road_blocked))
            self.holding = True
            self.clear_since = None
        if self.holding:
            if self._crossing_pending(nav, station, risks) or self.gap < cfg.YIELD_BUFFER_M+1.:
                self.clear_since = None
            elif self.clear_since is None:
                self.clear_since = self.t
            elif self.t-self.clear_since >= cfg.CLEAR_HOLD_S:
                self.holding = False
                self._crossings.clear()
                self._event("恢复", station, None, waited_s=round(self.t-self.hold_since, 2))
                self.hold_since = None
                self.last_block = None
            if self.holding:
                nav.phase = "停车让行"
                return 0.
        if limit < target:
            nav.phase = "避障减速"
        return min(limit, target)

    def _event(self, action, station, hazard, **extra):
        event = dict(time_s=round(self.t, 3), at_m=round(station, 2), action=action, **extra)
        if hazard:
            event.update(track_id=hazard.track_id, kind=hazard.kind, moving=hazard.moving,
                         confirmed=hazard.confirmed, velocity_mps=[round(hazard.vx, 2), round(hazard.vy, 2)],
                         center=[round(v, 2) for v in _project(hazard, self.t)])
        self.events.append(event)
        log.info("避障 %s", event)
