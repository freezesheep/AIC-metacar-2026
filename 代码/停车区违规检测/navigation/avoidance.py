"""四向动态避让。先推演制动到停稳，再比较原路驶离、调速和两侧转出。"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely

import config
from perception.settings import CAR_LENGTH, CAR_WIDTH
from . import settings as cfg
from .connector import direct, sample_segments, search
from .corridors import Corridors
from .site import path_gap


TIMES = np.arange(0., cfg.CROSSING_LOOKAHEAD_S + .001, cfg.FORECAST_STEP_S)
LANE_CONFIRM_S = 2*cfg.HAZARD_INTERVAL_S  # 远期射线连续命中至少三次新观测
LANE_GAP_S = 4*cfg.HAZARD_INTERVAL_S      # 失联后不能沿用旧票


def _pose_at(points, arc, distances):
    return np.stack([np.interp(distances, arc, col) for col in
                     (points[:, 0], points[:, 1], np.unwrap(points[:, 2]))], axis=-1)


def _progress(speed, target, delay, accel):
    """反馈起效前按当前车速滑行，随后限加速度。刹停后保持原位置到时窗末端。"""
    dt = np.maximum(0., TIMES-delay)
    ramp = np.minimum(abs(target-speed)/accel, dt)
    return speed*TIMES + math.copysign(accel, target-speed)*ramp*(dt-.5*ramp)


def _separation(ego, size, other):
    """矩形分离轴，返回四个轴中最大的有符号净空。正值是实际间距的下界。"""
    dx, dy = other[:, 0]-ego[..., 0], other[:, 1]-ego[..., 1]
    a, b = ego[..., 2], other[:, 2]
    c, s = abs(np.cos(a-b)), abs(np.sin(a-b))
    return np.maximum.reduce((
        abs(dx*np.cos(a)+dy*np.sin(a)) - .5*(size.length+CAR_LENGTH*c+CAR_WIDTH*s),
        abs(dy*np.cos(a)-dx*np.sin(a)) - .5*(size.width+CAR_LENGTH*s+CAR_WIDTH*c),
        abs(dx*np.cos(b)+dy*np.sin(b)) - .5*(CAR_LENGTH+size.length*c+size.width*s),
        abs(dy*np.cos(b)-dx*np.sin(b)) - .5*(CAR_WIDTH+size.length*s+size.width*c)))


def _motion(h, now, rate=0., turn_s=1.2):
    """短时转弯预测采用圆弧接切线，始终同时保留匀速直行的可能性。"""
    heading = math.atan2(h.vy, h.vx)
    dt = TIMES + max(0., now-h.seen_s)
    if not rate:
        return np.column_stack((h.x+h.vx*dt, h.y+h.vy*dt, np.full_like(dt, heading)))
    yaw = heading + rate*np.minimum(dt, turn_s)
    run = np.maximum(0., dt-turn_s)
    speed = math.hypot(h.vx, h.vy)
    x = h.x + speed*((np.sin(yaw)-math.sin(heading))/rate + run*np.cos(yaw))
    y = h.y + speed*((math.cos(heading)-np.cos(yaw))/rate + run*np.sin(yaw))
    return np.column_stack((x, y, yaw))


def _crossing_alternatives(path, arc, tracks, history):
    """验证驶离方案时，额外考虑斜向接近的车转为横穿。不能只凭一次估出的纵向分量抢行。"""
    x, y, yaw = path[0]
    for h, forecast in tracks:
        if forecast[0, 2] != forecast[-1, 2]:
            continue
        # 在主车转向预瞄范围内取法向，避免把下一处弯道的方向套到当前路口。
        px, py = forecast[0, :2]
        ahead = (px-x)*math.cos(yaw)+(py-y)*math.sin(yaw)
        if not 0. < ahead < arc[-1]:
            continue
        tx, ty, heading = path[np.searchsorted(arc, min(ahead, cfg.MAX_LOOKAHEAD_M))]
        # 入弯时预瞄方向正在旋转。此时按主车未来法向虚构一条横穿线，
        # 会让同一辆银车随主车转向而转向。改用其实际速度、转弯趋势和前方固定占用。
        if abs(math.remainder(heading-yaw, math.tau)) > .18:
            continue
        nx, ny = -math.sin(heading), math.cos(heading)
        across = nx*h.vx+ny*h.vy
        speed = math.hypot(h.vx, h.vy)
        if abs(across) < .65*speed or ((px-tx)*nx+(py-ty)*ny)*across >= 0.:
            continue
        # 斜视时深度会抖动。不能由于单帧估速下降就判定对方会很晚才到。
        recent = max(math.hypot(p.vx, p.vy) for p in history[h.track_id])
        for v in (speed, recent) if recent-speed > .25 else (speed,):
            vx, vy = math.copysign(v, across)*nx, math.copysign(v, across)*ny
            yield h, np.column_stack((px+vx*TIMES, py+vy*TIMES, np.full_like(TIMES, math.atan2(vy, vx))))


def _around_parked(h, now, straight, parked):
    """直线外推会穿过停放车辆时，另验沿其近侧绕开的来车轨迹。"""
    if not parked:
        return
    x, y, yaw = straight[0]
    for p in parked:
        along = (p.x-x)*math.cos(yaw)+(p.y-y)*math.sin(yaw)
        side = (p.y-y)*math.cos(yaw)-(p.x-x)*math.sin(yaw)
        radius = p.radius+.5*CAR_WIDTH
        if not (0. < along <= (cfg.PREDICTION_S+2*cfg.YIELD_RESPONSE_S)*math.hypot(h.vx, h.vy)
                and abs(side) < radius):
            continue
        prev = abs(side)
        best = None
        for omega in (.15, .3, .45, .55):
            curve = _motion(h, now, -math.copysign(omega, side), 2.6)
            d = np.hypot(curve[:, 0]-p.x, curve[:, 1]-p.y).min()
            if d <= prev:
                break
            best, prev = curve, d
            if d >= radius:
                break
        if best is not None and prev >= radius-.35:
            yield h, best
            return


def _approach(h, traffic, history):
    """斜向接近弯道时再验转入对向通道的可能性，不为平行、远离或纯横穿的车造轨迹。"""
    if h.kind != "vehicle" or traffic.t-h.seen_s > .4:
        return
    x, y, yaw = traffic.xy_yaw
    c, s = math.cos(yaw), math.sin(yaw)
    along = (h.x-x)*c+(h.y-y)*s
    side = (h.y-y)*c-(h.x-x)*s
    closing = -(h.vx*c+h.vy*s)
    turn = math.remainder(math.atan2(y-h.y, x-h.x)-math.atan2(h.vy, h.vx), math.tau)
    if (not 8. < along < cfg.DETOUR_PREVIEW_M+cfg.MAX_LOOKAHEAD_M
            or abs(side) > cfg.TURN_RADIUS_M+CAR_WIDTH/2 or not .22 < abs(turn) < 1.
            or closing <= 1. or (closing <= 1.85 and len(history) < 3)
            or (abs(side) > CAR_WIDTH and side*(h.vy*c-h.vx*s) >= 0.)):
        return
    yield h, _motion(h, traffic.t, turn/2., 2.4)


def _sustained_turn(samples):
    """大角度持续转弯会迅速改变交会点。抑制相机测深来回跳动造成的假转向。"""
    if len(samples) < 4 or samples[-1].seen_s-samples[0].seen_s > 1.4:
        return False
    yaw = np.unwrap([math.atan2(p.vy, p.vx) for p in samples])
    change = abs(yaw[-1]-yaw[0])
    return .6 < change < 2. and change > .85*np.abs(np.diff(yaw)).sum()


def _travel(speed, target, available):
    """用慢、中、快三条进度曲线覆盖踏板响应差异，末段套用控制器的停车限速。"""
    slow = _progress(speed, target, cfg.ESCAPE_DELAY_S+(.22 if speed < .15 else 0.),
                     cfg.ESCAPE_ACCEL_MPS2)
    fast = _progress(speed, target, .12, cfg.ACCEL_MPS2)
    travel = np.array([slow, .5*(slow+fast), fast])
    if travel.max()+max(speed, target)**2/1.7 >= available:
        for i in range(1, len(TIMES)):
            # 按真实可行驶距离减速，不能依靠终点以外的位移获得净空。
            prev = travel[:, i-1]
            vmax = np.sqrt(1.7*np.maximum(0., available-prev))
            travel[:, i] = np.minimum(travel[:, i], prev+vmax*cfg.FORECAST_STEP_S)
    return np.minimum(available, travel)


def _clearance(points, arc, speed, traffic, nav, fixed, tracks, *, adaptive=False):
    travel = _travel(traffic.speed, speed, arc[-1])
    poses = _pose_at(points, arc, travel)
    clearance = math.inf
    alternatives = None
    for h, other in tracks:
        gap = _separation(poses, nav.size, other)
        pad = (.5*cfg.FORECAST_STEP_S*(max(traffic.speed, speed)+math.hypot(h.vx, h.vy))
               + min(.35, max(0., traffic.t-h.seen_s)))
        margin = float(gap.min())-pad
        if margin < cfg.BODY_MARGIN_M and adaptive:
            # 已转出后，银车直行与继续转弯可能需要不同的后续车速。
            # 首段命令必须相同，待更多观测到达且踏板能响应后才允许分支减速。
            if alternatives is None:
                alternatives = _braking_branches(points, arc, travel)
            margins = _separation(alternatives, nav.size, other).min(axis=(1, 2))-pad
            margin = max(margin, float(margins.max()))
        if margin < cfg.BODY_MARGIN_M:
            return None
        clearance = min(clearance, margin)
    end = np.searchsorted(arc, travel.max()+speed*cfg.YIELD_RESPONSE_S+
                          speed**2/(2*cfg.YIELD_DECEL_MPS2))+1
    section = points[:end]
    if path_gap(section, nav.size, fixed, planning=True) != len(section):
        return None
    return clearance


def _braking_branches(points, arc, travel):
    i = int(np.searchsorted(TIMES, cfg.ESCAPE_DELAY_S+2*cfg.HAZARD_INTERVAL_S, side="right"))
    dt = TIMES[i:]-TIMES[i-1]
    v = (travel[:, i-1:i]-travel[:, i-2:i-1])/cfg.FORECAST_STEP_S
    branches = []
    for decel in (.65, cfg.YIELD_DECEL_MPS2, 2.2, 3.):
        ramp = np.minimum(dt, v/decel)
        brake = travel[:, i-1:i]+ramp*(v-.5*decel*ramp)
        progress = np.minimum(travel, np.column_stack((travel[:, :i], brake)))
        branches.append(_pose_at(points, arc, progress))
    return np.asarray(branches)


@dataclass
class Maneuver:
    speed: float
    clearance: float
    side: str = "沿线驶离"
    splice: tuple | None = None
    detached: bool = False


def _exits(nav, station, fixed):
    """先找短程出口，允许单圆弧接直行。车尾脱离以前不强求回到原巡检线。"""
    i = int(np.searchsorted(nav.arc, station+.08))
    if i >= len(nav.arc)-1:
        return
    r = cfg.ESCAPE_RADIUS_M
    for angle in (-.62, .62, -1., 1., -1.37, 1.37, -1.65, 1.65):
        length = abs(angle)*r
        k = math.copysign(1./r, angle)
        lead = sample_segments(nav.points[i], [(length, k), (16.-length, 0.)])
        usable = path_gap(lead[:, :3], nav.size, fixed, planning=True)
        if not usable or lead[usable-1, 3] < max(length+cfg.PARK_STRAIGHT_M, 7.):
            continue
        yield (i, len(nav.arc)-1, lead[:usable, :3]), angle


def _join(lead, tail, size, fixed):
    """从已留出响应距离的出口接回原路线。以近处为先，无法接回时保留原候选供下次复查。"""
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(tail[:, :2], axis=0), axis=1))]
    indices = np.minimum(len(arc)-1, np.searchsorted(arc, (12., 18., 25., 34., 44.)))
    best, cost = None, math.inf
    for i in dict.fromkeys(indices):
        link = direct(lead[-1], tail[i], size, fixed)
        if link is None:
            continue
        length = np.linalg.norm(np.diff(link[:, :2], axis=0), axis=1).sum()
        if length > arc[i]+cfg.DETOUR_MAX_EXTRA_M or length+.2*arc[i] >= cost:
            continue
        cost = length+.2*arc[i]
        best = np.vstack((lead, link[1:], tail[i+1:]))
    return best


def _turns(nav, station, speed, fixed, rear):
    """两侧试不同横移幅度，保留转向响应距离，允许在原路线弯道前先沿切向驶离。"""
    i = int(np.searchsorted(nav.arc, station+max(.10, .18*speed)))
    if i >= len(nav.arc)-1:
        return
    radius = cfg.TURN_RADIUS_M
    # 后车追越时在侧方保持一段距离。过早接回会让车尾重新扫进后车的行驶带。
    straight = 19. if rear else 12.
    for angle in (0., -.58, .58, -.92, .92):
        k = math.copysign(1./radius, angle)
        length = radius*abs(angle)
        lead = sample_segments(nav.points[i], [(length, k), (length, -k),
                                                (max(3., straight-2*length), 0.)])[:, :3]
        if path_gap(lead, nav.size, fixed, planning=True) != len(lead):
            continue
        exits = [min(len(nav.arc)-1, int(np.searchsorted(nav.arc, nav.arc[i]+d)))
                 for d in (straight+8., straight+15., straight+23.)]
        for j in dict.fromkeys(exits):
            link = direct(lead[-1], nav.points[j], nav.size, fixed)
            if link is None:
                continue
            path = np.vstack((lead, link[1:]))
            added = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum()-(nav.arc[j]-nav.arc[i])
            if added > cfg.DETOUR_MAX_EXTRA_M:
                continue
            side = "左转避让" if angle > 0 else "右转避让" if angle < 0 else "直行避让"
            yield (i, j, path), side, added
            break


def _parking_conflict(pose, size, tracks, earliest):
    """终点须能容纳整个车身，检查到达后仍会经过该处的来车。"""
    conflict, first = None, math.inf
    for h, other in tracks:
        gaps = _separation(pose, size, other)
        pad = cfg.BODY_MARGIN_M+cfg.TRACKING_MARGIN_M+.5*cfg.FORECAST_STEP_S*math.hypot(h.vx, h.vy)
        hit = np.flatnonzero((TIMES >= earliest) & (gaps <= pad))
        if len(hit) and TIMES[hit[0]] < first:
            conflict, first = h, float(TIMES[hit[0]])
        elif conflict is None and _in_approach_lane(pose, size, other):
            # 尚在预测窗以外的同向追车也需让出通道，不把射线外推当作实测碰撞时刻。
            conflict = h
    return conflict, first


def _fixed_occupancy(traffic, nav, tracks):
    """动态车分时检查。未确认目标和短时失联车仍保留最后的实测占用。"""
    predicted = {h for h, _ in tracks}
    shapes = []
    for h in traffic.items:
        if h in predicted and traffic.t-h.seen_s <= .4:
            continue
        shape = shapely.Point(h.x, h.y)
        if h not in predicted and h.moving and math.hypot(h.vx, h.vy) > .2:
            dt = cfg.PREDICTION_S+max(0., traffic.t-h.seen_s)
            shape = shapely.LineString([(h.x, h.y), (h.x+h.vx*dt, h.y+h.vy*dt)])
        shapes.append(shape.buffer(h.radius))
    return shapely.union_all([nav.forbidden, *shapes]) if shapes else nav.forbidden


def _stop_on_route(nav, station, speed, fixed, tracks, *, last=False):
    """提前停车找最近直段，终点封闭时尽量保留原路线。停车时车尾也要离开黄网格。"""
    braking = speed*cfg.YIELD_RESPONSE_S+speed**2/(2*cfg.TURN_PREVIEW_DECEL_MPS2)
    i, j, end = np.searchsorted(nav.arc, [station, station+max(cfg.PARK_STRAIGHT_M, braking+.35),
                                          station+cfg.DETOUR_PREVIEW_M], side="right")
    end = i+path_gap(nav.points[i:end], nav.size, fixed, planning=True) if i < end else i
    if j >= end:
        return None
    bodies = shapely.polygons(nav.size.corners(nav.points[j:end]))
    clear = ~shapely.dwithin(bodies, nav.restricted, cfg.BODY_MARGIN_M+cfg.TRACKING_MARGIN_M+
                              cfg.STOP_TOLERANCE_M)
    candidates = j+np.flatnonzero(clear)
    for k in (candidates[::-1] if last else candidates):
        begin = np.searchsorted(nav.arc, nav.arc[k]-cfg.PARK_STRAIGHT_M)
        if nav.bends[begin:k].any():
            continue
        earliest = max(0., (nav.arc[k]-station)/max(speed, cfg.CLEAR_MPS)-.4)
        if _parking_conflict(nav.points[k], nav.size, tracks, earliest)[0] is None:
            return int(k)
    return None


def _recent_lanes(history, now):
    """用最新车心沿近期观测方向构建备选通道，仅给停车候选排序，不据此封路。"""
    for samples in history.values():
        h = samples[-1]
        age = max(0., now-h.seen_s)
        if age > LANE_GAP_S:
            continue
        for p in samples:
            if h.seen_s-p.seen_s <= 1.2:
                yield (h.x+h.vx*age, h.y+h.vy*age, math.atan2(p.vy, p.vx),
                       cfg.DETOUR_PREVIEW_M+cfg.CROSSING_LOOKAHEAD_S*math.hypot(p.vx, p.vy))


def _new_finish(nav, station, traffic, tracks, fixed, speed, lanes=()):
    """临近驻车时，从当前位置试两侧圆弧和直行出口，不再接回危险的原终点。"""
    i = min(len(nav.arc)-1, int(np.searchsorted(nav.arc, station+.18*traffic.speed)))
    r = cfg.TURN_RADIUS_M
    best = None
    cost = math.inf
    for angle in (0., -.86, .86, -1.08, 1.08):
        k = math.copysign(1./r, angle)
        a = abs(angle)*r
        segment = sample_segments(nav.points[i], [(a, k), (a, -k), (cfg.DETOUR_PREVIEW_M-2*a, 0.)])
        usable = path_gap(segment[:, :3], nav.size, fixed, planning=True)
        start = max(2*a+cfg.PARK_STRAIGHT_M, nav.size.length+cfg.PARK_STRAIGHT_M)
        for length in np.arange(start, cfg.DETOUR_PREVIEW_M, 1.):
            j = int(np.searchsorted(segment[:, 3], length))
            if j >= usable or length-3. >= cost:
                break
            path = segment[:j+1, :3]
            if not path_gap(path[-1:], nav.size, nav.restricted, planning=True):
                continue
            if _parking_conflict(path[-1], nav.size, tracks, 0.)[0] is not None:
                continue
            # 单帧偏航可能把同一条追车通道左右摇摆数米。优先选对近期方向都留有净空的落点。
            margin = min((_lane_margin(path[-1], nav.size, *lane) for lane in lanes), default=math.inf)
            penalty = 2.*max(0., cfg.DETOUR_CLEARANCE_M-margin)
            if length+penalty-3. >= cost:
                continue
            splice = i, len(nav.arc)-1, path
            points, arc = Avoidance._route(nav, station, traffic, splice)
            gap = _clearance(points, arc, speed, traffic, nav, fixed, tracks)
            if gap is not None and length+penalty-min(3., gap) < cost:
                best = Maneuver(speed, gap, "更换停车点", splice)
                cost = length+penalty-min(3., gap)
    if best is None and not nav.drive.finishing:
        # 两侧都被堵时，可以停在原路线末端的障碍物之前。当前仍处在冲突
        # 通道内时，不能仅凭终点安全就松刹，还需通过整段驶离检查。
        end = _stop_on_route(nav, station, traffic.speed, fixed, tracks, last=True)
        if end is not None and end < len(nav.arc)-1:
            splice = end, len(nav.arc)-1, nav.points[end:end+1]
            points, arc = Avoidance._route(nav, station, traffic, splice)
            gap = _clearance(points, arc, speed, traffic, nav, fixed, tracks)
            if gap is not None:
                return Maneuver(speed, gap, "更换停车点", splice)
    return best


def _in_approach_lane(pose, size, other):
    """从时窗末端继续检查车辆前行方向，避免把新终点设在同一条追车直线上。"""
    return _lane_margin(pose, size, *other[-1], cfg.DETOUR_PREVIEW_M) < 0.


def _lane_margin(pose, size, x, y, yaw, reach):
    dx, dy = pose[0]-x, pose[1]-y
    along = dx*math.cos(yaw)+dy*math.sin(yaw)
    if not 0. < along < reach:
        return math.inf
    across = abs(dy*math.cos(yaw)-dx*math.sin(yaw))
    extent = .5*(CAR_WIDTH + size.length*abs(math.sin(pose[2]-yaw))
                 + size.width*abs(math.cos(pose[2]-yaw)))
    return across-(extent+cfg.BODY_MARGIN_M+.3)


class Avoidance:
    """按制动轨迹复核临时让行、计划终点和挂 P 前的实测位置。"""

    def __init__(self):
        self.history = {}
        self.lanes = Corridors()
        self.pending = None
        self.next_join = -math.inf
        self.next_bend_check = -math.inf
        self.tracks = ()
        self.last_search = -math.inf
        self.active = None
        self.speed = 0.
        self.until = -math.inf
        self.failed = None
        self.finish_blocked = False
        self.relocated = False
        self.stop_requested = False
        self.stop_selected = False
        self.park_here = False
        self.last_stop_search = -math.inf
        self.lane_evidence = {}
        self.last_finish_risk = None

    def predict(self, traffic):
        tracks = []
        current = {}
        parked = [p for p in traffic.items if p.kind == "parked" and p.confirmed and not p.moving]
        for h in traffic.items:
            if not (h.moving and h.confirmed and h.kind != "barrier"
                    and math.hypot(h.vx, h.vy) >= .65):
                continue
            history = self.history.get(h.track_id, [])
            if not history or h.seen_s > history[-1].seen_s:
                history = [*history[-4:], h]
            current[h.track_id] = history
            straight = _motion(h, traffic.t)
            tracks.append((h, straight))
            tracks.extend(_approach(h, traffic, history))
            if len(history) >= 3:
                tracks.extend(_around_parked(h, traffic.t, straight, parked))
            # 两次方向变化同号且跨度足够才外推转向，避免把一次测距跳变当作拐弯。
            if len(history) >= 3:
                a, b, c = history[0], history[len(history)//2], history[-1]
                span = c.seen_s-a.seen_s
                if .28 <= span <= 1.4:
                    turns = np.diff(np.unwrap([math.atan2(p.vy, p.vx) for p in (a, b, c)]))
                    if turns[0]*turns[1] > 0 and .075 < abs(turns.sum()) < 1.4:
                        rate = float(np.clip(turns.sum()/span, -.55, .55))
                        # 方向持续变化时覆盖整段转弯。只外推到约四分之一圆，随后按切线行驶。
                        duration = min(2.6, math.pi/(2.*abs(rate)))
                        tracks.append((h, _motion(h, traffic.t, rate, duration)))
                        if abs(turns[1]) > 1.15*abs(turns[0]):
                            # 刚进入弯道时平均角速度滞后，再按最近一段的转速复核。
                            recent = float(np.clip(turns[1]/(c.seen_s-b.seen_s), -.55, .55))
                            if abs(recent) > abs(rate)+.04:
                                tracks.append((h, _motion(h, traffic.t, recent, 2.6)))
        self.history = current
        self.lanes.update(current, traffic.t)
        self.tracks = tuple(tracks)

    def turn_conflicts(self, traffic, nav, station, target):
        """在弯曲的来车轨迹上提前找相遇时刻，并回溯到主车能在通道外停车的位置。"""
        turns = [(h, p) for h, p in self.tracks if abs(p[-1, 2]-p[0, 2]) > .01]
        if not turns:
            return []
        path, arc = self._route(nav, station, traffic)
        travel = _travel(traffic.speed, target, arc[-1])
        poses = _pose_at(path, arc, travel)
        risks = []
        for h, other in turns:
            margin = cfg.BODY_MARGIN_M+cfg.TRACKING_MARGIN_M
            overlap = _separation(poses, nav.size, other) <= margin
            if not overlap.any():
                continue
            # 只回溯到这次冲突的起点。未来转弯之后的相遇不能封锁已驶离的路段。
            end = int(np.searchsorted(arc, travel[overlap].min(), side="right"))
            swept = _separation(path[:end, None, :], nav.size, other).min(axis=1) <= margin
            free = np.flatnonzero(~swept)
            begin = min(end-1, int(free[-1])+1) if len(free) else 0
            risks.append((float(arc[begin]), h))
        return risks

    @staticmethod
    def _route(nav, station, traffic, splice=None):
        i = int(np.searchsorted(nav.arc, station+.03))
        j = int(np.searchsorted(nav.arc, station+cfg.DETOUR_PREVIEW_M))
        path = nav.points[i:j]
        if splice:
            begin, end, curve = splice
            i = min(i, begin)
            path = np.vstack((nav.points[i:begin], curve, nav.points[end+1:j]))
        # 在实测姿态和前方路线之间平滑消除跟踪误差，不让模型第一步瞬移回中心线。
        if not len(path):
            return np.asarray([traffic.xy_yaw]), np.array([0.])
        ds = max(.001, nav.arc[i]-station)
        arc = np.r_[0., ds, ds+np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
        expected = _pose_at(nav.points, nav.arc, station)
        diff = np.asarray(traffic.xy_yaw)-expected
        diff[2] = math.remainder(diff[2], math.tau)
        path = path + np.maximum(0., 1.-arc[1:, None]/cfg.MAX_LOOKAHEAD_M)*diff
        return np.vstack((traffic.xy_yaw, path)), arc

    def _threat(self, traffic, nav, station, path, arc, tracks, risks, planned_pass=None):
        v = traffic.speed
        # 检查提前制动和较迟响应两种停车轨迹，均包含后续静止的整个时间段。
        brakes = np.array([_progress(v, 0., .18, 3.6),
                           _progress(v, 0., cfg.YIELD_RESPONSE_S, cfg.YIELD_DECEL_MPS2)])
        stopped = _pose_at(path, arc, brakes)
        danger = None
        first = math.inf
        for h, other in tracks:
            # 迎面车辆已有整段侧移、并行及回正规划；本次仍把它纳入其他候选的碰撞检查。
            if (h.track_id == traffic.passing_id and station < traffic.passing_until
                    and not traffic.holding and not _sustained_turn(self.history[h.track_id])):
                # 主车开始侧移后车头方向会改变，不能因此把同一辆对向车当作新横穿车。
                # 原会车轨迹依然由常规冲突和转弯预测逐帧检查。
                continue
            if h == planned_pass:
                continue
            gap = _separation(stopped, nav.size, other).min(axis=0)
            hit = np.flatnonzero(gap <= cfg.BODY_MARGIN_M+.22)
            if not len(hit) or TIMES[hit[0]] >= first:
                continue
            # 已在远离的车不要求本车追着它驶离。前方真实占用仍归常规制动处理。
            if gap[0] <= gap.min()+.02 and gap[-1] > gap[0]:
                continue
            first, danger = float(TIMES[hit[0]]), h
        if danger is None and self.active is not None and (
                traffic.t < self.until or any(h.track_id == self.active for _, h in risks)):
            danger = next((h for h, _ in tracks if h.track_id == self.active), None)
        return danger, first

    def _resume(self, traffic, nav, station):
        if self.stop_requested or self.stop_selected or nav.drive.finishing:
            self.pending = None
        if self.pending is None or traffic.t < self.next_join:
            return
        if self.active is not None and nav.arc[-1]-station > 9.:
            return
        self.next_join = traffic.t+cfg.DETOUR_RETRY_S
        fixed = _fixed_occupancy(traffic, nav, self.tracks)
        start = min(len(nav.arc)-1, int(np.searchsorted(nav.arc, station+cfg.MAX_LOOKAHEAD_M)))
        # 只替换预瞄点以后的路径，先试短接回。任何链接都要重新通过动态预测。
        for lead_m in (0., 3., 7.):
            end = min(len(nav.arc)-1, int(np.searchsorted(nav.arc, nav.arc[start]+lead_m)))
            route = _join(nav.points[start:end+1], self.pending, nav.size, fixed)
            if route is None and lead_m == 0. and nav.arc[-1]-station <= 9.:
                # 单组公切线被停车排阻挡时，允许通过多段相切圆弧回接。
                tail = self.pending
                ds = np.linalg.norm(np.diff(tail[:, :2], axis=0), axis=1)
                k = min(len(tail)-1, int(np.searchsorted(np.r_[0., ds.cumsum()], cfg.DETOUR_WIDE_M*2)))
                link = search(nav.points[start], tail[k], nav.size, fixed, max_expansions=1500)
                if link is not None:
                    route = np.vstack((link, tail[k+1:]))
            if route is None:
                continue
            splice = start, len(nav.arc)-1, route
            points, arc = self._route(nav, station, traffic, splice)
            if _clearance(points, arc, max(nav.bend_mps, self.speed), traffic, nav,
                          fixed, self.tracks) is None:
                continue
            nav.splice(*splice, station)
            self.pending = None
            traffic._event("接回巡检路线", station, None)
            return

    def open_bend(self, traffic, nav, station, target):
        """弯内有停放车辆遮挡视线时，提前向空侧偏移，给突然出现的对向车留一辆车的宽度。"""
        if (traffic.t < self.next_bend_check or self.active is not None or self.pending is not None
                or self.stop_requested or self.stop_selected or nav.drive.finishing
                or traffic.holding or station < max(traffic.passing_until, nav.lock_until)
                or nav.arc[-1]-station < cfg.DETOUR_PREVIEW_M+cfg.TURN_RADIUS_M):
            return False
        self.next_bend_check = traffic.t+cfg.ESCAPE_RETRY_S
        parked = [h for h in traffic.items if h.kind == "parked" and h.confirmed and not h.moving]
        if not parked:
            return False
        r = cfg.TURN_RADIUS_M
        i, mid, end = np.searchsorted(nav.arc, [station+.05, station+1.6*r, station+cfg.DETOUR_PREVIEW_M])
        x, y, yaw = nav.points[i]
        turn = math.remainder(nav.points[end, 2]-yaw, math.tau)
        if abs(turn) < .8 or np.max(np.abs(nav.points[i:mid, 2]-yaw)) > .10:
            return False
        c, s = math.cos(yaw), math.sin(yaw)
        fixed = _fixed_occupancy(traffic, nav, self.tracks)
        for h in parked:
            along, side = (h.x-x)*c+(h.y-y)*s, (h.y-y)*c-(h.x-x)*s
            if not 1.6*r < along < 2.8*r or side*turn <= 0.:
                continue
            # 两车各保留车身、跟踪误差及路径离散的间距。已进入其他绕行段时不叠加横移。
            reserve = (h.radius+CAR_WIDTH+nav.size.width/2
                       +2*(cfg.BODY_MARGIN_M+cfg.TRACKING_MARGIN_M+cfg.PATH_STEP_M))
            shift = reserve+cfg.TRACKING_MARGIN_M-abs(side)
            if not cfg.BODY_MARGIN_M < shift <= nav.size.width+2*cfg.BODY_MARGIN_M:
                continue
            radius = cfg.ESCAPE_RADIUS_M
            angle = math.acos(1.-shift/(2*radius))
            k = -math.copysign(1./radius, side)
            lead = sample_segments(nav.points[i], [(radius*angle, k), (radius*angle, -k),
                (max(2., along+nav.size.width/2-2*radius*angle), 0.)])[:, :3]
            if path_gap(lead, nav.size, fixed, planning=True) != len(lead):
                continue
            for extra in (2*radius, 3*radius, 4*radius):
                j = min(len(nav.arc)-1, int(np.searchsorted(nav.arc, nav.arc[i]+along+extra)))
                link = direct(lead[-1], nav.points[j], nav.size, fixed)
                if link is None:
                    continue
                segment = np.vstack((lead, link[1:]))
                length = np.linalg.norm(np.diff(segment[:, :2], axis=0), axis=1).sum()
                if length > nav.arc[j]-nav.arc[i]+radius:
                    continue
                path, arc = self._route(nav, station, traffic, (i, j, segment))
                if _clearance(path, arc, min(target, nav.bend_mps), traffic, nav, fixed, self.tracks) is None:
                    continue
                nav.splice(i, j, segment, station)
                traffic._event("弯前预留会车空间", station, h, shift_m=round(float(shift), 2))
                return True
        return False

    def _exit(self, traffic, nav, station, tracks, fixed):
        best, cost = None, math.inf
        vmax = min(cfg.CLEAR_MPS, math.sqrt(cfg.ESCAPE_RADIUS_M*cfg.TURN_LATERAL_MPS2))
        adaptive = self.pending is not None and len(tracks) > 1 and len({h for h, _ in tracks}) == 1
        for splice, angle in _exits(nav, station, fixed):
            curve, arc = self._route(nav, station, traffic, splice)
            for speed in (vmax, nav.bend_mps, 1.35):
                gap = _clearance(curve, arc, speed, traffic, nav, fixed, tracks,
                                 adaptive=adaptive and speed >= nav.bend_mps)
                if gap is None:
                    continue
                # 保留速度余量和车身净空。禁停区可作为穿行段，不能作为最终驻车点。
                score = abs(angle)*.5 + .35*(vmax-speed)-min(3.5, gap)
                if score < cost:
                    side = "左转脱离" if angle > 0 else "右转脱离"
                    best, cost = Maneuver(speed, gap, side, splice, True), score
        return best

    def _confirmed_lane(self, goal, size, tracks, now):
        """只对预测窗外的改线要求连续证据。同一观测的多种转向、重复控制帧只算一票。"""
        current = {}
        confirmed = None
        for h, other in tracks:
            key = h.track_id, tuple(goal)
            if key in current or now-h.seen_s > LANE_GAP_S or not _in_approach_lane(goal, size, other):
                continue
            start, last, count = self.lane_evidence.get(key, (h.seen_s, h.seen_s, 1))
            if not 0. <= h.seen_s-last <= LANE_GAP_S:
                start, count = h.seen_s, 1
            elif h.seen_s > last:
                count += 1
            current[key] = start, h.seen_s, count
            if count >= 3 and h.seen_s-start >= LANE_CONFIRM_S-1e-6:
                confirmed = h
        self.lane_evidence = current
        return confirmed

    def _check_finish(self, traffic, nav, station, fixed, tracks):
        """停车请求不等于允许挂 P。先选可达位置，低速时改用实测全车轮廓复核。"""
        left = nav.arc[-1]-station
        quiet = traffic.speed <= config.QUIET_SPEED_MPS
        actual = quiet and (nav.drive.finishing or left <= .2)
        if quiet and (self.stop_requested or actual):
            pose = np.asarray(traffic.xy_yaw)
            body = shapely.Polygon(nav.size.corners([pose])[0])
            h, eta = _parking_conflict(pose, nav.size, tracks, 0.)
            # 实车已停稳时不重复扣规划跟踪误差，但禁止车角压入禁停区。
            self.park_here = (h is None and not shapely.dwithin(body, fixed, cfg.BODY_MARGIN_M)
                              and not shapely.dwithin(body, nav.restricted, cfg.BODY_MARGIN_M))
            if actual or self.park_here:
                self.finish_blocked = not self.park_here
                return h, eta
        if (self.stop_requested and not self.stop_selected and not nav.drive.finishing
                and traffic.t-self.last_stop_search >= cfg.ESCAPE_RETRY_S):
            self.last_stop_search = traffic.t
            k = _stop_on_route(nav, station, traffic.speed, fixed, tracks)
            if k is not None:
                self.stop_selected = True
                if k < len(nav.arc)-1:
                    nav.splice(k, len(nav.arc)-1, nav.points[k:k+1], station)
                    self.relocated = True
                    left = nav.arc[-1]-station
                traffic._event("沿线选取停车点", station, None, finish_xy=nav.points[-1, :2].round(2).tolist())
        if left > cfg.FINISH_PREVIEW_M:
            return None, math.inf
        earliest = max(0., left/max(traffic.speed, cfg.CLEAR_MPS)-.4)
        h, eta = _parking_conflict(nav.points[-1], nav.size, tracks, earliest)
        # 仅在仍有制动和复查空间时过滤远期射线。碰撞窗内、准备驻车及静态占用始终即时生效。
        braking = (traffic.speed*(cfg.YIELD_RESPONSE_S+LANE_CONFIRM_S)
                   + traffic.speed**2/(2*cfg.TURN_PREVIEW_DECEL_MPS2))
        if (h is not None and not math.isfinite(eta) and not nav.drive.finishing
                and left > braking+cfg.PARK_STRAIGHT_M):
            h = self._confirmed_lane(nav.points[-1], nav.size, tracks, traffic.t)
        else:
            self.lane_evidence.clear()
        self.finish_blocked = (h is not None or not path_gap(nav.points[-1:], nav.size, fixed, planning=True)
                               or not path_gap(nav.points[-1:], nav.size, nav.restricted, planning=True))
        return h, eta

    def choose(self, traffic, nav, station, target, blocked, risks, planned_pass=None):
        tracks = self.tracks
        self.finish_blocked = self.relocated = self.park_here = False
        check_stop = (self.stop_requested or nav.drive.finishing or
                      nav.arc[-1]-station <= (6. if self.pending is not None else cfg.FINISH_PREVIEW_M))
        if blocked or not check_stop:
            self.lane_evidence.clear()
        if blocked or not (tracks or check_stop):
            self.active = self.failed = None
            return None
        path, arc = self._route(nav, station, traffic)
        v = traffic.speed
        danger, first = self._threat(traffic, nav, station, path, arc, tracks, risks, planned_pass)
        # 交会区已进入一次转出所需的距离时就比较出口。等制动点本身被覆盖会错过转向窗口。
        turn_risk = None
        if danger is None and self.active is None:
            for gap, h in risks:
                if (gap <= cfg.TURN_RADIUS_M+cfg.MAX_LOOKAHEAD_M and h != planned_pass
                        and _sustained_turn(self.history.get(h.track_id, ()))):
                    turn_risk, danger = float(gap), h
                    break
        if danger is None and not check_stop:
            self.active = self.failed = None
            return None
        tracks = (*tracks, *_crossing_alternatives(path, arc, tracks, self.history))
        fixed = _fixed_occupancy(traffic, nav, tracks)
        if check_stop:
            rear, eta = self._check_finish(traffic, nav, station, fixed, tracks)
            if self.relocated:
                path, arc = self._route(nav, station, traffic)
            if rear is not None and (danger is None or eta < first):
                danger, first = rear, eta
        if not self.finish_blocked and (danger is None or self.park_here):
            self.active = self.failed = None
            return None

        max_speed = min(cfg.CLEAR_MPS, math.sqrt(cfg.TURN_RADIUS_M*cfg.TURN_LATERAL_MPS2))
        speeds = sorted({min(max_speed, s) for s in (target, max(target, v), max_speed) if s >= .1})

        # 原路线能通过时优先减少转向，读号降速有危险时才提高到空段速度。
        best = None
        if self.finish_blocked:
            # 仅对同一位置的同类失败限频。新终点出现威胁或来车进入预测窗时立即再查。
            risk = (tuple(nav.points[-1]), danger.track_id if danger else None,
                    math.isfinite(first), nav.drive.finishing)
            if risk != self.last_finish_risk or traffic.t-self.last_search >= cfg.ESCAPE_RETRY_S:
                self.last_search, self.last_finish_risk = traffic.t, risk
                lanes = tuple(_recent_lanes(self.history, traffic.t))
                best = _new_finish(nav, station, traffic, tracks, fixed, max_speed, lanes)
        if not self.finish_blocked:
            for speed in speeds:
                gap = _clearance(path, arc, speed, traffic, nav, fixed, tracks)
                if gap is not None:
                    best = Maneuver(speed, gap)
                    break
            # 同一辆车有多种预测时，先验证当前转出动作能否保留各自的制动退路。
            # 多车会遇必须有共同的整段安全轨迹，不能分别验证后拼成一条。
            if (best is None and self.pending is not None and len(tracks) > 1
                    and all(h == danger for h, _ in tracks)):
                speed = min(self.speed, math.sqrt(cfg.ESCAPE_RADIUS_M*cfg.TURN_LATERAL_MPS2))
                gap = _clearance(path, arc, speed, traffic, nav, fixed, tracks, adaptive=True)
                if gap is not None:
                    best = Maneuver(speed, gap)
        if not self.finish_blocked and best is None and traffic.t-self.last_search >= cfg.ESCAPE_RETRY_S:
            self.last_search = traffic.t
            cost = math.inf
            x, y, yaw = traffic.xy_yaw
            rear = (danger.x-x)*math.cos(yaw)+(danger.y-y)*math.sin(yaw) < -nav.size.length/2
            turning = _sustained_turn(self.history.get(danger.track_id, ()))
            # 来车仍在快速转向时先选远离其转向区的出口，交会结束后再决定接回点。
            for splice, side, added in (() if turning and not self.stop_selected else
                                        _turns(nav, station, v, fixed, rear)):
                curve, length = self._route(nav, station, traffic, splice)
                for speed in speeds:
                    gap = _clearance(curve, length, speed, traffic, nav, fixed, tracks)
                    if gap is None:
                        continue
                    score = added*.12 + .15*speed - min(3., gap)
                    if score < cost:
                        best, cost = Maneuver(speed, gap, side, splice), score
            if ((best is None or (first > cfg.PREDICTION_S and best.clearance < cfg.DETOUR_CLEARANCE_M))
                    and not self.stop_selected and not nav.drive.finishing
                    and (first <= cfg.PREDICTION_S or len(self.history.get(danger.track_id, ())) >= 2
                         or traffic._oncoming(nav, station, 0., danger)
                         or any(_approach(danger, traffic, self.history[danger.track_id])))):
                local = self._exit(traffic, nav, station, tracks, fixed)
                if local and (best is None or local.clearance > best.clearance+cfg.BODY_MARGIN_M):
                    best = local
        key = danger.track_id if danger is not None else "驻车净空"
        if best is None:
            if self.failed != key:
                traffic._event("驶离受阻", station, danger, stop_risk_s=round(first, 2) if math.isfinite(first) else None)
                self.failed = key
            self.active = None
            return None
        if best.splice:
            if best.detached and self.pending is None:
                self.pending = nav.points[best.splice[0]:].copy()
                self.next_join = traffic.t+cfg.ESCAPE_KEEP_S
            nav.splice(*best.splice, station)
            if self.finish_blocked:
                self.pending = None
                self.relocated = True
                self.stop_selected = True
                self.lane_evidence.clear()
                self.last_finish_risk = None
            self.finish_blocked = False
        elif not risks and not traffic.holding and best.speed <= target+.01 and self.active is None:
            # 正常速度即可先通过，无需中断巡检或生成一次虚假的改线事件。
            return None
        if self.active != key or best.splice:
            parking = (dict(finish_xy=nav.points[-1, :2].round(2).tolist())
                       if self.relocated else {})
            if turn_risk is not None:
                parking["turn_risk_m"] = round(turn_risk, 2)
            traffic._event(best.side, station, danger, **parking,
                           stop_risk_s=round(first, 2) if math.isfinite(first) else None,
                           clearance_m=round(best.clearance, 2) if math.isfinite(best.clearance) else None,
                           speed_mps=round(best.speed, 2))
        if danger is None:
            # 仅修改静态终点时仍按新路线处理让行和限速，不用驶离动作解除原有制动。
            self.active = self.failed = None
            return None
        self.active = key
        self.speed = best.speed
        if math.isfinite(first):
            self.until = traffic.t+cfg.ESCAPE_KEEP_S
        self.failed = None
        return best
