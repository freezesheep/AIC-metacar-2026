"""按当前位置到合法驻车点的实际行程估算收尾时机。"""
from __future__ import annotations

import math

import numpy as np
import shapely

import config
from . import settings as cfg
from .avoidance import (_clearance, _crossing_alternatives, _fixed_occupancy,
                        _parking_conflict, _stop_on_route)
from .connector import sample_segments
from .site import path_gap


def _outside(points, size, blocked):
    bodies = shapely.polygons(size.corners(points))
    return ~shapely.dwithin(blocked, bodies,
                            cfg.BODY_MARGIN_M + cfg.TRACKING_MARGIN_M + cfg.STOP_TOLERANCE_M)


def _reserve(nav):
    """在匀速行程之外计入再起步、末端减速、近期让行、驻车复核及发送。"""
    traffic = nav.traffic
    waits = [e["waited_s"] for e in traffic.events if "waited_s" in e]
    yielding = min(max(waits[-3:], default=0.), cfg.CROSSING_LOOKAHEAD_S + cfg.CLEAR_HOLD_S * 3)
    if any(h.moving for h in traffic.items):
        yielding = max(yielding, cfg.CROSSING_LOOKAHEAD_S)
    cruise = nav.bend_mps
    restart = max(0., cruise-traffic.speed)**2 / (2*cfg.ESCAPE_ACCEL_MPS2*cruise)
    if yielding > cfg.CLEAR_HOLD_S:
        # 长时间让行一般会完全停稳，恢复巡检时还要先松刹再重新加速。
        restart = max(restart, cfg.ESCAPE_DELAY_S + cruise/(2*cfg.ESCAPE_ACCEL_MPS2))
    brake = max(cruise, traffic.speed) / (2*config.SURVEY_STOP_DECEL)
    # 预留一次踏板响应、P 挡回显和原有上报窗口。让行预估不改变让行放行条件。
    return (restart + brake + cfg.YIELD_RESPONSE_S + max(cfg.CLEAR_HOLD_S, yielding)
            + cfg.PARK_OBSERVE_S + config.PARK_SETTLE_S + cfg.ESCAPE_DELAY_S + 2.)


def _route_eta(nav, station, probe):
    """越过本次停车窗口后，到下一段车身能完全离开禁停区的直道要多久。"""
    start, i = np.searchsorted(nav.arc, [station, probe])
    bends = np.r_[0, np.cumsum(nav.bends)]
    begins = np.searchsorted(nav.arc, nav.arc[i:]-cfg.PARK_STRAIGHT_M)
    candidates = i + np.flatnonzero(bends[begins] == bends[i:])
    if len(candidates):
        # 只用已确认的静止占用排除无法停车的窄窗口，移动目标按当前预测另行复核。
        fixed = [shapely.Point(h.x, h.y).buffer(h.radius) for h in nav.traffic.items
                 if h.confirmed and not h.moving and h.kind in ("parked", "barrier")]
        blocked = shapely.union_all([nav.restricted, nav.forbidden, *fixed])
        candidates = candidates[_outside(nav.points[candidates], nav.size, blocked)]
    # 路线末端暂时没有合格直道时，正常终点避障仍会搜索新出口。
    # 将一次改线行程计入预算，不能因此在时间充裕的开场就中止巡检。
    end = candidates[0] if len(candidates) else len(nav.arc)-1
    extension = 0. if len(candidates) else cfg.DETOUR_PREVIEW_M / nav.bend_mps
    lengths = np.diff(np.r_[station, nav.arc[start:end+1]])
    return extension + float(np.sum(lengths / np.minimum(nav.near_mps, nav.limits[start:end+1])))


def _exit(nav, station, fixed, tracks):
    """比较直行和左右转后直接停稳的出口，不要求再汇入原路线。"""
    traffic = nav.traffic
    guard = traffic.avoidance
    start = int(np.searchsorted(nav.arc, station+max(1., cfg.YIELD_RESPONSE_S*traffic.speed)))
    if start >= len(nav.arc):
        return None
    r = cfg.TURN_RADIUS_M
    best, cost = None, math.inf
    for angle in (0., -1., 1., -1.35, 1.35, -1.7, 1.7, -2., 2.):
        turn = abs(angle)*r
        curve = sample_segments(nav.points[start], [(turn, math.copysign(1./r, angle)),
                                                    (cfg.DETOUR_PREVIEW_M-turn, 0.)])
        begin = np.searchsorted(curve[:, 3], max(turn+cfg.PARK_STRAIGHT_M, nav.size.length))
        valid = np.flatnonzero(_outside(curve[begin:, :3], nav.size, nav.restricted))
        if not len(valid):
            continue
        j = begin+valid[0]
        length = nav.arc[start]-station + curve[j, 3]
        if length >= cost:
            continue
        splice = start, len(nav.arc)-1, curve[:j+1, :3]
        path, arc = guard._route(nav, station, traffic, splice)
        if path_gap(path, nav.size, fixed, planning=True) != len(path):
            continue
        score = length + guard.lanes.cost(path, nav.size)
        if score >= cost:
            continue
        predicted = (*tracks, *_crossing_alternatives(path, arc, tracks, guard.history))
        if (_parking_conflict(path[-1], nav.size, predicted, 0.)[0] is None
                and _clearance(path, arc, nav.bend_mps, traffic, nav, fixed, predicted) is not None):
            best, cost = (splice, float(length)/nav.bend_mps), score
    return best


class FinishGuard:
    def __init__(self):
        self.checked = -math.inf

    def review(self, nav, station, left):
        """留有足够时间就继续巡检。请求选点后，仍由本帧避障决策复核。"""
        traffic = nav.traffic
        guard = traffic.avoidance
        if (guard.stop_requested or guard.stop_selected or guard.active is not None
                or station < traffic.passing_until or not math.isfinite(left)
                or traffic.t-self.checked < cfg.ESCAPE_RETRY_S):
            return False
        self.checked = traffic.t
        speed = traffic.speed
        brake = speed*cfg.YIELD_RESPONSE_S + speed**2/(2*cfg.TURN_PREVIEW_DECEL_MPS2)
        # 在最后一个可制动点之前提前一轮检查，避免一步跨进连续禁停路段。
        probe = station + max(cfg.PARK_STRAIGHT_M, brake+.35) + cfg.ESCAPE_RETRY_S*cfg.CLEAR_MPS + .5
        reserve = _reserve(nav)
        # 让行中也可评估出口。这里只更新路线，绝不清空让行锁或跳过前路复查。
        if nav.arc[-1] < probe or _route_eta(nav, station, probe) + reserve < left:
            return False
        guard.predict(traffic)
        fixed = _fixed_occupancy(traffic, nav, guard.tracks)
        along = _stop_on_route(nav, station, speed, fixed, guard.tracks)
        # 目前尚可停在入口前时，不能越过最后的制动点再决定折返。
        if along is not None and nav.arc[along] <= probe:
            guard.stop_requested = True
            return True
        exit_plan = _exit(nav, station, fixed, guard.tracks)
        if exit_plan is None:
            if along is not None:
                guard.stop_requested = True
            return guard.stop_requested
        splice, travel = exit_plan
        if travel + reserve < left:
            return False
        if along is not None and (nav.arc[along]-station)/nav.near_mps <= travel:
            guard.stop_requested = True
            return True
        nav.splice(*splice, station)
        guard.stop_requested = guard.stop_selected = True
        traffic._event("提前驶出禁停区", station, None, remaining_s=round(left, 2),
                       parking_eta_s=round(travel+reserve, 2), finish_xy=nav.points[-1, :2].round(2).tolist())
        return True
