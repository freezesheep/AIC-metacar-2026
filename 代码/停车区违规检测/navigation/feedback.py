"""以本轮多视角车辆位置调整接下来的观察路线和速度。"""
from __future__ import annotations

import logging
import math

import numpy as np
import shapely
from shapely import Point

import config
from detection.positions import PositionMap
from detection.settings import MAX_TRACK_SHIFT
from perception.camera import Camera
from . import settings as cfg
from .approach import adjust
from .connector import sample_segments
from .coverage import Alternatives
from .site import path_gap, visual_shapes
from .traffic import Traffic
from .viewpoints import select_views

log = logging.getLogger("parking.route")


class Feedback:
    """采样线程发布只读目标列表，控制线程只在未进入跟踪窗口的直段改线。"""

    def __init__(self, regions, obstacles):
        self.positions = PositionMap(regions)
        self.zones = shapely.union_all([p for _, p in self.positions.zones])
        self.parking_rows = shapely.union_all([p for r, p in self.positions.zones if r["type"] == 0])
        self.restricted = shapely.union_all([p for r, p in self.positions.zones if r["type"] == 1])
        self.forbidden = shapely.union_all(visual_shapes(obstacles))
        self.plan = {}
        self.alternatives = Alternatives()
        self.reroutes = []
        self.stationary = ()
        self.traffic = Traffic()
        self.views = []
        self.observations = []
        self.window_pending = ()
        self.solved = False
        self.extension = None
        self.early_end = False
        self.sightings = (-1., ())
        self.last_check = -math.inf
        self.last_plan = -math.inf
        self.last_revisit = -math.inf
        self.lock_until = -1.
        self.changes = []
        self.applied = None
        self.dense = False
        self.phase = "巡检"
        self.pending = ()
        self.retakes = []

    def set_pending(self, centers):
        """采样线程只替换不可变快照。补拍期间不让异步定位抖动重置制动点。"""
        self.pending = tuple((float(x), float(y)) for x, y in centers
                             if math.isfinite(x) and math.isfinite(y))

    def publish(self, sample):
        station = sample["survey"]["progress_m"]
        if station - self.last_check >= cfg.GUIDANCE_STEP_M:
            self.last_check = station
            self.sightings = station, self.positions.guidance()
            self.stationary = tuple(sorted(self.positions.reviewable or ()))

    def attach(self, drive, msg):
        self.drive = drive
        self.base = drive.points.copy()
        self.original_m = drive.limit
        # 留存本轮几何闭环，仅在确有额外可拍角度且时间充足时延长一小段。
        join = np.flatnonzero((np.linalg.norm(self.base[:-1, :2]-self.base[-1, :2], axis=1)<1e-5)
                             & (np.cos(self.base[:-1, 2]-self.base[-1, 2]) > .999999))
        self.loop = self.base[join[0]:].copy() if len(join) else None
        self.arc = drive.arc
        self.bends = drive.bends.copy()
        self.points = drive.points
        self.size = drive.size
        # 按本轮实际路长和剩余时间选速，不按场景名称或编号切换。
        status = msg.scene_status
        usable = status.time_limit - status.used_time - config.RESERVE_S - cfg.RETAKE_MARGIN_S
        self.long_route = bool(self.arc[-1] > cfg.READ_MPS * usable)
        gain = cfg.LONG_ROUTE_GAIN_MPS if self.long_route else 0.
        self.bend_mps = min(cfg.CLEAR_MPS, cfg.BEND_MPS + gain)
        self.shift_mps = min(cfg.CLEAR_MPS, cfg.SHIFT_MPS + gain)
        self.near_mps = min(cfg.CLEAR_MPS, cfg.NEAR_MPS + gain)
        self.read_mps = min(cfg.CLEAR_MPS, cfg.READ_MPS + gain)
        self.retake_mps = cfg.LONG_ROUTE_RETAKE_MPS if self.long_route else cfg.RETAKE_MPS
        log.info("巡检 %.1f m，可用 %.1f s，读号 %.2f m/s，补拍 %.2f m/s，补拍预算 %.1f s",
                 self.arc[-1], usable, self.read_mps, self.retake_mps, self.retake_budget_s)
        cams = {c.id: c for c in msg.sensor.ego_rgb_cams}
        self.front = cams[drive.cams["front"]].position.x
        self.rear = cams[drive.cams["rear"]].position.x
        self.lateral = abs(cams[drive.cams["left"]].position.y)
        cam = cams[drive.cams["front"]]
        model = Camera(cam.model_dump(), msg.pose_gnss.model_dump(), (cam.image_height, cam.image_width))
        self.edge_ratio = model.fx/min(model.cx, model.w-model.cx)
        self._windows(())

    @property
    def retake_budget_s(self):
        if self.long_route:
            return min(cfg.RETAKE_BUDGET_S, cfg.LONG_ROUTE_RETAKE_BUDGET_S)
        return cfg.RETAKE_BUDGET_S

    def _blockers(self):
        # 其它任务车的遮挡由 select_views 逐目标判断，不能让目标自己的轮廓挡住视线。
        return self.forbidden.union(self.traffic.geometry(sight=True)) if self.traffic.items else self.forbidden

    def _windows(self, centers, station=0.):
        """车门在前、后相机斜拍时分辨率较高，分别以相机的安装位置计算观察窗口。"""
        n = len(self.arc)
        self.focus = np.zeros(n, bool)
        self.limits = np.full(n, cfg.CLEAR_MPS)
        self.limits[np.r_[self.bends, True]] = self.bend_mps
        # 弯道和横移过渡段均预留跟踪裕量。
        shifted = abs(self.points[:, 2] - self.base[:, 2]) > .015
        self.limits[shifted] = np.minimum(self.limits[shifted], self.shift_mps)
        self.window_pending = self.pending
        self.views = select_views(self.points, self.arc, self.bends, centers, self.front, self.rear,
                                  station=max(0., station-2.), pending=self.window_pending,
                                  previous=self.retakes, obstacles=self._blockers(),
                                  lateral=self.lateral, edge_ratio=self.edge_ratio)
        for view in self.views:
            seen = abs(self.arc-self.arc[view.index]) < cfg.VIEW_WINDOW_M
            self.focus |= seen
            self.limits[seen] = np.minimum(self.limits[seen],
                                           self.read_mps if view.side >= 7. else self.near_mps)
        # 依据前方低速点倒推制动速度，避免进弯或进入观察窗才突然刹车。
        distance = 2*cfg.TURN_PREVIEW_DECEL_MPS2*self.arc
        self.limits = np.sqrt(np.maximum(0., np.minimum.accumulate(
            (self.limits**2+distance)[::-1])[::-1]-distance))

    def _plan(self, station, centers, obstacle=None):
        self.last_plan = station
        if obstacle is None:
            reroute = self.alternatives.reconsider(self, station, centers)
            if reroute:
                self.reroutes.append(reroute)
                log.info("根据新占用重新选择后续巡检路线 %s", reroute)
                return
        if centers and station >= self.lock_until:
            # 移动车只占用本次候选横移的净空，既不作为观察目标，也不写入固定区域。
            blockers = self._blockers()
            if obstacle is not None:
                blockers = blockers.union(Point(obstacle).buffer(self.size.radius))
            keep_out = self.forbidden.union(self.traffic.geometry(cfg.PREDICTION_S))
            proposal = adjust(self.base, station, centers, self.size, keep_out,
                              pending=self.pending, obstacles=blockers, zones=self.zones,
                              parking_rows=self.parking_rows)
            movement = np.linalg.norm(proposal[:, :2]-self.base[:, :2], axis=1)
            changed = np.flatnonzero(movement > 1e-7)
            if len(changed):
                i, j = changed[0], changed[-1]
                self.points[i:j+1] = proposal[i:j+1]
                # 完成当前直段再解锁。绝不在已变形的路径上累计向内偏移。
                following = np.flatnonzero(self.bends[j:])
                self.lock_until = float(self.arc[j+following[0]] if following.size else self.arc[-1])
                event = dict(at_m=round(station, 2), from_m=round(float(self.arc[i]), 2),
                             to_m=round(float(self.arc[j]), 2), shift_m=round(float(movement.max()), 3),
                             targets=centers)
                self.changes.append(event)
                log.info("根据本轮观测调整 %.1f～%.1f m 的路线，最多横移 %.2f m",
                         event["from_m"], event["to_m"], event["shift_m"])
        self._windows(centers, station)

    def splice(self, start, end, path, station):
        """用等姿态连接的片段替换未来轨迹。保留已走站距，重建后续弧长及速度预瞄。"""
        old_end = self.arc[end]
        points = np.vstack((self.points[:start], path, self.points[end+1:]))
        points[:, 2] = np.unwrap(points[:, 2])
        ds = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
        arc = np.r_[self.arc[:start+1], self.arc[start]+np.cumsum(ds[start:])]
        bends = np.abs(np.diff(points[:, 2])) > .03*ds
        self.points = self.drive.points = points
        self.arc = self.drive.arc = arc
        self.bends = self.drive.bends = bends
        self.drive.limit = float(arc[-1])
        self.base = points.copy()
        self.lock_until = max(self.lock_until-old_end, 0.)+float(arc[start+len(path)-1])
        for shot in self.retakes:
            if shot["to_m"] >= self.arc[start]:
                shot["to_m"] = min(shot["to_m"], round(station, 2))
                shot["cancelled"] = True
        self._windows(self.sightings[1], station)

    def _extensions(self, length):
        """从实际终点按相同航向接出复查段。开放路线不能跳回开场位置。"""
        if (self.loop is not None and math.dist(self.loop[0, :2], self.points[-1, :2]) < 1e-5
                and math.cos(self.loop[0, 2]-self.points[-1, 2]) > .999999):
            yield self.loop[:2+math.ceil(length/cfg.PATH_STEP_M)]
            return
        radius = cfg.TURN_RADIUS_M
        for angle in (0., math.pi/2, -math.pi/2, math.pi, -math.pi):
            turn = abs(angle)*radius
            if length-turn >= 4.:
                yield sample_segments(self.points[-1], [
                    (turn, math.copysign(1./radius, angle)), (length-turn, 0.)])[:, :3]

    def _finish_plan(self, station, remaining):
        """可信全量复核通过即可就近停稳。否则按剩余时间选择额外的未读目标。"""
        left = self.arc[-1]-station
        if self.traffic.holding or station < self.traffic.passing_until:
            return
        if self.solved and not self.early_end and left > 8.:
            i = int(np.searchsorted(self.arc, station+6.))
            j = int(np.searchsorted(self.arc, station))
            if self.bends[j:i+1].any() or not path_gap(
                    self.points[i:i+1], self.size, self.restricted, planning=True):
                return
            blocked = self.forbidden.union(self.traffic.geometry(cfg.PREDICTION_S))
            if path_gap(self.points[j:i+1], self.size, blocked, planning=True) == i+1-j:
                self.splice(i, len(self.arc)-1, self.points[i:i+1], station)
                self.early_end = True
                log.info("全量复核已完成，选择前方直段停车，终点 %.1f m", self.arc[-1])
            return
        if (self.solved or self.extension or not self.pending or
                not 5. < left < 9. or station-self.last_revisit < .8):
            return
        spare = min(cfg.REVISIT_MAX_S, remaining-cfg.RETAKE_MARGIN_S-left/self.read_mps-2.)
        if spare < 4.:
            return
        self.last_revisit = station
        blocked = self.forbidden.union(self.traffic.geometry(cfg.PREDICTION_S))
        blockers = self._blockers()
        candidates = []
        for path in self._extensions(spare*self.read_mps):
            path = path[:path_gap(path, self.size, blocked, planning=True)]
            if len(path) < 2:
                continue
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
            bends = np.abs(np.diff(path[:, 2])) > .03*np.diff(arc)
            options = select_views(path, arc, bends, self.sightings[1], self.front, self.rear,
                                   pending=self.pending, obstacles=blockers, previous=self.retakes,
                                   lateral=self.lateral, edge_ratio=self.edge_ratio)
            for view in options:
                if not any(math.dist(view.target, xy) < 1.5 for xy in self.pending):
                    continue
                if any(not shot.get("cancelled") and shot["camera"] == view.camera and
                       math.dist(shot["target"], view.target) < 1.5 for shot in self.retakes):
                    continue
                end = int(np.searchsorted(arc, arc[view.index]+4.))
                if (end >= len(arc) or arc[end] > spare*self.read_mps or
                        bends[view.index:end].any() or not path_gap(
                            path[end:end+1], self.size, self.restricted, planning=True)):
                    continue
                candidates.append((view.score/(4.+arc[end]), view, path[:end+1], arc[end]))
        if candidates:
            _, view, path, distance = max(candidates, key=lambda z: z[0])
            self.splice(len(self.arc)-1, len(self.arc)-1, path, station)
            self.extension = dict(at_m=round(station, 2), extra_m=round(float(distance), 2),
                                  target=view.target, camera=view.camera)
            log.info("按剩余时间增加复查段 %s", self.extension)

    def _next_retake(self, station, i, speed, centers, max_side):
        """仅在即将经过的直段找清晰门字视角。站距和转向仍沿用巡检路径。"""
        if i >= len(self.bends) or self.bends[i]:
            return None
        candidates = [v for v in self.views if 3. < v.side < max_side
                      and -cfg.RETAKE_RADIUS_M+.05 < self.arc[v.index]-station < 6.
                      and any(math.dist(v.target, p) < 1.5 for p in centers)
                      and (not self.retakes or self.arc[v.index] >= self.retakes[-1]["to_m"]+.5)]
        if not candidates:
            return None
        view = min(candidates, key=lambda v: (self.arc[v.index], -v.score))
        center = float(self.arc[view.index])
        start, end = center-cfg.RETAKE_RADIUS_M, center+cfg.RETAKE_RADIUS_M
        if self._retake_limit(start, station) >= speed:
            return None
        return dict(at_m=round(station, 2), from_m=round(start, 2), to_m=round(end, 2),
                    camera=view.camera, target=view.target, speed_mps=self.retake_mps, entry_mps=round(speed, 3))

    def _retake_limit(self, start, station):
        # 沿用巡检的响应距离和预瞄减速度，在窗口前平滑收油。
        distance = max(0., start-station-.65)
        return math.sqrt(self.retake_mps**2 + 2*cfg.TURN_PREVIEW_DECEL_MPS2*distance)

    def _retake_speed(self, station, remaining, i, speed):
        centers = self.pending
        event = self.retakes[-1] if self.retakes and not self.retakes[-1].get("cancelled") else None
        if not centers and not event:
            return speed
        # remaining 已扣除提交预留时间。按全程保持读号速度估算余程，另留驻车裕量。
        spare = remaining - (self.arc[-1]-station)/self.read_mps - cfg.RETAKE_MARGIN_S
        if spare <= 0:
            return speed
        if event is None or station > event["to_m"]:
            if event:
                # 离开观察窗口也按距离恢复巡检速度，避免直接跳到空段高速。
                speed = min(speed, math.sqrt(self.retake_mps**2
                                             + 2*cfg.ACCEL_MPS2*(station-event["to_m"])))
            # 每窗预估增量包含减速和恢复车速的响应时间。
            cost = 2*cfg.RETAKE_RADIUS_M*(1/self.retake_mps - 1/self.read_mps) + .8
            if not centers or spare < cost or (len(self.retakes)+1)*cost > self.retake_budget_s:
                return speed
            # 常规预算仍优先双向近拍。预算不足每车一次时，扩大候选距离并优先覆盖不同车辆。
            max_side = 20.
            if cost*len(config.STICKER_IDS) > self.retake_budget_s:
                # 两次定位都可能偏离车心，按两端允许的位移去重。
                centers = tuple(xy for xy in centers if not any(
                    not shot.get("cancelled") and math.dist(xy, shot["target"]) < 2*MAX_TRACK_SHIFT
                    for shot in self.retakes))
                if not centers:
                    return speed
            event = self._next_retake(station, i, speed, centers, max_side)
            if event is None:
                return speed
            self.retakes.append(event)
            log.info("编号待核 %s，%s 相机补拍 %.1f～%.1f m，目标 %.2f m/s",
                     event["target"], event["camera"],
                     event["from_m"], event["to_m"], event["speed_mps"])
        self.phase = {"front": "前视补拍", "rear": "后视补拍"}.get(event["camera"], "侧视补拍")
        self.dense = True
        # 异步读号可能在入窗后才返回。此时宁可少拍，也不突然要求降到补拍速度。
        floor = math.sqrt(max(0., event["entry_mps"]**2 - 2*cfg.DECEL_MPS2*(station-event["at_m"])))
        return min(speed, max(floor, self._retake_limit(event["from_m"], station)))

    def speed(self, station, remaining, *, obstacle=None):
        if self.traffic.avoidance.active is not None:
            # 先完成已验证的脱离动作，控制线程随后会按本帧观测复核车速与净空。
            self.phase = "动态避让"
            self.dense = False
            return self.traffic.avoidance.speed
        if station < self.traffic.passing_until:
            self.phase = "对向避让"
            self.dense = False
            return self.traffic.passing_mps
        if (self.traffic.avoidance.stop_requested or self.traffic.avoidance.stop_selected
                or self.traffic.avoidance.pending is not None):
            # 已有停车请求时沿正在复核的路线行驶，不再向后接出补拍段。
            self.phase = "寻找安全停车点"
            self.dense = False
            i = min(len(self.arc)-1, int(np.searchsorted(self.arc, station)))
            return float(self.limits[i])
        self._finish_plan(station, remaining)
        snapshot = self.sightings
        if snapshot is not self.applied and station-self.last_plan >= .6:
            self._plan(station, snapshot[1], obstacle)
            self.applied = snapshot
        elif self.pending != self.window_pending:
            self._windows(snapshot[1], station)
        i = min(len(self.arc)-1, int(np.searchsorted(self.arc, station)))
        self.dense = bool(self.focus[i])
        # 预留约半米响应距离。起步、入弯和末端制动仍由原控制器保护。
        j = min(len(self.arc), int(np.searchsorted(self.arc, station+.65))+1)
        speed = float(self.limits[i:j].min())
        if self.dense:
            self.phase = "斜拍加密"
            for view in self.views:
                if abs(self.arc[view.index]-station) >= cfg.VIEW_WINDOW_M:
                    continue
                if view.far:
                    self.phase = "远景加密"
                if any(shot["camera"] == view.camera and abs(shot["at_m"]-station) < 4.
                       and math.dist(shot["target"], view.target) < 1.5 for shot in self.observations[-12:]):
                    continue
                self.observations.append(dict(at_m=round(station, 2), camera=view.camera,
                                              target=view.target, far=view.far, side_m=round(view.side, 2)))
            if remaining > 0 and (self.arc[-1]-station)/remaining > self.read_mps:
                speed = max(speed, min(self.bend_mps, self.near_mps))
        elif speed > self.shift_mps:
            self.phase = "空段转移"
        else:
            self.phase = "弯道或过渡"
        return self._retake_speed(station, remaining, i, speed)

    def outcome(self):
        actual = np.linalg.norm(np.diff(self.points[:, :2], axis=0), axis=1).sum()
        stable = self.positions.reviewable or set()
        centers = self.sightings[1]
        guard = self.traffic.avoidance
        parking = dict(stop_requested=guard.stop_requested, finish_xy=self.points[-1, :2].round(3).tolist(),
                       checked_xy=list(self.traffic.xy_yaw[:2]) if self.traffic.xy_yaw is not None else None,
                       clear_at_last_check=guard.park_here, finish_blocked=guard.finish_blocked)
        return dict(selection=self.plan, reroutes=self.reroutes,
                    original_m=round(float(self.original_m), 3), planned_m=round(float(actual), 3),
                    adjustments=self.changes, retakes=self.retakes, parking=parking,
                    traffic=self.traffic.events, revisit=self.extension, early_end=self.early_end,
                    view_windows=self.observations,
                    last_targets=[xy for xy in centers if xy in stable],
                    distant_hints=[xy for xy in centers if xy not in stable])

