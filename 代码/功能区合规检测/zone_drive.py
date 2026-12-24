"""功能区巡检驾驶。四路感知与让行在控制线程完成，车号识别在后台运行。"""
from __future__ import annotations

import math
import zlib
from statistics import median

import cv2
import numpy as np
from metacar import GearMode, SimCarMsg, VehicleControl

from zone_approach import angle, local_xy
from zone_capture import HOLD_BRAKE, Standstill
from zone_detour import RADIUS, DetourUnavailable, detour
from zone_inventory import project_cars
from zone_route import CORNER, CRUISE, RouteTracker, plan_route
from zone_sensing import PatrolVision
from zone_traffic import Traffic

RETAKE = 1.35
RESERVE_S = 7.
MAX_SPEED = 3.0
REPLAN_GAP_S = .5
REPLAN_TIMEOUT_S = 4.
REPLAN_LIMIT = 4
VEHICLE_RADIUS = 2.75   # 目标半对角线加投影余量，未知朝向时以圆包络估算


def position(msg):
    p = msg.pose_gnss
    return p.pos_x, p.pos_y, p.ori_z


def camera_frames(msg, images):
    specs = [c.model_dump(mode="json") for c in msg.sensor.ego_rgb_cams]
    frames = {i.id: i.frame for i in images}
    views = {}
    for direction in (0, 90, 180, 270):
        matches = [c for c in specs if abs(angle(c["orientation"]["ori_z"]-direction)) <= 8.]
        if len(matches) != 1:
            raise ValueError("四路相机标定不完整")
        c = matches[0]
        frame = frames.get(c["id"])
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or
                frame.shape != (c["image_height"], c["image_width"], 3)
                or not 3 < frame[::20, ::20].mean() < 252):
            raise ValueError("相机画面缺失或异常")
        views[direction] = c, frame
    if len({c["id"] for c, _ in views.values()}) != 4 or len(frames) != len(images):
        raise ValueError("相机编号重复")
    return views


def near_blocked(frame):
    """以地面中心走廊内连续暗块或饱和色作近障兜底，排除车头下缘与浅蓝地坪。"""
    h, w = frame.shape[:2]
    roi = frame[round(.62*h):round(.82*h), round(.30*w):round(.70*w)]
    hue, sat, val = cv2.split(cv2.cvtColor(cv2.resize(roi, (128, 64)), cv2.COLOR_BGR2HSV))
    ahead = np.abs(np.arange(128)-64) < (19 + .36*np.arange(64)[:, None])
    # 蓝地面局部饱和度也会超过 170。仅豁免色相和亮度都接近地坪的像素，
    # 深色车窗、轮胎和高饱和车漆仍参与检查，另有独立的车体投影检查。
    floor = (hue >= 108) & (hue <= 117) & (sat <= 212) & (val >= 164)
    blocked = ahead & (((sat > 170) & ~floor) | (val < 69))
    return bool(blocked.sum() > .065*ahead.sum() or np.max(blocked.sum(axis=0)) > 34)


def observed(views, pose, fixed=()):
    points = []
    for spec, frame in views.values():
        for car in project_cars(frame, spec, pose, fixed, positions_only=True):
            if car["distance_m"] < 30 and (not car["coarse"] or car["box"][3] >= 9):
                xy = tuple(car["xy"])
                if not any(math.dist(xy, pt) < 2.7 for pt in points):
                    points.append(xy)
    return points


class RouteHints:
    """在入口直道上积累多时刻的车心估计。远处车影只影响规划，不给识别模块投票。"""
    def __init__(self):
        self.groups = []
        self.seen = set()

    def update(self, views, pose, t, fixed=()):
        # 入口处短暂经过的车影不能在几秒后与另一辆经过的车合并为稳定车位。
        self.groups = [g for g in self.groups if t-g["last"] <= 2. or g["last"]-g["first"] >= .9]
        fresh = {}
        for direction, (spec, frame) in views.items():
            key = (direction, zlib.crc32(np.ascontiguousarray(frame[len(frame)//2:])))
            if key not in self.seen:
                fresh[direction] = spec, frame
                self.seen.add(key)
        points = observed(fresh, pose, fixed)
        for xy in points:
            close = [g for g in self.groups if math.dist(g["xy"], xy) < 3.]
            if not close:
                self.groups.append(dict(xy=xy, samples=[xy], first=t, last=t))
                continue
            group = min(close, key=lambda g: math.dist(g["xy"], xy))
            if t-group["last"] < .12:
                continue
            rows = group["samples"]
            rows.append(xy)
            group["last"] = t
            group["xy"] = tuple(round(median(p[k] for p in rows), 3) for k in (0, 1))
        return points

    def stable(self):
        return [g["xy"] for g in self.groups
                if len(g["samples"]) >= 3 and g["last"]-g["first"] >= .4]


class Cruise:
    """车速反馈晚于油门回显。约束连续补油的幅值与斜率，保留原巡航目标。"""
    MAX_PEDAL = .0074
    RISE_PER_S = .010
    RESPONSE_S = .27

    def __init__(self):
        self.pedal = 0.
        self.launch = None
        self.last = 0.
        self.hold_until = -math.inf

    def update(self, v, target, dt, t):
        a = (v-self.last)/dt if dt > .001 else 0.
        self.last = v
        if self.launch is None and v > .19:
            self.launch = t
        if target <= 0:
            self.pedal = 0.
            return 0., 0.
        if self.launch is None:
            self.pedal = .007
            return self.pedal, 0.
        since = t-self.launch
        diff = min(target, .83+1.25*since)-v
        if diff < -.08:
            self.pedal = 0.
            return 0., min(.035, -.018*diff) if diff < -.2 else 0.
        # 之前下发的油门仍会继续起效。加速突增时直接收油，留出动力响应时间。
        if a >= 2.4:
            self.hold_until = t+self.RESPONSE_S
        if t < self.hold_until or (a > 0 and diff <= self.RESPONSE_S*a):
            self.pedal = 0.
            return 0., 0.
        if since < .20:
            self.pedal = .0035
        else:
            # 低速掉速时不因连续多帧没有响应而把油门叠加到 0.013。
            desired = min(1.15 if target >= CORNER else .85, max(-.8, 1.8*diff))
            # 接近目标速度时逐渐放慢给油，保留维持车速所需的持续扭矩。
            rise = min(.0007, self.RISE_PER_S*dt*min(1., max(.5, diff)))
            delta = min(rise, max(-.002, .007*dt*(desired-a)))
            self.pedal = min(self.MAX_PEDAL, max(0., self.pedal+delta))
            if a >= 1.6:
                self.pedal *= .55
        return self.pedal, 0.


def path_clear(points, buildings, radius):
    for b in buildings:
        origin = b["pos_x"], b["pos_y"], b["ori_z"]
        for point in points:
            x, y = local_xy(*point, origin)
            if math.hypot(max(0., abs(x)-b["length"]/2), max(0., abs(y)-b["width"]/2)) < radius:
                return False
    return True


class PatrolDrive:
    def __init__(self, region, buildings, start_msg):
        self.region, self.buildings = region, buildings
        self.start = self.last = start_msg.scene_status.used_time
        self.origin = self.pose = position(start_msg)
        self.hold = Standstill()
        self.throttle = Cruise()
        self.planner = None
        self.points, self.hints, self.retakes = [], [], []
        self.history = RouteHints()
        self.vision, self.traffic = PatrolVision(), Traffic()
        self.checked_route, self.checked_fixed = None, {}
        self.recheck_m = 0.
        self.replan_start = None
        self.replan_last = -math.inf
        self.replan_attempts = 0
        self.detours = []
        self.revisions = []
        self.first_straight = True
        self.shared = False
        self.blocker = None
        self.track = dict(progress_m=0., remaining_m=0., turn=False, cross_m=0., yaw_error_deg=0.)
        self.phase = "规划"
        self.ready = self.reason = None
        self.done = self.failed = False
        self.target = 0.
        self.previous_speed: float = 0.
        self.stamp = self.start
        self.moved = self.rescan = 0.
        self.retry_until = 0.
        self.dense = False
        self.camera_ids = None
        self.stale = 0
        self.last_front = None
        self.front_xy = self.pose[:2]

    def stop(self, reason, failed=True):
        if not self.reason or (failed and not self.failed):
            self.reason, self.failed = reason, failed
            self.target = 0.
            self.phase = "制动"

    def _brake(self, msg):
        car = msg.main_vehicle
        if self.planner and not self.failed:
            self.track = self.planner.track(self.pose, car.speed, 0.)
        if car.gear == GearMode.PARKING and abs(car.speed) <= .1:
            if not self.failed and math.dist(self.pose[:2], self.points[-1]) > .75:
                self.stop("停车位置偏离巡检终点")
            self.done = True
            self.phase = "保护驻车" if self.failed else "巡检驻车"
        if car.gear != GearMode.PARKING and abs(car.speed) > .15:
            self.hold = Standstill()
            brake = .14
            if not self.failed:
                room = max(.05, self.track["remaining_m"] - .12*abs(car.speed) - .09)
                decel = car.speed**2 / (2*room)
                brake = min(.065, max(.012, (decel-.25)/48.))
            return VehicleControl(gear=car.gear, brake=brake)
        return self.hold.update(msg)

    def _plan(self, msg, views, targets):
        car = msg.main_vehicle
        first = self.planner is None
        station = self.track["progress_m"]
        # 首次观测到环行车辆时即改线。两类固定物同时出现也可在遮挡期提前预留空间。
        shared = (self.shared or self.traffic.entry is not None
                  or any(tr["state"] == "moving" for tr in self.vision.tracker.tracks)
                  or len({o["kind"] for o in self.vision.fixed}) >= 2)
        change = shared and not self.shared
        if self.track["turn"]:
            self.first_straight = False
        if not first and (not self.first_straight or (not change and station < self.rescan)):
            return
        # 实采在两次 7 m 刷新之间才露出前方车辆。观察直到开始转弯，保持当前跟踪段连续。
        self.rescan = station + .45
        raw = self.history.update(views, msg.pose_gnss.model_dump(mode="json"), self.last, self.vision.fixed)
        hints = raw if first else self.history.stable()
        for pt, _ in targets:
            if all(math.dist(p, pt) > 3. for p in hints):
                hints.append(pt)
        # 银车经过的位置不能永久占用巡检线。保留有编号的停车车和当前帧近障保护。
        passed = [p["xy"] for tr in self.vision.tracker.tracks if tr["state"] == "moving"
                  for p in tr["points"]]
        if passed:
            hints = [h for h in hints if not any(math.dist(h, p) < 2.2 for p in passed)
                     or any(code and math.dist(h, pt) < 2.2 for pt, code in targets)]
        for obj in self.vision.fixed:
            if all(math.dist(obj["xy"], h) > 1.8 for h in hints):
                hints.append(tuple(obj["xy"]))
        if not first and not change and not hints:
            return
        if not first and not change and len(hints) == len(self.hints) and all(
                any(math.dist(p, q) < .65 for q in self.hints) for p in hints):
            return
        points = plan_route(self.region, self.origin, obstacles=hints, shared=shared)
        if not path_clear(points, self.buildings, .45+.5*math.hypot(car.length, car.width)):
            raise ValueError("路线接近建筑物")
        tracker = RouteTracker(points)
        if tracker.length_m <= station or (not first and any(
                math.dist(tracker.point_at(d), self.planner.point_at(d)) > .2
                for d in (station, station+2., station+4.))):
            return
        tracker.progress_m = station
        self.planner, self.points, self.hints = tracker, points, hints
        self.shared = shared
        self.revisions.append(dict(time_s=self.last, progress_m=round(station, 2),
                                   length_m=round(tracker.length_m, 2), hints=hints, shared=shared))

    def _record_replan(self, action, reason):
        self.traffic.events.append(dict(action=action, time_s=self.last, xy=self.pose[:2],
                                        progress_m=self.planner.progress_m, attempt=self.replan_attempts,
                                        reason=reason))

    def _avoid_fixed(self, car, targets):
        fixed = self.vision.fixed
        retry = self.replan_start is not None
        if retry:
            # 银车横穿时由让行逻辑管理超时，等通道恢复后再用新画面检查绕行空间。
            if self.traffic.waiting:
                self.replan_start = self.replan_last = self.last
                return
            # 等待期间持续更新四路观测和车位快照。冻结的旧画面不能证明通道已清。
            if self.last-self.replan_start >= REPLAN_TIMEOUT_S:
                raise DetourUnavailable("绕行复核超时，未确认安全路线")
            if (abs(car.speed) > .1 or self.last-self.replan_last < REPLAN_GAP_S
                    or self.vision.changed_s <= self.replan_last or self.last-self.vision.changed_s > .25
                    or not fixed):
                return
            self.replan_attempts += 1
        elif not fixed:
            return
        elif self.checked_route is self.points and self.planner.progress_m < self.recheck_m and all(
                o["id"] in self.checked_fixed and math.dist(o["xy"], self.checked_fixed[o["id"]]) < .15
                for o in fixed):
            return
        station = self.planner.progress_m
        parked = [p for p, _ in targets]
        try:
            points = detour(self.points, station, fixed, self.region, self.buildings, car, parked,
                            horizon_m=30., refine=retry)
        except DetourUnavailable as exc:
            if car.gear != GearMode.DRIVE:
                raise
            if not retry:
                self.replan_start = self.last
                self.replan_attempts = 0
            self.replan_last = self.last
            self._record_replan("绕行复核", str(exc))
            if self.replan_attempts >= REPLAN_LIMIT:
                raise DetourUnavailable(f"绕行复核仍未通过，{exc}") from exc
            return
        rerouted = points is not self.points
        if rerouted:
            self.planner = RouteTracker(points, station)
            self.points = points
            # 后段绕行不锁死入口重规划。新路线也必须重新做固定物扫掠检查。
            self.detours.append(dict(time_s=self.last, progress_m=station, fixed=fixed,
                                     length_m=self.planner.length_m))
        if retry:
            self._record_replan("绕行复核通过", "重新规划绕行" if rerouted else "沿原路线继续")
            self.replan_start = None
            self.stamp = self.last
        self.checked_route = self.points
        self.recheck_m = station+3.
        self.checked_fixed = {o["id"]: o["xy"] for o in fixed}

    def _speed(self, msg, views, targets, retake_points=None):
        t, v = self.last, max(0., msg.main_vehicle.speed)
        remaining = self.track["remaining_m"]
        progress = self.track["progress_m"]
        # 制动保护使用当前前视，不能依赖后台 OCR 完成。
        pose = msg.pose_gnss.model_dump(mode="json")
        car = msg.main_vehicle
        # 等待期间仍检查新风险并保持原巡检进度。临时制动不进入终点驻车或提交流程。
        self.traffic.update(t, self.pose, self.planner, car, self.vision)
        if self.traffic.waiting:
            self.stamp = t
            self.dense = True
            self.phase = "银车让行" if v > .1 else "等待银车通过"
            self.target = 0.
            return
        front = observed({0: views[0]}, pose, self.vision.fixed)
        if near_blocked(views[0][1]):
            self.stop("前方近区出现遮挡")
            return
        ahead = v*.25 + v*v/3.0
        # 掉头时只按当前直线外推会把弯外车辆误判为挡路。沿路线预测主车矩形的扫掠范围。
        future = [self.pose]
        for d in (ahead/2, ahead):
            px, py = self.planner.point_at(progress+d)
            tx, ty = self.planner.point_at(progress+d+.3)
            future.append((px, py, -math.degrees(math.atan2(ty-py, tx-px))))
        for obj in self.vision.fixed:
            for pose in future:
                x, y = local_xy(*obj["xy"], pose)
                gap = math.hypot(max(0., x-car.length/2), max(0., abs(y)-car.width/2))
                if x > 0 and gap < RADIUS[obj["kind"]]-.15:
                    self.blocker = dict(xy=obj["xy"], time_s=t, progress_m=progress, source=obj["kind"])
                    self.stop("绕行净空不足")
                    return
        for point in front + [p for p, _ in targets]:
            for pose in future:
                x, y = local_xy(*point, pose)
                if (x > 0 and math.hypot(max(0., x-car.length/2),
                                        max(0., abs(y)-car.width/2)) < VEHICLE_RADIUS):
                    self.blocker = dict(xy=point, time_s=t, progress_m=progress,
                                        source="当前前视" if point in front else "多帧定位")
                    self.stop("前方车辆进入制动范围")
                    return
        if self.replan_start is not None:
            self.stamp, self.target = t, 0.
            self.phase, self.dense = "绕行复核", True
            return
        if remaining <= .15 + .18*v + v*v/3.0:
            self.stop("到达巡检终点", False)
            return
        if progress - self.moved >= .10:
            self.moved, self.stamp = progress, t
        elif t-self.stamp > 6.:
            self.stop("巡检前进停滞")
            return
        # 同一位置只开一次补拍窗口。先预留完成路线和驻车的时间。
        spare = msg.scene_status.time_limit - t - RESERVE_S - remaining/1.95
        self.dense = False
        for point, code in targets:
            x, y = local_xy(*point, self.pose)
            # 车身白字常在主车驶过后才完整展开，弯道和减速窗口外也保留近照。
            if not code and -11 < x < 5 and abs(y) < 10:
                self.dense = True
            if (not code and -1 < x < 5 and abs(y) < 12 and spare > 3.
                    and (retake_points is None or tuple(point) in retake_points)
                    and t >= self.retry_until and not self.track["turn"]
                    and all(math.dist(point, r["xy"]) > 3 for r in self.retakes)):
                self.retry_until = t+2.6
                self.retakes.append(dict(xy=point, time_s=t, progress_m=progress))
                break
        extra = t < self.retry_until
        self.phase = "补拍" if extra else "转弯" if self.track["turn"] else "巡检"
        speed = CORNER if self.track["turn"] else CRUISE
        self.target = min(speed, RETAKE if extra else CRUISE, math.sqrt(2.3*remaining))
        if self.traffic.cautious:
            self.phase, self.dense = "减速观察", True
            self.target = min(self.target, self.traffic.caution_mps)

    def update(self, msg, images, targets=(), halt=False, *, retake_points=None):
        try:
            return self._step(msg, images, targets, halt, retake_points)
        except DetourUnavailable as exc:
            self.stop(str(exc))
            return self._brake(msg)
        except (TypeError, ValueError, ArithmeticError, IndexError, KeyError, cv2.error) as exc:
            self.stop(f"巡检输入或规划异常，{exc}")
            return self._brake(msg)

    def _step(self, msg: SimCarMsg, images, targets, halt, retake_points):
        t, car = msg.scene_status.used_time, msg.main_vehicle
        pose = position(msg)
        dt = t-self.last
        self.stale = self.stale+1 if dt == 0 else 0
        if halt:
            self.stop("停止请求或记录异常")
        if not all(map(math.isfinite, (*pose, t, msg.scene_status.time_limit, car.speed, car.brake))):
            self.stop("巡检位姿、时钟或速度无效")
        elif not 0 <= dt <= .35 or self.stale > 2:
            self.stop("巡检帧间隔异常")
        elif not -.25 <= car.speed <= MAX_SPEED or car.gear == GearMode.REVERSE:
            self.stop("巡检车速或挡位异常")
        elif (math.dist(pose[:2], self.pose[:2]) > .15+(max(abs(car.speed), abs(self.previous_speed))+.5)*dt
              or abs(angle(pose[2]-self.pose[2])) > 4+38*dt):
            self.stop("巡检定位跳变")
        elif msg.scene_status.time_limit-t <= RESERVE_S:
            self.stop("接近场景时限")
        self.pose, self.previous_speed, self.last = pose, car.speed, t
        if self.reason:
            return self._brake(msg)
        views = camera_frames(msg, images)
        ids = tuple(c["id"] for c, _ in views.values())
        if self.camera_ids is not None and self.camera_ids != ids:
            raise ValueError("相机编号或朝向变化")
        self.camera_ids = ids
        front = views[0][1]
        h = len(front)
        checksum = zlib.crc32(np.ascontiguousarray(front[h//2:round(.86*h)]))
        if checksum != self.last_front:
            self.last_front, self.front_xy = checksum, pose[:2]
        elif math.dist(self.front_xy, pose[:2]) >= .85:
            self.stop("有位移但前视地面画面未更新")
            return self._brake(msg)
        self.vision.update(t, views, msg.pose_gnss.model_dump(mode="json"))
        self._plan(msg, views, targets)
        self._avoid_fixed(car, targets)
        self.track = self.planner.track(pose, car.speed, dt)
        if (abs(self.track["cross_m"]) > .9 or abs(self.track["yaw_error_deg"]) > 37
                or not all(math.isfinite(v) for v in self.track.values())):
            self.stop("偏离巡检路线")
        else:
            self._speed(msg, views, targets, retake_points)
        if self.reason:
            return self._brake(msg)
        if car.gear != GearMode.DRIVE:
            if self.ready is not None or t-self.start > 2.5:
                self.stop("D 挡未确认或意外脱挡")
                return self._brake(msg)
            self.phase = "确认D挡"
            return VehicleControl(gear=GearMode.DRIVE, brake=HOLD_BRAKE)
        if self.ready is None:
            self.ready = t
        if self.traffic.waiting or self.replan_start is not None:
            self.throttle = Cruise()
            brake = .10 if car.speed > .1 else HOLD_BRAKE
            return VehicleControl(gear=GearMode.DRIVE, brake=brake, steering=self.track["steering"])
        if t-self.ready < .16 or car.brake > .1 or (self.throttle.launch is None and car.brake > .005):
            self.phase = "松刹"
            return VehicleControl(gear=GearMode.DRIVE)
        pedal, brake = self.throttle.update(car.speed, self.target, dt, t)
        return VehicleControl(gear=GearMode.DRIVE, throttle=pedal, brake=brake,
                              steering=self.track["steering"])

    def telemetry(self):
        return dict(phase=self.phase, dense=self.dense or self.phase == "补拍",
                    progress_m=self.track["progress_m"], remaining_m=self.track["remaining_m"],
                    cross_m=self.track["cross_m"], target_mps=self.target, reason=self.reason,
                    failed=self.failed, completed=self.done and not self.failed,
                    yield_id=self.traffic.watch, fixed_count=len(self.vision.fixed), detours=len(self.detours))
