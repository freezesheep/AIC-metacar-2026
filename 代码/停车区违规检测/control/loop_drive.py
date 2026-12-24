"""训练端巡检。沿用实采的纵向控制、驻车回显和记录格式。"""
from __future__ import annotations

import math

import numpy as np
import shapely
from metacar import GearMode, VehicleControl

import config
from navigation import settings as nav
from navigation.finish_guard import FinishGuard
from navigation.site import Size, region_shape
from perception.camera import Camera
from perception.surface import inspection_ground
from platform_api import Standstill
from survey_drive import ARRIVAL, SurveyDrive, cameras, ground_score


CRUISE_MPS = 2.0
BEND_MPS = 1.75
TIMEOUT_STOP = "临近巡检时限"
RESTART_THROTTLE = .007  # 让行后低速补油上限，避免延迟期间再次累加油门
RESTART_SPEED_MPS = 1.1


class LoopDrive(SurveyDrive):
    """路线是主车中心的 [x, y, 数学航向弧度]。站距只沿当前路线局部前进。"""

    def __init__(self, msg, route, regions=()):
        p, car, status = msg.pose_gnss, msg.main_vehicle, msg.scene_status
        self.start, self.scene = status.used_time, status.sub_scene_name
        if not 0 <= self.start <= 2 or not abs(car.speed) <= 0.25:
            raise ValueError("绕场需要从静止开场启动")
        self.origin, self.heading = (p.pos_x, p.pos_y), p.ori_z
        points = np.asarray(route, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 2
                or not np.isfinite(points).all() or not math.isfinite(self.heading)
                or not math.dist(points[0, :2], self.origin) <= 0.5):
            raise ValueError("巡检路径或起点位姿无效")
        ds = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
        if np.any(ds > 0.5) or ds.sum() < 1:
            raise ValueError("巡检路径过短或采样点不连续")
        self.points = points
        self.arc = np.r_[0., np.cumsum(ds)]
        self.limit = float(self.arc[-1])
        self.bends = np.abs(np.diff(np.unwrap(points[:, 2]))) > 0.03 * ds
        self.size = Size.of(car.model_dump())
        self.forbidden = shapely.union_all([region_shape(r) for r in regions])
        self.cams = cameras(msg)
        self.last_xy = self.origin
        self.last_progress = (self.start, 0.)
        self.steer = 0.
        self.speed = CRUISE_MPS
        self.stage = "开场检查"
        self.station = self.cross = self.yaw_error = 0.
        self.peak_speed = self.peak_station = self.peak_cross = self.peak_accel = 0.
        self.ref = self.pedal = 0.
        self.previous = self.first_move = self.started = self.reason = self.ground = self.accel = None
        self.stale = 0
        self.parked = False
        self.settle = Standstill()
        self.feedback = None
        self.finish_guard = FinishGuard()
        self.finishing = False
        self.park_clear_since = None
        self.road_clear_since = None
        self.recheck_road = False
        self.restarting = False
        self.sample_spacing = config.SURVEY_SPACING_M

    def result(self):
        result = super().result()
        result["completed"] = (self.parked and self.reason == ARRIVAL
                               and abs(self.station-self.limit) <= nav.STOP_TOLERANCE_M)
        if self.feedback is not None:
            result["adjustments"] = len(self.feedback.changes)
        return result

    def enable_feedback(self, feedback, msg):
        self.feedback = feedback
        feedback.attach(self, msg)

    def telemetry(self):
        row = super().telemetry()
        if self.feedback is not None:
            row.update(view_mode=self.feedback.phase, sample_spacing_m=self.sample_spacing,
                       route_adjustments=len(self.feedback.changes))
        return row

    def settings(self):
        feedback = self.feedback
        return dict(kind=feedback.plan.get("kind", "custom") if feedback else "perimeter", distance_m=self.limit,
                    speed_mps=nav.CLEAR_MPS if feedback else CRUISE_MPS,
                    adaptive=feedback is not None, long_route=bool(feedback and feedback.long_route),
                    clear_mps=nav.CLEAR_MPS, read_mps=feedback.read_mps if feedback else nav.READ_MPS,
                    near_mps=feedback.near_mps if feedback else nav.NEAR_MPS,
                    bend_mps=feedback.bend_mps if feedback else BEND_MPS,
                    shift_mps=feedback.shift_mps if feedback else nav.SHIFT_MPS,
                    retake_mps=feedback.retake_mps if feedback else None,
                    retake_budget_s=feedback.retake_budget_s if feedback else 0.,
                    focus_spacing_m=nav.FOCUS_SPACING_M,
                    spacing_m=config.SURVEY_SPACING_M, heading_deg=self.heading,
                    start_xy=list(self.origin), finish_xy=self.points[-1, :2].tolist(), cameras=self.cams)

    def _track(self, x, y, yaw, remaining=math.inf, obstacle=None, road_blocked=False):
        # 根据局部最近点插值站距。首尾重合时，绝不能将初次接入误作完赛。
        lo, hi = np.searchsorted(self.arc, [self.station-0.7, self.station+3.0])
        lo = min(lo, len(self.arc)-1)
        delta = self.points[lo:hi, :2] - (x, y)
        i = lo + int(np.argmin((delta * delta).sum(axis=1)))
        px, py, heading = self.points[i]
        dx, dy = x-px, y-py
        c, s = math.cos(heading), math.sin(heading)
        self.station = max(self.station, float(self.arc[i]+dx*c+dy*s))
        self.cross = float(dy*c-dx*s)
        self.yaw_error = math.degrees(math.remainder(heading-yaw, math.tau))
        self.speed = BEND_MPS if self.bends[lo:hi].any() else CRUISE_MPS
        if self.feedback is not None and self.reason is None:
            self.speed = (self.feedback.bend_mps if self.finishing else
                          self.feedback.speed(self.station, remaining, obstacle=obstacle))
            if (not self.finishing and not road_blocked and self.finish_guard.review(
                    self.feedback, self.station, remaining + config.RESERVE_S)):
                self.speed = min(self.speed, self.feedback.bend_mps)
            self.speed = self.feedback.traffic.protect(self.feedback, self.station, remaining,
                                                       self.speed, road_blocked=road_blocked)
            if self.finishing and self.feedback.traffic.avoidance.relocated:
                # 尚未发 P 挡且已验证有安全新终点，才允许撤销到站或提前停车制动。
                self.finishing = False
                self.settle = Standstill()
                self.last_progress = (self.feedback.traffic.t, self.station)
                if self.feedback.traffic.speed < .22:
                    self._restart(self.feedback.traffic.t)
            self.sample_spacing = nav.FOCUS_SPACING_M if self.feedback.dense else config.SURVEY_SPACING_M

        # 沿用文本导航的后移跟踪点和纯跟踪转向。MetaCar 正转向为右，数学角正向为左。
        offset = nav.PURSUIT_OFFSET_M
        aim = self.station + nav.MAX_LOOKAHEAD_M - offset
        j = min(int(np.searchsorted(self.arc, aim)), len(self.arc)-1)
        tx, ty, h = self.points[j]
        extra = aim - self.arc[j]
        c, s = math.cos(yaw), math.sin(yaw)
        dx = tx + extra*math.cos(h) - x + offset*c
        dy = ty + extra*math.sin(h) - y + offset*s
        curvature = 2 * (dy*c-dx*s) / max(1., dx*dx+dy*dy)
        wheel = math.atan(nav.WHEELBASE_M * curvature)
        self.steer = max(-0.85, min(0.85, -wheel / nav.MAX_WHEEL_ANGLE_RAD))

    def _check(self, msg, images):
        """每帧先更新定位和车速反馈，再决定给油或不可逆制动。"""
        status, p, car = msg.scene_status, msg.pose_gnss, msg.main_vehicle
        t, v, xy = status.used_time, car.speed, (p.pos_x, p.pos_y)
        self.ground = self.accel = None
        if status.sub_scene_name != self.scene:
            return "场景切换"
        if not all(math.isfinite(a) for a in (t, *xy, p.ori_z, v, car.brake, status.time_limit)):
            return "时间、位置或车况无效"
        if self.previous:
            last, prev_speed, _, _ = self.previous
            dt = t-last
            self.stale = self.stale+1 if dt == 0 else 0
            if dt < 0 or dt > 0.4 or self.stale > 2:
                return "时间回退或帧间隔异常"
            if math.dist(xy, self.last_xy) > 0.15 + (max(abs(v), abs(prev_speed))+0.5)*dt:
                return "定位跳变"
            if dt > 0:
                self.accel = (v-prev_speed)/dt
                self.peak_accel = max(self.peak_accel, abs(self.accel))
                if prev_speed-v > 0.6 and self.accel < -6 and car.brake < 0.01:
                    return "车速异常骤降"
        self.last_xy = xy
        yaw = -math.radians(p.ori_z)
        self.peak_speed = max(self.peak_speed, abs(v))
        # 已发出的 P 挡和故障停车不能撤销。提前结束只发出选点请求，不能跳过当帧观测。
        if self.reason == TIMEOUT_STOP and self.feedback and not self.settle.requested:
            self.finishing = True
            self.reason = None
        if self.reason and self.reason != ARRIVAL:
            return self.reason
        if t >= status.time_limit-config.RESERVE_S:
            if not self.feedback:
                return TIMEOUT_STOP
            if not self.reason and not self.finishing:
                self.feedback.traffic.avoidance.stop_requested = True
        if v < -0.25 or v > 3.0:
            return "后溜或速度超限"
        if car.gear == GearMode.REVERSE or (
                self.started is not None and not self.reason and car.gear != GearMode.DRIVE):
            return "非预期挡位"
        if not self.forbidden.is_empty:
            body = shapely.Polygon(self.size.corners([(*xy, yaw)])[0])
            if self.forbidden.distance(body) <= nav.BODY_MARGIN_M:
                return "车身接近已知区域"
        if cameras(msg) != self.cams:
            return "相机配置变化"
        frames = {im.id: im.frame for im in images}
        for cam in msg.sensor.ego_rgb_cams:
            if cam.id not in self.cams.values():
                continue
            frame = frames.get(cam.id)
            if (not isinstance(frame, np.ndarray) or not frame.size or frame.dtype != np.uint8
                    or frame.shape != (cam.image_height, cam.image_width, 3)):
                return "相机缺帧或尺寸无效"
            if not 3 < frame[::20, ::20].mean() < 252:
                return "相机黑屏或过曝"
        front = frames[self.cams["front"]]
        self.ground = ground_score(front)
        if self.feedback and self.ground < config.SURVEY_GROUND_MIN:
            cam = next(c for c in msg.sensor.ego_rgb_cams if c.id == self.cams["front"])
            camera = Camera(cam.model_dump(), p.model_dump(), front.shape)
            self.ground = inspection_ground(front, camera, self.feedback.zones)
        road_blocked = self.ground < config.SURVEY_GROUND_MIN
        # 正常终点减速期间继续观察。已请求 P、手动 STOP 或硬故障都不能撤销。
        if (self.feedback and self.reason == ARRIVAL and not self.settle.requested
                and car.gear == GearMode.DRIVE):
            self.finishing = True
            self.reason = None
        obstacle = None
        if self.feedback is not None and not self.reason:
            obstacle = self.feedback.positions.motion.obstacle(t)
            self.feedback.traffic.observe(msg, frames, obstacle, self.feedback.stationary)
        if road_blocked:
            # 部分遮挡也从第一帧开始刹车，但一次临界低分不能终止巡检并锁死 P 挡。
            if not self.feedback or (self.ground < nav.GROUND_HARD_MIN and not any(
                    math.dist(xy, (h.x, h.y)) <= 8.+h.radius for h in self.feedback.traffic.items)):
                return "前方近处路面异常"
            self.recheck_road = True
            self.road_clear_since = None
        elif self.recheck_road:
            if self.road_clear_since is None:
                self.road_clear_since = t
            # 即使后车逼近，也至少等到下一轮相机复核，不能在未知障碍前强行起步。
            self.recheck_road = road_blocked = t-self.road_clear_since < nav.HAZARD_INTERVAL_S
        self._track(*xy, yaw, status.time_limit - t - config.RESERVE_S, obstacle, road_blocked)
        self.peak_station = self.station
        self.peak_cross = max(self.peak_cross, abs(self.cross))
        if abs(self.cross) > nav.MAX_CROSS_TRACK_M or abs(self.yaw_error) > nav.MAX_FOLLOW_ANGLE_DEG:
            return "横偏或航向超限"
        u = max(0., v)
        stop_m = 0.11 + 0.17*u + u*u/(2*config.SURVEY_STOP_DECEL)
        if self.reason:
            return self.reason
        if self.feedback:
            guard = self.feedback.traffic.avoidance
            if not guard.park_here or abs(v) > config.QUIET_SPEED_MPS:
                self.park_clear_since = None
                if self.settle.anchor is not None:
                    self.settle = Standstill()
            elif guard.stop_requested:
                self.last_progress = (t, self.station)
                return TIMEOUT_STOP
        if self.feedback and self.feedback.traffic.holding:
            self.last_progress = (t, self.station)
            return None
        if self.station >= self.last_progress[1]+0.08:
            self.last_progress = (t, self.station)
        if t-self.last_progress[0] > 6:
            return "巡检前进停滞"
        if self.finishing or self.limit-self.station <= stop_m:
            return ARRIVAL
        return None

    def halt(self, reason):
        # 提前结束制动还在观察阶段时，外部 STOP 和硬故障始终有权接管。
        if self.reason == TIMEOUT_STOP and self.feedback and reason != TIMEOUT_STOP and not self.parked:
            self.reason = None
        super().halt(reason)

    def stopped_command(self, msg):
        """自适应巡检在挂 P 前给新入画的来车留出多帧估速机会。"""
        if (self.feedback and self.reason in (ARRIVAL, TIMEOUT_STOP) and not self.settle.requested
                and msg.main_vehicle.gear == GearMode.DRIVE
                and abs(msg.main_vehicle.speed) <= config.QUIET_SPEED_MPS):
            t = msg.scene_status.used_time
            traffic = self.feedback.traffic
            # 新入画的银车尚未建立速度时，给它单独的观测窗口，防止刚好在挂挡帧漏判。
            new_car = any(h.kind == "vehicle" and not h.moving and
                          t-traffic.visible_since.get(h.track_id, t) < nav.PARK_OBSERVE_S
                          for h in traffic.items)
            if not traffic.avoidance.park_here or new_car:
                self.park_clear_since = None
                self.settle = Standstill()
            elif self.park_clear_since is None:
                self.park_clear_since = t
            if self.park_clear_since is None or t-self.park_clear_since < nav.PARK_OBSERVE_S:
                self.stage = "驻车前复核"
                self.last_progress = (t, self.station)
                return VehicleControl(gear=GearMode.DRIVE, brake=config.HOLD_BRAKE)
        return super().stopped_command(msg)

    def _restart(self, t):
        self.started = t
        self.launch_station = self.station
        self.first_move = None
        self.restarting = True

    def _limit_restart(self, command, t, v, traffic):
        # 主动驶离和迎面绕行依赖规划时的加速能力，不能再加一道起步限速。
        if v >= RESTART_SPEED_MPS or traffic.avoidance.active is not None or self.station < traffic.passing_until:
            self.restarting = False
            return
        if self.first_move is None:
            # 松刹、制动和过加速度断油均由上层决定。只收窄油门，保留久停后的脱困能力。
            ceiling = .0035 + .006*max(0., t-self.started-.3)
        else:
            # 在第二次补油时，负加速度往往仍是上一次收油的延迟回显。
            # 低速持续过久才逐步放开限制；指令和积分量同步限幅，避免切回时跳变。
            ceiling = RESTART_THROTTLE + .001*max(0., t-self.first_move-2.)
        self.pedal = command.throttle = min(command.throttle, ceiling)

    def update(self, msg, images):
        # 父类按本轮的剩余弧长和动态限速调节踏板，并处理松刹、制动和 P 挡回显。
        traffic = self.feedback.traffic if self.feedback else None
        waiting = traffic and traffic.holding
        command = super().update(msg, images)
        if traffic and self.reason is None and command.gear == GearMode.DRIVE:
            v = max(0., msg.main_vehicle.speed)
            if traffic.holding or (traffic.gap < math.inf and self.speed < v-.05):
                self.stage = "停车让行" if traffic.holding else "避障减速"
                self.pedal = command.throttle = 0.
                # 在可用距离内逐帧调节制动。停车保持 D 挡，不能进入终点驻车流程。
                free = max(.12, traffic.gap-.20*v-.35)
                decel = min(3.6, max(.6, v*v/(2*free)))
                if traffic.holding:
                    self.ref = 0.
                    decel = max(1.45, decel)
                command.brake = (config.HOLD_BRAKE if v < .10 else
                                 max(command.brake, (decel-.18)/48.))
            elif waiting:
                # 停稳后清空上一次起步的计时和油门积分，先给松刹回显留时间。
                if v < .22:
                    self._restart(msg.scene_status.used_time)
                self.stage = "恢复巡检"
                self.ref = self.pedal = command.throttle = command.brake = 0.
            elif self.restarting:
                self._limit_restart(command, msg.scene_status.used_time, v, traffic)
        if self.stage == "低速直行":
            self.stage = "绕场巡检"
        if (self.reason in (None, ARRIVAL) and self.started is not None
                and command.gear == GearMode.DRIVE):
            command.steering = self.steer
        return command
