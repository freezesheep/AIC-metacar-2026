"""实时巡检。SDK 线程只发布图像、跟踪已完成的轨迹，从不等待后台计算。"""
from dataclasses import dataclass
import math
from threading import Condition, Thread
from time import perf_counter

from planning.field import Frame, crossing_paths, pending_approach
from . import Patrol, with_control
from .control import Controller, DRIVE, PARKING
from .near_guard import with_front_surface


@dataclass(frozen=True)
class Timing:
    soft_s: float = .30           # 超过此值撤销常规驱动和停车许可
    hard_s: float = .50           # 主动制动，不再跟踪旧轨迹
    actuator_s: float = .15       # 规划刹停余量，不能用历史串行回显总延迟替代
    camera_s: float = .65
    restart_mps: float = .85     # 仅用于软超时、四向复核通过后的低速恢复

    def __post_init__(self):
        if not (0 < self.soft_s < self.hard_s <= self.camera_s < math.inf
                and 0 <= self.actuator_s < math.inf and 0 < self.restart_mps <= 1.):
            raise ValueError("时效参数无效")

    def brake_delay(self, speed):
        # 可能进入低速恢复的源帧，先按硬时限留足额外制动距离。
        return self.actuator_s + (self.hard_s if abs(speed) <= self.restart_mps else self.soft_s)


@dataclass(frozen=True)
class Source:
    seq: int
    epoch: int
    received: float
    sample: dict

    @property
    def t(self):
        return self.sample["scene_status"]["used_time"]


@dataclass(frozen=True)
class Solution:
    src: Source
    result: dict
    camera_times: dict
    unassigned_xy: tuple = ()


def _unassigned(prepared, obs):
    if prepared["route"].get("reason") != "identified" or not prepared["plan"].get("park_allowed"):
        return ()
    from violations.completion import unassigned_stationary
    return tuple(map(tuple, unassigned_stationary(obs["tracks"], prepared["inspection"]["cars"])))


def _error(pose, path, age):
    """轨迹位姿是世界坐标、逆时针弧度。允许航向角跨越正负 pi。"""
    for p, q in zip(path, path[1:]):
        if p["t_s"] <= age <= q["t_s"]:
            r = (age-p["t_s"]) / (q["t_s"]-p["t_s"])
            x, y = (a+r*(b-a) for a, b in zip(p["xy_m"], q["xy_m"]))
            yaw = p["yaw_rad"] + r*math.remainder(q["yaw_rad"]-p["yaw_rad"], math.tau)
            return (math.hypot(x-pose["pos_x"], y-pose["pos_y"]),
                    abs(math.remainder(yaw+math.radians(pose["ori_z"]), math.tau)))
    return math.inf, math.inf


def _intrusion(sample, observation, age, parking):
    """新感知比计划更快时，复核眼前制动区及驻车来车。完整避让交给规划线程。"""
    if parking and pending_approach(Frame(sample), observation["tracks"], age):
        return True
    pose, car = sample["pose_gnss"], sample["main_vehicle"]
    a = math.radians(pose["ori_z"])
    c, s = math.cos(a), math.sin(a)
    speed = max(0., car["speed"])
    half_l, half_w = car["length"]*.5, car["width"]*.5
    for obj in observation["tracks"]:
        if obj.get("missed_s", 0.) > .25:
            continue
        moving = obj.get("motion") == "moving"
        vx, vy = obj.get("vxy_mps", (0., 0.)) if moving else (0., 0.)
        dx, dy = obj["xy_m"][0]-pose["pos_x"], obj["xy_m"][1]-pose["pos_y"]
        vehicle = obj["label"] == "vehicle"
        # 仅用确定的碰撞核心触发快速制动，避免把相邻车道的缓冲区当作实体。
        radius = .90 if vehicle else min(.6, obj.get("occupancy_radius_m", .20))
        for t in ((0., .5, 1., 1.5, 2.) if parking else (0., .25, .5, .75)):
            x, y = dx+vx*(age+t), dy+vy*(age+t)
            front, side = c*x-s*y, s*x+c*y
            if parking:
                if moving and abs(front) < half_l+2.6 and abs(side) < half_w+1.6:
                    return True
            elif 0 < front < half_l+radius+speed*t and abs(side) < half_w+radius:
                return True
    return False


class RealtimePatrol:
    """三个独立节拍。两个单槽交接只覆盖待办帧，不抢占正在计算的帧。"""
    def __init__(self, regions, device, *, vision, mission_factory=None, timing=Timing(),
                 planner=None, clock=perf_counter, recorder=None):
        self.vision, self.device, self.clock, self.timing = vision, device, clock, timing
        self.recorder = recorder
        self.planner = planner or Patrol(regions, device, mission_factory=mission_factory, timing=timing)
        self.follower = Follower(timing, clock)
        self.cv = Condition()
        self.epoch = self.seq = 0
        self.drops = [0, 0]
        self.pending = [None, None]
        self.latest = self.solution = self.fault = None
        self.stopping = False
        self.previous = None
        self.workers = [Thread(target=self._worker, args=(i,), name="patrol-"+stage, daemon=True)
                        for i, stage in enumerate(("vision", "planning"))]
        for worker in self.workers:
            worker.start()

    def invalidate(self):
        """缺帧/时间异常后清除所有行驶和驻车许可。旧计算即使迟到也不能重新授权。"""
        self.follower = Follower(self.timing, self.clock)
        self.previous = None
        with self.cv:
            self.epoch += 1
            self.pending = [None, None]
            self.latest = self.solution = None

    def _publish(self, index, item):
        if self.pending[index] is not None:
            self.drops[index] += 1
        self.pending[index] = item
        self.cv.notify_all()

    def _worker(self, index):
        seen, epoch = {}, None
        try:
            while True:
                with self.cv:
                    self.cv.wait_for(lambda: self.stopping or self.pending[index] is not None)
                    if self.stopping:
                        return
                    item, self.pending[index] = self.pending[index], None
                src, frames = item[:2]
                if epoch != src.epoch:
                    seen, epoch = {}, src.epoch
                    if index == 1:
                        self.planner.local.clear_since = None
                        self.planner.local.fresh.clear()
                if index == 0:
                    try:
                        obs = with_front_surface(self.vision, self.vision.process(src.sample, frames))
                    except Exception as exc:
                        if self.recorder is not None:
                            self.recorder.offer(src, frames, dict(fresh_cameras=list(frames),
                                                warnings=["perception_error"], error=repr(exc)[:256]))
                        raise
                    seen.update({str(k): src.t for k in obs["fresh_cameras"]})
                    obs = dict(obs, camera_time_s=seen.copy())
                    # Fusion 在下一帧原地清零 BEV，规划必须拥有本帧副本。
                    grid = self.vision.fusion.grid.copy()
                    finished = self.clock()
                    with self.cv:
                        if not self.stopping and src.epoch == self.epoch:
                            self.latest = src, obs
                            self._publish(1, (src, frames, obs, grid, finished))
                    # 先发布给规划，随后才交给后台存档。以源帧号关联，不能使用执行端时间。
                    if self.recorder is not None:
                        self.recorder.offer(src, frames, obs)
                else:
                    obs, grid, finished = item[2:]
                    start = self.clock()
                    result = self.planner.prepare(src.sample, obs, grid, frames=frames)
                    unassigned = _unassigned(result, obs)
                    end = self.clock()
                    result = dict(result, track_count=len(obs["tracks"]), fresh_count=len(obs["fresh_cameras"]),
                                  vision=obs.get("timing", {}), source_t=src.t, plan_seq=src.seq,
                                  vision_ready_ms=round((finished-src.received)*1000, 2),
                                  plan_wait_ms=round((start-finished)*1000, 2),
                                  pipeline_ms=round((end-src.received)*1000, 2))
                    with self.cv:
                        if not self.stopping and src.epoch == self.epoch:
                            self.solution = Solution(src, result, obs["camera_time_s"], unassigned)
        except Exception as exc:
            with self.cv:
                self.fault = RuntimeError(f"{self.workers[index].name} 异常 {exc!r}")
                self.stopping = True
                self.cv.notify_all()

    def step(self, sample, frames):
        now = self.clock()
        self.seq += 1
        src = Source(self.seq, self.epoch, now, sample)
        if self.previous is not None:
            dt = src.t-self.previous.t
            a, b = self.previous.sample["pose_gnss"], sample["pose_gnss"]
            if (dt <= 0 or dt > .65 or math.hypot(a["pos_x"]-b["pos_x"], a["pos_y"]-b["pos_y"]) > 1+10*dt
                    or abs(math.radians(math.remainder(a["ori_z"]-b["ori_z"], 360))) > .35+2*dt):
                self.invalidate()
                src = Source(self.seq, self.epoch, now, sample)
        self.previous = src
        # 当前 MetaCar 每帧独立解码。主线程只传递引用，规划线程的栅格另行复制。
        with self.cv:
            if self.fault:
                raise self.fault
            if self.stopping:
                raise RuntimeError("实时巡检已关闭")
            self._publish(0, (src, frames))
            solution, latest = self.solution, self.latest
            metrics = dict(device=self.device, frame_seq=src.seq, vision_drops=self.drops[0],
                           planning_drops=self.drops[1], vision_seq=latest[0].seq if latest else None)
        result = self.follower.follow(src, solution, latest, metrics)
        if note := getattr(self.recorder, "note_load", None):
            lag = max(metrics.get("plan_age_s", 0.), metrics.get("plan_wall_s", 0.))
            note(lag / self.timing.soft_s, metrics.get("guard"))
        return dict(result, **metrics, control_ms=round((self.clock()-now)*1000, 3))

    def stop(self):
        with self.cv:
            self.stopping = True
            self.pending = [None, None]
            self.cv.notify_all()
        for worker in self.workers:
            worker.join()

    def snapshot(self):
        self.stop()
        return self.planner.mission.snapshot() if self.planner.mission is not None else None

    def close(self):
        self.stop()
        self.planner.close()


class Follower:
    """仅由控制线程持有。模拟时可注入同一时钟和延迟后的规划快照。"""
    def __init__(self, timing, clock):
        self.timing, self.clock = timing, clock
        self.control = Controller()
        self.review_after = 0

    def _restart_check(self, current, solution, latest, now, metrics):
        """软超时只允许在已验证的巡检轨迹上低速恢复，缺少任一证据就继续收油。"""
        src, prepared = solution.src, solution.result
        plan, limit = prepared["plan"], self.timing.restart_mps
        car = current.sample["main_vehicle"]
        for vehicle in (src.sample["main_vehicle"], car):
            if vehicle["gear"] != DRIVE or not -.02 <= vehicle["speed"] <= limit:
                return "speed_or_gear"
        debug = plan.get("debug", {})
        # nominal_conflict 只评价零号直行候选，弯道应复核最终选中轨迹。
        if (plan["status"] != "drive" or prepared["route"].get("complete", True)
                or not debug.get("following_route") or plan.get("hazards") != []
                or any(debug.get(k, True) for k in ("reduced_margin", "stop_exposed", "must_leave",
                                                    "uncertain_at_rest", "turn_conflict", "soft_overlap"))
                or plan.get("brake_delay_s", 0.) < self.timing.brake_delay(0.)
                or metrics.get("pose_error_m", math.inf) > .30
                or metrics.get("yaw_error_rad", math.inf) > .10
                or not debug.get("static_clearance_m", 0.) >= .80):
            return "trajectory"
        if not latest:
            return "no_update"
        stamp, obs = latest
        if (stamp.epoch != current.epoch or stamp.seq <= src.seq or stamp.t <= src.t
                or not 0 <= current.t-stamp.t <= self.timing.soft_s
                or not 0 <= now-stamp.received <= self.timing.soft_s):
            return "old_observation"
        seen = obs.get("camera_time_s", {})
        if (obs.get("warnings") or "tracks" not in obs
                or any(not 0 <= current.t-seen.get(k, -math.inf) <= self.timing.hard_s for k in "0123")
                or current.t-seen["0"] > self.timing.soft_s+.05
                or seen["0"] <= solution.camera_times["0"]):
            return "camera"

        # 用当前车身坐标复查刹停前的扫掠区域。横向按最大转角扩张，避免把
        # 车长和纵向刹停距离都算到侧方，误挡已经驶过的相邻停车位。
        pose = current.sample["pose_gnss"]
        yaw = math.radians(pose["ori_z"])
        c, s = math.cos(yaw), math.sin(yaw)
        half_l, half_w = car["length"]*.5, car["width"]*.5
        travel = limit*self.timing.brake_delay(0.) + limit**2/(2*1.9)
        side = (half_l+1.45+travel*.5)*travel/5.5
        for obj in obs["tracks"]:
            if obj.get("motion") == "moving":
                return "moving"
            extra = obj.get("occupancy_radius_m", .22 if obj["label"] == "cone" else .85)
            if obj["label"] == "vehicle":
                extra = max(extra, .5*math.hypot(obj.get("length_m", 4.82), obj.get("width_m", 2.18)))
                if obj.get("motion") != "stationary" or obj.get("missed_s", 0.) > .25:
                    extra += 4.
            x, y = obj["xy_m"][0]-pose["pos_x"], obj["xy_m"][1]-pose["pos_y"]
            dx = max(0., abs(c*x-s*y)-half_l-travel)
            dy = max(0., abs(s*x+c*y)-half_w-side)
            if not math.hypot(dx, dy) > .45 + extra + max(.15, obj.get("sigma_m", .45)):
                return "near_object"
        return "clear"

    def follow(self, current, solution, latest, metrics):
        sample = current.sample
        blocked = dict(status="blocked", park_allowed=False, path=[])
        prepared = solution.result if solution else dict(plan=blocked, route={})

        def stop(reason):
            control = self.control.update(sample, blocked)
            metrics["guard"] = reason
            out = with_control(prepared, control, send_allowed=False)
            return dict(out, phase=reason, plan=dict(prepared["plan"], park_allowed=False))

        # 不用较早规划中的空白视野推翻近距离车辆记忆。失联期间也持续核对 GNSS。
        guard = self.control.near_guard
        held = bool(guard.reason)
        now = self.clock()
        if (latest and latest[0].epoch == current.epoch
                and 0 <= now-latest[0].received <= self.timing.hard_s):
            stamp, obs = latest
            guard.update(sample, obs, source=stamp.sample)
            if held or guard.reason:
                self.review_after = max(self.review_after, stamp.seq)
        else:
            guard.update(sample)
        if guard.reason:
            metrics.update(guard.diagnostics())
        if not solution:
            return stop("waiting_plan")
        plan, src = prepared["plan"], solution.src
        age = current.t-src.t
        wall = now-src.received
        metrics.update(plan_age_s=round(age, 4), plan_wall_s=round(wall, 4))
        if age < 0 or wall < 0 or max(age, wall) > self.timing.hard_s:
            return stop("stale_plan")
        front_age = current.t-solution.camera_times.get("0", -math.inf)
        metrics["front_age_s"] = round(front_age, 4)
        if front_age > self.timing.camera_s:
            return stop("stale_camera")
        if guard.reason:
            return stop("near_guard")
        if plan["path"]:
            xy, yaw = _error(sample["pose_gnss"], plan["path"], age)
            metrics.update(pose_error_m=round(xy, 3), yaw_error_rad=round(yaw, 4))
            if not (xy <= .45 and yaw <= .15):
                return stop("off_path")
        park = bool(plan["park_allowed"])
        if latest and latest[0].seq > src.seq:
            stamp, obs = latest
            if obs.get("warnings"):
                self.review_after = stamp.seq
                return stop("sensor_warning")
            if _intrusion(sample, obs, current.t-stamp.t, park):
                self.review_after = stamp.seq
                return stop("new_hazard")
            # 只否决旧规划尚未见过的静止车。已由任务层复核的场外车辆
            # 即使换了跟踪编号，也不反复重置驻车计时。
            if any(all(math.dist(p, q) > 2.25 for q in solution.unassigned_xy)
                   for p in _unassigned(prepared, obs)):
                self.review_after = stamp.seq
                return stop("report_recheck")
            # 视觉线程比完整搜索先发现横穿趋势时，撤销旧的加速轨迹。
            # 已在来车通道内时保留经规划验证的脱离动作。
            uncertain = [o for o in obs["tracks"] if o.get("tentative_vxy_mps")]
            if (uncertain and not park and plan["status"] in ("drive", "avoid")
                    and not plan.get("debug", {}).get("stop_exposed", True)
                    and sample["main_vehicle"]["speed"] > 1.
                    and crossing_paths(Frame(sample), uncertain).lines):
                self.review_after = stamp.seq
                return stop("crossing_alert")
        if src.seq < self.review_after:
            return stop("await_replan")
        soft = max(age, wall) > self.timing.soft_s
        if soft and sample["main_vehicle"]["gear"] == PARKING:
            return stop("park_recheck")
        if park and (soft or any(current.t-solution.camera_times.get(k, -math.inf) > self.timing.camera_s
                                 for k in "0123")):
            return stop("park_recheck")
        if soft:
            check = self._restart_check(current, solution, latest, now, metrics)
            metrics["restart_check"] = check
            if check == "clear":
                metrics["guard"] = "slow_restart"
                limited = dict(plan, speed_limit_mps=min(self.timing.restart_mps, plan["speed_limit_mps"]))
                control = self.control.update(sample, limited, age_s=age)
                return with_control(prepared, control, send_allowed=False)
        control = self.control.update(sample, plan, age_s=age)
        if soft:
            metrics["guard"] = "aging_plan"
            if control["command"]["throttle"]:
                control = dict(control, phase="coast", command=dict(control["command"], throttle=0.))
        # 当前及计划源均须收到 P 回显。刚切 P 时，先等一轮包含停车后环境的复核。
        car = src.sample["main_vehicle"]
        send = park and car["gear"] == PARKING and abs(car["speed"]) <= .05
        return with_control(prepared, control, send_allowed=send)
