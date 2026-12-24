"""元动力 VLA 楼门口导航与园区泊车。一帧只回复一次控制，识别和搜索在后台进行。"""

from __future__ import annotations

import logging
import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
from time import perf_counter

import numpy as np
from metacar import GearMode

import config
from capture import write_json
from control.avoidance import Surroundings
from control.board import TaskBoard
from control.parking import ParkingEntry
from control.retreat import RetreatGuard, ShortRetreat
from control.safety import (
    MotionMonitor,
    body,
    front_camera,
    obstacles,
    path_gap,
    road_visible,
)
from control.speed import Longitudinal, obstacle_stop, stop_control
from control.steering import Tracker, local_pose
from navigation.entrance import CampusEntrance
from navigation.mission import Course
from navigation.parking import ParkingCourse, parking_layout, plan_parking
from navigation.speed_profile import build_speed_profile
from perception.camera import GroundProjection
from perception.parking_vision import near_ground
from platform_api import Standstill, observation
from run_log import RunLog, save_image
from side_evidence import SideEvidence

log = logging.getLogger(__name__)


def _frame_info(frames):
    return [
        {
            "id": f.id,
            "shape": list(getattr(f.frame, "shape", ())),
            "dtype": str(getattr(f.frame, "dtype", "")),
        }
        for f in frames
    ]


def _search_parking(course, ext, start, task, snapshot, file, world_obstacles, prior):
    diagnostics = []
    try:
        return plan_parking(
            ext, start, snapshot, world_obstacles=world_obstacles,
            task=task, previous=course, diagnostics=diagnostics, prior=prior,
        )
    finally:
        if diagnostics:
            try:
                write_json(file, {
                    "location": task.location_phrase, "slot_number": task.slot_number,
                    "observations": diagnostics,
                })
            except OSError as exc:
                log.warning("车位候选记录未保存，%s", exc)


def _search(course, ext, start, task, snapshot, folder, number, layers, prior):
    # number 为 None 时只评估短退是否有用，不生成可直接接管车辆的轨迹。
    fixed, temporary = layers
    world_obstacles = fixed + temporary
    if task.target_type in ("assigned_slot", "empty_slot"):
        file = folder / (
            f"parking_candidates_{number:02d}.json" if number is not None else "retreat_candidates.json"
        )
        course, path = _search_parking(course, ext, start, task, snapshot, file, world_obstacles, prior)
    else:
        if course is None:
            builder = CampusEntrance if task.entrance_direction else Course
            course = builder.build(ext, start, task)
        pose = local_pose(course.site, snapshot)
        local = course.site.frame.to_local_shape
        if isinstance(course, Course):
            # 快照中的几何对象不可变。移动、未决目标也须避让，但不能改写门口位置。
            transient = []
            objects = obstacles(course.site, snapshot, temporary=transient)
            objects.extend(local(o) for o in fixed)
            transient.extend(local(o) for o in temporary)
            course, path = course.plan_arrival(pose, objects, prior=prior, temporary=transient)
        else:
            objects = obstacles(course.site, snapshot)
            objects.extend(local(o) for o in world_obstacles)
            path = course.plan(pose, objects, prior=prior)
    if number is None:
        return float(path.points[-1, 3])
    np.savetxt(
        folder / f"path_{number:02d}.csv",
        path.points,
        delimiter=",",
        fmt="%.6f",
        header="local_x_m,local_y_m,yaw_rad,s_m,curvature_left_per_m",
        comments="",
    )
    return course, path


def _save_world_map(course, world, msg, folder, number):
    """按本轮已知条件 + 四路视觉轨迹生成二维占用地图快照，并返回栅格统计。"""
    from navigation.world_map import WorldMap

    site = course.site
    pose = local_pose(site, msg)
    local = site.frame.to_local_shape
    visual = [local(o.shape) for o in world.tracks]
    platform = obstacles(site, msg, include_slots=False)
    world_map = WorldMap(site, pose, visual=visual, platform=platform)
    world_map.save(folder / f"world_map_{number:02d}.png", pose)
    return world_map.summary()


class Navigator:
    """一轮任务独占的识别结果、轨迹、控制及异步任务。"""

    def __init__(self, ext, limits, reader, pool, record, *, ocr_pool=None,
                 detector=None, vehicle_pool=None):
        self.ext, self.limits = ext, limits
        self.pool, self.log = pool, record
        self.phase = "读牌"
        self.monitor = MotionMonitor()
        self.board = TaskBoard(reader, ocr_pool or pool, record, ext["buildings"])
        self.task = self.course = self.tracker = None
        self.motor = Longitudinal(limits)
        self.start = self.camera = self.locked_camera = None
        self.camera_wait = None
        self.opening_anchor = None
        self.moving_start = False
        self.start_wait_since = None
        self.start_good_frames = 0
        self.start_recheck = False
        self.end_reason = None
        self.searches = self.replans = 0
        self.active_plan = 0
        self.replan_origin = None
        self.nearby_attempts = 0
        self.retreat_guard = RetreatGuard()
        self.retreat = None
        self.retreat_count = 0
        self.world = Surroundings(ext["buildings"], detector=detector, vehicle_pool=vehicle_pool)
        self.vehicle_evidence_at = {}
        self.side_evidence = SideEvidence(record)
        self.conflict = None
        self.last_brake = 0.0
        self.impact = None
        self.history = deque(maxlen=12)
        self.next_history = 0.0
        self.last_evidence = -math.inf
        self.current_front = None
        self.last_tracks = set()
        self.control_ms = 0.0
        self.wait_for_road = False
        self.review_stop = False
        self.blocked_since = self.clear_since = None
        self.blocked_layout = ()
        self.opening_layout = ()
        self.blocked_reason = None
        self.yield_until = -math.inf
        self.motion_mode = "clear"
        self.yield_count = self.wait_count = 0
        self.prior_route = None
        self.speed_profile = None
        self.upshift_phase = None
        self.upshift_count = 0
        self.retry_at = 0.0
        self.job = self.job_kind = None
        self.job_time = 0.0
        self.submitted = False
        self.remaining = self.reason = self.goal_s = None
        self.turn_limit = self.approach_limit = None
        self.park = Standstill()
        self.parking = None
        self.entrance = None
        self.layout = None
        self.parked = False
        self.still_anchor = self.move_watch = None
        self.deadline = 100.0
        self.driving = False
        self.saved_fault = False
        self.saved_arrival = False

    @property
    def display_phase(self):
        if self.phase == "避障制动" and self.conflict and self.conflict.yielding:
            return "动态让行"
        if self.phase == "避障制动" and self.review_stop and self.still_anchor is not None:
            return "停车复核"
        return "起步等帧" if self.start_wait_since is not None else self.phase

    @property
    def target_unit(self):
        return self.task.unit if self.task and self.task.target_type == "entrance" else None

    def result(self):
        vehicles = self.world.vehicles
        return {
            "scene": self.log.scene,
            "phase": self.display_phase,
            "reason": self.reason,
            "parked": self.parked,
            "parking": self.parking.result() if self.parking else None,
            "map_layout": self.layout,
            "yield_count": self.yield_count,
            "blocked_waits": self.wait_count,
            "blocked_reason": self.blocked_reason,
            "nominal_stop_world": (self.course.site.frame.world(*self.course.nominal_stop)
                                   if isinstance(self.course, Course) else None),
            "stop_offset_m": self.course.stop_offset if isinstance(self.course, Course) else None,
            "entrance": self.entrance,
            "slot_match": self.course.selection if isinstance(self.course, ParkingCourse) else None,
            "task": asdict(self.task) if self.task else None,
            "text_sent": self.submitted,
            "text_send_count": self.board.count,
            "text_sent_at_s": self.board.sent_at,
            "text_fields": self.board.sent_fields,
            "navigation_error": self.board.last_error if self.board.destination is None else None,
            "moving_start": self.moving_start,
            "end_reason": self.end_reason,
            "unit": self.target_unit,
            "unit_source": "fixed_layout" if self.target_unit else None,
            "unit_conflict": None,  # 保留旧字段，正式导航不做门牌投票
            "target_local_x": (
                self.course.stop_x if isinstance(self.course, (Course, CampusEntrance)) else None
            ),
            "observed_local_x": None,  # 旧日志的实测门牌坐标，固定布局没有此观测
            "speed_peak_mps": self.monitor.speed_peak,
            "abs_accel_peak_mps2": self.monitor.accel_peak,
            "plans": self.searches,
            "active_plan": self.active_plan,
            "replans": self.replans,
            "side_evidence": self.side_evidence.stats(),
            "yolo": {
                "model": getattr(vehicles, "model_name", config.YOLO_MODEL.name) or config.YOLO_MODEL.name,
                "processed": vehicles.processed,
                "stale": vehicles.discarded,
                "building_rejected": vehicles.rejected,
                "hood_rejected": vehicles.hood_rejected,
                "zoom_count": vehicles.zoom_count,
            } if vehicles else None,
            "retreats": self.retreat_count,
            "upshift_pulses": self.upshift_count,
            "impact": self.impact,
            "effective_speed_kmh": self.limits.speed_kmh,
            "deadline_s": self.deadline,
            "last_pose": self.monitor.last,
            "platform_score": None,
        }

    def halt(self, reason):
        if self.phase not in ("保护停车", "已驻车"):
            self.start_wait_since = None
            self.phase, self.reason = "保护停车", str(reason)
            if self.job:
                self.job.cancel()
                self.job = None
            log.warning("保护停车，%s", reason)

    def close(self, reason="控制流结束"):
        self.board.close()
        if self.world.vehicles:
            self.world.vehicles.close()
        if self.job:
            self.job.cancel()
        self.side_evidence.close()
        self.end_reason = reason
        try:
            self.log.event(
                self.monitor.last[0] if self.monitor.last else None, "本轮结束",
                reason=reason, text_send_count=self.board.count, text_sent_at_s=self.board.sent_at,
                parked=self.parked, platform_score=None,
            )
        finally:
            self.log.close(self)

    def _submit(self, kind, t, func, *args):
        self.job_kind, self.job_time = kind, t
        self.job = self.pool.submit(func, *args)

    def _finish_job(self, msg):
        if self.job is None or not self.job.done():
            return
        job, self.job = self.job, None
        kind, t = self.job_kind, self.job_time
        now = msg.scene_status.used_time
        if kind == "detour" and self.phase == "避障制动":
            self.log.event(now, "丢弃候选路线", number=self.searches, reason="已转入停车重算")
            return
        if kind == "detour":
            # 搜索期间车辆可能已经让出原路线。重新检查当前走廊，避免追着旧位置绕行。
            current = local_pose(self.course.site, msg)
            self.tracker.update(current)
            risk = self.world.assess(self.course, self.tracker, current, msg, self.limits)
            if risk.yielding:
                self.log.event(now, "丢弃候选路线", number=self.searches, reason="先让行移动目标")
                return
            if not risk.blocked and not math.isfinite(risk.pending):
                self.log.event(now, "保留原路线", number=self.searches, reason="障碍已离开行驶走廊")
                return
        try:
            result = job.result()
        except ValueError as exc:
            if kind == "path" and self.course is None and self.opening_layout and self.monitor.at_start:
                # 第一条路线尚不存在，不能沿旧路恢复。记录求解时的障碍快照，
                # 拦路物发生变化后才重算，避免因当前已消失的旧快照锁死起步。
                self.blocked_reason = str(exc)
                self.blocked_layout = self.opening_layout
                self.retry_at = now + config.BLOCKED_REVIEW_S
                self.wait_count += 1
                self.log.event(now, "起步受阻，等待障碍更新", reason=str(exc))
                return
            if (
                kind == "path" and (self.world.planning_shapes() or self.replans)
                and self.nearby_attempts < config.REPLAN_MAX_TRIES
            ):
                self.retry_at = now + 0.6
                self.log.event(now, "等待障碍位置更新", reason=str(exc), retry_at=self.retry_at)
                return
            if kind == "path" and self._can_preview_retreat(now):
                self.phase = "短退试算"
                self.log.event(now, "原地重算无解", reason=str(exc))
                return
            if kind == "preview":
                if self._wait_if_blocked(msg, f"短退后仍无可行前进路线，{exc}"):
                    return
                raise ValueError(f"短退后仍无可行前进路线，{exc}") from exc
            if kind == "path" and self._wait_if_blocked(msg, str(exc)):
                return
            if kind != "detour":
                raise
            self._brake_for_plan(now, f"运动中未找到安全路线，{exc}")
            return
        if kind == "preview":
            if now - t > config.OBSTACLE_WAIT_S:
                raise ValueError("短退试算结果过期")
            self.log.event(now, "短退后路线可行", estimated_length_m=result)
            self.retreat = ShortRetreat(self.retreat_guard, self.limits, now)
            self.phase = "受阻短退"
            return
        if kind in ("path", "detour"):
            course, path = result
            offset = config.CAMPUS_PURSUIT_OFFSET_M if isinstance(course, CampusEntrance) else 0.0
            tracker = Tracker(path, pursuit_offset=offset)
            pose = local_pose(course.site, msg)
            if kind == "detour":
                tracker.update(pose)
                # 求解期间主车位置和路障估计都可能变化，先核对新路线。
                error = math.dist(pose[:2], tracker.points[tracker.index, :2])
                check = self.world.assess(course, tracker, pose, msg, self.limits)
                if (
                    now - t > config.REPLAN_MAX_AGE_S
                    or error > 0.35
                    or abs(tracker.angle) > math.radians(6)
                    or check.blocked
                    or check.yielding
                    or check.stopping
                ):
                    self.log.event(
                        now, "丢弃候选路线", number=self.searches, age_s=now - t,
                        error_m=error, yaw_deg=math.degrees(tracker.angle), blocked=check.blocked,
                    )
                    self._brake_for_plan(now, "候选路线过时、无法平滑接入或净空不足")
                    return
            # 同一住宅入口允许在分道前切回，必须连同原停车点一起恢复。
            self.prior_route = None
            if (isinstance(course, Course) and isinstance(self.course, Course) and self.active_plan
                    and self.course.site is course.site and self.course.nominal_stop == course.nominal_stop
                    and (kind == "detour" or self.review_stop)):
                self.prior_route = self.active_plan, self.tracker, self.course, self.speed_profile
            self.review_stop = False
            self.course, self.tracker = course, tracker
            self.active_plan = self.searches
            try:
                summary = _save_world_map(course, self.world, msg, self.log.folder, self.active_plan)
                self.log.event(t, "二维地图", number=self.active_plan, **summary)
            except (OSError, ValueError) as exc:
                log.warning("二维地图快照未保存，%s", exc)
            self._build_speed_profile(path, now)
            if getattr(path, "method", None) == "passage":
                self.log.event(now, "车间通道绕行", number=self.searches,
                               length_m=tracker.end, clearance_m=path.clearance,
                               edge_count=sum(o.kind == "parked_car" for o in self.world.tracks))
            self.goal_s = self.tracker.end
            if kind == "path":
                self.motor = Longitudinal(self.limits)
                self.driving = False
                self.wait_for_road = False
            self.move_watch = self.still_anchor = None
            self.remaining = self.goal_s - tracker.s
            self.phase = "行驶"
            if kind == "detour":
                self.log.event(now, "接入绕行路线", number=self.searches, age_s=now - t, pose=pose)
            if isinstance(self.course, ParkingCourse):
                self.parking = ParkingEntry(self.course)
                self.park = Standstill()
                slot = self.course.bay.record(self.course.site)
                log.info(
                    "%s，%s，%s，路线 %.2f m",
                    "园区停车" if self.layout == "open" else "住宅停车",
                    self.task.location_phrase, slot, self.goal_s,
                )
                self.log.event(
                    t,
                    "车位路线",
                    number=self.searches,
                    slot=slot,
                    layout=self.course.layout,
                    match=self.course.selection,
                    expanded=path.expanded,
                    length_m=self.goal_s,
                    clearance_m=path.clearance,
                    building_overlap_m=self.course.overlap,
                    frame=asdict(self.course.site.frame),
                )
                return
            if isinstance(self.course, CampusEntrance):
                self.entrance = estimate = self.course.record(path)
                log.info(
                    "园区方位依据 %s，推定东向 %.1f°，入口尚待平台验证",
                    estimate["compass"]["source"], estimate["compass"]["east_deg"],
                )
                log.info(
                    "园区入口 %s，外墙中点估算 %s，计划停车点 %s，%s，%s 路线 %.2f m，净空 %.2f m",
                    self.task.location_phrase, estimate["wall_midpoint_world"],
                    estimate["stop_world"],
                    "正对入口" if estimate["approach"] == "face_wall" else "沿墙停靠",
                    path.method, self.goal_s, path.clearance,
                )
                self.log.event(
                    t, "轨迹", number=self.searches, layout=self.layout,
                    building=self.task.building_name, building_id=self.task.building_id,
                    length_m=self.goal_s, clearance_m=path.clearance, expanded=path.expanded,
                    frame=asdict(self.course.site.frame), **estimate,
                )
                return
            target_x = self.course.stop_x
            side = "左" if target_x < self.course.site.target.x else "右"
            log.info(
                "%s，按固定布局直达面向楼体的%s侧入口，路线 %.2f m",
                self.task.location_phrase,
                side,
                self.goal_s,
            )
            self.log.event(
                t,
                "轨迹",
                number=self.searches,
                entry=1,
                target_unit=self.task.unit,
                unit_source="fixed_layout",
                entrance_side=side,
                target_local_x=target_x,
                method=getattr(path, "method", None),
                length_m=self.goal_s,
                clearance_m=path.clearance,
                stop_world=self.course.site.frame.world(target_x, self.course.stop_y),
                nominal_stop_world=self.course.site.frame.world(*self.course.nominal_stop),
                stop_offset_m=self.course.stop_offset,
                stop_y=self.course.stop_y,
                frame=asdict(self.course.site.frame),
            )

    def _check_opening(self, msg, frames):
        t = msg.scene_status.used_time
        if self.start is None:
            # 先保留未经筛选的相机标称参数与实际画面尺寸，首帧故障也可以复查。
            self.start = observation(msg)
            self.start["frames"] = _frame_info(frames)
            write_json(self.log.folder / "opening.json", self.start)
            if not self.ext["buildings"]:
                raise ValueError("缺少导航所需的 VLA 楼栋数据")
        p = msg.pose_gnss
        origin = self.start["pose_gnss"]
        if (
            math.hypot(p.pos_x - origin["pos_x"], p.pos_y - origin["pos_y"]) > 0.15
            or abs(math.remainder(p.ori_z - origin["ori_z"], 360)) > 0.2
            or abs(msg.main_vehicle.speed) > config.QUIET_SPEED_MPS
        ) and not self.moving_start:
            self.moving_start = True
            self.log.event(t, "带速或位移开场", speed_mps=msg.main_vehicle.speed)
        if t >= config.BOARD_TIMEOUT_S:
            raise ValueError(self.board.last_error or (
                "开场车辆未稳定" if self.board.destination else "未能稳定读取任务牌"
            ))

    def _front(self, msg, frames):
        t = msg.scene_status.used_time
        opening = self.phase == "读牌"
        try:
            camera, image = front_camera(msg, frames, self.locked_camera)
        except ValueError as exc:
            if not opening:
                raise
            if self.camera_wait is None:
                self.camera_wait = t
                self.log.event(t, "等待前视相机", reason=str(exc))
                log.info("保持制动，等待前视画面，%s", exc)
            if t - self.camera_wait >= config.OPENING_CAMERA_WAIT_S:
                raise ValueError(f"前视相机等待超时，{exc}") from exc
            return None
        if self.camera != camera or self.camera_wait is not None:
            model = GroundProjection.from_camera(camera, image.shape)
            h, w = image.shape[:2]
            self.log.event(
                t,
                "前视相机就绪",
                camera=camera,
                projection=asdict(model),
                focal_px=[model.fx * w, model.fy * h],
            )
            log.info(
                "前视 %s，实际 %d×%d，标称 %s×%s，FOV %s，投影 %s，焦距 %.1f/%.1f px",
                camera["id"], w, h, camera["image_width"], camera["image_height"],
                camera["fov"], model.source, model.fx * w, model.fy * h,
            )
        self.camera_wait = None
        self.camera = camera
        return image

    def _opening(self, msg, frames):
        t, car, p = msg.scene_status.used_time, msg.main_vehicle, msg.pose_gnss
        task = self.board.destination
        if self.moving_start:
            if abs(car.speed) > config.QUIET_SPEED_MPS:
                self.opening_anchor = None
                decel, urgent = self.world.opening_brake(msg, self.ext["buildings"], self.limits)
                return stop_control(car, decel=decel, emergency=urgent)
            xy = p.pos_x, p.pos_y
            anchor = self.opening_anchor
            if (
                anchor is None or math.dist(xy, anchor[1]) > config.PARK_DRIFT_M
                or abs(math.remainder(p.ori_z - anchor[2], 360)) > 0.2
            ):
                self.opening_anchor = t, xy, p.ori_z
                return stop_control(car)
            if t - anchor[0] < config.OPENING_SETTLE_S or abs(car.speed) > config.PARK_SPEED_MPS:
                return stop_control(car)
        if task is None:
            return stop_control(car)
        if self.moving_start:
            self.start = observation(msg)
            self.start["frames"] = _frame_info(frames)
            write_json(self.log.folder / "settled.json", self.start)
            self.log.event(t, "重新确定规划起点", pose=self.start["pose_gnss"])
        self.task = task
        if task.target_type in ("empty_slot", "assigned_slot"):
            self.layout = parking_layout(self.ext, self.start, task)
        else:
            self.layout = "open" if task.entrance_direction else "residential"
        self.log.event(
            t, "确定导航模式", layout=self.layout, task_type=task.target_type,
            building=task.building_name, building_id=task.building_id, slot_number=task.slot_number,
            entrance_direction=task.entrance_direction,
        )
        self.locked_camera = self.camera
        self.limits = self.limits.with_sign(task.speed_limit_kmh)
        if task.entrance_direction:
            self.limits = replace(self.limits, campus_entrance=True)
        self.deadline = min(self.deadline, task.deadline_s)
        self.phase = "规划"
        return stop_control(car, decel=self.limits.decel)

    def _plan(self, msg, *, moving=False):
        if self.job is not None or not self.submitted or self.board.pending():
            return
        if self.world.vehicles and not self.world.vehicles.ready:
            return  # 开场未收到第一份有效前视车辆结果，继续保持制动。
        t = msg.scene_status.used_time
        if not moving and (abs(msg.main_vehicle.speed) > config.QUIET_SPEED_MPS or t < self.retry_at):
            return
        if self.course is None:
            self.opening_layout = self._layout_snapshot(msg)
            if self.blocked_reason:
                if not self.monitor.at_start:
                    raise ValueError("起步等障期间车辆发生移动")
                if not self._layout_changed(self.opening_layout):
                    self.retry_at = t + config.BLOCKED_REVIEW_S
                    return
                self.log.event(t, "起步障碍变化，重新规划")
                self.blocked_reason, self.nearby_attempts = None, 0
        if self.searches:
            xy = (msg.pose_gnss.pos_x, msg.pose_gnss.pos_y)
            if self.replan_origin is None or math.dist(xy, self.replan_origin) > 5.0:
                self.replan_origin, self.nearby_attempts = xy, 0
            if self.nearby_attempts >= config.REPLAN_MAX_TRIES:
                if moving:
                    self._brake_for_plan(t, "行驶中重算次数已达上限")
                    return
                if self._can_preview_retreat(t):
                    self.phase = "短退试算"
                    return
                if self._wait_if_blocked(msg, "同一路段反复重规划仍受阻"):
                    return
                raise ValueError("同一路段反复重规划仍受阻，停止继续尝试")
            self.nearby_attempts += 1
            self.replans += 1
        self.searches += 1
        prior = self.tracker.points[self.tracker.index:] if self.tracker is not None else None
        self.log.event(
            t, "启动规划", number=self.searches, moving=moving,
            tracks=[o.id for o in self.world.tracks if o.confirmed],
            sdk_count=len(msg.obstacles),
        )
        self._submit(
            "detour" if moving else "path",
            t,
            _search,
            self.course,
            self.ext,
            self.start,
            self.task,
            msg.model_copy(deep=True),
            self.log.folder,
            self.searches,
            self.world.planning_layers(),
            prior,
        )

    def _can_preview_retreat(self, t):
        return (
            self.course is not None and self.tracker is not None and not self.retreat_count
            and self.impact is None and not self.park.requested and not self.wait_for_road
            and 0.5 <= config.RETREAT_DISTANCE_M <= 2.0 and config.RETREAT_SPEED_MPS > 0
            and t + config.RETREAT_TIMEOUT_S + 1 < self.deadline
            and self.remaining is not None and self.remaining > (
                config.PARK_REVIEW_M + 1 if self.parking else config.FINAL_STRAIGHT_M
            )
        )

    def _retreat_step(self, msg, frames, t):
        car = msg.main_vehicle
        hold = stop_control(car, decel=self.limits.decel)
        if self.phase == "短退试算" or self.retreat.stage == "停稳换R":
            if not self._can_preview_retreat(t):
                raise ValueError("不满足短退时限或位置条件")
            if car.gear != GearMode.DRIVE or abs(car.speed) > config.QUIET_SPEED_MPS:
                raise ValueError("短退试算时车辆未保持 D 挡静止")
            site = self.course.site
            pose = local_pose(site, msg)
            if not road_visible(
                site, self.tracker, pose, self.current_front, self.camera, 0.0, self.limits
            ):
                raise ValueError("短退前无法核实前视信号和路线投影")
            risk = self.world.assess(self.course, self.tracker, pose, msg, self.limits)
            self.conflict = risk
            # 仅允许为当前车道内已确认的实物让出转弯空间。车位标记和单帧候选不足以倒车。
            physical = obstacles(site, msg, include_slots=False)
            physical.extend(site.frame.to_local_shape(o) for o in self.world.confirmed)
            gap = path_gap(site, self.tracker, pose, physical, 8.0)
            if risk.occupied:
                if self._wait_if_blocked(msg, "目标车位被占用，禁止为入库短退"):
                    return hold
                raise ValueError("目标车位已被占用，禁止为入库短退")
            if not 0 < gap <= 8.0:
                if not risk.blocked:
                    if math.isfinite(risk.pending):
                        return hold
                    if self._resume_if_clear(msg, pose, risk, t):
                        return hold
                    self._resume_search(t, "前方障碍已解除")
                    return hold
                if self._wait_if_blocked(msg, "未确认适合短退绕行的近处障碍"):
                    return hold
                raise ValueError("未确认适合短退绕行的近处障碍")
            if self.phase == "短退试算":
                if self.job is not None:
                    if t - self.job_time > config.OBSTACLE_WAIT_S:
                        raise ValueError("短退路线试算超时")
                    return hold
                if abs(car.speed) > config.PARK_SPEED_MPS:
                    return hold
                distance = config.RETREAT_DISTANCE_M
                try:
                    self.retreat_guard.check(self.course, msg, frames, self.world, distance)
                except ValueError as exc:
                    # 尚未请求倒挡，缺少短退条件时只允许继续在 D 挡观察前方。
                    if self._wait_if_blocked(msg, str(exc)):
                        return hold
                    raise
                snapshot = msg.model_copy(deep=True)
                p = snapshot.pose_gnss
                yaw = -math.radians(p.ori_z)
                p.pos_x -= math.cos(yaw) * distance
                p.pos_y -= math.sin(yaw) * distance
                self.log.event(t, "短退试算", distance_m=distance, front_gap_m=gap)
                self._submit(
                    "preview", t, _search, self.course, self.ext, self.start, self.task,
                    snapshot, self.log.folder, None, self.world.planning_layers(), None,
                )
                return hold
        before = self.retreat.stage
        cmd = self.retreat.update(self.course, msg, frames, self.world, self.monitor)
        if before != self.retreat.stage:
            self.log.event(t, "短退阶段", stage=self.retreat.stage, progress_m=self.retreat.progress)
            if self.retreat.stage == "等待R":
                self.review_stop, self.prior_route = False, None
                self.retreat_count += 1
            if self.retreat.stage == "完成":
                self._resume_search(t, "短退完成，按实际位置重算")
        return cmd

    def _layout_snapshot(self, msg):
        # 用世界坐标比较空间范围，目标换 ID 不会触发重算。远离起点的无关车辆
        # 不能让地图初始化错误变成“等待通行”。
        shapes = obstacles(None, msg, include_slots=False)
        shapes.extend(self.world.planning_shapes())
        if self.course is None:
            p = msg.pose_gnss
            car = body(msg.main_vehicle, (p.pos_x, p.pos_y, -math.radians(p.ori_z)))
            shapes = [o for o in shapes if o.distance(car) <= msg.main_vehicle.length]
        return tuple(o.bounds for o in shapes)

    def _layout_changed(self, current):
        if len(current) != len(self.blocked_layout):
            return True
        # 按最近轮廓一对一匹配，避免两个目标同时命中旧位置而遗漏空出的缺口。
        unmatched = list(self.blocked_layout)
        for new in current:
            distance, index = min((max(abs(a - b) for a, b in zip(old, new)), i)
                                  for i, old in enumerate(unmatched))
            if distance >= .45:
                return True
            unmatched.pop(index)
        return False

    def _wait_if_blocked(self, msg, reason):
        """只接管原来在行驶、因障碍停住且尚未换 R 的情形，不能解锁故障。"""
        car = msg.main_vehicle
        if (not self.review_stop or self.wait_for_road or self.impact or self.park.requested
                or self.tracker is None or car.gear != GearMode.DRIVE
                or self.retreat is not None or abs(car.speed) > config.PARK_SPEED_MPS):
            return False
        t = msg.scene_status.used_time
        pose = local_pose(self.course.site, msg)
        risk = self.world.assess(self.course, self.tracker, pose, msg, self.limits)
        if not (risk.blocked or risk.yielding or math.isfinite(risk.pending)):
            return False
        self.phase, self.driving = "等待通行", False
        self.blocked_since = t
        self.blocked_reason = "目标车位被占用，" + reason if risk.occupied else reason
        self.blocked_layout = self._layout_snapshot(msg)
        self.still_anchor = t, pose[:2]
        self.clear_since = None
        self.wait_count += 1
        self.log.event(t, "等待通行", reason=reason, number=self.active_plan)
        return True

    def _review_blocked(self, msg, t):
        car = msg.main_vehicle
        pose = local_pose(self.course.site, msg)
        if (car.gear != GearMode.DRIVE or abs(car.speed) > config.QUIET_SPEED_MPS
                or math.dist(pose[:2], self.still_anchor[1]) > config.START_DRIFT_M):
            raise ValueError("等待通行期间车辆移动或挡位改变")
        hold = stop_control(car, decel=self.limits.decel)
        self.tracker.update(pose)
        risk = self.world.assess(self.course, self.tracker, pose, msg, self.limits)
        self.conflict = risk
        if (self.monitor.dt > config.MAX_CONTROL_INTERVAL_S or abs(car.speed) > config.PARK_SPEED_MPS
                or risk.yielding or (self.world.vehicles and not self.world.vehicles.ready)):
            self.clear_since = None
            return hold
        if self._route_clear(msg, self.tracker, pose, risk):
            if self.clear_since is None:
                self.clear_since = t
            if t - self.clear_since >= config.BLOCKED_REVIEW_S and self._resume_if_clear(msg, pose, risk, t):
                self.nearby_attempts = 0
                self.blocked_reason = None
            return hold
        self.clear_since = None
        if t - self.blocked_since < config.BLOCKED_REPLAN_S or self.job is not None:
            return hold
        self.blocked_since = t
        current = self._layout_snapshot(msg)
        if not self._layout_changed(current):
            return hold
        if not road_visible(self.course.site, self.tracker, pose, self.current_front, self.camera,
                            0., self.limits):
            return hold
        self.blocked_reason = None
        self.phase, self.nearby_attempts = "规划", 0
        self.log.event(t, "受阻区域变化，重新规划", number=self.active_plan)
        self._plan(msg)
        return hold

    def _resume_search(self, t, reason):
        if self.job:
            self.job.cancel()
            self.job = None
        self.retreat, self.retreat_guard = None, RetreatGuard()
        self.phase, self.driving = "规划", False
        self.review_stop, self.prior_route = False, None
        self.speed_profile = None
        self.active_plan = 0
        self.tracker = self.move_watch = self.still_anchor = None
        self.remaining = self.goal_s = None
        self.replan_origin, self.nearby_attempts = None, 0
        self.retry_at = t
        self.log.event(t, "恢复前进规划", reason=reason)

    def _brake_for_plan(self, t, reason, *, ground=False):
        if self.phase != "避障制动":
            # 后台绕行失败也可能先于本帧 assess 返回，此时 self.conflict 尚为空。
            # 已确认和待确认的障碍都允许在解除后复查旧路线。
            self.review_stop = bool(
                not ground and self.phase in ("行驶", "接近车位", "入库") and not self.park.requested
                and self.active_plan and self.tracker is not None
            )
            self.phase = "避障制动"
            self.still_anchor = self.move_watch = None
            self.wait_for_road = ground
            self.log.event(t, "避障制动", reason=reason)
            log.info("避障制动，%s", reason)

    @staticmethod
    def _aligned(tracker, pose, speed):
        # 对比原曲线在当前位置的切线，不能把车头与最后停车朝向直接比较。
        offset = math.dist(pose[:2], tracker.points[tracker.index, :2])
        limit = config.RESUME_HEADING_DEG
        tolerance = max(min(6., limit), limit - 3. * max(0., speed - 1.))
        return offset <= config.RESUME_DISTANCE_M and abs(tracker.angle) <= math.radians(tolerance)

    def _route_clear(self, msg, tracker, pose, risk):
        car = msg.main_vehicle
        if (risk.blocked or risk.yielding or math.isfinite(risk.pending) or self.wait_for_road
                or msg.scene_status.used_time < self.yield_until
                or self.impact is not None or self.park.requested or car.gear != GearMode.DRIVE
                or (self.world.vehicles and not self.world.vehicles.ready)
                or not self._aligned(tracker, pose, car.speed)):
            return False
        site = self.course.site
        domain = site.geometry
        hull = body(site, pose)
        if self.parking:
            if not self.course.observed(msg) or any(hull.intersects(o) for o in self.course.reserved):
                return False
            if self.parking.confirmed:
                domain = self.course.domain
        if not domain.covers(hull.buffer(config.BODY_MARGIN_M)):
            return False
        if self.parking and tracker.end - tracker.s <= config.PARK_REVIEW_M + 1:
            return near_ground(self.current_front, self.camera, pose, self.course.bay, site.width,
                               confirmed=self.parking.confirmed, open_campus=self.parking.open_campus)
        return road_visible(site, tracker, pose, self.current_front, self.camera, car.speed, self.limits)

    def _resume_if_clear(self, msg, pose, risk, t, *, rolling=False):
        """仍持有原跟踪器时复用进度，废弃由旧障碍快照生成的后台结果。"""
        if not self.review_stop or not self._route_clear(msg, self.tracker, pose, risk):
            return False
        speed = msg.main_vehicle.speed
        if rolling:
            if not self.driving or speed < .35 or self.motor.motion is None:
                return False
        elif abs(speed) > config.PARK_SPEED_MPS:
            return False
        if self.job is not None:
            self.job.cancel()
            self.job = None
        self.log.event(t, "复核解除，恢复原路线", number=self.active_plan, previous=self.phase,
                       rolling=rolling, cross_m=self.tracker.cross, yaw_deg=math.degrees(self.tracker.angle))
        self.review_stop = False
        self.retreat = self.move_watch = self.still_anchor = None
        self.retry_at = 0.
        self.phase = "行驶"
        self.driving = rolling
        self.remaining = self.goal_s - self.tracker.s
        if rolling:
            # 收掉上一脚油门，保留转向和行驶反馈，制动回显消失后再按限速缓升。
            self.motor.pedal = 0.
            self.motor.ref = speed
        else:
            self.motor = Longitudinal(self.limits)
        return True

    def _review_before_search_result(self, msg, t):
        # 停稳后可能正等待后台求解，甚至正在试算短退。优先复核旧轨迹，避免
        # 障碍已解除时被一份过期的无解结果锁死。请求 R 挡之后禁止再走这个分支。
        if not self.review_stop or self.phase not in ("规划", "短退试算", "受阻短退"):
            return False
        if self.retreat is not None and self.retreat.stage != "停稳换R":
            return False
        pose = local_pose(self.course.site, msg)
        self.tracker.update(pose)
        self.conflict = self.world.assess(self.course, self.tracker, pose, msg, self.limits)
        if self.conflict.yielding or (not self.conflict.blocked and math.isfinite(self.conflict.pending)):
            # 旧障碍已解除，但走廊中又有待确认目标。撤销旧试算，保持 D 挡复核，
            # 防止上一轮的无解结果锁死状态，也不能用单帧目标决定倒车。
            if self.job is not None:
                self.job.cancel()
                self.job = None
            self.log.event(t, "原障碍已解除，等待新候选复核", previous=self.phase)
            self.phase = "避障制动"
            self.retreat = self.still_anchor = None
            self.retry_at = 0.
            return True
        return self._resume_if_clear(msg, pose, self.conflict, t)

    def _prefer_prior_route(self, msg, pose, t):
        """绕行路线已生效但尚未分道时，障碍消失可直接沿原轨迹前进。"""
        if not self.prior_route or self.phase != "行驶" or self.job is not None:
            return
        number, prior, previous, prior_profile = self.prior_route
        prior.update(pose)
        if not self._aligned(prior, pose, msg.main_vehicle.speed):
            self.prior_route = None
            return
        risk = self.world.assess(previous, prior, pose, msg, self.limits)
        if not self._route_clear(msg, prior, pose, risk):
            return
        self.log.event(t, "绕行前恢复原路线", number=number, replaced=self.active_plan,
                       stop_offset_m=previous.stop_offset)
        self.course = previous
        self.tracker, self.active_plan = prior, number
        self.speed_profile = prior_profile
        self.goal_s = prior.end
        self.prior_route = self.move_watch = None

    def _braking(self, msg, front, pose, t):
        car = msg.main_vehicle
        risk = self.conflict
        # 延续当前安全走廊的转向，避免在弯中收油时突然回正。
        command = obstacle_stop(
            car, self.limits, risk.gap, emergency=self.wait_for_road,
            accel=self.monitor.accel, tentative=risk.tentative, reaction_s=risk.reaction_s,
            max_decel_mps2=config.YIELD_MAX_DECEL_MPS2 if risk.yielding else None,
        )
        if abs(car.speed) > config.QUIET_SPEED_MPS:
            self.still_anchor = None
            command.steering = self.tracker.steer(pose, car.speed)
            return command
        # 静止噪声可高于换挡阈值，累计静止时间同时核对定位漂移。
        if self.still_anchor is None or math.dist(pose[:2], self.still_anchor[1]) > config.PARK_DRIFT_M:
            self.still_anchor = t, pose[:2]
        elapsed = t - self.still_anchor[0]
        if elapsed < 0.45 or abs(car.speed) > config.PARK_SPEED_MPS or self.job is not None:
            return command
        if not road_visible(self.course.site, self.tracker, pose, front, self.camera, 0.0, self.limits):
            if elapsed > config.OBSTACLE_WAIT_S:
                raise ValueError("静止复查后前视信号或路线投影仍异常")
            return command
        if risk.yielding or t < self.yield_until or (not risk.blocked and math.isfinite(risk.pending)):
            # 未决近物留在可恢复的制动阶段。继续接收各路新图，绝不靠等待超时放行。
            return command
        if self._resume_if_clear(msg, pose, risk, t):
            return command
        if risk.blocked:
            self.log.event(t, "停车复核确认受阻，重新规划", occupied=risk.occupied,
                           tracks=[o.id for o in self.world.tracks if o.confirmed])
        self.phase = "规划"
        self.driving = False
        self._plan(msg)
        return command

    def _watch_path(self, msg, front, pose, t):
        risk = self.world.assess(self.course, self.tracker, pose, msg, self.limits)
        self.conflict = risk
        mode = risk.motion.mode if risk.motion else "clear"
        if mode != self.motion_mode:
            self.log.event(t, "动态避障", mode=mode, previous=self.motion_mode,
                           gap_m=risk.gap if math.isfinite(risk.gap) else None,
                           cap_mps=risk.speed_cap,
                           ttc_s=risk.motion.ttc if risk.motion and math.isfinite(risk.motion.ttc) else None)
            self.motion_mode = mode
        if risk.yielding and (risk.stopping or self.phase == "避障制动" or risk.speed_cap < .1):
            if t >= self.yield_until:
                self.yield_count += 1
            self.yield_until = t + config.YIELD_CLEAR_S
            self._brake_for_plan(t, "移动目标将占用行驶走廊")
        if self.phase == "避障制动":
            if self._resume_if_clear(msg, pose, risk, t, rolling=True):
                return None
            return self._braking(msg, front, pose, t)
        if (
            self.job is not None and self.job_kind == "detour"
            and (risk.occupied or t - self.job_time > config.REPLAN_MAX_AGE_S)
        ):
            self._brake_for_plan(t, "搜索期间车位被占用或重规划超时")
            return self._braking(msg, front, pose, t)
        car = msg.main_vehicle
        # 到达常规制动距离时仍可能有足够的转弯空间。先减速，允许下一帧确认目标、
        # 启动后台搜索。急迫风险、低速起步和入库末段仍走停稳复查流程。
        rolling = (
            self.phase == "行驶" and self.driving and car.speed > config.QUIET_SPEED_MPS
            and not risk.occupied and not risk.emergency
            and risk.gap >= self.course.site.length + config.BODY_MARGIN_M
            and (not self.parking or self.remaining >= config.PARK_REVIEW_M + 1)
        )
        if risk.blocked and not risk.yielding and self.job is None:
            self.log.event(
                t, "车位被占用" if risk.occupied else "前方障碍",
                pose=pose, replan=self.replans + 1,
                gap_m=risk.gap if math.isfinite(risk.gap) else None,
                tracks=[o.id for o in self.world.tracks if o.confirmed],
            )
            if not rolling:
                self._brake_for_plan(t, "车位被占用" if risk.occupied else "当前路线净空不足")
            else:
                self._plan(msg, moving=True)
        reviewing = (risk.tentative and not risk.blocked and self.driving
                     and car.speed > config.QUIET_SPEED_MPS
                     and (not self.parking or self.remaining >= config.PARK_REVIEW_M + 1))
        if risk.stopping and (rolling or reviewing) and self.phase == "行驶":
            if road_visible(self.course.site, self.tracker, pose, front, self.camera, car.speed, self.limits):
                self.motor.pedal = 0.0
                self.motor.ref = min(self.motor.ref, car.speed)
                if not reviewing:
                    self.motor.ref = min(self.motor.ref, risk.speed_cap)
                command = obstacle_stop(car, self.limits, risk.gap, accel=self.monitor.accel,
                                        tentative=risk.tentative, reaction_s=risk.reaction_s)
                command.steering = self.tracker.steer(pose, car.speed)
                return command
            self._brake_for_plan(t, "减速重算时前视信号或路线投影异常", ground=True)
        if risk.stopping:
            self._brake_for_plan(t, "前方目标已达到制动距离")
        if self.phase == "避障制动":
            return self._braking(msg, front, pose, t)
        return None

    def _drive(self, msg, front, t):
        site = self.course.site
        car = msg.main_vehicle
        v = car.speed
        pose = local_pose(site, msg)
        self._prefer_prior_route(msg, pose, t)
        tracker = self.tracker
        tracker.update(pose)
        self.remaining = self.goal_s - tracker.s
        if abs(tracker.cross) > 1.25 or abs(tracker.angle) > math.radians(35):
            raise ValueError("跟踪横偏或航向超限")
        domain = self.course.domain if self.parking and self.parking.confirmed else site.geometry
        footprint = body(site, pose)
        if not domain.covers(footprint.buffer(config.BODY_MARGIN_M)):
            raise ValueError("车身净空不足")
        if (
            self.driving
            and car.gear != GearMode.DRIVE
            and not (self.phase == "停稳" and self.park.requested and car.gear == GearMode.PARKING)
        ):
            raise ValueError("行进中挡位变化")
        if self.parking:
            if not self.course.observed(msg):
                raise ValueError("平台车位标记丢失或发生变化")
            if any(footprint.intersects(other) for other in self.course.reserved):
                raise ValueError("停车路线偏离，车身进入相邻车位")
        if self.driving and self.phase in ("行驶", "避障制动"):
            self.retreat_guard.record(msg)
        command = self._watch_path(msg, front, pose, t)
        if command is not None:
            return command
        if self.parking and self.remaining <= config.PARK_REVIEW_M + 1:
            if not near_ground(
                front, self.camera, pose, self.course.bay, site.width,
                confirmed=self.parking.confirmed, open_campus=self.parking.open_campus,
            ):
                raise ValueError("入库路径地面被遮挡")
        elif not road_visible(site, tracker, pose, front, self.camera, v, self.limits):
            self._brake_for_plan(t, "前视信号或路线投影异常", ground=True)
            return self._braking(msg, front, pose, t)
        if self.parking:
            return self._drive_parking(msg, front, pose, t)

        # 最后直段直接用定位点沿车头方向的实际余量，避免轨迹进度只增不减造成提前停。
        dx, dy = pose[0] - self.course.stop_x, pose[1] - self.course.stop_y
        target_yaw = tracker.points[-1, 2]
        c, s = math.cos(target_yaw), math.sin(target_yaw)
        along, cross = dx * c + dy * s, dy * c - dx * s
        final = self.entrance is not None and self.remaining <= config.FINAL_STRAIGHT_M
        if final:
            self.remaining = float(-along)
        stop_at = self.limits.entrance_stop_distance(v) if final else 0.30
        if self.remaining <= stop_at or self.phase == "停稳":
            self.phase = "停稳"
            if abs(v) > config.QUIET_SPEED_MPS:
                return stop_control(car, decel=self.limits.decel)
            if (
                abs(along) > (0.40 if final else 1.1)
                or abs(cross) > (0.40 if final else 0.9)
                or abs(math.remainder(pose[2] - target_yaw, math.tau)) > math.radians(10)
            ):
                raise ValueError("停车位置或朝向超出门前容差")
            command = self.park.update(msg)
            if car.gear == GearMode.PARKING and self.park.requested:
                self.parked = True
                self.phase = "已驻车"
                if self.entrance is not None:
                    self.entrance.update(
                        actual_stop_world=site.frame.world(*pose[:2]),
                        along_error_m=float(along), cross_error_m=float(cross),
                    )
                self.log.event(
                    t, "确认P挡", pose=pose, unit=self.target_unit,
                    dx_m=dx, dy_m=dy, along_m=along, cross_m=cross,
                )
            return command
        self.approach_limit = self.limits.door_approach_limit(self.remaining, speed=v)
        if self.entrance is not None:
            # 园区门前短距离低速接近，避免固定刹车阈值导致欠停。
            distance = max(0.0, self.remaining - config.FACE_WALL_CREEP_M)
            creep = config.FACE_WALL_CREEP_MPS
            self.approach_limit = min(
                self.approach_limit, math.sqrt(creep**2 + 2 * min(self.limits.decel, 0.8) * distance)
            )
        return self._follow(car, t, pose, self.remaining, precision=final)

    def _drive_parking(self, msg, image, pose, t: float):
        car = msg.main_vehicle
        parking = self.parking
        check = parking.review(t, image, self.camera, pose, self.remaining)
        if check:
            name = f"slot_{self.searches}_{t:.4f}.png"
            self.pool.submit(save_image, self.log.folder, name, image.copy())
            self.log.event(t, "车位复核", pose=pose, image=name, **check)
        if parking.waiting(t, self.remaining):
            self.phase = "车位复核"
            return stop_control(car, decel=self.limits.decel)
        if self.phase == "车位复核":
            self.motor = Longitudinal(self.limits)
            self.move_watch = None
        if self.phase == "停稳" or parking.stop_now(car.speed, self.limits):
            self.phase = "停稳"
            if abs(car.speed) > config.QUIET_SPEED_MPS:
                return stop_control(car, decel=self.limits.decel)
            if not parking.ready_to_park():
                if parking.open_campus and abs(car.speed) > config.PARK_SPEED_MPS:
                    return stop_control(car, decel=self.limits.decel)
                if (
                    parking.can_trim_forward() and car.gear == GearMode.DRIVE
                    and not self.park.requested and math.isinf(self.conflict.gap)
                ):
                    parking.trimmed = True
                    self.phase = "入库"
                    self.motor = Longitudinal(self.limits)
                    self.move_watch = None
                    self.park = Standstill()
                    self.log.event(t, "库心前低速补进", pose=pose, **parking.errors)
                    return stop_control(car, decel=self.limits.decel)
                if parking.open_campus:
                    raise ValueError(f"园区停车未通过整车入位和精度检查，{parking.errors}")
                raise ValueError("停车后整车未完全入位或航向偏差过大")
            cmd = self.park.update(msg)
            if car.gear == GearMode.PARKING and self.park.requested:
                self.parked = True
                self.phase = "已驻车"
                self.log.event(t, "确认P挡", pose=pose, **parking.result())
            return cmd
        if self.remaining <= config.PARK_REVIEW_M:
            self.phase = "入库" if parking.confirmed else "接近车位"
        self.approach_limit, distance = parking.targets(self.remaining, self.limits)
        return self._follow(car, t, pose, distance)

    def _build_speed_profile(self, path, now):
        """路线采用或重规划后，按路线一次算好各里程点的目标速度并写入 speed_XX.csv。"""
        kind = ("parking" if isinstance(self.course, ParkingCourse)
                else "campus" if isinstance(self.course, CampusEntrance) else "entrance")
        try:
            profile = build_speed_profile(path, self.limits, kind)
        except (ValueError, KeyError, IndexError) as exc:
            self.speed_profile = None
            log.warning("速度剖面生成失败，%s", exc)
            return
        self.speed_profile = profile
        try:
            np.savetxt(
                self.log.folder / f"speed_{self.active_plan:02d}.csv", profile.table(),
                delimiter=",", fmt="%.4f", header="s_m,v_target_mps,v_target_kmh", comments="",
            )
        except OSError as exc:
            log.warning("速度剖面文件未保存，%s", exc)
        self.log.event(now, "速度剖面", number=self.active_plan, profile_kind=kind, **profile.summary())

    def _follow(self, car, t, pose, distance, *, precision=False):
        tracker = self.tracker
        if self.move_watch is None or tracker.s - self.move_watch[1] > 0.16:
            self.move_watch = (t, tracker.s)
        elif t - self.move_watch[0] > 7:
            raise ValueError("长时间无前移")
        elif (
            self.motor.motion is not None and self.motor.pedal > 0
            and abs(car.speed) < 0.10 and t - self.move_watch[0] > config.STALL_TIMEOUT_S
        ):
            raise ValueError("行驶后持续给油无前移，疑似受阻，禁止再次起步")
        if car.gear == GearMode.DRIVE:
            self.driving = True
        elif car.gear not in (GearMode.PARKING, GearMode.NEUTRAL):
            raise ValueError("非预期挡位")
        self.turn_limit = tracker.turn_limit(self.limits)
        ceiling = min(self.approach_limit, self.turn_limit, self.conflict.speed_cap)
        if self.speed_profile is not None:
            # 按路线预先确定的速度剖面：当前位置的目标速度与在线障碍限速取较小值。
            ceiling = min(ceiling, self.speed_profile.at(tracker.s))
        if self.entrance is not None and (abs(tracker.cross) > 0.3 or abs(tracker.angle) > math.radians(6)):
            ceiling = min(ceiling, config.CAMPUS_ALIGN_KMH / 3.6)
        # 近处路障优先，禁止对路障距离使用门前精停策略。
        precision = precision and self.conflict.gap > distance
        distance = min(distance, self.conflict.gap)
        look = config.PARK_ENTRY_LOOKAHEAD_M if self.parking and self.remaining < 8 else None
        steer = tracker.steer(pose, car.speed, lookahead=look)
        command = self.motor.update(
            car, t, min(0.15, self.monitor.dt), self.monitor.accel, ceiling, distance, steer,
            precision=precision,
            clear_start=(
                self.start is not None and not precision and not self.replans and distance > 8.0
                and math.isinf(self.conflict.gap) and not self.conflict.occupied
                and tracker.s < 0.03 and self.monitor.speed_peak < 0.08
            ),
        )
        phase = self.motor.upshift.phase_name
        if phase != self.upshift_phase:
            if phase == "升档脉冲":
                self.upshift_count += 1
                self.log.event(t, "升档脉冲", number=self.upshift_count,
                               speed_kmh=round(abs(car.speed) * 3.6, 2),
                               target_kmh=round(self.motor.ref * 3.6, 2),
                               remaining_m=round(distance, 1))
            elif phase == "升档后观察":
                self.log.event(t, "升档后观察", number=self.upshift_count)
            elif self.upshift_phase is not None:
                self.log.event(t, "升档完成", number=self.upshift_count)
            self.upshift_phase = phase
        return command

    def _wait_for_start_frames(self, t, car):
        """保持制动，直到连续收到正常的控制帧，并拿到间隔后的有效前视结果。"""
        if self.start_wait_since is None:
            return False
        if 0 < self.monitor.dt <= config.MAX_CONTROL_INTERVAL_S and car.throttle == 0:
            self.start_good_frames += 1
        else:
            self.start_good_frames = 0
        vehicles = self.world.vehicles
        if self.start_good_frames < config.START_RECOVERY_FRAMES or (vehicles and not vehicles.ready):
            return True
        self.log.event(t, "起步帧已恢复", frames=self.start_good_frames,
                       wait_s=t - self.start_wait_since)
        self.start_wait_since = None
        # 重新开始松刹计时，绝不把等待时间折算为油门或无前移时间。
        self.motor = Longitudinal(self.limits)
        self.move_watch = None
        return False

    def step(self, msg, frames):
        car = msg.main_vehicle
        t = msg.scene_status.used_time
        self.turn_limit = self.approach_limit = None
        self.conflict = None
        self.current_front = None
        holding = self.phase in ("读牌", "规划", "避障制动", "等待通行", "车位复核", "保护停车", "已驻车")
        starting = (
            self.phase in ("读牌", "规划", "行驶") and not self.moving_start
            and self.motor.motion is None and not self.retreat_count
        )
        start_gap = self.monitor.read(
            msg, holding=holding or self.start_wait_since is not None, starting=starting
        )
        if self.phase == "已驻车":
            return self.park.update(msg)
        if self.phase == "保护停车":
            return stop_control(car, emergency=True)
        if (self.log.folder / "STOP").exists():
            raise ValueError("人工停止")
        if self.start_wait_since is not None and not self.monitor.at_start:
            raise ValueError("起步等帧期间车辆已移动")
        if start_gap:
            if self.start_wait_since is None:
                self.start_wait_since = t
            self.start_good_frames = 0
            self.start_recheck = True
            self.log.event(t, "起步等帧", phase=self.phase, gap_s=self.monitor.dt,
                           speed_mps=car.speed, required_frames=config.START_RECOVERY_FRAMES)
        if (self.driving or (self.phase == "读牌" and self.moving_start)) and self.monitor.impact(
            car, self.last_brake
        ):
            self.impact = dict(
                time_s=t,
                x=msg.pose_gnss.pos_x,
                y=msg.pose_gnss.pos_y,
                speed_before_mps=car.speed + self.monitor.speed_drop,
                speed_mps=car.speed,
                accel_mps2=self.monitor.accel,
                previous_brake=self.last_brake,
            )
            raise ValueError("疑似碰撞，车速异常突降，锁定制动直至本轮结束")
        self.deadline = min(self.deadline, msg.scene_status.time_limit)
        if t >= self.deadline - 0.6 - abs(car.speed) / self.limits.decel:
            detail = f"，{self.blocked_reason}" if self.blocked_reason else ""
            raise ValueError("接近任务时限" + detail)
        reversing = self.phase == "受阻短退" and car.gear == GearMode.REVERSE
        if (car.speed < -0.25 and not reversing) or (
            self.phase != "读牌" and abs(car.speed) > self.limits.speed
        ):
            raise ValueError("检测到后溜或超速")
        if self.phase == "读牌":
            self._check_opening(msg, frames)
        front = self._front(msg, frames)
        if front is None:
            self.start_good_frames = 0
            return stop_control(car, emergency=self.moving_start, decel=self.limits.decel)
        self.current_front = front
        if t >= self.next_history:
            self.history.append((t, front.copy()))
            self.next_history = t + 0.14
        self.world.observe(msg, front, self.camera, frames, recheck_front=self.start_recheck)
        if self.world.vehicles:
            for review in self.world.vehicles.cleared:
                self.log.event(t, "复核清除车辆候选", **review)
        self.start_recheck = False
        if self._wait_for_start_frames(t, car):
            return stop_control(car, decel=self.limits.decel)
        if self._review_before_search_result(msg, t):
            return stop_control(car, decel=self.limits.decel)
        self._finish_job(msg)
        if self.phase == "等待通行":
            return self._review_blocked(msg, t)
        if self.phase in ("短退试算", "受阻短退"):
            return self._retreat_step(msg, frames, t)
        if self.phase == "读牌":
            return self._opening(msg, frames)
        elif self.phase == "规划":
            self._plan(msg)
        else:
            return self._drive(msg, front, t)
        return stop_control(car, decel=self.limits.decel)

    def respond(self, api, msg, frames):
        t = msg.scene_status.used_time
        begin = perf_counter()
        vehicles = self.world.vehicles
        if vehicles:
            vehicles.records.clear()
            vehicles.evidence.clear()
        # OCR 独立于驾驶控制。停车、投影异常和目标定位失败不抹掉已确认的文本。
        if (
            self.board.reader is not None and self.phase in ("读牌", "保护停车")
            and self.reason != "人工停止"
            and self.ext.get("vla_available", True) and not (self.log.folder / "STOP").exists()
        ):
            try:
                self.board.poll(msg, frames)
            except Exception as exc:
                self.board.last_error = f"读牌异常，{exc}"
                log.exception("任务牌读取失败")
        try:
            command = self.step(msg, frames)
        except Exception as exc:
            if self.phase != "保护停车":
                if not isinstance(exc, ValueError):
                    log.exception("导航处理异常")
                self.halt(exc)
            command = stop_control(msg.main_vehicle, emergency=True)
        self.last_brake = command.brake
        self.control_ms = 1000 * (perf_counter() - begin)
        if self.board.pending():
            self.board.send(api, command, t)
            self.submitted = True
        else:
            api.set_vehicle_control(command)
        try:
            self.log.frame(self, msg, command)
            if self.entrance:
                self.log.approach(self, msg, frames)
            if (
                (isinstance(self.course, CampusEntrance) or self.parking is not None)
                and not self.saved_arrival
                and self.park.requested and self.phase in ("停稳", "已驻车")
            ):
                # 回显帧可能就是最后一帧。先回复控制，再保存停稳时的有效画面。
                self.saved_arrival = self.log.save_arrival(
                    t, observation(msg), frames,
                    self.parking.result() if self.parking is not None else self.entrance,
                    confirmed=self.parked, parking=self.parking is not None,
                )
            confirmed = {o.id for o in self.world.tracks if o.confirmed}
            new_ids = confirmed - self.last_tracks
            self.side_evidence.capture(t, self.world, new_ids)
            for track in self.world.tracks:
                if track.kind == "guardrail" and track.id in new_ids:
                    dx, dy = track.half_edge
                    self.log.event(t, "确认银色护栏", track_id=track.id, hits=track.hits,
                                   views=track.views, source_ids=track.source_ids,
                                   endpoints_m=[[track.x - dx, track.y - dy],
                                                [track.x + dx, track.y + dy]],
                                   sigma_m=track.sigma)
            if vehicles:
                for key, frame in vehicles.evidence:
                    if key != 0 or frame.time < self.vehicle_evidence_at.get(key, 0):
                        continue
                    self.vehicle_evidence_at[key] = frame.time + 1.0
                    name = f"yolo_{key}_{frame.time:.4f}.png"
                    self.pool.submit(save_image, self.log.folder, name, frame.image)
                    self.log.event(t, "车辆观测", image=name, view=key, capture_s=frame.time)
            if (
                self.current_front is not None and self.phase not in ("保护停车", "已驻车")
                and self.world.stamp == t and self.world.detections
                and (t - self.last_evidence >= 0.9 or
                     (new_ids and t - self.last_evidence >= 0.3))
            ):
                name = f"obstacle_{t:.4f}.png"
                self.pool.submit(save_image, self.log.folder, name, self.current_front.copy())
                self.log.event(t, "障碍观测", image=name, confirmed=sorted(confirmed))
                self.last_evidence = t
            self.last_tracks = confirmed
            if self.phase == "保护停车" and not self.saved_fault:
                self.saved_fault = True
                snapshot = observation(msg)
                self.log.event(
                    t,
                    "保护停车",
                    reason=self.reason,
                    pose=snapshot["pose_gnss"],
                    cameras=snapshot["sensor"]["ego_rgb_cams"],
                    frames=_frame_info(frames),
                    impact=self.impact,
                )
                for stamp, image in self.history:
                    self.pool.submit(save_image, self.log.folder, f"before_{stamp:.4f}.png", image)
                for i, frame in enumerate(frames):
                    if isinstance(frame.frame, np.ndarray) and frame.frame.size:
                        self.pool.submit(
                            save_image, self.log.folder, f"stop_{i}.png", frame.frame.copy()
                        )
        except OSError as exc:
            self.halt(f"车况日志写入失败 {exc}")


def navigate(api, output, limits, reader, *, executor=None, detector=None):
    """连接已就绪的 SceneAPI。重开时重新取得楼栋，旧任务的 Future 不再参与控制。"""
    nav = last_t = scene = None
    folders = []
    # 多视角后端（四路分割 + 路障模型）允许前视与一路非前视并行推理。
    vehicle_threads = 2 if getattr(detector, "backend", "yolox") == "multiview" else 1
    with (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="navigation") as worker,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="board") as ocr_worker,
        ThreadPoolExecutor(max_workers=vehicle_threads, thread_name_prefix="vehicle") as vehicle_worker,
        closing(api.main_loop()) as stream,
    ):
        try:
            for msg, frames in stream:
                status = msg.scene_status
                t = status.used_time
                if (
                    nav is None
                    or status.sub_scene_name != scene
                    or (last_t is not None and t < last_t - 1e-6)
                ):
                    previous = None
                    if nav:
                        previous = nav.log.folder.name
                        change = "子场景切换" if status.sub_scene_name != scene else "同场景计时回退"
                        nav.close(change)
                        nav = None
                    ext = api.get_scene_static_data().vla_extension
                    data = ext.model_dump(mode="json") if ext is not None else {
                        "buildings": [], "regions": [], "vla_available": False,
                    }
                    scene = status.sub_scene_name
                    record = RunLog(output, data, limits, scene=scene)
                    nav = Navigator(
                        data, limits, reader, executor or worker, record, ocr_pool=executor or ocr_worker,
                        detector=detector, vehicle_pool=executor or vehicle_worker,
                    )
                    if previous:
                        record.event(t, "新一轮开始", reason=change, previous_run=previous, previous_s=last_t)
                    folders.append(record.folder)
                if math.isfinite(t):
                    last_t = t
                nav.respond(api, msg, frames)
        finally:
            if nav:
                nav.close()
    if not folders:
        raise RuntimeError("未收到场景数据")
    return folders
