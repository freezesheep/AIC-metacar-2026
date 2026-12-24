"""导航记录。每个任务单独留存原始画面、OCR 证据、实时车况和发出的命令。"""

from __future__ import annotations

import csv
import json
import logging
import math
from dataclasses import asdict
from datetime import datetime
from threading import Lock

import cv2

import config
from capture import write_json
from navigation.obstacle_view import ObstacleView
from platform_api import observation

log = logging.getLogger(__name__)


def save_image(folder, name, image):
    ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise OSError("相机画面编码失败")
    (folder / name).write_bytes(data.tobytes())
    return name


class RunLog:
    def __init__(self, output, static, limits, *, scene):
        self.scene = scene
        self.folder = output / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.folder.mkdir(parents=True)
        write_json(
            self.folder / "static.json",
            {
                "scene": scene,
                "buildings": static["buildings"],
                "regions": static["regions"],
                "speed_kmh": limits.speed_kmh,
                "accel_mps2": limits.accel_mps2,
            },
        )
        self.stream = (self.folder / "telemetry.csv").open(
            "w", encoding="utf-8-sig", newline="", buffering=1
        )
        self.writer = csv.writer(self.stream)
        self.objects = (self.folder / "obstacles.jsonl").open("w", encoding="utf-8", buffering=1)
        self.view = None
        self.writer.writerow(
            [
                "t_s",
                "phase",
                "target",
                "entry",
                "unit",
                "x_m",
                "y_m",
                "yaw_deg",
                "speed_mps",
                "accel_mps2",
                "ceiling_mps",
                "reference_mps",
                "remaining_m",
                "cross_m",
                "gear",
                "requested_gear",
                "throttle",
                "brake",
                "steering",
                "reason",
                "path_s_m",
                "heading_error_deg",
                "turn_limit_mps",
                "scan_limit_mps",
                "slot_clear_frames",
                "slot_along_m",
                "slot_cross_m",
                "slot_yaw_deg",
                "slot_inside",
                "active_plan",
                "confirmed_visual",
                "obstacle_gap_m",
                "obstacle_cap_mps",
                "replanning",
                "control_ms",
                "text_send_count",
                "retreat_stage",
                "retreat_progress_m",
                "throttle_echo",
                "brake_echo",
                "obstacle_stopping",
                "obstacle_emergency",
                "retreat_frame_period_s",
                "vehicle_wall_review",
                "side_period_s",
                "side_mode",
                "fusion_ms",
                "remembered_static",
                "motion_mode",
                "motion_ttc_s",
                "motion_gap_m",
                "reaction_s",
            ]
        )
        self.phase = None
        self.next_t = 0
        self.event_lock = Lock()
        self.approach_markers = [6, 12, 22]
        self.arrival_cache = {}
        self.arrival_files = {}
        self.arrival_since = None
        log.info("收到子场景 %r，本轮导航记录 %s", scene, self.folder)

    def event(self, t, kind, **values):
        line = json.dumps(dict(time_s=t, event=kind, **values), ensure_ascii=False) + "\n"
        with self.event_lock, (self.folder / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(line)

    def approach(self, nav, msg, frames):
        """按本轮剩余路线长度采样。绕行重算后不重复拍摄已越过的距离。"""
        if nav.phase != "行驶" or not nav.entrance or not self.approach_markers:
            return
        try:
            remaining = nav.remaining
            if remaining is None or not math.isfinite(remaining) or remaining <= 0:
                return
            mark = next((m for m in self.approach_markers if remaining <= m), None)
            if mark is None:
                return
            # SDK 可复用相机缓冲区。后台只接收本帧快照，不再读取控制器状态。
            views = {
                str(f.id): f.frame.copy() for f in frames if getattr(f.frame, "size", 0)
            }
            if not views:
                return
            snapshot = observation(msg)
            pose = snapshot["pose_gnss"]
            data = dict(
                threshold_m=mark, remaining_m=remaining, plan=nav.active_plan,
                target=nav.task.location_phrase, building=nav.task.building_name,
                building_id=nav.task.building_id, pose=pose,
                cameras=snapshot["sensor"]["ego_rgb_cams"],
                distance_to_stop_m=math.dist(
                    (pose["pos_x"], pose["pos_y"]), nav.entrance["stop_world"]
                ),
                **nav.entrance,
            )
            nav.pool.submit(self._save_approach, msg.scene_status.used_time, data, views)
            # 跳过多个阈值时只保存最接近的那组，避免给同一帧标注多个距离。
            self.approach_markers = [m for m in self.approach_markers if m < mark]
        except Exception as exc:
            log.warning("入口接近画面采集失败，%s", exc)

    def _save_approach(self, t, data, views):
        images = []
        for i, (key, image) in enumerate(views.items()):
            name = f"approach_{data['threshold_m']:02d}m_{i}.png"
            try:
                save_image(self.folder, name, image)
                images.append({"id": key, "file": name, "shape": list(image.shape)})
            except Exception as exc:
                log.warning("入口接近画面保存失败，相机 %s，%s", key, exc)
        try:
            missing = {str(cam["id"]) for cam in data["cameras"]} - {im["id"] for im in images}
            self.event(t, "入口接近画面", images=images, missing_camera_ids=sorted(missing), **data)
        except Exception as exc:
            log.warning("入口接近画面事件写入失败，%s", exc)

    def save_arrival(self, t, snapshot, frames, estimate, *, confirmed, parking=False):
        """挂挡时缓存各相机的最新有效帧，P 挡回显后落盘，缺图时再补采一秒。"""
        cameras = snapshot["sensor"]["ego_rgb_cams"]
        for frame in frames:
            key = str(frame.id)
            if key not in self.arrival_files and getattr(frame.frame, "size", 0):
                self.arrival_cache[key] = (t, snapshot["pose_gnss"], frame.frame.copy())
        if not confirmed:
            return False
        event_name = "车位到达画面" if parking else "入口到达画面"
        if self.arrival_since is None:
            self.arrival_since = t
        images = []
        for key, (stamp, pose, image) in self.arrival_cache.items():
            if key in self.arrival_files:
                continue
            try:
                name = save_image(self.folder, f"arrival_{len(self.arrival_files)}.png", image)
            except (OSError, cv2.error) as exc:
                log.warning("%s保存失败，相机 %s，%s", event_name, key, exc)
                continue
            self.arrival_files[key] = name
            images.append({"id": key, "file": name, "time_s": stamp, "pose": pose})
        if images:
            self.event(
                t, event_name, pose=snapshot["pose_gnss"], images=images,
                cameras=cameras, **estimate,
            )
            log.info("已确认 P 挡，%s %d 张，保存目录 %s", event_name, len(self.arrival_files), self.folder)
        missing = {str(cam["id"]) for cam in cameras} - self.arrival_files.keys()
        if missing and t - self.arrival_since < 1.0:
            return False
        if missing:
            self.event(t, event_name + "缺失", camera_ids=sorted(missing))
        self.arrival_cache.clear()
        return True

    def frame(self, nav, msg, command):
        p, car = msg.pose_gnss, msg.main_vehicle
        task = nav.task or nav.board.text
        target = task.location_phrase if task else "待读牌"
        t = msg.scene_status.used_time
        unit = nav.target_unit
        v, a = car.speed, nav.monitor.accel
        parking = nav.parking
        errors = (parking.errors or {}) if parking else {}
        risk = nav.conflict
        motion = risk.motion if risk else None
        gap: float | None = float(risk.gap) if risk and math.isfinite(risk.gap) else None
        targets = [o for o in nav.world.tracks if o.confirmed]
        pending = nav.job is not None and nav.job_kind in ("detour", "preview")
        retreat = nav.retreat if nav.phase == "受阻短退" else None
        phase = nav.display_phase
        self.writer.writerow(
            [
                t,
                phase,
                target,
                1,  # 保留旧版 entry 列，固定布局只规划一个入口
                unit,
                p.pos_x,
                p.pos_y,
                p.ori_z,
                v,
                a,
                nav.limits.speed,
                -retreat.reference if retreat else (nav.motor.ref if nav.turn_limit is not None else 0),
                nav.remaining,
                nav.tracker.cross if nav.tracker else None,
                car.gear.name,
                command.gear.name,
                command.throttle,
                command.brake,
                command.steering,
                nav.reason,
                nav.tracker.s if nav.tracker else None,
                math.degrees(nav.tracker.angle) if nav.tracker else None,
                nav.turn_limit,
                nav.approach_limit,
                parking.frames if parking else None,
                errors.get("along_m"),
                errors.get("cross_m"),
                errors.get("yaw_deg"),
                errors.get("inside"),
                nav.active_plan,
                len(targets),
                gap,
                risk.speed_cap if risk else None,
                pending,
                round(nav.control_ms, 3),
                nav.board.count,
                retreat.stage if retreat else None,
                retreat.progress if retreat else None,
                car.throttle,
                car.brake,
                risk.stopping if risk else None,
                risk.emergency if risk else None,
                retreat.guard.frame_period if retreat else None,
                risk.tentative if risk else None,
                nav.world.side_period,
                nav.world.side_rate.reason,
                round(nav.world.fusion_ms, 3),
                sum(o.remembered for o in nav.world.tracks),
                motion.mode if motion else None,
                motion.ttc if motion and math.isfinite(motion.ttc) else None,
                motion.gap if motion and math.isfinite(motion.gap) else None,
                risk.reaction_s if risk else None,
            ]
        )
        row = {
            "time_s": t,
            "pose": [p.pos_x, p.pos_y, p.ori_z],
            "plan": nav.active_plan,
            "sdk": [json.loads(item.model_dump_json()) for item in msg.obstacles],
            "observation_time_s": nav.world.stamp,
            "side_samples": {side.camera_id: side.stamp for side in nav.world.sides.values()
                             if side.stamp == t},
            "yolo": nav.world.vehicles.records if nav.world.vehicles else [],
            "detections": [asdict(d) for d in nav.world.detections] if nav.world.stamp == t else [],
            "side_detections": {
                side.camera_id: [asdict(d) for d in side.detections]
                for side in nav.world.sides.values() if side.stamp == t and side.detections
            },
            "tracks": [asdict(o) for o in nav.world.tracks],
            "motion": {
                "mode": motion.mode,
                "vision_ids": sorted(motion.track_ids),
                "sdk_indices": sorted(motion.sdk_indices),
                "ttc_s": motion.ttc if math.isfinite(motion.ttc) else None,
                "gap_m": motion.gap if math.isfinite(motion.gap) else None,
                "speed_cap_mps": motion.speed_cap if math.isfinite(motion.speed_cap) else None,
            } if motion and (motion.track_ids or motion.sdk_indices or motion.yielding) else None,
            "gap_m": gap,
            "wall_candidates": [o.id for o in nav.world.tracks if o.wall_suspect and not o.confirmed],
        }
        self.objects.write(json.dumps(row, ensure_ascii=False) + "\n")
        if nav.start and nav.ext.get("buildings"):
            try:
                if self.view is None:
                    self.view = ObstacleView(nav)
                self.view.update(nav, msg, force=phase != self.phase)
            except (OSError, ValueError) as exc:
                log.warning("俯视图未更新，%s", exc)
        if abs(v) > nav.limits.speed or abs(a) > nav.limits.accel_mps2:
            self.event(
                t, "超限", speed_mps=v, accel_mps2=a, phase=phase, gap_m=gap,
                obstacle_emergency=risk.emergency if risk else None,
                throttle_echo=car.throttle, brake_echo=car.brake,
            )
        if t >= self.next_t or phase != self.phase:
            if parking:
                detail = f"车位复核 {parking.frames} 帧"
                if errors:
                    detail += (
                        f" 纵偏 {errors['along_m']:+.3f} m 横偏 {errors['cross_m']:+.3f} m"
                        f" 航向差 {errors['yaw_deg']:+.2f}°"
                    )
            elif nav.task and nav.task.entrance_direction:
                detail = f"按园区{nav.task.entrance_direction}入口估算"
            else:
                detail = f"固定入口 {'左' if unit == 1 else '右'}侧" if unit else ""
            if targets:
                detail += f" 视觉目标轨迹 {len(targets)} 条"
            if gap is not None:
                detail += f" 障碍净距 {gap:.2f} m"
            if pending:
                detail += " 正在重规划"
            if nav.start_wait_since is not None:
                count = min(nav.start_good_frames, config.START_RECOVERY_FRAMES)
                detail += f" 正常帧 {count}/{config.START_RECOVERY_FRAMES}"
                if nav.world.vehicles and not nav.world.vehicles.ready:
                    detail += " 等待前视复核"
            if retreat:
                detail += f" {retreat.stage} 已后退 {retreat.progress:.2f} m"
            log.info(
                "t=%.2f %s %s  %.2f km/h  %+.2f m/s²  剩余 %s  %s  %s",
                t,
                phase,
                target,
                v * 3.6,
                a,
                "待规划" if nav.remaining is None else f"{nav.remaining:.2f} m",
                detail,
                nav.reason or "",
            )
            self.phase = phase
            self.next_t = t + 1

    def close(self, nav):
        self.stream.close()
        self.objects.close()
        write_json(self.folder / "result.json", nav.result())
