"""单连接只起步一次。仅正式模式显式传入的 mission 具备提交能力。"""
from __future__ import annotations

import json
import logging
import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import cv2

import config
from capture import Recording
from platform_api import Standstill
from survey_drive import SurveyDrive

log = logging.getLogger(__name__)


class _ParkMonitor:
    """P 挡回显后的独立取证。控制和结果提交优先，慢盘时跳过中间帧。"""

    def __init__(self, folder, cams):
        self.folder = folder / "after_park"
        self.cams = cams
        self.origin = None
        self.next_t = self.last_t = -math.inf
        self.pool = None
        self.pending = deque()
        self.count = 0
        self.stopped = False

    def push(self, msg, images):
        if self.stopped:
            return
        try:
            t = msg.scene_status.used_time
            if not math.isfinite(t):
                return
            if t < self.last_t or t > msg.scene_status.time_limit:
                self.stopped = True
                return
            self.last_t = t
            if t < self.next_t - 1e-6:
                return
            if (self.folder.parent / "STOP").exists():
                self.stopped = True
                return
            while self.pending and self.pending[0].done():
                self.pending.popleft()
            if len(self.pending) >= 3:
                return
            pose, car = msg.pose_gnss, msg.main_vehicle
            xy = pose.pos_x, pose.pos_y
            if not all(math.isfinite(v) for v in (*xy, pose.ori_z, car.speed)):
                return
            if self.origin is None:
                self.origin = xy
                self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="after_park")
            row = dict(t_s=t, x_m=xy[0], y_m=xy[1], yaw_deg=pose.ori_z, speed_mps=car.speed,
                       gear_echo=car.gear.name, displacement_m=math.dist(self.origin, xy), images={})
            frames = {im.id: im.frame for im in images}
            self.pending.append(self.pool.submit(self._save, self.count, row, frames))
            self.count += 1
            self.next_t = t + .4
        except Exception:
            self.stopped = True
            log.warning("驻车后诊断已停用", exc_info=True)

    def _save(self, index, row, frames):
        try:
            self.folder.mkdir(exist_ok=True)
            for view, key in self.cams.items():
                if frames.get(key) is None:
                    continue
                ok, data = cv2.imencode(".jpg", frames[key], [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    name = f"{index:05d}_{view}.jpg"
                    (self.folder / name).write_bytes(data.tobytes())
                    row["images"][view] = name
            with (self.folder / "track.jsonl").open("a", encoding="utf8") as out:
                out.write(json.dumps(row, allow_nan=False) + "\n")
        except Exception:
            self.stopped = True
            log.warning("驻车后诊断写入失败", exc_info=True)

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()


def _record_start_failure(output, static, msg, images, command, pool, reason):
    """单独存放开场帧，不绑定巡检或提交逻辑，也不参与最近一轮的选择。"""
    try:
        failed = Recording(output / "start_failures", static, msg.scene_status, 0.,
                           config.SURVEY_IDLE_INTERVAL_S, pool)
        failed.push(msg, images, command, final_reason=reason)
        failed.check(wait=True)
        if not failed.failed:
            log.warning("未起步，开场地图和原图已保存到 %s", failed.folder)
    except Exception:
        log.exception("未能保存开场诊断，保留原始规划错误")


def run_survey(api, output, *, loop=False, mission=None):
    if mission is not None and not loop:
        raise ValueError("正式识别需要自主巡检")
    static = api.get_scene_static_data()
    drive = rec = monitor = None
    hold = Standstill()
    last_t = last_stage = None
    last_progress = -1.0
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="survey") as pool:
        try:
            with closing(api.main_loop()) as frames:
                for msg, images in frames:
                    status = msg.scene_status
                    t = status.used_time
                    if rec is None:
                        try:
                            patrol = None
                            if loop:
                                from patrol import begin_loop
                                drive, patrol = begin_loop(static, msg, images)
                            else:
                                drive = SurveyDrive(static, msg)
                            duration = status.time_limit if loop else config.SURVEY_TIMEOUT_S
                            rec = Recording(output, static, status, duration, config.SURVEY_IDLE_INTERVAL_S,
                                            pool, survey=drive, patrol=mission if mission is not None else patrol)
                            if mission is not None:
                                mission.bind(patrol, rec.folder)
                        except Exception as exc:
                            command = hold.update(msg)
                            api.set_vehicle_control(command)
                            if (loop and drive is None and isinstance(exc, ValueError)
                                    and static.vla_extension is not None):
                                _record_start_failure(output, static, msg, images, command, pool, str(exc))
                            raise
                        log.info("已核对区域与路线，起点 %s，输出目录 %s", drive.origin, rec.folder)
                    rec.check()
                    if status.sub_scene_name != rec.name or (last_t is not None and t < last_t-1e-6):
                        api.set_vehicle_control(hold.update(msg))
                        if monitor:
                            monitor.stopped = True
                        reason = "重开或换场，本次连接禁止再次起步"
                        if mission is not None:
                            mission.cancel(reason)
                        if not rec.finished:
                            drive.halt(reason)
                            rec.finish(reason)
                            log.warning(reason)
                        continue
                    if rec.finished:
                        cmd = hold.update(msg)
                        last_t = t
                        if mission is None or not mission.send_if_ready(api, msg, cmd, rec):
                            api.set_vehicle_control(cmd)
                        if monitor:
                            monitor.push(msg, images)
                        continue
                    if rec.failed:
                        drive.halt("采样写盘失败")
                    if (rec.folder / "STOP").exists():
                        drive.halt("停止采集")
                    try:
                        command = drive.update(msg, images)
                    except Exception:
                        log.exception("收到异常数据，锁定制动")
                        drive.halt("控制数据异常")
                        command = drive.stopped_command(msg)
                    api.set_vehicle_control(command)
                    if not math.isfinite(t):
                        continue
                    last_t = t
                    if last_stage != drive.stage or drive.station-last_progress >= (4 if loop else 0.5):
                        phase = drive.feedback.phase if loop and drive.stage == "绕场巡检" else drive.stage
                        log.info("t=%.2f s  %s  进度 %.3f m  横偏 %+.3f m  车速 %+.3f m/s  %s",
                                 t, phase, drive.station, drive.cross,
                                 msg.main_vehicle.speed, drive.reason or "")
                        last_stage, last_progress = drive.stage, drive.station
                    rec.push(msg, images, command, final_reason=drive.reason if drive.parked else None)
                    if rec.finished:
                        if loop and drive.parked and rec.park_echo_s is not None:
                            monitor = _ParkMonitor(rec.folder, drive.cams)
                            monitor.push(msg, images)
                        outcome = "完成自主巡检" if loop else "完成短程采集"
                        if not drive.result()["completed"]:
                            outcome = "未达到正常采集条件"
                        tip = "等待本轮识别和提交，请保持连接。" if mission is not None else "等待回放写入后可结束训练。"
                        log.info("%s，进度 %.3f m，已确认 P 挡。%s", outcome, drive.station, tip)
        finally:
            if monitor:
                monitor.close()
            if rec:
                if not rec.finished:
                    drive.halt("训练提前结束或连接中断，未确认驻车")
                    rec.finish(drive.reason)
                rec.check(wait=True)
    if rec is None:
        raise RuntimeError("未收到动态采集数据")
    if rec.failed:
        raise RuntimeError("动态采集写盘错误，请检查运行日志")
    return rec.folder

