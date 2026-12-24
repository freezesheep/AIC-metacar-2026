"""功能区静止采集、读牌和巡检共用的记录器。PNG 和报告按顺序在后台写入。"""
from __future__ import annotations

import csv
import json
import logging
import math
import platform
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime
from pathlib import Path

import cv2
import metacar
import numpy as np
from metacar import GearMode, VehicleControl

from zone_data import FORMAT, PROJECT, save_sample, snapshot, write_json
from zone_obstacles import ObstacleLog
from zone_replay import build_report

log = logging.getLogger(__name__)
MAX_PENDING = 4
QUIET_MPS, PARK_MPS = 0.15, 0.05
SETTLE_S, DRIFT_M = 0.10, 0.005
HOLD_BRAKE = 0.02


class Standstill:
    """低速回显有抖动，位置持续稳定且当帧足够慢才请求 P 挡。"""

    def __init__(self):
        self.anchor = None

    def update(self, msg) -> VehicleControl:
        car, pose = msg.main_vehicle, msg.pose_gnss
        t, speed = msg.scene_status.used_time, abs(car.speed)
        xy = pose.pos_x, pose.pos_y
        if car.gear == GearMode.PARKING:
            self.anchor = None
            return VehicleControl(gear=GearMode.PARKING)
        valid = t >= 0 and all(math.isfinite(v) for v in (t, speed, *xy))
        if valid and speed <= QUIET_MPS:
            if (self.anchor is None or t < self.anchor[0]
                    or math.dist(xy, self.anchor[1]) > DRIFT_M):
                self.anchor = t, xy
            if t - self.anchor[0] >= SETTLE_S and speed <= PARK_MPS:
                return VehicleControl(gear=GearMode.PARKING)
        else:
            self.anchor = None
        brake = HOLD_BRAKE
        if math.isfinite(speed) and speed > QUIET_MPS:
            brake = min(0.38, HOLD_BRAKE + 0.15 * speed)
        return VehicleControl(gear=car.gear, brake=brake)


def new_folder(root: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    n = 0
    while True:
        folder = root / (stamp if not n else f"{stamp}_{n:04d}")
        try:
            folder.mkdir(parents=True)
            break
        except FileExistsError:
            n += 1
    (folder / "frames").mkdir()
    (folder / "samples").mkdir()
    return folder


class Recording:
    def __init__(self, output, static, status, duration, interval, pool, *, mode="capture"):
        if static.vla_extension is None:
            raise ValueError("未收到 VLA 扩展，请选择功能区合规检测场景。")
        if mode == "patrol":
            self.folder = output / "survey"
            self.folder.mkdir()
            for name in ("frames", "samples"):
                (self.folder / name).mkdir()
        else:
            self.folder = new_folder(output)
        self.pool = pool
        self.jobs = deque()
        self.failed = self.finished = False
        self.controls = []
        self.mode, self.detail = mode, {}
        self.queued = self.busy = 0
        self.name = status.sub_scene_name
        self.next_t = self.start = status.used_time
        self.end = self.start + duration
        self.interval = interval
        self.park_request = self.park_echo = None
        # 公开静态快照使用 Python 字段名。区域 id 与上报所需的规则编号分开处理。
        meta = json.loads(static.model_dump_json(include={"sub_scenes", "vla_extension"}))
        meta.update(project=PROJECT, format=FORMAT, mode=mode, scene=self.name,
                    created_at=datetime.now().astimezone().isoformat(), start_s=self.start,
                    time_limit_s=status.time_limit if math.isfinite(status.time_limit) else None,
                    duration_s=duration, interval_s=interval, python=platform.python_version(),
                    metacar=metacar.__version__, opencv=cv2.__version__, numpy=np.__version__)
        write_json(self.folder / "static.json", meta)
        ids = [r["id"] for r in meta["vla_extension"]["regions"] if r["type"] == 2]
        log.info("场景 %s，功能区 %s，保存到 %s", self.name or "未命名", ids, self.folder)
        if not ids:
            log.warning("没有 type=2 区域，保留本轮数据供核对。")

    def check(self, wait=False):
        while self.jobs and (wait or self.jobs[0].done()):
            try:
                self.jobs.popleft().result()
            except Exception:
                self.failed = True
                log.exception("写入失败，继续保持驻车。请检查 %s", self.folder)

    def push(self, msg, cameras, cmd, *, detail=None, final_reason=None):
        if self.finished:
            return
        changed = detail is not None and detail["phase"] != self.detail.get("phase")
        self.detail = detail or {}
        t, car, pose = msg.scene_status.used_time, msg.main_vehicle, msg.pose_gnss
        self.controls.append((t, pose.pos_x, pose.pos_y, pose.ori_z, car.speed,
                              car.gear.name, car.brake, cmd.gear.name,
                              cmd.throttle, cmd.brake, cmd.steering, car.throttle, *self.detail.values()))
        if self.park_request is None and cmd.gear == GearMode.PARKING:
            self.park_request = t
        if (self.park_echo is None and car.gear == GearMode.PARKING
                and (self.mode != "patrol" or final_reason is not None)):
            self.park_echo = t
            log.info("P 挡已回显，仿真时间 %.3f s", t)
        last = final_reason is not None or (self.mode == "capture" and t + 1e-6 >= self.end)
        if not (last or changed) and t + 1e-6 < self.next_t:
            return
        # 给尾帧单独预留一个位置。积压时下一帧重试，不补写同一时刻的重复画面。
        if len(self.jobs) >= MAX_PENDING and not last:
            self.busy += 1
            return
        # MetaCar 0.4.0 为每路每帧独立解码，后台可安全持有该组数组。
        data = snapshot(msg, cmd)
        if self.detail:
            data[self.mode] = self.detail
        self.jobs.append(self.pool.submit(self._save, self.queued, data, tuple(cameras)))
        self.queued += 1
        n = math.floor((t - self.start + 1e-6) / self.interval) + 1
        self.next_t = self.start + n * self.interval
        if last:
            self.finish(final_reason or "采样窗口结束")

    def _save(self, index, data, cameras):
        save_sample(self.folder, index, data, cameras)

    def finish(self, reason):
        if not self.finished:
            self.finished = True
            self.jobs.append(self.pool.submit(self._report, reason))

    def _report(self, reason):
        with (self.folder / "controls.csv").open("w", encoding="utf-8-sig", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(("t_s", "x_m", "y_m", "yaw_deg", "speed_mps", "gear_echo",
                             "brake_echo", "gear_cmd", "throttle_cmd", "brake_cmd", "steering_cmd",
                             "throttle_echo", *self.detail.keys()))
            writer.writerows(self.controls)
        write_json(self.folder / "recording.json", dict(
            reason=reason, received=len(self.controls), queued=self.queued,
            busy_frames=self.busy, park_request_s=self.park_request, park_echo_s=self.park_echo,
            **({self.mode: self.detail} if self.detail else {})))
        self.controls.clear()
        result = build_report(self.folder)
        log.info("已保存 %d 组，核验 %d 张原图。回放 %s",
                 result["samples"], result["images"], self.folder / "index.html")
        if result["warnings"]:
            log.warning("本轮有 %d 条提示，请在回放页查看。", len(result["warnings"]))


def record(api, *, output: Path, duration: float, interval: float, exit_after=False) -> list[Path]:
    """接收已连接的 SceneAPI。默认采完继续回控制，直至训练端结束。"""
    if not all(math.isfinite(v) and v > 0 for v in (duration, interval)):
        raise ValueError("采样时长和间隔必须为有限正数。")
    if api.get_scene_static_data().vla_extension is None:
        raise ValueError("未收到 VLA 扩展，请在训练端选择功能区合规检测。")
    records, probes = [], []
    current = None
    last_t = 0.0
    hold = Standstill()
    reason = "训练结束或连接中断"
    invalid_time = False
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="zone-writer") as pool:
        try:
            frames = api.main_loop()
            with closing(frames):
                for msg, cameras in frames:
                    status = msg.scene_status
                    t = status.used_time
                    if not math.isfinite(t) or t < 0:
                        api.set_vehicle_control(hold.update(msg))
                        if not invalid_time:
                            log.warning("场景时间无效，跳过采样并继续驻车。")
                        invalid_time = True
                        continue
                    invalid_time = False
                    if current is not None and (status.sub_scene_name != current.name or t < last_t - 1e-6):
                        current.finish("换场或仿真时间回退")
                        current = None
                        hold = Standstill()
                    cmd = hold.update(msg)
                    api.set_vehicle_control(cmd)
                    if current is None:
                        current = Recording(output, api.get_scene_static_data(), status,
                                            duration, interval, pool)
                        records.append(current)
                        probes.append(ObstacleLog(current.folder, current.name, pool))
                    probes[-1].observe(msg, "capture")
                    last_t = t
                    current.check()
                    current.push(msg, cameras, cmd)
                    if exit_after and current.finished:
                        break
        except KeyboardInterrupt:
            reason = "用户中止"
            raise
        finally:
            if current is not None:
                current.finish(reason)
            for item in records:
                item.check(wait=True)
            for probe in probes:
                probe.close()
    if not records:
        raise RuntimeError("没有收到有效仿真帧。")
    if any(item.failed for item in records):
        raise RuntimeError("部分数据写入失败，请查看本轮日志。")
    return [item.folder for item in records]
