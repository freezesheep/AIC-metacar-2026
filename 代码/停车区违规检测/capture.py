"""静止和短程采样共用有界写盘队列。采样与控制分开，单个后台线程按序落盘。"""

from __future__ import annotations

import csv
import hashlib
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

import config
from platform_api import Standstill, observation

log = logging.getLogger(__name__)


def write_json(path: Path, data: dict) -> None:
    # 先完整写入再替换，回放不会读到半个 JSON。
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    tmp.replace(path)


def save_sample(folder: Path, index: int, sample, images) -> None:
    sample["images"] = []
    expected = {cam["id"]: cam for cam in sample["sensor"]["ego_rgb_cams"]}
    for number, camera in enumerate(images):
        entry = {"id": camera.id, "file": None}
        sample["images"].append(entry)
        # 相机 ID 可以含中文、冒号或路径分隔符，只作为元数据。
        target = folder / "frames" / f"{index:05d}_{number:02d}.png"
        frame = camera.frame
        info = expected.pop(camera.id, None)
        if (
            not isinstance(frame, np.ndarray)
            or frame.size == 0
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
        ):
            entry["warning"] = "图像为空或解码失败"
            continue
        h, w = frame.shape[:2]
        if info is None:
            entry["warning"] = "缺少对应标定或相机编号重复"
        elif (w, h) != (info["image_width"], info["image_height"]):
            entry["warning"] = "图像尺寸与标定不符"
        try:
            ok, buffer = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise ValueError("无法编码 PNG")
        except (cv2.error, ValueError) as exc:
            entry["warning"] = f"编码失败 {exc}"
            continue
        raw = buffer.tobytes()
        target.write_bytes(raw)
        entry.update(file=target.relative_to(folder).as_posix(), width=w, height=h,
                     sha256=hashlib.sha256(raw).hexdigest())
    for camera_id in expected:
        sample["images"].append({"id": camera_id, "file": None, "warning": "本帧缺图"})
    write_json(folder / "samples" / f"{index:05d}.json", sample)


class Recording:
    """一次场景尝试对应一个目录。仿真时间回退或子场景变化时开启新记录。"""

    def __init__(self, output, static, status, duration, interval, pool, *, survey=None, patrol=None):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.folder = output / stamp
        # 连续换场可能读到相同的系统时间，独占创建目录，禁止混写两轮原图。
        suffix = 0
        while True:
            try:
                self.folder.mkdir(parents=True)
                break
            except FileExistsError:
                suffix += 1
                self.folder = output / f"{stamp}_{suffix:04d}"
        (self.folder / "samples").mkdir()
        (self.folder / "frames").mkdir()
        self.start = status.used_time
        self.name = status.sub_scene_name
        self.duration, self.interval = duration, interval
        self.next_t = self.start
        self.count = self.skipped = self.received = 0
        self.pool = pool
        self.jobs = deque()
        self.finished = False
        self.failed = False
        self.controls = []
        self.park_request_s = self.park_echo_s = None
        self.survey = survey
        self.patrol = patrol
        self.next_station = 0.0
        self.phase = None
        self.mode = "patrol" if patrol else "survey" if survey is not None else "capture"
        self.metadata = {
            "format": 1,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "python": platform.python_version(),
            "metacar": metacar.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "duration_s": duration,
            "interval_s": interval,
            "scene": self.name,
            "start_s": self.start,
            "sub_scenes": [s.model_dump(mode="json") for s in static.sub_scenes],
            "vla_extension": json.loads(static.vla_extension.model_dump_json()),
        }
        self.metadata.update(mode=self.mode, project="parking-inspection")
        if survey is not None:
            self.metadata["survey"] = survey.settings()
        if math.isfinite(status.time_limit):
            self.metadata["time_limit_s"] = status.time_limit
        write_json(self.folder / "static.json", self.metadata)
        log.info("开始采集 %s  |  %s", self.name, self.folder)

    def check(self, wait=False):
        while self.jobs and (wait or self.jobs[0].done()):
            try:
                self.jobs.popleft().result()
            except Exception:
                self.failed = True
                log.exception("写入采样或生成回放失败，继续保持驻车")

    def push(self, message, images, command, *, final_reason=None):
        self.check()
        if self.finished:
            return
        t = message.scene_status.used_time
        self.received += 1
        car, pose = message.main_vehicle, message.pose_gnss
        extra = self.survey.telemetry() if self.survey else {}
        self.controls.append(
            (
                t,
                pose.pos_x,
                pose.pos_y,
                car.speed,
                car.gear.name,
                car.brake,
                command.gear.name,
                command.throttle,
                command.brake,
                command.steering,
                pose.ori_z,
                *extra.values(),
            )
        )
        if command.gear == metacar.GearMode.PARKING and self.park_request_s is None:
            self.park_request_s = t
            log.info("请求 P 挡，t=%.3f s，实测纵速 %+.3f m/s", t, car.speed)
        if (car.gear == metacar.GearMode.PARKING and self.park_echo_s is None
                and (not self.survey or self.survey.parked)):
            self.park_echo_s = t
            log.info("P 挡已回显，t=%.3f s", t)
        end = final_reason is not None or (
            self.mode == "capture" and t + 1e-6 >= self.start + self.duration
        )
        due = t + 1e-6 >= self.next_t
        if self.survey:
            # 车速改变时按前移距离触发。低速、停留和制动开始时补拍。
            step = getattr(self.survey, "sample_spacing", config.SURVEY_SPACING_M)
            if step < config.SURVEY_SPACING_M and self.next_station > self.survey.station + step:
                self.next_station = self.survey.station
            due |= self.survey.station >= self.next_station
            due |= self.phase != self.survey.stage and self.survey.reason is not None
        if due or end:
            # SDK 每帧解码到独立数组。队列有上限，确保磁盘慢时也能及时回控制。
            if len(self.jobs) < config.MAX_PENDING or end:
                sample = observation(message)
                sample["command"] = command.model_dump(mode="json")
                if self.survey:
                    sample["survey"] = extra
                    self.phase = self.survey.stage
                    if self.survey.station >= self.next_station:
                        self.next_station = (math.floor(self.survey.station / step) + 1) * step
                self.jobs.append(self.pool.submit(self._save, self.count, sample, tuple(images)))
                self.count += 1
                n = math.floor((t - self.start + 1e-6) / self.interval) + 1
                self.next_t = t + self.interval if self.survey else self.start + n * self.interval
            else:
                self.skipped += 1
        if end:
            self.finish(final_reason or "采样窗口结束")

    def _save(self, index, sample, images):
        save_sample(self.folder, index, sample, images)
        if self.patrol:
            self.patrol.observe(self.folder, sample, {im.id: im.frame for im in images}, live=True)

    def finish(self, reason):
        if self.finished:
            return
        self.finished = True
        info = {
            "reason": reason,
            "received": self.received,
            "queued": self.count,
            "busy_frames": self.skipped,
            "park_request_s": self.park_request_s,
            "park_echo_s": self.park_echo_s,
        }
        if self.survey:
            info["survey"] = self.survey.result()
        self.jobs.append(self.pool.submit(self._report, info))

    def _report(self, info):
        with (self.folder / "controls.csv").open("w", encoding="utf-8-sig", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(
                (
                    "t_s",
                    "x_m",
                    "y_m",
                    "speed_mps",
                    "gear_echo",
                    "brake_echo",
                    "gear_cmd",
                    "throttle_cmd",
                    "brake_cmd",
                    "steering_cmd",
                    "yaw_deg",
                    *(self.survey.telemetry().keys() if self.survey else ()),
                )
            )
            writer.writerows(self.controls)
        self.controls.clear()
        write_json(self.folder / "recording.json", info)
        from replay import build_report, read_samples

        if self.patrol:
            self.patrol.finish(self.folder, self.metadata, list(read_samples(self.folder, verify=False)))
        summary = build_report(self.folder, verify=True)
        log.info(
            "已记录 %d 组样本、%d 张图，回放 %s",
            summary["samples"],
            summary["images"],
            self.folder / "index.html",
        )
        if summary["warnings"]:
            log.warning("采样有 %d 条提示，详见 summary.json", len(summary["warnings"]))


def record(api, *, output: Path, duration: float, interval: float, exit_after=False):
    """使用已连接的 SceneAPI。默认在采完后继续逐帧驻车，直到训练端结束。"""
    if not all(math.isfinite(v) and v > 0 for v in (duration, interval)):
        raise ValueError("采样时间和间隔必须为有限正数。")
    static = api.get_scene_static_data()
    if static.vla_extension is None:
        raise ValueError("未检测到 VLA 扩展，请在训练端选择停车区违规检测。")
    ext = static.vla_extension
    log.info(
        "连接成功，建筑 %d，区域 %d。仅采集，控制全程零油门，不提交答案。",
        len(ext.buildings),
        len(ext.regions),
    )
    records = []
    current = last_t = None
    hold = Standstill()
    reason = "训练结束或连接中断"
    invalid = False
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="capture") as pool:
        try:
            with closing(api.main_loop()) as frames:
                for message, cameras in frames:
                    status = message.scene_status
                    t = status.used_time
                    valid = math.isfinite(t) and t >= 0
                    changed = valid and (
                        current is None
                        or status.sub_scene_name != current.name
                        or t < last_t - 1e-6
                    )
                    if changed:
                        hold = Standstill()
                    command = hold.update(message)
                    api.set_vehicle_control(command)
                    if not valid:
                        if not invalid:
                            log.warning("仿真时间无效，保持车辆静止并跳过采样")
                        invalid = True
                        continue
                    invalid = False
                    if changed:
                        if current is not None:
                            current.finish("子场景切换或重新开始")
                        current = Recording(output, api.get_scene_static_data(), status, duration, interval, pool)
                        records.append(current)
                    last_t = t
                    current.push(message, cameras, command)
                    if exit_after and current.finished:
                        break
        except KeyboardInterrupt:
            reason = "用户停止"
            raise
        finally:
            if current is not None:
                current.finish(reason)
            for item in records:
                item.check(wait=True)
    if not records:
        raise RuntimeError("未收到有效的仿真帧，没有生成样本。")
    if any(item.failed for item in records):
        raise RuntimeError("采集有写入错误，请查看本次日志。")
    return [item.folder for item in records]
