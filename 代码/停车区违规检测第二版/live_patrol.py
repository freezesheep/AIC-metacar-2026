"""第二版单场巡检。--live 连接 MetaCar，另加 --submit 才发送违规编号。"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import closing
from datetime import datetime
import json
import math
from pathlib import Path
from queue import Queue, Full
from threading import Thread
from time import perf_counter


def _inputs(msg, images):
    # 与离线回放相同的字段和坐标系。SDK 已经解码为 BGR，按 id 配对。
    sample = msg.model_dump(mode="json", include={
        "scene_status": True, "main_vehicle": True, "pose_gnss": True,
        "sensor": {"ego_rgb_cams"},
    })
    cams = sample["sensor"]["ego_rgb_cams"]
    frames = {im.id: im.frame for im in images}
    ids = {cam["id"] for cam in cams}
    if (len(frames) != len(images) or len(ids) != len(cams)
            or not {"0", "1", "2", "3"} <= ids or set(frames) != ids):
        raise ValueError(f"相机缺帧或重复，收到 {list(frames)}")
    sample["images"] = []
    for cam in cams:
        key = cam["id"]
        frame = frames[key]
        h, w = cam["image_height"], cam["image_width"]
        if frame is None or frame.shape != (h, w, 3) or frame.dtype != "uint8" or min(h, w) <= 0:
            raise ValueError(f"相机 {key} 画面无效或尺寸不符")
        sample["images"].append(dict(id=key, height=h, width=w))
    return sample, frames


def _command(values):
    from metacar import GearMode, VehicleControl

    if not {"gear", "throttle", "brake", "steering"} <= values.keys():
        raise ValueError("控制输出缺少字段")
    command = VehicleControl(**values)
    if not (command.gear in (GearMode.DRIVE, GearMode.PARKING)
            and (command.gear == GearMode.DRIVE or command.throttle == 0)
            and 0 <= command.throttle <= 1 and 0 <= command.brake <= 1
            and -1 <= command.steering <= 1 and not (command.throttle and command.brake)):
        raise ValueError("控制输出无效")
    return command


def _hold(car):
    from metacar import GearMode, VehicleControl

    # 故障保护不换挡。平台低速保持用小制动力，避免大幅踩刹车。
    brake = 0.0 if car.gear == GearMode.PARKING else (0.02 if abs(car.speed) < .1 else .04)
    return VehicleControl(gear=car.gear, brake=brake)


def _summary(values):
    # 不记录全局路径、图像、完整栅格或检测列表。非有限值以 JSON null 表示。
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
            for k, v in values.items() if v is None or isinstance(v, (bool, int, float))
            or (isinstance(v, str) and len(v) <= 256)}


def _steering_lag(history, now, steering):
    """只统计近两秒能唯一匹配的非零转角，便于实跑对照。回显不是 SDK 确认。"""
    if not math.isfinite(now) or abs(steering) < .001:
        return None
    matches = [now-stamp for stamp, sent in history
               if 0 < now-stamp <= 2. and abs(steering-sent) <= .00051]
    return round(matches[0], 4) if len(matches) == 1 else None


class _Log:
    """文件慢时允许漏掉普通遥测，不把磁盘等待带进控制回路。"""
    def __init__(self, stream):
        self.stream = stream
        self.queue = Queue(maxsize=128)
        self.dropped = 0
        self.worker = Thread(target=self._write, name="patrol-log", daemon=True)
        self.worker.start()

    def _write(self):
        while (row := self.queue.get()) is not None:
            if self.stream is None:
                continue
            try:
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=self.stream, flush=True)
            except (TypeError, ValueError, OSError) as exc:
                self.dropped += 1
                print(f"巡检日志写入异常 {exc}", flush=True)
                if isinstance(exc, OSError):
                    self.stream = None

    def push(self, row):
        try:
            self.queue.put_nowait(row)
        except Full:
            self.dropped += 1

    def close(self, end):
        self.queue.put(dict(end, log_drops=self.dropped))
        self.queue.put(None)
        self.worker.join()


class _Session:
    def __init__(self, static, factory, device):
        ext = static.vla_extension
        self.regions = [r.model_dump(mode="json") for r in ext.regions] if ext else []
        self.factory, self.device = factory, device
        self.engine = self.scene = self.last_t = self.terminal = None
        self.front = None

    def _stale_front(self, frame, t, xy):
        # 停车时相同画面很常见。只有定位已移动且前视持续完全相同才暂停。
        from zlib import crc32

        digest = crc32(frame)
        if self.front is None or self.front[0] != digest:
            self.front = digest, t, xy
        return t - self.front[1] > .4 and math.dist(xy, self.front[2]) > .6

    def step(self, msg, images, row):
        car, pose, status = msg.main_vehicle, msg.pose_gnss, msg.scene_status
        t = status.used_time
        identity = status.sub_scene_name, car.id
        if self.scene is None:
            self.scene = identity
        if self.terminal:
            row["phase"] = self.terminal
            return _hold(car)
        if self.scene != identity or (self.last_t is not None and t < self.last_t):
            self.terminal = row["phase"] = "scene_changed"
            return _hold(car)
        if not all(math.isfinite(v) for v in (t, car.speed, car.brake, car.throttle,
                                              car.steering, pose.pos_x, pose.pos_y, pose.ori_z)):
            row["phase"] = "invalid_state"
            return _hold(car)
        if t < 0 or t == self.last_t:
            row["phase"] = "waiting_timestamp"
            row["duplicate_time"] = t == self.last_t
            return _hold(car)
        gap = t - self.last_t if self.last_t is not None else 0.
        self.last_t = t
        # 与局部规划清除停车许可的超时阈值一致，静止时稀采样可超过 0.5 s。
        if gap > .65:
            row.update(phase="time_gap", gap_s=gap)
            return _hold(car)
        try:
            sample, frames = _inputs(msg, images)
        except ValueError as exc:
            row.update(phase="missing_frame", reason=str(exc))
            return _hold(car)
        if self._stale_front(frames["0"], t, (pose.pos_x, pose.pos_y)):
            row["phase"] = "stale_front"
            return _hold(car)

        if self.engine is None:
            if not any(r["type"] in (0, 1) for r in self.regions):
                raise ValueError("未收到 VLA 停车区域")
            self.engine = self.factory(self.regions, device=self.device)
        result = self.engine.step(sample, frames)
        row.update(_summary(result), route=_summary(result["route"]), plan=_summary(result["plan"]))
        row["debug"] = _summary(result["plan"].get("debug", {}))
        matches = result["plan"].get("debug", {}).get("route_matches")
        if matches:
            row["debug"]["route_matches"] = matches
        row["guide_xy"] = result["route"].get("path_xy", [])[::6]
        if "vision" in result:
            row["vision"] = _summary(result["vision"])
        if "inspection" in result:
            row.update(inspection=result["inspection"], report=result["report"])
        # P 回显后仍继续同场观测，后方来车时由控制器决定是否重新挂 D 避让。
        return _command(result["command"])


def run(api, factory, log, device="cpu", *, submit=False, record_path=None, capture_dir=None):
    """api 已连接。一次运行只允许在最初的场景驾驶。"""
    from violations.report import Submission
    delivery = Submission() if submit else None
    session = _Session(api.get_scene_static_data(), factory, device)
    recorder = None
    if capture_dir is not None:
        from camera_log import CameraLog
        from functools import partial
        recorder = CameraLog(capture_dir, session.regions)
        session.factory = partial(factory, recorder=recorder)
    logger = _Log(log) if log is not None else None
    previous = sent_at = None
    steering_history = deque(maxlen=120)
    try:
        with closing(api.main_loop()) as stream:
            for msg, images in stream:
                start = perf_counter()
                car, pose, status = msg.main_vehicle, msg.pose_gnss, msg.scene_status
                row = _summary(dict(t=status.used_time, scene=status.sub_scene_name, x=pose.pos_x,
                                    y=pose.pos_y, yaw=pose.ori_z, speed_mps=car.speed, gear=car.gear.value,
                                    brake=car.brake, throttle=car.throttle, steering=car.steering))
                if previous is not None:
                    row.update(frame_wall_ms=round((start-previous)*1000, 2),
                               receive_gap_ms=round((start-sent_at)*1000, 2))
                previous = start
                try:
                    cmd = session.step(msg, images, row)
                    if ("plan" not in row and not row.get("duplicate_time")
                            and hasattr(session.engine, "invalidate")):
                        session.engine.invalidate()
                except Exception as exc:
                    # 推理或规划异常后状态可能已部分更新，当前场次不再自动起步。
                    session.terminal = "fault"
                    row.update(phase=session.terminal, reason=repr(exc)[:256])
                    cmd = _hold(car)
                    print(f"巡检中止，保持制动。{exc}", flush=True)
                # 编号与同帧 P 挡控制走同一个 SDK 调用。网络异常时不重复提交。
                send_start = perf_counter()
                sent = False
                if delivery is not None and "inspection" in row and session.terminal is None:
                    approved = bool(row.get("parked") and row["inspection"].get("safe_to_send")
                                    and row["plan"].get("park_allowed"))
                    sent = delivery.send(api, msg, cmd, row.get("report"), parked=approved)
                    row["delivery"] = _summary(delivery.record)
                if not sent:
                    api.set_vehicle_control(cmd)
                elif delivery is not None:
                    row["submission"] = delivery.record
                    print("编号提交调用", delivery.record["state"], delivery.record.get("ids"))
                sent_at = perf_counter()
                row["steering_lag_est_s"] = _steering_lag(steering_history, status.used_time, car.steering)
                steering_history.append((status.used_time, cmd.steering))
                row.update(command=cmd.model_dump(mode="json"), step_ms=round((sent_at-start)*1e3, 3),
                           send_ms=round((sent_at-send_start)*1e3, 3))
                if logger is not None:
                    logger.push(row)
    except Exception as exc:
        if logger is not None:
            logger.push({"event": "stream_error", "reason": repr(exc)[:256]})
        raise
    finally:
        if logger is not None:
            logger.close({"event": "stream_end", "phase": session.terminal, "last_t": session.last_t})
        record = dict(delivery=delivery.record if delivery is not None else dict(state="preview_only"))
        try:
            if session.engine is not None:
                mission=getattr(session.engine,"mission",None)
                if hasattr(session.engine, "snapshot"):
                    record["inspection"]=session.engine.snapshot()
                elif mission is not None:
                    record["inspection"]=mission.snapshot()
        finally:
            if session.engine is not None:
                session.engine.close()
            if recorder is not None:
                capture = record["capture"] = recorder.close()
                print(f"视觉存档 {capture['samples']} 组，{capture['png_files']} 张原图，"
                      f"跳过 {capture['dropped_samples']} 组。{capture['viewer'] or capture['folder']}", flush=True)
        if record_path is not None:
            record_path.write_text(json.dumps(record,ensure_ascii=False,allow_nan=False,indent=2),
                                   encoding="utf-8")


def runtime(vision):
    """连接之前加载识别模型和主网络。PyCharm 的 torch 模式若无 CUDA 则直接报错。"""
    from functools import partial
    from patrol.realtime import RealtimePatrol
    from violations.mission import Mission
    from violations.ocr.recognition import Recognizer
    from violations.reader import NumberReader

    reader_model = Recognizer()

    def inspection(regions):
        return Mission(regions, reader=NumberReader(recognizer=reader_model))

    return partial(RealtimePatrol, vision=vision, mission_factory=inspection)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--live", action="store_true", help="连接仿真并控制车辆，仅单场巡检")
    parser.add_argument("--submit", action="store_true", help="完成巡检并确认安全驻车后提交一次违规编号")
    parser.add_argument("--no-images", action="store_true", help="本次关闭四路相机和感知结果存档")
    parser.add_argument("--capture-root", type=Path, help="照片存档根目录，默认在 output/live 下按运行时间分组")
    parser.add_argument("--device", default="auto", choices=["auto", "torch", "cpu", "cuda"],
                        help="默认优先 PyTorch CUDA，torch 强制启用 GPU")
    args = parser.parse_args()
    if not args.live:
        parser.print_help()
        return
    from metacar import SceneAPI
    import cv2
    from pipeline import Perception

    output = Path(__file__).resolve().parent / "output" / "live"
    output.mkdir(parents=True, exist_ok=True)
    path = output / datetime.now().strftime("%Y%m%d_%H%M%S_%f.jsonl")
    capture_dir = None if args.no_images else (args.capture_root or output).resolve() / path.stem
    # 在连接前加载所有权重，防止模型初始化占用第一轮控制时间。
    cv2.setNumThreads(1)
    with closing(Perception(device=args.device)) as vision, path.open("x", encoding="utf-8") as log:
        factory = runtime(vision)
        device = vision.detector.device
        label = device
        if device == "torch":
            import torch
            label += " / " + torch.cuda.get_device_name(0)
        print(f"异步推理设备 {label}", flush=True)
        api = SceneAPI()
        print("启用一次提交" if args.submit else "仅预览编号，不提交", flush=True)
        if capture_dir is not None:
            print(f"四路原图及感知结果 {capture_dir}", flush=True)
        print(f"等待 MetaCar，巡检日志 {path}", flush=True)
        api.connect()
        run(api, factory, log, device, submit=args.submit,
            record_path=path.with_suffix(".submission.json"), capture_dir=capture_dir)


if __name__ == "__main__":
    main()
