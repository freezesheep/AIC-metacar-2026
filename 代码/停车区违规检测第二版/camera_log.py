"""保存参与第二版感知的原始 BGR 画面与同帧结果，磁盘工作只在后台执行。"""
import json
from pathlib import Path
from queue import Full, Queue
import shutil
from threading import Thread

import cv2


def _write_json(path, data):
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    path.write_text(text, encoding="utf-8")


class CameraLog:
    """单个视觉生产者和一个写盘线程。关闭前需先停止生产者。"""
    def __init__(self, folder, regions, *, capacity=10, reserve_bytes=2*1024**3):
        self.folder = Path(folder)
        self.regions = regions
        self.reserve = reserve_bytes
        self.queue = Queue(maxsize=capacity)
        self.error = None
        self.closed = False
        self.frames = self.images = self.dropped = 0
        self.throttled = 0
        self.load = (0., None)
        self.period = self.hold_until = 0.
        self.epoch = self.last_t = self.tail = None
        self.events = set()
        self.view = None
        self.sources = {}
        self.saved = {}
        self.worker = Thread(target=self._run, name="patrol-images", daemon=True)
        self.worker.start()

    def note_load(self, ratio, guard=None):
        """控制线程仅发布最新延迟相对软时限的比值，不等存档线程。"""
        self.load = ratio, guard

    def _keep(self, src, obs):
        ratio, guard = self.load
        # 接近软时限时约 5 组/秒，持续变慢时约 2.5 组/秒。负载下降后再保持
        # 半秒，避免每个新计划刚发布就恢复全部编码，随后又触发制动。
        target = .4 if ratio >= 1.25 else .2 if ratio >= .85 else 0.
        if src.epoch != self.epoch:
            self.epoch, self.period, self.last_t = src.epoch, 0., None
            self.events.clear()
        rising = target > self.period
        if target >= self.period or src.t >= self.hold_until:
            self.period, self.hold_until = target, src.t + .5
        events = set(obs.get("warnings", ()))
        if guard in ("stale_camera", "sensor_warning", "new_hazard", "crossing_alert", "off_path"):
            events.add(guard)
        if any(tr.get("motion") == "moving" for tr in obs.get("tracks", ())):
            events.add("moving")
        new_event = bool(events - self.events)
        self.events = events
        return (self.last_t is None or rising or new_event or
                src.t - self.last_t + 1e-6 >= self.period)

    def offer(self, src, frames, obs):
        # SDK 独立解码每张图，后续只读。即使队列满了也要记住该图的原始时刻，
        # 下次收到重复画面时能补存正确像素，不能误用更早的旧文件。
        if self.error or self.closed:
            self.dropped += 1
            return
        for key in frames:
            if key not in self.sources or key in obs.get("fresh_cameras", ()):
                self.sources[key] = (src.seq, src.t)
        item = src, frames, obs, self.sources.copy()
        # 限流前已更新各路真实来源。只保留最后一组候补，收尾时补写最后的现场。
        if not self._keep(src, obs):
            self.tail = item
            self.throttled += 1
            return
        self.tail = None
        try:
            self.queue.put_nowait(item)
            self.last_t = src.t
        except Full:
            self.dropped += 1

    def _save(self, src, frames, obs, sources):
        from camera_view import compact_entry
        if shutil.disk_usage(self.folder).free < self.reserve:
            raise OSError("剩余磁盘空间不足，已停止照片记录")
        images = []
        for i, info in enumerate(src.sample["images"]):
            key = str(info["id"])
            seq, stamp = sources[key]
            suffix = key if key.isascii() and key.isdecimal() else f"cam{i}"
            filename = f"frames/{seq:05d}_{suffix}.png"
            if self.saved.get(key) != seq:
                ok, image = cv2.imencode(".png", frames[key], [cv2.IMWRITE_PNG_COMPRESSION, 1])
                if not ok:
                    raise OSError(f"相机 {key} PNG 编码失败")
                (self.folder / filename).write_bytes(memoryview(image))
                self.saved[key] = seq
                self.images += 1
            images.append(dict(info, file=filename, source_seq=seq, source_t=stamp))

        # 原始标定和位姿保留在原有字段，main.py --run 可直接离线重放。
        sample = dict(src.sample, frame_seq=src.seq, images=images, perception=obs)
        _write_json(self.folder / "samples" / f"{src.seq:05d}.json", sample)
        self.frames += 1
        return compact_entry(dict(obs, seq=src.seq, t=src.t, images=images))

    def _fail(self, exc):
        if not self.error:
            self.error = repr(exc)[:256]
            print(f"视觉存档异常，车辆控制继续。{self.error}", flush=True)

    def _run(self):
        entries = []
        try:
            self.folder.mkdir(parents=True, exist_ok=False)
            (self.folder / "frames").mkdir()
            (self.folder / "samples").mkdir()
            _write_json(self.folder / "static.json", {"vla_extension": {"regions": self.regions}})
        except Exception as exc:
            self._fail(exc)
        while (item := self.queue.get()) is not None:
            if self.error:
                self.dropped += 1
                continue
            try:
                entries.append(self._save(*item))
            except Exception as exc:
                self.dropped += 1
                self._fail(exc)
        if entries:
            try:
                from camera_view import write_view
                write_view(self.folder, entries)
                self.view = str(self.folder / "index.html")
            except Exception as exc:
                self._fail(exc)

    def close(self):
        if not self.closed:
            self.closed = True
            if self.tail is not None:
                self.queue.put(self.tail)
                self.tail = None
                self.throttled -= 1
            self.queue.put(None)
            self.worker.join()
        return dict(folder=str(self.folder), viewer=self.view, samples=self.frames,
                    png_files=self.images, dropped_samples=self.dropped + self.throttled,
                    throttled_samples=self.throttled, error=self.error)
