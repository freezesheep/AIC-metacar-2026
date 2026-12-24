"""正式模式的视觉工作线程与单次提交。仅 run 模式创建此控制器。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import logging
import math
from time import perf_counter

import shapely
from metacar import GearMode

import config
from capture import write_json
from detect import Scan, analyze, recognize_all, report
from detection.result import make_payload
from perception.sticker import Reader
from replay import digest

log = logging.getLogger("parking.run")
TIMEOUT_STOP = "临近巡检时限"


class RunReader(Reader):
    """同一场景的预读和终读常有相同的 OCR 输入。仅缓存模型读数，不增加票数。"""

    def __init__(self):
        super().__init__()
        self.cache = {}

    def _text(self, frame, detect):
        key = (detect, frame.shape, hashlib.blake2b(frame.tobytes(), digest_size=16).digest())
        if key not in self.cache:
            self.cache[key] = super()._text(frame, detect)
        return self.cache[key]


class NumberCheck:
    """沿途快速读号，只控制是否需要再拍。最终判定重新使用全部去重原图。"""

    def __init__(self, feedback, folder, reader, pool):
        self.feedback, self.folder, self.reader, self.pool = feedback, folder, reader, pool
        self.zones = [shape for region, shape in feedback.positions.zones if region["type"] == 1]
        self.checked = ()
        self.job = self.snapshot = None
        self.last_count = 0
        self.disabled = False

    def _read(self, centers, hits):
        # 所有车都参与射线归属，避免把同一视线上的停车区车号挂到禁停车。
        cars = [dict(center=xy) for xy in centers]
        recognize_all(self.folder, hits, cars, self.reader, quick=True)
        return tuple(c["center"] for c in cars if c["report_id"])

    def update(self, hits):
        snapshot = self.feedback.sightings
        updated = snapshot is not self.snapshot
        if self.job is not None and self.job.done():
            try:
                self.checked = self.job.result()
            except Exception:
                log.exception("沿途快速读号失败，保留补拍，最终使用全部原图复核")
                self.disabled = True
                self.checked = ()
            self.job = None
            updated = True
        if not updated:
            return
        self.snapshot = snapshot
        centers = snapshot[1]
        stable = self.feedback.positions.reviewable
        targets = [xy for xy in centers if (stable is None or xy in stable)
                   and any(shapely.contains_xy(zone, *xy) for zone in self.zones)]
        self.feedback.set_pending(xy for xy in targets
                                  if not any(math.dist(xy, done) < 1.4 for done in self.checked))
        # 只保留一个运行中的任务，与预读和终读共用同一个串行 OCR 线程和缓存。
        if not targets or self.job is not None or self.disabled or len(hits) == self.last_count:
            return
        # Scan 的候选框已统一筛选，避免终读又把快读排除的小框当成有效票。
        visible = tuple(hits)
        self.last_count = len(hits)
        if visible:
            self.job = self.pool.submit(self._read, centers, visible)


class Inspection:
    """单连接只执行一轮。保存线程建图，OCR 线程读快照，控制线程唯一有权发控制。"""

    def __init__(self, reader, pool):
        self.reader, self.pool = reader, pool
        self.preview = self.final = None
        self.attempted = False
        self.blocked = None
        self.folder = None
        self.samples = []
        self.vision_s = 0.

    def bind(self, patrol, folder):
        self.folder = folder
        self.scan = Scan(patrol.regions)
        self.feedback = patrol.feedback
        self.scan.positions = self.feedback.positions
        self.check = NumberCheck(self.feedback, folder, self.reader, self.pool)

    def observe(self, folder, sample, images, *, live=False):
        start = perf_counter()
        for im in sample["images"]:
            if im["file"] and not im.get("warning"):
                self.scan.observe(sample, im, images[im["id"]])
        self.feedback.publish(sample)
        self.samples.append(sample)
        self.vision_s += perf_counter()-start
        status = sample["scene_status"]
        left = status["time_limit"]-status["used_time"]
        # 接近时限时可使用独立预读快照，和终读遵循同一套按违规数量补齐的规则。
        if self.preview is None:
            if (sample["survey"]["progress_m"] >= .90*self.feedback.arc[-1]
                    or left <= config.RESERVE_S+10 or len(self.check.checked) == len(config.STICKER_IDS)):
                self.preview = self._schedule(self.samples)
            else:
                self.check.update(self.scan.hits)
        elif self.preview.done() and self.preview.exception() is None:
            result = self.preview.result()
            cars = result["markers"]
            # 只有全部车唯一读号且车位判定明确，才能提前停止。猜选和远景提示不触发。
            self.feedback.solved = (len(cars) == len(config.STICKER_IDS)
                                    and {c["report_id"] for c in cars} == config.STICKER_IDS
                                    and all(c["status"] in ("normal", "violation") for c in cars)
                                    and not result["stats"]["bad_images"] and not result.get("fallback"))
            if not self.feedback.solved:
                self.check.update(self.scan.hits)

    def _schedule(self, samples):
        snapshot = self.scan.snapshot(samples)
        return self.pool.submit(self._analyze, snapshot)

    def _analyze(self, snapshot):
        start = perf_counter()
        result = analyze(self.folder, self.scan.regions, snapshot, self.reader)
        result["stats"]["ocr_geometry_s"] = round(perf_counter()-start, 3)
        geometry = result["stats"]["geometry"]
        log.info("移动观测 %d 帧，暂未确认静止的候选 %d 个，已判违规 %d 辆",
                 geometry["moving_views"], geometry["transient"], result["stats"]["violation_count"])
        if proof := result.get("exclusion"):
            log.info("排除法核对，已定号 %s，未定号的 %s 均违规，对应编号集合 %s",
                     proof["identified"], proof["unresolved_marks"], proof["inferred_ids"])
        if fallback := result.get("fallback"):
            log.warning("按违规数量补齐 %s，其中证据不足的猜选编号 %s",
                        fallback["added_ids"], fallback["guessed_ids"])
        log.info("视觉快照至 %.2f s，定位 %d 辆，恢复 %d 个车位，拟报 %s",
                 result["end_s"], len(result["markers"]), len(result["slots"]), result["answer"])
        return result

    def finish(self, folder, meta, samples):
        # 运行在 Recording 的保存线程。控制线程不等待写报告或构建 HTML。
        if len(samples) != len(self.samples):
            raise RuntimeError("采样序列不完整")
        self.final = self._schedule(samples)
        result = self.final.result()
        elapsed = self.vision_s + result["stats"]["ocr_geometry_s"]
        if self.preview and self.preview.exception() is None:
            elapsed += self.preview.result()["stats"]["ocr_geometry_s"]
        result["stats"]["processing_s"] = round(elapsed, 2)
        route_info = self.feedback.outcome()
        write_json(folder / "route.json", route_info)
        result.update(input_sha256=digest(meta, samples), route=self.feedback.points[:, :2].tolist(),
                      route_m=route_info["planned_m"], adjustments=route_info["adjustments"],
                      retakes=route_info["retakes"])
        log.info("本轮安排 %d 个补拍窗口。最终逐车复核：%s", len(result["retakes"]),
                 "，".join(f'{c["mark"]} {c["report_id"] or "待核"}（{c["id_reason"]}）'
                         for c in result["markers"]))
        report(folder, self.scan.regions, samples, result)
        log.info("逐车判定及原图 %s", folder / "detect.html")

    def cancel(self, reason):
        if self.attempted or self.blocked:
            return
        self.blocked = reason
        log.warning("不提交。%s", reason)
        if self.folder:
            write_json(self.folder / "submission.json", dict(state="not_sent", reason=reason))

    def _ready(self, time_left):
        if self.final and self.final.done():
            return self.final, "final"
        if time_left <= 1.5 and self.preview and self.preview.done():
            return self.preview, "preview"
        return None, None

    def send_if_ready(self, api, msg, command, rec):
        """返回 True 表示该帧的控制已随答案发出。发送异常也不会重试。"""
        if self.attempted or self.blocked:
            return False
        if rec.failed or (self.folder / "STOP").exists():
            self.cancel("发现 STOP 或采样失败")
            return False
        status = msg.scene_status
        left = status.time_limit-status.used_time
        if (not math.isfinite(left) or left <= 0 or not math.isfinite(msg.main_vehicle.speed)
                or status.sub_scene_name != rec.name):
            self.cancel("场景、时限或车况无效")
            return False
        outcome = rec.survey.result()
        if not outcome["completed"] and outcome["reason"] != TIMEOUT_STOP:
            self.cancel(outcome["reason"] or "未完成巡检")
            return False
        if (not outcome["parked"] or msg.main_vehicle.gear != GearMode.PARKING
                or command.gear != GearMode.PARKING or abs(msg.main_vehicle.speed) > config.QUIET_SPEED_MPS):
            return False
        job, source = self._ready(left)
        if job is None:
            return False
        if job.exception() is not None:
            self.cancel("视觉处理失败")
            return False
        result = job.result()
        ids = result["answer"]
        # 终读和时限内最后一份可用预读都按该快照实际发现的违规数量提交。
        if source == "preview" and not ids:
            return False
        if ids is None:
            self.cancel("识别或违规判定证据不足，不能以空列表代替")
            return False
        if not ids and (not outcome["completed"] or rec.skipped or not result["markers"]
                        or result["stats"]["bad_images"] or len(result["stats"]["cameras"]) < 4
                        or any(c["status"] != "normal" or c["report_id"] not in config.STICKER_IDS
                               for c in result["markers"])):
            self.cancel("巡检或复核不完整，不能确认零违规")
            return False
        if result["end_s"] > status.used_time+1e-6 or result["distinct_frames"] < 2:
            self.cancel("采样时间或独立帧数异常")
            return False
        try:
            payload = make_payload(ids)
        except ValueError as exc:
            self.cancel(str(exc))
            return False
        ids = list(payload.parking_result.violating_sticker_ids)
        record = dict(state="sending", scene=rec.name, time_s=status.used_time, remaining_s=left,
                      source=source, sample_end_s=result["end_s"], ids=ids,
                      payload=payload.model_dump(mode="json", by_alias=True, exclude_none=True),
                      observations=[{k: c[k] for k in ("mark", "center", "report_id", "id_reason",
                                                       "status", "reasons")} for c in result["markers"]])
        for key in ("exclusion", "fallback"):
            if key in result:
                record[key] = result[key]
        record["violation_count"] = sum(c["status"] == "violation" for c in result["markers"])
        path = self.folder / "submission.json"
        write_json(path, record)
        self.attempted = True
        try:
            api.set_vehicle_control(command, vla_extension=payload)
        except Exception:
            record["state"] = "delivery_unknown"
            write_json(path, record)
            raise
        record["state"] = "sent"
        write_json(path, record)
        log.info("t=%.3f s，已发送一次违规编号 %s，平台得分以训练端为准。", status.used_time, ids)
        return True


def run_task(api, output, reader):
    from survey import run_survey

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocr") as pool:
        mission = Inspection(reader, pool)
        try:
            return run_survey(api, output, loop=True, mission=mission)
        finally:
            if mission.folder:
                mission.cancel("场景结束或连接中断，未到达可提交状态")
