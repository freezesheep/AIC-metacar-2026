"""巡检和离线回放共用同一套按帧建图、车号识别与违规判定。此模块不发送答案。"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

import config
from capture import write_json
from detection.identification import associate, candidates, recognize
from detection.positions import PositionMap
from detection.result import complete_ids
from parking_map import SiteMap
from perception.camera import Camera
from perception.sticker import Reader
from replay import digest, read_samples, require_project


def task_vehicles(cars, hits):
    """静止候选超过任务车数量时，综合贴纸证据与近景复现筛选，不要求已读清编号。"""
    times = [set() for _ in cars]
    for hit in hits:
        i = associate(hit, cars)
        if i is not None and not hit.get("clipped"):
            times[i].add(hit["time_s"])
    for car, observed in zip(cars, times):
        car["label_times"] = len(observed)
    if len(cars) <= len(config.STICKER_IDS):
        return cars
    ranked = sorted(cars, key=lambda c: (min(c["label_times"], 2), c["static_times"],
                                         c["static_span_s"]), reverse=True)
    return sorted(ranked[:len(config.STICKER_IDS)], key=lambda c: c["center"])


class Scan:
    """仅由单个采样线程写入，识别线程使用独立快照。"""

    def __init__(self, regions):
        from perception.slot_map import SlotMap

        self.regions = regions
        self.positions = PositionMap(regions)
        self.parking = SlotMap(regions)
        self.seen = set()
        self.hits = []
        self.images = 0
        self.cameras = Counter()

    def observe(self, sample, source, image):
        key = source["sha256"]
        self.images += 1
        if key in self.seen:
            return
        self.seen.add(key)
        info = next((s for s in sample["sensor"]["ego_rgb_cams"] if s["id"] == source["id"]), None)
        if info is None:
            raise ValueError("相机缺少对应标定")
        camera = Camera(info, sample["pose_gnss"], image.shape)
        t = sample["scene_status"]["used_time"]
        file = source["file"]
        self.cameras[camera.id] += 1
        self.positions.observe(image, camera, file, t)
        self.parking.observe(image, camera, t)
        self.hits.extend(candidates(image, camera, file, t))

    def snapshot(self, samples):
        if not samples or not self.seen:
            raise ValueError("没有通过校验的相机图像，无法识别车辆")
        missing = sum(len({c["id"] for c in s["sensor"]["ego_rgb_cams"]} -
                          {im["id"] for im in s["images"] if im["file"] and not im.get("warning")})
                      for s in samples)
        groups = {tuple(i["sha256"] for i in s["images"] if i["file"] and not i.get("warning"))
                  for s in samples}
        stationary = self.positions.vehicles()
        cars = task_vehicles(stationary, self.hits)
        slots = self.parking.slots()
        stats = dict(groups=len(samples), images=self.images, unique_images=len(self.seen),
                     cameras=dict(self.cameras), patches=len(self.hits), bad_images=missing,
                     geometry=dict(self.positions.stats, task_vehicles=len(cars)),
                     parking=dict(self.parking.stats))
        return dict(stats=stats, markers=cars, slots=slots, hits=list(self.hits),
                    distinct_frames=len(groups - {()}), end_s=samples[-1]["scene_status"]["used_time"])


def recognize_all(folder, hits, cars, reader=None, *, quick=False):
    if not cars:
        return

    @lru_cache(maxsize=12)
    def load(file):
        image = cv2.imdecode(np.frombuffer((folder/file).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"无法读取 {file}")
        return image

    recognize(hits, cars, load, reader or Reader(), quick=quick)
    load.cache_clear()


def analyze(folder, regions, snapshot, reader=None):
    """按本轮已判违规车辆数拟报，区分确认、推断和猜选。None 不能当成空答案。"""
    from detection.footprint import estimate

    cars, slots, stats = snapshot["markers"], snapshot["slots"], snapshot["stats"]
    recognize_all(folder, snapshot.pop("hits"), cars, reader)
    for car in cars:
        car.update(estimate(car, regions, slots))
        car.pop("silhouettes", None)
    stats.update(confirmed=sum(bool(c["report_id"]) for c in cars),
                 candidates=sum(bool(c["candidate"]) for c in cars),
                 zones=dict(Counter(c["zone"] for c in cars)),
                 decisions=dict(Counter(c["status"] for c in cars)))
    warnings = []
    if stats["bad_images"]:
        warnings.append(f'{stats["bad_images"]} 张图缺失或未通过校验，部分区域可能漏检。')
    if not cars:
        warnings.append("未得到可靠的多帧定位，不能据此判断场内无车。")
    if stats["confirmed"] < len(cars):
        warnings.append(f'有 {len(cars)-stats["confirmed"]} 辆车的编号未通过最终复核，详见逐车证据。')
    if stats["zones"].get("待确认"):
        warnings.append("部分车位于区域外、边界附近或重叠区域。")
    for car in cars:
        if car["status"] == "uncertain":
            warnings.append(car["mark"] + " 待核：" + "、".join(car["reasons"]))
        if car["status"] == "violation" and not car["report_id"]:
            warnings.append(car["mark"] + " 违规但编号证据不足。")
    stats["violation_count"] = stats["decisions"].get("violation", 0)
    ids, proof, fallback = complete_ids(cars, stats)
    if proof:
        snapshot["exclusion"] = proof
    if fallback:
        snapshot["fallback"] = fallback
        if fallback["guessed_ids"]:
            warnings.append("证据不足，按违规数量猜选 " + "、".join(fallback["guessed_ids"]) + "。")
    # 全部车辆明确正常、有效图像覆盖完整时，才允许上层在完成巡检后提交空列表。
    empty = (cars and not stats["bad_images"] and
             all(m["status"] == "normal" and m["report_id"] in config.STICKER_IDS for m in cars))
    snapshot.update(stage="detect", answer=ids if ids or empty else None, map_warnings=warnings)
    return snapshot


def report(folder, regions, samples, result):
    site = SiteMap(regions, samples, result)
    svg = site.svg(samples[-1])
    template = Path(__file__).with_name("detect_viewer.html").read_text(encoding="utf-8")
    data = json.dumps(result, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    write_json(folder / "detect.json", result)
    (folder / "detect.svg").write_text(svg, encoding="utf-8")
    (folder / "detect.html").write_text(template.replace("/*DATA*/", data), encoding="utf-8")


def detect(folder):
    """从原始采样重新计算，不把历史小地图、识别数据或人工记录作为输入。"""
    folder = Path(folder).resolve()
    start = perf_counter()
    meta = require_project(folder)
    scanner = Scan(meta["vla_extension"]["regions"])
    samples = list(read_samples(folder, on_image=scanner.observe))
    result = analyze(folder, scanner.regions, scanner.snapshot(samples))
    result["stats"]["processing_s"] = round(perf_counter()-start, 2)
    result["input_sha256"] = digest(meta, samples)
    report(folder, scanner.regions, samples, result)
    return result
