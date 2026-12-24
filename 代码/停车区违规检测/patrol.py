"""按本轮场地和障碍选择巡检路线。坐标建图在采样线程完成，读号留到停车后。"""
from __future__ import annotations

import logging
import math
from pathlib import Path

import cv2
import numpy as np
from shapely import Point

from capture import write_json
from detection.tracking import Tracker, locate, read_numbers
from navigation.feedback import Feedback
from navigation.coverage import plan_inspection
from navigation.settings import PARKED_RADIUS_M
from navigation.site import region_shape
from parking_map import SiteMap
from perception.sticker import Reader
from perception.surface import grid_patch
from replay import build_report, digest, read_samples, require_project

log = logging.getLogger(__name__)


def decode(folder, name):
    data = np.frombuffer((folder / name).read_bytes(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"图像不可读 {name}")
    return image


class Patrol:
    def __init__(self, extension, first, images):
        self.regions = [r for r in extension["regions"] if r["type"] in (0, 1)]
        if {r["type"] for r in self.regions} != {0, 1}:
            raise ValueError("巡检需要本轮停车区和禁停区的公开边界")
        buildings = extension.get("buildings", [])
        self.keep_out = list(buildings)
        fixed = [list(region_shape(b).exterior.coords) for b in buildings]
        self.feedback = Feedback(self.regions, fixed)
        # 只把真实占用当作障碍。银车的去向在首帧还不确定，先检查接入段，之后逐帧预测。
        opening = self.feedback.traffic.tracker.observe(first, images)
        obstacles = fixed.copy()
        targets, temporary = [], []
        for obj in opening:
            shape = list(Point(obj.x, obj.y).buffer(obj.radius).exterior.coords)
            if obj.kind == "vehicle" or obj.moving:
                temporary.append(shape)
            else:
                obstacles.append(shape)
                if obj.kind == "parked":
                    targets.append((obj.x, obj.y))
        for hit in locate(first, images):
            xy = tuple(hit["center"])
            if hit["coarse"] or any(math.dist(xy, (obj.x, obj.y)) < 2.5 for obj in opening):
                continue
            if hit.get("box") and grid_patch(images[hit["camera"]], hit["box"]):
                continue
            targets.append(xy)
            obstacles.append(list(Point(xy).buffer(PARKED_RADIUS_M).exterior.coords))
        self.path, self.feedback.plan = plan_inspection(
            self.regions, first, obstacles, targets=targets, temporary=temporary,
            alternatives=self.feedback.alternatives)
        self.route = [p[:2] for p in self.path]
        self.length = sum(map(math.dist, self.route, self.route[1:]))
        self.tracker = Tracker(self.regions)
        self.history = []

    def _markers(self):
        """巡检地图、离线试算和正式检测共用静止目标，保留每车最多六个独立时刻读号。"""
        markers = []
        for i, car in enumerate(self.feedback.positions.vehicles(), 1):
            views = {}
            for v in car["views"]:
                views.setdefault(v["time_s"], v.copy())
                if len(views) == 6:
                    break
            markers.append(dict(mark=f"T{i:02d}", center=car["center"], zone=car["zone"],
                                region_id=car["region_id"], sightings=car["sightings"],
                                coarse=False, sticker=None, views=list(views.values())))
        return markers

    def observe(self, folder, sample, images, *, live=False):
        self.tracker.observe(sample, images, positions=self.feedback.positions)
        if live:
            self.feedback.publish(sample)
        self.history.append({"pose_gnss": sample["pose_gnss"], "main_vehicle": sample["main_vehicle"]})
        if live and len(self.history) % 10 == 1:
            # 仅采样工作线程读写 Tracker。控制帧不会等待绘图或识别。
            result = dict(route=self.feedback.points[:, :2].tolist(), markers=self._markers())
            site = SiteMap(self.regions, self.history, result)
            try:
                (folder / "map.svg").write_text(site.svg(sample), encoding="utf8")
            except OSError as exc:
                log.warning("小地图暂时无法刷新，原图继续保存。%s", exc)

    def finish(self, folder, meta, samples):
        if hasattr(self.feedback, "points"):
            outcome = self.feedback.outcome()
            write_json(folder / "route.json", outcome)
            self.route = self.feedback.points[:, :2].tolist()
            self.length = outcome["planned_m"]
        markers = self._markers()
        warnings = []
        if not self.tracker.frames:
            warnings.append("没有有效画面，无法估计车辆位置。")
        elif not markers:
            warnings.append("未形成稳定的车辆观测，区域内车辆数量未知。")
        try:
            read_numbers(markers, Reader(), lambda name: decode(folder, name))
        except (OSError, RuntimeError, ValueError, ImportError, cv2.error) as exc:
            warnings.append(f"识别未完成，编号待确认。{exc}")
            for m in markers:
                m["sticker"] = None
        report = dict(input_sha256=digest(meta, samples), route=self.route,
                      route_m=round(self.length, 2), markers=markers,
                      distinct_frames=self.tracker.frames, repeated_frames=self.tracker.duplicates,
                      map_warnings=warnings)
        write_json(folder / "plan.json", report)
        log.info("巡检路线 %.1f m，近景目标 %d，远景提示 %d，确认编号 %d。",
                 self.length, sum(not m["coarse"] for m in markers),
                 sum(m["coarse"] for m in markers), sum(bool(m["sticker"]) for m in markers))
        return report


def offline_plan(folder: Path):
    meta = require_project(folder)
    samples = list(read_samples(folder))
    if not samples:
        raise ValueError("本轮没有采样记录")
    patrol = None
    for sample in samples:
        images = {f["id"]: decode(folder, f["file"]) for f in sample["images"]
                  if f["file"] and not f.get("warning")}
        if patrol is None:
            patrol = Patrol(meta["vla_extension"], sample, images)
        patrol.observe(folder, sample, images)
    result = patrol.finish(folder, meta, samples)
    build_report(folder)
    return result


def begin_loop(static, msg, images):
    from control.loop_drive import LoopDrive
    from platform_api import observation

    # 入口只检查公开数据，停车区与禁停区由 Patrol 统一校验。
    if static.vla_extension is None:
        raise ValueError("未收到停车区域所在的 VLA 扩展")
    ext = static.vla_extension.model_dump(mode="json")
    patrol = Patrol(ext, observation(msg), {f.id: f.frame for f in images})
    drive = LoopDrive(msg, patrol.path, patrol.keep_out)
    drive.enable_feedback(patrol.feedback, msg)
    log.info("本轮巡检选路 %s", patrol.feedback.plan)
    return drive, patrol

