"""静止检查 MetaCar 公开模型的实际内容。与巡检、检测和答题流程相互独立。"""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from datetime import datetime
import json
import logging
import math
from pathlib import Path

import metacar

from capture import write_json
from platform_api import Standstill

log = logging.getLogger("parking.probe")


def _image_info(camera):
    frame = camera.frame
    shape = getattr(frame, "shape", ())
    valid = len(shape) == 3 and shape[2] == 3 and min(shape) > 0
    return dict(id=camera.id, width=shape[1] if valid else 0, height=shape[0] if valid else 0,
                valid=valid)


def _geometry(obj):
    return (all(obj[k] is not None and math.isfinite(obj[k])
                for k in ("pos_x", "pos_y", "ori_z", "length", "width"))
            and obj["length"] > 0 and obj["width"] > 0)


def _cell(value):
    return str(value).replace("|", r"\|").replace("\n", " ").replace("\r", " ").replace("<", "&lt;")


def _report(summary, first, regions):
    static = summary["static"]
    lines = [
        "# 停车区 · 平台输入探测", "",
        f'{_cell(summary["scene"])}　·　MetaCar {summary["metacar"]}　·　'
        f'{summary["start_s"]:.3f} 至 {summary["end_s"]:.3f} 仿真秒　·　'
        f'{summary["frames"]} 帧　·　{summary["reason"]}', "",
        "## 车辆和停车位", "",
        "| 对象类型 | 不同 ID 数 | 单帧最多 | 有平面几何数据的 ID 数 | 有附加信息的 ID 数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in dict.fromkeys(["CAR", "PARKING_SLOT", "STATIC", *summary["types"]]):
        info = summary["types"].get(name, {})
        lines.append(f'| {name} | {info.get("unique_ids", 0)} | {info.get("max_per_frame", 0)} | '
                     f'{info.get("geometry_ids", 0)} | {info.get("extra_ids", 0)} |')
    lines += ["", "统计按对象类型和 SDK ID 去重。平面几何要求同一帧的位置、航向有效且长宽为正。"
              "对象 ID 与贴纸编号的对应关系没有保证。", ""]
    if not summary["types"]:
        lines += ["**本次静止窗口内每帧的障碍物列表均为空。** 这不能证明全场无车，"
                  "也不能推断移动车辆或其他场景的接口表现。", ""]
    else:
        lines += ["### 观测对象", "", "显示首次有效几何样本，缺失时显示首次观测。附加信息仅作原文展示。", "",
                  "| 类型 | ID | 首末时刻 (s) | X / Y (m) | 航向 (°) | 长 / 宽 (m) | 附加信息首个非空值 |",
                  "|---|---|---|---|---|---|---|"]
        for item in summary["objects"]:
            v = item["example"]
            lines.append(f'| {item["type"]} | {v["id"]} | {item["first_s"]:.3f} / {item["last_s"]:.3f} '
                         f'| {v["pos_x"]} / {v["pos_y"]} | {v["ori_z"]} | {v["length"]} / {v["width"]} '
                         f'| {_cell(item["extra_info"] or "—")} |')
    lines += ["", "## 静态信息", "",
              f'道路 {static["roads"]} 条，路线 {static["route"]} 个点，子场景 {static["sub_scenes"]} 个，'
              f'VLA 扩展{"存在" if static["vla"] else "缺失"}，建筑 {static["buildings"]} 个，区域 {static["regions"]} 个。']
    if regions:
        lines += ["", "| 区域 ID | 类型 | X / Y (m) | 航向 (°) | 长 / 宽 (m) |", "|---|---|---|---|---|"]
        for r in regions:
            lines.append(f'| {_cell(r["id"])} | {metacar.RegionType(r["type"]).name} | '
                         f'{r["pos_x"]} / {r["pos_y"]} | {r["ori_z"]} | {r["length"]} / {r["width"]} |')
    pose, vehicle = first["pose_gnss"], first["main_vehicle"]
    lines += ["", "## 首帧主车与相机", "",
              f'时限 {first["scene_status"]["time_limit"]} s，主车 ID {vehicle["id"]}，'
              f'位置 ({pose["pos_x"]}, {pose["pos_y"]}) m，航向 {pose["ori_z"]}°，'
              f'长宽高 {vehicle["length"]} × {vehicle["width"]} × {vehicle["height"]} m。', ""]
    for key in ("ego_rgb_cams", "v2x_cams"):
        for camera in first["sensor"][key]:
            lines.append(f'- {key} / {_cell(camera["id"])}，标称 {camera["image_width"]} × {camera["image_height"]}，'
                         f'朝向 {camera["orientation"]["ori_z"]}°，视场角 {camera["fov"]}°。')
    lines += ["", "## 动态列表", "",
              "| 字段 | 单帧最少 | 单帧最多 | 非空帧数 |", "|---|---:|---:|---:|"]
    for name, info in summary["lists"].items():
        lines.append(f'| {name} | {info["min"]} | {info["max"]} | {info["nonempty_frames"]} |')
    lines += ["", "动态消息字段包括 " + "、".join(summary["fields"]) + "。", "",
              f'相机实际返回的图像规格为 {_cell("、".join(summary["image_formats"]) or "未收到有效图像")}。'
              f'无效图像 {summary["bad_images"]} 张。', "",
              "[静态数据](scene.json) · [首帧](first.json) · [逐帧数据](messages.jsonl) · [汇总](summary.json)", "",
              "本报告只统计 SDK 公开返回的数据。静止期间未提交答案。"]
    return "\n".join(lines) + "\n"


class ProbeWindow:
    def __init__(self, output, scene, status, duration):
        self.folder = output / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.folder.mkdir(parents=True)
        self.name = status.sub_scene_name
        self.start = self.end = status.used_time
        self.duration = duration
        self.frames = self.bad_images = 0
        self.done = False
        self.lists, self.objects = {}, {}
        self.fields, self.formats = set(), set()
        self.peak = Counter()
        static = json.loads(scene.model_dump_json())
        ext = static.get("vla_extension") or {}
        self.regions = ext.get("regions", [])
        self.static = dict(roads=len(scene.roads), route=len(scene.route), sub_scenes=len(scene.sub_scenes),
                           vla=scene.vla_extension is not None, regions=len(ext.get("regions", [])),
                           buildings=len(ext.get("buildings", [])))
        write_json(self.folder / "scene.json", static)
        self.stream = (self.folder / "messages.jsonl").open("x", encoding="utf-8")
        log.info("收到场景 %s，区域 %d 个。开始探测，目录 %s", self.name, self.static["regions"], self.folder)

    def add(self, message, cameras):
        # 这里直接读取 SDK 对象，不能使用会裁剪字段的 observation()。
        data = json.loads(message.model_dump_json())
        images = [_image_info(cam) for cam in cameras]
        entry = dict(message=data, images=images)
        self.stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
        self.stream.flush()
        self.frames += 1
        self.end = message.scene_status.used_time
        self.fields.update(data)
        if self.frames == 1:
            self.first = data
            write_json(self.folder / "first.json", entry)
        for img in images:
            if img["valid"]:
                self.formats.add(f'{img["id"]} ({img["width"]}×{img["height"]})')
            else:
                self.bad_images += 1
        for group in (data, data["sensor"], {"frames": images}):
            for key, value in group.items():
                if not isinstance(value, list):
                    continue
                n = len(value)
                item = self.lists.setdefault(key, dict(min=n, max=n, nonempty_frames=0))
                item["min"] = min(item["min"], n)
                item["max"] = max(item["max"], n)
                item["nonempty_frames"] += int(n > 0)

        counts = Counter()
        for obj in data["obstacles"]:
            kind = metacar.ObstacleType(obj["type"]).name
            counts[kind] += 1
            item = self.objects.setdefault((kind, obj["id"]), dict(
                type=kind, first_s=self.end, last_s=self.end, example=obj,
                geometry=False, extra_info=None))
            item["last_s"] = self.end
            if not item["geometry"] and _geometry(obj):
                item.update(geometry=True, example=obj)
            if item["extra_info"] is None and (obj["extra_info"] or "").strip():
                item["extra_info"] = obj["extra_info"]
        if self.frames == 1 or counts.keys() - self.peak.keys():
            log.info("仿真 %.3f s，障碍物 %d 个，类型 %s，主车相机 %d 路，V2X 相机 %d 路",
                     self.end, len(data["obstacles"]), dict(counts), len(images), len(data["sensor"]["v2x_cams"]))
        self.peak |= counts
        if self.end - self.start >= self.duration - 1e-6:
            self.finish("探测窗口完成", completed=True)

    def finish(self, reason, completed=False):
        if self.done:
            return
        self.done = True
        self.stream.close()
        if not self.frames:
            return
        types = {}
        for obj in self.objects.values():
            kind = obj["type"]
            stats = types.setdefault(kind, dict(unique_ids=0, max_per_frame=self.peak[kind],
                                                extra_ids=0, geometry_ids=0))
            stats["unique_ids"] += 1
            stats["geometry_ids"] += int(obj["geometry"])
            stats["extra_ids"] += int(obj["extra_info"] is not None)
        summary = dict(scene=self.name, metacar=metacar.__version__, completed=completed,
                       reason=reason, frames=self.frames, start_s=self.start, end_s=self.end,
                       duration_s=self.duration, static=self.static, lists=self.lists,
                       fields=sorted(self.fields), image_formats=sorted(self.formats), bad_images=self.bad_images,
                       types=types, objects=list(self.objects.values()))
        write_json(self.folder / "summary.json", summary)
        path = self.folder / "report.md"
        path.write_text(_report(summary, self.first, self.regions), encoding="utf-8")
        log.info("%s，共 %d 帧，各类对象去重数 %s", reason, self.frames,
                 {k: v["unique_ids"] for k, v in types.items()} or "未观测到障碍物")
        log.info("CAR %d，PARKING_SLOT %d，报告 %s",
                 types.get("CAR", {}).get("unique_ids", 0),
                 types.get("PARKING_SLOT", {}).get("unique_ids", 0), path)


def run_probe(api, *, output: Path, duration=5.0, exit_after=False):
    """每个有效时间窗口独立保存，采完后仍响应每帧驻车控制，直到训练端结束。"""
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("探测时长必须为有限正数")
    current = last_t = None
    folders = []
    hold = Standstill()
    reason = "训练提前结束或连接中断"
    try:
        with closing(api.main_loop()) as stream:
            for message, cameras in stream:
                status = message.scene_status
                t = status.used_time
                valid = math.isfinite(t) and t >= 0
                new = valid and (current is None or current.name != status.sub_scene_name or t < last_t - 1e-6)
                if new:
                    hold = Standstill()
                # 每帧先回控制。只传驻车指令，永远不携带 VLA 扩展。
                api.set_vehicle_control(hold.update(message))
                if not valid:
                    continue
                if new:
                    if current is not None:
                        current.finish("场景切换或计时重置")
                    current = ProbeWindow(Path(output), api.get_scene_static_data(), status, duration)
                    folders.append(current.folder)
                last_t = t
                if current.done:
                    continue
                current.add(message, cameras)
                if current.done:
                    if exit_after:
                        break
                    log.info("探测完成，继续驻车。现在可以在元动力结束本轮训练。")
    except KeyboardInterrupt:
        reason = "用户中止"
        raise
    finally:
        if current is not None:
            current.finish(reason)
    if not folders:
        raise RuntimeError("未收到有效仿真帧，没有生成探测数据。")
    return folders
