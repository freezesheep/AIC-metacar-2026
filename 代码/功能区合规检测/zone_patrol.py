"""读牌、巡检和离线重读。仅第四阶段独立入口启用本轮结果发送。"""
from __future__ import annotations

import logging
import math
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Event
from time import perf_counter

import cv2
import numpy as np
from metacar import GearMode

from zone_capture import MAX_PENDING, Recording, Standstill
from zone_data import FORMAT, PATROLS, PROJECT, image_error, read_json, write_json
from zone_drive import PatrolDrive, observed, path_clear
from zone_inventory import Inventory
from zone_numbers import NumberReader
from zone_replay import sampling_warnings
from zone_route import plan_route
from zone_roster import CODES, resolve_roster
from zone_run import run_approach

log = logging.getLogger(__name__)
NORMAL_SAMPLE_S = .30
DENSE_SAMPLE_S = .13


class Survey(Recording):
    def __init__(self, folder, static, status, writer, recognition, inventory, region_id=None):
        super().__init__(folder, static, status, status.time_limit-status.used_time,
                         NORMAL_SAMPLE_S, writer, mode="patrol")
        self.inventory = inventory
        self.region_id = region_id
        self.scanned = Event()
        self.bad_images = False
        self.recognition = recognition
        self.scans = deque()

    def _scan(self, data, images):
        try:
            self.inventory.scan(data, images)
        except Exception:
            self.failed = True
            raise

    def _save(self, index, data, cameras):
        super()._save(index, data, cameras)
        # 仅写盘线程管理待识别队列。PNG 编码可与上一组推理并行，逐车投票保持采样顺序。
        while self.scans and (self.scans[0].done() or len(self.scans) >= MAX_PENDING):
            self.scans.popleft().result()
        good = [(row, camera.frame) for row, camera in zip(data["images"], cameras)
                if row.get("file") and not row.get("warning")]
        if len(good) != len(data["sensor"]["ego_rgb_cams"]):
            self.bad_images = True
        self.scans.append(self.recognition.submit(self._scan, data, good))

    def _report(self, reason):
        # 写盘与识别都结束后才允许生成巡检结论，包括驻车前的最后一组近照。
        while self.scans:
            self.scans.popleft().result()
        self.scanned.set()
        super()._report(reason)


def _finish(inventory: Inventory, survey: Path, output: Path, source: str, meta: dict, route: dict,
            *, judging=False):
    from zone_report import render_patrol

    def optional(filename):
        path = survey / filename
        return read_json(path) if path.is_file() else {}

    info = optional("recording.json")
    warnings = list(optional("summary.json").get("warnings", [])) + inventory.warnings
    completed = bool(meta["mode"] == "patrol" and info.get("patrol", {}).get("completed"))
    reason = info.get("reason", "巡检记录不完整")
    if route.get("preview"):
        reason = "入口实采，虚线为离线试规划，实线只到读牌停车点"
    elif meta["mode"] != "patrol":
        reason = "入口采样，仅试读可见车辆"
    points, times = [], []
    for p in sorted((survey / "samples").glob("*.json")):
        if not p.stem.isdecimal():
            continue
        sample = read_json(p)
        pose = sample["pose_gnss"]
        times.append(sample["scene_status"]["used_time"])
        xy = [pose["pos_x"], pose["pos_y"]]
        if all(x is not None and math.isfinite(x) for x in xy):
            points.append(xy)
    # 旧版记录将队列忙和采样文件缺失合成一条提示。重读时按实际组数分开说明。
    if info:
        warnings = [s for s in warnings if s != "有采样记录缺失或写盘积压，请查阅 recording.json。"]
        warnings.extend(s for s in sampling_warnings(info, times) if s not in warnings)
    vehicles = inventory.results()
    if completed and not route.get("preview"):
        vehicles, issue = resolve_roster(vehicles, route.get("region_id"), inventory.rules)
        if issue:
            warnings.append(issue)
    if not vehicles:
        warnings.append("没有足够近的有效车辆观测，不能据此认定区域内无车。")
    if not completed:
        warnings.append("路线未完整巡检，请核对覆盖范围。")
    result = dict(source=source, completed=completed, reason=reason, regions=inventory.regions,
                  judging=judging,
                  route=route.get("points", []), trajectory=points, warnings=warnings,
                  retakes=route.get("retakes", []), vehicles=vehicles,
                  moving_excluded=inventory.moving_excluded,
                  parking_excluded=inventory.parking_excluded,
                  revisions=route.get("revisions", []), blocker=route.get("blocker"),
                  traffic=route.get("traffic", []), detours=route.get("detours", []),
                  fixed=route.get("fixed", []),
                  isolated=[rows[0] for rows in inventory.tracks if inventory.isolated(rows)],
                  region_id=route.get("region_id"), rules=inventory.rules,
                  preview=route.get("preview", False), hints=route.get("hints", []),
                  planned_m=round(sum(map(math.dist, route.get("points", []), route.get("points", [])[1:])), 2),
                  stats=dict(frames=inventory.frames, duplicates=inventory.duplicates,
                             distant_or_ambiguous=inventory.coarse,
                             confirmed=sum(v["status"] == "confirmed" for v in vehicles)))
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "patrol.json", result)
    render_patrol(result, survey, output)
    log.info("%s，车辆候选 %d，确认 %d，待核 %d。%s", reason, len(vehicles),
             result["stats"]["confirmed"], len(vehicles)-result["stats"]["confirmed"],
             "请等待判定报告。" if judging else "未提交答案。")
    log.info("巡检报告 %s", output / "patrol.html")
    return result


def _survey(api, frames, static, folder, report, entry, numbers, *, submit=False):
    meta = read_json(folder / "static.json")
    extension = meta["vla_extension"]
    region, = [r for r in extension["regions"] if r["id"] == report["region_id"] and r["type"] == 2]
    drive = PatrolDrive(region, extension["buildings"], entry)
    sender = None
    if submit:
        from zone_submit import Submission
        sender = Submission(folder, report)
    last_time = drive.last
    inventory = Inventory(extension["regions"], report["rules"], numbers)
    hold = Standstill()
    log.info("入口规则已确认，准备巡检功能区 %s。本轮停止文件 %s", region["id"], folder / "STOP")
    last_phase = route = None
    logged_events = logged_detours = 0
    control_times = []
    with (ThreadPoolExecutor(max_workers=4, thread_name_prefix="zone-camera") as cameras,
          ThreadPoolExecutor(max_workers=1, thread_name_prefix="zone-ocr") as recognition,
          ThreadPoolExecutor(max_workers=1, thread_name_prefix="zone-survey") as writer):
        drive.vision.workers = cameras
        rec = Survey(folder, static, entry.scene_status, writer, recognition, inventory, region["id"])
        survey_meta = read_json(rec.folder / "static.json")
        final_job: Future | None = None
        verdict_job = None

        def finish(reason):
            nonlocal final_job
            if final_job is not None:
                return
            rec.finish(reason)
            plan = dict(region_id=region["id"], points=drive.points, hints=drive.hints, retakes=drive.retakes,
                        revisions=drive.revisions, blocker=drive.blocker, traffic=drive.traffic.events,
                        detours=drive.detours, fixed=drive.vision.fixed)
            rec.jobs.append(writer.submit(write_json, folder / "route.json", plan))

            def finish_after_report():
                if rec.failed:
                    raise RuntimeError("采样或识别异常，未输出不完整的巡检结论")
                return _finish(inventory, rec.folder, folder, folder.name, survey_meta, plan, judging=submit)

            final_job = writer.submit(finish_after_report)
            rec.jobs.append(final_job)

        def publish():
            nonlocal verdict_job
            if sender and sender.delivery != "pending" and verdict_job is None and final_job is not None:
                # 使用同一写盘队列，巡检报告先落盘，再写判定报告。
                def write_decision(completed: Future):
                    # 即使回放页渲染出错，仍保存已实际尝试过的答案和发送状态。
                    sender.publish(sender.result or completed.result())

                verdict_job = writer.submit(write_decision, final_job)
                rec.jobs.append(verdict_job)

        try:
            for msg, images in frames:
                rec.check()
                status = msg.scene_status
                if (status.sub_scene_name != rec.name or not math.isfinite(status.used_time)
                        or status.used_time < last_time):
                    if sender:
                        sender.cancel("换场或仿真时钟异常")
                    api.set_vehicle_control(hold.update(msg))
                    finish("换场或仿真时间回退")
                    publish()
                    continue
                last_time = status.used_time
                if rec.finished:
                    command = hold.update(msg)
                    if sender:
                        sender.reply(api, msg, command, rec)
                        publish()
                    else:
                        api.set_vehicle_control(command)
                    continue
                targets, retake_points = inventory.target_snapshot
                before = perf_counter()
                command = drive.update(msg, images, targets, retake_points=retake_points,
                                       halt=rec.failed or (folder/"STOP").exists())
                elapsed_ms = (perf_counter()-before)*1000
                api.set_vehicle_control(command)
                control_times.append(elapsed_ms)
                for event in drive.traffic.events[logged_events:]:
                    if event["action"] == "恢复":
                        log.info("%.2f s  通道已清，恢复巡检，累计让行 %.2f 秒", status.used_time, event["wait_s"])
                    elif event["action"] == "让行":
                        log.info("%.2f s  准备让行，目标 %s，保持 D 挡", status.used_time, event["target"])
                    elif event["action"].startswith("绕行复核"):
                        log.info("%.2f s  %s，已重试 %d 次，%s", status.used_time,
                                 event["action"], event["attempt"], event["reason"])
                logged_events = len(drive.traffic.events)
                if len(drive.detours) > logged_detours:
                    log.info("%.2f s  固定障碍绕行，已更新巡检路线", status.used_time)
                    logged_detours = len(drive.detours)
                if drive.points is not route and drive.points:
                    route = drive.points
                    log.info("%.2f s  沿程 %.2f m，规划 %.1f m，参考位置 %d 个", status.used_time,
                             drive.track["progress_m"], drive.planner.length_m, len(drive.hints))
                    rec.jobs.append(writer.submit(write_json, folder / "route.json",
                                                   dict(points=route, hints=drive.hints, region_id=region["id"],
                                                        revisions=list(drive.revisions), fixed=drive.vision.fixed,
                                                        traffic=list(drive.traffic.events), detours=list(drive.detours))))
                if drive.phase != last_phase:
                    log.info("%.2f s  %s，沿程 %.2f m  %s", status.used_time, drive.phase,
                             drive.track["progress_m"], drive.reason or "")
                    last_phase = drive.phase
                if not math.isfinite(status.used_time):
                    continue
                detail = drive.telemetry()
                detail["control_ms"] = round(elapsed_ms, 3)
                rec.interval = DENSE_SAMPLE_S if detail["dense"] else NORMAL_SAMPLE_S
                rec.push(msg, images, command, detail=detail,
                         final_reason=drive.reason if drive.done else None)
                if drive.done:
                    finish(drive.reason)
        finally:
            finish("训练结束或连接中断")
            if control_times:
                log.info("巡检控制计算 %d 帧，平均 %.2f ms，P95 %.2f ms，最长 %.2f ms",
                         len(control_times), np.mean(control_times), np.percentile(control_times, 95),
                         max(control_times))
            if sender:
                sender.cancel("结束前未等到可发送的驻车帧")
                publish()
            rec.check(wait=True)
    if rec.failed:
        raise RuntimeError("巡检采样或报告生成异常，请查看日志")
    return folder


def run_patrol(api, reader, output=PATROLS, *, submit=False):
    numbers = NumberReader(reader, allowed=CODES)

    def proceed(client, frames, static, folder, result, msg):
        if msg.main_vehicle.gear != GearMode.PARKING or not abs(msg.main_vehicle.speed) <= .1:
            log.warning("未能保持驻车，不进入巡检。")
            hold = Standstill()
            for current, _ in frames:
                client.set_vehicle_control(hold.update(current))
            return folder
        return _survey(client, frames, static, folder, result, msg, numbers, submit=submit)

    return run_approach(api, reader, output, after_read=proceed)


def inspect_recording(source: Path, output: Path, reader):
    """只读既有原图。入口记录也能用来核对远景过滤，但不会标记为巡检完成。"""
    root = source.resolve()
    if root.name == "survey" and (root.parent/"rules.json").is_file():
        root = root.parent
    survey = root / "survey" if (root/"survey").is_dir() else root
    meta = read_json(survey/"static.json")
    if (meta.get("project") != PROJECT or meta.get("format") != FORMAT
            or meta.get("mode") not in ("approach", "capture", "patrol")):
        raise ValueError("请选择功能区任务的单轮目录")
    route = read_json(root/"route.json") if (root/"route.json").is_file() else {}
    rules = read_json(root/"rules.json") if (root/"rules.json").is_file() else {}
    inventory = Inventory(meta["vla_extension"]["regions"], rules.get("rules", []),
                          NumberReader(reader, allowed=CODES))
    entry_frame = None
    for p in sorted((survey/"samples").glob("*.json")):
        if not p.stem.isdecimal():
            continue
        sample = read_json(p)
        images = []
        for img in sample["images"]:
            problem = img.get("warning") or image_error(survey, img, p.stem)
            if problem:
                inventory.warnings.append(f'{p.name} 相机 {img["id"]}，{problem}')
                continue
            frame = cv2.imdecode(np.fromfile(survey/img["file"], np.uint8), cv2.IMREAD_COLOR)
            images.append((img, frame))
        inventory.scan(sample, images)
        if (meta["mode"] == "approach" and sample.get("approach", {}).get("phase") == "驻车近拍"
                and len(images) == 4):
            entry_frame = sample, images
    if entry_frame and rules.get("status") == "consistent" and rules.get("approach_completed"):
        sample, images = entry_frame
        spec = {c["id"]: c for c in sample["sensor"]["ego_rgb_cams"]}
        views = {i["id"]: (spec[i["id"]], f) for i, f in images}
        pose = sample["pose_gnss"]
        region, = [r for r in inventory.regions if r["type"] == 2 and r["id"] == rules["region_id"]]
        car = sample["main_vehicle"]
        hints = observed(views, pose)
        origin = pose["pos_x"], pose["pos_y"], pose["ori_z"]
        try:
            points = plan_route(region, origin, obstacles=hints)
            if not path_clear(points, meta["vla_extension"]["buildings"], .45+.5*math.hypot(car["length"], car["width"])):
                raise ValueError("路线接近建筑物")
            route = dict(region_id=region["id"], points=points, hints=hints, preview=True)
        except ValueError as exc:
            inventory.warnings.append(f"无法试规划，{exc}")
    return _finish(inventory, survey, output, root.name, meta, route)
