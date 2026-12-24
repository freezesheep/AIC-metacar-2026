"""低速靠近入口、驻车后读牌。只允许明确启用的巡检流程在本轮核对成功后继续。"""
from __future__ import annotations

import json
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import cv2

from zone_approach import Approach, Sight, TIMEOUT_S, observe
from zone_capture import Recording, Standstill
from zone_data import APPROACHES
from zone_obstacles import ObstacleLog
from zone_reading import recognize

log = logging.getLogger(__name__)


def run_approach(api, reader, output: Path = APPROACHES, *, after_read=None):
    static = api.get_scene_static_data()
    if static.vla_extension is None:
        raise ValueError("没有功能区任务数据，未执行靠近。")
    drive = Approach(json.loads(static.vla_extension.model_dump_json()))
    hold = Standstill()
    rec = None
    probe = None
    stage = None
    switched = False
    report = None
    cancelled = False
    previous_time: float | None = None
    reason = "训练结束或连接中断"
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="zone-approach") as writer:
        try:
            frames = api.main_loop()
            with closing(frames):
                for msg, images in frames:
                    status = msg.scene_status
                    t = status.used_time
                    if rec is None:
                        if not math.isfinite(t) or t < 0:
                            api.set_vehicle_control(hold.update(msg))
                            continue
                        rec = Recording(output, static, status, TIMEOUT_S, .25, writer, mode="approach")
                        probe = ObstacleLog(rec.folder, rec.name, writer)
                    rec.check()
                    if (status.sub_scene_name != rec.name or not math.isfinite(t)
                            or (previous_time is not None and t < previous_time-1e-6)):
                        if not switched:
                            switched = True
                            rec.finish("换场或仿真时间回退")
                            log.warning("场景已切换，本次不再起步。")
                    previous_time = t
                    if not switched:
                        probe.observe(msg, "reading" if rec.finished else "approach")
                    if rec.finished:
                        api.set_vehicle_control(hold.update(msg))
                        if switched or (rec.folder / "STOP").exists():
                            cancelled = True
                        # 只有巡检入口可续行。沿用同一个 SDK 迭代器，不重新握手或加载上一轮数据。
                        if (after_read and not cancelled and report is not None
                                and report.done() and not rec.failed):
                            result = report.result()
                            if result["status"] == "consistent" and result["approach_completed"]:
                                return after_read(api, probe.patrol_frames(frames), static, rec.folder, result, msg)
                            cancelled = True
                            log.warning("规则或区域待核，保持驻车，不进入巡检。")
                        continue
                    try:
                        sight = observe(msg, images)
                    except (ValueError, TypeError, cv2.error):
                        log.exception("前视检测异常，终止靠近")
                        sight = Sight()
                        drive.stop("前视检测异常")
                    command = drive.update(msg, sight, halt=rec.failed or (rec.folder / "STOP").exists())
                    # 先回控制，后台队列只处理文件与驻车后的 OCR，不发任何 VLA 结果。
                    api.set_vehicle_control(command)
                    if stage != drive.stage:
                        stage = drive.stage
                        log.info("%.3f s  %s，前移 %.2f m，牌框 %s  %s",
                                 t, stage, drive.station, sight.box, drive.reason or "")
                    if not math.isfinite(t) or t < 0:
                        continue
                    rec.push(msg, images, command, detail=drive.telemetry(sight),
                             final_reason=drive.reason if drive.done else None)
                    if drive.done:
                        if drive.failed:
                            log.warning("保护停止，未确认读牌。%s", drive.reason)
                        else:
                            log.info("已确认 P 挡，正在核验原图并识别规则，请等待报告。")
                            report = writer.submit(recognize, rec.folder, rec.folder, reader)
                            rec.jobs.append(report)
        except KeyboardInterrupt:
            reason = "用户中止"
            raise
        finally:
            if rec is not None:
                rec.finish(reason)
                rec.check(wait=True)
            if probe is not None:
                probe.close()
    if rec is None:
        raise RuntimeError("未收到有效仿真帧。")
    if rec.failed:
        raise RuntimeError("写盘或读牌失败，请核对本次日志。")
    if not drive.done or drive.failed:
        log.warning("本轮未完成近拍，已保存回放。%s", drive.reason or reason)
    return rec.folder
