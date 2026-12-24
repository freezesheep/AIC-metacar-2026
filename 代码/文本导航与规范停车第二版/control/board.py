"""本轮任务牌读数与文本上报。地图匹配只决定能否起步。"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import asdict

import config
from control.safety import front_camera
from perception.ocr import Consensus, board_present
from run_log import save_image

log = logging.getLogger(__name__)


def _read_board(reader, frame, buildings, folder, stamp):
    reading = reader.read(frame, buildings)
    try:
        file = save_image(folder, f"board_{stamp:.4f}.png", frame)
    except OSError as exc:
        log.warning("任务牌画面未保存，%s", exc)
        file = None
    return reading, file


def _navigation_error(task, buildings):
    if not buildings:
        return "缺少导航所需的 VLA 楼栋数据"
    if task.target_type == "empty_slot":
        return None
    matches = [b for b in buildings if str(b["id"]) == task.building_id]
    matched = task.building_name and len(matches) == 1 and matches[0]["name"] == task.building_name
    if task.target_type == "assigned_slot":
        if not matched or not task.slot_number:
            return "指定车位的完整楼名或车位号无法唯一匹配"
        return None
    if not matched:
        return "任务牌目标无法在本轮楼栋表中唯一匹配"
    if task.unit is not None and task.entrance_direction:
        return "单元号与园区入口方位冲突"
    if task.unit not in (1, 2) and not task.entrance_direction:
        return "未读到支持的住宅单元号或明确的园区入口方位"
    return None


class TaskBoard:
    """只接受完整、多帧一致的指令。允许后来获得楼栋验证的读数纠正一次。"""

    def __init__(self, reader, pool, record, buildings):
        self.reader, self.pool, self.log = reader, pool, record
        self.buildings = buildings
        self.consensus = Consensus()
        self.job = None
        self.next_image = 0.0
        self.early_views = deque(maxlen=5)
        self.text = self.destination = None
        self.last_error = None
        self.sent_fields = None
        self.sent_at = None
        self.count = 0

    def close(self):
        self.early_views.clear()
        if self.job is not None:
            self.job.cancel()
            self.job = None

    def _collect(self):
        job, self.job = self.job, None
        reading, file = job.result()
        candidate = reading.instruction
        valid = candidate and not reading.reason and all(
            value.strip() for value in candidate.text_fields().values()
        )
        error = _navigation_error(candidate, self.buildings) if valid else None
        self.log.event(
            self.stamp, "任务牌", image=file, reading=asdict(reading),
            rejected=reading.reason or None, navigation_error=error,
        )
        if self.text is None:
            self.last_error = reading.reason or error
        # 首次稳定确认即保留四项文本。此后只允许经过地图验证的新指令参与纠正。
        vote = valid and (self.text is None or not error)
        task = self.consensus.observe(self.stamp, [reading] if vote else [])
        if task is None:
            return
        self.text = task
        self.last_error = error
        if error:
            self.consensus.reset()
            self.log.event(self.stamp, "仅确认文本", reason=error)
        else:
            self.destination = task

    def poll(self, msg, frames):
        t = msg.scene_status.used_time
        if (
            self.destination is not None or not math.isfinite(t) or t < 0
            or t >= msg.scene_status.time_limit
        ):
            return
        if self.job is not None and self.job.done():
            self._collect()
        if (
            self.destination is not None or t >= config.BOARD_TIMEOUT_S
            or (self.text is not None and not self.buildings)
        ):
            self.early_views.clear()
            return
        # 带速重开时牌面可能很快出画。后台忙时暂存少量原图，允许近处裁边牌走全图识别。
        rolling = t < 1.5 and abs(msg.main_vehicle.speed) > config.QUIET_SPEED_MPS
        if t >= self.next_image and (rolling or (self.job is None and not self.early_views)):
            try:
                _, front = front_camera(msg, frames, text_only=True)
            except ValueError:
                front = None
            if front is not None and (rolling or t >= 1 or (t >= 0.15 and board_present(front))):
                self.early_views.append((t, front.copy()))
                self.next_image = t + (0.06 if rolling else 0.16)
        if self.job is not None or not self.early_views:
            return
        self.stamp, frame = self.early_views.popleft()
        self.job = self.pool.submit(
            _read_board, self.reader, frame, self.buildings, self.log.folder, self.stamp
        )

    def pending(self):
        return self.text is not None and self.text.text_fields() != self.sent_fields

    def send(self, api, command, t):
        """每帧只发送一条控制。SDK 正常返回只能说明本地发送完成。"""
        payload = self.text.to_vla()
        try:
            api.set_vehicle_control(command, vla_extension=payload)
        except Exception as exc:
            self.log.event(t, "任务文本发送异常", error=str(exc))
            raise
        self.count += 1
        self.sent_at = t
        self.sent_fields = self.text.text_fields()
        try:
            self.log.event(
                t, "已发送任务文本", number=self.count, destination_matched=self.destination is not None,
                payload=payload.model_dump(mode="json", by_alias=True),
            )
        except OSError as exc:
            log.warning("已发送任务文本，但事件未写入，%s", exc)
        log.info("本轮第 %d 次发送任务文本，平台得分未知 %s", self.count, self.sent_fields)
