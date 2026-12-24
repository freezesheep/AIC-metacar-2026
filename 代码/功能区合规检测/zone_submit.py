"""第四阶段的单轮发送状态。只有当前 SDK 控制循环可以调用发送接口。"""
from __future__ import annotations

import logging
import math

from metacar import GearMode

from zone_verdict import evaluate, extension, save_verdict

log = logging.getLogger(__name__)


class Submission:
    def __init__(self, folder, entry):
        self.folder = folder
        self.entry = entry
        self.delivery = "pending"
        self.reason = ""
        self.time_s = None
        self.result = None

    def cancel(self, reason):
        if self.delivery == "pending":
            self.delivery = "skipped"
            self.reason = reason
            log.warning("本轮不发送，%s", reason)

    def reply(self, api, msg, command, rec):
        """停车后每帧仍回复一次控制。等待最后一组识别完成，不等待整页回放渲染。"""
        status, car = msg.scene_status, msg.main_vehicle
        t = status.used_time
        if self.delivery == "pending":
            if (not rec.detail.get("completed") or rec.detail.get("failed")
                    or rec.park_echo is None or rec.failed):
                self.cancel("巡检未完成、保护驻车或记录异常")
            elif (status.sub_scene_name != self.entry["scene"] or (self.folder/"STOP").exists()
                  or not math.isfinite(t) or not math.isfinite(status.time_limit)
                  or not 0 <= rec.park_echo <= t < status.time_limit):
                self.cancel("场景不符、停止请求或超时")
            elif (car.gear != GearMode.PARKING or command.gear != GearMode.PARKING
                  or not abs(car.speed) <= .1):
                self.cancel("未保持 P 挡静止")
            elif rec.scanned.is_set():
                rec.check()
                if rec.failed or rec.bad_images:
                    self.cancel("巡检图像保存或识别失败")
                else:
                    inventory = rec.inventory
                    current = dict(source=self.folder.name, completed=True, region_id=rec.region_id,
                                   regions=inventory.regions, rules=inventory.rules,
                                   vehicles=inventory.results())
                    self.result = evaluate(self.entry, current, online=True)
                    for warning in self.result["warnings"]:
                        log.warning("%s", warning)
                    if not self.result["ready"]:
                        self.cancel("；".join(self.result["issues"]))
                    else:
                        answer = extension(self.result)
                        # 发送前锁定。套接字异常时无法确认对端是否收到，不能自动补发。
                        self.delivery = "unknown"
                        self.reason = "发送结果未知，未重试"
                        self.time_s = t
                        api.set_vehicle_control(command, vla_extension=answer)
                        self.delivery = "sent"
                        self.reason = "已调用 SDK 发送一次，得分以平台为准"
                        log.info("%.3f s　%s　%s", t, self.reason,
                                 answer.model_dump(mode="json", by_alias=True, exclude_none=True))
                        return
        api.set_vehicle_control(command)

    def publish(self, patrol):
        """仅在写盘线程落盘，始终保留实际发送时的判定和发送状态。"""
        result = self.result or evaluate(self.entry, patrol, online=True)
        result.update(delivery=self.delivery, reason=self.reason, attempt_s=self.time_s)
        save_verdict(result, self.folder, self.folder)
