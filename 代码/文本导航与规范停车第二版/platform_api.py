"""只通过 MetaCar 公开接口收发数据。"""

from __future__ import annotations

import json
import math

from metacar import GearMode, SimCarMsg, VehicleControl

import config


class Standstill:
    """采样时不主动起步。确认低速且定位稳定才请求 P，P 挡后不额外施压。"""

    def __init__(self):
        self.anchor = None
        self.requested = False

    def update(self, msg: SimCarMsg) -> VehicleControl:
        car, pose, t = msg.main_vehicle, msg.pose_gnss, msg.scene_status.used_time
        if car.gear == GearMode.PARKING:
            self.requested = True
            return VehicleControl(gear=GearMode.PARKING)
        speed = abs(car.speed)
        valid = t >= 0 and all(math.isfinite(x) for x in (speed, t, pose.pos_x, pose.pos_y))
        # 训练端曾在位移仅 1 mm 时回显 ±0.12 m/s。以位置判断静止是否持续，
        # 同时保留发出换挡指令那一帧的严格速度限制。
        if valid and speed <= config.QUIET_SPEED_MPS:
            xy = (pose.pos_x, pose.pos_y)
            if (
                self.anchor is None
                or t < self.anchor[0]
                or math.dist(self.anchor[1], xy) > config.PARK_DRIFT_M
            ):
                self.anchor = t, xy
                self.requested = False
            if t - self.anchor[0] >= config.PARK_SETTLE_S and speed <= config.PARK_SPEED_MPS:
                self.requested = True
        else:
            self.anchor = None
            self.requested = False
        if self.requested:
            return VehicleControl(gear=GearMode.PARKING)
        # 静止保持时不追随噪声调节刹车。
        brake = config.HOLD_BRAKE
        if math.isfinite(speed) and speed > config.QUIET_SPEED_MPS:
            brake = min(0.38, brake + 0.15 * speed)
        return VehicleControl(gear=car.gear, brake=brake)


def observation(msg: SimCarMsg) -> dict:
    """保留本题需要的公开字段，按 Python 属性名写 JSON，枚举用 SDK 数值。"""
    # 由 SDK 把 NaN/Inf 统一写成 null，单个坏值不影响整组相机的保存。
    return json.loads(
        msg.model_dump_json(
            include={
                "scene_status": True,
                "main_vehicle": True,
                "pose_gnss": True,
                "sensor": {"ego_rgb_cams"},
                "obstacles": True,
            }
        )
    )
