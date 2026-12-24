"""仿真车位的近距离确认、入库限速和最终整车检查。"""

from __future__ import annotations

import math

import config
from perception.parking_vision import bay_ground


class ParkingEntry:
    def __init__(self, course):
        self.course = course
        self.open_campus = getattr(course, "layout", None) == "open"
        self.frames = 0
        self.last_check = None
        self.confirmed = False
        self.wait_since = None
        self.errors = None
        self.trimmed = False

    def review(self, t, image, camera, pose, remaining):
        bay = self.course.bay
        along, cross, angle = bay.errors(pose)
        self.errors = {
            "along_m": along,
            "cross_m": cross,
            "yaw_deg": math.degrees(angle),
            "inside": bay.contains_car(self.course.site, pose),
        }
        if self.open_campus:
            # 偏航时车宽也占用纵向空间。长 5.2 m 的车位居中后每端只剩约 19 cm。
            car = self.course.site
            extent = (car.length * abs(math.cos(angle)) + car.width * abs(math.sin(angle))) / 2
            self.errors["longitudinal_room_m"] = bay.length / 2 - extent - config.PARK_INSIDE_MARGIN_M
            self.errors["precision_ok"] = (
                abs(along) <= config.OPEN_PARK_LONG_M
                and abs(cross) <= config.OPEN_PARK_CROSS_M
                and abs(angle) <= math.radians(config.OPEN_PARK_YAW_DEG)
            )
        if self.confirmed or remaining > config.PARK_REVIEW_M:
            return None
        if self.last_check is not None and t < self.last_check + 0.12:
            return None
        self.last_check = t
        check = bay_ground(image, camera, pose, bay, open_campus=self.open_campus)
        self.frames = self.frames + 1 if check["clear"] else 0
        self.confirmed = self.frames >= config.PARK_CLEAR_FRAMES
        return dict(check, consecutive=self.frames, confirmed=self.confirmed)

    def waiting(self, t, remaining):
        if self.confirmed or remaining > config.PARK_WAIT_M + 0.30:
            return False
        if self.wait_since is None:
            self.wait_since = t
        if t - self.wait_since > config.PARK_REVIEW_TIMEOUT_S:
            raise ValueError("车位或库尾地面未通过连续画面复核，未驶入")
        return True

    def targets(self, remaining, limits):
        # 先保证未确认时可在库口前完全停住。确认后按轴向距离精细刹停。
        distance = remaining - config.PARK_WAIT_M
        along = -self.errors["along_m"] if self.confirmed else remaining
        if self.confirmed:
            if along < -0.20:
                raise ValueError("已越过车位中心，停止继续前进")
            if along <= 4.5 and (
                abs(self.errors["cross_m"]) > 0.20 or abs(self.errors["yaw_deg"]) > 7
            ):
                raise ValueError("入库前车身未对正")
            # 园区短车位用 stop_now 预测最终制动点。抵消通用控制器的 0.25 m
            # 提前制动门限，保留其车速相关的提前减速项，避免慢速时停在目标窗外。
            distance = along + (0.25 if self.open_campus else 0.15)
        decel = min(1.0, limits.decel)
        cap = math.sqrt(
            (config.PARK_ENTRY_KMH / 3.6) ** 2
            + 2 * decel * max(0, remaining - config.PARK_REVIEW_M - 1.5)
        )
        if self.confirmed:
            cap = min(cap, 0.52 + 0.32 * max(0, along - 0.8))
            if self.open_campus:
                # 纵向余量越小，最后一米的车速越低，减小反馈延迟导致的越位。
                room = max(0.0, self.errors["longitudinal_room_m"])
                creep = min(0.46, 0.25 + room)
                cap = min(cap, creep + 0.35 * max(0, along - 0.6))
                if self.trimmed:
                    cap = min(cap, 0.20)
        return cap, distance

    def stop_now(self, speed, limits):
        if self.open_campus and self.confirmed:
            if abs(speed) < config.QUIET_SPEED_MPS and self.ready_to_park():
                return True  # 已进入目标窗且接近静止，避免再给一次油门。
            # 约两帧制动响应，加上当前速度下的刹车距离，低速时留出定位抖动余量。
            v = max(0.0, speed)
            room = min(config.OPEN_PARK_LONG_M, max(0.0, self.errors["longitudinal_room_m"]))
            brake_distance = v * 0.15 + v * v / (2 * limits.decel)
            return -self.errors["along_m"] <= max(0.5 * room, brake_distance)
        return self.confirmed and (
            self.errors["along_m"] >= -0.17
            or (
                self.errors["inside"]
                and self.errors["along_m"] >= -0.23
                and abs(speed) < config.QUIET_SPEED_MPS
            )
        )

    def ready_to_park(self):
        """定位精度与车身轮廓分别检查，速度及位置稳定性仍由 Standstill 核实。"""
        return (
            self.confirmed
            and self.errors["inside"]
            and (not self.open_campus or self.errors["precision_ok"])
        )

    def can_trim_forward(self):
        """仅限已复核且已对正的短车位欠停，允许一次直行补进。"""
        return (
            self.open_campus and self.confirmed and not self.trimmed
            and -0.25 <= self.errors["along_m"] < -config.OPEN_PARK_LONG_M
            and abs(self.errors["cross_m"]) <= config.OPEN_PARK_CROSS_M
            and abs(self.errors["yaw_deg"]) <= config.OPEN_PARK_YAW_DEG
        )

    def result(self):
        return {
            "slot": self.course.bay.record(self.course.site),
            "trimmed": self.trimmed,
            "clear_frames": self.frames,
            "ground_confirmed": self.confirmed,
            "pose_check": self.errors,
        }
