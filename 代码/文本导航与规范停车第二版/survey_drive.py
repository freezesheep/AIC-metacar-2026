"""MetaCar 双排楼间中央通道的单次直线测绘。没有倒挡、绕行或自动再次起步。"""

from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np
from metacar import GearMode, VehicleControl
from shapely import box

import config
from navigation.campus import Campus
from navigation.map_builder import CAR_TYPES
from platform_api import Standstill, observation


def camera_map(msg):
    cams = {}
    for c in msg.sensor.ego_rgb_cams:
        yaw = c.orientation.ori_z
        if not math.isfinite(yaw):
            raise ValueError("相机朝向无效")
        for label, angle in (("front", 0), ("left", 270), ("right", 90), ("rear", 180)):
            if abs(math.remainder(yaw - angle, 360)) <= 3:
                if label in cams:
                    raise ValueError("同朝向相机无法唯一识别")
                cams[label] = c.id
    if not {"front", "left", "right"} <= cams.keys():
        raise ValueError("缺少前、左或右相机标定")
    return cams


def ground_score(img):
    """监视近处车宽范围内的连续地面变化。颜色筛查无法替代三维障碍物检测。"""
    small = cv2.resize(img, (160, 120), interpolation=cv2.INTER_AREA)
    hue, sat, value = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
    ok = (sat < 110) & (value > 45) & (value < 250) & ((sat < 26) | (hue < 41))
    return min(float(ok[y : y + 5, 80 - (y - 60) : 80 + y - 60].mean()) for y in range(66, 92, 5))


def derive_course(static, msg):
    status = msg.scene_status
    if static.vla_extension is None:
        raise ValueError("缺少测绘需要的 VLA 场景数据")
    if not 0 <= status.used_time <= 2.0 or not abs(msg.main_vehicle.speed) <= 0.2:
        raise ValueError("需要从训练端静止开场启动")
    ext = static.vla_extension.model_dump(mode="json")
    if not ext["buildings"]:
        raise ValueError("缺少楼栋信息")
    p = msg.pose_gnss
    if not all(math.isfinite(v) for v in (p.pos_x, p.pos_y, p.ori_z)):
        raise ValueError("开场定位无效")
    yaw = -math.radians(p.ori_z)
    last = max(
        ext["buildings"],
        key=lambda b: (
            math.cos(yaw) * (b["pos_x"] - p.pos_x) + math.sin(yaw) * (b["pos_y"] - p.pos_y)
        ),
    )
    site = Campus(ext, [observation(msg)], last["id"])
    if len(site.front) < 2 or len(site.back) < 2 or site.target in site.front:
        raise ValueError("无法确定双排楼与中央入口")
    distance = sum(site.aisle) / 2
    if not 20 < distance < 75 or site.aisle[1] - site.aisle[0] < site.length + 4:
        raise ValueError("楼间停车空间或行驶距离异常")
    half = site.width / 2 + config.SURVEY_MAX_OFFSET_M + 0.8
    corridor = box(-half, -site.length / 2 - 0.5, half, distance + site.length / 2 + 1.5)
    if not site.geometry.covers(corridor):
        raise ValueError("中央通道未通过楼体、区域和开场障碍物检查")
    return site, distance


def obstacle_gap(site, msg, station, cross):
    """逐帧检查本车前方通道，保守预留物体在未来两秒内的移动范围。"""
    car = msg.main_vehicle
    nearest = math.inf
    hit = None
    for obj in msg.obstacles:
        if obj.type.value in CAR_TYPES and obj.id == car.id:
            continue
        if obj.type.value == 12:
            continue
        values = (obj.pos_x, obj.pos_y, obj.vel_x, obj.vel_y, obj.width, obj.length)
        if not all(math.isfinite(v) for v in values):
            return 0, "障碍物数据无效"
        x, y = site.frame.local(obj.pos_x, obj.pos_y)
        x2, y2 = site.frame.local(obj.pos_x + 2 * obj.vel_x, obj.pos_y + 2 * obj.vel_y)
        r = max(0.55, math.hypot(obj.width, obj.length) / 2)
        side = site.width / 2 + 0.75 + r
        if min(x, x2) > max(0, cross) + side or max(x, x2) < min(0, cross) - side:
            continue
        if max(y, y2) + r < station - site.length / 2:
            continue
        d = min(y, y2) - station - r - site.length / 2
        if d < nearest:
            nearest = d
            hit = f"{obj.type.name} #{obj.id}"
    return nearest, hit


class SurveyDrive:
    def __init__(self, static, msg, speed, *, limits=None):
        config.check_survey_speed(speed)
        self.limits = limits
        self.ramp_rate = config.SURVEY_ACCEL_MPS2
        self.stop_decel = config.SURVEY_BRAKE_MPS2
        if limits is not None:
            speed = min(speed, limits.speed * 0.92)
            config.check_survey_speed(speed)
            self.ramp_rate = min(self.ramp_rate, limits.accel)
            self.stop_decel = min(self.stop_decel, limits.decel)
        self.site, self.limit = derive_course(static, msg)
        self.scene = msg.scene_status.sub_scene_name  # 仅用于检测本轮采集中途切换地图
        self.cams = camera_map(msg)
        self.speed = speed
        self.speed_limit = min(4.0, speed + 0.85, limits.speed if limits else math.inf)
        self.start = msg.scene_status.used_time
        self.stage = "检查"
        self.previous = None
        self.accel = 0.0
        self.station = self.cross = self.yaw_error = 0.0
        self.peak_cross = self.peak_speed = self.peak_station = 0.0
        self.pedal = self.ref = 0.0
        self.started = None
        self.first_move = None
        self.reason = None
        self.parked = False
        self.settle = Standstill()
        self.ground = None
        self.nearest = None
        self.object_id = None
        self.history = deque()
        self.stale = 0
        self.armed = False

    def settings(self):
        return {
            "target_speed_mps": self.speed,
            "stop_on_overspeed_mps": self.speed_limit,
            "target_accel_mps2": self.ramp_rate,
            "braking_decel_mps2": self.stop_decel,
            "distance_m": self.limit,
            "cameras": self.cams,
            "start_xy": self.site.frame.world(0, 0),
            "finish_xy": self.site.frame.world(0, self.limit),
            "heading_deg": self.site.yaw,
            "entry_bounds_m": self.site.gap,
            "aisle_bounds_m": self.site.aisle,
        }

    def result(self):
        return {
            "completed": self.parked
            and self.reason == "到达楼间"
            and abs(self.station - self.limit) < 2.0,
            "reason": self.reason,
            "parked": self.parked,
            "progress_m": self.station,
            "max_progress_m": self.peak_station,
            "max_abs_cross_m": self.peak_cross,
            "max_speed_mps": self.peak_speed,
        }

    def halt(self, reason):
        # 到站制动中仍可升级为保护停车。保护停车一旦触发，本轮禁止再次起步。
        if self.reason is None or (self.reason == "到达楼间" and not self.parked):
            self.reason = reason
            self.stage = "制动"

    def stopped_command(self, msg):
        car = msg.main_vehicle
        self.ref = self.pedal = 0.0
        if not math.isfinite(car.speed):
            return VehicleControl(gear=car.gear, brake=0.08)
        if abs(car.speed) > config.QUIET_SPEED_MPS:
            self.settle = Standstill()
            if self.reason == "到达楼间":
                # 扣除响应滞后和停车余量，按剩余距离连续修正制动。
                # 首轮实采滑行减速约 0.25 m/s²，刹车踏板 0.03 时总减速约 1.6 m/s²。
                remaining = max(0.15, self.limit - self.station - 0.13 - 0.12 * abs(car.speed))
                decel = car.speed**2 / (2 * remaining)
                brake = min(0.055, max(0.012, (decel - 0.25) / 45.0))
                if self.limits:
                    brake = min(brake, max(0.004, (0.8 * self.limits.accel_mps2 - 0.25) / 45))
            else:
                brake = min(0.25, 0.045 + 0.06 * abs(car.speed))
            return VehicleControl(gear=car.gear, brake=brake)
        command = self.settle.update(msg)
        if car.gear == GearMode.PARKING and abs(car.speed) <= config.QUIET_SPEED_MPS:
            self.parked = True
            self.stage = "驻车"
        return command

    def _check(self, msg, images):
        status, car, p = msg.scene_status, msg.main_vehicle, msg.pose_gnss
        t = status.used_time
        if status.sub_scene_name != self.scene:
            return "场景切换"
        if not all(
            math.isfinite(v)
            for v in (t, car.speed, p.pos_x, p.pos_y, p.ori_z, car.brake, status.time_limit)
        ):
            return "定位、时间或速度无效"
        self.cross, self.station = self.site.frame.local(p.pos_x, p.pos_y)
        self.yaw_error = math.remainder(p.ori_z - self.site.yaw, 360)
        self.peak_cross = max(self.peak_cross, abs(self.cross))
        self.peak_station = max(self.peak_station, self.station)
        self.peak_speed = max(self.peak_speed, abs(car.speed))
        self.ground = self.nearest = self.object_id = None
        if self.previous:
            last, v, x, y = self.previous
            dt = t - last
            self.stale = self.stale + 1 if dt <= 0 else 0
            if dt < 0 or dt > 0.5 or self.stale > 2:
                return "仿真重开或帧间隔异常"
            if (
                math.hypot(self.cross - x, self.station - y)
                > 0.25 + max(3.0, self.speed_limit) * dt
            ):
                return "定位跳变"
            if dt > 0:
                self.accel = (car.speed - v) / dt
        if self.reason and (self.reason != "到达楼间" or abs(car.speed) <= config.QUIET_SPEED_MPS):
            return self.reason
        if t - self.start >= config.SURVEY_TIMEOUT_S or t >= status.time_limit - 6:
            return "到达测绘时限"
        if self.station < -0.12 or car.speed < -0.25:
            return "检测到后溜"
        if (
            abs(self.cross) > config.SURVEY_MAX_OFFSET_M
            or abs(self.yaw_error) > config.SURVEY_MAX_YAW_DEG
        ):
            return "横向偏差或航向超限"
        if car.speed > self.speed_limit:
            return "超出低速范围"
        if self.armed and car.gear != GearMode.DRIVE:
            return "行进中挡位变化"
        if car.gear == GearMode.REVERSE:
            return "非预期倒挡"
        if camera_map(msg) != self.cams:
            return "相机配置变化"
        frames = {im.id: im.frame for im in images}
        for cam in msg.sensor.ego_rgb_cams:
            if cam.id not in (self.cams[k] for k in ("front", "left", "right")):
                continue
            frame = frames.get(cam.id)
            if (
                not isinstance(frame, np.ndarray)
                or frame.shape != (cam.image_height, cam.image_width, 3)
                or frame.dtype != np.uint8
            ):
                return "前视或侧视缺帧"
        self.ground = ground_score(frames[self.cams["front"]])
        gap, self.object_id = obstacle_gap(self.site, msg, self.station, self.cross)
        self.nearest = gap if math.isfinite(gap) else None
        if gap < 3.0 + max(0, car.speed) * 0.6 + car.speed**2 / 2:
            return "前方障碍 " + str(self.object_id)
        if self.ground < 0.76:
            return "前方地面特征异常"
        if self.reason:
            return self.reason
        # 正常停车先按剩余距离降速，再预留响应时间和停车余量。障碍物沿用上方更大的保护距离。
        v = max(0, car.speed)
        stop_distance = 0.22 + 0.20 * v + v**2 / (2 * self.stop_decel)
        if self.station >= self.limit - stop_distance:
            return "到达楼间"
        self.history.append((t, self.station))
        while self.history and t - self.history[0][0] > 8.0:
            self.history.popleft()
        if (
            self.history
            and t - self.history[0][0] > 7.5
            and self.station - self.history[0][1] < 0.12
        ):
            return "长时间无前移"
        return None

    def update(self, msg, images):
        car = msg.main_vehicle
        t = msg.scene_status.used_time
        try:
            reason = self._check(msg, images)
        except (TypeError, ValueError, cv2.error) as exc:
            reason = f"传感器异常 {exc}"
        dt = min(max(t - self.previous[0], 0), 0.15) if self.previous else 0.0
        self.previous = t, car.speed, self.cross, self.station
        if reason:
            self.halt(reason)
            return self.stopped_command(msg)
        if t - self.start < 0.35 or car.gear != GearMode.DRIVE:
            if t - self.start > 2.5:
                self.halt("未确认 D 挡")
                return self.stopped_command(msg)
            return VehicleControl(gear=GearMode.DRIVE, brake=config.HOLD_BRAKE)
        self.armed = True
        if self.started is None:
            self.started = t
        age = t - self.started
        if age < 0.15 or car.brake > 0.10 or (self.first_move is None and car.brake > 0.005):
            self.stage = "松刹"
            self.pedal = 0
            return VehicleControl(gear=GearMode.DRIVE)
        # 由位移判别首动，避免零速回显噪声造成反复重新起步。
        if self.first_move is None and (self.station > 0.025 or car.speed > 0.22):
            self.first_move = t
        # 首轮起步脉冲已达到 0.74 m/s。给少量余量，防止误判为超调而完全断油。
        # 按实际首动时刻起算，静摩擦期间不累积加速需求。
        moving_s = t - self.first_move if self.first_move is not None else 0.0
        ramp = 0.90 + self.ramp_rate * moving_s
        self.ref = min(self.speed, ramp, math.sqrt(1.6 * max(0.0, self.limit - self.station)))
        error = self.ref - car.speed
        brake = 0.0
        if self.first_move is None:
            self.stage = "起步"
            still = self.station < 0.005 and abs(car.speed) < 0.03 and abs(self.accel) < 0.4
            self.pedal = 0.0074 if age >= 2 and self.pedal > 0 and still else 0.0070
        elif error < -0.08 or (self.accel > 2.0 and error < 0.35):
            self.stage = "减速"
            self.pedal = 0.0
            if error < -0.20:
                brake = min(0.04, 0.018 * (-error))
        elif moving_s < 0.20:
            self.stage = "起步"
            self.pedal = 0.0035
        else:
            self.stage = "直行" if self.ref >= self.speed - 0.01 else "调速"
            desired = max(-0.8, min(self.ramp_rate, 1.8 * error))
            change = max(-0.002, min(0.00065, 0.006 * (desired - self.accel) * dt))
            self.pedal = min(0.075, max(0, self.pedal + change))
            if self.accel > 2.0:
                self.pedal *= 0.55
            # 首轮实采在首动后约 1.1 秒出现第二次加速峰值，限制这段时间的补油。
            if moving_s < 1.1 or car.speed < 0.12:
                self.pedal = min(self.pedal, 0.0074)
        if self.limits:
            if moving_s < 1.1:
                self.pedal = min(self.pedal, self.limits.launch_cap)
            if self.accel >= 0.84 * self.limits.accel_mps2 or car.speed >= self.limits.speed * 0.97:
                self.pedal = 0
            brake = min(brake, max(0.004, (self.limits.decel - 0.25) / 45))
        # MetaCar 顺时针航向、向右转向均为正。只做小幅直行修正。
        steer = max(-0.085, min(0.085, -0.09 * self.cross - 0.016 * self.yaw_error))
        return VehicleControl(gear=GearMode.DRIVE, throttle=self.pedal, brake=brake, steering=steer)
