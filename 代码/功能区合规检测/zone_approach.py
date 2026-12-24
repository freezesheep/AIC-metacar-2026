"""仅用于元动力功能区入口。沿起始航向短距离低速读牌，任何停车原因都锁定本轮。"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from metacar import GearMode, VehicleControl

from zone_board import detect_board
from zone_capture import HOLD_BRAKE, Standstill
from zone_map import valid_rectangle
from zone_pedals import Pedals

CRUISE_MPS = 0.85
MAX_SPEED_MPS = 1.40
MAX_TRAVEL_M = 5.6
BOUNDARY_GAP_M = 1.55
TARGET_WIDTH = 0.34          # 640 像素前视约 218 px。上轮实采 188 px 时字高已有 12～13 px
TOP_MARGIN = 0.11            # 留出顶边，防止第一行出画
TIMEOUT_S = 23.0
PARK_PHOTOS_S = 0.8


def angle(deg):
    return (deg + 180) % 360 - 180


def local_xy(x, y, origin):
    """平台航向从 +X 顺时针为正，返回前向、左向距离。"""
    x0, y0, yaw = origin
    a = math.radians(yaw)
    return ((x-x0) * math.cos(a) - (y-y0) * math.sin(a),
            (x-x0) * math.sin(a) + (y-y0) * math.cos(a))


def ray_entry(origin, obj):
    """起点射线与旋转矩形的首次交点。扩张矩形用于保守检查车身经过的范围。"""
    center = obj["pos_x"], obj["pos_y"], obj["ori_z"]
    x, y = local_xy(*origin[:2], center)
    a = math.radians(origin[2] - center[2])
    lo, hi = 0.0, math.inf
    for p, v, half in ((x, math.cos(a), obj["length"]/2),
                       (y, -math.sin(a), obj["width"]/2)):
        if abs(v) < 1e-8:
            if abs(p) > half:
                return math.inf
            continue
        t1, t2 = (-half - p) / v, (half - p) / v
        lo, hi = max(lo, min(t1, t2)), min(hi, max(t1, t2))
        if lo > hi:
            return math.inf
    return lo


def approach_limit(extension, origin, car):
    """只沿正前方接近入口。限制车身停在区域外，给地图误差和制动留余量。"""
    regions = extension["regions"]
    objects = regions + extension["buildings"]
    if not all(valid_rectangle(r) for r in objects):
        raise ValueError("地图存在无效边界")
    if not all(math.isfinite(v) and v > 0 for v in (car.length, car.width)):
        raise ValueError("主车尺寸无效")
    front = [(ray_entry(origin, r), r["id"]) for r in regions if r["type"] == 2]
    visible = [(d, key) for d, key in front if math.isfinite(d)]
    if not visible:
        raise ValueError("正前方没有可接近的功能区")
    distance, zone_id = min(visible)
    if (not zone_id or sum(key == zone_id for _, key in front) != 1
            or sum(abs(d-distance) < 0.2 for d, _ in visible) > 1):
        raise ValueError("入口对应的功能区不明确")
    # 沿行驶方向取前端距离，横向向两边各扩半车宽，考虑斜向边界。
    limit = MAX_TRAVEL_M
    for obj in objects:
        delta = math.radians(obj["ori_z"] - origin[2])
        expanded = dict(obj, length=obj["length"] + abs(math.sin(delta))*car.width,
                        width=obj["width"] + abs(math.cos(delta))*car.width)
        limit = min(limit, ray_entry(origin, expanded) - car.length/2 - BOUNDARY_GAP_M)
    return zone_id, distance, max(0.0, limit)


def front_camera(specs):
    """按相机朝向选前视，兼容任意编号和相机顺序。"""
    usable = [s for s in specs if s["orientation"].get("ori_z") is not None
              and abs(angle(s["orientation"]["ori_z"])) <= 8]
    return min(usable, key=lambda s: abs(angle(s["orientation"]["ori_z"])), default=None)


def clear_ground(frame):
    """实采入口为浅色平地。只检查车头前方梯形区域的大块遮挡，不能替代完整避障。"""
    h, w = frame.shape[:2]
    patch = frame[round(.635*h):round(.86*h), round(.27*w):round(.73*w)]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(cv2.resize(patch, (128, 72)), cv2.COLOR_BGR2HSV)
    # 近区路面通常低饱和度，远处功能区的淡蓝色地面也允许通过。
    mask = (hsv[:, :, 2] < 76) | (hsv[:, :, 1] > 125)
    corridor = np.abs(np.arange(128) - 64) <= (26 + np.arange(72)[:, None]*.50)
    hits = (mask & corridor).astype(np.uint8)
    return cv2.countNonZero(hits) < 0.04 * corridor.sum() and not np.any(hits.sum(axis=0) > 34)


@dataclass
class Sight:
    image: np.ndarray | None = None
    box: tuple | None = None
    clear: bool = False
    camera_id: str | None = None


def observe(msg, cameras):
    spec = front_camera([cam.model_dump(mode="json") for cam in msg.sensor.ego_rgb_cams])
    if not spec:
        return Sight()
    matches = [c.frame for c in cameras if c.id == spec["id"]]
    if len(matches) != 1:
        return Sight()
    frame = matches[0]
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.shape != (spec["image_height"], spec["image_width"], 3) or frame.size == 0):
        return Sight()
    return Sight(frame, detect_board(frame), clear_ground(frame), spec["id"])


class Approach:
    """等待牌面加载 → 确认 D 挡 → 直行 → 制动 → 确认 P 挡 → 多帧近拍。"""

    def __init__(self, extension):
        self.extension = extension
        self.stage = "等牌"
        self.start = self.last = self.previous_speed = None
        self.origin = self.zone_id = self.entry = None
        self.limit = self.station = self.cross = self.target = 0.0
        self.accel = None
        self.goal = self.initial_width = self.last_box = None
        self.camera_id = None
        self.confirmed = 0
        self.ready_at = self.parked_at = self.brake_at = None
        self.parked_xy = None
        self.reason = None
        self.failed = self.done = False
        self.pedals = Pedals()
        self.hold = Standstill()

    def stop(self, reason, failed=True):
        if self.reason is None or (failed and not self.failed):
            self.reason = reason
            self.failed = failed
            self.stage = "制动"
            self.target = 0.0
            self.brake_at = self.last

    def _brake(self, msg, dt):
        car = msg.main_vehicle
        t = msg.scene_status.used_time
        if self.brake_at is None:
            self.brake_at = t
        if not math.isfinite(car.speed):
            self.hold = Standstill()
            cmd = VehicleControl(gear=car.gear, brake=0 if car.gear == GearMode.PARKING else .08)
        elif car.gear != GearMode.PARKING and abs(car.speed) > 0.15:
            self.hold = Standstill()
            self.parked_at = None
            _, brake = self.pedals.update(car.speed, 0.0, dt)
            if self.failed:
                brake = max(brake, 0.09)
            cmd = VehicleControl(gear=car.gear, brake=max(HOLD_BRAKE, brake))
        else:
            cmd = self.hold.update(msg)
        if car.gear == GearMode.PARKING and abs(car.speed) <= 0.10:
            xy = msg.pose_gnss.pos_x, msg.pose_gnss.pos_y
            if self.parked_at is None:
                self.parked_at = t
                self.parked_xy = xy
            elif math.dist(self.parked_xy, xy) > .025:
                self.stop("P 挡后位移异常")
            self.stage = "驻车近拍" if not self.failed else "保护驻车"
            self.done = t - self.parked_at >= PARK_PHOTOS_S
        else:
            self.parked_at = None
            self.stage = "制动"
        if t - self.brake_at > 5.0 and not self.done:
            self.stop("制动超时或未确认驻车")
            self.done = True
        return cmd

    def _target_position(self, sight):
        x, y, w, h = sight.box
        height, width = sight.image.shape[:2]
        if (x <= .035*width or x+w >= .965*width or y <= TOP_MARGIN*height
                or w >= TARGET_WIDTH*width):
            self.stop("牌面达到近拍范围", False)
            return
        # 不假定立杆与地图边界重合。行驶中按观测到的放大率，预估留足顶边时的拍摄点。
        ratio = w/self.initial_width
        if ratio > 1.23 and self.station > 0.65:
            depth = self.station / (ratio-1)
            growth = min(TARGET_WIDTH*width/w,
                         (.5-TOP_MARGIN)*height/max(1, .5*height-y))
            prediction = self.station + depth*(1 - 1/max(growth, 1))
            self.goal = min(self.limit, prediction)
        else:
            self.goal = self.limit
        remaining = self.goal - self.station
        v = max(0.0, self.previous_speed)
        if remaining <= 0.075 + 0.22*v + v*v/(2*1.05):
            self.stop("到达预计拍摄点" if self.goal < self.limit else "到达直行距离上限", False)
            return
        self.target = min(CRUISE_MPS, max(0.30, 0.65*remaining))

    def _drive(self, msg, sight, dt):
        car, t = msg.main_vehicle, self.last
        if sight.image is None or not sight.clear or sight.box is None:
            self.confirmed = 0
            self.last_box = None
            if self.stage != "等牌":
                self.stop("前视失效、无法锁定唯一规则牌或近区遮挡")
            elif t - self.start >= 3.0:
                self.stop("等牌超时，无法确认唯一规则牌或近区通行条件")
            return
        x, y, w, h = sight.box
        height, width = sight.image.shape[:2]
        if abs(x+w/2-width/2) > width*.24 or y+h/2 > .57*height:
            self.stop("规则牌偏离正前方")
            return
        if self.last_box:
            a, b, c, d = self.last_box
            if (not 0.74 <= w/c <= 1.32 or abs((x+w/2)-(a+c/2)) > .09*width
                    or abs((y+h/2)-(b+d/2)) > .10*height):
                self.stop("牌框位置或尺寸跳变")
                return
        self.last_box = sight.box
        if self.camera_id is not None and self.camera_id != sight.camera_id:
            self.stop("前视相机编号改变")
            return
        self.camera_id = sight.camera_id
        if self.stage == "等牌":
            if dt > 0:
                self.confirmed += 1
            if self.confirmed < 3 or t - self.start < .25 or abs(car.speed) > .10:
                return
            self.initial_width = w
            self.stage = "确认D挡"
        if self.stage == "确认D挡":
            if w >= TARGET_WIDTH*width or y <= TOP_MARGIN*height:
                self.stop("起点牌面已经足够大", False)
                return
            if car.gear != GearMode.DRIVE:
                if t - self.start > 4.0:
                    self.stop("未确认 D 挡")
                return
            self.ready_at = t
            self.stage = "靠近"
        if car.gear != GearMode.DRIVE:
            self.stop("行驶挡位异常")
        elif t-self.ready_at > 6 and self.station < .10:
            self.stop("未能正常起步")
        elif self.station > 1.6 and w < 1.06*self.initial_width:
            self.stop("前进后牌面未明显放大")
        else:
            self._target_position(sight)

    def update(self, msg, sight: Sight, *, halt=False):
        status, car, pose = msg.scene_status, msg.main_vehicle, msg.pose_gnss
        t = status.used_time
        if self.done:
            return self.hold.update(msg)
        if not math.isfinite(t) or t < 0:
            self.stop("仿真时间无效")
            return self.hold.update(msg)
        if self.start is None:
            self.start = t
        dt = 0.0 if self.last is None else t-self.last
        if dt < 0 or dt > .35:
            self.stop("仿真时间跳变")
        self.last = t
        values = pose.pos_x, pose.pos_y, pose.ori_z, car.speed
        valid = all(math.isfinite(v) for v in values)
        self.accel = None
        if valid:
            if self.previous_speed is not None and 1e-6 < dt <= .35:
                self.accel = (car.speed - self.previous_speed)/dt
            self.previous_speed = car.speed
            if self.origin is None:
                self.origin = values[:3]
                try:
                    self.zone_id, self.entry, self.limit = approach_limit(self.extension, self.origin, car)
                except ValueError as exc:
                    self.stop(str(exc))
            distance, self.cross = local_xy(*values[:2], self.origin)
            if (abs(distance-self.station) > .12 + 1.65*max(dt, 0)
                    or abs(self.cross) > .20 or abs(angle(values[2]-self.origin[2])) > 3):
                self.stop("定位跳变或偏离直线路径")
            self.station = distance
            if car.speed < -.25 or abs(car.speed) > MAX_SPEED_MPS or distance < -.08:
                self.stop("车速或行驶方向异常")
            if self.stage == "等牌" and abs(car.speed) > .20:
                self.stop("开始读牌时主车仍在移动")
            if distance > self.limit + .22:
                self.stop("超过直行距离保护线")
        else:
            self.stop("速度或主车位姿失效")
        if halt:
            self.stop("收到停止请求或记录异常")
        if not self.reason:
            if (t-self.start >= TIMEOUT_S or not math.isfinite(status.time_limit)
                    or status.time_limit-t < 6):
                self.stop("剩余时间不足或靠近超时")
            elif car.gear == GearMode.REVERSE:
                self.stop("初始挡位为倒挡")
            elif self.limit < .3:
                self.stop("起点已接近区域边界，原地读牌", False)
            elif self.stage == "等牌" and (abs(self.station) > .08 or t-self.start > 3.0):
                self.stop("起点未稳或未及时锁定规则牌")
            else:
                self._drive(msg, sight, dt)
        if self.reason:
            return self._brake(msg, max(0.0, min(dt, .15)))
        if self.stage == "等牌":
            return VehicleControl(gear=car.gear, brake=0 if car.gear == GearMode.PARKING else HOLD_BRAKE)
        if self.stage == "确认D挡":
            return VehicleControl(gear=GearMode.DRIVE, brake=HOLD_BRAKE)
        throttle, brake = self.pedals.update(car.speed, self.target, dt)
        return VehicleControl(gear=GearMode.DRIVE, throttle=throttle, brake=brake)

    def telemetry(self, sight):
        return dict(phase=self.stage, zone_id=self.zone_id, station_m=round(self.station, 4),
                    cross_m=round(self.cross, 4), entry_m=self.entry, limit_m=self.limit,
                    goal_m=self.goal, target_mps=self.target, accel_mps2=self.accel,
                    board_px=sight.box, ground_ok=bool(sight.clear), reason=self.reason,
                    launch_pedal=self.pedals.launch_pedal, coast_s=round(self.pedals.coast_s, 3),
                    failed=self.failed, completed=self.done and not self.failed)
