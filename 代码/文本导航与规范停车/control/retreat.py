"""直线短退的准入与逐帧复核。只退回实际驶过的走廊，不按计划路线猜测车后空间。"""

from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np
from metacar import GearMode, ObstacleType, VehicleControl
from shapely import LineString, box

import config
from control.safety import _platform_shapes, body
from control.speed import stop_control
from control.steering import local_pose
from perception.camera import GroundProjection
from perception.obstacle_vision import detect_obstacles

# 短退时保留所有可能碰撞的目标和车位，含行人、自行车及未分类物体。
_REAR_TYPES = {kind.value for kind in ObstacleType if kind != ObstacleType.ROAD_MARK}
_BRAKING_RESERVE_M = 0.30
_REAR_REUSE_M = 0.10
_REVERSE_LIMIT_MPS = 0.75


def _pose(msg):
    p = msg.pose_gnss
    return p.pos_x, p.pos_y, -math.radians(p.ori_z)


def _behind(origin, pose):
    """以后退开始时的车头方向为基准，返回后退量，并排除弯道和横向漂移。"""
    x, y, yaw = origin
    dx, dy = x - pose[0], y - pose[1]
    c, s = math.cos(yaw), math.sin(yaw)
    if (
        abs(s * dx - c * dy) > 0.12
        or abs(math.remainder(pose[2] - yaw, math.tau)) > math.radians(3)
    ):
        raise ValueError("短退路线横向偏移或航向变化过大")
    return c * dx + s * dy


def _rear_camera(msg, frames):
    cameras = msg.sensor.ego_rgb_cams
    rear = [cam for cam in cameras if abs(math.remainder(cam.orientation.ori_z - 180, 360)) <= 3]
    if len(rear) != 1:
        raise ValueError("短退需要唯一的水平后视相机")
    cam = rear[0]
    images = [item.frame for item in frames if str(item.id) == str(cam.id)]
    if len(images) != 1 or sum(str(k.id) == str(cam.id) for k in cameras) != 1:
        raise ValueError("后视相机编号重复或缺帧")
    image = images[0]
    if (
        not isinstance(image, np.ndarray) or image.dtype != np.uint8
        or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 96
        or np.ptp(image[::8, ::8, 1]) < 10
    ):
        raise ValueError("后视画面无效或缺少纹理")
    # 将车体坐标旋转 180°，保留后视安装相对该方向的偏角，复用前视地面投影。
    data = cam.model_dump(mode="json")
    p, r = data["position"], data["orientation"]
    p["x"], p["y"] = -p["x"], -p["y"]
    r["ori_z"] = math.remainder(r["ori_z"] - 180, 360)
    model = GroundProjection.from_camera(data, image.shape)
    if not 0 < model.x <= msg.main_vehicle.length / 2 + 0.25:
        raise ValueError("后视相机安装位置不适合短退")
    return image, data, model


def _rear_clear(site, image, data, model, distance):
    # 后视也按单帧候选否决，不能等待连续确认后再制动。
    half = site.width / 2 + config.BODY_MARGIN_M
    end = site.length / 2 + distance + config.BODY_MARGIN_M
    for item in detect_obstacles(image, data):
        allowance = item.radius + 2 * item.sigma
        if item.kind == "guardrail":
            dx, dy = item.half_edge
            rail = LineString([(item.forward - dx, item.right - dy),
                               (item.forward + dx, item.right + dy)])
            if rail.distance(box(0, -half, end, half)) <= allowance:
                raise ValueError("短退范围内后视发现银色护栏")
            continue
        if item.forward <= end + allowance and abs(item.right) <= half + allowance:
            raise ValueError("短退范围内后视发现障碍")

    # 检查近场完整路带。尾杠紧邻的地面可能被视野截断，盲区还必须由历史轨迹覆盖。
    near = max(site.length / 2, model.x + model.fy * model.z / (0.96 - model.cy) + 0.10)
    if near > site.length / 2 + 1.25:
        raise ValueError("后视近场盲区过大")
    forward = np.linspace(near, max(end, near + 1.0), 36)[:, None]
    depth, u, v = model.project(forward, np.linspace(-half, half, 65))
    if depth.min() <= 0 or u.min() < 0.01 or u.max() > 0.99 or v.max() > 0.99:
        raise ValueError("后视无法覆盖完整短退走廊")
    h, w = image.shape[:2]
    patch = image[(v * h).astype(int), (u * w).astype(int)]
    hue, saturation, value = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    # 车轮、深色玻璃和被裁断的锥桶可能没有可投影的完整外框。
    unknown = (value < 62) | (value > 246) | (saturation > 100) | ((hue > 75) & (saturation > 42))
    if unknown.mean() > 0.08 or cv2.erode(unknown.astype(np.uint8), np.ones((5, 4), np.uint8)).any():
        raise ValueError("后视近处路面被遮挡或光照异常")


class RetreatGuard:
    """每轮独立使用。正常前进时记录实际姿态，开始短退后只检查，不再扩充历史。"""

    def __init__(self):
        self.trace = deque(maxlen=96)
        self.origin = self.distance = None
        self.view = self.image = self.image_pose = None
        self.image_time = None
        self.frame_period = 0.25

    def record(self, msg):
        t, pose = msg.scene_status.used_time, _pose(msg)
        if self.trace:
            stamp, previous = self.trace[-1]
            gap = math.dist(previous[:2], pose[:2])
            if t < stamp or gap > 0.65 or msg.main_vehicle.speed < -config.QUIET_SPEED_MPS:
                self.trace.clear()
            elif gap < 0.04 and abs(math.remainder(pose[2] - previous[2], math.tau)) < 0.01:
                return
        self.trace.append((t, pose))

    def _check_history(self, msg, pose, remaining):
        if self.origin is not None:
            moved = _behind(self.origin, pose)
            if moved < -0.08 or abs(moved + remaining - self.distance) > 0.15:
                raise ValueError("短退里程偏离初始目标")
            return
        if abs(msg.main_vehicle.speed) > config.PARK_SPEED_MPS:
            raise ValueError("短退前车辆未停稳")
        previous = 0.0
        for stamp, past in reversed(self.trace):
            if not 0 <= msg.scene_status.used_time - stamp <= 15.0:
                break
            back = _behind(pose, past)
            if not -0.05 <= back - previous <= 0.65:
                break
            if back >= remaining + _BRAKING_RESERVE_M:
                return
            previous = back
        raise ValueError("缺少连续且足够长的已驶过直线轨迹")

    def check(self, course, msg, frames, world, remaining_m):
        """进入倒挡前和短退每一帧均调用。任一条件失效时抛出 ValueError。"""
        if not 0 <= remaining_m <= 2.0:
            raise ValueError("短退距离无效")
        pose = _pose(msg)
        self._check_history(msg, pose, remaining_m)
        site = course.site
        x, y, yaw = local_pose(site, msg)
        distance = remaining_m + _BRAKING_RESERVE_M
        end = x - distance * math.cos(yaw), y - distance * math.sin(yaw), yaw
        # 平移矩形的起终点凸包就是连续扫掠区域，包括车身两侧和停车余量。
        swept = body(site, (x, y, yaw)).union(body(site, end)).convex_hull.buffer(config.BODY_MARGIN_M)
        if not site.geometry.covers(swept):
            raise ValueError("短退扫掠区域超出通行边界")
        objects = list(_platform_shapes(site, msg, _REAR_TYPES))
        objects.extend(getattr(course, "reserved", ()))
        if getattr(course, "bay", None) is not None:
            objects.append(course.bay.shape)
        objects.extend(site.frame.to_local_shape(o) for o in (*world.confirmed, *world.pending))
        if any(swept.intersects(obj) for obj in objects):
            raise ValueError("短退车身净空不足或侵入车位")

        image, data, model = _rear_camera(msg, frames)
        if self.view is not None:
            key, old = self.view
            if key != data["id"] or not old.compatible(model):
                raise ValueError("短退中后视相机或标定发生变化")
        if np.array_equal(image, self.image):
            # 低速时仿真控制帧常快于渲染。静止可保持同图，仅限制复用期间的累计位移。
            if math.dist(pose[:2], self.image_pose[:2]) > _REAR_REUSE_M:
                raise ValueError("车辆已移动但后视画面未更新")
        else:
            _rear_clear(site, image, data, model, distance)
            now = msg.scene_status.used_time
            if self.image_time is not None and now > self.image_time:
                # 刷新变慢时立即降低目标，恢复时逐步放开。静止时同图可能持续很久。
                self.frame_period = max(0.95 * self.frame_period, min(0.35, now - self.image_time))
            self.image_time = now
            self.view = data["id"], model
            self.image, self.image_pose = image.copy(), pose
        if self.origin is None:
            self.origin, self.distance = pose, remaining_m


class ShortRetreat:
    """一次直退。换向前查定位，换向后等挡位回显，绝不把旧路线反向跟踪。"""

    def __init__(self, guard, limits, t):
        self.guard, self.limits = guard, limits
        self.start = t
        self.stage = "停稳换R"
        self.anchor = self.release = None
        self.progress = self.pedal = 0.0
        self.last_move = None
        self.reference = 0.0
        self.filtered_speed = 0.0
        self.maintain = 0.0065

    def _throttle(self, v, monitor):
        """带延迟补偿的倒挡低速反馈。车速沿倒车方向为正。"""
        dt = min(monitor.dt, 0.1)
        if dt <= 0:
            return self.pedal
        # 用测速趋势提前收油，避免临界车速附近在起步油门与近零油门之间反复切换。
        trend = (v - self.filtered_speed) / (0.12 + dt)
        self.filtered_speed += trend * dt
        accel = -monitor.accel
        if accel >= min(1.3, self.limits.accel) or v + max(0.0, accel) * 0.16 > self.reference + 0.07:
            self.maintain = min(self.maintain, 0.0065)
            return 0.0
        error = self.reference - self.filtered_speed - 0.36 * max(-0.3, trend)
        cap = max(0.0, min(config.RETREAT_THROTTLE_MAX, 1.5 * self.limits.launch_cap))
        # 持续低于目标时才缓慢增加维持油门，限制积分与踏板增量，避免累积过冲。
        self.maintain = min(cap, max(0.0, self.maintain + 0.005 * error * dt))
        desired = min(cap, max(0.0, self.maintain + 0.010 * error))
        change = min(0.009 * dt, max(-0.024 * dt, desired - self.pedal))
        return min(cap, max(0.0, self.pedal + change))

    def _settled(self, msg):
        t, xy = msg.scene_status.used_time, _pose(msg)[:2]
        speed = abs(msg.main_vehicle.speed)
        if speed > config.QUIET_SPEED_MPS:
            self.anchor = None
        elif self.anchor is None or math.dist(self.anchor[1], xy) > config.PARK_DRIFT_M:
            self.anchor = t, xy
        elif t - self.anchor[0] >= 0.20 and speed <= config.PARK_SPEED_MPS:
            return True
        return False

    def update(self, course, msg, frames, world, monitor):
        t, car = msg.scene_status.used_time, msg.main_vehicle
        speed = -car.speed
        self.reference = 0.0
        self.progress = _behind(self.guard.origin, _pose(msg))
        remaining = max(0.0, self.guard.distance - self.progress)
        if t - self.start > config.RETREAT_TIMEOUT_S:
            raise ValueError("短退或换挡超时")
        if car.gear not in (GearMode.DRIVE, GearMode.REVERSE):
            raise ValueError("短退期间非预期挡位")
        if speed < -0.16 or speed > min(self.limits.speed, _REVERSE_LIMIT_MPS):
            raise ValueError("短退方向或速度异常")
        if abs(speed) > config.QUIET_SPEED_MPS and (
            monitor.dt > 0.25 or car.gear != GearMode.REVERSE
        ):
            raise ValueError("短退时回显间隔或挡位异常")
        self.guard.check(course, msg, frames, world, remaining)
        hold = stop_control(car, decel=min(0.9, self.limits.decel))
        if self.stage == "停稳换R":
            if car.gear != GearMode.DRIVE or abs(self.progress) > 0.04:
                raise ValueError("试算后短退起点变化")
            if not self._settled(msg):
                return hold
            self.stage, self.anchor = "等待R", None
        if self.stage == "等待R":
            if car.gear != GearMode.REVERSE:
                if abs(speed) > config.PARK_SPEED_MPS:
                    return hold
                return VehicleControl(gear=GearMode.REVERSE, brake=config.HOLD_BRAKE)
            self.stage, self.release = "直退", t
        if self.stage == "等待D":
            if car.gear == GearMode.DRIVE:
                if self._settled(msg):
                    self.stage = "完成"
                return hold
            if abs(speed) > config.PARK_SPEED_MPS:
                return hold
            return VehicleControl(gear=GearMode.DRIVE, brake=config.HOLD_BRAKE)
        if car.gear != GearMode.REVERSE:
            raise ValueError("短退中倒挡回显丢失")
        if monitor.accel > config.IMPACT_DECEL_MPS2 and monitor.speed_drop < -0.25:
            raise ValueError("短退速度异常突降，疑似碰撞")

        # 速度和加速度沿倒车方向取正。保留反馈延迟与停车余量，刹停后不再补油。
        v = max(0.0, speed)
        decel = min(0.9, self.limits.decel)
        if remaining <= 0.08 + 0.25 * v + v**2 / (2 * decel):
            self.stage = "短退制动"
        if self.stage == "短退制动":
            if self._settled(msg):
                self.stage, self.anchor = "等待D", None
                return VehicleControl(gear=GearMode.DRIVE, brake=config.HOLD_BRAKE)
            return hold
        if self.last_move is None or self.progress > self.last_move[1] + 0.06:
            self.last_move = t, self.progress
        # 从零缓增油门需要时间，首次有效位移后才使用较短的停滞限时。
        timeout = 4.0 if self.last_move[1] < 0.06 else 2.2
        if t - self.last_move[0] > timeout:
            raise ValueError("短退无有效位移")
        # 两次后视刷新之间只使用重复画面位移上限的 80%，始终保留独立硬保护。
        self.reference = min(
            config.RETREAT_SPEED_MPS, 0.8 * self.limits.speed, 0.8 * _REVERSE_LIMIT_MPS,
            0.8 * _REAR_REUSE_M / self.guard.frame_period,
        )
        if v > self.reference + 0.07:
            self.pedal = 0.0
            brake = min(hold.brake, 0.004 + 0.08 * (v - self.reference - 0.07))
            return VehicleControl(gear=GearMode.REVERSE, brake=brake)
        if t - self.release < 0.15 or car.brake > 0.001:
            self.pedal = 0.0
            return VehicleControl(gear=GearMode.REVERSE)
        self.pedal = self._throttle(v, monitor)
        return VehicleControl(gear=GearMode.REVERSE, throttle=self.pedal)
