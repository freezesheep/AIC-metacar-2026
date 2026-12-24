"""导航逐帧的输入、车体净空、障碍物及近处路面检查。"""

from __future__ import annotations

import json
import math

import cv2
import numpy as np
import shapely
from metacar import ObstacleType

import config
from navigation.campus import Frame
from navigation.map_builder import CAR_TYPES, ROAD_USER_TYPES, SLOT
from perception.camera import GroundProjection
from perception.ocr import board_present


def front_camera(msg, frames, expected=None, *, text_only=False):
    """OCR 只看唯一匹配的前视图。行驶和投影另需有效、稳定的标定。"""
    images = {}
    for item in frames:
        key = str(item.id)
        images[key] = item.frame if key not in images else None
    candidates, errors = [], []
    cameras = msg.sensor.ego_rgb_cams
    ids = [str(cam.id) for cam in cameras]
    for cam in cameras:
        if expected is not None and str(cam.id) != str(expected["id"]):
            continue
        yaw = cam.orientation.ori_z
        if not math.isfinite(yaw) or abs(math.remainder(yaw, 360)) > 3:
            continue
        if ids.count(str(cam.id)) != 1:
            errors.append(f"前视相机 {cam.id} 标定编号重复")
            continue
        image = images.get(str(cam.id))
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or min(image.shape[:2]) < 32
        ):
            errors.append(f"前视相机 {cam.id} 缺帧或图像无效")
            continue
        if text_only:
            candidates.append(((abs(math.remainder(yaw, 360)), -image.size, str(cam.id)), None, image))
            continue
        # 与 opening.json 相同，将无效的 NaN/Inf 记作 null，允许独立使用另一组内参。
        data = json.loads(cam.model_dump_json())
        try:
            model = GroundProjection.from_camera(data, image.shape)
        except ValueError as exc:
            errors.append(f"相机 {cam.id} {exc}")
            continue
        if expected is not None:
            before = GroundProjection.from_camera(expected, expected["frame_shape"])
            if not before.compatible(model):
                raise ValueError(f"前视相机 {cam.id} 安装位置或投影变化")
        data["frame_shape"] = list(image.shape)
        rank = (abs(model.yaw), -image.size, str(cam.id))
        candidates.append((rank, data, image))
    if not candidates:
        raise ValueError("，".join(errors) or "未找到匹配的前视相机")
    if len(candidates) > 1:
        # 只在未锁定且同时存在多路有效前视时比较任务牌。侧视不能代替前视。
        showing = [item for item in candidates if board_present(item[2])]
        candidates = showing or candidates
    _, data, image = min(candidates, key=lambda row: row[0])
    return data, image


class MotionMonitor:
    def __init__(self):
        self.last = None
        self.origin = None
        self.at_start = True
        self.dt = self.accel = 0.0
        self.speed_drop = 0.0
        self.stale = 0
        self.speed_peak = self.accel_peak = 0.0

    def read(self, msg, *, holding=False, starting=False):
        """返回是否需要在首次起步前等待帧恢复。驶离起点后本轮不再开放此分支。"""
        status, p, car = msg.scene_status, msg.pose_gnss, msg.main_vehicle
        t, v = status.used_time, car.speed
        if (
            not all(
                math.isfinite(a)
                for a in (t, v, p.pos_x, p.pos_y, p.ori_z, car.brake, status.time_limit)
            )
            or t < 0
        ):
            raise ValueError("定位、时间或速度无效")
        if self.origin is None:
            self.origin = p.pos_x, p.pos_y, p.ori_z
        x0, y0, yaw0 = self.origin
        self.at_start = self.at_start and (
            abs(v) <= config.PARK_SPEED_MPS
            and math.hypot(p.pos_x - x0, p.pos_y - y0) <= config.START_DRIFT_M
            and abs(math.remainder(p.ori_z - yaw0, 360)) <= 0.2
        )
        start_gap = False
        if self.last is not None:
            last_t, last_v, x, y = self.last
            self.dt = t - last_t
            self.speed_drop = last_v - v
            self.stale = self.stale + 1 if self.dt == 0 else 0
            # 保留原有静止制动豁免。仅首发原地遇到正向长间隔时另外通知控制器等帧。
            stationary = (
                max(abs(last_v), abs(v)) <= config.QUIET_SPEED_MPS
                and math.hypot(p.pos_x - x, p.pos_y - y) <= 0.03
            )
            long_gap = self.dt > config.MAX_CONTROL_INTERVAL_S
            start_gap = starting and self.at_start and stationary and long_gap
            invalid = (long_gap and not start_gap) or self.stale > 2
            if self.dt < 0 or (invalid and not (holding and stationary)):
                self.last = (t, v, p.pos_x, p.pos_y)
                self.accel = 0.0
                raise ValueError("时间戳或帧间隔异常")
            if (
                math.hypot(p.pos_x - x, p.pos_y - y)
                > 0.35 + (max(abs(v), abs(last_v)) + 1.5) * self.dt
            ):
                raise ValueError("定位跳变")
            if self.dt > 0:
                self.accel = (v - last_v) / self.dt
        self.last = (t, v, p.pos_x, p.pos_y)
        self.speed_peak = max(self.speed_peak, abs(v))
        self.accel_peak = max(self.accel_peak, abs(self.accel))
        return start_gap

    def impact(self, car, last_brake):
        """速度在一帧内异常跌落。只用反馈和已发指令，不依赖平台赛后碰撞记录。"""
        if not 0 < self.dt <= 0.25 or self.speed_drop < 0.35:
            return False
        was_braking = max(car.brake, last_brake) > 0.005
        # 紧急制动也可能产生很高的负加速度，不能据此误判碰撞。
        threshold = 16.0 if max(car.brake, last_brake) > 0.07 else config.IMPACT_DECEL_MPS2
        if self.speed_drop >= 0.7 and self.accel <= -threshold:
            return True
        return not was_braking and self.accel < -5.0 and car.speed <= self.speed_drop * 0.35


def _platform_shapes(site, msg, kinds, *, exclude_indices=(), temporary=None):
    """只投影指定类型，忽略无关标记及主车自身。建图前使用世界坐标。"""
    frame = site.frame if site is not None else Frame(0.0, 0.0, 0.0)
    for index, obj in enumerate(msg.obstacles):
        if index in exclude_indices or obj.type.value not in kinds:
            continue
        if obj.type.value in CAR_TYPES and obj.id == msg.main_vehicle.id:
            continue
        item = obj.model_dump(mode="json")
        if not all(
            math.isfinite(v)
            for v in (obj.pos_x, obj.pos_y, obj.vel_x, obj.vel_y, obj.length, obj.width, obj.ori_z)
        ):
            raise ValueError("障碍物数据无效")
        shape = frame.rectangle(item, obstacle=True)
        moving = obj.type.value != SLOT and math.hypot(obj.vel_x, obj.vel_y) > 0.02
        if moving:
            item.update(pos_x=obj.pos_x + 2 * obj.vel_x, pos_y=obj.pos_y + 2 * obj.vel_y)
            shape = shape.union(frame.rectangle(item, obstacle=True)).convex_hull
        if temporary is not None and (moving or obj.type.value in ROAD_USER_TYPES or obj.type.value == SLOT):
            temporary.append(shape)
            continue
        yield shape


def obstacles(site, msg, *, include_slots=True, exclude_indices=(), temporary=None):
    """仅排除已经过时空校验的目标。规划时可分出不允许触发改停的临时约束。"""
    kinds = CAR_TYPES | ROAD_USER_TYPES | {ObstacleType.ROAD_OBSTACLE.value}
    if include_slots:
        kinds.add(SLOT)
    return list(_platform_shapes(site, msg, kinds, exclude_indices=exclude_indices, temporary=temporary))


def bay_occupied(site, msg, bay, roadblocks):
    """即使调用方只传入视觉轮廓，也独立复核平台车位占用。"""
    return any(bay.shape.distance(o) < 0.05 for o in roadblocks) or any(
        bay.shape.distance(o) < 0.05 for o in _platform_shapes(site, msg, CAR_TYPES | ROAD_USER_TYPES)
    )


def body(site, pose):
    x, y, h = pose
    dx, dy = math.cos(h), math.sin(h)
    a, b = site.length / 2, site.width / 2
    return shapely.Polygon(
        [
            (x + i * dx - j * dy, y + i * dy + j * dx)
            for i, j in ((a, b), (a, -b), (-a, -b), (-a, b))
        ]
    )


def path_gap(site, tracker, pose, objects, horizon, *, margin=config.BODY_MARGIN_M) -> float:
    """沿实际弯道检查当前和未来整车矩形，返回首次侵入安全裕量前可行驶的距离。"""
    if not objects:
        return math.inf
    end = int(np.searchsorted(tracker.points[:, 3], tracker.s + horizon, side="right"))
    # 只投影前方，不能让刚绕过的物体因一两个旧轨迹点再次触发重规划。
    ahead = tracker.points[tracker.index:end]
    ahead = ahead[ahead[:, 3] > tracker.s]
    poses = np.vstack((pose, ahead[:, :3]))
    line = shapely.LineString(poses[:, :2]) if len(poses) > 1 else shapely.Point(*pose[:2])
    curvature = max(1 / config.TURN_RADIUS_M, float(np.max(abs(ahead[:, 4]), initial=0)))
    pad = margin + 0.5 * config.PATH_STEP_M * (1 + site.radius * curvature)
    nearby = [o for o in objects if line.distance(o) <= site.radius + pad]
    if not nearby:
        return math.inf
    headings = poses[:, 2]
    axis = np.column_stack((np.cos(headings), np.sin(headings)))
    a = axis * (site.length / 2)
    b = np.column_stack((-axis[:, 1], axis[:, 0])) * (site.width / 2)
    boxes = shapely.polygons(poses[:, None, :2] + np.stack((a + b, a - b, -a - b, -a + b), axis=1))
    distances = np.r_[0.0, ahead[:, 3] - tracker.s]
    first = len(boxes)
    for obj in nearby:
        hits = np.flatnonzero(shapely.dwithin(boxes[:first], obj, pad))
        if hits.size:
            first = int(hits[0])
            if first == 0:
                return 0.0
    return float(distances[first]) if first < len(boxes) else math.inf


def path_blocked(site, tracker, pose, objects, speed, limits):
    horizon = max(10, 2.0 + 0.6 * speed + speed**2 / (2 * min(limits.decel, 1.25)))
    return math.isfinite(path_gap(site, tracker, pose, objects, horizon))


def _near_clear(valid, model, half_width):
    """将车头前方的检查带沿光轴投影，随主点、安装偏移和宽高比移动。"""
    h, w = valid.shape
    c = math.cos(model.yaw)
    horizon = model.cy * h
    center = w * (model.cx - model.fx * math.tan(model.yaw))
    slope = model.fx * w / (model.fy * h * model.z * c)
    # 在地平线与车头之间检查六个横带，保留原标定的 6～35 像素纵向范围。
    bottom = min(round(horizon) + 36, int(h * 400 / 480))
    if bottom - horizon < 12:
        return False
    for strip in np.array_split(np.arange(round(horizon) + 6, bottom), 6):
        y = int(strip[0])
        scale = (y - horizon) * slope
        u = center + model.y * scale
        left, right = round(u - half_width * scale), round(u + half_width * scale)
        if not 0 <= left < right <= w or valid[strip, left:right].mean() < 0.76:
            return False
    return True


def road_visible(site, tracker, pose, frame, camera, speed, limits):
    """只核实路线投影和前视信号。路面颜色、阴影和普通物体均不用于避障。"""
    view = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)
    valid = (view.max(axis=2) > 3) & (view.min(axis=2) < 252)
    # 仅保留成片的黑屏或过曝，忽略车辆经过的短小深色纹理。
    valid = cv2.morphologyEx(
        valid.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8)
    )
    x, y, h = pose
    c, s = math.cos(h), math.sin(h)
    model = GroundProjection.from_camera(camera, frame.shape)
    if not _near_clear(valid, model, site.width / 2 + 0.85):
        return False
    # 每次只允许通过当前视野覆盖的近场，下一控制帧重新检查。
    scope = max(7.0, 2.5 + 0.35 * speed + speed * speed / (2 * limits.decel))
    rows = tracker.ahead(scope + 1.5)
    delta = rows[:, :2] - (x, y)
    forward = delta[:, 0] * c + delta[:, 1] * s
    right = delta[:, 0] * s - delta[:, 1] * c
    depth, u, v = model.project(forward[:, None], right[:, None] + [-0.8, 0.0, 0.8])
    nearest = max(2.1, model.near_depth)
    use = depth.min(axis=1) > nearest
    if not use.any():
        # 只在终点已经进入车头近场时退回上面的视野检查。
        return nearest <= scope - model.x and tracker.end - tracker.s <= model.x + nearest + 0.45
    us = np.rint(u[use] * valid.shape[1]).astype(int)
    vs = np.rint(v[use] * valid.shape[0]).astype(int)
    if (us < 1).any() or (us > 158).any() or (vs < 1).any() or (vs > 118).any():
        return False
    sample = valid[vs, us]
    return bool(sample.mean() >= 0.78 and sample.any(axis=1).all())
