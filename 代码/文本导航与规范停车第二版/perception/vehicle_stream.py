"""异步车辆观测。图片、标定、定位与拍摄时刻始终作为一组传递。"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from time import perf_counter

import numpy as np
from shapely import Point

import config
from navigation.fusion import deduplicate_cars
from navigation.obstacle_map import ObstacleMap, PREDICT_S
from navigation.vehicle_gate import VehicleGate
from perception.camera import GroundProjection
from perception.obstacle_vision import Detection
from perception.yolo import VehicleBox, VehicleDetector


def _project_box(box: VehicleBox, model: GroundProjection, shape, *, front, ego_size):
    """返回地面观测和是否为本车引擎盖。侧视相机也被旋成了零偏航，必须显式区分。"""
    h, w = shape[:2]
    bottom = box.y + box.h
    rise = bottom - 0.5 - model.cy * h
    if rise <= 0 or min(box.w, box.h) < 3:
        return None, False
    depth = model.fy * h * model.z / rise
    across = (box.x + box.w * 0.5 - model.cx * w) * depth / (model.fx * w)
    vulnerable = box.kind in {"motorcycle", "pedestrian"}
    depth_limit = config.OBSTACLE_LOOKAHEAD_M if vulnerable else config.VEHICLE_VIEW_M
    if depth > depth_limit or math.hypot(depth, across) > config.OBSTACLE_LOOKAHEAD_M:
        return None, False
    # 画面边缘的整栋楼有时被判为客车，框底却投到墙前。先用相机高度检验真实尺度。
    # 顶部被裁掉时可见高度只会更小。给货车、客车和地面投影误差留出余量。
    height = box.h * depth / (model.fy * h)
    if height > config.VEHICLE_MAX_HEIGHT_M:
        return None, False
    c, s = math.cos(model.yaw), math.sin(model.yaw)
    width = depth * box.w / (model.fx * w)
    forward, right = model.x + c * depth - s * across, -model.y + s * depth + c * across
    if vulnerable:
        # 锥桶常被网络当成人。由接地点反推高度，可区分矮小锥桶、正常人和整面墙。
        bike = box.kind == "motorcycle"
        if (bottom >= h - 1 or box.score < config.YOLO_ROAD_USER_SCORE
                or height > 2.65 or height < (.60 if bike and not box.rider else .95)
                or not .16 <= width <= (3.4 if bike else 1.35)):
            return None, False
        radius = .40 if bike else .32
        half = max(0., width / 2 - radius)
        sigma = math.hypot(.04 * depth, max(1., 1.25 * h / 480) * depth / rise)
        return Detection(box.kind, forward, right, radius, sigma, box.score,
                         (box.x, box.y, box.w, box.h), (-s * half, c * half),
                         weak_vehicle=box.score < .50 or min(box.w, box.h) < 6), False
    weak = box.score < config.YOLO_CONFIDENCE
    if weak and not (box.score >= config.YOLO_WEAK_CONFIDENCE
                     and 1.1 <= height <= 2.4 and 1.4 <= width <= 6.5
                     and box.x > 0 and box.x + box.w < w and box.y > 0):
        return None, False
    # 车头在画面底部的轮廓会随俯仰偏移几行，不能只检查最后一个像素。
    # 同时要求整个扁框落在近场遮挡区，投影位于本车中线、接近前保险杠。
    # 不能整条裁掉画面底部，近车的车顶、高车身和左右两侧仍须保留。
    blind_top = model.cy + model.fy * model.z / model.near_depth
    if (front and model.x > 0 and bottom >= .965 * h and box.y >= blind_top * h
            and height <= .65 and width >= 3 * height and abs(right) <= min(.32, .20 * width)
            and (ego_size is None or (
                abs(forward - ego_size[0] / 2) <= .70
                and .45 * ego_size[1] <= width <= 1.45 * ego_size[1]
            ))):
        return None, True
    if bottom >= h - 1:
        return None, False  # 其他被截断的框仍无可信接地点，沿用历史
    # 即使只露出车头也保留近场占用，端点内缩半径，避免重复膨胀。
    radius = 0.36
    half = max(0.05, width / 2 - radius)
    pixels = max(1.5 * h / 480, 0.035 * box.h)
    sigma = math.hypot(0.04 * depth, pixels * depth / rise)
    return Detection(
        "parked_car", forward, right,
        radius, sigma, box.score, (box.x, box.y, box.w, box.h), (-s * half, c * half),
        weak_vehicle=weak,
    ), False


def project_vehicle(box: VehicleBox, model: GroundProjection, shape, *,
                    front=True, ego_size=None) -> Detection | None:
    """离线投影与实时推理共用同一套判断。ego_size 是主车长、宽，单位 m。"""
    return _project_box(box, model, shape, front=front, ego_size=ego_size)[0]


@dataclass(frozen=True)
class _Frame:
    time: float
    image_time: float
    pose: tuple[float, float, float]
    camera: dict
    image: np.ndarray
    front: bool
    ego_size: tuple[float, float] | None


def _clear_view(frame, boxes, track, gate):
    """复查相机必须实拍到同一落地点和车身区域。镜头盲区、遮挡、黑屏均不能投空票。"""
    x, y, yaw = frame.pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = track.x - x, track.y - y
    model = GroundProjection.from_camera(frame.camera, frame.image.shape)
    depth, u, base = model.project(c * dx + s * dy, s * dx - c * dy)
    # 近侧镜头可看到车身，底边可能低于常规的前视车头遮挡线。
    if not (depth > 0.8 and .10 < u < .90 and model.cy < base < .93):
        return False
    if not track.wall_suspect and (depth < model.near_depth + 0.55 or base >= .8):
        return False
    lens = (x + c * model.x - s * model.y, y + s * model.x + c * model.y)
    if gate.blocked(lens, (track.x, track.y)):
        return False
    h, w = frame.image.shape[:2]
    margin = max(5, round(min(.15, .50 * model.fx / depth) * w))
    left, right = int(u * w) - margin, int(u * w) + margin
    top = int((base - 1.15 * model.fy / depth) * h)
    bottom = int(base * h)
    if not (0 <= left < right <= w and 0 <= top < bottom < h):
        return False
    # 即使另一路的框太靠近边缘、不能反投影，也不把它当作空位证据。
    if any(b.x < right and b.x + b.w > left and b.y < bottom and b.y + b.h > top for b in boxes):
        return False
    patch = frame.image[top:bottom:2, left:right:2, 1]
    return bool(patch.size and np.ptp(patch) >= 12 and np.mean((patch > 4) & (patch < 251)) > .75)


@dataclass
class _ZoomBudget:
    """单个推理线程为三路相机共享一次局部复核的预算。新场景单独计时。"""
    last: float = -math.inf

    def available(self, stamp):
        return config.YOLO_ZOOM_PERIOD_S > 0 and stamp - self.last >= config.YOLO_ZOOM_PERIOD_S


def _infer(detector, gate, frame, budget=None):
    started = perf_counter()
    model = GroundProjection.from_camera(frame.camera, frame.image.shape)
    roi = None
    if budget is not None and isinstance(detector, VehicleDetector) and budget.available(frame.image_time):
        boxes, roi = detector.inspect(frame.image, model, allow_zoom=True)
        if roi is not None:
            budget.last = frame.image_time
    else:
        boxes = detector(frame.image)
    projected, hood_count = [], 0
    for box in boxes:
        item, hood = _project_box(box, model, frame.image.shape, front=frame.front, ego_size=frame.ego_size)
        if item is not None:
            projected.append(item)
        elif hood:
            hood_count += 1
    visible, rejected = gate.filter(frame.pose, frame.camera, projected)
    visible = deduplicate_cars(visible)
    return boxes, visible, rejected, hood_count, 1000 * (perf_counter() - started), roi


def _check_rider(frame, boxes, items, other_maps):
    """一侧只看清人形时，用另一镜头的近期摩托车落地点复核。孤立行人不更改分类。"""
    hints = {(b.x, b.y, b.w, b.h): i for i, b in enumerate(boxes)
             if b.kind == "pedestrian" and b.bike_hint > 0}
    if not hints:
        return boxes, items
    stamp = frame.image_time
    bikes = [o for world in other_maps for o in world.predict_at(stamp)
             if o.kind == "motorcycle" and not o.weak_vehicle
             and 0 <= stamp - o.last_seen <= config.FUSION_SYNC_S]
    if not bikes:
        return boxes, items
    px, py, yaw = frame.pose
    c, s = math.cos(yaw), math.sin(yaw)
    result, observations = list(boxes), list(items)
    for i, item in enumerate(items):
        if item.kind != "pedestrian" or item.box not in hints:
            continue
        xy = px + item.forward * c + item.right * s, py + item.forward * s - item.right * c
        matches = [o for o in bikes if math.dist(o.xy, xy) <= min(.75, .20 + o.sigma + item.sigma)]
        if len(matches) != 1:
            continue
        bikes.remove(matches[0])
        j = hints[item.box]
        result[j] = replace(boxes[j], kind="motorcycle", rider=True)
        observations[i] = replace(item, kind="motorcycle", radius=.4, weak_vehicle=True)
    return result, observations


class VehicleStream:
    """前视和侧视各最多一项在途推理，每路只缓存最新一帧，模型串行复用。"""

    backend = "yolox"

    def __init__(self, detector, pool, buildings):
        self.detector, self.pool = detector, pool
        self.gate = VehicleGate(buildings)
        self.maps = {k: ObstacleMap(n * 1_000_000) for n, k in enumerate((0, 1, -1), 3)}
        self.latest, self.jobs, self.last_dispatch = {}, {}, {}
        self.side_period = config.SIDE_VIEW_PERIOD_S
        self._next_side = 1
        self.ready = False
        self.waiting_since = None
        self.last_front = None
        self._vote_time = {}
        self.track_views = {}
        self.records, self.evidence = [], []
        self.processed = self.discarded = self.rejected = 0
        self.hood_rejected = 0
        self.zoom = _ZoomBudget()
        self.zoom_count = 0
        self._misses = {}
        self.cleared = []

    def _review(self, now, fresh):
        """按世界位置交叉复核近场候选。只数同一复核镜头的连续有效新图。"""
        live = set()
        for source, view in self.maps.items():
            for item in view.predict_at(now):
                if item.confirmed:
                    continue
                for key, frame, boxes in fresh:
                    if (source == key and not item.wall_suspect) or frame.image_time <= item.last_seen:
                        continue
                    index = (item.id, item.last_seen, key)
                    stamp = frame.image_time
                    if not _clear_view(frame, boxes, item, self.gate):
                        self._misses.pop(index, None)
                        continue
                    first, last, count = self._misses.get(index, (stamp, -math.inf, 0))
                    if stamp <= last:
                        continue
                    if stamp - last > config.VEHICLE_VOTE_GAP_S:
                        first, count = stamp, 0
                    self._misses[index] = first, stamp, count + 1
                    if (count + 1 >= config.VEHICLE_CLEAR_FRAMES
                            and stamp - first >= config.VEHICLE_CLEAR_SPAN_S
                            and view.clear_candidate(item)):
                        self.cleared.append(dict(track=item.id, source=source, view=key,
                                                 frames=count + 1, span_s=stamp - first,
                                                 wall_suspect=item.wall_suspect))
                        break
                else:
                    live.add((item.id, item.last_seen))
        self._misses = {k: v for k, v in self._misses.items() if k[:2] in live}

    def offer(self, key, t, pose, camera, image, *, recheck_stamp=None, ego_size=None):
        # 调用方传入已脱离 SDK 缓冲区的快照，之后只替换引用，不修改图像。
        if recheck_stamp is not None:
            # 首次起步静止等帧。保留世界地图，作废间隔前的前视任务和超时计时。
            previous = self.jobs.pop(0, None)
            if previous:
                previous[1].cancel()
            self.last_dispatch.pop(0, None)
            self.ready = False
            self.waiting_since = t
        image_time = t if recheck_stamp is None else recheck_stamp
        if recheck_stamp is None:
            # 同一拍摄时刻既不能重复投票，也不能抢占更新的待处理帧。
            pending = self.latest.get(key)
            if pending is None and key in self.jobs:
                pending = self.jobs[key][0]
            last = pending.image_time if pending else self._vote_time.get(key, -math.inf)
            if image_time <= last:
                return
        self.latest[key] = _Frame(t, image_time, pose, camera, image, key == 0, ego_size)
        if key == 0:
            self.last_front = t, pose
            if self.waiting_since is None:
                self.waiting_since = t

    def _front_late(self, now):
        return self.waiting_since is not None and now - self.waiting_since >= .5 * config.YOLO_MAX_AGE_S

    def overloaded(self, now):
        """前视延迟用仿真秒，CPU 推理耗时用实测毫秒。两者均不等待后台任务。"""
        return self._front_late(now) or any(
            r["stale"] or r["inference_ms"] >= 1000 * config.YOLO_FRONT_PERIOD_S
            or (r["view"] == 0 and r["age_s"] >= .5 * config.YOLO_MAX_AGE_S)
            for r in self.records
        )

    def _dispatch(self, now):
        # 只有一个推理线程。前视先提交，左右轮流共用一个侧视名额，
        # 避免前视被连续两路侧视阻塞，也防止同一侧总抢先。
        for key in (0, self._next_side, -self._next_side):
            if key not in self.latest or key in self.jobs:
                continue
            frame = self.latest[key]
            max_age = config.YOLO_MAX_AGE_S
            # 侧视排队已占掉大部分时限，给下一张新图让位。未处理的图不计空票。
            if now - frame.time > max_age * (.65 if key else 1.):
                del self.latest[key]
                self.discarded += 1
                continue
            if key and (1 in self.jobs or -1 in self.jobs or self._front_late(now)):
                continue
            period = config.YOLO_FRONT_PERIOD_S if key == 0 else self.side_period
            if key and self.overloaded(now):
                period = max(period, config.SIDE_BUSY_PERIOD_S)
            if now - self.last_dispatch.get(key, -math.inf) < period - 1e-9:
                continue
            self.last_dispatch[key] = now
            del self.latest[key]
            budget = None if (self.overloaded(now) or now - frame.time > .10
                              or self.side_period >= config.SIDE_BUSY_PERIOD_S) else self.zoom
            self.jobs[key] = frame, self.pool.submit(_infer, self.detector, self.gate, frame, budget)
            if key:
                self._next_side = -key

    def poll(self, now, pose):
        """在控制线程非阻塞取结果。只有成功处理的新图才有资格报告一次漏检。"""
        self.records, self.evidence, self.cleared = [], [], []
        fresh = []
        for key, (frame, future) in list(self.jobs.items()):
            if not future.done():
                continue
            del self.jobs[key]
            try:
                boxes, items, rejected, hood_count, elapsed, *extra = future.result()
                roi = extra[0] if extra else None
                self.zoom_count += int(roi is not None)
            except Exception as exc:
                raise RuntimeError(f"YOLO 车辆识别失败，相机 {frame.camera.get('id')}，{exc}") from exc
            age = now - frame.time
            stale = not 0 <= age <= config.YOLO_MAX_AGE_S
            if not stale:
                boxes, items = _check_rider(frame, boxes, items, (m for k, m in self.maps.items() if k != key))
            self.records.append(dict(
                camera_id=frame.camera.get("id"), view=key, capture_s=frame.time,
                image_time_s=frame.image_time,
                pose_xy_yaw_rad=frame.pose, age_s=age, inference_ms=elapsed, stale=stale,
                boxes=[asdict(b) for b in boxes], building_rejected=rejected, zoom_roi=roi,
                hood_rejected=hood_count,
                projection_rejected=len(boxes) - len(items) - rejected - hood_count,
                accepted=[] if stale else [asdict(d) for d in items],
            ))
            if stale:
                self.discarded += 1
                # 首次冷启动过期且画面一直相同，只在车仍原地时重试。原结果从未参与投票。
                if (key == 0 and not self.ready and key not in self.latest
                        and math.dist(pose[:2], frame.pose[:2]) < 0.02
                        and abs(math.remainder(pose[2] - frame.pose[2], math.tau)) < 0.003):
                    self.latest[key] = replace(frame, time=now, pose=pose)
                continue
            # 相同静止画面可以复核模型是否恢复，但既不能重复确认，也不能增加漏检。
            if frame.image_time > self._vote_time.get(key, -math.inf):
                self.maps[key].update(frame.time, frame.pose, items, frame.camera)
                fresh.append((key, frame, boxes))
                self._vote_time[key] = frame.image_time
            self.processed += 1
            self.rejected += rejected
            self.hood_rejected += hood_count
            if key == 0:
                self.ready = True
                self.waiting_since = self.latest[0].time if 0 in self.latest else None
            if boxes:
                self.evidence.append((key, frame))

        if fresh:
            self._review(now, fresh)
        self._dispatch(now)
        if self.waiting_since is not None and now - self.waiting_since > config.YOLO_TIMEOUT_S:
            raise ValueError("前视 YOLO 持续超时，无法核实车辆位置")
        if self.last_front is not None:
            stamp, previous = self.last_front
            if now - stamp > config.YOLO_TIMEOUT_S and (
                math.dist(previous[:2], pose[:2]) > 0.6
                or abs(math.remainder(previous[2] - pose[2], math.tau)) > math.radians(5)
            ):
                raise ValueError("主车位姿已变化，前视画面持续未刷新")
        tracks = []
        self.track_views = {}
        for key, view in self.maps.items():
            for track in view.predict_at(now):
                # 侧视掉帧时，远处的过期预测不再持续封路，近场盲区仍需保护。
                lifetime = PREDICT_S if track.moving else 8.0
                if track.unseen_s > lifetime and track.shape.distance(Point(pose[:2])) > 7.0:
                    continue
                tracks.append(track)
                self.track_views[track.id] = key
        return tracks

    def close(self):
        for _, future in self.jobs.values():
            future.cancel()
        self.jobs.clear()
        self.latest.clear()
        self.track_views.clear()
