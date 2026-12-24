"""四路相机（前 0、右 1、左 -1、后 2）联合视觉感知。

移植自停车区违规检测第二版：YOLO11n 实例分割（车辆/锥桶/路障，带掩码）、
专项路障（水马/钢护栏/围栏/警示板）、极小锥桶复核。每路画面在后台线程推理，
按该镜头当时的标定和位姿投影到地面，经过建筑遮挡与几何门控后写入每路
ObstacleMap，再由 FusionMap 跨镜头融合成统一的世界占用。
对外接口与 VehicleStream 相同（offer/poll/close 及统计字段），便于切换。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from shapely import Point

import config
from navigation.fusion import deduplicate_cars
from navigation.obstacle_map import DYNAMIC_KINDS, PREDICT_S, ROADBLOCK_KINDS, ObstacleMap
from navigation.vehicle_gate import VehicleGate
from perception.camera import GroundProjection
from perception.obstacle_vision import Detection

FRONT, RIGHT, LEFT, REAR = 0, 1, -1, 2
SIDE_KEYS = (RIGHT, LEFT, REAR)


@dataclass(frozen=True)
class _Frame:
    time: float
    image_time: float
    pose: tuple[float, float, float]
    camera: dict
    image: np.ndarray
    front: bool
    ego_size: tuple[float, float] | None


class MultiViewDetector:
    """供主程序构造的检测器包装；与旧 VehicleDetector 相同的 warmup 入口。"""

    backend = "multiview"
    model_name = config.SEG_MODEL.name

    def __init__(self, road_users=None):
        from perception.seg_detector import SegDetector

        self.seg = SegDetector()
        # parking.onnx 只有 vehicle/cone/barrier 三类；摩托车、行人由旧 YOLOX 补充检出。
        self.yolox = None
        if config.MULTIVIEW_ROAD_USERS if road_users is None else road_users:
            from perception.yolo import VehicleDetector

            self.yolox = VehicleDetector()

    def warmup(self):
        self.seg.predict_image(np.zeros((480, 640, 3), np.uint8))
        if self.yolox is not None:
            self.yolox.warmup()

    def road_users(self, image):
        """旧 YOLOX 只取摩托车与行人两类（车辆以分割模型为准）。"""
        if self.yolox is None:
            return []
        return [box for box in self.yolox(image) if box.kind in ("motorcycle", "pedestrian")]

    def predict_image(self, image):
        return self.seg.predict_image(image)

    def close(self):
        self.seg.close()


def barrier_radius(subtype, projected_width):
    """与停车区第二版一致：先验半对角线为下限，按投影宽度和异常膨胀上限调整。"""
    size = config.BARRIER_FOOTPRINT_M.get(subtype, config.BARRIER_FOOTPRINT_M["unspecified"])
    prior = math.hypot(*size) * .5
    return max(prior, min(2.35, max(1.45 * prior, 1.65), .5 * projected_width))


def _ground_span(obj, y2):
    """车辆横向范围取实例分割框的左右边界（YOLO11-seg 的框即掩码外接框）。

    近距离或贴画面边缘的车辆，掩码最低几行往往只剩一侧车轮，按底部窄带取跨度
    会严重低估车宽并把接地点拉偏，因此统一使用整框横向范围。
    """
    return float(obj["xyxy"][0]), float(obj["xyxy"][2])


def project_object(obj, model, shape, *, front, ego_size):
    """把一个原始检测投影为 Detection；返回 (Detection|None, 是否引擎盖框)。"""
    h, w = shape[:2]
    label = obj.get("label")
    confidence = float(obj.get("confidence", 0.0))
    subtype = obj.get("subtype") or ""
    x1, y1, x2, y2 = (float(v) for v in obj["xyxy"])
    bw, bh = x2 - x1, y2 - y1
    if not (math.isfinite(confidence) and 0 < confidence <= 1) or bw < 1 or bh < 1:
        return None, False
    # 近距车辆下沿被画面底边裁掉时，用底边行作接地点（深度为下界估计，另增大 sigma）；
    # 其余情况沿用实测底边行。
    clipped_bottom = label == "vehicle" and y2 >= h - 1
    contact = (h - 1.0) if clipped_bottom else y2
    rise = contact - 0.5 - model.cy * h
    if rise <= 0:
        return None, False
    fx_px, fy_px = model.fx * w, model.fy * h
    depth = fy_px * model.z / rise
    xl, xr = _ground_span(obj, y2)
    across_l = (xl - model.cx * w) * depth / fx_px
    across_r = (xr - model.cx * w) * depth / fx_px
    if across_r < across_l:
        across_l, across_r = across_r, across_l
    across = .5 * (across_l + across_r)
    width_m = across_r - across_l
    height_m = bh * depth / fy_px
    forward = model.x + depth
    right = across - model.y
    box = (int(round(x1)), int(round(y1)), int(round(bw)), int(round(bh)))
    lookahead = config.OBSTACLE_LOOKAHEAD_M

    if label == "vehicle":
        if depth > config.VEHICLE_VIEW_M or math.hypot(depth, across) > lookahead:
            return None, False
        # 框顶贴到网络输入裁剪上沿（画面上 1/3 处）：平地车辆在可见距离内到不了该高度，
        # 多为左侧/右侧近处楼体立面的整块暗色区域被误判为车辆。
        if y1 <= round(h * config.SEG_TOP_CROP_FRACTION) + config.VEHICLE_TOP_CROP_MARGIN_PX:
            return None, False
        if height_m > config.VEHICLE_MAX_HEIGHT_M:
            return None, False
        # 画面前方引擎盖轮廓与真实近车同框时，按几何关系排除。
        blind_top = model.cy + model.fy * model.z / model.near_depth
        if (front and model.x > 0 and y2 >= .965 * h and y1 >= blind_top * h
                and height_m <= .65 and width_m >= 3 * height_m
                and abs(right) <= min(.32, .20 * width_m)
                and (ego_size is None or (
                    abs(forward - ego_size[0] / 2) <= .70
                    and .45 * ego_size[1] <= width_m <= 1.45 * ego_size[1]))):
            return None, True
        # 细条状框（如门口台阶/地砖边缘）不具备车辆高度与宽度。
        if not (height_m >= config.VEHICLE_MIN_HEIGHT_M and width_m >= config.VEHICLE_MIN_WIDTH_M):
            return None, False
        weak = confidence < config.YOLO_CONFIDENCE
        if weak and not (confidence >= config.YOLO_WEAK_CONFIDENCE
                         and 1.1 <= height_m <= 2.4 and 1.4 <= width_m <= 6.5
                         and x1 > 0 and x2 < w and y1 > 0):
            return None, False
        radius = 0.36
        half = max(0.05, width_m / 2 - radius)
        pixels = max(1.5 * h / 480, 0.035 * bh)
        # 贴着画面左右边缘的车辆，框底一两像素的伸缩就会造成明显的深度漂移；
        # 放大纵向不确定度，避免后续速度估计把漂移当成真实运动。
        edge_cut = x1 <= 1.0 or x2 >= w - 1.0
        sigma = (math.hypot(0.04 * depth, pixels * depth / rise)
                 * (1.5 if clipped_bottom else 1.0)
                 * (config.VEHICLE_EDGE_SIGMA_SCALE if edge_cut else 1.0))
        return Detection("parked_car", forward, right, radius, sigma, confidence, box,
                         (0.0, half), weak_vehicle=weak, subtype="vehicle"), False

    if label == "cone":
        if not (model.near_depth <= depth <= lookahead) or math.hypot(depth, across) > 25:
            return None, False
        if not (0.08 <= width_m <= 1.2 and 0.10 <= height_m <= 1.6):
            return None, False
        radius = max(0.18, min(0.45, 0.55 * width_m))
        pixel_error = max(0.85, 1.1 * h / 480)
        sigma = math.hypot(0.035 * depth, pixel_error * depth / rise)
        tiny = obj.get("source") == "tiny"
        return Detection("cone", forward, right, radius, sigma, confidence, box,
                         tiny_cone=tiny, subtype="cone"), False

    if label == "barrier":
        subtype = subtype if subtype in config.BARRIER_FOOTPRINT_M else "unspecified"
        # 几何门控：小区远景的楼体立面高度/宽度远大于真实路障，且经投影落在 22 m 外。
        if not (0 < depth <= config.BARRIER_MAX_DEPTH_M) or math.hypot(depth, across) > 25:
            return None, False
        max_w, max_h = config.BARRIER_SIZE_LIMIT_M[subtype]
        if not (0.10 <= width_m <= max_w and 0.08 <= height_m <= max_h):
            return None, False
        radius = barrier_radius(subtype, width_m)
        pixel_error = max(0.85, 1.1 * h / 480)
        sigma = math.hypot(0.05 * depth, pixel_error * depth / rise)
        return Detection("barrier", forward, right, radius, sigma, confidence, box,
                         subtype=subtype), False

    return None, False


def _projected(items):
    return [item for item in items if item.kind in ROADBLOCK_KINDS]


def _infer(detector, gate, frame):
    """后台线程执行：模型推理 → 投影 → 建筑/几何过滤。"""
    started = perf_counter()
    raw = detector.predict_image(frame.image)
    model = GroundProjection.from_camera(frame.camera, frame.image.shape)
    projected, hoods = [], 0
    for obj in raw:
        item, hood = project_object(obj, model, frame.image.shape, front=frame.front,
                                    ego_size=frame.ego_size if frame.front else None)
        if item is not None:
            projected.append(item)
        elif hood:
            hoods += 1
    # 摩托车/行人：仅前视启用旧 YOLOX 补充（约 50 ms），避免拖慢四路侧视节拍。
    road_user_boxes = []
    provider = getattr(detector, "road_users", None) if frame.front else None
    if provider is not None:
        from perception.vehicle_stream import _project_box

        for box in provider(frame.image):
            item, hood = _project_box(box, model, frame.image.shape, front=True, ego_size=frame.ego_size)
            if item is not None and not hood:
                projected.append(item)
                road_user_boxes.append(dict(x=int(box.x), y=int(box.y), w=int(box.w), h=int(box.h),
                                            score=round(float(box.score), 3), kind=box.kind))
            elif hood:
                hoods += 1
    vehicles = [d for d in projected if d.kind in DYNAMIC_KINDS]
    roadblocks = [d for d in projected if d.kind in ROADBLOCK_KINDS and d.kind not in DYNAMIC_KINDS]
    visible_vehicles, rejected_vehicle = gate.filter(frame.pose, frame.camera, vehicles)
    visible_roadblocks, rejected_roadblock = gate.filter(
        frame.pose, frame.camera, roadblocks, roadblocks=True)
    visible_vehicles = deduplicate_cars(visible_vehicles)

    def _covered(block, car):
        # 车头/保险杠局部常被认成护栏或警示板：落在更可信的整车框内即视为车身部件。
        if block.kind == "cone" or car.confidence < block.confidence + 0.10:
            return False
        bx, by, bw, bh = block.box
        cx, cy, cw, ch = car.box
        ix = max(0, min(bx + bw, cx + cw) - max(bx, cx))
        iy = max(0, min(by + bh, cy + ch) - max(by, cy))
        return ix * iy >= 0.6 * max(1, bw * bh)

    visible_roadblocks = [b for b in visible_roadblocks
                          if not any(_covered(b, car) for car in visible_vehicles)]
    visible = visible_vehicles + visible_roadblocks
    boxes = [dict(x=int(round(o["xyxy"][0])), y=int(round(o["xyxy"][1])),
                  w=int(round(o["xyxy"][2] - o["xyxy"][0])),
                  h=int(round(o["xyxy"][3] - o["xyxy"][1])),
                  score=round(float(o.get("confidence", 0)), 3),
                  kind=str(o.get("subtype") or o.get("label", ""))) for o in raw] + road_user_boxes
    elapsed = 1000 * (perf_counter() - started)
    total = len(raw) + len(road_user_boxes)
    return boxes, visible, rejected_vehicle + rejected_roadblock, hoods, elapsed, total - len(projected) - hoods


def _box(box, name):
    return box[name] if isinstance(box, dict) else getattr(box, name)


def _clear_view(frame, boxes, track, gate):
    """复查相机必须实拍到同一落地点和车身区域。镜头盲区、遮挡、黑屏均不能投空票。"""
    x, y, yaw = frame.pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = track.x - x, track.y - y
    model = GroundProjection.from_camera(frame.camera, frame.image.shape)
    depth, u, base = model.project(c * dx + s * dy, s * dx - c * dy)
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
    if any(_box(b, "x") < right and _box(b, "x") + _box(b, "w") > left
           and _box(b, "y") < bottom and _box(b, "y") + _box(b, "h") > top for b in boxes):
        return False
    patch = frame.image[top:bottom:2, left:right:2, 1]
    return bool(patch.size and np.ptp(patch) >= 12
                and np.mean((patch > 4) & (patch < 251)) > .75)


class MultiViewStream:
    """四路共用一个分割检测器；每路同时至多一帧在途，只保留最新待处理帧。"""

    backend = "multiview"
    MAP_BASES = {FRONT: 3_000_000, RIGHT: 4_000_000, LEFT: 5_000_000, REAR: 8_000_000}

    def __init__(self, detector, pool, buildings):
        self.detector, self.pool = detector, pool
        self.gate = VehicleGate(buildings)
        self.maps = {key: ObstacleMap(base) for key, base in self.MAP_BASES.items()}
        self.latest, self.jobs, self.last_dispatch = {}, {}, {}
        self.side_period = config.SIDE_VIEW_PERIOD_S
        self._next_side = RIGHT
        self.ready = False
        self.waiting_since = None
        self.last_front = None
        self._vote_time = {}
        self.track_views = {}
        self.records, self.evidence = [], []
        self.processed = self.discarded = self.rejected = 0
        self.hood_rejected = 0
        self.zoom_count = 0
        self.cleared = []
        self._misses = {}
        self.model_name = getattr(detector, "model_name", "")

    def _review(self, now, fresh):
        """按世界位置交叉复核近墙车辆候选。只数同一复核镜头的连续有效新图。"""
        live = set()
        for source, view in self.maps.items():
            for item in view.predict_at(now):
                if item.confirmed or item.kind != "parked_car":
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
        if recheck_stamp is not None and key == FRONT:
            previous = self.jobs.pop(FRONT, None)
            if previous:
                previous[1].cancel()
            self.last_dispatch.pop(FRONT, None)
            self.ready = False
            self.waiting_since = t
        image_time = t if recheck_stamp is None else recheck_stamp
        if recheck_stamp is None:
            pending = self.latest.get(key)
            if pending is None and key in self.jobs:
                pending = self.jobs[key][0]
            last = pending.image_time if pending else self._vote_time.get(key, -math.inf)
            if image_time <= last:
                return
        self.latest[key] = _Frame(t, image_time, pose, camera, image, key == FRONT, ego_size)
        if key == FRONT:
            self.last_front = t, pose
            if self.waiting_since is None:
                self.waiting_since = t

    def _front_late(self, now):
        return self.waiting_since is not None and now - self.waiting_since >= .5 * config.YOLO_MAX_AGE_S

    def overloaded(self, now):
        return self._front_late(now) or any(
            r["stale"] or r["inference_ms"] >= 1000 * config.YOLO_FRONT_PERIOD_S
            or (r["view"] == FRONT and r["age_s"] >= .5 * config.YOLO_MAX_AGE_S)
            for r in self.records
        )

    def _dispatch(self, now):
        # 前视优先提交；非前视同时只允许一路在途，右/左/后轮流占用该名额。
        # 线程池配有 2 个 worker 时前视与非前视可以真正并行推理。
        side_busy = any(key in self.jobs for key in SIDE_KEYS)
        keys = (FRONT, self._next_side, *(key for key in SIDE_KEYS if key != self._next_side))
        for key in keys:
            if key not in self.latest or key in self.jobs:
                continue
            if key != FRONT and (side_busy or self._front_late(now)):
                continue
            frame = self.latest[key]
            max_age = config.YOLO_MAX_AGE_S
            if now - frame.time > max_age * (.65 if key != FRONT else 1.):
                del self.latest[key]
                self.discarded += 1
                continue
            period = config.YOLO_FRONT_PERIOD_S if key == FRONT else self.side_period
            if key != FRONT and self.overloaded(now):
                period = max(period, config.SIDE_BUSY_PERIOD_S)
            if now - self.last_dispatch.get(key, -math.inf) < period - 1e-9:
                continue
            self.last_dispatch[key] = now
            del self.latest[key]
            self.jobs[key] = frame, self.pool.submit(_infer, self.detector, self.gate, frame)
            if key != FRONT:
                side_busy = True
                index = SIDE_KEYS.index(key)
                self._next_side = SIDE_KEYS[(index + 1) % len(SIDE_KEYS)]

    def poll(self, now, pose):
        """在控制线程非阻塞取结果。只有成功处理的新图才有资格报告一次漏检。"""
        self.records, self.evidence, self.cleared = [], [], []
        fresh = []
        for key, (frame, future) in list(self.jobs.items()):
            if not future.done():
                continue
            del self.jobs[key]
            try:
                boxes, items, rejected, hood_count, elapsed, projected_rejected = future.result()
            except Exception as exc:
                raise RuntimeError(f"多视角视觉识别失败，相机 {frame.camera.get('id')}，{exc}") from exc
            age = now - frame.time
            stale = not 0 <= age <= config.YOLO_MAX_AGE_S
            self.records.append(dict(
                camera_id=frame.camera.get("id"), view=key, capture_s=frame.time,
                image_time_s=frame.image_time,
                pose_xy_yaw_rad=frame.pose, age_s=age, inference_ms=elapsed, stale=stale,
                boxes=boxes, building_rejected=rejected, zoom_roi=None,
                hood_rejected=hood_count, projection_rejected=projected_rejected,
                accepted=[] if stale else [dict(kind=d.kind, subtype=d.subtype, forward=round(d.forward, 3),
                                                right=round(d.right, 3), radius=round(d.radius, 3),
                                                sigma=round(d.sigma, 3), confidence=round(d.confidence, 3),
                                                box=list(d.box), tiny_cone=d.tiny_cone,
                                                weak_vehicle=d.weak_vehicle) for d in items],
            ))
            if stale:
                self.discarded += 1
                if (key == FRONT and not self.ready and key not in self.latest
                        and math.dist(pose[:2], frame.pose[:2]) < 0.02
                        and abs(math.remainder(pose[2] - frame.pose[2], math.tau)) < 0.003):
                    self.latest[key] = _Frame(now, now, pose, frame.camera, frame.image, True, frame.ego_size)
                continue
            # 相同静止画面可以复核模型是否恢复，但既不能重复确认，也不能增加漏检。
            if frame.image_time > self._vote_time.get(key, -math.inf):
                self.maps[key].update(frame.time, frame.pose, items, frame.camera)
                fresh.append((key, frame, boxes))
                self._vote_time[key] = frame.image_time
            self.processed += 1
            self.rejected += rejected
            self.hood_rejected += hood_count
            if key == FRONT:
                self.ready = True
                self.waiting_since = self.latest[FRONT].time if FRONT in self.latest else None
            if boxes:
                self.evidence.append((key, frame))
        if fresh:
            self._review(now, fresh)
        self._dispatch(now)
        if self.waiting_since is not None and now - self.waiting_since > config.YOLO_TIMEOUT_S:
            raise ValueError("前视视觉持续超时，无法核实车辆位置")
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
