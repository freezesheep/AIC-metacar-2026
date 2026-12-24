"""按拍摄位姿跟踪，各路观测在同一世界地图中计算整车冲突距离。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from shapely import LineString

import config
from control.motion_prediction import MotionHistory, MotionRisk, predict_motion
from control.safety import bay_occupied, body, obstacles, path_gap
from control.side_rate import SideRate
from navigation.campus import Frame
from navigation.cone_gate import filter_cones
from navigation.fusion import FusionMap
from navigation.obstacle_map import DYNAMIC_KINDS, ROADBLOCK_KINDS, ObstacleMap
from navigation.vehicle_gate import VehicleGate
from perception.multiview import MultiViewStream
from perception.obstacle_vision import detect_obstacles
from perception.vehicle_stream import VehicleStream


@dataclass(frozen=True)
class Conflict:
    confirmed: float
    pending: float
    occupied: bool
    speed_cap: float
    stopping: bool
    emergency: bool
    tentative: bool = False
    motion: MotionRisk | None = None
    reaction_s: float = config.OBSTACLE_REACTION_S

    @property
    def yielding(self):
        return (self.motion is not None and self.motion.yielding
                and (math.isfinite(self.motion.gap) or self.motion.speed_cap < .1)
                and self.motion.gap <= self.confirmed)

    @property
    def gap(self) -> float:
        return min(self.confirmed, self.pending, self.motion.gap if self.motion else math.inf)

    @property
    def blocked(self):
        return self.occupied or math.isfinite(self.confirmed)


class _SideView:
    """以侧相机光轴为虚拟车头，外参和 GNSS 姿态同步旋转。"""

    def __init__(self, base, gate):
        self.map = ObstacleMap(base)
        self.gate = gate
        self.image = None
        self.tracks = []
        self.pose = self.data = None
        self.stamp = None
        self.detections = []
        self.camera_id = None

    def update(self, t, pose, camera, image: np.ndarray | None, *, blocked=None, period=None, tracks=()):
        interval = config.SIDE_VIEW_PERIOD_S if period is None else period
        if self.stamp is not None and 0 <= t - self.stamp < interval - 1e-9:
            return None
        if not isinstance(image, np.ndarray) or np.array_equal(self.image, image):
            return None
        data = camera.model_dump(mode="json")
        angle = math.radians(math.remainder(data["orientation"]["ori_z"], 360))
        c, s = math.cos(angle), math.sin(angle)
        p = data["position"]
        # 安装坐标为前、左、上，平台偏航角向右为正。
        p["x"], p["y"] = c * p["x"] - s * p["y"], s * p["x"] + c * p["y"]
        data["orientation"]["ori_z"] = 0.0
        data["frame_shape"] = list(image.shape)
        items = [o for o in detect_obstacles(image, data, vehicle_cues=False) if o.kind in ROADBLOCK_KINDS]
        local = pose[0], pose[1], pose[2] - angle
        items, _ = self.gate.filter(local, data, items, roadblocks=True)
        items = filter_cones(items, local, data, image, self.gate, tracks, t)
        self.tracks = self.map.update(t, local, items, data, blocked=blocked)
        self.stamp, self.detections = t, items
        self.pose, self.data = local, data
        self.camera_id = str(camera.id)
        self.image = image.copy()
        return local, data


class Surroundings:
    def __init__(self, buildings=(), *, detector=None, vehicle_pool=None):
        self.buildings = tuple(buildings)
        if detector is None:
            self.vehicles = None
        elif getattr(detector, "backend", "yolox") == "multiview":
            self.vehicles = MultiViewStream(detector, vehicle_pool, self.buildings)
        else:
            self.vehicles = VehicleStream(detector, vehicle_pool, self.buildings)
        self.gate = self.vehicles.gate if self.vehicles else VehicleGate(self.buildings)
        self.map = ObstacleMap()
        self.fusion = FusionMap()
        self.motion_history = MotionHistory()
        self.latency = 0.
        self.fusion_ms = 0.
        self._generation = self.map.generation
        self.side_rate = SideRate()
        self.side_period = config.SIDE_VIEW_PERIOD_S
        self.tracks = []
        self.detections = []
        self.confirmed = ()
        self.pending = ()
        self.stamp = None
        self._last_image = None
        self._camera_id = None
        self._front_tracks = []
        self._now = 0.0
        # 1 右视、-1 左视；后视单独保存在 rear，仅参与四路感知地图，不进入原来的侧视统计。
        self.sides = {1: _SideView(1_000_000, self.gate), -1: _SideView(2_000_000, self.gate)}
        self.rear = _SideView(7_000_000, self.gate)

    def _blocked(self, lens, target):
        # 检测与异步车辆推理错帧。仅使用近期车体遮挡来否决空检，不为护栏增加命中票。
        if self.gate.blocked(lens, target):
            return True
        ray = LineString([lens, target])
        return any(o.kind in DYNAMIC_KINDS and self._now - o.last_seen <= config.YOLO_MAX_AGE_S
                   and ray.intersects(o.shape) for o in self.tracks)

    def _look_sideways(self, msg, frames, t, pose, fresh):
        images = {}
        for frame in frames:
            key = str(frame.id)
            images[key] = frame.frame if key not in images else None
        for cam in msg.sensor.ego_rgb_cams:
            angle = cam.orientation.ori_z
            if not math.isfinite(angle):
                continue
            yaw = math.remainder(angle, 360)
            if abs(abs(yaw) - 90) <= 4:
                key = 1 if yaw > 0 else -1
            elif abs(abs(yaw) - 180) <= 4:
                key = 2
            else:
                continue
            side = self.rear if key == 2 else self.sides[key]
            if side.camera_id is not None and side.camera_id != str(cam.id):
                continue
            try:
                updated = side.update(t, pose, cam, images.get(str(cam.id)),
                                      blocked=self._blocked, period=self.side_period, tracks=self.tracks)
                if updated:
                    fresh[key] = side.pose, side.data, side.image
                if updated and self.vehicles and (
                        key != 2 or getattr(self.vehicles, "backend", "") == "multiview"):
                    local, camera = updated
                    self.vehicles.offer(key, t, local, camera, side.image)
            except (ValueError, KeyError, TypeError):
                # 侧视仅补充转弯盲区。无效帧既不提供新证据，也不能清空既有障碍。
                continue

    def observe(self, msg, image, camera, frames=(), *, recheck_front=False):
        t = msg.scene_status.used_time
        if t < self._now or self.map.generation != self._generation:
            # 场景重开时丢弃所有相机快照、异步结果和静态记忆，避免旧编号复活。
            stream = self.vehicles
            if stream:
                stream.close()
            self.__init__(self.buildings, detector=stream.detector if stream else None,
                          vehicle_pool=stream.pool if stream else None)
        dt = t - self._now if self.stamp is not None else 0.
        self._now = t
        p = msg.pose_gnss
        pose = p.pos_x, p.pos_y, -math.radians(p.ori_z)
        self.side_period = self.side_rate.update(
            t, pose, msg.main_vehicle, self.tracks, self.vehicles, msg.obstacles
        )
        fresh = {}
        if frames:
            self._look_sideways(msg, frames, t, pose, fresh)
        # 控制帧和渲染帧不同步。旧图不能按新的 GNSS 重投影，也不能增加命中或漏检。
        repeated = (
            self.stamp is not None and t >= self.stamp
            and self._camera_id == camera.get("id")
            and np.array_equal(image, self._last_image)
        )
        new_front = t != self.stamp and not repeated
        if new_front:
            items = detect_obstacles(image, camera, vehicle_cues=False)
            items, _ = self.gate.filter(pose, camera, items, roadblocks=True)
            items = filter_cones(items, pose, camera, image, self.gate, self.tracks, t)
            self.detections = [d for d in items if d.kind in ROADBLOCK_KINDS]
            self._front_tracks = self.map.update(t, pose, self.detections, camera, blocked=self._blocked)
            self._last_image = image.copy()
            fresh[0] = pose, camera, self._last_image
            self._camera_id = camera.get("id")
            self.stamp = t
        if self.vehicles and (new_front or recheck_front):
            self.vehicles.offer(0, t, pose, camera, self._last_image,
                                ego_size=(msg.main_vehicle.length, msg.main_vehicle.width),
                                recheck_stamp=self.stamp if recheck_front else None)
        streams = {0: self._front_tracks.copy(), 1: [], -1: [], 2: []}
        if self.vehicles:
            # 新推理可能在重复的渲染帧之间返回，不能随旧图一起跳过。
            for o in self.vehicles.poll(t, pose):
                streams[self.vehicles.track_views[o.id]].append(o)
        for key, side in ((1, self.sides[1]), (-1, self.sides[-1]), (2, self.rear)):
            for o in side.tracks:
                distance = math.dist(pose[:2], (o.x, o.y))
                if o.kind == "guardrail":
                    distance -= math.hypot(*o.half_edge)
                if distance > max(config.OBSTACLE_LOOKAHEAD_M, config.GUARDRAIL_VIEW_M) or (
                    not o.confirmed and t - o.last_seen > 0.5 and distance > 6 + o.radius
                ):
                    continue
                streams[key].append(o)
        started = perf_counter()
        self.tracks = self.fusion.update(t, pose, msg.main_vehicle.speed, streams, fresh, self._blocked)
        self.motion_history.update(t, self.tracks)
        # 前视推理与控制异步。使用实际推理帧龄，尖峰后缓慢释放预留量。
        ages = (r["age_s"] for r in self.vehicles.records if not r["stale"]) if self.vehicles else ()
        extra = max(0., dt - .10) + max(ages, default=0.)
        self.latency = min(config.OBSTACLE_EXTRA_DELAY_S, max(self.latency * .94, extra))
        # 每帧生成新的不可变快照，后台规划的几何不受后续观测修改。
        self.confirmed = tuple(o.shape for o in self.tracks if o.confirmed)
        self.pending = tuple(o.shape for o in self.tracks if not o.confirmed)
        self.fusion_ms = 1000 * (perf_counter() - started)

    def pending_vehicle(self):
        return tuple(o.shape for o in self.tracks if not o.confirmed and not o.wall_suspect
                     and o.kind in DYNAMIC_KINDS
                     and (self._now - o.last_seen <= 0.5 or (
                         self.vehicles is not None and o.last_seen == self.stamp
                     )))

    def planning_shapes(self):
        # 读牌时静止画面可能整段相同。车身边缘先作为禁止穿过的
        # 临时约束，不能因此增加确认次数，更不能用单次观测宣告通道安全。
        return self.confirmed + self.pending_vehicle()

    def planning_layers(self):
        """与 planning_shapes 相同的障碍，按能否触发住宅门口改停分两组。"""
        fixed, temporary = [], []
        for o in self.tracks:
            if o.confirmed:
                transient = (o.moving or o.kind in ("pedestrian", "motorcycle")
                             or self.motion_history.hint(o.id) is not None)
                (temporary if transient else fixed).append(o.shape)
        return tuple(fixed), tuple(temporary) + self.pending_vehicle()

    def opening_brake(self, msg, buildings, limits):
        """按带速开场的直线扫掠区域估计制动需求，只有常规制动不及才紧急停车。"""
        car, p = msg.main_vehicle, msg.pose_gnss
        speed = max(0.0, car.speed)
        normal = min(2.8, 0.65 * limits.accel_mps2)
        maximum = min(4.0, 0.83 * limits.accel_mps2)
        delay = speed * config.OBSTACLE_REACTION_S
        distance = delay + speed**2 / (2 * normal)
        yaw = -math.radians(p.ori_z)
        start = body(car, (p.pos_x, p.pos_y, yaw))
        end = body(car, (p.pos_x + distance * math.cos(yaw), p.pos_y + distance * math.sin(yaw), yaw))
        swept = start.union(end).convex_hull.buffer(config.BODY_MARGIN_M)
        world = Frame(0.0, 0.0, 0.0)
        frame = Frame(p.pos_x, p.pos_y, yaw)
        objects = obstacles(None, msg)
        objects.extend(world.rectangle(b) for b in buildings)
        objects.extend(self.confirmed + self.pending)
        gap = distance
        for obj in objects:
            if swept.intersects(obj):
                nearest = frame.to_local_shape(swept.intersection(obj)).bounds[0]
                gap = min(gap, nearest - car.length / 2 - config.BODY_MARGIN_M)
        required = speed**2 / (2 * max(0.05, gap - delay))
        return min(maximum, max(normal, required)), gap <= delay or required > maximum

    def assess(self, course, tracker, pose, msg, limits):
        site = course.site
        bay = getattr(course, "bay", None)
        motion = predict_motion(site, tracker, pose, msg, limits, self.tracks,
                                latency_s=self.latency, history=self.motion_history)
        platform = obstacles(site, msg, include_slots=bay is None, exclude_indices=motion.sdk_indices)
        stationary = self.confirmed
        if motion.track_ids:
            stationary = (o.shape for o in self.tracks if o.confirmed and o.id not in motion.track_ids)
        visual = [site.frame.to_local_shape(o) for o in stationary]
        possible = [site.frame.to_local_shape(o) for o in self.pending]
        objects = platform + visual
        occupied = False
        if bay is not None:
            # 车位检查独立保留完整扫掠范围，包括本帧由运动模型接管的车辆。
            full = objects
            if motion.sdk_indices or motion.track_ids:
                full = obstacles(site, msg, include_slots=False)
                full.extend(site.frame.to_local_shape(o) for o in self.confirmed)
            occupied = bay_occupied(site, msg, bay, full)
        v = max(0.0, msg.main_vehicle.speed)
        reaction = config.OBSTACLE_REACTION_S + self.latency
        delay = v * reaction
        stopping = delay + v * v / (2 * limits.decel)
        horizon = max(config.OBSTACLE_LOOKAHEAD_M, stopping + 5.0)
        confirmed = path_gap(site, tracker, pose, objects, horizon)
        pending = path_gap(site, tracker, pose, possible, horizon)
        # 远处若只有护栏测距误差带碰到原路，先按完整误差带减速，等更清晰的
        # 观测再决定是否绕行。近期必须制动、实测梁端或其他物体占道时立即重算。
        if (math.isfinite(confirmed) and confirmed > stopping + site.length and not occupied
                and any(o.confirmed and o.kind == "guardrail" for o in self.tracks)):
            core = platform.copy()
            for o in self.tracks:
                if not o.confirmed or o.id in motion.track_ids:
                    continue
                # 多视角可能各自看清一端，不能仅用主视角的梁端推迟绕行。
                if o.kind != "guardrail" or o.support:
                    core.append(site.frame.to_local_shape(o.shape))
                    continue
                edges = (o.half_edge, o.measured_edge) if o.measured_edge else (o.half_edge,)
                for dx, dy in edges:
                    beam = LineString([(o.x - dx, o.y - dy), (o.x + dx, o.y + dy)])
                    core.append(site.frame.to_local_shape(beam.buffer(o.radius)))
            if math.isinf(path_gap(site, tracker, pose, core, horizon)):
                pending, confirmed = min(pending, confirmed), math.inf
        gap = min(confirmed, pending, motion.gap)
        tentative = False
        if pending <= stopping + .8 < min(confirmed, motion.gap) and not occupied:
            suspects = [o for o in self.tracks if o.wall_suspect and not o.confirmed]
            if suspects:
                # 仅在疑似框的测距误差带或安全边距侵入时温和减速。真实底边进入车身
                # 扫掠范围、同时有其他近物、平台确认或多帧确认时，均按实际风险制动。
                others = [site.frame.to_local_shape(o.shape) for o in self.tracks
                          if not o.confirmed and not o.wall_suspect]
                edges = []
                for o in suspects:
                    dx, dy = o.half_edge
                    edge = LineString([(o.x - dx, o.y - dy), (o.x + dx, o.y + dy)])
                    edges.append(site.frame.to_local_shape(edge.buffer(o.radius)))
                tentative = (
                    path_gap(site, tracker, pose, others, horizon) > stopping + .8
                    and path_gap(site, tracker, pose, edges, horizon, margin=.08) > stopping + .8
                )
        cap = min(limits.cruise, motion.speed_cap)
        # 确认障碍触发动态重算，单帧候选也必须留出刹停距离。
        slow = config.OBSTACLE_SPEED_KMH / 3.6
        if math.isfinite(gap):
            cap = min(
                cap,
                math.sqrt(slow**2 + 2 * min(0.65, limits.decel) * max(0.0, gap - 6.0)),
                math.sqrt(2 * min(limits.decel, 1.2) * max(0.0, gap - delay - 0.65)),
            )
        # 已绕开时按车身到实物的净距连续限速，避免旁车在外接圆边界进出时反复急减速。
        if visual and limits.cruise > slow:
            hull = body(site, pose)
            clearance = min(hull.distance(o) for o in visual) - config.BODY_MARGIN_M
            fraction = min(1.0, max(0.0, (clearance - 0.5) / 3.0))
            cap = min(cap, slow + (limits.cruise - slow) * fraction)
        return Conflict(
            confirmed, pending, occupied, cap,
            stopping=gap <= stopping + 0.8,
            emergency=not tentative and gap <= delay + v * v / (2 * max(2.5, limits.decel)) + 0.20,
            tentative=tentative, motion=motion, reaction_s=reaction,
        )
