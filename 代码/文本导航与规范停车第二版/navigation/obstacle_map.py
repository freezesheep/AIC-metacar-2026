"""按调用方统一的直角坐标系融合前视落地点。位置单位 m，时间用仿真秒。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from shapely import MultiPoint

import config
from perception.camera import GroundProjection

# 规划器另外检查整车轮廓和车身裕量。这里仅计入物体、观测误差与短期运动。
PREDICT_S = 1.5
CLEAR_S = 0.75
PENDING_S = 0.4
GUARDRAIL_VOTE_GAP_S = 0.65
DYNAMIC_KINDS = frozenset({"parked_car", "motorcycle", "pedestrian"})
ROADBLOCK_KINDS = DYNAMIC_KINDS | {"cone", "barrier", "guardrail"}


@dataclass(frozen=True)
class Track:
    """单帧不可变快照，可交给后台规划器，后续观测不会改变已提交的几何。"""

    id: int
    kind: str
    x: float
    y: float
    radius: float
    sigma: float
    hits: int
    confirmed: bool
    last_seen: float
    vx: float
    vy: float
    minor_sigma: float
    axis_rad: float
    unseen_s: float
    sight_rad: float = 0.0
    half_edge: tuple[float, float] = (0.0, 0.0)
    wall_suspect: bool = False
    measured_edge: tuple[float, float] | None = None
    tiny_cone: bool = False
    source_ids: tuple[int, ...] = ()  # 与 views 一一对应，按观测来源回查每路本地编号
    views: tuple[int, ...] = ()
    remembered: bool = False
    support: tuple[tuple[float, float], ...] = ()  # 其他镜头的车身边缘、梁端及误差范围
    weak_vehicle: bool = False
    motion_support: tuple[tuple[float, float], ...] = ()  # 交会预测使用各镜头本帧和上次实测轮廓
    subtype: str = ""  # 路障子类（water_barrier/guardrail/fence/warning_board）

    @property
    def xy(self):
        return self.x, self.y

    @property
    def moving(self):
        return self.vx != 0.0 or self.vy != 0.0

    def vertices(self, *, predict=True):
        # 远处纵向测距误差常远大于横向误差。沿协方差主轴延伸，再按短轴膨胀。
        extension = 1.6 * (self.sigma - self.minor_sigma)
        dx, dy = extension * math.cos(self.axis_rad), extension * math.sin(self.axis_rad)
        ends = [(self.x - dx, self.y - dy), (self.x + dx, self.y + dy)]
        if self.kind == "guardrail" or self.kind in DYNAMIC_KINDS:
            # 护栏的整条横梁或车辆近侧车身边沿。端点都保留相同的定位误差带。
            edges = (self.half_edge,) if self.measured_edge is None else (self.half_edge, self.measured_edge)
            ends = [(x + k * ex, y + k * ey) for x, y in ends for ex, ey in edges for k in (-1, 1)]
        if self.kind in {"parked_car", "motorcycle"}:
            # 接地点是近侧轮廓。向车内延伸一段，避免刚过近侧车轮就朝车身切入。
            # 只向远离观测相机的方向延伸，保持两排面对面车辆之间的实际间隙。
            ux, uy = math.cos(self.sight_rad), math.sin(self.sight_rad)
            ends += [(x + ux, y + uy) for x, y in ends]
        if self.moving and self.kind != "guardrail" and (predict or self.unseen_s > 0):
            # 暂时漏检时保留最后实测位置，避免预测物体已离开而放行。
            ends = [
                (x + dt * self.vx, y + dt * self.vy)
                for x, y in ends
                for dt in (-min(self.unseen_s, PREDICT_S), PREDICT_S if predict else 0.)
            ]
        return ends

    @cached_property
    def shape(self):
        return MultiPoint([*self.vertices(), *self.support]).convex_hull.buffer(
            self.radius + 1.6 * self.minor_sigma
        )


@dataclass
class _Reading:
    kind: str
    radius: float
    xy: np.ndarray
    cov: np.ndarray
    sight_rad: float
    half_edge: tuple[float, float]
    wall_suspect: bool
    tiny_cone: bool
    weak_vehicle: bool
    subtype: str = ""


def _same_rail(a, b, delta):
    """相邻栏段可能共用一个支点。中心相近还需方向相容且沿梁有实质重叠。"""
    ax, ay = a
    bx, by = b
    la, lb = math.hypot(ax, ay), math.hypot(bx, by)
    if min(la, lb) < .5 * max(la, lb):
        return False
    if abs(ax * bx + ay * by) < math.cos(math.radians(35)) * la * lb:
        return False
    dx, dy = delta
    return (abs(ax * dx + ay * dy) <= .55 * (la + lb) * la
            and abs(ax * dy - ay * dx) <= .75 * la)


def _distant_rail_match(edge, obs, delta):
    """远端纵深一像素就能让斜梁看似转向。只在中心和两端横向投影相符时补配。"""
    if math.hypot(*delta) > .75:
        return False
    c, s = math.cos(obs.sight_rad), math.sin(obs.sight_rad)
    along = np.array([c, s])
    across = np.array([-s, c])
    # 未消除的单像素纵深偏差。近距离仍严格检查梁的方向和长度。
    uncertainty = math.sqrt(along @ obs.cov @ along)
    if uncertainty < .55:
        return False
    a, b = np.asarray(edge), np.asarray(obs.half_edge)
    if (a @ across) * (b @ across) < 0:
        b = -b
    diff = a - b
    return (min(abs(a @ across), abs(b @ across)) > .35
            and abs(delta @ across) + abs(diff @ across) < .25
            and abs(diff @ along) < 1.6 * uncertainty)


def _rail_visible(center, edge, pose, model, observations, width, blocked):
    """核实整段落地线都在视野内。任一端被裁掉、侧向看成细线或被遮挡均不能投空票。"""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)

    def endpoints(xy, half_edge):
        dx, dy = xy[0] - x, xy[1] - y
        ex, ey = half_edge
        return [model.project((dx + k * ex) * c + (dy + k * ey) * s,
                              (dx + k * ex) * s - (dy + k * ey) * c) for k in (-1, 1)]

    ends = endpoints(center, edge)
    if not all(model.near_depth + .55 < z < config.GUARDRAIL_VIEW_M
               and .05 < u < .95 and model.cy < v < .8
               for z, u, v in ends):
        return False
    left, right = sorted(u for _, u, _ in ends)
    if (right - left) * width < 8:
        return False
    if blocked is not None:
        lens = (x + c * model.x - s * model.y, y + s * model.x + c * model.y)
        if any(blocked(lens, (center[0] + k * edge[0], center[1] + k * edge[1]))
               for k in (-1, 0, 1)):
            return False
    far = max(z for z, _, _ in ends)
    for obs in observations:
        other = endpoints(obs.xy, obs.half_edge)
        near = min(z for z, _, _ in other) - obs.radius
        if near > far or max(z for z, _, _ in other) + obs.radius <= 0:
            continue
        pad = model.fx * obs.radius / max(.1, near)
        a, b = sorted(u for _, u, _ in other)
        if a - pad <= right and b + pad >= left:
            return False
    return True


def _observations(pose, detections, model, width):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    # 右向为正，转到数学角坐标时右轴为 (sin, -cos)。
    axes = np.array([[c, s], [s, -c]])
    result = []
    for d in sorted(detections, key=lambda item: item.confidence, reverse=True):
        if not all(math.isfinite(a) for a in (d.forward, d.right, d.radius, d.sigma, d.confidence)):
            continue
        threshold = config.YOLO_CONFIDENCE if d.kind == "parked_car" else 0.5
        if d.kind in {"motorcycle", "pedestrian"}:
            threshold = config.YOLO_ROAD_USER_SCORE
        if d.kind == "parked_car" and d.weak_vehicle:
            threshold = config.YOLO_WEAK_CONFIDENCE
        # 专项路障/锥桶模型的自带阈值较低，支持的候选已由模型侧复核。
        if d.subtype and d.kind == "cone":
            threshold = min(threshold, config.CONE_MIN_SCORE)
        elif d.subtype and d.kind == "barrier":
            threshold = min(threshold, config.BARRIER_MIN_SCORE)
        if d.confidence < threshold or d.forward <= model.x or min(d.radius, d.sigma) <= 0:
            continue
        if d.kind == "guardrail" and (not all(map(math.isfinite, d.half_edge))
                                      or math.hypot(*d.half_edge) < 1e-6):
            continue
        xy = axes @ [d.forward, d.right] + (x, y)
        edge = axes @ d.half_edge
        # 同帧重叠框只给一次证据。两只相邻的锥不能仅因测距误差带相交而合并。
        if any(
            o.kind == d.kind and math.dist(xy, o.xy) < max(0.16, 0.3 * min(d.radius, o.radius))
            and (d.kind != "guardrail" or _same_rail(o.half_edge, edge, xy - o.xy))
            and (d.kind != "barrier" or not d.subtype or not o.subtype or d.subtype == o.subtype)
            for o in result
        ):
            continue
        ray = axes @ [d.forward - model.x, d.right + model.y]
        distance = math.hypot(*ray)
        lateral = max(0.06, 0.12 * d.radius, 1.2 * distance / (model.fx * width))
        longitudinal = max(lateral, d.sigma * distance / (d.forward - model.x))
        unit = ray / distance
        cov = np.eye(2) * lateral**2 + np.outer(unit, unit) * (longitudinal**2 - lateral**2)
        result.append(_Reading(d.kind, float(d.radius), xy, cov / d.confidence,
                               math.atan2(ray[1], ray[0]), (float(edge[0]), float(edge[1])),
                               d.wall_suspect, d.tiny_cone, d.weak_vehicle, d.subtype))
    return result


class _Filter:
    """静物按地面接触点估算，通用跟踪器另支持匀速目标。"""

    def __init__(self, number, t, obs):
        self.id, self.kind, self.radius = number, obs.kind, obs.radius
        self.sight_rad = obs.sight_rad
        self.half_edge = obs.half_edge
        self.measured_edge = None
        self.wall_suspect = obs.wall_suspect
        self.tiny_cone = obs.tiny_cone
        self.weak_vehicle = obs.weak_vehicle
        self.subtype = obs.subtype
        # 保持日志兼容的 parked_car 名称。只用整框中心估速，旧的零散车窗边缘不估速。
        self.dynamic = self.kind not in ROADBLOCK_KINDS or self.kind in {"motorcycle", "pedestrian"} or (
            self.kind == "parked_car" and math.hypot(*obs.half_edge) > 0
        )
        self.first_seen = self.last_seen = t
        self.hits = 1
        self.clear_since = None
        self.last_clear = None
        self.misses = 0
        self.state = np.array([*obs.xy, 0.0, 0.0])
        self.cov = np.zeros((4, 4))
        self.cov[:2, :2] = obs.cov
        if self.dynamic:
            self.cov[2:, 2:] = np.eye(2) * 2.5**2

    @property
    def confirmed(self):
        if self.wall_suspect:
            return self.hits >= config.VEHICLE_WALL_HITS
        if self.tiny_cone or self.weak_vehicle:
            return self.hits >= 3
        return self.hits >= (2 if self.kind in DYNAMIC_KINDS or self.kind in {"cone", "guardrail"} else 3)

    def velocity(self):
        v = self.state[2:]
        if not self.dynamic:
            return 0.0, 0.0
        # 只有位移超过测距抖动且有连续观测时，才把速度用于占用预测。
        min_hits, min_span, min_speed, chi2 = 4, 0.25, 0.5, 6.25
        if self.kind == "parked_car" and self.subtype == "vehicle":
            # 分割模型检出的停放车在斜视/近距时的框底投影会随自车运动系统性漂移
            # （前视接近时 2~3 m/s、后视贴边经过时可达 6 m/s），需要更长的连续观测和
            # 更强的显著性才允许当作移动目标，避免静止银色小车被误判为横穿车辆。
            min_hits, min_span, min_speed, chi2 = 6, 0.8, 1.0, 9.0
        if self.hits < min_hits or self.last_seen - self.first_seen < min_span:
            return 0.0, 0.0
        if math.hypot(*v) < min_speed or v @ np.linalg.solve(self.cov[2:, 2:], v) < chi2:
            return 0.0, 0.0
        return float(v[0]), float(v[1])

    def predict(self, t):
        dt = min(1.0, t - self.last_seen)
        transition = np.eye(4)
        transition[:2, 2:] = np.eye(2) * dt
        state = transition @ self.state
        cov = transition @ self.cov @ transition.T
        if self.dynamic:
            gain = np.vstack((np.eye(2) * (0.5 * dt**2), np.eye(2) * dt))
            cov += gain @ gain.T * 2.0**2
        # 连续帧共用标定偏差。折扣旧信息，避免大量远距观测压过后续近距观测。
        # 对同一视角、相同噪声的静物，方差下限至少为单次测量的 0.15 / 1.15。
        cov[:2, :2] *= 1.15
        cov[:2, :2] += np.eye(2) * 0.02**2
        return state, cov

    def correct(self, t, obs, prediction, cost):
        state, cov = prediction
        # 关联门限内但偏差较大的观测降低权重。
        noise = obs.cov * max(1.0, cost / 4)
        gain = np.linalg.solve(cov[:2, :2] + noise, cov[:2, :]).T
        self.state = state + gain @ (obs.xy - state[:2])
        residual = np.eye(4)
        residual[:, :2] -= gain
        self.cov = residual @ cov @ residual.T + gain @ noise @ gain.T
        self.radius = max(obs.radius, 0.75 * self.radius + 0.25 * obs.radius)
        self.sight_rad = obs.sight_rad
        if obs.subtype:
            self.subtype = obs.subtype
        if self.kind == "guardrail":
            # 车辆转向后，左右端点在图像中可能互换。先统一方向再按位置滤波增益融合，
            # 同时保留最新实测边和滤波边，避免把纵向测距波动当成横向占道。
            old, new = np.asarray(self.half_edge), np.asarray(obs.half_edge)
            if old @ new < 0:
                new = -new
            weight = min(.85, max(.15, float(np.trace(gain[:2])) / 2))
            edge = old + weight * (new - old)
            self.half_edge = float(edge[0]), float(edge[1])
            self.measured_edge = obs.half_edge
            if not self.confirmed and (self.misses or t - self.last_seen > GUARDRAIL_VOTE_GAP_S):
                self.first_seen, self.hits = t, 0
        else:
            self.half_edge = obs.half_edge
        # 刹停后盲区会保留旧候选，几秒后的偶发框不能和它凑成两次连续确认。
        # 已确认实物和待核实的占用范围都保留，避免因暂时丢帧错误放行。
        if (self.kind in DYNAMIC_KINDS and not self.confirmed
                and t - self.last_seen > config.VEHICLE_VOTE_GAP_S):
            self.first_seen, self.hits = t, 0
            self.weak_vehicle = obs.weak_vehicle
        self.weak_vehicle = self.weak_vehicle and obs.weak_vehicle
        # 后续清晰车辆框可以提前解除疑似标记。已确认物体不能被一帧裁边框降级。
        self.wall_suspect = self.wall_suspect and obs.wall_suspect
        # 两帧都只有极少数背光像素时先减速观察。靠近后出现清晰锥身即可正常确认。
        self.tiny_cone = self.tiny_cone and obs.tiny_cone
        self.last_seen = t
        self.hits += 1
        self.clear_since = None
        self.last_clear = None
        self.misses = 0

    def snapshot(self, t):
        vx, vy = self.velocity()
        age = t - self.last_seen
        x, y = self.state[:2] + np.array([vx, vy]) * min(age, PREDICT_S)
        values, vectors = np.linalg.eigh(self.cov[:2, :2])
        # 漏检期间不增加证据，给可能的位移和速度变化逐步留出余量。
        drift = min(age, PREDICT_S) * (0.45 if vx or vy else 0.06)
        small, large = np.sqrt(np.maximum(0, values) + drift**2)
        return Track(
            self.id, self.kind, float(x), float(y), self.radius, float(large), self.hits,
            self.confirmed, self.last_seen, vx, vy, float(small),
            math.atan2(vectors[1, 1], vectors[0, 1]), age, self.sight_rad, self.half_edge,
            self.wall_suspect, self.measured_edge, self.tiny_cone,
            weak_vehicle=self.weak_vehicle, subtype=self.subtype,
        )

    def stale_candidate(self, t, pose):
        if self.confirmed:
            return False
        if self.kind == "guardrail":
            # 即使中心较远，某一端也可能仍在车头盲区。
            return (t - self.last_seen > GUARDRAIL_VOTE_GAP_S and
                    math.dist(self.state[:2], pose[:2]) > 6 + self.radius + math.hypot(*self.half_edge))
        return t - self.last_seen > PENDING_S and math.dist(self.state[:2], pose[:2]) > 6 + self.radius

    def expired(self, t, pose, model, observations, width, blocked):
        age = t - self.last_seen
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = self.state[:2] - (x, y)
        forward, right = dx * c + dy * s, dx * s - dy * c
        rail = self.kind == "guardrail"
        if rail and math.hypot(dx, dy) > config.STATIC_MEMORY_RANGE_M + self.radius + math.hypot(*self.half_edge):
            return True
        extent = abs(self.half_edge[0] * c + self.half_edge[1] * s) if rail else 0.
        if forward + extent < -4.0 - self.radius:
            return True
        # 远处的单帧候选快速撤销。近物若随刹车进入盲区，不能靠超时放行。
        if self.stale_candidate(t, pose):
            return True
        if self.wall_suspect and not self.confirmed:
            # 近墙候选由 VehicleStream 逐张核对实际像素、原始框及视线后撤回。
            # 此处只有落地点，不能把黑屏或被裁掉的车身计作空检。
            return False
        if rail:
            visible = _rail_visible(self.state[:2], self.half_edge, pose, model, observations, width, blocked)
            if self.last_clear is not None and t - self.last_clear > GUARDRAIL_VOTE_GAP_S:
                self.clear_since, self.misses = None, 0
            self.last_clear = t if visible else None
        else:
            depth, u, v = model.project(forward, right)
            visible = (
                model.near_depth + 0.55 < depth < 16
                and 0.05 < u < 0.95
                and model.cy < v < 0.8
            )
        if visible and not rail:
            # 更近的物体可能挡住视线。此时漏检不能当作该处已经空闲。
            for obs in observations:
                ox, oy = obs.xy - (x, y)
                z, other_u, _ = model.project(ox * c + oy * s, ox * s - oy * c)
                if 0 < z < depth - 0.4 and abs(other_u - u) * z < model.fx * obs.radius:
                    visible = False
                    break
        if visible:
            if self.clear_since is None:
                self.clear_since = t
            self.misses += 1
            if not self.confirmed:
                return self.misses >= 3 and t - self.clear_since >= PENDING_S
            # 车头、车尾和侧窗在转弯过程中会交替被遮挡。短时丢失不能截短车排。
            clear_time = 1.5 if self.kind in DYNAMIC_KINDS else CLEAR_S
            return self.misses >= 5 and t - self.clear_since >= clear_time
        self.clear_since = None
        self.misses = 0
        if rail:
            return False
        # 车头盲区和转弯时的侧方盲区仍保留障碍，不能因停车等待耗时而抹掉。
        keep_s = PREDICT_S if self.velocity() != (0.0, 0.0) else 8.0
        return age > keep_s and math.hypot(dx, dy) > 7 + self.radius


class ObstacleMap:
    def __init__(self, id_base=0):
        self._id_base = id_base
        self.reset()

    def reset(self):
        self.generation = getattr(self, "generation", 0) + 1
        self._filters = {}
        self._next_id = self._id_base + 1
        self._time = None
        self._tracks = []

    def predict_at(self, t):
        """异步图像按拍摄时间融合，再推算至本次控制时刻。预测不增加命中或漏检数。"""
        return [f.snapshot(t) for f in self._filters.values()]

    def clear_candidate(self, track):
        """仅撤回交叉复核过的旧候选。异步复查不能删除已更新或已确认的实物。"""
        item = self._filters.get(track.id)
        if (item is None or item.kind not in DYNAMIC_KINDS or item.confirmed
                or item.last_seen != track.last_seen):
            return False
        del self._filters[track.id]
        self._tracks = [o for o in self._tracks if o.id != track.id]
        return True

    def update(self, t, pose, detections, camera, *, blocked=None) -> list[Track]:
        """每个有效前视帧调用一次，输出沿用 pose 的坐标系。

        pose 为 (x, y, 数学航向弧度)，同一轮不得切换坐标系。空列表表示本帧
        未检出，缺帧不可作为清除依据。
        """
        if not all(math.isfinite(n) for n in (t, *pose)):
            raise ValueError("视觉障碍物的时间或定位无效")
        if self._time is not None and t < self._time:
            self.reset()
        if t == self._time:
            return self._tracks.copy()
        shape = camera.get("frame_shape") or (camera["image_height"], camera["image_width"])
        model = GroundProjection.from_camera(camera, shape)
        observations = _observations(pose, detections, model, shape[1])
        self._time = t
        # 按马氏距离做一对一关联。先检查几何距离，防止很远的低精度点吸收近处目标。
        edges, predictions = [], {}
        for key, item in self._filters.items():
            if item.stale_candidate(t, pose):
                continue
            state, cov = item.predict(t)
            predictions[key] = state, cov
            for i, obs in enumerate(observations):
                if item.kind != obs.kind or math.dist(state[:2], obs.xy) > 4:
                    continue
                if (item.kind == "barrier" and item.subtype and obs.subtype
                        and item.subtype != obs.subtype):
                    continue
                delta = obs.xy - state[:2]
                if (item.kind == "guardrail" and not _same_rail(item.half_edge, obs.half_edge, delta)
                        and not _distant_rail_match(item.half_edge, obs, delta)):
                    continue
                # 多个车身边缘点在同一帧竞争匹配。二维协方差直接求二次型，
                # 避免为每一对近邻都启动一次通用矩阵求解。
                a = cov[0, 0] + obs.cov[0, 0]
                b = cov[0, 1] + obs.cov[0, 1]
                d = cov[1, 1] + obs.cov[1, 1]
                dx, dy = delta
                cost = float((d * dx * dx + a * dy * dy - 2 * b * dx * dy)
                             / max(1e-14, a * d - b * b))
                if cost <= 10:
                    edges.append((cost, key, i))

        matched, used = set(), set()
        for cost, key, i in sorted(edges):
            if key in matched or i in used:
                continue
            self._filters[key].correct(t, observations[i], predictions[key], cost)
            matched.add(key)
            used.add(i)
        for key, item in list(self._filters.items()):
            if key not in matched and item.expired(t, pose, model, observations, shape[1], blocked):
                del self._filters[key]
        for i, obs in enumerate(observations):
            if i not in used:
                self._filters[self._next_id] = _Filter(self._next_id, t, obs)
                self._next_id += 1
        self._tracks = [item.snapshot(t) for item in self._filters.values()]
        return self._tracks.copy()
