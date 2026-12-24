"""用本轮静态建筑轮廓核对视觉落地点，保持相机原始观测顺序。"""

from __future__ import annotations

import math
from dataclasses import replace

from shapely import LineString, Point, STRtree, linestrings

import config
from navigation.campus import Frame
from navigation.obstacle_map import DYNAMIC_KINDS
from perception.camera import GroundProjection


class VehicleGate:
    """按场景建立一次世界坐标索引，前视和两路侧视共用。"""

    def __init__(self, buildings):
        world = Frame(0.0, 0.0, 0.0)
        walls = []
        for obj in buildings:
            # 缺少外轮廓的楼不能充当遮挡证据。规划器另行检查地图完整性。
            try:
                if math.isfinite(obj["ori_z"]):
                    walls.append(world.rectangle(obj))
            except (KeyError, TypeError, ValueError):
                continue
        self._walls = STRtree(walls) if walls else None

    def blocked(self, lens, target):
        """复查空帧前先排除被建筑遮住的目标。"""
        return self._walls is not None and bool(
            self._walls.query(LineString([lens, target]), predicate="intersects").size
        )

    def _suspect(self, pose, camera, item):
        # 前视和侧视已分别转成沿镜头朝向的局部坐标系。底边中心可能落在墙前，
        # 离镜头最近的框角却紧贴墙。按完整底边而非内缩后的跟踪线段算距离。
        ex, ey = item.half_edge
        half = math.hypot(ex, ey)
        if half < 0.01:
            return False
        shape = camera.get("frame_shape") or (camera["image_height"], camera["image_width"])
        h, w = shape[:2]
        x, y, width, height = item.box
        model = GroundProjection.from_camera(camera, shape)
        depth, _, _ = model.project(item.forward, item.right)
        tall = height * depth / (model.fy * h)
        side_cut = x <= .015 * w or x + width >= .985 * w
        top_cut = y <= .025 * h
        # 单独的贴墙、裁边或低分都不构成误检。保留正常比例的轿车和横停车。
        if not (tall >= 3.2 and (top_cut or height > 1.35 * width)
                or side_cut and top_cut and height >= .60 * h and height > width):
            return False
        px, py, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        tx = px + c * item.forward + s * item.right
        ty = py + s * item.forward - c * item.right
        scale = (half + item.radius) / half
        dx, dy = (c * ex + s * ey) * scale, (s * ex - c * ey) * scale
        edge = LineString([(tx - dx, ty - dy), (tx + dx, ty + dy)])
        return bool(self._walls.query(edge, predicate="dwithin", distance=config.VEHICLE_WALL_GAP_M).size)

    def filter(self, pose, camera, detections, *, roadblocks=False):
        """返回可见检测及楼体遮挡数。锥桶可紧贴外墙，不沿用车辆的误差带。"""
        items = list(detections)
        kinds = ("cone", "barrier", "guardrail") if roadblocks else DYNAMIC_KINDS
        if self._walls is None or not any(d.kind in kinds for d in items):
            return items, 0

        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        mount = camera["position"]
        # 安装偏移是前、左，检测结果是前、右。视线从镜头出发，不能从车心出发。
        ox = x + c * mount["x"] - s * mount["y"]
        oy = y + s * mount["x"] + c * mount["y"]
        angle = math.radians(camera["orientation"]["ori_z"])
        ca, sa = math.cos(angle), math.sin(angle)
        rays, indices = [], []
        for i, d in enumerate(items):
            if d.kind not in kinds:
                continue
            forward, right = d.forward - mount["x"], d.right + mount["y"]
            depth = forward * ca + right * sa
            distance = math.hypot(forward, right)
            if not (math.isfinite(distance) and math.isfinite(d.sigma) and depth > 0 and distance > 0):
                continue  # 无有效射线，留给跟踪器的测量有效性检查。

            # 远处窗台的落地点可能被投影到墙前。只沿视线延长误差带，不向两侧
            # 膨胀整栋楼，以保留与外墙平行、相邻的车辆。延伸量小于普通小车宽度。
            error = d.sigma * distance / depth
            # 锥栏只有落在墙后且测距误差不足以解释时才剔除。
            margin = -min(0.8, 1.5 * error) if roadblocks else min(1.2, max(0.20, 2.4 * error))
            k = 1.0 + margin / distance
            # 护栏可从墙角伸出，中心和两端的视线全部被遮住才剔除。
            for offset in ((-1, 0, 1) if d.kind == "guardrail" else (0,)):
                f = forward + offset * d.half_edge[0]
                r = right + offset * d.half_edge[1]
                tx = ox + k * (f * c + r * s)
                ty = oy + k * (f * s - r * c)
                rays.append(((ox, oy), (tx, ty)))
                indices.append(i)
        if not rays:
            return items, 0

        # 同一条射线穿过多栋楼只算一次，车底落在楼内和被楼遮住两种情况都剔除。
        hits, _ = self._walls.query(linestrings(rays), predicate="intersects")
        blocked = set(hits)
        hidden = set(indices) - {i for j, i in enumerate(indices) if j not in blocked}
        visible = []
        for i, item in enumerate(items):
            if i in hidden:
                continue
            # 四路视觉（多视角后端）的检测带有 subtype：落地点贴着楼体轮廓的路障多是
            # 店面栏杆、楼梯扶手等楼体附着物；分割模型的车辆贴着楼体则多是立面/店面玻璃
            # 被误判为车。旧颜色检测与旧 YOLOX 的 subtype 为空，不受此规则影响。
            subtype = getattr(item, "subtype", "")
            if subtype and (roadblocks or item.kind == "parked_car"):
                tx = x + c * item.forward + s * item.right
                ty = y + s * item.forward - c * item.right
                clearance = (config.VEHICLE_WALL_CLEARANCE_M if item.kind == "parked_car"
                             else config.BARRIER_WALL_CLEARANCE_M)
                if self._walls.query(Point(tx, ty), predicate="dwithin", distance=clearance).size:
                    continue
            if not roadblocks and item.kind == "parked_car" and self._suspect(pose, camera, item):
                item = replace(item, wall_suspect=True)
            visible.append(item)
        return visible, len(items) - len(visible)
