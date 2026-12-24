"""楼群局部坐标、真实障碍物和可用于离线试算的楼间通道。"""

from __future__ import annotations

import math
from dataclasses import dataclass

from shapely import LineString, Point, Polygon, box, union_all
from shapely.affinity import affine_transform

import config
from navigation.map_builder import SLOT, valid_xy, visible_objects


@dataclass(frozen=True)
class Frame:
    """原点在起点，局部 X 沿楼的长边，局部 Y 从近排指向远排。单位 m。"""

    x: float
    y: float
    angle: float  # 数学角，弧度

    def local(self, x, y):
        c, s = math.cos(self.angle), math.sin(self.angle)
        dx, dy = x - self.x, y - self.y
        return c * dx + s * dy, -s * dx + c * dy

    def world(self, x, y):
        c, s = math.cos(self.angle), math.sin(self.angle)
        return self.x + c * x - s * y, self.y + s * x + c * y

    def to_local_shape(self, shape):
        """视觉跟踪始终用世界坐标。规划或更换车位时再把整个外轮廓转到楼群坐标。"""
        c, s = math.cos(self.angle), math.sin(self.angle)
        dx, dy = self.local(0.0, 0.0)
        return affine_transform(shape, (c, s, -s, c, dx, dy))

    def rectangle(self, obj, *, obstacle=False):
        if not valid_xy(obj):
            raise ValueError("缺少对象位置")
        center = self.local(obj["pos_x"], obj["pos_y"])
        length, width = obj.get("length"), obj.get("width")
        if not all(v and math.isfinite(v) and v > 0 for v in (length, width)):
            if obstacle:
                return Point(center).buffer(1.5)
            raise ValueError("楼栋尺寸缺失，不能建立外轮廓")
        if obj.get("ori_z") is None and obstacle:
            return Point(center).buffer(math.hypot(length, width) / 2)
        direction = -math.radians(obj["ori_z"]) - self.angle
        c, s = math.cos(direction), math.sin(direction)
        return Polygon(
            (
                center[0] + i * c * length / 2 - j * s * width / 2,
                center[1] + i * s * length / 2 + j * c * width / 2,
            )
            for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))
        )


@dataclass
class Block:
    info: dict
    shape: Polygon
    row_face: float | None = None

    @property
    def x(self):
        return self.shape.centroid.x

    @property
    def face(self):
        return self.shape.bounds[1]


class Campus:
    """只在能识别出平行楼排、直行入口的场景做几何试算。未观测空间默认关闭。"""

    def __init__(self, ext, samples, target_id, *, yaw_tolerance_deg=0.1):
        sample = samples[0]
        pose, car = sample["pose_gnss"], sample["main_vehicle"]
        self.length, self.width = car["length"], car["width"]
        if not all(v and math.isfinite(v) and v > 0 for v in (self.length, self.width)):
            raise ValueError("主车尺寸无效")
        self.radius = 0.5 * math.hypot(self.length, self.width)
        matches = [b for b in ext["buildings"] if str(b["id"]) == str(target_id)]
        if len(matches) != 1:
            raise ValueError("目标楼栋无法唯一匹配")
        dest = matches[0]
        self.frame = Frame(pose["pos_x"], pose["pos_y"], -math.radians(dest["ori_z"]))
        self.yaw = pose["ori_z"]
        # 离线门牌拟合和直线测绘仍要求正视。导航规划会使用 GNSS 实测航向接入。
        yaw_error = math.remainder(dest["ori_z"] - self.yaw - 90, 360)
        if not math.isfinite(yaw_error) or abs(yaw_error) > yaw_tolerance_deg:
            raise ValueError(f"起点车头与楼排法线偏差 {yaw_error:.2f}°，超出允许范围")
        for snap in samples:
            p = snap["pose_gnss"]
            if (
                math.hypot(*self.frame.local(p["pos_x"], p["pos_y"])) > 0.15
                or abs(math.remainder(p["ori_z"] - self.yaw, 360)) > 0.2
            ):
                raise ValueError("采样存在明显位移或转向，请单独提供静止观测")
        self.blocks = [Block(b, self.frame.rectangle(b)) for b in ext["buildings"]]
        self.target = next(b for b in self.blocks if b.info is dest)
        aligned = [
            b
            for b in self.blocks
            if abs(math.remainder(b.info["ori_z"] - dest["ori_z"], 360)) < 0.1 and b.face > 0
        ]
        if not aligned:
            raise ValueError("缺少前方同向楼体")
        nearest = min(b.face for b in aligned)
        self.front = sorted([b for b in aligned if abs(b.face - nearest) <= 2.5], key=lambda b: b.x)
        self.back = sorted(
            [b for b in aligned if abs(b.face - self.target.face) <= 2.5], key=lambda b: b.x
        )
        # 同排可视门牌大致共面，楼体碰撞矩形的宽度却可能不同。
        self.target.row_face = min(b.face for b in self.back)
        self.outer = []  # 观测到的物体包络，含未证实为空的车位
        seen = set()
        for snap in samples:
            for item in visible_objects(snap):
                key = tuple(
                    item.get(k) for k in ("type", "pos_x", "pos_y", "length", "width", "ori_z")
                )
                if key in seen:
                    continue
                seen.add(key)
                self.outer.append(
                    (
                        "slot" if item["type"] == SLOT else "obstacle",
                        self.frame.rectangle(item, obstacle=True),
                    )
                )
        # 本阶段没有区域可通行性语义，保守预留所有下发的停车和功能区域。
        self.outer.extend(("region", self.frame.rectangle(r)) for r in ext["regions"])
        self.blocked = union_all([b.shape for b in self.blocks] + [o for _, o in self.outer])
        self.hypothesis = self._corridor()
        self.geometry = self.hypothesis.difference(self.blocked)
        self.verified = Polygon()  # 静止相机所见地面无法证明整车净空

    def _corridor(self):
        flank_left = [b.shape.bounds[2] for b in self.front if b.x < 0]
        flank_right = [b.shape.bounds[0] for b in self.front if b.x > 0]
        if not flank_left or not flank_right:
            raise ValueError("起点前方找不到成对的楼间开口")
        self.gap = max(flank_left), min(flank_right)
        if not self.gap[0] < 0 < self.gap[1]:
            raise ValueError("直行方向与近排楼体相交")
        depth = self.length + config.BODY_MARGIN_M
        if self.target in self.front:
            self.aisle = (-depth, min(b.face for b in self.front))
            return box(
                min(b.shape.bounds[0] for b in self.front),
                -depth,
                max(b.shape.bounds[2] for b in self.front),
                max(b.face for b in self.front),
            )
        if any(
            b not in self.front and b not in self.back and 0 < b.face < self.target.face
            for b in self.blocks
        ):
            raise ValueError("目标前存在其他楼排，无法建立双排通道假设")
        self.aisle = max(b.shape.bounds[3] for b in self.front), min(b.face for b in self.back)
        if self.aisle[1] - self.aisle[0] <= self.width + 2 * config.BODY_MARGIN_M:
            raise ValueError("两排之间无足够通行宽度")
        # 限制在入口开口与两排相对的范围内，禁止从楼群外侧或对侧空白绕行。
        xmin = max(min(b.shape.bounds[0] for b in row) for row in (self.front, self.back))
        xmax = min(max(b.shape.bounds[2] for b in row) for row in (self.front, self.back))
        entry = box(self.gap[0], -depth, self.gap[1], self.aisle[1])
        aisle = box(xmin, self.aisle[0], xmax, max(b.face for b in self.back))
        return entry.union(aisle)

    def occluders(self, camera_xy, door):
        ray = LineString([camera_xy, door])
        return [
            b.info["name"] for b in self.blocks if b is not self.target and ray.intersects(b.shape)
        ]
