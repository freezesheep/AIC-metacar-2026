"""根据当轮楼体布局判别地图，建立不依赖住宅楼排的园区几何。"""

from __future__ import annotations

import math

import shapely
from metacar import RegionType

import config
from navigation.campus import Block, Frame

OPENING_LEAD_M = 6.5  # 开场沿车头方向直行，给任务牌支柱留出距离


def opening_lead(pose):
    """局部 +X 沿起步方向，重规划只保留未走完的开场直线。"""
    x, y, yaw = pose
    if x >= -0.15 and abs(y) < 1 and abs(yaw) <= math.radians(config.NAV_START_YAW_DEG):
        return max(0.0, OPENING_LEAD_M - max(0.0, x))
    return 0.0


def is_residential_layout(ext, start):
    """原住宅规划要求同向楼体、正对通道的初始航向和近排两侧的楼体。"""
    buildings = ext["buildings"]
    if len(buildings) < 2:
        return False
    origin = start["pose_gnss"]
    angle = buildings[0]["ori_z"]
    if abs(math.remainder(angle - origin["ori_z"] - 90, 360)) > config.NAV_START_YAW_DEG:
        return False
    frame = Frame(origin["pos_x"], origin["pos_y"], -math.radians(angle))
    front = []
    for b in buildings:
        if abs(math.remainder(b["ori_z"] - angle, 360)) >= 0.1:
            return False
        left, face, right, _ = frame.rectangle(b).bounds
        if face <= 0:
            return False
        front.append((face, left, right))
    first = min(row[0] for row in front)
    near = [row for row in front if row[0] <= first + 2.5]
    far = [row[0] for row in front if row[0] > first + 2.5]
    return (
        (not far or max(far) - min(far) <= 2.5)
        and any(right < 0 for _, _, right in near)
        and any(left > 0 for _, left, _ in near)
        and all(left > 0 or right < 0 for _, left, right in near)
    )


class OpenCampus:
    """原点取开场定位，局部 +X 沿开场车头。重规划时保持此坐标系。"""

    def __init__(self, ext, start, markers, *, reserve_parking=False):
        origin, car = start["pose_gnss"], start["main_vehicle"]
        self.length, self.width = car["length"], car["width"]
        if not all(math.isfinite(v) and v > 0 for v in (self.length, self.width)):
            raise ValueError("主车尺寸无效")
        self.radius = 0.5 * math.hypot(self.length, self.width)
        self.frame = Frame(origin["pos_x"], origin["pos_y"], -math.radians(origin["ori_z"]))
        self.blocks = [Block(b, self.frame.rectangle(b)) for b in ext["buildings"]]
        if not self.blocks:
            raise ValueError("缺少园区建筑轮廓")
        buildings = [b.shape for b in self.blocks]
        forbidden = [
            self.frame.rectangle(r)
            for r in ext["regions"] if reserve_parking or r["type"] != RegionType.NORMAL_PARKING.value
        ]
        slots = [self.frame.rectangle(m) for m in markers]
        if reserve_parking:
            # 入口任务不进车位，即使途中平台不再下发开场的车位标记也保留边界。
            forbidden.extend(slots)
        # 仅用给定几何围出候选域，外围只外扩一个转弯半径。未观测区不计入已验证域。
        anchors = [shapely.Point(0, 0), *slots]
        outline = shapely.GeometryCollection(buildings + anchors).convex_hull
        self.hypothesis = outline.buffer(max(config.TURN_RADIUS_M, self.radius + 1.0))
        # 绕楼时保留各自的边界。相邻楼体合并后的外接框可能遮住两个楼间通道。
        self.outlines = tuple(buildings + forbidden)
        self.blocked = shapely.union_all(self.outlines)
        self.geometry = self.hypothesis.difference(self.blocked)
        self.verified = shapely.Polygon()
