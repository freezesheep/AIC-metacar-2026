"""在世界坐标中比较车身、禁停区和单车位。平台 ori_z 是顺时针角度。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median

from shapely import Polygon

from . import settings as cfg


def polygon(points):
    if isinstance(points, Polygon):
        shape = points
    else:
        xy = [(float(x), float(y)) for x, y in points]
        if not all(math.isfinite(x) and math.isfinite(y) for x, y in xy):
            raise ValueError("轮廓坐标异常")
        shape = Polygon(xy)
    if not shape.is_valid or shape.area <= 1e-6:
        raise ValueError("轮廓退化或自交")
    return shape


def vertices(shape):
    return [list(xy) for xy in list(shape.exterior.coords)[:-1]]


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    length: float
    width: float
    heading: float  # 局部长度方向，数学角弧度

    @classmethod
    def region(cls, item):
        x, y, length, width, yaw = (
            float(item[key]) for key in ("pos_x", "pos_y", "length", "width", "ori_z")
        )
        if not all(map(math.isfinite, (x, y, length, width, yaw))) or min(length, width) <= 0:
            raise ValueError("区域尺寸或方向无效")
        if length < width:
            length, width, yaw = width, length, yaw - 90
        return cls(x, y, length, width, -math.radians(yaw))

    @classmethod
    def fitted(cls, shape):
        coords = shape.minimum_rotated_rectangle.exterior.coords
        a, b, c = coords[:3]
        if math.dist(a, b) < math.dist(b, c):
            a, c = c, a
        return cls(
            (a[0]+c[0])/2, (a[1]+c[1])/2, math.dist(a, b), math.dist(b, c),
            math.atan2(b[1]-a[1], b[0]-a[0]),
        )

    @property
    def single(self):
        lo, hi = cfg.SLOT_LENGTH
        wlo, whi = cfg.SLOT_WIDTH
        return lo <= self.length <= hi and wlo <= self.width <= whi

    def as_slot(self, index):
        return {
            "type": 0, "id": f"vision_{index}", "pos_x": self.x, "pos_y": self.y,
            "pos_z": 0.0, "ori_z": (-math.degrees(self.heading)) % 180,
            "ori_x": 0.0, "ori_y": 0.0, "length": self.length, "width": self.width,
        }

    def shape(self):
        c, s = math.cos(self.heading), math.sin(self.heading)
        a, b = self.length/2, self.width/2
        return Polygon([
            (self.x + c*u - s*v, self.y + s*u + c*v)
            for u, v in ((a,b), (-a,b), (-a,-b), (a,-b))
        ])

    def clearance(self, body):
        """车身全部顶点相对四条边的最小净距。负值表示至少一处越界。"""
        c, s = math.cos(self.heading), math.sin(self.heading)
        return min(
            min(
                self.length/2 - abs(c*(x-self.x) + s*(y-self.y)),
                self.width/2 - abs(c*(y-self.y) - s*(x-self.x)),
            )
            for x, y in body.exterior.coords
        )


def fused_rect(rectangles):
    """长轴相差 180° 的矩形等价，跨越角度零点时也应按同一方向聚合。"""
    ref = rectangles[-1].heading
    return Rect(
        median(r.x for r in rectangles), median(r.y for r in rectangles),
        median(r.length for r in rectangles), median(r.width for r in rectangles),
        ref + median(math.remainder(r.heading - ref, math.pi) for r in rectangles),
    )


@dataclass(frozen=True)
class Zone:
    raw: dict
    rect: Rect
    shape: Polygon
    visual: bool = False

    @classmethod
    def load(cls, raw, visual=False):
        rect = Rect.region(raw)
        return cls(raw, rect, rect.shape(), visual)


def judge(body, zones, uncertainty):
    """任何一处确定违规即可上报。误差带覆盖判定边界时保留待复查。"""
    if not math.isfinite(uncertainty) or uncertainty < 0:
        raise ValueError("车身定位误差必须为非负有限值")
    if not zones:
        return "uncertain", ["缺少有效停车区域"], None
    core = body.buffer(-uncertainty, join_style="mitre") if uncertainty else body
    if core.is_empty:
        return "uncertain", ["车身定位误差过大"], None
    nearby = [z for z in zones if z.shape.distance(body) <= uncertainty + cfg.LINE_HALF_WIDTH]
    restricted = [z for z in nearby if z.raw["type"] == 1]
    if any(core.intersection(z.shape).area > 1e-6 for z in restricted):
        return "violation", ["占用禁停区"], None
    normal = [z for z in nearby if z.raw["type"] == 0]
    slots = [z for z in normal if z.rect.single]
    # 大区中的视觉车位只能由实际标线恢复。整片停车区不能代替单个合法车位。
    blocks = [z for z in normal if not z.rect.single]
    if not slots:
        if restricted:
            return "uncertain", ["靠近禁停区边界"], None
        if blocks:
            margin = max(z.rect.clearance(body) for z in blocks)
            if margin < -uncertainty:
                return "violation", ["越界停车"], margin
            return "uncertain", ["缺少单车位边界"], margin
        # 提取到但离停车区较远的轮廓也可能是通道中的车辆，不能直接报违规。
        return "uncertain", ["未关联到停车区域"], None

    best = max(slots, key=lambda z: z.rect.clearance(body))
    margin = best.rect.clearance(body)
    error = uncertainty + (cfg.LINE_FIT_ERROR if best.visual else 0)
    half_line = cfg.LINE_HALF_WIDTH
    if margin > half_line + error:
        if restricted:
            return "uncertain", ["靠近禁停区边界"], margin
        return "normal", [], margin
    if margin + error > half_line + 1e-8:
        return "uncertain", ["临近车位线"], margin
    hits = [
        z for z in slots
        if core.intersection(z.shape).area > cfg.CROSS_FRACTION * core.area
    ]
    if len(hits) >= 2:
        return "violation", ["跨车位停车", "压线停车"], margin
    if best.visual and not hits:
        return "uncertain", ["相邻车位标线不足"], margin
    return "violation", ["越界停车" if margin < -half_line else "压线停车"], margin


def classify(footprint, regions, *, slots=(), uncertainty=0.0):
    """单次离线几何诊断。slots 为已经过多帧验证的补充车位。"""
    zones = [Zone.load(z) for z in regions if z["type"] in (0, 1)]
    zones.extend(Zone.load(z, True) for z in slots if z["type"] == 0)
    state, reasons, margin = judge(polygon(footprint), zones, uncertainty)
    return {"status": state, "reasons": reasons, "clearance_m": margin}
