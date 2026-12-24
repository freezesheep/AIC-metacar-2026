"""从相邻的同名东西馆、南北楼等建筑推定园区方位。结果不代表平台罗盘。"""

import math
import re
from collections import defaultdict

from shapely import bounds
from shapely.affinity import rotate


_NAME = re.compile(r"(.+)([东西南北])([馆楼区座厅院栋塔翼])")
_ALIGNMENT = math.radians(2)


def _edge_angle(shape):
    a, b = shape.exterior.coords[:2]
    return math.atan2(b[1] - a[1], b[0] - a[0])


def _bounds(shape, axis) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = bounds(rotate(shape, -axis, origin=(0, 0), use_radians=True))
    return float(x0), float(y0), float(x1), float(y1)


def _separator(first, second) -> tuple[float, float, float] | None:
    """返回从前一栋指向后一栋的共边法线。楼心连线会受错位和楼宽影响。"""
    angle = _edge_angle(first)
    delta = math.remainder(_edge_angle(second) - angle, math.pi / 2)
    if abs(delta) > _ALIGNMENT:
        return None
    choices = []
    for axis in (angle + delta / 2, angle + delta / 2 + math.pi / 2):
        # 用共同的楼面坐标比较两栋的投影，允许整张地图旋转。
        a, b = _bounds(first, axis), _bounds(second, axis)
        overlap = min(a[3], b[3]) - max(a[1], b[1])
        if overlap < max(2.0, 0.25 * min(a[3] - a[1], b[3] - b[1])):
            continue
        forward, backward = b[0] - a[2], a[0] - b[2]
        gap = max(forward, backward)
        # 允许楼体坐标取整的小误差。隔得太远、仅在角点相接或相互穿插均不采信。
        if -0.15 <= gap <= min(6.0, 0.25 * min(a[2] - a[0], b[2] - b[0])):
            choices.append((axis if forward > backward else axis + math.pi, gap, overlap))
    return choices[0] if len(choices) == 1 else None


def infer_east(blocks, frame):
    """返回世界系正东的数学角（弧度）及可记录的依据。缺证或冲突时沿用世界 +X。"""
    groups = defaultdict(lambda: defaultdict(list))
    for block in blocks:
        match = _NAME.fullmatch((block.info.get("name") or "").strip())
        if match:
            prefix, direction, suffix = match.groups()
            if sum(char.isalnum() for char in prefix) >= 2:
                groups[prefix, suffix][direction].append(block)

    angles, pairs = [], []
    for group in groups.values():
        for start, end, turn in (("西", "东", 0), ("南", "北", -math.pi / 2)):
            if len(group[start]) != 1 or len(group[end]) != 1:
                continue
            first, second = group[start][0], group[end][0]
            separation = _separator(first.shape, second.shape)
            if separation is None:
                continue
            axis, gap, overlap = separation
            east = math.remainder(axis + turn + frame.angle, math.tau)
            angles.append(east)
            pairs.append({
                "from": first.info["name"], "to": second.info["name"],
                "gap_m": round(gap, 3), "overlap_m": round(overlap, 3),
                "east_deg": round(math.degrees(east), 6),
            })

    if angles:
        east = math.atan2(sum(map(math.sin, angles)), sum(map(math.cos, angles)))
        if all(abs(math.remainder(a - east, math.tau)) <= _ALIGNMENT for a in angles):
            return east, {
                "source": "paired_buildings", "east_deg": round(math.degrees(east), 6),
                "reason": "按相邻同名建筑的方位字与相对楼面推定", "pairs": pairs,
            }
    return 0.0, {
        "source": "fallback", "east_deg": 0.0,
        "reason": "楼对方位冲突" if angles else "无可靠的相邻方位楼对", "pairs": pairs,
    }
