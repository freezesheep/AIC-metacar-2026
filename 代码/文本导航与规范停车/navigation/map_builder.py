"""只按 SDK 实际下发的几何量绘制俯视图。空白部分表示未知。"""

from __future__ import annotations

import math
from html import escape

from metacar import ObstacleType, RegionType

SLOT = ObstacleType.PARKING_SLOT.value
ROAD_USER_TYPES = {t.value for t in (
    ObstacleType.MOTORCYCLE, ObstacleType.RIDER, ObstacleType.PEDESTRIAN,
)}
CAR_TYPES = {
    t.value
    for t in (ObstacleType.CAR, ObstacleType.TRUCK, ObstacleType.BUS, ObstacleType.SPECIAL_VEHICLE)
}
REGIONS = {
    RegionType.NORMAL_PARKING.value: ("停车区", "#a2e1cc", "#168165"),
    RegionType.RESTRICTED_PARKING.value: ("禁停区", "#ffd2c9", "#ca5142"),
    RegionType.FUNCTION_ZONE.value: ("功能区", "#e3d7fd", "#8763c1"),
}
WIDTH, HEIGHT = 1080, 670


def valid_xy(obj):
    return all(
        isinstance(obj.get(k), (int, float)) and math.isfinite(obj[k]) for k in ("pos_x", "pos_y")
    )


def extent(obj):
    # 包围圆仅用于确定显示范围，不推断可行驶面积。
    return 0.5 * math.hypot(obj.get("length") or 0, obj.get("width") or 0)


def visible_objects(sample):
    for obj in sample["obstacles"]:
        if obj["type"] in CAR_TYPES and obj["id"] == sample["main_vehicle"]["id"]:
            continue
        yield obj


def ego_box(sample):
    car = sample["main_vehicle"]
    return dict(sample["pose_gnss"], length=car["length"], width=car["width"])


class SiteMap:
    def __init__(self, ext, samples):
        self.ext = ext
        objects = ext["buildings"] + ext["regions"]
        for sample in samples:
            objects.extend(visible_objects(sample))
            objects.append(ego_box(sample))
        points = [
            (obj["pos_x"], obj["pos_y"], extent(obj)) for obj in objects if valid_xy(obj)
        ] or [(0, 0, 1)]
        xmin = min(x - r for x, y, r in points)
        xmax = max(x + r for x, y, r in points)
        ymin = min(y - r for x, y, r in points)
        ymax = max(y + r for x, y, r in points)
        self.cx, self.cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        self.scale = min(
            (WIDTH - 130) / max(30, xmax - xmin), (HEIGHT - 120) / max(18, ymax - ymin)
        )

    def xy(self, x, y):
        return WIDTH / 2 + self.scale * (x - self.cx), HEIGHT / 2 - self.scale * (y - self.cy)

    def grid(self):
        s = self.scale
        unit = 10 ** math.floor(math.log10(100 / s))
        step = min(k * unit for k in (1, 2, 5, 10) if k * unit * s >= 80)
        pieces = ['<rect x="-100%" y="-100%" width="300%" height="300%" fill="#f5f8fa"/>']
        for axis, center, size in (("x", self.cx, WIDTH), ("y", self.cy, HEIGHT)):
            half = size / (2 * s)
            for k in range(
                math.ceil((center - half) / step), math.floor((center + half) / step) + 1
            ):
                v = k * step
                x, y = self.xy(v, v)
                if axis == "x":
                    line, tx, ty = f"M{x:.2f} 0V{HEIGHT}", x + 4, HEIGHT - 10
                else:
                    line, tx, ty = f"M0 {y:.2f}H{WIDTH}", 6, y - 5
                pieces.append(f'<path d="{line}" stroke="#dae3ea"/>')
                if axis == "y" and (ty < 45 or ty > HEIGHT - 26):
                    continue
                if axis == "x" and (tx < 12 or tx + len(f"{v:g}") * 9 > WIDTH):
                    continue
                pieces.append(
                    f'<text x="{tx:.2f}" y="{ty:.2f}" fill="#657f93" font-size="15">{v:g}</text>'
                )
        pieces.append(
            f'<text x="17" y="27" fill="#486377" font-size="17">↑ Y　→ X　网格 {step:g} m</text>'
        )
        return "".join(pieces)

    def box(self, obj, label, fill, stroke, *, car=False):
        if not valid_xy(obj):
            return ""
        x, y = self.xy(obj["pos_x"], obj["pos_y"])
        length, width = obj.get("length") or 0, obj.get("width") or 0
        angle = obj.get("ori_z") or 0
        # 平台 ori_z 为顺时针角。SVG 的 y 向下，因此直接用正角旋转。
        w, h = length * self.scale, width * self.scale
        title = escape(
            f"{label}  ({obj['pos_x']:.2f}, {obj['pos_y']:.2f}) m  "
            f"{length:g} × {width:g} m  角度 {angle:g}°"
        )
        shape = (
            f'<rect x="{-w / 2:.2f}" y="{-h / 2:.2f}" width="{w:.2f}" height="{h:.2f}" '
            'rx="1" fill-opacity=".78"/>'
            if min(w, h) > 0
            else '<circle r="3"/>'
        )
        if car:
            tip = max(w / 2 + 13, 22)
            shape += (
                f'<path d="M0 0 H{tip} m-9 -6 9 6 -9 6" fill="none" stroke-width="4"/>'
                '<circle r="5" fill="white" stroke-width="3"/>'
            )
        return (
            f'<g transform="translate({x:.2f},{y:.2f}) rotate({angle})" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.6"><title>{title}</title>{shape}</g>'
        )

    def background(self):
        parts = [self.grid()]
        labels = []
        for area in self.ext["regions"]:
            kind, fill, stroke = REGIONS.get(area["type"], ("其他区域", "#ddd", "#888"))
            parts.append(self.box(area, kind + " " + str(area["id"]), fill, stroke))
            if valid_xy(area) and extent(area) * self.scale > 40:
                a = math.radians(area.get("ori_z") or 0)
                half_y = (
                    self.scale
                    * (
                        abs((area["length"] or 0) * math.sin(a))
                        + abs((area["width"] or 0) * math.cos(a))
                    )
                    / 2
                )
                labels.append((area, str(area["id"]), -half_y - 13))
        for building in self.ext["buildings"]:
            name = building["name"] or str(building["id"])
            parts.append(self.box(building, name, "#abc6e8", "#476ea0"))
            if valid_xy(building):
                labels.insert(0, (building, name, 0))
        used = []
        for obj, name, offset in labels:
            x, y = self.xy(obj["pos_x"], obj["pos_y"])
            y += offset
            width = 8 + sum(10 if c.isascii() else 18 for c in name)
            for dy in (0, -23, 23):
                if not (12 < y + dy < HEIGHT - 20) or any(
                    abs(x - a) < (width + w) / 2 and abs(y + dy - b) < 22 for a, b, w in used
                ):
                    continue
                used.append((x, y + dy, width))
                parts.append(
                    f'<text x="{x:.2f}" y="{y + dy + 5:.2f}" text-anchor="middle" '
                    'font-size="18" fill="#193656" stroke="#f9fbff" stroke-width="4" '
                    f'paint-order="stroke" pointer-events="none">{escape(name)}</text>'
                )
                break
        return "".join(parts)

    def moving(self, sample):
        parts = []
        objects = list(visible_objects(sample))
        show_slot = sum(o["type"] == SLOT for o in objects) == 1
        for obj in sorted(objects, key=lambda o: o["type"] != SLOT):
            kind = ObstacleType(obj["type"]).name
            fill, stroke = ("#fcfdfd", "#05836d") if obj["type"] == SLOT else ("#526479", "#364857")
            parts.append(self.box(obj, f"{kind} #{obj['id']}", fill, stroke))
            if show_slot and obj["type"] == SLOT and valid_xy(obj):
                x, y = self.xy(obj["pos_x"], obj["pos_y"])
                parts.append(
                    f'<text x="{x:.2f}" y="{y + extent(obj) * self.scale + 20:.2f}" '
                    'font-size="16" fill="#006654" text-anchor="middle" stroke="white" '
                    'stroke-width="4" paint-order="stroke" pointer-events="none">车位</text>'
                )
        ego = ego_box(sample)
        parts.append(self.box(ego, "主车", "#ff9830", "#d25000", car=True))
        if valid_xy(ego):
            x, y = self.xy(ego["pos_x"], ego["pos_y"])
            parts.append(
                f'<text x="{x + 11:.2f}" y="{y - 14:.2f}" font-size="17" fill="#a93300" '
                'stroke="white" stroke-width="5" paint-order="stroke">主车</text>'
            )
        return "".join(parts)

    def svg(self, sample):
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
            'font-family="Microsoft YaHei, sans-serif" role="img" aria-label="园区俯视图">'
            + self.background()
            + '<g id="live">'
            + self.moving(sample)
            + "</g></svg>"
        )
