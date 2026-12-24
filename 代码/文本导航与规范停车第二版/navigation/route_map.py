"""按真实米制比例绘制离线校核图。输出为原始数据旁的独立 PNG。"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INK, MUTED = "#112f45", "#506d81"
PALETTE = ("#006F83", "#A14421")
W, H, AA = 1680, 1050, 2


@lru_cache
def _font(size, bold):
    folder = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    names = [
        folder / ("msyhbd.ttc" if bold else "msyh.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
        folder / "simsun.ttc",
    ]
    for path in names:
        if path.is_file():
            return ImageFont.truetype(str(path), size * AA)
    return ImageFont.load_default(size=size * AA)


def draw_map(campus, reports, path):
    canvas = Image.new("RGB", (W * AA, H * AA), "white")
    draw = ImageDraw.Draw(canvas)

    def pt(x, y):
        return (round(x * AA), round(y * AA))

    def text(x, y, t, size=20, color=INK, bold=False, anchor="lm"):
        draw.text(pt(x, y), t, font=_font(size, bold), fill=color, anchor=anchor)

    def line(points, color, width=2):
        draw.line([pt(*v) for v in points], fill=color, width=width * AA, joint="curve")

    def rectangle(x1, y1, x2, y2, fill, stroke=None, r=0, width=1):
        draw.rounded_rectangle(
            (*pt(x1, y1), *pt(x2, y2)), radius=r * AA, fill=fill, outline=stroke, width=width * AA
        )

    def circle(x, y, r, color, outline=None, width=2):
        draw.ellipse(
            (*pt(x - r, y - r), *pt(x + r, y + r)), fill=color, outline=outline, width=width * AA
        )

    def dashed(pts, color):
        prev = pts[0]
        length = 0.0
        for point in pts[1:]:
            length += math.dist(prev, point)
            if length % 22 < 14:
                line([prev, point], color, 5)
            prev = point

    def arrow(x, y, angle, color):
        c, s = math.cos(angle), math.sin(angle)
        draw.polygon(
            [
                pt(x + 10 * c, y + 10 * s),
                pt(x - 10 * c + 8 * s, y - 10 * s - 8 * c),
                pt(x - 10 * c - 8 * s, y - 10 * s + 8 * c),
            ],
            fill=color,
        )

    # 视口按楼体与车辆自适应，纵横使用同一比例。
    x0, y0, x1, y1 = campus.blocked.bounds
    x0, y0, x1, y1 = min(-5, x0), min(-8, y0), max(5, x1), max(8, y1)
    scale = min((W - 178) / (x1 - x0), 589 / (y1 - y0))

    def xy(x, y):
        return ((W + 24) / 2 + (x - (x0 + x1) / 2) * scale, 478 - (y - (y0 + y1) / 2) * scale)

    def world(p):
        return xy(*campus.frame.local(*p))

    def poly(shape, fill, stroke, width=1):
        pts = [pt(*xy(x, y)) for x, y in shape.exterior.coords]
        draw.polygon(pts, fill=fill, outline=stroke, width=width * AA)

    comparison = len(reports) > 1
    reports = sorted(reports, key=lambda r: r["routes"][0]["door_local"][0])
    items = (
        [(r, r["routes"][0]) for r in reports]
        if comparison
        else [(reports[0], route) for route in reports[0]["routes"]]
    )
    title = "园区候选路线对照" if comparison else reports[0]["location"] + "  /  候选路线"
    text(48, 54, title, 36, INK, True)
    text(
        50,
        111,
        "两轮静止采样   /   按面向楼体左一右二试算"
        if comparison
        else "同一目标   /   比较两种单元编号顺序",
        21,
        MUTED,
    )
    rectangle(W - 430, 33, W - 44, 82, "#fff4da", None, 12)
    text(W - 237, 57, "未验证单元顺序与沿途净空", 21, "#895713", True, "mm")
    text(W - 48, 111, "虚线为推算路线     方框仅示意 8 m × 8 m 范围", 19, MUTED, False, "rm")

    rectangle(40, 149, W - 40, 835, "#f5f8fb", "#d7e1e9", 15)
    poly(campus.hypothesis, "#ffffff", "#dce8ee")
    aligned = abs(campus.frame.angle) < 1e-4
    ox, oy = (campus.frame.x, campus.frame.y) if aligned else (0, 0)
    for xx in range(math.ceil((x0 + ox) / 20) * 20, math.ceil(x1 + ox), 20):
        u = xy(xx - ox, 0)[0]
        line([(u, 164), (u, 790)], "#e6edf3", 1)
        text(u, 808, str(xx), 16, MUTED, False, "mm")
    for yy in range(math.ceil((y0 + oy) / 10) * 10, math.ceil(y1 + oy), 10):
        v = xy(0, yy - oy)[1]
        line([(92, v), (W - 55, v)], "#e6edf3", 1)
        text(70, v, str(yy), 16, MUTED, False, "mm")
    text(69, 806, "m", 17, MUTED, False, "mm")
    colors = {report["building_id"]: PALETTE[i] for i, report in enumerate(reports)}
    for b in campus.blocks:
        color = colors.get(str(b.info["id"]))
        poly(
            b.shape,
            ("#d8f0f3" if color == PALETTE[0] else "#f9e7db") if color else "#e1eaf3",
            color or "#9db3c7",
            2,
        )
        x, y = xy(b.x, b.shape.centroid.y)
        text(x, y - 12, b.info["name"], 23, color or "#36516b", True, "mm")
        text(x, y + 22, f"{b.info['pos_x']:.2f},  {b.info['pos_y']:.2f}", 16, MUTED, False, "mm")
    for kind, o in campus.outer:
        poly(
            o,
            "#e1f5ed" if kind == "slot" else "#8f9da5",
            "#489276" if kind == "slot" else "#435566",
            2,
        )
    for m in reports[0]["marker_fit"]["markers"]:
        x, y = world(m["projection"])
        rectangle(x - 8, y - 4, x + 8, y + 5, "#f0b328", "#a36a02", 2)

    # 共同路段单独绘灰色，保持两条线路前后关系可读。
    for i, (r, a) in reversed(list(enumerate(items))):
        color = PALETTE[i]
        points = [world(p) for p in a["polyline"]]
        if not comparison and i == 1:
            # 备选线可能大部分与另一条完全重合。
            line(points, "#efc2a8", 8)
        dashed(points, color)
        j = round(len(points) * (0.59 if comparison or i == 0 else 0.78))
        angle = math.atan2(points[j][1] - points[j - 1][1], points[j][0] - points[j - 1][0])
        arrow(*points[j], angle, color)
    x, y = xy(0, 0)
    straight = min(
        (abs(campus.frame.local(*r["first_turn_xy"])[1]) for _, r in items if r["first_turn_xy"]),
        default=0,
    )
    if straight > 1:
        dashed([xy(0, straight * k / 120) for k in range(121)], "#426382")
        arrow(*xy(0, straight / 2), -math.pi / 2, "#426382")
    checks = [r["ground_hint"]["check_at_m"] for r in reports if r.get("ground_hint")]
    if checks and 0 < min(checks) < straight:
        px, py = xy(0, min(checks))
        circle(px, py, 7, "#ffce67", "#815821", 2)
        text(px - 20, py, "地面复核", 17, MUTED, False, "rm")
    for i, (r, a) in enumerate(items):
        color = PALETTE[i]
        u, v = world(a["endpoint"])
        radius = scale * r["target_size_m"] / 2
        rectangle(u - radius, v - radius, u + radius, v + radius, None, color, 2, 2)
        circle(u, v, 8, color, "white", 2)
        dx, dy = world(a["door"])
        rectangle(dx - 8, dy - 4, dx + 8, dy + 4, color)
        if a["sign_review"] and (comparison or i == 0):
            cx, cy = world(a["sign_review"]["xy"])
            circle(cx, cy, 7, "#ffce67", "#815821", 2)
            text(cx, max(cy + 29, v + radius + 14), "复核门牌", 16, MUTED, False, "mm")
        if comparison:
            other = next((b for b in r["routes"] if b != a), None)
            if other:
                circle(*world(other["endpoint"]), 8, "white", color, 3)
    rectangle(x - 8, y - 17, x + 8, y + 17, "#233f5d", "white", 4, 2)
    arrow(x, y - 23, -math.pi / 2, "#233f5d")
    text(x + 26, y - 7, f"主车   ({campus.frame.x:.2f}, {campus.frame.y:.2f})", 19, INK, True)
    text(105, 670, "坐标系   ↑ Y   → X" if aligned else "局部坐标系   ↑ Y   → X", 19, MUTED)
    line([(106, 718), (106 + 20 * scale, 718)], INK, 4)
    for u in [106, 106 + 20 * scale]:
        line([(u, 710), (u, 726)], INK, 3)
    text(122 + 20 * scale, 716, "20 m", 18)
    rectangle(W - 498, 666, W - 482, 676, "#f0b328", "#a36a02", 2)
    text(W - 468, 671, "前排小黄牌投影", 18, MUTED)
    rectangle(W - 270, 661, W - 259, 681, "#e1f5ed", "#489276", 1, 2)
    text(W - 245, 671, "车位框", 18, MUTED)
    circle(W - 490, 714, 7, "white", PALETTE[0], 3)
    text(W - 468, 714, "编号反向时的停车点" if comparison else "两个终点均需复核", 18, MUTED)
    if not comparison:
        circle(W - 490, 714, 8, PALETTE[0], "white", 2)
    text(W - 497, 754, "楼内数字为平台下发的楼体坐标", 17, MUTED)
    for i, (report, a) in enumerate(items):
        left = 40 + 815 * i
        color = PALETTE[i]
        rectangle(left, 861, left + 785, 1012, "#f4fafb" if i == 0 else "#fdf6f1", None, 13)
        name = (
            report["location"]
            if comparison
            else ("左一右二" if a["order"] == "left_first" else "左二右一")
        )
        text(left + 24, 900, name, 24, color, True)
        text(left + 758, 900, f"{a['length_m']:.2f} m", 28, color, True, "rm")
        dx, dy = a["door"]
        sx, sy = a["endpoint"]
        text(
            left + 24,
            944,
            f"推算门口   ({dx:.2f}, {dy:.2f})        停车候选   ({sx:.2f}, {sy:.2f})",
            20,
            INK,
        )
        text(
            left + 24,
            980,
            f"已知物体净空下界 {a['known_clearance_lower_bound_m']:.2f} m     ·     仅供离线复核",
            18,
            MUTED,
        )
    canvas.resize((W, H), Image.Resampling.LANCZOS).save(path)
