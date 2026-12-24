"""将任务下发的区域、建筑和采样位姿绘制成独立 SVG。单位为米和度。"""
import math
from html import escape


# 类型名、底色、边框与文字色。优先绘制建筑，功能区最后绘制。
BUILDING = ("建筑", "#e3e9ed", "#586d7b")
KINDS = {
    0: ("停车区", "#cbefe5", "#19735f"),
    1: ("禁停区", "#ffe2d9", "#af412a"),
    2: ("功能区", "#e8deff", "#6541b4"),
}
OTHER = ("其他区域", "#f3f2eb", "#766854")
EGO = "#005969"


def _valid(obj: dict | None, *fields: str) -> bool:
    # SDK 的无效浮点数可能已被转成 null。异常数量级也不能进入缩放和网格计算。
    return isinstance(obj, dict) and all(
        type(obj.get(key)) in (int, float) and abs(obj[key]) < 1e12 for key in fields
    )


def _safe(value):
    return escape("".join(c for c in str(value) if c.isprintable()))


def valid_rectangle(obj: dict | None) -> bool:
    return (isinstance(obj, dict) and _valid(obj, "pos_x", "pos_y", "ori_z", "length", "width")
            and obj["length"] > 0 and obj["width"] > 0)


def _grid(cx: float, cy: float, scale: float):
    # 网格对齐世界坐标原点，间距取 1、2、5 的十进制倍数。
    unit = 10 ** math.floor(math.log10(80 / scale))
    step = next(n * unit for n in (1, 2, 5, 10) if n * unit * scale >= 80)
    yield f'<text x="24" y="33" font-size="18">↑ Y　→ X　每格 {step:g} m</text>'
    for axis, center, span in (("x", cx, 410), ("y", cy, 234)):
        start = math.ceil((center - span / scale) / step)
        end = math.floor((center + span / scale) / step)
        for i in range(start, end + 1):
            d = (i * step - center) * scale
            if axis == "x":
                path, x, y = f"M{500+d:.2f} 58V554", 500.0 + d, 578.0
            else:
                path, x, y = f"M72 {306-d:.2f}H928", 37.0, 311.0 - d
            yield (f'<path d="{path}" stroke="#dce6e9"/>'
                   f'<text x="{float(x):.2f}" y="{float(y):.2f}" text-anchor="middle" '
                   f'fill="#58717b" font-size="15">{i*step:g}</text>')


def _geometry(extension: dict, pose: dict):
    shapes = []
    bounds: list[tuple[float, float]] = []
    skipped = 0
    for key in ("buildings", "regions"):
        items = extension.get(key) if isinstance(extension, dict) else None
        for obj in items if isinstance(items, list) else ():
            if not valid_rectangle(obj):
                skipped += 1
                continue
            kind = obj.get("type")
            style = KINDS.get(kind, OTHER) if type(kind) is int else OTHER
            if key == "buildings":
                style = BUILDING
            shapes.append((obj, style))
            # 正交投影后的半长、半宽，同时容纳所有旋转矩形。
            a = math.radians(obj["ori_z"])
            c, s = abs(math.cos(a)), abs(math.sin(a))
            dx = (c * obj["length"] + s * obj["width"]) / 2
            dy = (s * obj["length"] + c * obj["width"]) / 2
            for sign in (-1, 1):
                bounds.append((obj["pos_x"] + sign * dx, obj["pos_y"] + sign * dy))
    if _valid(pose, "pos_x", "pos_y"):
        bounds.append((pose["pos_x"], pose["pos_y"]))
    if not bounds:
        bounds.append((0, 0))
    xs = [point[0] for point in bounds]
    ys = [point[1] for point in bounds]
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    scale = min(790 / max(20, max(xs) - min(xs)), 430 / max(12, max(ys) - min(ys)))
    return shapes, skipped, cx, cy, scale


def render_map(extension: dict, pose: dict | None) -> str:
    """使用 model_dump(mode="json") 的字段。无效矩形跳过，缺失航向只画位置。"""
    pose = pose or {}
    shapes, skipped, cx, cy, scale = _geometry(extension, pose)
    located = _valid(pose, "pos_x", "pos_y")
    oriented = located and _valid(pose, "ori_z")

    def xy(point: dict) -> tuple[float, float]:
        return 500 + (point["pos_x"] - cx) * scale, 306 - (point["pos_y"] - cy) * scale

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 620" role="img" '
        'font-family="Microsoft YaHei, sans-serif" fill="#193b47" aria-label="功能区俯视图">',
        '<rect width="960" height="620" fill="#f7fafb"/>',
        '<rect x="72" y="58" width="856" height="496" fill="white" stroke="#cad8dd"/>',
        *_grid(cx, cy, scale),
    ]
    for i, (name, fill, line) in enumerate([BUILDING, *KINDS.values(), ("主车", EGO, EGO)]):
        parts.append(f'<g transform="translate({375+i*115} 19)"><rect width="16" height="16" '
                     f'rx="3" fill="{fill}" stroke="{line}" stroke-width="2"/>'
                     f'<text x="25" y="15" font-size="18">{name}</text></g>')

    # SDK 航向从 +X 顺时针为正。SVG 的 Y 轴向下，直接使用平台角度。
    labels: list[tuple[float, float, str, str]] = []
    for obj, (name, fill, line) in sorted(shapes, key=lambda item: item[1] == KINDS[2]):
        x, y = xy(obj)
        w, h = float(obj["length"]) * scale, float(obj["width"]) * scale
        identifier = str(obj["id"]) if obj.get("id") is not None else ""
        label = identifier if identifier.startswith(name) else f"{name} {identifier}".strip()
        if name == "建筑" and obj.get("name"):
            label = str(obj["name"])
        title = (f'{_safe(label)}　({obj["pos_x"]:.2f}, {obj["pos_y"]:.2f}) m　'
                 f'{obj["length"]:g} × {obj["width"]:g} m　{obj["ori_z"]:g}°')
        parts.append(f'<g transform="translate({x:.2f} {y:.2f}) rotate({obj["ori_z"]:g})">'
                     f'<title>{title}</title><rect x="{-w/2:.2f}" y="{-h/2:.2f}" '
                     f'width="{w:.2f}" height="{h:.2f}" fill="{fill}" fill-opacity=".87" '
                     f'stroke="{line}" stroke-width="2"/></g>')
        labels.append((x, y, label, line))
    occupied = []
    if located:
        x, y = xy(pose)
        occupied.append((x, y, 50))
        parts.append(f'<g transform="translate({x:.2f} {y:.2f})" fill="{EGO}" '
                     'stroke="white" stroke-width="2"><title>主车</title>')
        if oriented:
            parts.append(f'<path transform="rotate({pose["ori_z"]:g})" d="M23 0L-10 -12L-5 0L-10 12Z"/>')
        parts.append('<circle r="5"/></g>')
    # 把功能区标签放在最优先位置，拥挤时保留图形的完整悬停文字。
    for x, y, label, line in reversed(labels):
        size = 18 if len(label) <= 15 else 15
        width = size * sum(0.62 if c.isascii() else 1 for c in label)
        x = min(max(x, 80 + width / 2), 920 - width / 2)
        for ty in (y, y - 30, y + 30):
            if width > 840 or not 71 < ty < 541:
                continue
            if any(abs(x - a) < (width + w) / 2 + 5 and abs(ty - b) < 27 for a, b, w in occupied):
                continue
            occupied.append((x, ty, width))
            parts.append(f'<text x="{x:.2f}" y="{ty+6:.2f}" font-size="{size}" text-anchor="middle" '
                         f'fill="{line}" stroke="white" stroke-width="4" paint-order="stroke" '
                         f'pointer-events="none">{_safe(label)}</text>')
            break
    notes = []
    if not any(style == KINDS[2] for _, style in shapes):
        notes.append("暂无可绘制的功能区边界")
    if skipped:
        notes.append(f"已跳过 {skipped} 个无效矩形")
    if not oriented:
        notes.append("主车朝向缺失" if located else "主车定位缺失")
    if notes:
        parts.append(f'<text x="72" y="606" font-size="16" fill="#91520d">{"　".join(notes)}</text>')
    parts.append("</svg>")
    return "".join(parts)
