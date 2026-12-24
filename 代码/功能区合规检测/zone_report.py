"""生成可离线查看的巡检地图和逐车证据。只从当轮 frames 目录截取原图。"""
from __future__ import annotations

import base64
import hashlib
import math
import os
import re
from html import escape
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np

from zone_map import valid_rectangle


def _text(value, default="待核"):
    return escape(str(value)) if value is not None and value != "" else default


def _valid_xy(p):
    return (isinstance(p, (tuple, list)) and len(p) == 2
            and all(isinstance(n, (int, float)) and math.isfinite(n) for n in p))


def _tone(car):
    return "ok" if car["status"] == "confirmed" else "review"


def _number_label(car):
    return "无需上报" if car.get("number_source") == "not_required" else _text(car.get("sticker_id"))


def _map(result):
    """按世界坐标等比例投影，包含区域边界之外的接入段和实际停车点。"""
    regions = [r for r in result["regions"] if r.get("type") == 2 and valid_rectangle(r)]
    plan, actual = ([p for p in result[key] if _valid_xy(p)] for key in ("route", "trajectory"))
    cars = [(i, car) for i, car in enumerate(result["vehicles"]) if _valid_xy(car.get("xy"))]
    retakes = [r for r in result.get("retakes", []) if _valid_xy(r.get("xy"))]
    bounds = plan + actual + [c["xy"] for _, c in cars] + [r["xy"] for r in retakes]
    for r in regions:
        yaw = math.radians(r["ori_z"])
        a, b = abs(math.cos(yaw)), abs(math.sin(yaw))
        dx = (r["length"]*a + r["width"]*b)/2
        dy = (r["length"]*b + r["width"]*a)/2
        bounds.extend((r["pos_x"] + k*dx, r["pos_y"] + k*dy) for k in (-1, 1))
    if not bounds:
        return "<p>暂无有效地图坐标。</p>"
    xs, ys = zip(*bounds)
    cx, cy = (max(xs)+min(xs))/2, (max(ys)+min(ys))/2
    scale = min(460/max(10, max(xs)-min(xs)), 360/max(10, max(ys)-min(ys)))

    def project(x: float, y: float) -> tuple[float, float]:
        return 270+(x-cx)*scale, 210-(y-cy)*scale

    parts = ['<svg viewBox="0 0 540 420" xmlns="http://www.w3.org/2000/svg" aria-label="巡检路线及车辆位置">',
             '<rect width="540" height="420" rx="10" fill="#f5f8fa"/>']
    # 整米网格间隔取 1、2、5 的十进制倍数。
    unit = 10**math.floor(math.log10(54/scale))
    step = next(n*unit for n in (1, 2, 5, 10) if n*unit*scale >= 54)
    for center, half, axis in ((cx, 260, 0), (cy, 200, 1)):
        start, end = math.ceil((center-half/scale)/step), math.floor((center+half/scale)/step)
        for i in range(start, end+1):
            x, y = project(i*step, i*step)
            d = f"M{x:.2f} 0V420" if axis == 0 else f"M0 {y:.2f}H540"
            parts.append(f'<path stroke="#dfe7ea" d="{d}"/>')
    for r in regions:
        x, y = project(r["pos_x"], r["pos_y"])
        w, h = float(r["length"]*scale), float(r["width"]*scale)
        parts.append(f'<g transform="translate({x:.2f} {y:.2f}) rotate({r["ori_z"]:g})">'
                     f'<rect x="{-w/2:.2f}" y="{-h/2:.2f}" width="{w:.2f}" height="{h:.2f}" '
                     f'fill="#b2a5e8" fill-opacity=".18" stroke="#7665ad" stroke-width="1.5"/>'
                     f'<title>功能区 {_text(r["id"])}　{r["length"]:g} × {r["width"]:g} m</title></g>')
    for points, style in [(plan, 'stroke="#6483bb" stroke-width="7" stroke-dasharray="9 6"'),
                          (actual, 'stroke="#006f69" stroke-width="3"')]:
        if len(points) > 1:
            coords = " ".join("%.2f,%.2f" % project(*p) for p in points)
            parts.append(f'<polyline fill="none" stroke-linejoin="round" {style} points="{coords}"/>')
    for obj in result.get("fixed", []):
        if _valid_xy(obj.get("xy")):
            x, y = project(*obj["xy"])
            parts.append(f'<rect x="{x-5:.2f}" y="{y-5:.2f}" width="10" height="10" fill="#df6712">'
                         f'<title>{_text(obj["kind"])}　{_text(obj["id"])}</title></rect>')
    for event in result.get("traffic", []):
        if event["action"] == "让行" and _valid_xy(event.get("xy")):
            x, y = project(*event["xy"])
            parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="8" fill="#763f9b" stroke="white">'
                         f'<title>开始让行　{event["time_s"]:.2f} s</title></circle>')
    if actual:
        markers = [(actual[0], "起"), (actual[-1], "止")]
        if math.dist(actual[0], actual[-1])*scale < 28:
            markers = [(actual[-1], "起止")]
        for point, label in markers:
            x, y = project(*point)
            parts.append(f'<g transform="translate({x:.2f} {y:.2f})"><rect x="-15" y="-11" '
                         f'width="30" height="22" rx="4" fill="#153745"/><text y="4">{label}</text></g>')
    for r in retakes:
        x, y = project(*r["xy"])
        parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="17" fill="none" stroke="#ad570d" '
                     f'stroke-dasharray="3 3" stroke-width="2"><title>补拍目标　{r["time_s"]:.2f} s</title></circle>')
    for i, car in cars:
        x, y = project(*car["xy"])
        parts.append(f'<a href="#car-{i}" class="{_tone(car)}"><title>跟踪 {_text(car["track_id"])}'
                     f'　编号 {_number_label(car)}</title><g transform="translate({x:.2f} {y:.2f})">'
                     f'<circle r="13" stroke="white" stroke-width="2" fill="currentColor"/>'
                     f'<text y="4">{_text(car["track_id"])}</text></g></a>')
    parts.append(f'</svg><small>↑ Y　→ X　每格 {step:g} m　·　点击圆点核对对应车辆</small>')
    if retakes:
        parts.append(f'<p class="review">虚线圆标记补拍目标，共触发 {len(retakes)} 次补拍。</p>')
    return "".join(parts)


def _href(path: Path, output: Path):
    try:
        return quote(Path(os.path.relpath(path, output)).as_posix(), safe="/")
    except ValueError:  # 离线导出目录与采集目录在不同盘符
        return path.as_uri()


def _thumbnail(frame: np.ndarray, box, label: str):
    if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(type(v) is int for v in box):
        return ""
    x, y, w, h = map(int, box)
    if min(w, h) <= 0 or min(x, y) < 0 or x+w > frame.shape[1] or y+h > frame.shape[0]:
        return ""
    pad = max(3, round(h*.18))
    crop = frame[max(y-pad, 0):y+h+pad, max(x-pad, 0):x+w+pad]
    ok, png = cv2.imencode(".png", crop)
    if not ok:
        return ""
    data = base64.b64encode(png).decode("ascii")
    return f'<img src="data:image/png;base64,{data}" alt="{label}">'


def _preview(obs, survey, output):
    name = obs.get("file")
    if not isinstance(name, str) or not re.fullmatch(r"frames/[0-9]{5,}_[0-9]{2,}\.png", name):
        return ""
    try:
        path = (survey/name).resolve(strict=True)
        if path != survey/name:
            return ""
        content = path.read_bytes()
        if obs.get("sha256") and hashlib.sha256(content).hexdigest() != obs["sha256"]:
            return ""
        frame = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    except (OSError, RuntimeError, cv2.error):
        return ""
    if frame is None:
        return ""
    body = _thumbnail(frame, obs.get("box"), "车辆局部原图")
    if not body:
        return ""
    number = _thumbnail(frame, obs.get("number_box"), "编号局部原图")
    raw = _text(obs.get("raw_text"), "未读出")
    confidence = f' · {obs["score"]:.1%}' if obs.get("score") else ""
    if obs.get("char_min") is not None:
        confidence += f'<br>字母数字最低分 {obs["char_min"]:.1%}'
    label = "整号" if obs.get("sticker_id") else "未采信" if obs.get("raw_text") else "OCR"
    if obs.get("cross_view"):
        label = "跨相机复核"
    note = " · 远景归并" if obs.get("distant_match") else " · 仅核号" if obs.get("number_only") else ""
    return (f'<figure><a href="{_href(path, output)}" target="_blank" rel="noopener" title="打开原图">'
            f'{body}{number}</a>'
            f'<figcaption>{obs["time_s"]:.2f} s · 相机 {_text(obs["camera_id"])}{note}<br>'
            f'{label}　{raw}{confidence}</figcaption></figure>')


def _number_note(car):
    source = car.get("number_source")
    duplicate = (" · 多条轨迹读到相同编号，每条命中规则仅上报一次"
                 if car.get("duplicate_id") and car.get("sticker_id") else "")
    if source == "not_required":
        return " · 各项规则均合规，未确定的车号留空"
    if source == "remaining":
        return " · 由另五辆已确认车号排除得出"
    if source == "cross_view":
        return " · 另有不同机位同号复核，复核图不计入独立整号票数" + duplicate
    if source == "clear_read":
        return " · 单张高置信度整号，已核对车身位置" + duplicate
    if source == "confidence":
        scores = "、".join(f"{_text(k)} {s:.2%}" for k, s in car["number_scores"].items())
        return f" · 选取置信度最高的有效编号（{scores}）" + duplicate
    if source == "unread":
        return " · 未确认编号，仅保留记录"
    if source == "unique":
        counts = "、".join(f"{_text(k)} × {_text(n)}" for k, n in car["number_counts"].items())
        return f" · 按全场唯一编号核对（{counts}）"
    return duplicate


def _evidence(car, survey, output):
    # 优先列出整号和竞争读数，再用其他机位与帧补充。最多嵌入三张原图局部。
    def priority(obs):
        return bool(obs.get("sticker_id")), bool(obs.get("cross_view")), obs.get("score") or 0.

    picks, files, labels, cams = [], set(), set(), set()
    observations = car["observations"]
    if car.get("cross_view_file"):
        observations = [dict(r, cross_view=r.get("file") == car["cross_view_file"]) for r in observations]
    if car.get("number_source"):
        # 先展示分配给本车的读数。被排除的冲突读数保留在 JSON，不作为整号示例。
        observations = [r for r in observations if r.get("sticker_id") in (None, car["sticker_id"])]
    ordered = sorted(observations, key=priority, reverse=True)
    # 同一相机也可能是两次独立读数。优先展示第二次核号的原图。
    accepted = [r for r in ordered if r.get("sticker_id")]
    for key, seen, rows in (("sticker_id", labels, accepted), ("file", files, accepted),
                            ("camera_id", cams, ordered), ("file", files, ordered)):
        for obs in rows:
            if obs.get(key) is None or obs.get(key) in seen or obs.get("file") in files:
                continue
            image = _preview(obs, survey, output)
            files.add(obs.get("file"))
            if image:
                picks.append(image)
                labels.add(obs.get("sticker_id"))
                cams.add(obs.get("camera_id"))
                if len(picks) == 3:
                    return "".join(picks)
    return "".join(picks) or "<small>暂无可核验的局部原图。</small>"


def _card(i, car, survey, output):
    issues = "、".join(_text(s) for s in car["issues"] + car.get("tracking_warnings", []))
    pos = "(%.1f, %.1f) m" % tuple(car["xy"]) if _valid_xy(car.get("xy")) else "待核"
    confirmed = car["status"] == "confirmed"
    count = f'　·　{car["number_votes"]} 次独立整号读数' if car.get("number_votes") else ""
    return (f'<article id="car-{i}"><header><h3>跟踪 {_text(car["track_id"])}　'
            f'编号 {_number_label(car)}</h3>'
            f'<strong class="{_tone(car)}">{"已确认" if confirmed else "待核"}</strong></header>'
            f'<p>车型　{_text(car["vehicle_type"])}　·　车身颜色　{_text(car["color"])}　·　'
            f'标识颜色　{_text(car["sticker_color"], "未确认")}</p>'
            f'<small>功能区 {_text(car["region_id"])}　·　估算位置 {pos}　·　{len(car["observations"])} 次观测{count}{_number_note(car)}</small>'
            + (f'<p class="review">{issues}</p>' if issues else "")
            + f'<div class="evidence">{_evidence(car, survey, output)}</div></article>')


_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f1f5f6;color:#173945;font:15px/1.65 "Microsoft YaHei",system-ui,sans-serif}
main{max-width:1360px;margin:auto;padding:24px 3%;overflow-wrap:anywhere}
header,nav,.legend{display:flex;align-items:center;gap:12px;flex-wrap:wrap}header{justify-content:space-between}
h1,h2,h3,p,figure{margin:0}h1{font-size:24px}h2,h3{font-size:17px}p{margin:5px 0}
small,figcaption{font-size:13px;color:#506a75}a,.ok{color:#006c64}.review{color:#9a4e0a}
nav a{padding:5px 10px;text-decoration:none;background:white;border:1px solid #cbdadd;border-radius:7px}
nav a:hover{border-color:currentColor}
.grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.12fr);gap:18px;align-items:start;margin-top:18px}
aside,article{min-width:0;background:white;border:1px solid #d7e2e5;padding:18px;border-radius:13px}
aside{position:sticky;top:12px}article{scroll-margin-top:14px}article+article{margin-top:14px}
article:target{border-color:#00746d;box-shadow:0 0 0 2px #00746d22}
.legend{margin:8px 0;font-size:13px}.legend span:before{content:"";display:inline-block;width:22px;
vertical-align:middle;margin-right:6px;border-top:3px solid #006f69}
.legend span:first-child:before{border-top:3px dashed #6483bb}
.legend span:last-child:before{height:11px;width:14px;border:1px solid #7665ad;background:#eee9fa}
svg{display:block;width:100%;margin-bottom:6px}svg text{text-anchor:middle;fill:white;font:bold 12px sans-serif}
svg a:hover circle,svg a:focus circle{stroke:#112e3a;stroke-width:3}
.evidence{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:12px}
img{display:block;width:100%;height:105px;object-fit:contain;background:#132d38;border-radius:6px;cursor:zoom-in}
img+img{height:42px;margin-top:4px}
figcaption{margin-top:5px;font-variant-numeric:tabular-nums}
@media(max-width:900px){.grid{grid-template-columns:1fr}aside{position:static}h1{font-size:21px}}
@media(max-width:500px){.evidence{grid-template-columns:repeat(2,minmax(0,1fr))}article,aside{padding:13px}}
"""


def render_patrol(result: dict, survey: Path, output: Path) -> None:
    survey, output = Path(survey).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cars = result["vehicles"]
    confirmed = sum(c["status"] == "confirmed" for c in cars)
    run = survey.parent if survey.name == "survey" else survey
    links = [("巡检回放" if run != survey else "入口回放", survey/"index.html"), ("入口规则", run/"rules.html"),
             ("巡检数据", output/"patrol.json"), ("定位与轨迹", output/"tracks.html")]
    nav = "".join(f'<a href="{_href(path, output)}">{name}</a>' for name, path in links if path.is_file())
    done = "路线已走完并驻车" if result["completed"] else "巡检未完成"
    if run == survey:
        done = "入口试读"
    if result.get("preview"):
        done = f'巡检路线预览　{result["planned_m"]:.1f} m'
    detail = ""
    blocker = result.get("blocker")
    if blocker and _valid_xy(blocker.get("xy")):
        pos = "(%.1f, %.1f) m" % tuple(blocker["xy"])
        detail = (f'<p class="review">沿程 {blocker["progress_m"]:.1f} m 触发制动。'
                  f'{_text(blocker["source"])}估计目标在 {pos}。</p>')
    if result.get("moving_excluded"):
        detail += f'<p>已从停车候选中排除 {len(result["moving_excluded"])} 个与运动银车关联的图像框。</p>'
    if result.get("parking_excluded"):
        detail += f'<p>另有 {len(result["parking_excluded"])} 条短轨迹缺少持续停车证据，已保存在巡检记录中。</p>'
    for car in cars:
        if car.get("merged_tracks"):
            labels = "、".join(map(str, car["merged_tracks"]))
            detail += f'<p>同一停车位置已合并跟踪 {_text(labels)}。</p>'
    if result.get("fixed") or result.get("traffic"):
        detail += (f'<p>固定障碍 {len(result.get("fixed", []))} 处（橙色方块），'
                   f'局部改线 {len(result.get("detours", []))} 次。紫色圆点标记开始让行的位置。</p>')
        for event in result.get("traffic", []):
            extra = f'，等待 {event["wait_s"]:.2f} 秒' if "wait_s" in event else ""
            if "attempt" in event:
                extra += f'，已重试 {event["attempt"]} 次，{_text(event.get("reason", ""))}'
            detail += f'<div>{event["time_s"]:.2f} s　{_text(event["action"])}{extra}</div>'
    zones = "、".join(_text(r["id"]) for r in result["regions"] if r.get("type") == 2)
    note = ("本页为巡检证据，判定与发送状态请查看同目录 verdict.html。" if result.get("judging")
            else "仅记录观测结果，不判定违规，不提交答案。")
    page = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>功能区 · 巡检记录</title><style>{_STYLE}</style><main>',
            f'<header><h1>功能区合规检测 · 巡检记录</h1><nav>{nav}</nav></header>',
            f'<small>本轮 {_text(result["source"])}　·　{note}</small>',
            f'<div class="grid"><aside><h2>{done}</h2><p>{_text(result["reason"], "")}</p>', detail,
            *(f'<p class="review">{_text(w)}</p>' for w in result["warnings"]),
            '<div class="legend"><span>计划路线</span><span>实际轨迹</span>'
            f'<span>功能区 {zones or "待核"}</span></div>', _map(result),
            '</aside><section>', f'<p>跟踪 {len(cars)} 辆　<strong class="ok">已确认 {confirmed}</strong>'
            f'　<strong class="review">待核 {len(cars)-confirmed}</strong></p>',
            '<p><small>跟踪号用于定位车辆。点击局部图查看原始画面。</small></p>']
    page.extend(_card(i, car, survey, output) for i, car in enumerate(cars))
    if not cars:
        page.append("<article>尚未获得可跟踪车辆，不能据此认定区域内无车。</article>")
    page.append("</section></div></main></html>")
    (output/"patrol.html").write_text("".join(page), encoding="utf-8")
