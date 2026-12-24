"""第四阶段本地判定报告。仅读取巡检证据，展示已有结论与发送状态。"""
from __future__ import annotations

from pathlib import Path

from zone_report import _STYLE, _evidence, _href, _number_label, _number_note, _text, _valid_xy


_DELIVERY = {
    "offline": "未提交",
    "pending": "等待发送",
    "sent": "已发送",
    "skipped": "已跳过提交",
    "unknown": "发送结果未知",
}

_EXTRA_STYLE = """
.summary{border-left:5px solid #006c64;margin:18px 0}
.summary.pending{border-color:#9a4e0a}
.alert{color:#a2382f}ul{margin:6px 0;padding-left:22px}
table{width:100%;border-collapse:collapse;text-align:left;margin-top:12px}
th,td{padding:8px;border-top:1px solid #d7e2e5}th{background:#f1f5f6}
td a{display:inline-block;white-space:nowrap;padding:2px 6px}
.cars{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin-top:10px}
.cars article+article{margin-top:0}.cars h3{font-variant-numeric:tabular-nums}
@media(max-width:900px){.cars{grid-template-columns:1fr}}
@media(max-width:500px){th,td{padding:6px 3px}td a{padding:1px 3px}}
@media print{article{break-inside:avoid}.cars{display:block}.cars article+article{margin-top:12px}}
"""


def _groups(rules, cars, ready):
    # 同号待核时不把链接指向任意一辆车。
    anchors = {}
    for i, car in enumerate(cars):
        label = car.get("sticker_id")
        if label:
            anchors[label] = i if label not in anchors else None

    def link(label):
        i = anchors.get(label)
        return _text(label) if i is None else f'<a href="#car-{i}">{_text(label)}</a>'

    if not rules:
        return '<p class="review">没有可供判定的规则，需核对入口规则牌。</p>'
    rows = []
    for rule in rules:
        ids = " ".join(link(label) for label in rule["sticker_ids"])
        missing = any(rule["rule_code"] in c.get("violations", []) and not c.get("sticker_id") for c in cars)
        if missing:
            ids += "（另有缺号车辆）" if ids else "有违规车，编号未确认"
        if any(rule["rule_code"] in c.get("undetermined", []) for c in cars):
            ids += "（另有车辆待核）" if ids else "有车辆待核"
        ids = ids or ("无违规车辆" if ready else "待核")
        rows.append(f'<tr><th scope="row">{_text(rule.get("rule_code"))}</th>'
                    f'<td>{_text(rule.get("raw_text"))}</td><td>{ids}</td></tr>')
    heading = "违规车号" if ready else "初步匹配车号（待核）"
    return ('<table><thead><tr><th>规则号</th><th>牌面原文</th>'
            f'<th>{heading}</th></tr></thead><tbody>{"".join(rows)}</tbody></table>')


def _vehicle(i, car, ready, source, output, patrol):
    matched = "、".join(_text(code) for code in car["violations"])
    if not ready:
        tone, status = "review", "待核" + (f" · 初步匹配 {matched}" if matched else "")
    elif matched and not car.get("sticker_id"):
        tone, status = "review", f"违反 {matched} · 编号待核，未列入"
    elif matched:
        tone, status = "alert", f"违反 {matched}"
        if car.get("undetermined"):
            status += " · 另有规则待核"
    elif car.get("undetermined") or car.get("status") != "confirmed" or car.get("issues"):
        tone, status = "review", "待核"
    else:
        tone, status = "ok", "未违反本轮规则"
    index = car.get("index")
    details = ""
    if type(index) is int and index >= 0 and patrol.is_file():
        details = f' · <a href="{_href(patrol, output)}#car-{index}">巡检详情</a>'
    xy = car.get("xy")
    pos = "(%.1f, %.1f) m" % tuple(xy) if _valid_xy(xy) else "待核"
    votes = car.get("number_votes")
    count = f' · {_text(votes)} 次独立整号读数' if votes is not None else ""
    issues = "".join(f'<p class="review">{_text(s)}</p>' for s in car.get("issues", []))
    issues += "".join(f'<p>跟踪提示　{_text(s)}</p>' for s in car.get("tracking_warnings", []))
    evidence = _evidence(dict(car, observations=car.get("observations", [])), source/"survey", output)
    return (f'<article id="car-{i}"><header><h3>编号 {_number_label(car)}</h3>'
            f'<strong class="{tone}">{status}</strong></header>'
            f'<p>车型　{_text(car.get("vehicle_type"))}　·　车身颜色　{_text(car.get("color"), "未确认")}　'
            f'·　标识颜色　{_text(car.get("sticker_color"), "未确认")}</p>'
            f'<small>跟踪 {_text(car.get("track_id"))} · 估算位置 {pos}{count}{_number_note(car)}{details}</small>{issues}'
            f'<div class="evidence">{evidence}</div></article>')


def render_verdict(result: dict, source: Path, output: Path) -> None:
    """离线重读后跟踪顺序可能变化，逐车链接优先指向重读报告，原图仍来自实跑目录。"""
    source, output = Path(source).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    ready, rules, cars = result["ready"], result["rules"], result["vehicles"]
    patrol = output/"patrol.html" if (output/"patrol.html").is_file() else source/"patrol.html"
    links = [("入口规则", source/"rules.html"), ("巡检记录", patrol),
             ("判定数据", output/"verdict.json")]
    if not result["online"] and source != output:
        links.append(("原始上报状态", source/"verdict.html"))
    if ready:
        links.append(("提交数据" if result["online"] else "上报预览", output/"payload.json"))
    nav = "".join(f'<a href="{_href(path, output)}">{name}</a>' for name, path in links if path.is_file())
    mode = "在线运行" if result["online"] else "离线复核"
    delivery = _DELIVERY.get(result["delivery"], _DELIVERY["unknown"]) if result["online"] else "未提交"
    total = len(cars)
    violations = sum(bool(car.get("violations")) for car in cars)
    title = f"已判定 {total} 辆车，其中 {violations} 辆违规" if ready else "判定待核，尚无完整违规名单"
    labels = [c["sticker_id"] for c in cars if c.get("sticker_id")]
    if ready and (result.get("warnings") or len(set(labels)) < len(labels)):
        count = len({label for rule in rules for label in rule["sticker_ids"]})
        title = f"{total} 条车辆记录，已确认 {count} 个违规编号"
        if result.get("warnings"):
            title += "，另有待核记录"
    issues = "".join(f'<li>{_text(s)}</li>' for s in result["issues"])
    issues += "".join(f'<li>{_text(s)}</li>' for s in result.get("warnings", []))
    rechecked = "".join(f'<p>跟踪 {_text(item["track_id"])} 的 {len(item["matches"])} 张无号画面已与运动银车匹配。</p>'
                        for item in result.get("silver_rechecked", []))
    page = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>功能区 · 判定报告</title><style>{_STYLE}{_EXTRA_STYLE}</style><main>',
            f'<header><h1>功能区合规检测 · 判定报告</h1><nav>{nav}</nav></header>',
            f'<small>本轮 {_text(result["source"])}　·　功能区 {_text(result["region_id"])}</small>',
            f'<article class="summary{"" if ready else " pending"}"><header><h2>{title}</h2>',
            f'<strong>{mode} · {delivery}</strong></header>',
            f'<p>{_text(result.get("reason"), "")}</p><small>本报告不含平台评分回执。</small>',
            f'<ul class="review">{issues}</ul>' if issues else "",
            rechecked, _groups(rules, cars, ready), '</article>',
            '<h2>逐车证据</h2><small>点击车号定位车辆，点击局部图查看原始画面。</small>',
            '<section class="cars">']
    page.extend(_vehicle(i, car, ready, source, output, patrol) for i, car in enumerate(cars))
    if not cars:
        page.append("<article>暂无车辆证据，请核对巡检覆盖范围。</article>")
    page.append("</section></main></html>")
    (output/"verdict.html").write_text("".join(page), encoding="utf-8")
