"""驻车后离线读牌。原图去重后做 OCR 一致性判断，另行检查靠近和驻车状态。"""
from __future__ import annotations

import logging
from collections import Counter
from html import escape
from pathlib import Path

import cv2
import numpy as np

from zone_approach import front_camera
from zone_board import MODEL_NAME, MODEL_SHA256, detect_board
from zone_data import FORMAT, PROJECT, image_error, read_json, write_json
from zone_rules import parse_rules

log = logging.getLogger(__name__)
MIN_HEIGHT = 11
MIN_SCORE = 0.80
MAX_VIEWS = 7
MIN_GAP_S = .12


def _independent(view, others):
    """仿真时钟前进时，相机仍可能送来与前一帧完全相同的 PNG。"""
    return all(abs(view["time_s"] - other["time_s"]) >= MIN_GAP_S
               and (not view.get("sha256") or view["sha256"] != other.get("sha256"))
               for other in others)


def _frames(folder: Path, warnings: list[str]):
    frames = []
    for path in sorted((folder / "samples").glob("*.json")):
        if not path.stem.isdecimal():
            continue
        sample = read_json(path)
        spec = front_camera(sample["sensor"]["ego_rgb_cams"])
        if not spec:
            continue
        img = next((i for i in sample["images"] if i["id"] == spec["id"]), None)
        if img is None:
            warnings.append(f"{path.name} 未找到前视图")
            continue
        if img.get("warning") or image_error(folder, img, path.stem):
            warnings.append(f"{path.name} 前视图或标定未通过校验")
            continue
        original = cv2.imdecode(np.fromfile(folder / img["file"], np.uint8), cv2.IMREAD_COLOR)
        if original is None:
            warnings.append(f"{path.name} 无法解码前视图")
            continue
        box = detect_board(original)
        if not box:
            continue
        x, y, w, h = box
        crop = original[y:y+h, x:x+w]
        sharpness = float(cv2.Laplacian(crop[:, :, 1], cv2.CV_32F).var())
        t = sample["scene_status"]["used_time"]
        frames.append(dict(time_s=t, camera_id=spec["id"], file=img["file"], sha256=img["sha256"],
                           box=list(box), sharpness=round(sharpness, 2),
                           phase=sample.get("approach", {}).get("phase", "静止采集")))
    # 同一原图跨阶段重复时优先留驻车帧。保护驻车也可留作诊断证据。
    selected = []
    priority = {"驻车近拍": 2, "保护驻车": 1}
    for f in sorted(frames, reverse=True,
                    key=lambda r: (priority.get(r["phase"], 0), r["box"][2], r["sharpness"])):
        if _independent(f, selected):
            selected.append(f)
        if len(selected) == MAX_VIEWS:
            break
    return len(frames), selected


def _signature(rules):
    return tuple(sorted((r["rule_code"], r["mode"], r["color"], r["color_source"], r["vehicle_type"])
                        for r in rules))


def consensus(views):
    """至少两个清晰时刻的完整牌面一致。分歧、残行或疑似漏行都保留待核。"""
    votes = []
    largest = max((len(v["lines"]) for v in views), default=0)
    for v in views:
        lines = v["lines"]
        parsed = parse_rules([line["text"] for line in lines])
        v.update(parsed)
        if not lines:
            v["issue"] = "未检测到完整行"
        elif min(line["ink_height"] for line in lines) < MIN_HEIGHT:
            v["issue"] = "字高不足"
        elif min(line["score"] for line in lines) < MIN_SCORE:
            v["issue"] = "存在低置信度行"
        elif parsed["unresolved"] or not parsed["rules"] or any(not line["text"].strip() for line in lines):
            v["issue"] = "规则编号或内容待核"
        elif not _independent(v, votes):
            v["issue"] = "原图重复或拍摄间隔不足"
        else:
            v["issue"] = None
            votes.append(v)
    tally = Counter(_signature(v["rules"]) for v in votes)
    if not views:
        return [], "未发现完整黄色规则牌"
    if len(tally) > 1:
        return [], "清晰帧的规则编号或含义不一致"
    # 先比较所有清晰帧的语义。一个文字框可能包含多条规则，单条规则也可能跨行。
    if votes and max(len(v["lines"]) for v in votes) < largest:
        return [], "有额外的文字行未能核实"
    if not tally or max(tally.values()) < 2:
        return [], "缺少两个完整、清晰且一致的读数"
    best = max(votes, key=lambda v: min(line["score"] for line in v["lines"]))
    return best["rules"], f"{len(votes)} 张独立原图的完整规则一致"


def describe(r):
    mode = "禁止" if r["mode"] == "forbid" else "仅允许"
    color = r["color"] or ""
    if r["color_source"] == "sticker":
        color = "贴有" + color + "标识的"
    return f'{r["rule_code"]}　{mode}{color}{r["vehicle_type"] or "车辆"}停放'


def _page(result):
    passed = bool(result["rules"])
    title = "读牌通过" if passed else "待核对"
    control = {True: "已完成靠近驻车", False: "靠近未正常完成", None: "静止采集，未执行靠近"}
    zones = result["region_id"] or "待核对"
    parts = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>功能区 · 规则牌识别</title>
<style>
body{max-width:960px;padding:22px;margin:auto;background:#f1f5f6;color:#173945;
font:15px/1.65 'Microsoft YaHei',system-ui,sans-serif}
h1{font-size:24px}h2{font-size:18px;margin-top:0}a{color:#00675f;float:right}
section,article{background:white;border:1px solid #d7e2e5;border-radius:12px;margin:12px 0;padding:20px}
article{display:grid;grid-template-columns:40% 1fr;gap:22px;align-items:center}
small{color:#536c76}img{display:block;width:100%;margin:7px 0}p{margin:6px 0;overflow-wrap:anywhere}
strong{color:#00675f}em{color:#99511a;font-style:normal}
@media(max-width:650px){article{grid-template-columns:1fr;gap:8px}}
</style><main><a href="rules.json">查看 JSON ↗</a><h1>功能区 · 规则牌识别</h1>""",
             f'<p>来源编号 {escape(result["source"])}　·　功能区 {escape(zones)}　·　本页仅记录入口读牌结果</p>',
             f'<section><h2>{title}</h2>',
             f'<p>车辆控制　{control[result["approach_completed"]]}</p>',
             f'<p>识别证据　{escape(result["ocr_reason"])}</p>']
    if result["reason"] != result["ocr_reason"]:
        parts.append(f'<p><em>待核原因　{escape(result["reason"])}</em></p>')
    if result["candidate_rules"]:
        parts.append('<h3>确认规则</h3>' if passed else '<h3><em>诊断候选，仅供核对，不可上报</em></h3>')
        tag = "strong" if passed else "em"
        for r in result["candidate_rules"]:
            parts.append(f'<p><{tag}>{escape(describe(r))}</{tag}>　{escape(r["raw_text"])}</p>')
    for w in result["warnings"]:
        parts.append(f'<p><em>{escape(w)}</em></p>')
    parts.append(f'</section><h2>逐帧核对</h2><p>检测到 {result["detected_frames"]} 帧，'
                 f'去重、筛选后核对 {len(result["views"])} 张原图。</p>')
    for v in result["views"]:
        label = f'{escape(v["phase"])}　·　{v["time_s"]:.3f} s　·　{v["box"][2]} × {v["box"][3]} px'
        parts.append(f'<article><div>{label}<img src="{v["crop"]}" alt="牌面原图">'
                     f'<small>{escape(v["file"])}</small></div><div>')
        for line in v["lines"]:
            parts.append(f'<p>{escape(line["text"] or "未读出")}　<small>'
                         f'{line["score"]:.1%}　字高 {line["ink_height"]} px</small></p>')
        parts.append(f'<em>{escape(v["issue"] or "完整可解析")}</em></div></article>')
    return "".join(parts) + "</main></html>"


def recognize(folder: Path, output: Path, reader):
    folder = folder.resolve()
    meta = read_json(folder / "static.json")
    if meta.get("project") != PROJECT or meta.get("format") != FORMAT:
        raise ValueError("请选择功能区合规检测的采集目录")
    zones = [r["id"] for r in meta["vla_extension"]["regions"] if r["type"] == 2]
    info = read_json(folder / "recording.json") if (folder / "recording.json").is_file() else {}
    approach = info.get("approach", {})
    warnings = []
    total, views = _frames(folder, warnings)
    output.mkdir(parents=True, exist_ok=True)
    for i, v in enumerate(views):
        frame = cv2.imdecode(np.fromfile(folder / v["file"], np.uint8), cv2.IMREAD_COLOR)
        x, y, w, h = v["box"]
        v["crop"] = f"board_{i:02d}.png"
        ok, png = cv2.imencode(".png", frame[y:y+h, x:x+w])
        if not ok:
            raise RuntimeError("保存牌面失败")
        (output / v["crop"]).write_bytes(png.tobytes())
        v["lines"] = reader.read(frame, tuple(v["box"]))
    # 候选仅由图像决定。控制异常不抹掉诊断证据，也不能凭 OCR 通过靠近验收。
    candidate_rules, ocr_reason = consensus(views)
    rules, reason = candidate_rules, ocr_reason
    completed = None
    if meta["mode"] == "approach":
        completed = approach.get("completed") is True and not approach.get("failed")
    if completed is False:
        warnings.append("本轮靠近未正常结束，以下读数仅供排查。")
        rules, reason = [], approach.get("reason") or info.get("reason") or "驻车未确认"
    elif completed and sum(v["phase"] == "驻车近拍" and not v["issue"] for v in views) < 2:
        warnings.append("已完成靠近驻车，仍需核对停车后的牌面是否完整清晰。")
        rules, reason = [], "有效驻车读数不足两帧"
    region = approach.get("zone_id") or (zones[0] if len(zones) == 1 else None)
    if not region or zones.count(region) != 1:
        region = None
        warnings.append("未能唯一关联目标功能区，请核对地图。")
        if rules:
            rules, reason = [], "目标功能区不明确"
    if views and not rules:
        warnings.append("请核对下方牌面原图。待核时 rules 为空，不表示该区没有规则。")
    result = dict(source=folder.name, scene=meta["scene"], zone_ids=zones, region_id=region,
                  model=MODEL_NAME, model_sha256=MODEL_SHA256, detected_frames=total,
                  candidate_rules=candidate_rules, ocr_reason=ocr_reason, approach_completed=completed,
                  status="consistent" if rules else "review", reason=reason, rules=rules,
                  warnings=warnings, views=views)
    write_json(output / "rules.json", result)
    (output / "rules.html").write_text(_page(result), encoding="utf-8")
    log.info("规则识别 %s，%s", "多帧一致" if rules else "待核对", reason)
    if candidate_rules and not rules:
        log.info("诊断候选仅供核对，不可上报。%s", ocr_reason)
    for r in rules:
        log.info("%s", describe(r))
    log.info("读牌报告 %s", output / "rules.html")
    return result
