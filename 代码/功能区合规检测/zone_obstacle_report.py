"""连接结束后，从入口和巡检原图复核单帧检测、固定障碍物和运动轨迹。"""
from __future__ import annotations

import logging
import math
from html import escape
from pathlib import Path

from zone_data import FORMAT, PROJECT, checked_frame, read_json, write_json
from zone_obstacles import sdk_status
from zone_report import _STYLE, _href
from zone_tracking import ObstacleTracker, candidates
from zone_tracks_page import write_page

log = logging.getLogger(__name__)
KINDS = ("锥桶", "水马", "银色车")


def _scan(source: Path):
    seen, rows, warnings = set(), [], []
    tracker, ego, predictions = ObstacleTracker(), [], []
    checked = 0
    for folder in (source, source/"survey"):
        for path in sorted((folder/"samples").glob("*.json")):
            if not path.stem.isdecimal():
                continue
            sample = read_json(path)
            t, pose = sample["scene_status"]["used_time"], sample["pose_gnss"]
            if all(isinstance(v, (float, int)) and math.isfinite(v)
                   for v in (t, pose.get("pos_x"), pose.get("pos_y"), pose.get("ori_z"))):
                ego.append(dict(time_s=t, xy=[pose["pos_x"], pose["pos_y"]], yaw_deg=pose["ori_z"]))
            group = []
            specs = {c["id"]: c for c in sample["sensor"]["ego_rgb_cams"]}
            for item in sample["images"]:
                frame, error = checked_frame(folder, item, path.stem)
                if frame is None or error or item.get("warning"):
                    warnings.append(f'{folder.name}/{path.stem} · {item["id"]} · {error or item["warning"]}')
                    continue
                checked += 1
                key = (item["id"], item["sha256"])
                if key in seen:
                    continue
                seen.add(key)
                for obj in candidates(frame, specs.get(item["id"]), pose):
                    group.append(dict(obj, time_s=t, camera_id=item["id"],
                                      file=(folder/item["file"]).relative_to(source).as_posix(),
                                      sha256=item["sha256"], width=item["width"], height=item["height"]))
            tracker.update(t, group)
            predictions.extend(p for p in tracker.current if p["predicted"] and p["time_s"] == t)
            rows.extend(group)
    views = dict(checked=checked, unique=len(seen), warnings=warnings, observations=rows,
                 counts={kind: sum(o["kind"] == kind for o in rows) for kind in KINDS})
    return views, dict(ego=ego, fixed=tracker.fixed.results(), tracks=tracker.tracks, predictions=predictions)


def _card(row, source, output):
    x, y, w, h = row["box"]
    W, H = row["width"], row["height"]
    xy = row["foot_xy"]
    note = "出画，位置待核" if row["clipped"] else "位置待核"
    if xy:
        note = f'接地点约 ({xy[0]:.1f}, {xy[1]:.1f}) m'
    link = _href(source/row["file"], output)
    return (f'<figure><a href="{link}"><img loading="lazy" alt="查看原图" src="{link}" width="{W}" height="{H}">'
            f'<i style="left:{100*x/W}%;top:{100*y/H}%;width:{100*w/W}%;height:{100*h/H}%"></i></a>'
            f'<figcaption>{row["time_s"]:.3f} 秒 · 相机 {escape(str(row["camera_id"]))} · {note}</figcaption></figure>')


def _page(source, output, result):
    sdk = result["sdk"]
    links = [("定位与轨迹", output/"tracks.html"), ("检测记录", output/"obstacle_views.json"),
             ("SDK 概览", source/"obstacles.json"),
             ("逐帧数据", source/"obstacles.jsonl"), ("巡检回放", source/"survey/index.html")]
    nav = "".join(f'<a href="{_href(p, output)}">{label}</a>' for label, p in links if p.is_file())
    page = [f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>功能区 · 障碍物核对</title><style>{_STYLE}
article{{margin:16px 0}}section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr));gap:16px}}
figure a{{display:block;position:relative}}figure img{{display:block;width:100%;height:auto;border-radius:8px}}
figure i{{position:absolute;outline:2px solid #02ffbc;box-shadow:0 0 0 3px #1238}}
details{{margin-top:14px}}summary{{cursor:pointer;color:#006c64;margin-bottom:10px}}
</style><main><header><h1>障碍物核对</h1><nav>{nav}</nav></header>
<small>{escape(result["scene"])} · {escape(source.name)}</small>
<article><h2>SDK obstacles　{sdk_status(sdk)}</h2>"""]
    if sdk:
        kinds = "、".join(f'{escape(k)} × {n}' for k, n in sdk["types"].items())
        page.append(f'<p>非空 {sdk["nonempty_frames"]} / {sdk["frames"]} 帧 · 空列表 {sdk["empty_frames"]} 帧'
                    f' · 字段不可用 {sdk["unavailable_frames"]} 帧 · 记录异常 {sdk["errors"]} 次</p>'
                    f'<p>最大单帧 {sdk["peak"]} 条 · 不同 ID {len(sdk["ids"])} 个 · 坐标有效 {sdk["located"]} 条'
                    f' · 坐标和速度均有效 {sdk["with_velocity"]} 条</p><small>{kinds}</small>')
        if not sdk["final"]:
            page.append('<p class="review">本轮记录尚未完整收尾。</p>')
    else:
        page.append('<p>此轮缺少 SDK 逐帧统计。下方为独立的原图识别结果。</p>')
    page.append(f'</article><h2>四路画面 · 按类别核对</h2><p>核验 {result["checked"]} 张，去重后 {result["unique"]} 张，'
                f'跳过 {len(result["warnings"])} 张异常图。下方次数包含同一目标的多次观测。</p>'
                '<small>点击图像查看原图。坐标按平地估算。<a href="tracks.html">查看固定位置与银车运动轨迹</a></small>')
    for kind in KINDS:
        rows = [row for row in result["observations"] if row["kind"] == kind]
        page.append(f'<article><h2>{kind} · {len(rows)} 次</h2>')
        if rows:
            best = sorted(rows, key=lambda o: (o["clipped"], -o["box"][2]*o["box"][3]))[:3]
            page.append('<section>'+"".join(_card(o, source, output) for o in best)+'</section>')
            if len(rows) > 3:
                page.append('<details><summary>按时间查看全部画面</summary><section>')
                page.extend(_card(o, source, output) for o in rows)
                page.append('</section></details>')
        page.append('</article>')
    return "".join(page)+'</main></html>'


def diagnose(source: Path, output: Path):
    source, output = source.resolve(), output.resolve()
    meta = read_json(source/"static.json")
    if meta.get("project") != PROJECT or meta.get("format") != FORMAT:
        raise ValueError("请选择功能区合规检测的单轮记录")
    sdk_file = source/"obstacles.json"
    sdk = read_json(sdk_file) if sdk_file.is_file() else None
    views, tracks = _scan(source)
    result = dict(source=source.name, scene=meta["scene"], sdk=sdk, **views)
    tracks.update(source=source.name, scene=meta["scene"])
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/"obstacle_views.json", result)
    write_json(output/"tracks.json", tracks)
    write_page(source, output, tracks)
    (output/"obstacles.html").write_text(_page(source, output, result), encoding="utf-8")
    log.info("定位与跟踪 %s　确认固定障碍 %d 处，银车移动轨迹 %d 段", output/"tracks.html",
             len(tracks["fixed"]), sum(tr["state"] == "moving" for tr in tracks["tracks"]))
    log.info("障碍物报告 %s　%s，单帧候选 %s", output/"obstacles.html", sdk_status(sdk), result["counts"])
    return result
