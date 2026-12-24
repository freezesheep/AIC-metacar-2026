"""按本轮区域和规则生成违规分组。离线复核不打开 SDK 连接。"""
from __future__ import annotations

import logging
import re
from pathlib import Path

from metacar import FunctionZoneResult, FunctionZoneViolation, GearMode, VLAExtensionOutput

from zone_data import FORMAT, PROJECT, image_error, read_json, write_json
from zone_inventory import merge_tricycle_fragments, silver_continuation
from zone_roster import CODES, resolve_roster
from zone_rules import violates

log = logging.getLogger(__name__)


def evaluate(entry: dict, patrol: dict, *, online=False) -> dict:
    """只接受同轮入口和巡检结论。每条规则独立去重，保留无违规的空组。"""
    source = patrol.get("source")
    zone = entry.get("region_id")
    issues, rules, cars = [], [], []
    if not source or source != entry.get("source"):
        issues.append("入口与巡检来自不同轮次")
    if entry.get("status") != "consistent" or entry.get("approach_completed") is not True:
        issues.append("入口读牌或驻车未确认")
    if patrol.get("completed") is not True or patrol.get("preview"):
        issues.append("未完成本轮巡检驻车")
    regions = [r["id"] for r in patrol.get("regions", []) if r.get("type") == 2]
    if not zone or zone != patrol.get("region_id") or regions.count(zone) != 1:
        issues.append("入口与巡检功能区不一致或不明确")
    if not entry.get("rules") or patrol.get("rules") != entry.get("rules"):
        issues.append("本轮规则为空或与入口不一致")

    groups = {}
    for rule in entry.get("rules", []):
        key = rule.get("rule_code")
        if (not isinstance(key, str) or not re.fullmatch(r"R[0-9]{2,}", key)
                or key in groups or rule.get("mode") not in ("forbid", "only_allow")
                or not (rule.get("vehicle_type") or rule.get("color"))
                or (rule.get("color") and rule.get("color_source") not in ("sticker", "vehicle"))):
            issues.append(f"规则 {key} 重复或条件不完整")
            continue
        groups[key] = set()
        rules.append(dict(rule, sticker_ids=[]))

    selected, rechecked = [], []
    for i, row in enumerate(patrol.get("vehicles", [])):
        # 已明确属于其他区域的车辆不使用本区规则。
        region = row.get("region_id")
        if region and region != zone and region in regions:
            continue
        # 旧巡检记录已剔除同图银车，剩余无号车框必须全部能回溯到该轨迹的运动证据。
        if patrol.get("moving_excluded") and not row.get("sticker_id") and not row.get("merged_tracks"):
            observations = row.get("observations", [])
            matched = silver_continuation(row.get("track_id"), observations, patrol["moving_excluded"])
            if matched and len(matched) == len(observations):
                rechecked.append(dict(track_id=row["track_id"], matches=matched))
                continue
        if not any(row == original for _, original in selected):
            selected.append((i, row))
    rows = [dict(row, index=i) for i, row in selected]
    if not issues:
        # 直接复核旧巡检目录时，同样核对当时分开的三轮车片段，保留原报告索引。
        rows = merge_tricycle_fragments(rows, patrol.get("regions", []))
        rows, problem = resolve_roster(rows, zone, rules)
        if problem:
            issues.append(problem)
    warnings = []
    for row in rows:
        car = dict(row, violations=[], undetermined=[])
        cars.append(car)
        label = f'跟踪 {row.get("track_id", row["index"]+1)}'
        code = row.get("sticker_id")
        if row.get("region_id") != zone or not zone:
            issues.append(f"{label} 功能区未确认")
            continue
        for rule in rules:
            key = rule["rule_code"]
            decision = violates(rule, car)
            if decision is None:
                car["undetermined"].append(key)
                warnings.append(f"{label} 缺少判定 {key} 的信息，该项未列入")
            elif decision:
                car["violations"].append(key)
                if code in CODES:
                    groups[key].add(code)
                else:
                    warnings.append(f"{label} 违反 {key}，编号未确认，保留记录但不填号")
    if not cars:
        issues.append("没有本区有效车辆观测，无法确认空名单")
    if warnings and not any(groups.values()):
        issues.append("存在待核车辆，但没有已确认的违规编号，无法提交空名单")
    for rule in rules:
        rule["sticker_ids"] = sorted(groups[rule["rule_code"]])
    return dict(source=source, region_id=zone, rules=rules, vehicles=cars, silver_rechecked=rechecked,
                ready=not issues, issues=issues, warnings=warnings, online=online,
                delivery="pending" if online else "offline",
                reason="等待本轮驻车确认" if online else "离线判定，未连接平台")


def extension(result):
    """只打包逐条规则确认的编号，缺号记录不占位，不丢弃其他车辆。"""
    cars = result["vehicles"]
    if (not result["ready"] or result.get("issues") or not result["rules"] or not cars
            or any(c.get("region_id") != result["region_id"] or
                   (c.get("sticker_id") is not None and c["sticker_id"] not in CODES) for c in cars)):
        raise ValueError("场景或判定无效，不生成上报数据")
    rows = []
    incomplete = False
    for rule in result["rules"]:
        expected = set()
        for car in cars:
            decision = violates(rule, car)
            if decision is None or (decision and car.get("sticker_id") is None):
                if decision and car.get("number_source") != "unread":
                    raise ValueError("违规车编号与复核记录不一致")
                incomplete = True
            elif decision:
                code = car["sticker_id"]
                if (car.get("number_source") not in ("ocr", "clear_read", "confidence", "cross_view")
                        or not car.get("number_counts", {}).get(code)):
                    raise ValueError("违规编号没有对应的本轮读数")
                expected.add(code)
        if expected != set(rule["sticker_ids"]):
            raise ValueError("违规名单与逐车判定不符")
        rows.append(FunctionZoneViolation(rule_code=rule["rule_code"], sticker_ids=sorted(expected)))
    if incomplete and (not result.get("warnings") or not any(r.sticker_ids for r in rows)):
        raise ValueError("待核车辆未记录或没有已确认的违规编号")
    return VLAExtensionOutput(function_zone_result=FunctionZoneResult(violations=rows))


def save_verdict(result, source: Path, output: Path):
    from zone_verdict_report import render_verdict

    output.mkdir(parents=True, exist_ok=True)
    write_json(output/"verdict.json", result)
    if result["ready"]:
        write_json(output/"payload.json", extension(result).model_dump(mode="json", by_alias=True))
        for rule in result["rules"]:
            empty = "无可确认的违规编号" if result.get("warnings") else "无违规车辆"
            log.info("%s　%s", rule["rule_code"], "、".join(rule["sticker_ids"]) or empty)
    else:
        log.warning("判定待核，%s", "；".join(result["issues"]))
    render_verdict(result, source, output)
    log.info("%s。判定报告 %s", result["reason"], output/"verdict.html")


def _verified(folder, row):
    match = re.fullmatch(r"frames/([0-9]+)_[0-9]+\.png", row.get("file") or "")
    if not match:
        return False
    try:
        sample = read_json(folder/"samples"/f"{match[1]}.json")
        img, = [item for item in sample["images"] if item.get("file") == row["file"]]
        return (img.get("sha256") == row["sha256"] and not img.get("warning")
                and img["id"] == row["camera_id"] and sample["scene_status"]["used_time"] == row["time_s"]
                and not image_error(folder, img, match[1]))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _parked(survey, info):
    try:
        final = read_json(survey/"samples"/f'{info["queued"]-1:05d}.json')
        car, detail = final["main_vehicle"], final["patrol"]
        return (detail == info["patrol"] and detail["completed"] and not detail["failed"]
                and final["scene_status"]["used_time"] == info["park_echo_s"]
                and car["gear"] == GearMode.PARKING.value and abs(car["speed"]) <= .1)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def judge_recording(source: Path, output: Path):
    """读取一轮完整目录并校验采信的原图。不能将历史名单传入在线流程。"""
    from zone_reading import consensus

    source = source.resolve()
    survey = source/"survey"
    meta = read_json(survey/"static.json")
    if (meta.get("project"), meta.get("format"), meta.get("mode")) != (PROJECT, FORMAT, "patrol"):
        raise ValueError("请选择功能区合规检测的单轮巡检目录")
    entry = read_json(source/"rules.json")
    patrol = read_json(source/"patrol.json")
    info = read_json(survey/"recording.json")
    result = evaluate(entry, patrol)
    if source.name != result["source"] or meta.get("scene") != entry.get("scene"):
        result["issues"].append("目录名或场景与记录不符")
    if not _parked(survey, info) or (source/"STOP").exists():
        result["issues"].append("本轮停止或缺少终点 P 挡回显")
    views = entry.get("views", [])
    rules, _ = consensus(views)
    accepted = [v for v in views if not v.get("issue")]
    if (rules != entry.get("rules") or sum(v.get("phase") == "驻车近拍" for v in accepted) < 2
            or any(not _verified(source, view) for view in accepted)):
        result["issues"].append("入口规则或驻车原图校验失败")
    for check in result["silver_rechecked"]:
        track_id = check["track_id"]
        evidence = [o for c in patrol["vehicles"] if c.get("track_id") == track_id for o in c["observations"]]
        evidence.extend(o for o in patrol["moving_excluded"] if o.get("track_id") == track_id
                        and o.get("reason") == "同图重合")
        if not all(_verified(survey, o) for o in evidence):
            result["issues"].append(f"跟踪 {track_id} 的银车复核原图校验失败")
    for car in result["vehicles"]:
        for row in car.get("observations", []):
            if not row.get("sticker_id") and not row.get("projected_match") and car.get("number_source") not in (
                    "confidence", "cross_view", "clear_read", "not_required"):
                continue
            if not _verified(survey, row):
                result["issues"].append(f'跟踪 {car["track_id"]} 的车号原图校验失败')
                break
    result["ready"] = not result["issues"]
    save_verdict(result, source, output)
    return result
