"""编号范围固定，巡检到的车数可变。按本轮独立观测核实每辆违规车的编号。"""
from __future__ import annotations

import math
from collections import Counter

from zone_inventory import DRIFT_ISSUE, JOIN_M, SHORT_TRACK_ISSUE, independent_count, number_issue
from zone_numbers import MIN_CHAR_SCORE, MIN_HEIGHT, MIN_WIDTH, _number
from zone_rules import violates

CODES = tuple(f"C-{i:02d}" for i in range(1, 7))
TRACKING_NOTICES = (DRIFT_ISSUE, "位置变化较大", SHORT_TRACK_ISSUE)
SINGLE_SCORE = .95
SINGLE_CHAR = .90


def _counts(car):
    """只使用通过 OCR 逐字校验的整号。旧记录中的越界值也不能参选。"""
    rows = car.get("observations", [])
    if any(not r.get("sha256") or not isinstance(r.get("time_s"), (int, float))
           or not math.isfinite(r["time_s"]) for r in rows):
        return None
    valid = [r for r in rows if r.get("sticker_id") in CODES and not r.get("conflicts")]
    return {code: independent_count([r for r in valid if r["sticker_id"] == code])
            for code in CODES if any(r["sticker_id"] == code for r in valid)}


def _valid_xy(xy: object) -> bool:
    return (isinstance(xy, (tuple, list)) and len(xy) == 2
            and all(isinstance(x, (int, float)) and math.isfinite(x) for x in xy))


def _located(car):
    """只有车身本身有独立定位，才用不同机位的小字读数相互复核。"""
    rows = [r for r in car.get("observations", []) if not r.get("number_only")
            and r.get("vehicle_type") == car.get("vehicle_type") and _valid_xy(r.get("xy"))
            and math.dist(r["xy"], car["xy"]) < JOIN_M]
    return (bool(car.get("vehicle_type")) and independent_count(rows) >= 2
            and max(r["time_s"] for r in rows)-min(r["time_s"] for r in rows) >= .25)


def _cross_view(car, code):
    """小字只可复核同车另一机位的可靠整号，不把低分帧追加为单帧有效票。"""
    if not _located(car):
        return None
    rows = [r for r in car["observations"] if r.get("file") and r.get("camera_id") is not None
            and r.get("number_box") and not r.get("conflicts") and _valid_xy(r.get("xy"))
            and math.dist(r["xy"], car["xy"]) <= 1.5
            and .90 <= (r.get("score") or 0.) <= 1. and .90 <= (r.get("char_min") or 0.) <= 1.]
    for anchor in rows:
        if anchor.get("sticker_id") != code or anchor["score"] < .94:
            continue
        for r in rows:
            if (not r.get("sticker_id") and r.get("raw_text") == code
                    and r["camera_id"] != anchor["camera_id"] and r["sha256"] != anchor["sha256"]
                    and r["file"] != anchor["file"] and abs(r["time_s"]-anchor["time_s"]) >= .25):
                return r["file"]
    return None


def _scored_read(row, xy):
    """只比较通过 OCR 校验、整号完整且能定位到该车的读数。"""
    box = row.get("number_box")
    return (row.get("file") and box and len(box) == 4 and box[2] >= MIN_WIDTH and box[3] >= MIN_HEIGHT
            and row["sticker_id"] == _number(row.get("raw_text") or "")
            and 0. < (row.get("score") or 0.) <= 1.
            and MIN_CHAR_SCORE <= (row.get("char_min") or 0.) <= 1.
            and _valid_xy(row.get("xy")) and math.dist(row["xy"], xy) <= JOIN_M)


def _choose(car):
    """每个车号用独立帧或清晰单帧确认。同一辆车的多个结果优先比较最高整号分。"""
    scored = [r for r in car["observations"] if r.get("sticker_id") in car["number_counts"]
              and not r.get("conflicts") and _scored_read(r, car["xy"])]
    competing = len({r["sticker_id"] for r in scored}) > 1 and independent_count(scored) >= 2
    options = {}
    for code, count in car["number_counts"].items():
        rows = [r for r in scored if r["sticker_id"] == code]
        support = None
        if count >= 2:
            source = "ocr"
        elif any(r["score"] >= SINGLE_SCORE and r["char_min"] >= SINGLE_CHAR for r in rows):
            source = "clear_read"
        elif competing and rows:
            source = "confidence"
        else:
            support = _cross_view(car, code)
            if not support:
                continue
            source = "cross_view"
        score, char = max(((r["score"], r["char_min"]) for r in rows), default=(0., 0.))
        options[code] = ((score, char, count), source, support)
    car["number_scores"] = {code: values[0][0] for code, values in options.items()}
    if not options:
        return None
    best = max(rank for rank, _, _ in options.values())
    winners = [code for code, (rank, _, _) in options.items() if rank == best]
    if len(winners) != 1:
        return None
    code, = winners
    _, source, support = options[code]
    if support:
        car["cross_view_file"] = support
    car["number_source"] = "confidence" if len(options) > 1 else source
    return code


def resolve_roster(vehicles, region_id, rules=()):
    """逐车复核，不按全场唯一性改号。缺号仅标记该车，是否有可报结果交给规则判定。"""
    cars = [dict(c) for c in vehicles]
    if not region_id or any(c.get("region_id") != region_id or not _valid_xy(c.get("xy")) for c in cars):
        return cars, "车辆所在功能区或位置未确认"
    for car in cars:
        issues = car.get("issues", [])
        if car.get("status") not in ("confirmed", "review") or (car["status"] == "review" and not issues):
            return cars, "车辆证据状态异常"
        if not car.get("observations"):
            return cars, "车辆缺少本轮观测"
        counts = _counts(car)
        if counts is None:
            return cars, "整号证据缺少有效时间或原图校验值"
        notices = [s for s in issues if s in TRACKING_NOTICES]
        if notices:
            car["tracking_warnings"] = notices
        # 旧巡检目录记录了原来的两帧限制。重算编号时同步清除这条旧提示。
        pending = [s for s in issues if s not in TRACKING_NOTICES
                   and s not in (number_issue(car), "完整编号缺少两次独立一致读数")]
        car["number_counts"] = counts
        for key in ("cross_view_file", "duplicate_id", "number_source"):
            car.pop(key, None)
        code = _choose(car)
        if not code:
            required = not rules or any(violates(rule, car) is not False for rule in rules)
            car["number_source"] = "unread" if required else "not_required"
            if required:
                pending.append(number_issue(car))
        car.update(sticker_id=code, number_votes=counts.get(code, 0), issues=pending,
                   status="review" if pending else "confirmed")
    occurrences = Counter(c["sticker_id"] for c in cars if c["sticker_id"])
    for car in cars:
        if occurrences[car["sticker_id"]] > 1:
            car["duplicate_id"] = car["sticker_id"]
    return cars, None
