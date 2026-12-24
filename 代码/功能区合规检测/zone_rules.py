"""解析同一块规则牌的 OCR 文本，按车身和标识属性判断本轮停车限制。"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict


_SEDANS = {"小轿车", "小型轿车", "轿车", "小汽车", "小型汽车"}
_TRICYCLES = {"三轮车", "电动三轮车"}


def _type_match(wanted, seen):
    if not seen:
        return None
    if wanted == seen or wanted in _SEDANS and seen in _SEDANS:
        return True
    if wanted == "汽车" and seen in _SEDANS:
        return True
    if wanted == "三轮车" and seen in _TRICYCLES:
        return True
    # 普通三轮车的外观不足以断定动力种类。
    if wanted == "电动三轮车" and seen == "三轮车":
        return None
    return False


def violates(rule, car):
    """返回 True / False / None。条件取交集，缺失特征不能当成不匹配。"""
    tests = []
    if rule.get("vehicle_type"):
        tests.append(_type_match(rule["vehicle_type"], car.get("vehicle_type")))
    if rule.get("color"):
        field = {"vehicle": "color", "sticker": "sticker_color"}.get(rule.get("color_source"))
        actual = car.get(field) if field else None
        tests.append(actual == rule["color"] if actual else None)
    if not tests or rule.get("mode") not in ("forbid", "only_allow"):
        return None
    if False in tests:
        matched = False
    elif None in tests:
        return None
    else:
        matched = True
    return matched if rule["mode"] == "forbid" else not matched


# 编号须来自牌面。不能把 801、RO1 或区域 ID 猜成 R01。
_START = re.compile(r"(?<![a-zA-Zａ-ｚＡ-Ｚ])[(（【\[]?\s*[RrＲｒ]\s*[0-9０-９]")
_CODE = re.compile(r"^[(【\[]?(R[0-9]{2,})[)】\]]?[:、.\-]?")
_AREA = r"(?:本|该|此)(?:功能区|停车区域|停车区|区域|区|处)(?:内)?"
_ACTION = r"(?:停放|停入|停车|停靠|驶入|进入|入内|通行)"
_TAIL = rf"(?:{_ACTION}(?:{_AREA})?|(?:在|于){_AREA}{_ACTION})"
_FORBID = ("不允许", "禁止", "严禁", "不得", "不准", "不许", "禁停", "不可")
_ONLY = ("仅允许", "只允许", "仅限", "只限", "只准", "仅准", "只可", "仅可", "仅供", "只供")
_MODE = "(?P<mode>" + "|".join(_FORBID + _ONLY) + ")"
_OBJECT = (
    r"(?:(?P<sticker>贴有|贴|带有|带|具有|配有|印有)?"
    r"(?P<color>深蓝色|浅蓝色|银灰色|[红橙黄绿青蓝紫黑白灰银金粉棕褐橘]色)"
    r"(?P<mark>标识|标志|标记|标签|贴纸|标牌)?(?P<de>的)?)?"
    r"(?P<car>小轿车|小型轿车|轿车|小汽车|小型汽车|汽车|三轮车|电动三轮车|两轮车|摩托车|自行车|"
    r"电动车|面包车|货车|小货车|大货车|卡车|皮卡车|小客车|客车|大巴车|公交车|越野车|SUV|车辆|车)?"
)
_PATTERNS = (
    re.compile(rf"(?:{_AREA})?{_MODE}(?:停放|停入|停靠)?{_OBJECT}(?:{_TAIL})?"),
    re.compile(rf"(?:{_AREA})?{_OBJECT}{_MODE}{_TAIL}"),
    re.compile(rf"(?:{_AREA})?{_OBJECT}(?P<mode>禁停)"),
)


def _compact(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).upper()
    return re.sub(r"\s+", "", text).strip("，,;。.")


def _groups(lines: list[str]):
    """按编号分组，既允许同框多条规则，也允许一条规则分散在多个框里。"""
    pending = []
    for line in lines:
        for row in line.splitlines():
            starts = [match.start() for match in _START.finditer(row)]
            left = 0
            for right in starts + [len(row)]:
                part = row[left:right].strip()
                if _compact(part):
                    if pending and _START.match(part):
                        yield pending
                        pending = []
                    pending.append(part)
                left = right
    if pending:
        yield pending


def _parse_one(raw: str) -> dict | None:
    text = _compact(raw)
    code = _CODE.match(text)
    if not code:
        return None
    body = text[code.end():]
    # 整句匹配，未知修饰语、缺失条件和双重否定都保留待核。
    for pattern in _PATTERNS:
        match = pattern.fullmatch(body)
        if not match:
            continue
        car, color, mark = match.group("car", "color", "mark")
        if not car and (not mark or match["de"]):
            continue
        if match["sticker"] and not mark:
            continue
        if car in ("车辆", "车"):
            if not color:
                continue
            car = None
        color_source = ("sticker" if mark else "vehicle") if color else None
        return dict(rule_code=code[1], mode="forbid" if match["mode"] in _FORBID else "only_allow",
                    color=color, color_source=color_source, vehicle_type=car, raw_text=raw)
    return None


def parse_rules(lines: list[str]) -> dict:
    """对一块牌按编号去重。返回可解析候选和待核原文，多帧可信度由调用方单独判断。"""
    unresolved, candidates = [], []
    meanings = defaultdict(set)
    modes = defaultdict(set)
    for parts in _groups(lines):
        # 优先匹配最长完整句，避免把“蓝色标识 / 的三轮车”截成对所有蓝标车的限制。
        for end in range(len(parts), 0, -1):
            rule = _parse_one("\n".join(parts[:end]))
            if rule is None:
                continue
            tail = _compact("".join(parts[end:]))
            if tail.startswith(("的", "和", "或", "且", "但", "除", "及")) or "除外" in tail:
                unresolved.extend(parts)
                break
            candidates.append(rule)
            target = (rule["color"], rule["color_source"], rule["vehicle_type"])
            meanings[rule["rule_code"]].add((rule["mode"], target))
            modes[target].add(rule["mode"])
            unresolved.extend(parts[end:])
            break
        else:
            unresolved.extend(parts)

    # 同编号含义不一、正文残缺，或同一类别同时被禁止和专许时，不选取任一版本。
    incomplete = {m[1] for raw in unresolved if (m := _CODE.match(_compact(raw)))}
    rules = {}
    for rule in candidates:
        code = rule["rule_code"]
        target = (rule["color"], rule["color_source"], rule["vehicle_type"])
        if code in incomplete or len(meanings[code]) > 1 or len(modes[target]) > 1:
            unresolved.append(rule["raw_text"])
        else:
            rules.setdefault(code, rule)
    return {"rules": list(rules.values()), "unresolved": unresolved}
