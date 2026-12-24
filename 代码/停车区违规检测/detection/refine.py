"""逐车复核编号，保留初次识别字段。此模块不判断违规，也不调用提交接口。"""
from collections import Counter, defaultdict

import config

from .review import (corroborated_without_outlier, different_cameras, expanded_read,
                     independent_read, paired_read, small_read)
from .settings import SINGLE_VOTE_STACK_MIN
from .votes import MIN_SINGLE, resolve, usable_reads


def _evidence(car):
    # 同一张图可含车门、车顶两处文字。即使被误记为多个时刻也只能贡献一次。
    observations, times = [], {}
    full, tails = defaultdict(dict), defaultdict(set)
    for view in car.get("observations", ()):
        t, path = view["time_s"], view.get("file")
        if path and times.setdefault(path, t) != t:
            continue
        observations.append(view)
        for read in usable_reads(view):
            text, score = read["text"], read["score"]
            if read.get("variant") == "尾部":
                tails[text].add(t)
            elif score >= MIN_SINGLE and text in config.STICKER_IDS:
                full[text][t] = max(full[text].get(t, 0), score)

    # 叠加只用于核对原始单帧。多次叠加不能增加独立票数。
    fusion = [g for g in car.get("fusion", ())
              if len({times[f] for f in g.get("files", ()) if f in times}) >= 2]
    return resolve(observations, fusion), full, tails, observations, fusion


def _roof_agrees(views, code):
    """同一主车位置的不同镜头或同一镜头的重复读数都不足以解决冲突。"""
    hits = []
    for view in views:
        if view.get("source") != "roof" or view.get("camera") is None:
            continue
        if any(r["text"] == code and r["score"] >= .90 for r in view["reads"]):
            hits.append((view["time_s"], view["camera"]))
    return any(t != u and a != b for t, a in hits for u, b in hits)


def _stable_stack(fusion, code, minimum=.85):
    # 改变叠加来源或预处理后仍读出同号。只作稳定性检查，不能算独立的原图票。
    return len({(frozenset(group["files"]), read.get("variant"))
                for group in fusion for read in group["reads"]
                if read["text"] == code and read["score"] >= minimum}) >= 2


def _decide(car):
    if car.get("coarse"):
        return None, "远景提示不判号"
    evidence, full, tails, views, fusion = _evidence(car)
    votes = evidence["votes"]
    stacks = evidence["stack_scores"]
    suffixes = evidence["suffix_votes"]
    parts = evidence["parts"]
    unique = next(iter(stacks)) if len(stacks) == 1 else None
    code = unique or evidence["sticker"] or evidence["candidate"]

    if not full:
        checked = small_read(views, stacks)
        if checked:
            return checked

    extra = car.get("review_fusion")
    if extra and votes and max(votes.values()) <= 2:
        checked = expanded_read(views, extra, stacks, full, tails)
        if checked:
            return checked, "双机位各三帧、六帧合读和单帧读数相互印证"

    # 一致的独立完整读数优先。若多个清晰尾号反对，不能简单按完整票数上报。
    if len(votes) == 1:
        leader, n = next(iter(votes.items()))
        if n >= 2:
            # 先确认高分冲突能否由两组独立机位共同解决。多张清晰原图不被叠加推翻。
            if (n == 2 and sum(s >= .85 for s in full[leader].values()) < 2
                    and not suffixes and any(k != leader and s >= .95 for k, s in stacks.items())):
                checked = paired_read(views, fusion, stacks)
                if checked:
                    return checked, "双机位各两帧独立叠加、四帧合读和原图候选一致"
                return None, "完整读数与跨机位叠加冲突"
            if unique and unique != leader and stacks[unique] >= .90:
                return None, "独立完整读数与高分叠加冲突"
            other = max((v for k, v in suffixes.items() if k != leader[1:]), default=0)
            if other >= max(2, suffixes.get(leader[1:], 0)):
                return None, "高分尾号与完整读数冲突"
            return leader, f"{n} 个独立时刻完整读数一致"
    if not code:
        return None, "缺少唯一的完整编号"

    prefix, suffix = code[:2], code[1:]
    matching = suffixes.get(suffix, 0)
    other_suffix = max((v for k, v in suffixes.items() if k != suffix), default=0)
    rival_prefix = any(k.endswith("-") and k != prefix and n >= 2 for k, n in parts.items())
    prefix_ok = parts.get(prefix, 0) >= 2 and not rival_prefix
    # 只检查 OCR 实际输出的完整编号，绝不拼接残片或替换形近字符。
    if not votes:
        if unique and not full and prefix_ok and matching >= 2 and not other_suffix:
            return code, "唯一完整叠加读数，独立前缀及高分尾号均至少两次"
        return None, "叠加与独立字母、尾号证据不足或冲突"

    n = votes.get(code, 0)
    peak = max(full[code].values(), default=0.)
    contrary = max((max(scores.values()) for k, scores in full.items() if k != code), default=0.)
    if not n or other_suffix > matching:
        return None, "单帧与叠加或尾号不一致"
    if len(votes) == 1:
        # 仅在无其他合格叠加编号时放宽。仍须完整原图、另一时刻的高分尾号和重复前缀。
        if (unique == code and _stable_stack(fusion, code, SINGLE_VOTE_STACK_MIN)
                and prefix_ok and peak >= .75 and contrary < .80 and not other_suffix
                and tails[suffix] - full[code].keys()):
            return code, "完整单帧与稳定叠加一致，重复前缀及另一时刻高分尾号印证"
        # 单次高分也须有复现的精确尾号和独立前缀或完整叠加支持。
        if (peak >= .90 and matching >= 2 and not other_suffix and not rival_prefix
                and (prefix_ok or unique == code) and (not stacks or unique == code)):
            return code, "单帧高分完整编号，多帧精确尾号和前缀或叠加印证"
        return None, "单次完整读数缺少独立复核"

    rival = max(v for k, v in votes.items() if k != code)
    if n >= 2*rival and not other_suffix and contrary < .90:
        if n >= 4 and n >= 3*rival and len(full[code].keys() & tails[suffix]) >= 2:
            if not stacks:
                return code, "完整读数显著领先，多帧精确尾号一致"
            if different_cameras(views, code, .90) and independent_read(views, fusion, code):
                return code, "完整读数显著领先，多帧尾号及两机位独立叠加一致"
        if not stacks and _roof_agrees(views, code):
            return code, "完整读数领先，不同时刻和机位的车顶黄牌高分一致"
    # 同一张误读原图会出现在多组叠加中。只有单一异议来源时才复核其余原图。
    if (len(votes) == len(full) == 2 and n >= 2 and rival == 1 and contrary < .90
            and not other_suffix and set(stacks) == set(votes) and prefix_ok):
        other = next(k for k in votes if k != code)
        if (len(full[other]) == 1 and stacks[code] - stacks[other] >= .06
                and corroborated_without_outlier(views, fusion, code, next(iter(full[other])))):
            return code, "排除单一异议帧后，另一机位双帧、清晰单帧和跨机位叠加一致"
    if unique != code or stacks[code] < .90:
        return None, "完整读数冲突且无唯一高分叠加"
    if (n == rival == 1 and evidence["sticker"] == code and prefix_ok
            and not other_suffix and contrary < .95 and independent_read(views, fusion, code)):
        return code, "单帧平票，两个机位各用两张独立原图高分读到同号"
    if (n >= 2*rival and peak >= .90 and contrary < .88 and matching >= 1 and other_suffix <= 1
            and stacks[code] >= .95 and _stable_stack(fusion, code)
            and different_cameras(views, code, .84)
            and not any(full[k].keys() & tails[k[1:]] for k in votes if k != code)):
        return code, "两机位完整读数领先，精确尾号和稳定高分叠加一致"
    if all(k[1:] == suffix for k in votes):
        # 不同首字母各一次时，要求同一尾号重复出现并有强叠加确认。
        if (n == rival == 1 and len(votes) == 2 and peak >= .80 and matching
                and not other_suffix and stacks[code] >= .95):
            return code, "首字母有分歧，独立读数尾号一致且高分完整叠加确认"
    elif (n >= 2*rival and len(full[code].keys() & tails[suffix]) >= 2
          and not any(full[k].keys() & tails[k[1:]] for k in votes if k != code)):
        return code, "完整票数领先，两帧各有精确尾号印证且完整叠加一致"
    return None, "多个完整读数仍有冲突"


def refine(cars):
    """就地增加 report_id 和 id_reason。异地同号全部保留待核，不做重新分配。"""
    counts = Counter()
    for car in cars:
        code, why = _decide(car)
        car.update(report_id=code, id_reason=why)
        # 已由该车自身证据排除的初读不再占用编号。未判定时仍保留潜在冲突。
        counts.update([code] if code else {v for v in (car.get("candidate"), car.get("sticker")) if v})
    for car in cars:
        if car["report_id"] and counts[car["report_id"]] > 1:
            car.update(report_id=None, id_reason="不同车辆出现相同编号，需复查")
    return cars
