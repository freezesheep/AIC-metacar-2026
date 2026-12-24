"""仅用本车的 OCR 证据判读编号。不同车辆之间不填空、不按顺序补号。"""
from collections import Counter, defaultdict

import config

MIN_SINGLE = .72
MIN_STACK = .80


def valid_tail(text, score):
    """尾号必须包含连字符和两位数字。残片既不能作证，也不能否决其他读数。"""
    return score >= .85 and any(text == code[1:] for code in config.STICKER_IDS)


def usable_reads(view):
    """保留原始 OCR 日志，截断行只允许用未被截断的一端提供旁证。"""
    side = view.get("clipped")
    for r in view["reads"]:
        text = r["text"]
        # 先检查整条读数，避免把 B-00 的 B- 或异号的数字截下来当旁证。
        if r.get("variant") == "尾部":
            if not valid_tail(text, r["score"]):
                continue
        elif len(text) < 2 or not any(code.startswith(text) for code in config.STICKER_IDS):
            continue
        if not side:
            yield r
        elif side == "left" and r.get("variant") == "尾部" and r["score"] >= .90:
            yield r
        elif side == "right" and r.get("variant") != "尾部" and r["score"] >= .75:
            yield dict(r, text=r["text"][:2])


def resolve(observations, fusion):
    by_time = defaultdict(dict)
    parts = defaultdict(set)
    suffixes = defaultdict(set)
    for view in observations:
        time = view["time_s"]
        for r in usable_reads(view):
            text, score = r["text"], r["score"]
            if r.get("variant") == "尾部":
                suffixes[text].add(time)
                parts[text].add(time)
                continue
            if score >= MIN_SINGLE and text in config.STICKER_IDS:
                by_time[time][text] = max(by_time[time].get(text, 0.), score)
            # 低分残片只能支持叠加复核。不能由两段字符串拼出从未读到的编号。
            if score >= .55:
                parts[text[:2]].add(time)
                if text in config.STICKER_IDS:
                    parts[text[1:]].add(time)

    # 同时刻的不同相机、车门与黄牌、原向与镜像、不同预处理共同最多一票。
    votes = Counter()
    for choices in by_time.values():
        ranked = sorted(choices, key=choices.get, reverse=True)
        if len(ranked) == 1 or choices[ranked[0]] - choices[ranked[1]] > .05:
            votes[ranked[0]] += 1

    stacks = {}
    for group in fusion:
        for r in group["reads"]:
            code, score = r["text"], r["score"]
            if score >= MIN_STACK and code in config.STICKER_IDS:
                stacks[code] = max(stacks.get(code, 0), score)

    sticker = candidate = None
    decision = "无可靠读数"
    leaders = votes.most_common()
    if leaders:
        code, count = leaders[0]
        other = leaders[1][1] if len(leaders) > 1 else 0
        if count >= 2 and count > other and (not other or count >= 2*other):
            sticker = code
            decision = "多帧一致" if not other else "多帧多数"
        elif count > other:
            candidate, decision = code, "单帧待核" if count == 1 else "读数冲突"
        else:
            decision = "读数冲突"

    if not sticker and stacks:
        ranked = sorted(stacks, key=stacks.get, reverse=True)
        best = ranked[0]
        distinct = len(ranked) == 1 or stacks[best] - stacks[ranked[1]] >= .06
        suffix = len(parts.get(best[1:], ()))
        if distinct and suffix >= 2:
            if (stacks[best] >= .90 and votes[best] >= 1 and
                    votes[best] == leaders[0][1] and all(n == 1 for _, n in leaders)):
                sticker, candidate, decision = best, None, "叠加复核"
            elif not votes and len(parts[best[:2]]) >= 2 and len(suffixes.get(best[1:], ())) >= 2:
                candidate, decision = best, "仅叠加读出，待核"

    return dict(sticker=sticker, candidate=candidate, decision=decision, votes=dict(leaders),
                stack_scores=stacks, parts={p: len(ts) for p, ts in sorted(parts.items())},
                suffix_votes={p: len(ts) for p, ts in sorted(suffixes.items())},
                conflict=len(votes) > 1)


def check_duplicates(vehicles):
    """不同车位出现同号时保留位置和原始读数，暂停确认。"""
    counts = Counter(car["sticker"] or car["candidate"] for car in vehicles)
    for car in vehicles:
        code = car["sticker"] or car["candidate"]
        if code and counts[code] > 1:
            car.update(sticker=None, candidate=code, decision="多车同号，待核", conflict=True)
