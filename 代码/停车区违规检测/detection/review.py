"""仅用同车的独立原图交叉核对。局部读数和叠加读数均不增加完整票。"""
from collections import defaultdict
from itertools import combinations

import config

from .votes import MIN_SINGLE, MIN_STACK, valid_tail


def different_cameras(views, code, minimum):
    seen = []
    for v in views:
        if v.get("source") != "door" or v.get("clipped") or v.get("camera") is None:
            continue
        if any(r["text"] == code and r["score"] >= minimum and r.get("variant") != "尾部"
               for r in v["reads"]):
            seen.append((v["camera"], v["time_s"]))
    return any(a != b and t != u for a, t in seen for b, u in seen)


def corroborated_without_outlier(views, fusion, code, outlier_time):
    """排除唯一异议时刻及含它的叠加，核对清晰单帧、另一机位两帧及跨机位合读。"""
    photos = {v["file"]: v for v in views if v.get("source") == "door"
              and not v.get("clipped") and v.get("camera") is not None
              and v.get("file") and v["time_s"] != outlier_time}
    hits = {f: max((r["score"] for r in v["reads"] if r["text"] == code
                    and r.get("variant") != "尾部"), default=0.)
            for f, v in photos.items()}
    pairs, mixed = [], []
    for group in fusion:
        files = frozenset(group["files"])
        if not files.issubset(photos) or len({photos[f]["time_s"] for f in files}) != len(files):
            continue
        reads = group["reads"]
        # 仍有其他原图组合支持反方时，异议就不能归结为单张照片。
        if any(r["score"] >= MIN_STACK and r["text"] in config.STICKER_IDS and r["text"] != code
               for r in reads):
            return False
        score = max((r["score"] for r in reads if r["text"] == code), default=0.)
        cameras = {photos[f]["camera"] for f in files}
        if len(files) == 2 and len(cameras) == 1 and score >= .90 and any(hits[f] >= MIN_SINGLE for f in files):
            pairs.append(files)
        if len(cameras) > 1 and score >= .95:
            mixed.append(files)
    # 两帧都必须出现在跨机位合读中。另一个机位须有独立高分原图。
    for pair in pairs:
        camera = photos[next(iter(pair))]["camera"]
        for files in mixed:
            if pair < files and any(photos[f]["camera"] != camera and hits[f] >= .90 for f in files):
                return True
    return False


def independent_read(views, groups, code, *, expanded=False):
    """两台相机各自合读同号，并核对实际参与的原图。扩展复核还须六帧合读一致。"""
    photos = {v["file"]: v for v in views if v.get("source") == "door"
              and not v.get("clipped") and v.get("camera") is not None and v.get("file")}
    size = 3 if expanded else 2
    separate, combined = [], set()
    for group in groups:
        files = frozenset(group["files"])
        if len(files) != len(group["files"]) or not files.issubset(photos):
            continue
        cams = {photos[f]["camera"] for f in files}
        reads = [r for r in group["reads"] if r["text"] in config.STICKER_IDS]
        peak = max((r["score"] for r in reads if r["text"] == code), default=0.)
        if expanded:
            # 三帧组和六帧组的两种预处理均须一致。不能挑其中最高的一种。
            if (len({r.get("variant") for r in reads}) < 2 or
                    any(r["text"] != code or r["score"] < MIN_STACK for r in reads)):
                return False
            if len(files) == 2*size and peak >= .95:
                combined.add(files)
        if len(files) == size and len(cams) == 1:
            if any(r["text"] != code and r["score"] >= MIN_STACK
                   for r in reads):
                return False
            if expanded or peak >= .95:
                separate.append((next(iter(cams)), files))
    for (a, first), (b, second) in combinations(separate, 2):
        files = first | second
        if a == b or len({photos[f]["time_s"] for f in files}) != 2*size:
            continue
        if expanded and files not in combined:
            continue
        for f in files:
            v = photos[f]
            reads = v["reads"] + (v.get("review_reads", []) if expanded else [])
            if any(r["text"] == code and r.get("variant") != "尾部"
                   and r["score"] >= (MIN_SINGLE if expanded else .80) for r in reads):
                return True
    return False


def expanded_read(views, groups, stacks, full, tails):
    """仅复核常规叠加已读出的唯一强候选，复读同一时刻不累加反证。"""
    strong = [k for k, score in stacks.items() if score >= .95]
    if len(strong) != 1:
        return None
    code = strong[0]
    wrong_tails = {t for k, times in tails.items() if k != code[1:] for t in times}
    against = [(t, s) for k, scores in full.items() if k != code for t, s in scores.items()]
    against.extend((v["time_s"], r["score"]) for v in views for r in v.get("review_reads", ())
                   if r["text"] != code and r["text"] in config.STICKER_IDS)
    if (len(wrong_tails) >= 2 or any(s >= .95 for _, s in against)
            or len({t for t, s in against if s >= .85}) >= 2):
        return None
    return code if independent_read(views, groups, code, expanded=True) else None


def paired_read(views, fusion, stacks):
    """两张整串票与强叠加冲突时，要求分机位两两复核和四帧合读都支持同号。"""
    photos = {v["file"]: v for v in views if v.get("source") == "door"
              and not v.get("clipped") and v.get("camera") is not None and v.get("file")}
    strong = [code for code, score in stacks.items() if score >= .95]
    if len(strong) != 1:
        return None
    code = strong[0]
    pairs, combined = set(), set()
    for group in fusion:
        files = frozenset(group["files"])
        if not files.issubset(photos) or len({photos[f]["time_s"] for f in files}) != len(files):
            continue
        cams = {photos[f]["camera"] for f in files}
        reads = group["reads"]
        if len(files) == 2 and len(cams) == 1:
            if any(r["text"] == code and r["score"] >= .92 for r in reads):
                pairs.add(files)
        if len(files) == 4 and len(cams) == 2:
            if len({r.get("variant") for r in reads if r["text"] == code and r["score"] >= .95}) >= 2:
                combined.add(files)
    # 叠加不能凭空产生新号。至少一张参与合读的原图也实际出现过该完整读数。
    for files in combined:
        if any(a | b == files for a in pairs for b in pairs) and any(
                r["text"] == code and r["score"] >= .55 and r.get("variant") != "尾部"
                for f in files for r in photos[f]["reads"]):
            return code
    return None


def small_read(views, stacks):
    """只在原始整串无有效票时复核。拒绝由字母和尾号拼出编号。"""
    tails = defaultdict(dict)
    retry = defaultdict(set)
    strong = set()
    for v in views:
        if v.get("source") != "door" or v.get("clipped"):
            continue
        t = v["time_s"]
        for r in v["reads"]:
            if r.get("variant") == "尾部" and valid_tail(r["text"], r["score"]):
                scores = tails[r["text"]]
                scores[t] = max(scores.get(t, 0.), r["score"])
        extra = v.get("review_reads", ())
        letters = {r["text"].removesuffix("-") for r in extra
                   if r["variant"] == "首字母" and r["score"] >= .80
                   and any(r["text"].removesuffix("-") == key[0] for key in config.STICKER_IDS)}
        for r in extra:
            code = r["text"]
            if r["variant"] != "小字复读" or r["score"] < MIN_SINGLE or code not in config.STICKER_IDS:
                continue
            retry[code].add(t)
            if (r["score"] >= .85 and letters == {code[0]} and
                    any(a["text"] == code and a["score"] >= .60 and a.get("variant") != "尾部"
                        for a in v["reads"])):
                strong.add(t)
    if len(retry) != 1:
        return None
    code, = retry
    if any(k != code and s >= .90 for k, s in stacks.items()):
        return None
    matching = tails[code[1:]]
    contrary = [s for k, scores in tails.items() if k != code[1:]
                for s in scores.values()]
    if not contrary and any(len(matching.keys() - {t}) >= 2 for t in strong):
        return code, "小字复读与原图整串、首字母一致，另两个时刻尾号印证"
    if (len(stacks) == 1 and stacks.get(code, 0.) >= .92
            and any(s >= .90 and retry[code] - {t} for t, s in matching.items())
            and max(contrary, default=0.) < .90 and len(contrary) <= 1
            and different_cameras(views, code, .60)):
        return code, "两机位低分整串一致，小字复读、高分叠加及尾号印证"
    return None
