"""用不同机位的独立影像交叉核对，再按本轮六个唯一编号求解。"""
from collections import defaultdict
from itertools import combinations, permutations

import config
from .settings import SINGLE_VOTE_STACK_MIN
from .votes import MIN_SINGLE, MIN_STACK


def _reading(reads, minimum):
    """一张照片的全部预处理只提供一条证据。尾号和整串不能充当两个来源。"""
    scores = {}
    for r in reads:
        code = r["text"]
        if code in config.STICKER_IDS and r.get("variant") != "尾部" and r["score"] >= minimum:
            scores[code] = max(scores.get(code, 0.), r["score"])
    ranked = sorted(scores.items(), key=lambda item: -item[1])
    if not ranked or (len(ranked) > 1 and ranked[0][1] - ranked[1][1] <= .05):
        return None
    return ranked[0]


def _sources(car):
    """只使用能回查到原图的观测。按文件和时刻识别重复来源。"""
    views = [v for v in car["observations"] if v.get("file") and v.get("camera") is not None
             and not v.get("clipped")]
    photos = {v["file"]: v for v in views if v["source"] == "door"}
    groups = []
    for group in [*car["fusion"], *car.get("review_fusion", ())]:
        files = group["files"]
        if len(files) < 2 or not all(f in photos for f in files):
            continue
        times = {photos[f]["time_s"] for f in files}
        if len(times) == len(files):
            groups.append((group, {photos[f]["camera"] for f in files}, times))
    return views, groups


def _roof_and_door(car, views):
    """黄牌整号与独立车门尾号交叉核对。异常整串不得拆出尾号。"""
    code = car.get("candidate")
    if (code not in config.STICKER_IDS or car.get("conflict") or set(car["votes"]) != {code}
            or set(car["suffix_votes"]) != {code[1:]} or set(car["stack_scores"]) - {code}):
        return None
    roofs, doors = [], []
    for v in views:
        for r in v["reads"]:
            if r["score"] < .90:
                continue
            if v["source"] == "roof" and r["text"] == code and r.get("variant") != "尾部":
                roofs.append((v, r["score"]))
            if v["source"] == "door" and r.get("variant") == "尾部" and r["text"] == code[1:]:
                doors.append((v, r["score"]))
    for a, score in roofs:
        for b, tail in doors:
            if all(a[k] != b[k] for k in ("camera", "file", "time_s")):
                return [dict(camera=a["camera"], files=[a["file"]], score=score),
                        dict(camera=b["camera"], files=[b["file"]], score=tail, tail=True)]


def _options(car):
    """优先使用两机位整号，其次核对独立黄牌与车门尾号。"""
    sources = defaultdict(list)
    views, groups = _sources(car)
    for view in views:
        # 原图的两种有效读数近乎打平时，不能用该图自己的复读制造独立的一票。
        primary = [r for r in view["reads"] if r["text"] in config.STICKER_IDS
                   and r["score"] >= MIN_SINGLE and r.get("variant") != "尾部"]
        reading = _reading(primary or view.get("review_reads", ()), MIN_SINGLE)
        if reading:
            code, score = reading
            sources[code].append((view["camera"], [view["file"]], {view["time_s"]}, score))

    # 跨机位混合叠加不能替代独立机位。原图和包含它的合读也不能相互印证。
    for group, cams, times in groups:
        if len(cams) != 1:
            continue
        reading = _reading(group["reads"], MIN_STACK)
        if reading:
            code, score = reading
            sources[code].append((next(iter(cams)), group["files"], times, score))

    options = {}
    for code, entries in sources.items():
        if car["votes"].get(code, 0) < max(car["votes"].values(), default=0):
            continue
        best = ()
        for (cam, files, times, score), (other, paths, ticks, value) in combinations(entries, 2):
            if cam == other or not times.isdisjoint(ticks) or not set(files).isdisjoint(paths):
                continue
            if min(len(files), len(paths)) != 1 or max(score, value) < .90:
                continue
            rank = (len(files) == len(paths) == 1, score + value)
            if min(score, value) >= .80 and rank > best:
                best = rank
                options[code] = [dict(camera=cam, files=list(files), score=score),
                                 dict(camera=other, files=list(paths), score=value)]
    if not options:
        evidence = _roof_and_door(car, views)
        if evidence:
            options[car["candidate"]] = evidence
    return options


def _six_frame_check(groups, code):
    """两台相机各三帧及对应六帧都必须双重读出唯一同号。"""
    triples, combined = [], []
    for g, cams, times in groups:
        scores = {r.get("variant"): r["score"] for r in g["reads"] if r["text"] == code}
        if len(scores) < 2 or min(scores.values()) < SINGLE_VOTE_STACK_MIN:
            continue
        entry = dict(camera="+".join(sorted(map(str, cams))), files=g["files"], score=max(scores.values()))
        if len(times) == 3 and len(cams) == 1 and entry["score"] >= .90:
            triples.append(entry)
        if len(times) == 6 and len(cams) == 2 and entry["score"] >= .95:
            combined.append(entry)
    for a, b in combinations(triples, 2):
        for group in combined:
            if a["camera"] != b["camera"] and set(a["files"] + b["files"]) == set(group["files"]):
                return [a, b, group]


def _edge_check(car, views, code):
    """左缘残行只核对另一机位完整单帧，绝不把残行拼成编号。"""
    if set(car["votes"]) != {code}:
        return
    for edge in car["observations"]:
        if edge.get("clipped") != "left" or edge.get("camera") is None or not edge.get("file"):
            continue
        tail = max((r["score"] for r in edge.get("review_reads", ())
                    if r["variant"] == "左缘尾号复读" and r["text"] == code[1:]), default=0.)
        if tail < .90:
            continue
        for v in views:
            if any(v[k] == edge[k] for k in ("camera", "file", "time_s")):
                continue
            full = _reading(v["reads"], MIN_SINGLE)
            if full and full[0] == code and full[1] >= .85:
                return [dict(camera=v["camera"], files=[v["file"]], score=full[1]),
                        dict(camera=edge["camera"], files=[edge["file"]], score=tail, tail=True)]


def _last_evidence(car, code):
    """五车已确认时复核余车。必须确有本车完整读数，不能凭缺号补齐。"""
    if any(k != code and n >= 2 for k, n in car["votes"].items()):
        return
    views, groups = _sources(car)
    if any(r["text"] in config.STICKER_IDS and r["text"] != code and r["score"] >= .90
           for group, _, _ in groups for r in group["reads"]):
        return
    if not car["votes"]:
        evidence = _six_frame_check(groups, code)
        if evidence:
            return "两机位各三帧及六帧合读均吻合", evidence
    edge = _edge_check(car, views, code)
    if edge:
        return "本车整号与另一机位的左缘尾号吻合", edge
    for group, cams, times in groups:
        scores = {r.get("variant"): r["score"] for r in group["reads"]
                  if r["text"] == code and r["score"] >= SINGLE_VOTE_STACK_MIN}
        if len(scores) < 2 or max(scores.values()) < .90:
            continue
        for v in views:
            files = group["files"]
            # 合读可包含单帧，但此时只算稳定性核对，要求至少三张不同原图、两个机位。
            if len(cams | {v["camera"]}) < 2 or len(times | {v["time_s"]}) < 3:
                continue
            if (v["file"] in files) != (v["time_s"] in times):
                continue
            match = max((r["score"] for r in [*v["reads"], *v.get("review_reads", ())]
                         if r["text"] == code and r.get("variant") != "尾部"), default=0.)
            if match >= MIN_SINGLE:
                evidence = [dict(camera=v["camera"], files=[v["file"]], score=match),
                            dict(camera="+".join(sorted(map(str, cams))), files=files, score=max(scores.values()))]
                return "本车完整读数和两种合读均吻合", evidence


def reconcile(cars):
    """只恢复在所有可行配对中都相同的编号。无独立证据时即使只缺一个号也不填。"""
    if len(cars) != len(config.STICKER_IDS) or any(c.get("coarse") for c in cars):
        return
    known = [c["report_id"] for c in cars if c["report_id"]]
    if len(set(known)) != len(known) or not set(known) <= config.STICKER_IDS:
        return
    available = config.STICKER_IDS.difference(known)
    pending = []
    for car in cars:
        if car["report_id"]:
            continue
        options = _options(car)
        if available.intersection(options):
            pending.append((car, options))
    # 最多 720 种排列。保留匹配数量最多的所有方案，冲突不能拖累无关车辆。
    matches = []
    best = -1
    for order in permutations(sorted(available), len(pending)):
        match = [code if code in options else None for code, (_, options) in zip(order, pending)]
        count = sum(code is not None for code in match)
        if count > best:
            best, matches = count, []
        if count == best:
            matches.append(match)
    for (car, options), column in zip(pending, zip(*matches)):
        if column[0] and len(set(column)) == 1:
            code = column[0]
            car["assignment"] = dict(previous=car["id_reason"], evidence=options[code])
            reason = ("车顶整号与另一机位车门尾号一致" if options[code][1].get("tail")
                      else "不同机位独立读到同号")
            car.update(report_id=code, id_reason=reason + "，六车配对中该车编号唯一")
    unresolved = [c for c in cars if not c["report_id"]]
    if len(unresolved) == 1:
        car = unresolved[0]
        code, = config.STICKER_IDS.difference(c["report_id"] for c in cars)
        checked = _last_evidence(car, code)
        if checked:
            reason, evidence = checked
            car["assignment"] = dict(previous=car["id_reason"], evidence=evidence)
            car.update(report_id=code, id_reason="其余五车已确认，" + reason)
