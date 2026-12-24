"""只构造数据，不连接平台。空列表代表最终答案，调用者须先确认巡检有效。"""

import math
from collections import defaultdict
from itertools import permutations

from metacar import ParkingResult, VLAExtensionOutput

import config
from perception.settings import CAR_WIDTH


def exclusion(cars, stats):
    """剩余车辆全部明确违规时，名单唯一，逐车对应关系可以仍然未知。"""
    if (len(cars) != len(config.STICKER_IDS) or stats.get("bad_images", 1) or len(stats.get("cameras", ())) < 4
            or any(c.get("coarse") or c.get("footprint_source") != "silhouettes" for c in cars)):
        return None
    if any(math.dist(c["center"], other["center"]) <= CAR_WIDTH
           for i, c in enumerate(cars) for other in cars[:i]):
        return None
    known = [c["report_id"] for c in cars if c["report_id"]]
    missing = [c for c in cars if not c["report_id"]]
    if (not known or not missing or len(set(known)) != len(known)
            or not set(known) <= config.STICKER_IDS):
        return None
    remaining = config.STICKER_IDS.difference(known)
    for car in missing:
        # 未定号车辆跨越正常与违规两组时，不能确定哪些编号该提交。
        if car["status"] != "violation" or car["zone"] == "待确认":
            return None
        claims = set(car["votes"]) | set(car["stack_scores"])
        if claims.intersection(known):
            return None
    return dict(identified={c["mark"]: c["report_id"] for c in cars if c["report_id"]},
                direct_ids=sorted(c["report_id"] for c in cars
                                  if c["report_id"] and c["status"] == "violation"),
                unresolved_marks=[c["mark"] for c in missing], inferred_ids=sorted(remaining))


def _support(car):
    """仅用于补齐名单。同一文件或时刻的多种读法对同一编号只取最高分。"""
    tails = {code[1:]: code for code in config.STICKER_IDS}
    by_code, times = defaultdict(dict), {}
    for v in car.get("observations", ()):
        t = v.get("time_s")
        if v.get("file"):
            t = times.setdefault(v["file"], t)
        for r in (*v.get("reads", ()), *v.get("review_reads", ())):
            code, weight = r["text"], r["score"]
            if not 0 < weight <= 1:
                continue
            if r.get("variant") in ("尾部", "左缘尾号复读") and v.get("clipped") in (None, "left"):
                # 只认独立裁出的精确尾号，不截取非法整串中的数字。
                code = tails.get(code)
                weight *= .5
            elif v.get("clipped"):
                continue
            if code in config.STICKER_IDS:
                scores = by_code[code]
                scores[t] = max(scores.get(t, 0.), weight)
    weights = {code: round(sum(values.values()), 5) for code, values in by_code.items()}
    # 叠加读数与原图共用来源，不能叠加计票。
    for code, score in car.get("stack_scores", {}).items():
        if code in config.STICKER_IDS and 0 < score <= 1:
            weights[code] = max(weights.get(code, 0.), score)
    return weights


def complete_ids(cars, stats):
    """按已判违规的静止目标数生成名单，单车复核结果保持原样。"""
    pool = config.STICKER_IDS
    violations = [c for c in cars if not c.get("coarse") and c["status"] == "violation"]
    direct, pending = set(), []
    for car in violations:
        code = car.get("report_id")
        if code in pool and code not in direct:
            direct.add(code)
        else:
            pending.append(car)
    if not pending:
        return sorted(direct), None, None
    proof = exclusion(cars, stats)
    if proof:
        return sorted(direct.union(proof["inferred_ids"])), proof, None

    # 先保留逐车确认的编号。未定号的非违规车辆也参与匹配，避免占用它们的强候选。
    others = [c for c in cars if not c.get("coarse") and c["status"] != "violation"]
    reserved = {c.get("report_id") for c in others} & pool
    available = pool - direct
    need = min(len(pending), len(available))
    if len(available - reserved) >= need:
        available -= reserved
    rows = pending[:need] + [c for c in others if c.get("report_id") not in pool]
    weights = [_support(c) for c in rows[:len(available)]]
    # 六个编号最多 720 种排列。先避免占用已定号的非违规车辆，再最大化全局证据。
    best, chosen, common = None, (), set()
    for order in permutations(sorted(available), len(weights)):
        added = order[:need]
        total = sum(w.get(code, 0.) for w, code in zip(weights, order))
        rank = (-len(reserved.intersection(added)), round(total, 5))
        if best is None or rank > best:
            best, chosen, common = rank, added, set(added)
        elif rank == best:
            common.intersection_update(added)
    choices = []
    for car, code, scores in zip(pending, chosen, weights):
        # 无读数或多份同分名单时按编号顺序打破平局，单独标记猜选。
        guessed = code not in common or code not in scores or code in reserved
        choices.append(dict(mark=car["mark"], code=code, weights=scores, guessed=guessed))
    fallback = dict(violation_count=len(violations), direct_ids=sorted(direct), added_ids=sorted(chosen),
                    guessed_ids=sorted(c["code"] for c in choices if c["guessed"]), choices=choices)
    return sorted(direct.union(chosen)), None, fallback


def _unique(ids):
    if isinstance(ids, (str, bytes)) or ids is None:
        raise ValueError("贴纸编号应为字符串列表，不能用单个字符串或 None")
    result = set()
    for name in ids:
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ValueError("贴纸编号必须是无前后空白的非空字符串")
        result.add(name)
    return result


def make_payload(ids):
    requested = _unique(ids)
    allowed = sorted(requested & config.STICKER_IDS)
    if requested and not allowed:
        raise ValueError("没有合法的车辆编号，不能将无效读数当作空答案")
    return VLAExtensionOutput(
        parking_result=ParkingResult(violating_sticker_ids=allowed)
    )


def score(actual, submitted, elapsed, *, speeding=False, excessive_acceleration=False, collision=False):
    """按竞赛总规则离线估算。实测成绩以平台为准，三类通用扣分各记一次。"""
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("用时须为非负有限秒数")
    a, b = _unique(actual), _unique(submitted)
    hits = len(a & b)
    f1 = 2 * hits / (len(a) + len(b)) if a or b else 1.0
    bonus = max(0, math.floor(200 - elapsed))
    penalty = 50 * bool(speeding) + 50 * bool(excessive_acceleration) + 100 * bool(collision)
    return {
        "actual": len(a), "submitted": len(b), "correct": hits,
        "missed": sorted(a - b), "false_positives": sorted(b - a),
        "f1": f1, "base": 1000 * f1, "bonus": bonus, "penalty": penalty,
        "total": max(0, 1000 * f1 + bonus - penalty),
    }
