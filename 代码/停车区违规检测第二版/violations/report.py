"""停车区编号分配及单场单次提交。构建报告不依赖 SDK，不打开网络连接。"""
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
import math
from numbers import Real
import re
from threading import Lock

# 这是原任务的合法贴纸集合，非本轮违停名单。场景更换贴纸时由调用方提供新集合。
DEFAULT_IDS = tuple(f"B-{i:02d}" for i in range(1, 7))


def _pool(codes):
    codes = list(codes)
    if (not codes or any(not isinstance(x, str) or not re.fullmatch("[A-Z]-[0-9]{2}", x)
                         for x in codes) or len(set(codes)) != len(codes)):
        raise ValueError("合法编号池需要互异的贴纸编号，例如 B-01")
    return sorted(codes)


def _row(car, pool):
    mark, code = car["mark"], car.get("report_id")
    status = car["violation"]
    x, y = map(float, car["center"])
    if (not isinstance(mark, str) or not mark.strip() or not math.isfinite(x) or not math.isfinite(y)
            or (status is not None and not isinstance(status, bool))):
        raise ValueError("无效车辆观测")
    votes = {}
    for sticker, weight in car.get("votes", {}).items():
        if (sticker in pool and isinstance(weight, Real) and not isinstance(weight, bool)
                and weight > 0 and math.isfinite(weight * 10000.)):
            votes[sticker] = float(weight)
    return dict(mark=mark, center=[x, y], violation=status,
                report_id=code if isinstance(code, str) else None, votes=votes,
                ocr_conflict=bool(car.get("conflict", False)))


def _match(weights, forbidden=None):
    """矩形匈牙利算法。列数不少于行数，行与列一对一，返回总权重及所选列。"""
    n, m = len(weights), len(weights[0])
    u, v = [0]*(n+1), [0]*(m+1)
    owner, prev = [0]*(m+1), [0]*(m+1)
    for i in range(1, n+1):
        owner[0] = i
        j = 0
        slack = [math.inf]*(m+1)
        used = [False]*(m+1)
        while owner[j]:
            used[j] = True
            r = owner[j]
            delta = math.inf
            for c in range(1, m+1):
                if used[c]:
                    continue
                val = -weights[r-1][c-1] - u[r] - v[c]
                if (r-1, c-1) != forbidden and val < slack[c]:
                    slack[c], prev[c] = val, j
                if slack[c] < delta:
                    delta, next_j = slack[c], c
            if delta == math.inf:
                return None, []
            for c in range(m+1):
                if used[c]:
                    u[owner[c]] += delta
                    v[c] -= delta
                else:
                    slack[c] -= delta
            j = next_j
        while j:
            owner[j] = owner[prev[j]]
            j = prev[j]
    columns = [0]*n
    for j in range(1, m+1):
        if owner[j]:
            columns[owner[j]-1] = j-1
    return sum(weights[i][c] for i, c in enumerate(columns)), columns


def build_report(cars, *, pool=DEFAULT_IDS, allow_empty=False, identified=False):
    """逐车直接读数保持原样。排除法仅分配编号，不推断某辆车是否违规。

    allow_empty 用于完整覆盖。identified 用于全场编号已经逐车复核的收尾。
    """
    pool = _pool(pool)
    out = dict(ready=False, ids=[], violation_count=0, direct_ids=[], inferred_ids=[], matched_ids=[],
               guessed_ids=[], duplicate_ids=[], pending_marks=[], assignments=[],
               empty_confirmed=False, reason="")
    try:
        rows = sorted((_row(c, pool) for c in cars), key=lambda r: r["mark"])
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
        return dict(out, reason="车辆记录或判定无效")
    n = len(rows)
    if len({r["mark"] for r in rows}) != n:
        return dict(out, reason="同一车辆标记重复，需先合并轨迹")
    count = sum(r["violation"] is True for r in rows)
    claims = Counter(r["report_id"] for r in rows if r["report_id"] in pool)
    out.update(violation_count=count, assignments=rows,
               duplicate_ids=sorted(k for k, v in claims.items() if v > 1))
    for r in rows:
        code = r["report_id"]
        r.update(code=None, source="unassigned",
                 conflict=claims[code] > 1 or r["ocr_conflict"], guessed=False)
        if r["violation"] is True and (claims[code] != 1 or r["conflict"]):
            out["pending_marks"].append(r["mark"])
    if count > len(pool):
        return dict(out, reason="违规车辆数超出合法编号池，无法生成逐车唯一名单")

    if rows:
        # 以整数权重精确判平。先满足违规数量，再保留尽可能多的确认号，
        # 最后最大化所有车辆的读数支持。正常车辆也会占用它自己的候选编号。
        weights = [[round(r["votes"].get(k, 0.) * 10000) for k in pool] for r in rows]
        bonus = 1 + sum(max(w) for w in weights)
        for r, w in zip(rows, weights):
            for j, code in enumerate(pool):
                w[j] += bonus * ((n+1)*int(r["violation"] is True) + int(r["report_id"] == code))
            w.extend([0]*max(0, n-len(pool)))  # 额外观测仅允许非违规目标落到空列
        total, assigned = _match(weights)
        reserved = {r["report_id"] for r in rows if r["violation"] is not True}
        # 唯一缺号只取决于车档和其余直接读数。即使有一台车的停车边界不明确，
        # 已经读清的贴纸也会占用一个编号。保留缺号车的弱读数供复核。
        single = (n == len(pool) and len(claims) == n-1
                  and sum(r["report_id"] is None for r in rows) == 1
                  and all(r["report_id"] is None or not r["conflict"] for r in rows))
        # 多辆待报车均缺号时，只有符合更严格条件才能确定整组编号。
        exclusion = (n == len(pool) and claims and not any(r["conflict"] for r in rows)
                     and all(r["violation"] is not None and
                             (r["report_id"] in pool or
                              (r["report_id"] is None and r["violation"]
                               and not claims.keys() & r["votes"].keys()))
                             for r in rows))
        for i, (r, j) in enumerate(zip(rows, assigned)):
            if j >= len(pool):
                continue
            code = pool[j]
            last = single and r["report_id"] is None and code not in claims
            if (not last and r["violation"] is not True and code != r["report_id"]
                    and code not in r["votes"]):
                # 其余车辆仅用于排除候选号，绝不为没有证据的正常车辆虚构读数。
                continue
            if code == r["report_id"] and not r["conflict"]:
                source = "direct"
            elif last or exclusion:
                source = "exclusion"
            elif r["violation"] is True and code in reserved:
                source = "guess"
            elif code not in r["votes"] or _match(weights, forbidden=(i, j))[0] == total:
                source = "guess"
            else:
                source = "matched"
            r.update(code=code, source=source, guessed=(source == "guess"))
            if source == "exclusion":
                # 多辆车的集合可以确定，逐车映射仍可能不唯一。
                r["mapping_uncertain"] = len(out["pending_marks"]) > 1
            if r["violation"] is True:
                out["ids"].append(code)
                key = {"direct": "direct_ids", "exclusion": "inferred_ids",
                       "matched": "matched_ids", "guess": "guessed_ids"}
                if source in key:
                    out[key[source]].append(code)
        for key in ("ids", "direct_ids", "inferred_ids", "matched_ids", "guessed_ids"):
            out[key].sort()
    if count == 0:
        # 名单始终只包含已判违规的车。全编号收尾仍保留车位待判状态。
        complete_ids = (identified is True and len(rows) == len(pool)
                        and {r["code"] for r in rows} == set(pool)
                        and all(r["source"] in ("direct", "exclusion") and not r["conflict"] for r in rows))
        if not complete_ids and (allow_empty is not True or any(r["violation"] is None for r in rows)):
            return dict(out, reason="尚未确认全场零违规")
        out["empty_confirmed"] = True
    return dict(out, ready=True, reason="已生成名单")


class Submission:
    """每个场景新建实例。send 为真表示本帧已尝试携带答案发控制，调用方勿再发送。"""

    def __init__(self, *, pool=DEFAULT_IDS, scene=None):
        self.pool = _pool(pool)
        self.scene = scene
        self._identity = None
        self._last = None
        self._lock = Lock()
        self._closed = False
        self.attempted = False
        self.record = dict(state="not_sent", reason="等待完成巡检和驻车")

    def _prepare(self, msg, cmd, report, parked):
        from metacar import GearMode, ParkingResult, VLAExtensionOutput
        status, car = msg.scene_status, msg.main_vehicle
        scene = status.sub_scene_name
        identity = (scene, car.id)
        if (not isinstance(scene, str) or
                not re.search(r"(^|[^a-z])IllegalParkingDetection($|[^a-z])", scene, re.I)
                or self.scene not in (None, scene)
                or self._identity not in (None, identity)):
            self._closed = True
            raise ValueError("非停车区任务或场景已切换")
        self._identity = identity
        t, limit = float(status.used_time), float(status.time_limit)
        if not math.isfinite(t) or not math.isfinite(limit) or t < 0 or limit <= 0:
            raise ValueError("仿真时间或时限无效")
        if (self._last is not None and t < self._last) or t >= limit:
            self._closed = True
            raise ValueError("仿真计时回退或任务已超时")
        self._last = t
        if (parked is not True or car.gear != GearMode.PARKING or cmd.gear != GearMode.PARKING
                or not math.isfinite(car.speed) or abs(car.speed) > .05 or cmd.throttle != 0):
            raise ValueError("尚未确认安全驻车")
        if not isinstance(report, Mapping) or report.get("ready") is not True:
            raise ValueError("最终复核尚未就绪")
        ids = report["ids"]
        count = report["violation_count"]
        if (not isinstance(ids, list) or type(count) is not int or len(ids) != count
                or any(k not in self.pool for k in ids) or len(set(ids)) != count
                or (not ids and report.get("empty_confirmed") is not True)):
            raise ValueError("名单无效或与违规车辆数量不符")
        ids = sorted(ids)
        if "assignments" in report:
            assigned = [row["code"] for row in report["assignments"] if row["violation"] is True]
            if sorted(assigned) != ids:
                raise ValueError("逐车复核与最终名单不一致")
        payload = VLAExtensionOutput(parking_result=ParkingResult(violating_sticker_ids=ids))
        self.record = dict(state="sending", scene=scene, time_s=t, remaining_s=limit-t,
                           ids=ids, violation_count=count, report=deepcopy(report),
                           payload=payload.model_dump(mode="json", by_alias=True, exclude_none=True))
        return payload

    def send(self, api, msg, cmd, report, *, parked):
        """未得到 SDK 确认时无法判断对端是否收到。调用异常也不重试。"""
        with self._lock:
            if self.attempted or self._closed:
                return False
            try:
                payload = self._prepare(msg, cmd, report, parked)
            except (KeyError, TypeError, AttributeError, ValueError, OverflowError, ImportError) as exc:
                self.record = dict(state="not_sent", reason=str(exc))
                return False
            self.attempted = True
        try:
            api.set_vehicle_control(cmd, vla_extension=payload)
        except Exception as exc:
            self.record.update(state="delivery_unknown", reason=repr(exc)[:256])
        else:
            self.record.update(state="sent")
        return True
