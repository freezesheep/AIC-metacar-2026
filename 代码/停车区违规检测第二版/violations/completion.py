"""仅决定是否可以缩短巡检。绝不改写违停判定、占用地图或平台名单。"""
import math


def unassigned_stationary(tracks, cars):
    """已有完整静止观测、尚未进入整场车档的目标。异步控制端也用此条件。"""
    return [o["xy_m"] for o in tracks
            if o["label"] == "vehicle" and o.get("motion") == "stationary"
            and o.get("confirmed") and not o.get("partial")
            and max(o.get("missed_s", 0.), o.get("last_full_age_s", 0.)) <= .001
            and o.get("sigma_m", math.inf) <= 1.15
            and all(math.dist(o["xy_m"], c["center"]) > 2.25 for c in cars)]


def inventory(cars, pool):
    """编号池是本场应出现的全部贴纸。只允许一辆车用唯一剩余号，不用弱匹配凑数。"""
    remaining = set(pool)
    if not pool or len(cars) != len(pool) or len(remaining) != len(pool):
        return None, "inventory"
    if len({c["mark"] for c in cars}) != len(cars):
        return None, "conflict"
    missing = []
    for car in cars:
        code = car.get("report_id")
        if car.get("conflict") or (code is not None and code not in remaining):
            return None, "conflict"
        if code is None:
            missing.append(car)
        else:
            remaining.remove(code)
    if len(missing) > 1 or (missing and len(pool) == 1):
        return None, "unread"
    last = next(iter(remaining), None)
    if missing:
        # 不要求缺号车另有完整读数，但有矛盾证据时不能用排除法掩盖。
        other = set(missing[0].get("exclusion_support", ())) - remaining
        if other or set(missing[0].get("votes", {})) - remaining:
            return None, "conflict"
    key = tuple(sorted((c["mark"], c.get("report_id") or last) for c in cars))
    return key, "exclusion" if missing else "direct"


class Completion:
    """编号齐全即请求靠停。视野与新目标只影响安全复核，不因单帧波动绕回巡检。"""
    def __init__(self, pool):
        self.pool = pool
        self.key = None
        self.fresh = {}
        self.stopping = False
        self.status = {}

    def review(self, frame, perception, cars):
        self.key, source = inventory(cars, self.pool)
        self.stopping = self.key is not None
        now = frame.now
        if not perception.get("warnings"):
            for cam in perception.get("fresh_cameras", ()):
                self.fresh[str(cam)] = now
            for cam, stamp in perception.get("camera_time_s", {}).items():
                if math.isfinite(stamp) and stamp <= now:
                    self.fresh[str(cam)] = max(stamp, self.fresh.get(str(cam), -math.inf))
        reason = source
        if self.stopping:
            reason = "identified"
            if perception.get("warnings") or any(
                    not 0. <= now-self.fresh.get(k, -math.inf) <= .65 for k in "0123"):
                reason = "rechecking"
            elif unassigned_stationary(perception["tracks"], cars):
                reason = "new_vehicle"
        self.status = dict(reason=reason, expected=len(self.pool), registered=len(cars),
                           direct=len({c.get("report_id") for c in cars
                                       if c.get("report_id") in self.pool and not c.get("conflict")}),
                           source=source if self.stopping else None,
                           eligible=reason=="identified")

    def validate(self, cars, report):
        # 异步终读可能推翻原编号，按逐车对应关系核对，不锁死减速期间的违规判定。
        key, _ = inventory(cars, self.pool)
        if not key or key != self.key:
            self.stopping = False
            self.status = dict(self.status, eligible=False, reason="changed")
            return False
        assigned = tuple((r["mark"], r["code"]) for r in report["assignments"])
        return (self.status.get("eligible") and report["ready"] and assigned == key
                and not report["matched_ids"] and not report["guessed_ids"]
                and not report["duplicate_ids"])
