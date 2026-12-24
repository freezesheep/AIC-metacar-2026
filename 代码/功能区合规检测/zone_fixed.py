"""将本轮各相机的锥桶、水马接地点融合到地图。只使用当前及历史观测。"""
from __future__ import annotations

import math
from statistics import median

# 长形水马从正侧面看时框底中心可落在不同端点。先宽松关联，再用较小半径核对。
# 两个半径均为观测误差门限（米），不能当作障碍物实际尺寸。
RADII = {"锥桶": (.85, .5), "水马": (1.6, .95)}
MIN_GAP_S = .12
MIN_SPAN_S = .4


def _center(votes):
    return tuple(median(v["xy"][axis] for v in votes) for axis in (0, 1))


def _separate(first, second):
    """同一相机同时看见两个分开的框时，不能仅凭距离近就合二为一。"""
    if not first or not second:
        return False
    x, y, w, h = first
    a, b, c, d = second
    return x+w <= a or a+c <= x or y+h <= b or b+d <= y


def _distant_copy(anchor, other, votes):
    """远景框底的微小偏差会放大深度误差。只把多帧视线指向唯一强定位的弱轨迹归并。"""
    if (not votes or anchor["kind"] != other["kind"] or anchor["votes"] < 2*other["votes"]
            or len(anchor["cameras"]) < 2 or len(other["cameras"]) > 1):
        return False
    limit, lateral = (1.3, .30) if anchor["kind"] == "锥桶" else (2.1, .65)
    if math.dist(anchor["xy"], other["xy"]) > limit:
        return False
    hits = 0
    for vote in votes:
        origin = vote["camera_xy"]
        if not isinstance(origin, (tuple, list)) or len(origin) != 2:
            continue
        dx, dy = (a-b for a, b in zip(vote["xy"], origin))
        distance = math.hypot(dx, dy)
        x, y = (a-b for a, b in zip(anchor["xy"], origin))
        if distance >= 8. and abs(dx*y-dy*x) <= lateral*distance:
            hits += 1
    return hits*3 >= len(votes)*2


class FixedMap:
    def __init__(self):
        self._tracks: list[dict] = []
        self._seen = set()
        self._separate_pairs = set()

    def update(self, t: float, rows) -> None:
        """输入同一时刻的四路候选。每个目标在同一时刻只计一票。"""
        if not isinstance(t, (int, float)) or not math.isfinite(t):
            return
        pending: dict[int, dict[str, dict]] = {}
        images = set()
        for row in rows:
            kind, xy = row.get("kind"), row.get("foot_xy")
            if (kind not in RADII or row.get("clipped") or not isinstance(xy, (tuple, list))
                    or len(xy) != 2 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in xy)):
                continue
            camera = str(row.get("camera_id", ""))
            source = row.get("sha256") or row.get("file")
            if source:
                if (camera, source) in self._seen:
                    continue
                images.add((camera, source))
            matches: list[tuple[float, int]] = []
            for i, track in enumerate(self._tracks):
                prior = pending.get(i, {}).get(camera, {})
                if track["kind"] == kind and not _separate(prior.get("box"), row.get("box")):
                    matches.append((math.dist(track["xy"], xy), i))
            distance, i = min(matches, default=(math.inf, -1))
            if distance > RADII[kind][0]:
                i = len(self._tracks)
                self._tracks.append(dict(kind=kind, xy=tuple(xy), votes=[]))
            # 保存同帧分开的实物证据，后续即使一侧长时间不可见也不合并。
            for j, others in pending.items():
                if j != i and _separate(others.get(camera, {}).get("box"), row.get("box")):
                    self._separate_pairs.add(frozenset((i, j)))
            pending.setdefault(i, {})[camera] = row
        self._seen.update(images)
        for i, views in pending.items():
            track = self._tracks[i]
            votes = track["votes"]
            if votes and t-votes[-1]["time_s"] < MIN_GAP_S:
                continue
            point = tuple(median(r["foot_xy"][k] for r in views.values()) for k in (0, 1))
            best = max(views.values(), key=lambda r: (r.get("box") or (0, 0, 0, 0))[3])
            votes.append(dict(time_s=t, xy=point, cameras=tuple(views), file=best.get("file"),
                              camera_xy=best.get("camera_xy")))
            track["xy"] = _center(votes)

    def results(self) -> list[dict]:
        """至少三次独立定位。xy 是接地点的稳健估计，spread_m 是到该点的中位距离。"""
        result, evidence = {}, {}
        for i, track in enumerate(self._tracks):
            kind = track["kind"]
            votes = [v for v in track["votes"] if math.dist(v["xy"], track["xy"]) <= RADII[kind][1]]
            if len(votes) < 3 or votes[-1]["time_s"]-votes[0]["time_s"] < MIN_SPAN_S:
                continue
            xy = _center(votes)
            errors = [math.dist(v["xy"], xy) for v in votes]
            nearest = votes[errors.index(min(errors))]
            evidence[i] = votes
            result[i] = dict(id=f"F{i+1:02d}", kind=kind, xy=[round(x, 3) for x in xy],
                             votes=len(votes), first_s=votes[0]["time_s"], last_s=votes[-1]["time_s"],
                             spread_m=round(median(errors), 3), file=nearest["file"],
                             cameras=sorted({cam for v in votes for cam in v["cameras"] if cam}))
        # 不销毁原始轨迹。新视角证实是两个物体时，下一帧恢复独立输出。
        proposed = {}
        for i, other in result.items():
            matches = [j for j, anchor in result.items() if i != j
                       and frozenset((i, j)) not in self._separate_pairs
                       and _distant_copy(anchor, other, evidence[i])]
            if len(matches) == 1:
                proposed[i] = matches[0]
        merged = set()
        for i, anchor in proposed.items():
            if any(k == anchor and frozenset((i, j)) in self._separate_pairs
                   for j, k in proposed.items() if i != j):
                continue
            result[anchor].setdefault("merged_ids", []).append(result[i]["id"])
            merged.add(i)
        return [r for i, r in result.items() if i not in merged]
