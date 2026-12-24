"""同一轮内按采样时间做地面定位和银车跟踪。巡检后台和离线复核共用。"""
from __future__ import annotations

import math
from statistics import median

from zone_barriers import barrier_boxes
from zone_fixed import FixedMap
from zone_projection import View
from zone_silver import silver_boxes

FUSE_M = 3.35       # 相机交叠区同车的框底深度偏差
LOST_S = .95        # 超时重新建段，不根据颜色跨长时间认车
HOLD_S = .70        # 仅短时发布带年龄的预测，不写入观测点
WINDOW_S = 1.55     # 局部速度估计窗口
MATCH_S = 2.25      # 仅停车名单回查短缺口，不延长避障使用的 HOLD_S


def candidates(frame, spec, pose):
    """固定障碍物取接地点，银车另估计车心。截断框仅保留图像证据。"""
    boxes = barrier_boxes(frame) + [("银色车", box) for box in silver_boxes(frame)]
    if not boxes:
        return []
    try:
        view = View(spec, pose)
    except (TypeError, KeyError, IndexError, ValueError):
        view = None
    height, width = frame.shape[:2]
    found = []
    for kind, box in boxes:
        x, y, w, h = box
        clipped = x <= 0 or x+w >= width or y+h >= height
        hit = view.ground_contact(box) if view and not clipped else None
        foot = (view.origin[:2]+hit[0]).round(3).tolist() if hit is not None else None
        car = view.locate({"box": box}) if foot and kind == "银色车" else None
        found.append(dict(kind=kind, box=box, clipped=clipped, foot_xy=foot,
                          center_xy=car["xy"] if car else None))
        if foot and kind != "银色车":
            found[-1]["camera_xy"] = view.origin[:2].round(3).tolist()
    return found


def _fuse(rows):
    """同机位分开的目标不合并。只融合不同机位两两接近的中心。"""
    groups = []
    for row in sorted(rows, key=lambda o: (o["camera_id"], o["center_xy"])):
        choices = [(max(math.dist(row["center_xy"], other["center_xy"]) for other in group), i)
                   for i, group in enumerate(groups)
                   if all(other["camera_id"] != row["camera_id"] for other in group)]
        distance, index = min(choices, default=(math.inf, -1))
        if distance > FUSE_M:
            groups.append([row])
        else:
            groups[index].append(row)
    for group in groups:
        xy = [round(median(o["center_xy"][k] for o in group), 3) for k in (0, 1)]
        yield xy, group


def _motion(points):
    """仅用当前及之前的定位，取跨帧速度的中位数以减少单帧深度跳变。"""
    now = points[-1]["time_s"]
    window = [p for p in points if now-p["time_s"] <= WINDOW_S]
    # 远处车身刚与背景分离时，框底容易跳动。首两步出现钝角折返，
    # 暂不使用最早一点测速，避免用一次横向跳变认定行驶方向。
    if len(window) >= 3:
        a, b, c = (p["xy"] for p in window[:3])
        if sum((b[k]-a[k])*(c[k]-b[k]) for k in (0, 1)) < 0:
            window = window[1:]
    span = now-window[0]["time_s"]
    if len(window) < 3 or span < .45:
        return None, None, "uncertain"
    pairs = [(a["xy"], b["xy"], b["time_s"]-a["time_s"])
             for i, a in enumerate(window) for b in window[i+1:]
             if b["time_s"]-a["time_s"] >= max(.2, .6*span)]
    velocity = [round(median((b[k]-a[k])/dt for a, b, dt in pairs), 3) for k in (0, 1)]
    speed = round(math.hypot(*velocity), 3)
    start, end = window[0]["xy"], window[-1]["xy"]
    shift = math.dist(start, end)
    # 单次跳点不能作为运动证据。至少两步沿速度方向前进。
    steps = [(a["xy"], b["xy"], b["time_s"]-a["time_s"]) for a, b in zip(window, window[1:])]
    travel = sum(math.dist(a, b) for a, b, _ in steps)
    forward = sum(sum((b[k]-a[k])*velocity[k] for k in (0, 1)) > dt*speed for a, b, dt in steps)
    state = "uncertain"
    if 1.5 <= speed <= 14 and shift >= max(1.8, .65*travel) and forward >= 2:
        state = "moving"
    elif span >= .9 and speed <= .6 and max(math.dist(p["xy"], start) for p in window) < 1.1:
        state = "stationary"
    return velocity, speed, state


def _predict(point, dt):
    if point["state"] != "moving":
        return point["xy"]
    return [round(x+v*dt, 3) for x, v in zip(point["xy"], point["velocity"])]


class ObstacleTracker:
    def __init__(self):
        self.fixed = FixedMap()
        self.tracks: list[dict] = []
        self.current = ()
        self._seen = set()
        self._time = -math.inf

    def _assign(self, t, detections) -> dict[int, dict]:
        """预测残差最小的配对优先，每个目标在同一时刻至多使用一次。"""
        costs = []
        for i, track in enumerate(self.tracks):
            last = track["points"][-1]
            dt = t-last["time_s"]
            if dt > LOST_S:
                continue
            predicted = _predict(last, dt)
            gate = 2.2+3.1*dt if last["state"] == "moving" else 1.4+12*dt
            for j, (xy, _) in enumerate(detections):
                error = math.dist(xy, predicted)
                if error <= gate and math.dist(xy, last["xy"]) <= 1.4+12*dt:
                    costs.append((error, i, j))
        used, matches = set(), {}
        for _, i, j in sorted(costs):
            if i not in used and j not in matches:
                matches[j] = self.tracks[i]
                used.add(i)
        return matches

    def update(self, t, rows):
        """每组时间戳更新一次。丢帧、截断和已处理图像都不能给轨迹增加观测。"""
        if not isinstance(t, (float, int)) or not math.isfinite(t) or t <= self._time:
            return
        self._time = t
        self.fixed.update(t, rows)
        silver, seen = [], set()
        for row in rows:
            if row["kind"] != "银色车" or row["clipped"]:
                continue
            key = (row["camera_id"], row.get("sha256") or row["file"])
            xy = row.get("center_xy")
            if key not in self._seen and xy and all(map(math.isfinite, xy)):
                seen.add(key)
                silver.append(row)
        self._seen.update(seen)
        detections = list(_fuse(silver))
        matches = self._assign(t, detections)
        for j, (xy, group) in enumerate(detections):
            track: dict
            if j in matches:
                track = matches[j]
            else:
                track = dict(id=f"S{len(self.tracks)+1:02d}", first_s=t, first_moving_s=None,
                             state="uncertain", points=[])
                self.tracks.append(track)
            p: dict = dict(time_s=t, xy=xy, files=[o["file"] for o in group],
                           cameras=[o["camera_id"] for o in group], boxes=[o["box"] for o in group])
            points: list[dict] = track["points"]
            points.append(p)
            p["velocity"], p["speed_mps"], p["state"] = _motion(points)
            track["last_s"] = t
            if p["state"] == "moving" and track["first_moving_s"] is None:
                track["first_moving_s"] = t
            track["state"] = "moving" if track["first_moving_s"] is not None else p["state"]
        self.current = tuple(self._snapshot(t))

    def _snapshot(self, t):
        for track in self.tracks:
            p = track["points"][-1]
            age = t-p["time_s"]
            if not age or (age <= HOLD_S and p["state"] == "moving"):
                yield dict(id=track["id"], time_s=t, xy=_predict(p, age), age_s=round(age, 3),
                           predicted=age > 0, state=p["state"], velocity=p["velocity"], speed_mps=p["speed_mps"])

    def moving_boxes(self, *, include_tail=False):
        """只用实际观测框。终点复核时可包含运动段末尾短暂遮挡的同向银车。"""
        boxes = {}
        for track in self.tracks:
            if track["state"] != "moving":
                continue
            confirmed = math.inf
            for point in reversed(track["points"]):
                if point["state"] == "moving":
                    confirmed = point["time_s"]
                if point["state"] == "stationary":
                    confirmed = math.inf
                if confirmed-point["time_s"] > WINDOW_S:
                    continue
                for file, box in zip(point["files"], point["boxes"]):
                    boxes.setdefault(file, []).append(box)
            if include_tail:
                last = None
                for point in track["points"]:
                    if point["state"] != "uncertain":
                        last = point if point["state"] == "moving" else None
                        continue
                    if last is None or point["time_s"]-last["time_s"] > .45:
                        continue
                    v = point["velocity"]
                    if not v or math.hypot(*v) < 1.5:
                        continue
                    u = last["velocity"]
                    if sum(a*b for a, b in zip(u, v)) < .85*math.hypot(*u)*math.hypot(*v):
                        continue
                    for file, box in zip(point["files"], point["boxes"]):
                        if box not in boxes.get(file, ()):
                            boxes.setdefault(file, []).append(box)
        return boxes

    def moving_fragments(self, tracks):
        """仅在核对停车名单时跨候选关联漏检的银车，不延长控制端预测或写入运动轨迹。"""
        if not any(t["state"] == "moving" for t in self.tracks):
            return set()
        samples = []
        for rows in tracks:
            if any(r.get("sticker_id") or r.get("conflicts") or r.get("sticker_color")
                   or r.get("vehicle_type") == "三轮车" for r in rows):
                continue
            # 同一位置持续可见时优先保留，避免银车经过停放车辆时带走共线的车身框。
            if any(.7 <= b["time_s"]-a["time_s"] <= MATCH_S and math.dist(a["xy"], b["xy"]) < 1.5
                   for a in rows for b in rows):
                continue
            samples.extend(r for r in rows if r.get("box") and r.get("file") and r.get("camera_id") is not None
                           and not r.get("number_only") and not r.get("number_box")
                           and r.get("color") in (None, "蓝色"))

        matches = set()
        for track in self.tracks:
            for p in track["points"]:
                if p["state"] != "moving":
                    continue
                v = p["velocity"]
                speed = math.hypot(*v)
                # 只查已确认运动段附近。仅仅靠近预测点不够，还需同相机两帧
                # 独立的车身框沿相同方向移动，且实测位移与银车速度相符。
                near = [r for r in samples if abs(r["time_s"]-p["time_s"]) <= MATCH_S
                        and math.dist(r["xy"], _predict(p, r["time_s"]-p["time_s"])) <= 1.8]
                for a in near:
                    for b in near:
                        dt = b["time_s"]-a["time_s"]
                        if (not .12 <= dt <= LOST_S or a["camera_id"] != b["camera_id"]
                                or (a.get("sha256") or a["file"]) == (b.get("sha256") or b["file"])):
                            continue
                        step = [y-x for x, y in zip(a["xy"], b["xy"])]
                        distance = math.hypot(*step)
                        if (max(1., .55*speed*dt) <= distance <= 1.65*speed*dt
                                and sum(d*u for d, u in zip(step, v)) >= .85*speed*distance):
                            for row in (a, b):
                                if not row.get("tags"):
                                    matches.add((row["file"], tuple(row["box"])))
        return matches

    def leading_fragment(self, rows):
        """远处整车检测可能比银车分类早几帧。仅回查紧邻且同向移动的无号短片段。"""
        if (not 2 <= len(rows) <= 4 or rows[-1]["time_s"]-rows[0]["time_s"] < .12
                or any(r.get("tags") or r.get("sticker_id") or r.get("sticker_color")
                       or r.get("vehicle_type") != "小轿车" for r in rows)):
            return False
        step = [b-a for a, b in zip(rows[0]["xy"], rows[-1]["xy"])]
        if math.hypot(*step) < 1.2:
            return False
        for track in self.tracks:
            start = track["points"][0]
            if (track["first_moving_s"] is None or track["first_moving_s"]-start["time_s"] > 1.2
                    or not 0 < start["time_s"]-rows[-1]["time_s"] <= .45
                    or start["time_s"]-rows[0]["time_s"] > .8
                    or any(r.get("camera_id") not in start["cameras"] for r in rows)):
                continue
            v = next(p["velocity"] for p in track["points"] if p["state"] == "moving")
            if sum(a*b for a, b in zip(step, v)) < .8*math.hypot(*step)*math.hypot(*v):
                continue
            if all(math.dist(r["xy"], [x+u*(r["time_s"]-start["time_s"])
                                      for x, u in zip(start["xy"], v)]) < 1.35 for r in rows):
                return True
        return False
