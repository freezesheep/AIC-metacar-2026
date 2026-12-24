"""巡检证据。只在同一次巡检内关联多帧车辆，不生成违规名单。"""
from __future__ import annotations

import math
from collections import Counter
from statistics import median

import cv2
import numpy as np

from zone_appearance import classify
from zone_projection import View, zone_for
from zone_tracking import LOST_S, WINDOW_S, ObstacleTracker, candidates
from zone_vehicles import detect_vehicles

MAX_RANGE_M = 17.
JOIN_M = 2.25
MIN_GAP_S = .12
DRIFT_ISSUE = "位置变化较大，需排查移动车或错误关联"
SHORT_TRACK_ISSUE = "观察时长不足"


def center(rows):
    return [round(median(r["xy"][i] for r in rows), 3) for i in (0, 1)]


def close_views(rows):
    """近景已持续出现时，按近景定车心，避免早期低分辨率的投影长期影响制动。"""
    near = [r for r in rows if r.get("distance_m", 0.) <= 10.]
    if len(near) >= 4 and near[-1]["time_s"]-near[0]["time_s"] >= .3:
        return near
    return rows


def across_ray(row, xy):
    """目标投影与历史中心在相机视线垂直方向的偏差。"""
    if row.get("ray") is None:
        return math.inf
    dx, dy = row["ray"]
    return abs(dx*(xy[1]-row["xy"][1]) - dy*(xy[0]-row["xy"][0]))


def handoff(track, row, xy):
    """仅在远处两相机交接或同机位连续追踪时，补偿车底像素跳变。"""
    if math.dist(row["xy"], xy) >= 2.9 or row.get("distance_m", 0.) < 13:
        return False
    for prev in reversed(track[-6:]):
        dt = row["time_s"]-prev["time_s"]
        if dt > .75:
            break
        if prev.get("distance_m", 0.) < 13 or dt < 0:
            continue
        if any(row[k] and prev[k] and row[k] != prev[k] for k in ("vehicle_type", "color", "sticker_id")):
            continue
        step = math.dist(row["xy"], prev["xy"])
        if row.get("camera_id") == prev.get("camera_id"):
            if dt > 0 and step < .8:
                return True
        elif (step < 3. and across_ray(row, xy) < .8
              and row["vehicle_type"] and row["vehicle_type"] == prev["vehicle_type"]
              and row["color"] and row["color"] == prev["color"]):
            return True
    return False


def drifting(rows, xy):
    """近景优先。远车接地点偏一像素便可能偏移一米，按投影深度补偿误差。"""
    near = [r for r in rows if r.get("distance_m", 0.) <= 10.]

    def tolerance(row):
        distance = row.get("distance_m", 0.)
        # 已有独立的近景定位且远景方位吻合，允许沿视线方向约一像素的深度误差。
        if len(near) >= 6 and distance > 13 and across_ray(row, xy) < .8:
            return distance**2 / (124*1.91)
        return max(0., (distance**2-100.) / (124*1.91))

    def shifted(group):
        # 长轨迹取首尾各五帧，避免少数临近出画的后视投影主导位移。
        n = 5 if len(group) >= 20 else 3
        a, b = group[:n], group[-n:]
        # 两次远景估计均有量化误差。另对近景独立检查，仍拦截连续位移。
        error = math.hypot(median(map(tolerance, a)), median(map(tolerance, b)))
        return math.dist(center(a), center(b)) > 1.65 + error

    return (shifted(rows) or (len(near) >= 6 and shifted(near))
            or any(math.dist(r["xy"], xy) > 2.1 + tolerance(r) for r in rows))


def independent_count(rows):
    seen = set()
    last = -math.inf
    for row in sorted(rows, key=lambda r: r["time_s"]):
        if row["time_s"] - last >= MIN_GAP_S and row["sha256"] not in seen:
            last = row["time_s"]
            seen.add(row["sha256"])
    return len(seen)


def vote(rows, key):
    """同一时刻的多机位不重复加票，独立清晰证据出现冲突时保留待核。"""
    valid = [r for r in rows if r.get(key)]
    values = {r[key] for r in valid}
    return valid[0][key] if len(values) == 1 and independent_count(valid) >= 2 else None


def appearance_vote(rows):
    """只计独立时刻的清晰车身。单次反光或小框分类不能代替多帧证据。"""
    votes = Counter()
    seen = set()
    last = -math.inf
    for r in rows:
        if (r.get("appearance_score", 0.) < .7 or r.get("number_only")
                or r["sha256"] in seen or r["time_s"]-last < MIN_GAP_S):
            continue
        seen.add(r["sha256"])
        last = r["time_s"]
        votes[r["appearance"]] += 1
    if votes:
        label, count = votes.most_common(1)[0]
        if count >= 2 and count*3 >= 2*votes.total():
            return label
    return None


def allow_retake(rows, t):
    """控制低速补拍，不过滤行车避障、正常拍摄或终点判定用的观测。"""
    if any(r.get("sticker_id") or r.get("conflicts") for r in rows):
        return True
    bodies = [r for r in rows if not r.get("number_only")]
    if appearance_vote(bodies) == "银色车":
        return False
    if any(r.get("tags") or r.get("vehicle_type") == "三轮车" for r in bodies):
        return True
    # 无号无贴纸的小框须持续停在同一处。不能把几秒前驶过的银车位置逐个补拍。
    recent = [r for r in bodies if 0 <= t-r["time_s"] <= 2.]
    if independent_count(recent) < 3 or recent[-1]["time_s"]-recent[0]["time_s"] < .4:
        return False
    xy = center(recent)
    return independent_count([r for r in recent if math.dist(r["xy"], xy) < 1.]) >= 3


def expired_silver(rows, bodies, t):
    """银车短暂经过形成的车位只在近期有效。保留编号证据和确实持续停放的车身。"""
    if (t-bodies[-1]["time_s"] <= LOST_S
            or any(r.get("sticker_id") or r.get("conflicts") or r.get("sticker_color")
                   or r.get("vehicle_type") == "三轮车" for r in rows)
            or appearance_vote(bodies) != "银色车"):
        return False
    # 同一车道相隔很久再次来车不能合成持续停车。只核对最近一次连续可见的片段。
    start = len(bodies)-1
    while start and bodies[start]["time_s"]-bodies[start-1]["time_s"] <= LOST_S:
        start -= 1
    recent = bodies[start:]
    xy = center(recent)
    stable = [r for r in recent if math.dist(r["xy"], xy) <= .8]
    return independent_count(stable) < 3 or stable[-1]["time_s"]-stable[0]["time_s"] < .9


def _paint(rows):
    """远景仅有一次异色反光时，要求至少三次较近的车漆读数一致。"""
    color = vote(rows, "color")
    if color:
        return color
    painted = [r for r in rows if r.get("color")]
    closer = [r for r in painted if r.get("distance_m", 0.) <= 13.]
    if independent_count(closer) < 3:
        return None
    color = vote(closer, "color")
    other = [r for r in painted if r["color"] != color]
    if len(other) == 1 and other[0].get("distance_m", 0.) >= 15.:
        return color
    return None


def _body_type(rows):
    """只允许一次无贴纸、无车漆证据的远景误判让位于多张一致近照。"""
    kind = vote(rows, "vehicle_type")
    if kind:
        return kind
    close = [r for r in rows if r.get("vehicle_type") and r.get("distance_m", math.inf) <= 13.]
    kind = vote(close, "vehicle_type")
    if not kind or independent_count(close) < 3:
        return None
    other = [r for r in rows if r.get("vehicle_type") not in (None, kind)]
    if (len(other) == 1 and other[0].get("distance_m", 0.) >= 14.
            and not any(other[0].get(k) for k in ("color", "sticker_color", "sticker_id", "conflicts", "tags"))):
        return kind
    return None


def _stable_views(rows):
    """用完整车身确定停车位置。边缘车号不参与定位，少量错误投影不能拖动车心。"""
    xy = center(close_views(rows))
    good = [r for r in rows if math.dist(r["xy"], xy) < 1.8 and across_ray(r, xy) < .85]
    if (len(good) < .6*len(rows) or independent_count(good) < 8
            or good[-1]["time_s"]-good[0]["time_s"] < 2.
            or drifting(good, center(close_views(good)))):
        return []
    if len({r.get("camera_id") for r in good}) < 2:
        # 同一相机在主车移动后也能获得不同视角。必须有独立近照和足够的视差，
        # 驻车期间反复拍到的同一方向不能单独确认一个车位。
        if not _near_support(good) or not _rays_meet(good, center(close_views(good)), good):
            return []
    return good


def _near_support(rows):
    return independent_count([r for r in rows if r.get("distance_m", math.inf) < 13.]) >= 6


def _compatible(rows, other):
    for key in ("vehicle_type", "color", "sticker_color", "sticker_id"):
        left = {r[key] for r in rows if r.get(key)}
        right = {r[key] for r in other if r.get(key)}
        if left and right and left != right:
            return False
    return True


def _rays_meet(rows, xy, near):
    """用不同观测方位估计远车中心。近平行视线无法可靠确定深度。"""
    normals = np.array([[-r["ray"][1], r["ray"][0]] for r in rows])
    offsets = (normals * np.array([r["xy"] for r in rows])).sum(axis=1)
    point, _, rank, singular = np.linalg.lstsq(normals, offsets, rcond=None)
    return (rank == 2 and singular[1] >= .15*singular[0] and math.dist(point, xy) <= 1.2
            and median(across_ray(r, point) for r in near) < .85)


def _same_space(a, b):
    """同框检查在剔除投影误差前完成。这里核对两个稳定位置和双向视线。"""
    _, rows, extra = a
    _, other, more = b
    first, second = center(close_views(rows)), center(close_views(other))
    if math.dist(first, second) >= JOIN_M or not _compatible(rows+extra, other+more):
        return False
    if (median(across_ray(r, second) for r in rows) < .85
            and median(across_ray(r, first) for r in other) < .85):
        return True
    # 全远景的接地点有系统偏差，两机位拍到并不保证深度准确。用近景车位和
    # 至少两次同步拍摄复核，避免把相邻的真实车位合并。
    if min(r.get("distance_m", 0.) for r in rows) < 13:
        rows, other, extra, second = other, rows, more, first
    if (any(r.get("distance_m", 0.) < 13 or across_ray(r, second) >= .85 for r in rows)
            or any(r.get("sticker_id") or r.get("conflicts") or r.get("sticker_color") for r in rows+extra)
            or independent_count([r for r in other if r.get("distance_m", 0.) < 13]) < 2):
        return False
    synced = [r for r in rows if r.get("camera_id") is not None
              and any(o["time_s"] == r["time_s"] and o.get("camera_id") not in (None, r["camera_id"])
                      and math.dist(o["xy"], r["xy"]) < JOIN_M for o in other)]
    return independent_count(synced) >= 2 and _rays_meet(rows, second, other)


def _short_handoff(rows, near, more):
    """遮挡前后短暂拆出的远景须与同机位已核号车身在时间和画面中连续。"""
    if not vote(near+more, "sticker_id"):
        return False
    kind = vote(close_views(near), "vehicle_type")
    if not kind or any(r.get("vehicle_type") not in (None, kind) for r in rows):
        return False
    color = _paint(close_views(near))
    if any(r.get("color") not in (None, color) for r in rows):
        return False

    def adjacent(r, o):
        if (not r.get("box") or not o.get("box") or o.get("camera_id") != r["camera_id"]
                or o.get("vehicle_type") != kind or not 0 < abs(o["time_s"]-r["time_s"]) <= .8):
            return False
        x, y, w, h = map(int, r["box"])
        a, b, u, v = map(int, o["box"])
        overlap = min(x+w, a+u)-max(x, a)
        return (abs(y+h-b-v) <= 3 and overlap >= .35*min(w, u)
                and math.dist(o["xy"], r["xy"]) < JOIN_M)

    if len({r["camera_id"] for r in rows}) > 1:
        # 切换机位时，短轨迹可能只有最末一帧与新轨迹同机位。须有两张
        # 连续近邻画面接上它，整个片段的视线也必须始终指向同一辆已核号车。
        xy = center(close_views(near))
        if (not color or independent_count(rows) < 3 or drifting(rows, center(rows))
                or any(r["vehicle_type"] != kind or r["color"] != color
                       or across_ray(r, xy) >= .8 or math.dist(r["xy"], xy) >= 2.9 for r in rows)
                or any(b["time_s"]-a["time_s"] > .5 for a, b in zip(rows, rows[1:]))):
            return False
        for edge, sign in ((rows[-1], 1), (rows[0], -1)):
            continuation = [o for o in near if 0 < sign*(o["time_s"]-edge["time_s"]) <= .8
                            and o.get("color") == color and adjacent(edge, o)
                            and math.dist(o["xy"], edge["xy"]) < .8]
            if independent_count(continuation) >= 2:
                return True
        return False
    matches = [r for r in rows if any(adjacent(r, o) for o in near)]
    return (independent_count(matches) >= 2 and any(r.get("vehicle_type") == kind for r in matches)
            and not drifting(rows, center(rows)))


def _tricycle_tail(rows, near):
    """同机位短暂漏检后，用前几帧的水平速度和车身尺寸核对无号片段。"""
    if len({r["camera_id"] for r in rows}) != 1:
        return False
    first = rows[0]
    single = len(rows) == 1
    if single:
        # 孤立的远景只作衔接证据，必须能看到三轮车和号牌，不能独立投票。
        if first.get("vehicle_type") != "三轮车" or not first.get("tags") or first.get("distance_m", 0.) < 13.:
            return False
    elif independent_count(rows) < 2:
        return False
    previous = [r for r in near if r.get("camera_id") == first["camera_id"] and r.get("box")
                and r.get("vehicle_type") == "三轮车" and 0 < first["time_s"]-r["time_s"] <= 3.][-5:]
    if independent_count(previous) < 3 or first["time_s"]-previous[-1]["time_s"] > 2.1:
        return False

    def middle(r):
        x, _, w, _ = r["box"]
        return x+w/2

    last = previous[-1]
    rates = [(middle(last)-middle(r))/(last["time_s"]-r["time_s"]) for r in previous[:-1]
             if last["time_s"]-r["time_s"] >= .4]
    if not rates:
        return False
    speed = median(rates)
    _, y, width, height = last["box"]
    for r in rows:
        dt = r["time_s"]-last["time_s"]
        _, top, w, h = r["box"]
        if (dt > 2.7 or not .5*width <= w <= 1.8*width or not .55*height <= h <= 1.6*height
                or abs(top-y) > max(4., .25*height)
                or abs(middle(r)-middle(last)-speed*dt) > (.4 if single else .6)*w):
            return False
    return True


def _tricycle_bridge(rows, near, xy):
    """远处车框被拆开时，用同机位前后的车框检验短片段是否连续。"""
    typed = [r for r in rows if r.get("vehicle_type") == "三轮车"]
    if (len({r["camera_id"] for r in rows}) != 1 or independent_count(typed) < 3
            or len(rows)-len(typed) > 1 or any(r.get("distance_m", 0.) < 12. for r in rows)
            or any(math.dist(r["xy"], xy) >= 2.6 for r in rows)
            or any(across_ray(r, xy) >= 1.65 for r in typed)):
        return False
    same = [r for r in near if r.get("camera_id") == rows[0]["camera_id"] and r.get("box")
            and r.get("vehicle_type") in (None, "三轮车") and not r.get("color")]
    before = next((r for r in reversed(same) if r["time_s"] < rows[0]["time_s"]), None)
    after = next((r for r in same if r["time_s"] > rows[-1]["time_s"]), None)
    if not before or not after or not (before.get("vehicle_type") or after.get("vehicle_type")):
        return False
    span = after["time_s"]-before["time_s"]
    if span > 2.3 or any(b["time_s"]-a["time_s"] > .55 for a, b in zip(rows, rows[1:])):
        return False
    for row in rows:
        fraction = (row["time_s"]-before["time_s"])/span
        x, y, w, h = row["box"]
        a, b, u, v = [start+(end-start)*fraction for start, end in zip(before["box"], after["box"])]
        if (not .6*u <= w <= 1.65*u or not .65*v <= h <= 1.45*v
                or abs(x+w/2-a-u/2) > .6*max(w, u) or abs(y+h-b-v) > 3.):
            return False
    return True


def merge_tricycle_fragments(vehicles, regions):
    """短轨迹只能并入唯一的近拍三轮车。先固定参照，避免新吸收的远景继续吸收其他车。"""
    bodies = [[r for r in c.get("observations", []) if not r.get("number_only")] for c in vehicles]
    anchors = {i for i, rows in enumerate(bodies) if len(rows) >= 8 and vehicles[i].get("xy")
               and _near_support(rows)}
    trikes = {i for i in anchors if vehicles[i].get("vehicle_type") == "三轮车"}
    if not trikes:
        return vehicles
    files = [{r.get("file") for r in c.get("observations", [])} for c in vehicles]
    matches = {}
    for j, (car, rows) in enumerate(zip(vehicles, bodies)):
        if (not 1 <= len(rows) < 8 or not car.get("xy")
                or not any(r.get("vehicle_type") == "三轮车" for r in rows)
                or any(not r.get("file") or not r.get("box") or not r.get("xy") or not r.get("ray")
                       or r.get("camera_id") is None or r.get("vehicle_type") not in (None, "三轮车")
                       or r.get("color") for r in rows)):
            continue
        close = [i for i in anchors if math.dist(car["xy"], vehicles[i]["xy"]) < JOIN_M]
        if len(close) != 1 or close[0] not in trikes:
            continue
        i, = close
        target = vehicles[i]
        code = vote(target["observations"], "sticker_id")
        extra = car["observations"]
        region = car.get("region_id")
        if len(rows) == 1 and not region:
            region = zone_for(rows[0]["xy"], regions)
        if (not code or not region or region != target["region_id"] or not files[i].isdisjoint(files[j])
                or car.get("sticker_id") not in (None, code) or car.get("duplicate_id") not in (None, code)
                or any(r.get("conflicts") or r.get("sticker_id") not in (None, code)
                       or r.get("sticker_color") not in (None, target.get("sticker_color")) for r in extra)):
            continue
        if not any(r.get("sticker_id") for r in extra) and _tricycle_bridge(rows, bodies[i], target["xy"]):
            matches[j] = i, "同机位三轮车前后衔接"
            continue
        if any(across_ray(r, target["xy"]) >= 1.25 or math.dist(r["xy"], target["xy"]) >= 3.2
               for r in rows):
            continue
        # 主轨迹已有独立整号。短片一次同号仍需至少两次车型观测和相符的视线。
        if (any(r.get("sticker_id") == code for r in extra)
                and independent_count([r for r in rows if r.get("vehicle_type") == "三轮车"]) >= 2):
            matches[j] = i, "三轮车同号近景"
        elif (not any(r.get("sticker_id") for r in extra)
              and (len(rows) > 1 or across_ray(rows[0], target["xy"]) < .65)
              and _tricycle_tail(rows, bodies[i])):
            matches[j] = i, "三轮车连续车框"

    result = list(vehicles)
    for j, (i, reason) in matches.items():
        if any(other == i and k != j and not files[k].isdisjoint(files[j])
               for k, (other, _) in matches.items()):
            continue
        target, part = result[i], vehicles[j]
        ids = target.get("merged_tracks", [target["track_id"]]) + part.get("merged_tracks", [part["track_id"]])
        rows = target["observations"] + [dict(r, number_only=True, projected_match=reason)
                                         for r in part["observations"]]
        rows.sort(key=lambda r: r["time_s"])
        result[i] = dict(target, merged_tracks=ids, observations=rows,
                         number_votes=independent_count([r for r in rows if r.get("sticker_id")]))
        result[j] = None
    return [car for car in result if car is not None]


def _tricycle_overlap(rows, extra, parked, positions, files, cameras=None):
    """同一三轮车在两台相机中同时出现。只归并能互证的片段，保留混入的其他车身。"""
    kind = "三轮车"
    trikes = [r for r in rows if r.get("vehicle_type") == kind]
    if (independent_count(trikes) < 2 or any(r.get("sticker_id") or r.get("conflicts")
                                             or r.get("sticker_color") for r in rows+extra)):
        return None
    xy = center(trikes)
    close = [i for i, pos in enumerate(positions) if math.dist(xy, pos) < JOIN_M]
    if len(close) != 1:
        return None
    i, = close
    _, near, more = parked[i]
    if (vote(close_views(near), "vehicle_type") != kind or not vote(near+more, "sticker_id")
            or any(r["file"] in files[i] for r in rows+extra)
            or any(r.get("camera_id") is None or r.get("color")
                   or math.dist(r["xy"], positions[i]) >= JOIN_M
                   or across_ray(r, positions[i]) >= .9 for r in trikes)):
        return None
    # 远景深度误差较大，两边的视线都要能解释对方的位置。
    def simultaneous(r, o):
        return (o["time_s"] == r["time_s"] and o.get("vehicle_type") == kind
                and o.get("camera_id") not in (None, r["camera_id"])
                and math.dist(r["xy"], o["xy"]) < JOIN_M
                and across_ray(r, o["xy"]) < .85 and across_ray(o, r["xy"]) < .85)

    matches = [r for r in trikes if any(simultaneous(r, o) for o in near)]
    if not matches:
        return None
    # 紧邻同步帧的片段可直接衔接。绕场后同一目标再次入画时，
    # 对时间分开的远景单独核对投影和车框连续性，不让混入的轿车参与。
    separate = [r for r in trikes if not any(
        m["camera_id"] == r.get("camera_id") and abs(m["time_s"]-r["time_s"]) <= .5
        and math.dist(m["xy"], r["xy"]) < JOIN_M for m in matches)]
    # 同步画面时间过近时仍只算一次。须另有至少六次独立观测从不同方向交会到同一车位。
    if independent_count(matches) < 2 and (not cameras or independent_count(separate) < 6
                                           or not _rays_meet(separate, positions[i], near)):
        return None
    if separate and (not cameras or not _projected_support(separate, [], near, cameras, more, min_views=2)):
        return None
    return i


def _far_match(rows, extra, parked, positions, files):
    """用视线与画面连续性核对唯一近景车位，远景不改变停车定位。"""
    cameras = {r.get("camera_id") for r in rows}
    handover = len(rows) < 8 and len(cameras) == 2 and None not in cameras
    if (len(rows) < 2 or (len(cameras) != 1 and not handover)
            or any(r.get("distance_m", 0.) < 13 or not r.get("ray") for r in rows)
            or any(r.get("sticker_id") or r.get("conflicts") or r.get("sticker_color") for r in rows+extra)):
        return None
    xy = center(rows)
    radius = 2.9 if handover else JOIN_M
    close = [i for i, pos in enumerate(positions) if math.dist(xy, pos) < radius]
    if len(close) != 1:
        return None
    i, = close
    _, near, more = parked[i]
    if any(r["file"] in files[i] for r in rows+extra):
        return None
    if len(rows) < 8:
        return i if _short_handoff(rows, near, more) else None
    # 远景有异色且出现漂移时必须通过机位投影复核，不能在剔除异色帧后仅凭位置归并。
    if drifting(rows, xy) and not _compatible(rows+extra, near+more):
        return None
    if rows[-1]["time_s"]-rows[0]["time_s"] < 2. or any(r.get("vehicle_type") == "三轮车" for r in rows+extra):
        return None
    good = [r for r in rows if across_ray(r, positions[i]) < .85 and math.dist(r["xy"], positions[i]) < JOIN_M]
    if (len(good) < .8*len(rows) or independent_count(good) < 8
            or good[-1]["time_s"]-good[0]["time_s"] < 2. or drifting(good, center(good))
            or not _compatible(good, near+more)):
        return None
    return i if _rays_meet(good, positions[i], near) else None


def _recent_match(row, rows, xy):
    """出画时车心可能偏向框内。允许用相邻时刻另一机位的两次完整定位复核。"""
    recent = [r for r in rows if abs(r["time_s"]-row["time_s"]) <= .9]
    if not recent:
        return False
    if across_ray(row, xy) <= .95:
        return True
    if math.dist(row["xy"], xy) > 1.5 or row.get("camera_id") is None:
        return False
    corroborating = [r for r in recent if r.get("camera_id") not in (None, row["camera_id"])
                     and math.dist(r["xy"], row["xy"]) <= 1.5
                     and across_ray(row, r["xy"]) <= .95 and across_ray(r, row["xy"]) <= .95]
    return independent_count(corroborating) >= 2


def _tricycle_gap(rows, near, more, xy):
    """小车框在远处容易偏移。只接回同机位前后都已确认的三轮车片段。"""
    if (not vote(near+more, "sticker_id") or vote(rows, "vehicle_type") != "三轮车"
            or any(r.get("color") or not r.get("box") or not r.get("ray")
                   or across_ray(r, xy) >= 1.4 or math.dist(r["xy"], xy) >= 2.6 for r in rows)):
        return False
    known = [o for o in near if o.get("vehicle_type") == "三轮车" and o.get("box")]
    for r in rows:
        t = r["time_s"]
        same = [o for o in known if o["camera_id"] == r["camera_id"]]
        before = next((o for o in reversed(same) if o["time_s"] < t), None)
        after = next((o for o in same if o["time_s"] > t), None)
        if not before or not after or after["time_s"]-before["time_s"] > 2.:
            return False
        ratio = (t-before["time_s"])/(after["time_s"]-before["time_s"])
        a, b, u, v = [left+(right-left)*ratio for left, right in zip(before["box"], after["box"])]
        x, y, w, h = r["box"]
        if (not .65*u <= w <= 1.45*u or not .65*v <= h <= 1.45*v
                or abs(x+w/2-a-u/2) > .5*u or abs(y+h-b-v) > max(3., .2*v)):
            return False
    return True


def _projected_support(rows, extra, near, cameras, more, *, min_views=3):
    """把已定位的车心投回候选原图。停车等待时多帧可能只有一个视角，另核对画面衔接。"""
    if (independent_count(rows) < min_views or median(r["distance_m"] for r in rows) < 13.
            or any(r.get("sticker_id") or r.get("conflicts") or r.get("sticker_color") for r in rows+extra)):
        return None
    reference = close_views(near)
    xy = center(reference)
    kind, color = _body_type(reference), _paint(reference)
    if not kind or any(r.get("vehicle_type") not in (None, kind) for r in rows):
        return None
    # 银车从远处车身后经过时，偶发蓝色反光不能否决其余画面。必须另有
    # 同步双机位和多视角交会共同证明同车，异色帧本身不参与位置验证。
    off_color = [r for r in rows if r.get("color") not in (None, color)]
    if off_color and (not color or len(off_color) > 1 or off_color[0]["distance_m"] < 15.):
        return None
    # 远处两车短时重叠会让车底深度跳变。仅允许一次异色远帧，后面还须核对
    # 其余原图投影、双机位同步、视线交会，以及近拍整号和独立外观分类。
    drift = drifting(rows, center(close_views(rows)))
    if drift and (not off_color or kind != "小轿车" or not vote(near+more, "sticker_id")
                  or any(r["distance_m"] < 13. for r in rows)):
        return None

    def fits(r):
        if r.get("color") not in (None, color):
            return False
        camera = cameras.get(r["file"])
        if not camera or not r.get("box") or not r.get("ray"):
            return False
        pixel = View(*camera).ground_pixel(xy)
        if pixel is None:
            return False
        x, y, w, h = r["box"]
        u, v = pixel
        # 车心应落在车身下部。低分辨率远景的车轮下沿可有数像素误差。
        return (abs(u-x-w/2) <= .4*w and -2.5 <= y+h-v <= max(4., .5*h)
                and across_ray(r, xy) < 1.25 and math.dist(r["xy"], xy) < 3.2)

    hits = [r for r in rows if fits(r)]
    if drift and (not hits or appearance_vote(hits) != color or drifting(hits, center(hits))):
        return None
    if len(hits) < .8*len(rows) or independent_count(hits) < min_views:
        if kind == "三轮车" and _tricycle_gap(rows, near, more, xy):
            return "同机位前后衔接"
        return None
    # 视线交会、同步双视角、同机位连续车框三者至少要有一个独立佐证。
    converge = independent_count(hits) >= 6 and _rays_meet(hits, xy, near)
    if converge and not off_color:
        return "多视角交会"
    synced, adjacent, neighbors = [], [], []
    for r in hits:
        x, y, w, h = r["box"]
        for o in near:
            dt = abs(o["time_s"]-r["time_s"])
            if o["camera_id"] != r["camera_id"]:
                if dt == 0 and math.dist(o["xy"], r["xy"]) < JOIN_M:
                    synced.append(r)
                    break
            elif 0 < dt <= 1. and o.get("box"):
                a, b, u, v = o["box"]
                overlap = max(0, min(x+w, a+u)-max(x, a)) * max(0, min(y+h, b+v)-max(y, b))
                if overlap >= .5*max(w*h, u*v) and abs(y+h-b-v) <= 3:
                    adjacent.append(r)
                    neighbors.append(o)
    if off_color:
        return "多视角交会与同步多机位" if converge and independent_count(synced) >= 2 else None
    if independent_count(synced) >= 2:
        return "同步多机位"
    if independent_count(adjacent) >= 2 or independent_count(neighbors) >= 2:
        return "连续车身框"
    return None


def _reassociate(parked, files, uncertain, cameras):
    """以本轮多次近拍的实车为基准，同时复核稳定远景和短轨迹。"""
    anchors = {i: center(close_views(rows)) for i, (_, rows, _) in enumerate(parked)
               if _near_support(rows)}
    if not anchors:
        return parked, files, uncertain
    groups = parked + uncertain
    sources = files + [{r["file"] for r in rows+extra} for _, rows, extra in uncertain]
    matches = {}
    for j, (_, rows, extra) in enumerate(groups):
        if j in anchors or len(rows) < 3:
            continue
        xy = center(close_views(rows))
        close = [i for i, pos in anchors.items() if math.dist(xy, pos) < 3.2]
        if len(close) != 1 or not sources[j].isdisjoint(sources[close[0]]):
            continue
        i, = close
        _, near, more = parked[i]
        reason = _projected_support(rows, extra, near, cameras, more)
        if reason:
            matches[j] = i, reason

    # 先固定所有匹配，避免遍历顺序或新吸收的远景引起链式合并。
    merged = set()
    for j, (i, reason) in matches.items():
        if any(k != j and other == i and not sources[j].isdisjoint(sources[k])
               for k, (other, _) in matches.items()):
            continue
        ids, rows, extra = groups[j]
        known, near, more = parked[i]
        evidence = [dict(r, number_only=True, distant_match=True, projected_match=reason) for r in rows+extra]
        parked[i] = known+ids, near, more+evidence
        files[i].update(sources[j])
        merged.add(j)
    return ([g for i, g in enumerate(parked) if i not in merged],
            [f for i, f in enumerate(files) if i not in merged],
            [g for i, g in enumerate(uncertain, len(parked)) if i not in merged])


def _parking_groups(groups, pending, cameras=None):
    """终点复核，原轨迹不变。只有足够的独立停车证据才能排除短时无号碎片。"""
    stable, uncertain, rejected = [], [], []
    all_files = []
    for ids, rows, extra in groups:
        good = _stable_views(rows)
        if not good:
            uncertain.append((ids, rows, extra))
            continue
        # 位置离群的原图不参与定位和外观投票。保留读号、冲突和沿用前帧车型的记录供追溯。
        files = {r["file"] for r in good}
        missed = [r for r in rows if r["file"] not in files]
        extra = extra + [dict(r, number_only=True) for r in missed
                         if r.get("sticker_id") or r.get("conflicts") or r.get("position_prior")]
        all_files.append({r["file"] for r in rows+extra})
        stable.append((ids, good, extra))
    if not stable:
        return groups, []

    # 不作链式合并。每条轨迹必须只与另一条轨迹互相匹配。
    matches = [[j for j, b in enumerate(stable)
                if i != j and all_files[i].isdisjoint(all_files[j]) and _same_space(a, b)]
               for i, a in enumerate(stable)]
    parked = []
    files = []
    for i, (ids, rows, extra) in enumerate(stable):
        sources = all_files[i]
        if len(matches[i]) == 1 and matches[matches[i][0]] == [i]:
            j = matches[i][0]
            if j < i:
                continue
            other_ids, other, more = stable[j]
            ids, extra = ids+other_ids, extra+more
            sources = sources | all_files[j]
            # 一方只有远景时，保留全部原图和车号，避免低精度的位置拖动近景车心。
            if _near_support(rows) != _near_support(other):
                if _near_support(other):
                    rows, other = other, rows
                extra += [dict(r, number_only=True, distant_match=True) for r in other]
            else:
                rows = sorted(rows+other, key=lambda r: r["time_s"])
        parked.append((ids, rows, extra))
        files.append(sources)
    # 车身先截断后完整入画时，原先的近照可能没有唯一的在线关联。只补编号，
    # 需同时满足唯一的停车位置、视线、拍摄时刻和未重复使用原图。
    positions = [center(close_views(rows)) for _, rows, _ in parked]
    for r in pending:
        close = [i for i, xy in enumerate(positions) if math.dist(r["xy"], xy) < JOIN_M]
        if len(close) != 1:
            continue
        i, = close
        _, rows, extra = parked[i]
        if r["file"] not in files[i] and _recent_match(r, rows, positions[i]):
            extra.append(r)
            files[i].add(r["file"])

    if cameras:
        # 近景整号有时全部来自画面边缘，先归属编号，再核对远景是否为同一辆车。
        parked, files, uncertain = _reassociate(parked, files, uncertain, cameras)
        positions = [center(close_views(rows)) for _, rows, _ in parked]

    for ids, rows, extra in uncertain:
        i = _tricycle_overlap(rows, extra, parked, positions, files, cameras)
        if i is not None:
            known, near, more = parked[i]
            overlap = [dict(r, number_only=True, simultaneous_match=True) for r in rows
                       if r.get("vehicle_type") == "三轮车"]
            parked[i] = known+ids, near, more+overlap
            files[i].update(r["file"] for r in overlap)
            rows = [r for r in rows if r.get("vehicle_type") != "三轮车"]
            if not rows:
                if extra:
                    rejected.append(dict(track_id=ids[0], reason="重叠车身的无号补拍", observations=extra))
                continue
        i = _far_match(rows, extra, parked, positions, files)
        if i is not None:
            # 远景只作为归并依据保留，不改变近景确定的车心与外观。
            known, near, more = parked[i]
            distant = [dict(r, number_only=True, distant_match=True) for r in rows+extra]
            parked[i] = known+ids, near, more+distant
            files[i].update(r["file"] for r in distant)
            continue
        # 额外的稳定车辆、三轮车、编号或冲突仍必须核实，绝不截取票数最高的六辆。
        times = [r["time_s"] for r in rows]
        repeated = any(times[i+4]-times[i] <= 3. for i in range(len(times)-4))
        if (repeated or len(rows) >= 8 or any(r.get("sticker_id") or r.get("conflicts")
                                               or r.get("vehicle_type") == "三轮车" for r in rows+extra)):
            parked.append((ids, rows, extra))
        else:
            rejected.append(dict(track_id=ids[0], reason="缺少持续停车证据", observations=rows+extra))
    return sorted(parked, key=lambda group: group[0]), rejected


def project_cars(frame, spec, pose, fixed=(), *, positions_only=False):
    view = View(spec, pose)
    pixels = (view.ground_pixel(o["xy"]) for o in fixed if o["kind"] == "水马")
    water = [p for p in pixels if p and 0 <= p[0] < frame.shape[1] and 0 <= p[1] < frame.shape[0]]
    for car in detect_vehicles(frame, water, positions_only=positions_only):
        projection = view.locate(car)
        if projection:
            if positions_only:
                yield dict(car, **projection)
                continue
            ray = (projection["xy"] - view.origin[:2]) / projection["distance_m"]
            yield dict(car, ray=ray.round(5).tolist(), **projection)


def _canopy_part(car, vehicles, frame=None, number=None):
    """分割出的黄篷布可能自成一个连通域，只在同帧有完整三轮车时排除内框。"""
    if car["vehicle_type"] or car["color"] or car["sticker_color"] or car["coarse"]:
        return False
    # 黄篷有时还会激活车顶号牌检测。必须先读号，保留真实或待核的编号和车门字。
    if car["tags"] and (frame is None or number is None or car.get("tag_kinds") != ["roof"]
                        or number.get("sticker_id") or number.get("conflicts")
                        or number["score"] >= .5 or len(number["raw_text"].strip()) > 1):
        return False
    x, y, w, h = car["box"]
    for outer in vehicles:
        if (outer["vehicle_type"] != "三轮车" or outer["coarse"]
                or outer["distance_m"] > MAX_RANGE_M):
            continue
        a, b, width, height = outer["box"]
        # 保留有独立接地点、横向越界或占据大半车身的候选。
        if not (a <= x and x+w <= a+width and y+h <= b+.8*height and w*h < .35*width*height):
            continue
        if car["tags"]:
            # 伪号框大半落在黄篷内，真正独立的车顶牌或越界部分不剔除。
            u, v, tw, th = car["tags"][0]
            if (b-y > .2*h or u < x or u+tw > x+w or v+th/2 < y or v+th > y+h):
                continue
            hsv = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2HSV)
            yellow = cv2.inRange(hsv, (12, 35, 80), (42, 255, 255))
            return cv2.countNonZero(yellow) > .5*w*h
        if b <= y:
            return True
        # 车身与黄篷分离时，外框可能从车窗才开始。上沿少量越界时，
        # 还需整车的黄色车顶检测区域实际盖住小框的大半部分。
        if b-y <= .2*h:
            for (u, v, tw, th), layer in zip(outer["tags"], outer.get("tag_kinds", [])):
                overlap_x = max(0, min(x+w, u+tw)-max(x, u))
                overlap_y = max(0, min(y+h, v+th)-max(y, v))
                if layer == "roof" and overlap_x*overlap_y > .5*w*h:
                    return True
    return False


def _silver_overlaps(tracks, supplements, cameras, motion):
    """终点复核同一车框里同时出现的停放车辆和过路银车，返回另一机位的实拍依据。"""
    by_time = {}
    for track in motion:
        for point in track["points"]:
            if point["state"] == "moving":
                by_time.setdefault(point["time_s"], []).append(point)
    parked = []
    candidates = []
    for index, rows in enumerate(tracks):
        evidence = rows + supplements.get(index, [])
        if vote(evidence, "sticker_id") and _near_support(rows):
            parked.append((center(close_views(rows)), rows))
        elif not any(r.get("sticker_id") or r.get("conflicts") for r in evidence):
            candidates.extend(r for r in rows if r.get("file") in cameras and r["time_s"] in by_time
                              and r.get("box") and r.get("color") in (None, "蓝色")
                              and not r.get("sticker_color") and r.get("vehicle_type") != "三轮车")

    overlaps = {}
    for row in candidates:
        x, y, w, h = row["box"]
        if w < 2.4*h:
            continue
        view = View(*cameras[row["file"]])

        def projected_x(xy):
            pixel = view.ground_pixel(xy)
            if pixel and x < pixel[0] < x+w and y+.25*h <= pixel[1] <= y+h+2:
                return pixel[0]
            return None

        # 同机位的相邻画面必须能独立确认停放目标。同图另有独立车框时不排除。
        anchors = []
        for xy, near in parked:
            u = projected_x(xy)
            if u is None or any(o["file"] == row["file"] for o in near):
                continue
            adjacent = [o for o in near if o["camera_id"] == row["camera_id"]
                        and 0 < abs(o["time_s"]-row["time_s"]) <= .8]
            if independent_count(adjacent) >= 2:
                anchors.append((u, xy))
        if len(anchors) != 1:
            continue
        u, xy = anchors[0]
        for point in by_time[row["time_s"]]:
            if row["camera_id"] in point["cameras"] or math.dist(point["xy"], xy) < JOIN_M:
                continue
            other = projected_x(point["xy"])
            if other is not None and abs(u-other) >= .25*w:
                overlaps[row["file"], tuple(row["box"])] = point["files"][0]
                break
    return overlaps


def _moving_match(row, boxes, *, final=False):
    """只剔除同一原图上被运动银车覆盖的车身或碎片。保留车号和三轮车证据。"""
    if (not boxes or not row.get("box") or row.get("sticker_id") or row.get("conflicts")
            or row.get("vehicle_type") == "三轮车"):
        return False
    # 只在终点放宽无标识的蓝色或无色车框。行驶时制动参考仍用原来的覆盖率。
    unmarked = (not row.get("tags") and not row.get("number_box") and not row.get("sticker_color")
                and row.get("color") in (None, "蓝色"))
    coverage = .60 if final and unmarked else .70
    x, y, w, h = row["box"]
    for a, b, c, d in boxes:
        overlap = max(0, min(x+w, a+c)-max(x, a)) * max(0, min(y+h, b+d)-max(y, b))
        if overlap >= coverage*w*h and overlap >= .10*c*d:
            return True
    return False


def silver_continuation(track_id, rows, excluded):
    """同一短轨迹中，逐框核对银车跟踪断开前后的无号车身。返回匹配的原图对。"""
    if not rows or track_id is None:
        return {}
    anchors = [r for r in excluded if r.get("track_id") == track_id and r.get("reason") == "同图重合"]
    if len(anchors) < 2:
        return {}
    segment = anchors + rows
    if any(r.get("vehicle_type") not in (None, "小轿车") or r.get("color") not in (None, "蓝色")
           or r.get("tags") or r.get("number_box") or r.get("sticker_color") or r.get("sticker_id")
           or r.get("conflicts") or r.get("number_only") or not r.get("box")
           or r.get("camera_id") is None or not r.get("file") or not r.get("sha256")
           or not r.get("xy") or r.get("time_s") is None for r in segment):
        return {}
    times = [r["time_s"] for r in segment]
    if max(times)-min(times) > WINDOW_S or independent_count(anchors) < 2:
        return {}

    # 转弯时速度方向变化，直线预测可能失效。每张图须直接衔接同机位已确认的银车，
    # 且至少有一对实测车心发生位移，防止将短暂被遮挡的停放蓝车整条删去。
    matches = {}
    moved = False
    for row in rows:
        x, y, w, h = row["box"]
        for other in anchors:
            dt = abs(row["time_s"]-other["time_s"])
            if (row["camera_id"] != other["camera_id"] or not 0 < dt <= LOST_S
                    or row["sha256"] == other["sha256"] or row["file"] == other["file"]):
                continue
            a, b, u, v = other["box"]
            area = max(0, min(x+w, a+u)-max(x, a)) * max(0, min(y+h, b+v)-max(y, b))
            if area < .35*min(w*h, u*v):
                continue
            matches[row["file"]] = other["file"]
            if dt >= .25 and math.dist(row["xy"], other["xy"]) >= 1.8:
                moved = True
    return matches if moved else {}


def number_issue(vehicle):
    if vehicle.get("duplicate_id"):
        return f'编号 {vehicle["duplicate_id"]} 对应多个位置'
    labels = {r["sticker_id"] for r in vehicle.get("observations", []) if r.get("sticker_id")}
    return ("编号冲突，" + "、".join(sorted(labels)) if len(labels) > 1
            else "编号未通过单帧或多帧确认")


def missing_fields(rules, vehicle):
    """只检查当前规则需要的观察项。例如纯车型规则不强制要求贴纸颜色。"""
    issues = []
    if not vehicle["region_id"]:
        issues.append("区域边界或归属待核")
    if not vehicle["sticker_id"]:
        issues.append(number_issue(vehicle))
    if any(r.get("vehicle_type") for r in rules) and not vehicle["vehicle_type"]:
        issues.append("车型待核")
    for kind, field, label in (("vehicle", "color", "车身颜色"), ("sticker", "sticker_color", "标识颜色")):
        required = any(r.get("color_source") == kind and
                       (not r.get("vehicle_type") or r["vehicle_type"] == vehicle["vehicle_type"])
                       for r in rules)
        if required and not vehicle[field]:
            issues.append(label + "待核")
    return issues


class Inventory:
    """由单个后台线程按采样顺序更新。控制端只读取已发布的位置快照。"""
    def __init__(self, regions, rules, numbers):
        self.regions, self.rules, self.numbers = regions, rules, numbers
        self.tracks = []
        self.supplements = {}
        self.pending_numbers = []
        self.cameras = {}  # 只留本轮车身观测的标定与位姿，不缓存原始图像。
        self.parking_excluded = []
        self.seen = set()
        self.warnings = []
        self.frames = self.duplicates = self.coarse = 0
        self.target_snapshot = ((), frozenset())
        self.obstacles = ObstacleTracker()
        self.moving_excluded = []

    @property
    def targets(self):
        return self.target_snapshot[0]

    def add(self, row):
        matches = []
        for track in self.tracks:
            # 同一张图上两个车身不能因为相距很近而并成一辆。
            if any(r["file"] == row["file"] for r in track[-8:]):
                continue
            xy = center(close_views(track))
            d = math.dist(row["xy"], xy)
            if d < JOIN_M or handoff(track, row, xy):
                matches.append((d, track))
        matches.sort(key=lambda m: m[0])
        if len(matches) >= 2 and matches[1][0] - matches[0][0] < .4:
            self.coarse += 1
            return
        if matches:
            matches[0][1].append(row)
        else:
            self.tracks.append([row])

    def _number_track(self, car, img, t):
        """车身出画时，仅以完整贴纸补充近期唯一匹配的既有轨迹。"""
        if not car.get("clipped") or not car["tags"]:
            return None
        centers = [center(close_views(track)) for track in self.tracks]
        distances = [math.dist(xy, car["xy"]) for xy in centers]
        nearby = [i for i, d in enumerate(distances) if d < JOIN_M]
        if len(nearby) == 1:
            i = nearby[0]
            track = self.tracks[i]
            if (distances[i] <= 1.5 and 0 <= t-track[-1]["time_s"] <= .9
                    and track[-1]["time_s"]-track[0]["time_s"] >= MIN_GAP_S
                    and all(r["file"] != img["file"] for r in track[-8:])):
                return i

        # 出画时车轮可能被截掉，车底深度偏大。只有另一机位仍能定位，
        # 且同侧连续补拍的车身与大号牌仍在画面内，才沿用关联。只补车号。
        candidates = [i for i, d in enumerate(distances) if d < 3.]
        if (len(candidates) != 1 or car["distance_m"] > 13
                or not any(w >= 32 and h >= 9 for _, _, w, h in car["tags"])):
            return None
        i, = candidates
        track = self.tracks[i]
        if (across_ray(car, centers[i]) >= .8 or not 0 <= t-track[-1]["time_s"] <= .3
                or track[-1].get("camera_id") in (None, img["id"])
                or any(r["file"] == img["file"] for r in track[-8:])):
            return None
        x, y, w, h = car["box"]
        for prior in reversed(self.supplements.get(i, [])):
            if t-prior["time_s"] > .5:
                break
            if prior["camera_id"] != img["id"] or t <= prior["time_s"]:
                continue
            a, b, width, height = prior["box"]
            # 车轮出画时下沿会抬升。连续两张都缺轮时，应向前找到最近一次
            # 仍能准确定位的同侧补拍，不能把前一张偏远的估计当作新车心。
            if (not (x == a == 0 or x+w == a+width) or not .6*width <= w <= 1.15*width
                    or not -.4*height <= y+h-b-height <= .35*height):
                break
            if math.dist(prior["xy"], centers[i]) <= 1.5:
                return i
        return None

    def _refine_position(self, car, img, t, spec, pose):
        """远处看不清车型时，按同一目标已确认的车身尺寸复核车心。不给车型加票。"""
        if car["vehicle_type"] or car["distance_m"] < 13 or car.get("ray") is None:
            return
        nearby = [track for track in self.tracks
                  if math.dist(center(close_views(track)), car["xy"]) < 3.]
        if len(nearby) != 1:
            return
        track, = nearby
        reference = close_views(track)
        xy = center(reference)
        prev = track[-1]
        if (prev.get("camera_id") != img["id"] or not 0 < t-prev["time_s"] <= .75
                or prev["distance_m"] < 12 or across_ray(car, xy) >= .8
                or vote(reference, "vehicle_type") != "三轮车"):
            return
        x, y, w, h = car["box"]
        a, b, c, d = prev["box"]
        if not .65*d <= h <= 1.35*d or abs(y+h-b-d) > .4*d:
            return
        # 未分类车默认按轿车估计半车长，三轮车驶离视野时会平白向远端跳动。
        view = View(spec, pose)
        adjusted = view.locate(dict(car, vehicle_type="三轮车"))
        if not adjusted or math.dist(adjusted["xy"], xy) >= JOIN_M:
            return
        shift = abs(x+w/2-a-c/2)
        if not (.65*c <= w <= 1.35*c and shift <= .8*c and math.dist(adjusted["xy"], prev["xy"]) < 1.):
            # 在远景中左右车体可能分裂。以近景实测车心的投影核对车底，
            # 不能仅凭相距几米就合并两辆车。保留原有独立车型及编号投票。
            pixel = view.ground_pixel(xy)
            if (not pixel or not x <= pixel[0] <= x+w or abs(pixel[1]-y-h) > 2
                    or not .5*c <= w <= 1.35*c or shift > c
                    or prev["vehicle_type"] != "三轮车" or car["color"] or car["sticker_color"]
                    or "roof" not in car.get("tag_kinds", [])
                    or vote(reference, "sticker_id") is None):
                return
        car.update(adjusted, position_prior="三轮车")

    def _candidates(self, sample, images):
        """先让所有相机完成本时刻的整车定位，最后关联出画车号，避免依赖相机顺序。"""
        partial, obstacles = [], []
        # 只使用本组以前已经多帧确认的水马。银车从后方经过时可能遮住水马上沿。
        fixed = self.obstacles.fixed.results()
        specs = {s["id"]: s for s in sample["sensor"]["ego_rgb_cams"]}
        for img, frame in images:
            digest = img["sha256"]
            if digest in self.seen:
                self.duplicates += 1
                continue
            self.seen.add(digest)
            self.frames += 1
            spec = specs[img["id"]]
            for obj in candidates(frame, spec, sample["pose_gnss"]):
                obstacles.append(dict(obj, camera_id=img["id"], sha256=digest, file=img["file"]))
            vehicles = list(project_cars(frame, spec, sample["pose_gnss"], fixed))
            for car in vehicles:
                if car["distance_m"] > MAX_RANGE_M:
                    self.coarse += 1
                    continue
                if car["coarse"]:
                    if car.get("clipped") and car["tags"]:
                        partial.append((img, frame, spec, car, None))
                    else:
                        self.coarse += 1
                else:
                    number = self.numbers.read(frame, car)
                    if not _canopy_part(car, vehicles, frame, number):
                        yield img, frame, spec, car, number
        self.obstacles.update(sample["scene_status"]["used_time"], obstacles)
        yield from partial

    def scan(self, sample, images):
        """images 为本次校验过的 (图像元数据, BGR 原图) 列表。"""
        t = sample["scene_status"]["used_time"]
        for img, frame, spec, car, number in self._candidates(sample, images):
            track = None
            if car["coarse"]:
                track = self._number_track(car, img, t)
                if track is None:
                    self.coarse += 1
                    # 保留大号车门字供终点二次关联，不让截断框自身产生一个停车位置。
                    if (not car.get("ray") or car["distance_m"] > 13. or not any(
                            kind == "door" and w >= 28 and h >= 8
                            for (_, _, w, h), kind in zip(car["tags"], car.get("tag_kinds", [])))):
                        continue
                number = self.numbers.read(frame, car)
            else:
                self._refine_position(car, img, t, spec, sample["pose_gnss"])
            row = dict(file=img["file"], sha256=img["sha256"], time_s=t, camera_id=img["id"],
                       box=car["box"], xy=car["xy"], distance_m=car["distance_m"], ray=car.get("ray"),
                       color=car["color"], sticker_color=car["sticker_color"],
                       vehicle_type=car["vehicle_type"], tags=car["tags"],
                       sticker_id=number["sticker_id"], number_box=number["box"],
                       score=number["score"], raw_text=number["raw_text"])
            if number.get("char_min") is not None:
                row["char_min"] = number["char_min"]
            if number.get("conflicts"):
                row["conflicts"] = number["conflicts"]
            if number.get("candidate_scores"):
                row["candidate_scores"] = number["candidate_scores"]
            if number.get("out_of_range"):
                row["out_of_range"] = number["out_of_range"]
            if car.get("position_prior"):
                row["position_prior"] = car["position_prior"]
            if not car["coarse"]:
                result = classify(frame, car["box"])
                if result:
                    row["appearance"], row["appearance_score"] = result
                self.cameras[img["file"]] = (spec, sample["pose_gnss"])
                self.add(row)
            elif track is None:
                if number["sticker_id"] and number["box"]:
                    self.pending_numbers.append(dict(row, number_only=True, late_match=True))
            elif number["box"]:
                self.supplements.setdefault(track, []).append(dict(row, number_only=True))
        # 只用剔除移动车后的独立车身定位确认停车位置。贴纸补拍可能来自
        # 数十秒后经过的另一辆车，不能让孤立的旧位置成为制动或补拍目标。
        targets, retakes = [], set()
        for v in self._vehicles(self.obstacles.moving_boxes()):
            rows = v["observations"]
            bodies = [r for r in rows if not r.get("number_only")]
            if independent_count(bodies) < 2 or expired_silver(rows, bodies, t):
                continue
            xy = tuple(v["xy"])
            code = v["sticker_id"] if v["status"] == "confirmed" else None
            targets.append((xy, code))
            if not code and allow_retake(rows, t):
                retakes.add(xy)
        # 一次发布，避免控制线程读到不同帧的位置和补拍名单。
        self.target_snapshot = tuple(targets), frozenset(retakes)

    @staticmethod
    def isolated(rows):
        return (len(rows) == 1 and rows[0].get("distance_m", 0.) > 13
                and not rows[0]["vehicle_type"] and not rows[0]["sticker_id"])

    def results(self):
        return self._vehicles(self.obstacles.moving_boxes(include_tail=True), final=True)

    def _vehicles(self, moving=None, *, final=False):
        vehicles, excluded, groups = [], [], []
        fragments = set()
        overlaps = {}
        if final and moving:
            fragments = self.obstacles.moving_fragments(
                [rows+self.supplements.get(i, []) for i, rows in enumerate(self.tracks)])
            overlaps = _silver_overlaps(self.tracks, self.supplements, self.cameras, self.obstacles.tracks)
        for i, rows in enumerate(self.tracks):
            extra = self.supplements.get(i, [])
            if moving and not any(r.get("sticker_id") or r.get("conflicts") for r in rows+extra):
                remaining = []
                start = len(excluded)
                leading = self.obstacles.leading_fragment(rows)
                for row in rows:
                    mixed = overlaps and overlaps.get((row["file"], tuple(row["box"])))
                    if mixed:
                        excluded.append(dict(row, track_id=i+1, reason="跨机位银车重叠", silver_file=mixed))
                        continue
                    moving_gap = fragments and (row["file"], tuple(row["box"])) in fragments
                    if leading or moving_gap or _moving_match(row, moving.get(row["file"]), final=final):
                        reason = "同向远景" if leading else "连续运动" if moving_gap else "同图重合"
                        excluded.append(dict(row, track_id=i+1, reason=reason))
                    else:
                        remaining.append(row)
                rows = remaining
                if final and not extra:
                    matched = silver_continuation(i+1, rows, excluded[start:])
                    if matched:
                        excluded.extend(dict(r, track_id=i+1, reason="银车断轨衔接", silver_file=matched[r["file"]])
                                        for r in rows if r["file"] in matched)
                        rows = [r for r in rows if r["file"] not in matched]
            if not rows or self.isolated(rows):
                continue
            groups.append(([i+1], rows, extra))
        if final:
            self.parking_excluded = []
            groups, self.parking_excluded = _parking_groups(groups, self.pending_numbers, self.cameras)
        for ids, rows, extra in groups:
            reliable = close_views(rows)
            xy = center(reliable)
            evidence = sorted(rows+extra, key=lambda r: r["time_s"])
            v = dict(track_id=ids[0], xy=xy, observations=evidence, region_id=zone_for(xy, self.regions),
                     sticker_id=vote(evidence, "sticker_id"))
            if len(ids) > 1:
                v["merged_tracks"] = ids
            votes = [r for r in evidence if r["sticker_id"]]
            v["number_votes"] = independent_count(votes) if v["sticker_id"] else 0
            # 车漆在远处易被蓝色地面反光污染。已有充足近景后只核对近景外观，
            # 车号仍核对全部独立帧，不能用多数票覆盖冲突。
            v["color"] = _paint(reliable)
            v["vehicle_type"] = _body_type(reliable) if final else vote(reliable, "vehicle_type")
            v["sticker_color"] = vote(reliable, "sticker_color")
            issues = missing_fields(self.rules, v)
            if rows[-1]["time_s"]-rows[0]["time_s"] < .25:
                issues.append(SHORT_TRACK_ISSUE)
            # 提醒复核轨迹质量。编号和违规条件在终点单独核对。
            if drifting(rows, xy):
                issues.append(DRIFT_ISSUE)
            if v["region_id"] and sum(zone_for(r["xy"], self.regions) == v["region_id"]
                                      for r in rows) < 2:
                v["region_id"] = None
                issues.append("缺少两次区内定位")
            v["issues"] = issues
            vehicles.append(v)
        if final:
            vehicles = merge_tricycle_fragments(vehicles, self.regions)
        ids = Counter(v["sticker_id"] for v in vehicles if v["sticker_id"])
        for v in vehicles:
            if not final and ids[v["sticker_id"]] > 1:
                v["duplicate_id"] = v["sticker_id"]
                v["issues"].append(number_issue(v))
                v["sticker_id"] = None
                v["number_votes"] = 0
            v["status"] = "review" if v["issues"] else "confirmed"
        if moving is not None:
            # 写盘和驻车判定可能同时取结果，只发布已收集完整的证据。
            self.moving_excluded = excluded
        return vehicles
