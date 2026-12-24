"""将相机中的停车目标登记到小地图。动静与远景复核交给 PositionMap。"""
from collections import Counter
import math
from statistics import median

from shapely import Point

import config
from navigation.site import region_shape
from perception.camera import Camera
from perception.vehicle import find_cars
from . import settings as cfg


def locate(sample, images, *, positions=None):
    """只用主车位姿和相机图像。图片顺序与相机编号可以不同。"""
    if positions is not None:
        files = {f["id"]: f["file"] for f in sample["images"]}
    for cam in sample["sensor"]["ego_rgb_cams"]:
        key = cam["id"]
        image = images.get(key)
        if image is None:
            continue
        model = Camera(cam, sample["pose_gnss"], image.shape)
        detections = find_cars(image, model)
        if positions is not None:
            positions.add(model, files[key], sample["scene_status"]["used_time"], detections, image=image)
        for detection in detections:
            yield dict(detection, camera=key)


class Track:
    def __init__(self, hit):
        self.coarse = hit["coarse"]
        self.by_time = {}
        self.add(hit)

    def add(self, hit):
        # 同一仿真时刻即使两台相机都看到了该车，也只保留较清楚的一张。
        t = hit["time_s"]
        if t in self.by_time and self.by_time[t]["score"] >= hit["score"]:
            return
        self.by_time[t] = hit
        self.center = [median(h["center"][i] for h in self.by_time.values()) for i in (0, 1)]

    def best(self):
        return sorted(self.by_time.values(),
                      key=lambda h: (h["score"], h["box"][3], -h["distance"]), reverse=True)[:6]


class Tracker:
    def __init__(self, regions):
        self.zones = [(r, region_shape(r)) for r in regions if r["type"] in (0, 1)]
        self.tracks = []
        self.seen = set()
        self.frames = self.duplicates = 0

    def observe(self, sample, images, *, positions=None):
        sources = {f["id"]: f for f in sample["images"] if f["file"] and not f.get("warning")}
        fresh = {}
        for cam, source in sources.items():
            if cam not in images:
                continue
            key = (cam, source["sha256"])
            if key not in self.seen:
                self.seen.add(key)
                fresh[cam] = images[cam]
        if not fresh:
            self.duplicates += int(bool(sources))
            return
        self.frames += 1
        t = sample["scene_status"]["used_time"]
        used = set()
        for hit in locate(sample, fresh, positions=positions):
            if positions is not None:
                # 已由 PositionMap 判断动静，不能在旧版按距离合并的地图里再记一遍。
                continue
            cam = hit["camera"]
            hit.update(time_s=t, file=sources[cam]["file"])
            # 同一张图里的不同车不能落到同一条记录。远处车群仅按大致位置合并。
            candidates = [(math.dist(h.center, hit["center"]), h) for h in self.tracks
                          if h.coarse == hit["coarse"] and (cam, h) not in used]
            distance, track = min(candidates, key=lambda p: p[0], default=(math.inf, None))
            if distance <= (4.8 if hit["coarse"] else cfg.MAX_TRACK_SHIFT):
                track.add(hit)
            else:
                track = Track(hit)
                self.tracks.append(track)
            used.add((cam, track))

    def zone(self, xy, coarse):
        point = Point(xy)
        # 近边界只给提示，不据此判定压线或越界。
        nearby = [(r, poly) for r, poly in self.zones if poly.covers(point)]
        if len(nearby) != 1:
            return None, "待确认"
        region, poly = nearby[0]
        name = ("停车区", "禁停区")[region["type"]]
        if poly.boundary.distance(point) < (2.5 if coarse else 0.65):
            return None, name + "边缘"
        return region["id"], name

    def markers(self):
        rows = []
        # 同一片远景在前视和侧视中常出现数米偏差，保留出现次数最多的提示。
        ordered = sorted(enumerate(self.tracks, 1), key=lambda h: (h[1].coarse, -len(h[1].by_time)))
        for i, track in ordered:
            if len(track.by_time) < cfg.MIN_OBSERVATIONS:
                continue
            if track.coarse and any(math.dist(track.center, h["center"]) < 4.8 for h in rows):
                continue
            rid, zone = self.zone(track.center, track.coarse)
            views = track.best()
            rows.append(dict(mark=f"{'F' if track.coarse else 'T'}{i:02d}",
                             center=[round(x, 2) for x in track.center],
                             coarse=track.coarse, sightings=len(track.by_time),
                             region_id=rid, zone=zone, sticker=None, views=views))
        return rows


def read_numbers(markers, reader, load):
    """一车最多试读六张原图。同一编号跨位置冲突时，保留证据并撤回确认。"""
    for item in markers:
        if item["coarse"]:
            continue
        votes = Counter()
        for view in item["views"]:
            x, y, w, h = view["box"]
            if h < 20:
                continue
            image = load(view["file"])
            value, score = reader.sticker(image[y:y+h, x:x+w])
            if value in config.STICKER_IDS and score >= cfg.MIN_OCR_CONFIDENCE:
                votes[value] += 1
                view.update(text=value, confidence=round(score, 3))
        if votes:
            best, n = votes.most_common(1)[0]
            if n >= cfg.MIN_OBSERVATIONS and n / votes.total() >= cfg.MIN_VOTE_SHARE:
                item["sticker"] = best
    counts = Counter(m["sticker"] for m in markers if m["sticker"])
    for item in markers:
        if counts[item["sticker"]] > 1:
            item.update(sticker=None, conflict=True)

