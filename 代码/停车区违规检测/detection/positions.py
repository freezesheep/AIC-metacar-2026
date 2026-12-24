"""从地面投影粗定位，以多视角中心视线修正停车车辆位置。"""

import math
import cv2
import numpy as np
from shapely import Point

from navigation.site import region_shape
from perception import settings as camera_cfg
from perception.vehicle import find_cars
from . import settings as cfg
from .footprint import distant_outline
from .motion import Motion, stationary


def _appearance(image, box):
    """区分车漆与银灰车窗、橙色路障。外观不明的深色车仍可用近景确认。"""
    x, y, w, h = box
    hue, sat, val = cv2.split(cv2.cvtColor(image[y:y+h, x:x+w], cv2.COLOR_BGR2HSV))
    # 保留多种车漆。蓝色反射常见于银车玻璃，要求该色段额外高饱和且明亮。
    paint = (hue < 9) | (hue >= 135) | ((hue >= 38) & (hue < 95))
    paint |= (hue >= 95) & (hue < 135) & (sat > 200) & (val > 125)
    if np.mean((paint & (sat > 90) & (val > 48))[h//3:]) >= .09:
        return "paint"
    orange = (hue >= 9) & (hue <= 16) & (sat > 120) & (val > 70)
    glass = (hue >= 95) & (hue < 135) & (sat > 75) & (val < 150)
    metal = (sat < 60) & (val > 105)
    if orange.mean() > .25 or (glass.mean() > .15 and metal[h//3:].mean() > .12):
        return "traffic"
    return "unknown"


def _distant_stationary(views, seed):
    """两段分离时间内分别三角定位。单视线、往返穿越和少量偶合框不能成车。"""
    distinct, files = {}, set()
    for v in views:
        if v["time_s"] in distinct or not v["file"] or v["file"] in files:
            continue
        distinct[v["time_s"]] = v
        files.add(v["file"])
    if len(distinct) < cfg.DISTANT_MIN_TIMES:
        return None
    unique = [distinct[t] for t in sorted(distinct)]
    rays = np.array([v["ray"] for v in unique])
    origins = np.array([v["origin"][:2] for v in unique])
    normals = np.column_stack([-rays[:, 1], rays[:, 0]])
    rhs = (normals * origins).sum(axis=1)
    ids = np.flatnonzero(abs(normals @ seed-rhs) <= cfg.DISTANT_RAY_ERROR_M)
    if len(ids) < max(cfg.DISTANT_MIN_TIMES, .60 * len(unique)):
        return None
    if unique[ids[-1]]["time_s"] - unique[ids[0]]["time_s"] < cfg.DISTANT_MIN_SPAN_S:
        return None
    halves = np.array_split(ids, 2)
    estimates = []
    for part in halves:
        a = normals[part]
        if (unique[part[-1]]["time_s"] - unique[part[0]]["time_s"] < cfg.STATIC_MIN_SPAN_S
                or np.linalg.eigvalsh(a.T @ a / len(a))[0] < .045):
            return None
        estimates.append(np.linalg.lstsq(a, rhs[part], rcond=None)[0])
    shift = math.dist(*estimates)
    if shift > cfg.DISTANT_CENTER_SHIFT_M:
        return None
    center = np.linalg.lstsq(normals[ids], rhs[ids], rcond=None)[0]
    reliable = [unique[i] for i in ids]
    outline = distant_outline(center, reliable)
    if outline is None:
        return None
    outline["center_shift_m"] = round(shift, 3)
    return center, reliable, outline


class PositionMap:
    """单个场景使用。调用方先按相机和图像哈希去重，再传入原始 BGR 画面。"""

    def __init__(self, regions):
        self.zones = [(r, region_shape(r)) for r in regions if r["type"] in (0, 1)]
        self.hits = []
        self.motion = Motion()
        self.reviewable = None
        self.stats = dict(images=0, candidates=0, rejected_low=0, near=0, far=0)

    def observe(self, image, camera, file, time):
        self.add(camera, file, time, find_cars(image, camera), image=image)

    def add(self, camera, file, time, detections, *, image=None):
        """复用巡检小地图的车辆框，保持原始检测结果不变。"""
        self.stats["images"] += 1
        for detection in detections:
            hit = detection.copy()
            self.stats["candidates"] += 1
            x, y, w, h = hit["box"]
            # 黄网格内的暗块也能在多帧中稳定出现，先按车底深度排除低矮轮廓。
            foot = camera.ground([[x+(w-1)/2, y+h-1]])[0]
            depth = (foot-camera.origin[:2]) @ camera.forward
            if not np.isfinite(depth) or h * depth / camera.fy < cfg.MIN_PROJECTED_HEIGHT_M:
                self.stats["rejected_low"] += 1
                continue
            self.stats["far" if hit["coarse"] else "near"] += 1
            if image is not None:
                hit["appearance"] = _appearance(image, hit["box"])
            # 框中心只提供方向，距离仍由车底估计，远景允许更大的纵向误差。
            pixel = [1., (camera.cx-x-w/2)/camera.fx, (camera.cy-y-h/2)/camera.fy]
            ray = (camera.orientation @ pixel)[:2]
            ray /= np.linalg.norm(ray)
            # 在世界平面保留车身两侧切线，供多视角车身轮廓估计使用。
            edges = []
            for u in (x-.5, x+w-.5):
                dx, dy = (camera.orientation @ [1., (camera.cx-u)/camera.fx, pixel[2]])[:2]
                edges.append(math.atan2(dy, dx))
            hit.update(camera=camera.id, file=file, time_s=time, origin=camera.origin.tolist(),
                       ray=ray.tolist(), bearing_edges=edges,
                       span=abs(math.remainder(edges[0]-edges[1], math.tau)))
            # 允许半个车长的纵向偏差，额外留两行像素的反投影余量。
            tolerance = camera_cfg.CAR_LENGTH/2 + 2*hit["distance"]*depth/(camera.fy*camera.origin[2])
            self.motion.observe(hit)
            self.hits.append((hit, camera.origin[:2].copy(), ray, tolerance))

    def _zone(self, xy):
        point = Point(xy)
        inside = [(r, p) for r, p in self.zones if p.covers(point)]
        if len(inside) == 1:
            region, poly = inside[0]
            if poly.boundary.distance(point) >= 0.65:
                return ("停车区", "禁停区")[region["type"]], region["id"]
        return "待确认", None

    def vehicles(self):
        """只登记有静止证据的车辆。保留原始观测供运动复核。"""
        rows = [r for r in self.hits if not r[0].get("moving")]
        self.stats.update(assigned=0, vehicles=0, moving_views=len(self.hits)-len(rows),
                          transient=0, distant_confirmed=0)
        claimed = set()
        cars = self._cluster(rows, guidance=False, claimed=claimed) if rows and self.stats["near"] else []
        # 不向近景簇借用观测。仅剩余远景、有效车漆和多视角复核均满足时单独建图。
        far = [row for j, row in enumerate(rows) if j not in claimed and row[0]["coarse"]
               and row[0].get("appearance") == "paint" and row[0]["distance"] <= cfg.DISTANT_RANGE_M]
        if len(far) >= cfg.DISTANT_MIN_TIMES:
            for car in self._cluster(far, guidance=False, distant=True):
                if any(math.dist(car["center"], c["center"]) <= camera_cfg.CAR_WIDTH + .5 for c in cars):
                    continue
                cars.append(car)
                self.stats["distant_confirmed"] += 1
                self.stats["assigned"] += car["sightings"]
        self.stats["vehicles"] = len(cars)
        return sorted(cars, key=lambda d: d["center"])

    def guidance(self):
        """导航提示保留原有近景确认门槛。远景需在完整快照中另行复核。"""
        self.reviewable = set()
        fixed = [r for r in self.hits if not r[0].get("moving")]
        if not fixed:
            return ()
        # 密度聚类的开销随候选数平方增长。保留最近观测，较早的按时间顺序抽稀。
        older = fixed[:-60]
        rows = older[::max(1, math.ceil(len(older)/200))] + fixed[-60:]
        return tuple(self._cluster(rows, guidance=True))

    def _cluster(self, rows, *, guidance, claimed=None, distant=False):
        hits, origins, rays, tolerance = zip(*rows)
        origins, rays, tolerance = map(np.asarray, (origins, rays, tolerance))
        normals = np.column_stack([-rays[:, 1], rays[:, 0]])
        rhs = (normals * origins).sum(axis=1)
        centers = np.array([d["center"] for d in hits])
        weights = np.array([d["score"] for d in hits])
        ranges = np.array([d["distance"] for d in hits])
        seeds = ranges <= cfg.DISTANT_RANGE_M if guidance else np.array([not d["coarse"] for d in hits])
        if distant:
            # 仅抽稀初始种子，后续求交、观测归属和静止证明使用所有剩余原图。
            seeds[::max(1, math.ceil(len(rows)/300))] = True

        def support(xy):
            lateral = abs(normals @ xy - rhs)
            delta = ((xy - origins)*rays).sum(axis=1)
            return (lateral < cfg.MAX_TRACK_SHIFT) & (delta > 0) & (abs(delta-ranges) < tolerance)

        def refine(seed):
            # 交角过小时两条视线近似平行，以近景中位数提供较弱的位置约束。
            xy = seed
            for _ in range(3):
                idx = support(xy)
                if not idx.any():
                    return seed
                a, w = normals[idx], weights[idx]
                anchor = 0.04*w.sum()
                xy = np.linalg.solve((a.T*w)@a + anchor*np.eye(2), a.T@(w*rhs[idx]) + anchor*seed)
            return xy

        points, supports = [], []
        while np.count_nonzero(seeds) >= cfg.MIN_OBSERVATIONS:
            local = centers[seeds]
            pairs = np.linalg.norm(local[:, None] - local, axis=2) <= cfg.MAX_TRACK_SHIFT
            dense = pairs[(pairs @ weights[seeds]).argmax()]
            ids = np.flatnonzero(seeds)[dense]
            seeds[ids] = False
            if len({hits[i]["time_s"] for i in ids}) < cfg.MIN_OBSERVATIONS:
                continue
            center = refine(np.median(centers[ids], axis=0))
            mask = support(center)
            seeds[mask] = False
            # 车头、车尾观测有时形成两个初始中心，若多数视线重复则合并。
            if any(np.linalg.norm(center-other) <= camera_cfg.CAR_WIDTH or
                   (mask & used).sum() > 0.5*mask.sum() for other, used in zip(points, supports)):
                continue
            points.append(center)
            supports.append(mask)

        results = []
        if not points:
            return results
        # 射线可能经过多辆车，只给横向和纵向综合偏差最小的一辆计票。
        costs = []
        for point, mask in zip(points, supports):
            cost = abs(normals @ point-rhs) + np.linalg.norm(centers-point, axis=1)/tolerance
            costs.append(np.where(mask, cost, np.inf))
        costs = np.array(costs)
        keep = np.isfinite(costs.min(axis=0))
        owner = costs.argmin(axis=0)
        for i, point in enumerate(points):
            # 对同一台相机的同一帧只取与此位置最吻合的框。
            best = {}
            for j in np.flatnonzero(keep & (owner == i)):
                key = hits[j]["camera"], hits[j]["time_s"]
                if key not in best or costs[i, j] < costs[i, best[key]]:
                    best[key] = j
            views = [hits[j].copy() for j in best.values()]
            sightings = len({d["time_s"] for d in views})
            if sightings < cfg.MIN_OBSERVATIONS:
                continue
            views.sort(key=lambda d: (d["score"], d["box"][3]), reverse=True)
            zone, region_id = self._zone(point)
            if distant:
                if zone != "禁停区" or sightings < cfg.DISTANT_MIN_TIMES:
                    continue
                proof = _distant_stationary(views, point)
                if proof is None:
                    continue
                center, reliable, outline = proof
                # 远景不能用于精细的越线判定，要求整个候选车身在禁停区内部。
                if (self._zone(center) != (zone, region_id) or not any(
                        r["type"] == 1 and r["id"] == region_id and
                        poly.boundary.distance(Point(outline["x"], outline["y"])) >
                        .5*math.hypot(outline["length"], outline["width"]) + .5
                        for r, poly in self.zones)):
                    continue
                span = reliable[-1]["time_s"] - reliable[0]["time_s"]
                results.append(dict(center=center.round(2).tolist(), zone=zone, region_id=region_id,
                                    static_times=len(reliable), static_span_s=round(span, 3),
                                    sightings=len(reliable), distant_outline=outline,
                                    views=sorted(reliable, key=lambda v: -v["score"])[:24]))
                continue
            # 这些框仍完整送入运动跟踪，停车图不能拿它们当静止证据。
            close = [v for v in views if not v["coarse"] and v.get("appearance") != "traffic"]
            fixed = stationary(close)
            if guidance:
                if region_id is None:
                    continue
                xy = tuple(point.round(2).tolist())
                if fixed:
                    self.reviewable.add(xy)
                else:
                    directions = rays[list(best.values())]
                    # 只在足够多的时刻和不同视角都支持时采纳远车提示。
                    if sightings < 8 or np.linalg.eigvalsh(directions.T @ directions / len(views))[0] < .025:
                        continue
                results.append(xy)
                continue
            if not fixed:
                self.stats["transient"] += 1
                continue
            times = {v["time_s"] for v in close}
            results.append(dict(center=point.round(2).tolist(), zone=zone, region_id=region_id,
                                static_times=len(times), static_span_s=round(max(times)-min(times), 3),
                                sightings=sightings, views=views[:24], silhouettes=views[:200]))
            self.stats["assigned"] += len(views)
            if claimed is not None:
                claimed.update(best.values())
        if guidance:
            return sorted(results)
        return sorted(results, key=lambda d: d["center"])

