"""沿停车排反投影白线。分隔线之间须有端线相连，未看到的格子不补齐。"""
import math

import cv2
import numpy as np

from . import settings as cfg
from .parking_line import axes, is_slot, _world_slot


def _stripes(counts, minimum, ppm):
    """将同一条漆线的多列像素压缩为一条中心线。"""
    hits = np.flatnonzero(counts >= minimum)
    if len(hits):
        for group in np.split(hits, np.flatnonzero(np.diff(hits) > 1)+1):
            if len(group) <= 0.40*ppm:
                yield float(np.average(group, weights=counts[group]))


def _outlines(image, camera, region):
    mid = np.array([region["pos_x"], region["pos_y"]])
    l, w = region["length"], region["width"]
    span, depth = max(l, w), min(l, w)
    u, v = axes(region) if l >= w else axes(region)[::-1]
    along, transverse = (camera.origin[:2]-mid) @ np.array([u, v]).T
    if transverse > 0:
        v = -v
    # 从车排侧面观察，避免远处像素与低掠角反投影产生虚假长边。
    distance = abs(transverse)-depth/2
    if not 0.7 <= distance <= cfg.MAX_VIEW_DEPTH*0.65 or camera.forward @ v < .65:
        return
    ppm = cfg.BEV_PIXELS_PER_M
    margin = .8
    left = max(along-5., -span/2-margin)
    right = min(along+5., span/2+margin)
    if right-left < cfg.SLOT_WIDTH_RANGE[0]:
        return
    origin = mid + left*u - (depth/2+margin)*v
    world = np.eye(3)
    world[:2] = np.column_stack((u/ppm, v/ppm, origin))
    size = round((right-left)*ppm), round((depth+2*margin)*ppm)
    ground = cv2.warpPerspective(image, camera.matrix @ world, size,
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    gray = cv2.cvtColor(ground, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(ground, cv2.COLOR_BGR2HSV)[:, :, 1]
    # 中性白色且局部亮于地面，排除黄网格、大块反光和阴影。
    contrast = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((13, 13), np.uint8))
    mask = (gray >= 187) & (sat < 70) & (contrast >= 17)
    pad = round((margin + .5)*ppm)
    votes = mask[pad:-pad].sum(axis=0)
    sides = list(_stripes(votes, max(cfg.LINE_MIN_M, .20*depth)*ppm, ppm))
    for a, b in zip(sides, sides[1:]):
        width = (b-a)/ppm
        if not cfg.SLOT_WIDTH_RANGE[0] <= width <= cfg.SLOT_WIDTH_RANGE[1]:
            continue
        # 两条相邻长边可能属于不同车位，必须在近端看到横向连线。
        slab = mask[:, round(a)+3:round(b)-2]
        ends = list(_stripes(slab.sum(axis=1), .87*slab.shape[1], ppm))
        near = [y/ppm - margin for y in ends if y/ppm < 2*margin]
        far = [y/ppm - margin for y in ends if y/ppm > depth]
        if len(near) != 1:
            continue
        x = left+(a+b)/(2*ppm)
        if abs(x-along) > 3.5:
            continue
        y0 = near[0]-depth/2
        y1 = far[0]-depth/2 if len(far) == 1 else None
        if transverse > 0:
            y0, y1 = (-y1 if y1 is not None else None), -y0
        yield x, width, y0, y1


class SlotMap:
    def __init__(self, regions):
        self.rows = [(r, []) for r in regions if r["type"] == 0 and not is_slot(r)
                     and cfg.SLOT_LENGTH_RANGE[0] <= min(r["width"], r["length"]) <= cfg.SLOT_LENGTH_RANGE[1]]
        self.stats = dict(images=0, observations=0, slots=0, shared_end=0)

    def observe(self, image, camera, time):
        if image is None or image.shape != (camera.h, camera.w, 3):
            raise ValueError("车位恢复需要与相机分辨率一致的 BGR 图")
        self.stats["images"] += 1
        for region, groups in self.rows:
            for x, width, y0, y1 in _outlines(image, camera, region):
                group = next((g for g in groups if abs(g[0][0]-x) < .7), None)
                if group is None:
                    group = []
                    groups.append(group)
                if not group or group[-1][-1] != time:
                    group.append((x, width, y0, y1, camera.origin[:2].copy(), time))
                    self.stats["observations"] += 1

    def slots(self):
        slots = []
        self.stats["shared_end"] = 0
        for region, groups in self.rows:
            along_length = region["length"] >= region["width"]
            u, v = axes(region) if along_length else axes(region)[::-1]
            mid = np.array([region["pos_x"], region["pos_y"]])
            yaw = region["ori_z"] + (90 if along_length else 0)
            stable = []
            for group in sorted(groups, key=lambda g: g[0][0]):
                if len(group) < 3 or max(math.dist(r[4], group[0][4]) for r in group) < .5:
                    continue
                data = np.asarray([row[:4] for row in group], dtype=float)
                if np.std(data[:, 0]) > .30 or np.std(data[:, 1]) > .18:
                    continue
                ends = []
                for values in data[:, 2:].T:
                    valid = values[np.isfinite(values)]
                    ends.append(float(np.median(valid)) if len(valid) >= 2 and valid.std() < .20 else None)
                stable.append((*np.median(data[:, :2], axis=0), *ends))

            # 车身遮挡了另一端时，只借用同排多个完整格都支持的共线端点。
            full = [s for s in stable if None not in s]
            common = np.median(full, axis=0) if len(full) >= 2 else None
            for i, (x, width, y0, y1) in enumerate(stable):
                shared = y0 is None or y1 is None
                if shared:
                    if common is None or (y0 is None and y1 is None):
                        continue
                    if max(abs(value-reference) for value, reference in
                           zip((width, y0, y1), common[1:]) if value is not None) > .20:
                        continue
                    k = 2 if y0 is None else 3
                    if sum(abs(s[k]-common[k]) < .15 for s in full) < max(2, .67*len(full)):
                        continue
                    if y0 is None:
                        y0 = common[k]
                    else:
                        y1 = common[k]
                if any(abs(x-s[0]) < (width+s[1])/2-.15 and x != s[0] for s in stable):
                    continue
                center = mid + x*u + (y0+y1)/2*v
                slot = _world_slot(region, center, y1-y0, width, yaw, i)
                if is_slot(slot):
                    slots.append(slot)
                    self.stats["shared_end"] += int(shared)
        self.stats["slots"] = len(slots)
        return slots
