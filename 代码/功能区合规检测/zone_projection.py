"""由水平相机车底像素估计地面位置。仅使用本轮标定、主车位姿与地图。"""
from __future__ import annotations

import math
import numpy as np

from zone_approach import local_xy


def zone_for(point, regions, margin=1.2):
    """只确认在单一区域内部且离边界足够远的估计中心，边缘或交叠待核。"""
    hits = []
    for zone in regions:
        if zone["type"] != 2:
            continue
        x, y = local_xy(*point, (zone["pos_x"], zone["pos_y"], zone["ori_z"]))
        gap = min(zone["length"]/2-abs(x), zone["width"]/2-abs(y))
        if gap >= -margin:
            hits.append((zone["id"], gap))
    if len(hits) == 1 and hits[0][1] > margin:
        return hits[0][0]
    return None


def rotation(pose):
    roll, pitch, yaw = (math.radians(pose.get("ori_"+a, 0.)) for a in "xyz")
    c, s = math.cos(yaw), math.sin(yaw)
    a, b = math.cos(pitch), math.sin(pitch)
    p, q = math.cos(roll), math.sin(roll)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ np.array(
        [[a, b*q, b*p], [0, p, -q], [-b, a*q, a*p]])


class View:
    def __init__(self, spec, pose):
        w, h = spec["image_width"], spec["image_height"]
        k = spec["intrinsic_matrix"]
        self.fx, self.fy, self.cx, self.cy = k[0], k[4], k[2], k[5]
        # 640×480、120° 实采中功能区近边投影距地平线约 59 px。
        # 按已知边界深度约 4 m 和安装高 1.91 m，渲染等效方形像素焦距约 124 px。
        if (abs(spec["fov"]-120) < .1 and abs(w/h-4/3) < .01
                and abs(self.fx/w-.288675) < .002 and abs(self.fy/h-.288675) < .002):
            self.fx = self.fy = h*124/480
        if not (self.fx > 0 and self.fy > 0 and 0 < self.cx < w and 0 < self.cy < h):
            raise ValueError("相机标定无效")
        R = rotation(pose)
        self.axes = R @ rotation(spec["orientation"])
        offset = np.array([spec["position"][k] for k in "xyz"])
        self.origin = np.array([pose["pos_x"], pose["pos_y"], 0.]) + R @ offset
        if not (np.isfinite(self.axes).all() and np.isfinite(self.origin).all()
                and .25 < self.origin[2] < 6):
            raise ValueError("相机位姿无效")

    def ground_pixel(self, xy):
        """将已知的地面位置投回本帧，用于核对远处只剩部分车身的目标。"""
        offset = np.array([xy[0], xy[1], 0.]) - self.origin
        forward, left, up = self.axes.T @ offset
        if forward <= 0:
            return None
        return self.cx-self.fx*left/forward, self.cy-self.fy*up/forward

    def ground_contact(self, box):
        """按框底中心估算地面接触点，不能把锥桶或水马当作轿车外推车心。"""
        x, y, w, h = box
        ray = self.axes @ [1., (self.cx-x-w*.5)/self.fx, (self.cy-y-h+1)/self.fy]
        if ray[2] >= -.045:
            return None
        depth = float(-self.origin[2]/ray[2])
        dx, dy = ray[:2]*depth
        distance = math.hypot(dx, dy)
        if not 1 < distance < 32:
            return None
        return ray[:2]*depth, depth, distance

    def locate(self, vehicle):
        contact = self.ground_contact(vehicle["box"])
        if contact is None:
            return None
        _, _, w, h = vehicle["box"]
        (dx, dy), depth, distance = contact
        # 视线斜向车侧时投影更宽。以可见面宽度在半车宽与半车长之间插值。
        span = w*depth**2 / (self.fx*distance)
        if not (.55 < span < 7.0 and .55 < h*depth/self.fy < 3.0):
            return None
        if vehicle.get("vehicle_type") == "三轮车":
            half = max(.75, min(1.45, 2.1-.52*span))
        else:
            half = max(1., min(2.25, 3.3-.57*span))
        foot = self.origin[:2] + [dx, dy]
        center = foot + np.array([dx, dy])*(half/distance)
        return dict(xy=center.round(3).tolist(), foot=foot.round(3).tolist(),
                    distance_m=round(distance+half, 3), span_m=round(span, 2))
