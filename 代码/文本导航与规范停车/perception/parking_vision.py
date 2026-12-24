"""在前相机中复核已知车位。按场景标定投影可见地面，排除遮挡或未知区域。"""

import math

import cv2
import numpy as np

import config
from perception.camera import GroundProjection


def _ground(image, camera, pose, xy, *, open_campus=False):
    """以原始分辨率检查车位和库尾，沿用行驶阶段的前视投影。"""
    x, y, heading = pose
    c, s = math.cos(heading), math.sin(heading)
    model = GroundProjection.from_camera(camera, image.shape)
    delta = xy - (x, y)
    depth, u, v = model.project(
        delta[..., 0] * c + delta[..., 1] * s, delta[..., 0] * s - delta[..., 1] * c
    )
    # 不用车头、图像边缘或远处几乎落在地平线上的像素。
    visible = (
        (depth > 1.5) & (u > 2 / 640) & (u < 637 / 640)
        & (v < 402 / 480) & (v > model.cy + 10 / 480)
    )
    height, width = image.shape[:2]
    samples = cv2.remap(
        image, (u * width).astype("f"), (v * height).astype("f"), cv2.INTER_LINEAR
    )
    h, sat, val = cv2.split(cv2.cvtColor(samples, cv2.COLOR_BGR2HSV))
    ground = (val > 48) & (val < 249) & (sat < 108) & ((sat < 23) | ((h >= 5) & (h <= 39)))
    if open_campus:
        # 园区沥青与水泥路面常带冷色调，低饱和时色相不可靠。
        # 保留黑屏、过曝及高饱和区域的遮挡判定，不放宽可见范围与各分块通过率。
        asphalt = (val >= 34) & (val < 125) & (sat <= 50)
        concrete = (val >= 125) & (val < 249) & (sat <= 40)
        ground |= asphalt | concrete
    return visible, ground & visible


def _strip(origin, heading, along, half_width):
    axis = np.array([math.cos(heading), math.sin(heading)])
    left = np.array([-axis[1], axis[0]])
    return (
        np.array(origin)
        + along[:, None, None] * axis
        + np.linspace(-half_width, half_width, 23)[None, :, None] * left
    )


def bay_ground(image, camera, pose, bay, *, open_campus=False):
    """在进入前同时检查车位内部和最深处外的 0.5 米，不能只看到库口就通过。"""
    along = np.linspace(-bay.length / 2 + 0.16, bay.length / 2 + config.BODY_MARGIN_M, 25)
    xy = _strip((bay.x, bay.y), bay.heading, along, bay.width / 2 - 0.1)
    visible, ground = _ground(image, camera, pose, xy, open_campus=open_campus)
    # 每个小区至少大部分符合地面特征，容许细白线、小块污渍和标线。
    tiles = [
        part.mean() for row in np.array_split(ground, 5) for part in np.array_split(row, 3, axis=1)
    ]
    fraction, worst = float(ground.mean()), float(min(tiles))
    return {
        "visible": bool(visible.all()),
        "ground_fraction": round(fraction, 3),
        "min_patch": round(worst, 3),
        "clear": bool(visible.all() and fraction >= 0.85 and worst >= 0.62),
    }


def near_ground(image, camera, pose, bay, width, *, confirmed=False, open_campus=False):
    """进库后远处会被立面占据，改为只采样当前车头到库尾的可见地面。"""
    along, _, _ = bay.errors(pose)
    end = min(7.5, -along + bay.length / 2 + config.BODY_MARGIN_M)
    model = GroundProjection.from_camera(camera, image.shape)
    begin = model.x + (
        model.near_depth + abs(math.sin(model.yaw)) * (width / 2 + abs(model.y))
    ) / math.cos(model.yaw)
    if end < begin:
        # 只有已通过整库多帧复核才能进入车头盲区，SDK 物体仍须逐帧复核。
        return confirmed
    xy = _strip(pose[:2], pose[2], np.linspace(begin, end, 16), width / 2)
    visible, ground = _ground(image, camera, pose, xy, open_campus=open_campus)
    # 细长遮挡会被整条通道的均值稀释。按左、中、右分区复核库口，仍容许细标线。
    lanes = np.array_split(ground, 3, axis=1)
    return bool(visible.all() and ground.mean() >= 0.77 and ground.mean(axis=1).min() >= 0.48
                and min(lane.mean() for lane in lanes) >= 0.62)
