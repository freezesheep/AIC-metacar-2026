"""前视路面与泊车共用的投影。图像坐标用宽、高的比例表示，原图不做拉伸。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import config


def _finite(n):
    return isinstance(n, (float, int)) and math.isfinite(n)


def _positive(n):
    return _finite(n) and n > 0


def _intrinsics(cam, width, height):
    k = cam.get("intrinsic_matrix") or []
    if len(k) == 9 and all(_positive(k[i]) for i in (0, 2, 4, 5)):
        w, h = cam.get("image_width"), cam.get("image_height")
        # 某些帧的标称尺寸与解码尺寸不同。主点可以区分 K 所用的像素坐标系。
        sizes = [(width, height)]
        if _positive(w) and _positive(h):
            sizes.append((w, h))
        w, h = min(sizes, key=lambda s: abs(k[2] / s[0] - 0.5) + abs(k[5] / s[1] - 0.5))
        cx, cy = k[2] / w, k[5] / h
        if 0.15 < cx < 0.85 and 0.15 < cy < 0.8:
            fx, fy = k[0] / w, k[4] / h
            # MetaCar 用同一 FOV 按宽、高分别生成 K，实测渲染图却是方形像素。
            # 以实采的垂直焦距为基准，避免把标称 fx=184.75 当成实测 124。
            if math.isclose(fx, fy, rel_tol=0.01) and w != h:
                return _render_focal(fy, width, height, cx, cy, "metacar_k")
            return fx, fy, cx, cy, "intrinsic_matrix"
    fov = cam.get("fov")
    if _positive(fov) and fov < 180:
        fy = 0.5 / math.tan(math.radians(fov / 2))
        return _render_focal(fy, width, height, 0.5, 0.5, "fov")
    raise ValueError("前视相机内参和视场角均不可用")


def _render_focal(nominal_fy, width, height, cx, cy, source):
    reference = 0.5 / math.tan(math.radians(120 / 2))
    fy = (config.EFFECTIVE_FOCAL_PX / 480) * nominal_fy / reference
    return fy * height / width, fy, cx, cy, source


@dataclass(frozen=True)
class GroundProjection:
    fx: float
    fy: float
    cx: float
    cy: float
    source: str
    x: float
    y: float
    z: float
    yaw: float

    @classmethod
    def from_camera(cls, cam, shape):
        h, w = shape[:2]
        p, r = cam["position"], cam["orientation"]
        if not all(_finite(v) for v in (p["x"], p["y"], p["z"])) or p["z"] <= 0:
            raise ValueError("前视相机安装位置无效")
        # 当前模型按平装相机投影。侧视、俯视或翻转相机不能冒充前视。
        if not all(
            _finite(r[k]) and abs(math.remainder(r[k], 360)) <= limit
            for k, limit in (("ori_x", 1), ("ori_y", 1), ("ori_z", 3))
        ):
            raise ValueError("相机朝向不适用于水平前视投影")
        intrinsics = _intrinsics(cam, w, h)
        yaw = math.radians(math.remainder(r["ori_z"], 360))
        return cls(*intrinsics, p["x"], p["y"], p["z"], yaw)

    def project(self, forward, right):
        """输入车辆中心坐标系的地面点，输出相机深度及归一化 u、v。"""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        along, across = forward - self.x, right + self.y
        depth = along * c + across * s
        divisor = np.maximum(depth, 0.1)
        u = self.cx + self.fx * (across * c - along * s) / divisor
        v = self.cy + self.fy * self.z / divisor
        return depth, u, v

    @property
    def near_depth(self):
        # 预留车头和插值边界，窄视场的最近可见地面更远。
        return max(1.52, self.fy * self.z / (400 / 480 - self.cy))

    def compatible(self, other):
        return (
            math.dist((self.x, self.y, self.z), (other.x, other.y, other.z)) <= 0.02
            and abs(self.yaw - other.yaw) <= math.radians(0.25)
            and max(abs(self.cx - other.cx), abs(self.cy - other.cy)) < 0.01
            and math.isclose(self.fx, other.fx, rel_tol=0.02)
            and math.isclose(self.fy, other.fy, rel_tol=0.02)
        )
