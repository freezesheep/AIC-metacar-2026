"""平坦停车场内的多相机针孔模型。主车局部轴为前、左、上，SDK 航向顺时针。"""

from __future__ import annotations

import math
import cv2
import numpy as np

from . import settings as cfg


def _rotation(orientation):
    roll, pitch, yaw = (math.radians(float(orientation.get(f"ori_{axis}", 0))) for axis in "xyz")
    # 右手世界坐标下，偏航需要取反。正俯仰指向下，正滚转左侧上抬。
    c, s = math.cos(-yaw), math.sin(-yaw)
    a, b = math.cos(pitch), math.sin(pitch)
    p, q = math.cos(roll), math.sin(roll)
    return (np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @
            np.array([[a, 0, b], [0, 1, 0], [-b, 0, a]]) @
            np.array([[1, 0, 0], [0, p, -q], [0, q, p]]))


def _intrinsics(cam, w, h):
    if str(cam["id"]) in cfg.CALIBRATION:
        fx, fy, cx, cy = cfg.CALIBRATION[str(cam["id"])]
        return fx * w, fy * h, cx * w, cy * h, "calibrated"
    k = cam.get("intrinsic_matrix") or ()
    if len(k) == 9 and all(k[i] and math.isfinite(k[i]) and k[i] > 0 for i in (0, 2, 4, 5)):
        sizes = [(w, h)]
        if cam.get("image_width", 0) > 0 and cam.get("image_height", 0) > 0:
            sizes.append((cam["image_width"], cam["image_height"]))
        iw, ih = min(sizes, key=lambda wh: abs(k[2] / wh[0] - 0.5) + abs(k[5] / wh[1] - 0.5))
        fx, fy, cx, cy = k[0] * w / iw, k[4] * h / ih, k[2] * w / iw, k[5] * h / ih
        if iw != ih and math.isclose(k[0] / iw, k[4] / ih, rel_tol=0.01):
            focal = k[4] * cfg.METACAR_FOCAL_SCALE
            return focal * w / iw, focal * h / ih, cx, cy, "metacar_prior"
        return fx, fy, cx, cy, "intrinsic_matrix"
    if cam.get("fov") and 1.0 < cam["fov"] < 179:
        f = h * 0.5 * cfg.METACAR_FOCAL_SCALE / math.tan(math.radians(cam["fov"]) / 2)
        return f, f, w / 2, h / 2, "fov_prior"
    raise ValueError("缺少有效相机内参和视场角")


class Camera:
    def __init__(self, cam, pose, shape):
        self.id = str(cam["id"])
        self.h, self.w = shape[:2]
        self.fx, self.fy, self.cx, self.cy, self.source = _intrinsics(cam, self.w, self.h)
        if not (self.fx > 0 and self.fy > 0 and 0 < self.cx < self.w and 0 < self.cy < self.h):
            raise ValueError("焦距或主点无效")
        rot = _rotation(pose)
        offset = np.array([float(cam["position"][k]) for k in "xyz"])
        self.origin = np.array([pose["pos_x"], pose["pos_y"], 0.0], dtype=float) + rot @ offset
        self.orientation = rot @ _rotation(cam["orientation"])
        self.yaw = math.remainder(float(cam["orientation"]["ori_z"]), 360)
        self.forward = self.orientation[:2, 0]
        self.right = -self.orientation[:2, 1]
        if not (0.2 < self.origin[2] < 6 and np.isfinite(self.origin).all()
                and np.isfinite(self.orientation).all()):
            raise ValueError("相机高度或位姿无效")
        # [X,Y,1] → [u*depth,v*depth,depth]。地面 z=0，最后一列抵消安装偏移。
        pinhole = np.array([[self.cx, -self.fx, 0], [self.cy, 0, -self.fy], [1, 0, 0]])
        self.matrix = pinhole @ self.orientation.T @ np.column_stack((np.eye(3)[:, :2], -self.origin))
        self.inverse = np.linalg.inv(self.matrix)

    @staticmethod
    def _transform(points, matrix):
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        h = points @ matrix[:, :2].T + matrix[:, 2]
        projected = np.full((len(points), 2), np.nan)
        np.divide(h[:, :2], h[:, 2:], out=projected, where=h[:, 2:] > 1e-7)
        return projected

    def project(self, points):
        """世界平面点转实际图像像素，相机背后返回 NaN。"""
        return self._transform(points, self.matrix)

    def ground(self, pixels):
        """只反投影地面接触点。不可用于贴纸、车顶或车身框上沿。"""
        return self._transform(pixels, self.inverse)

    def view(self):
        """可作近距离巡检的地面视锥。仅用于安排视点，不能证明空位。"""
        half = math.tan(math.radians(cfg.VIEW_HALF_ANGLE)) * self.fx
        left, right = max(1, self.cx - half), min(self.w - 2, self.cx + half)
        top, bottom = 1, self.h * cfg.MAX_OCCLUSION_ROW
        # 过远处的像素先在图像坐标系按逆深度约束裁切，避免跨越地平线。
        rect = np.float64([[left, top], [right, top], [right, bottom], [left, bottom]])
        d = rect @ self.inverse[2, :2] + self.inverse[2, 2] - 1 / cfg.MAX_VIEW_DEPTH
        points = []
        for i, p in enumerate(rect):
            j = i - 1
            if (d[i] >= 0) != (d[j] >= 0):
                points.append(p + (rect[j] - p) * d[i] / (d[i] - d[j]))
            if d[i] >= 0:
                points.append(p)
        return self.ground(points).tolist() if len(points) >= 3 else []

    def calibration(self, world, pixels):
        """由对应地标反求 fx/w,fy/h,cx/w,cy/h，可填入 settings.CALIBRATION。
        至少四对分布于不同横向、纵深位置的车位线角点，返回每点像素 RMS 误差。
        """
        ground = np.asarray(world, dtype=float).reshape(-1, 2)
        uv = np.asarray(pixels, dtype=float).reshape(-1, 2)
        if len(ground) != len(uv) or len(ground) < 4 or not np.isfinite(uv).all():
            raise ValueError("至少需要四对有效地标")
        xyz = (np.column_stack((ground, np.zeros(len(ground)))) - self.origin) @ self.orientation
        if np.min(xyz[:, 0]) <= 0 or not np.isfinite(xyz).all():
            raise ValueError("地标必须在相机前方")
        ratios = -xyz[:, 1:] / xyz[:, 0:1]
        if np.min(np.ptp(ratios, axis=0)) < 0.05:
            raise ValueError("地标分布过窄，无法拟合")
        (fx, cx), (fy, cy) = [np.polyfit(ratios[:, i], uv[:, i], 1) for i in (0, 1)]
        rms = np.sqrt(np.mean(np.sum((ratios * [fx, fy] + [cx, cy] - uv) ** 2, axis=1)))
        if fx <= 0 or fy <= 0 or not (0 < cx < self.w and 0 < cy < self.h):
            raise ValueError("拟合出的焦距或主点无效，请检查点对")
        return [float(v) for v in (fx / self.w, fy / self.h, cx / self.w, cy / self.h)], float(rms)
