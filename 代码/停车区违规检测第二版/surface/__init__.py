"""停车区路面分割。运行时仅依赖 numpy、OpenCV 和同目录的 surface.npz。"""

from pathlib import Path

import cv2
import numpy as np

__all__ = ["SurfaceModel"]

# 局部明暗跨度反映轮廓，邻域红蓝差帮助区分天空反射、沥青与浅色车漆。
_RANGE = np.searchsorted([12, 23, 38, 64, 97, 139, 178], np.arange(256), side="right").astype(np.uint8)
_TONE = np.searchsorted([119, 125, 133, 141, 150, 168, 200], np.arange(256), side="right").astype(np.uint8) * 8
_WINDOW = np.ones((7, 7), dtype=np.uint8)
_BINS = (8, 8, 32, 32, 32)  # 邻域色差、亮度跨度、R、G、B


def features(bgr: np.ndarray) -> np.ndarray:
    """把每个像素和它的邻域编码成查表索引，训练和推理使用完全相同的特征。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    span = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, _WINDOW)
    diff = cv2.addWeighted(cv2.extractChannel(bgr, 2), 1, cv2.extractChannel(bgr, 0), -1, 128)
    tone = cv2.blur(diff, (9, 9))
    context = cv2.add(cv2.LUT(span, _RANGE), cv2.LUT(tone, _TONE))
    index = np.multiply(context, 32768, dtype=np.int32)
    color = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGR555)
    index += color.view("<u2")[:, :, 0]
    return index


class SurfaceModel:
    """预测可见表面。0 未知/其它，1 地面，2 黄线，3 白线。"""

    def __init__(self, weights=None):
        with np.load(weights or Path(__file__).with_name("surface.npz"), allow_pickle=False) as data:
            if data["version"].item() != 1 or data["labels"].shape != _BINS:
                raise ValueError("地面模型与当前特征版本不兼容")
            self._labels = data["labels"].ravel()

    def predict(self, bgr: np.ndarray, camera_id=None, *, horizon=0.5) -> np.ndarray:
        """输入 uint8 BGR 相机图，输出等尺寸 uint8 标签。horizon 为地平线相对高度。"""
        if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8 or not bgr.size:
            raise ValueError("需要 H×W×3 的非空 uint8 BGR 图像")
        if not 0 <= horizon <= 1:
            raise ValueError("horizon 必须在 [0, 1] 内")
        h, w = bgr.shape[:2]
        start = round(h * horizon)
        result = np.zeros((h, w), np.uint8)
        if start < h:
            top = max(0, start - 4)  # 在地平线附近保留完整邻域
            result[start:] = self._labels[features(bgr[top:])[start - top:]]
        if str(camera_id) == "0":
            # 仅适用于本任务当前的前相机安装位置。侧后相机未见自车盖。
            cv2.ellipse(result, (w // 2, round(h * 1.18)), (max(1, round(.27*w)), max(1, round(.29*h))),
                        0, 0, 360, 0, cv2.FILLED)
        return result
