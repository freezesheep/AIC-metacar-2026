"""在当前车体坐标下保留短时地面观测，障碍物的时空占用另行计算。"""
from collections import deque
import math

import cv2
import numpy as np

from fusion.geometry import SIZE, PIXEL_TO_EGO

# 0 未知，4/5 为跟踪器绘制的障碍，均不提供新的地面证据。6 为主车已占据的地面。
_LABELS = np.array([0, 1, 2, 3, 0, 0, 1, 7], dtype=np.uint8)
_PAINT = np.array([0., 0., .30, .55, 0., 0., 0., 0.], dtype=np.float32)


def _pose(sample):
    data = sample["pose_gnss"]
    t = float(sample["scene_status"]["used_time"])
    x, y = float(data["pos_x"]), float(data["pos_y"])
    yaw = -math.radians(float(data["ori_z"]))
    if not all(math.isfinite(v) for v in (t, x, y, yaw)):
        raise ValueError("需要有限的仿真时间、主车坐标与航向")
    c, s = math.cos(yaw), math.sin(yaw)
    to_world = np.array([[c, -s, x], [s, c, y], [0., 0., 1.]]) @ PIXEL_TO_EGO
    return t, (x, y), yaw, to_world


class RoadMemory:
    """按采集时刻存一组原始小栅格，每次从原图投影，避免连续取整造成漂移。"""

    def __init__(self, ttl_s=1.2):
        if not math.isfinite(ttl_s) or ttl_s <= 0:
            raise ValueError("地面记忆时长必须为正数")
        self.ttl_s = ttl_s
        self.history = deque(maxlen=9)
        self.last = None
        self._digests = {}
        self._state = None

    def update(self, sample, grid):
        """grid 使用第二版融合坐标，7 为调用方明确禁行区。当前观测优先，未知不补成路。"""
        if grid.shape != (SIZE, SIZE) or grid.dtype != np.uint8 or grid.max() >= len(_LABELS):
            raise ValueError("需要 200×200 的 uint8 地面栅格，标号范围 0–7")
        scene = (sample["scene_status"].get("sub_scene_name"), sample.get("main_vehicle", {}).get("id"))
        now, xy, yaw, to_world = _pose(sample)
        if self.last is not None:
            when, old_xy, heading, old_scene = self.last
            dt = now - when
            turn = abs(math.remainder(yaw-heading, 2*math.pi))
            # 场景重置、回放跳转和低速停车场不合理的定位突变不能延续旧路面。
            if scene == old_scene and dt == 0:
                return self._state
            if (scene != old_scene or dt < 0
                    or math.dist(old_xy, xy) > 1.0+10.*dt or turn > .35+2.*dt):
                self.history.clear()
                self._digests.clear()
        self.last = now, xy, yaw, scene
        # 长时间掉帧会让历史栅格全部过期，但相机摘要仍可用于识别卡住的画面。
        while self.history and now-self.history[0][0] > self.ttl_s:
            self.history.popleft()

        # 融合层偶尔将上一张照片投影到当前车体坐标。整组重复时不能给旧证据续期。
        digests = {str(im["id"]):im.get("sha256") for im in sample.get("images", ())}
        repeated = digests and all(v and self._digests.get(k) == v for k,v in digests.items())
        self._digests.update(digests)
        observed = _LABELS[grid]
        if repeated:
            observed[(grid >= 1) & (grid <= 3)] = 0
        labels = observed.copy()
        weight = np.ones(labels.shape, np.float32)
        # 只在没有新地面观测的格子中，以最新历史证据填补空白。图外一律返回未知。
        for stamp, old_uv, old in reversed(self.history):
            missing = labels == 0
            if not missing.any():
                break
            warped = cv2.warpAffine(old, (old_uv @ to_world)[:2], (SIZE, SIZE),
                                    flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            np.copyto(labels, warped, where=missing)
            weight[missing] = max(0., 1.-(now-stamp)/self.ttl_s)

        if observed.any():
            # 在高帧率下保留一个随时更新的末帧，同时为较早的关键帧留空间。
            if len(self.history) >= 2 and self.history[-1][0]-self.history[-2][0] < self.ttl_s/8:
                self.history.pop()
            self.history.append((now, np.linalg.inv(to_world), observed))
        self._state = dict(forbidden=labels == 7, known=(labels > 0) & (labels < 7),
                           paint=_PAINT[labels]*weight)
        return self._state
