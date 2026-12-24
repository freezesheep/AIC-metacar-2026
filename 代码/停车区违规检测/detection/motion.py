"""短时运动估计。只发布一个有时效的移动障碍，不给它分配停车编号。"""
import math

import numpy as np

from perception.settings import CAR_LENGTH
from . import settings as cfg


class Motion:
    def __init__(self):
        self.tracks = []
        self.latest = None

    def obstacle(self, time):
        """控制线程只读一次不可变快照。观测中断后不再用旧位置避障。"""
        state = self.latest
        if state is None:
            return None
        t, x, y, vx, vy = state
        dt = time - t
        if 0 <= dt <= cfg.MOTION_GAP_S:
            return x + vx*dt, y + vy*dt
        return None

    def observe(self, hit):
        if hit["coarse"]:
            return
        t = hit["time_s"]
        self.tracks = [track for track in self.tracks
                       if 0 <= t-track[-1]["time_s"] <= cfg.MOTION_GAP_S]
        # 同一图中的两个框不能互相接续。换镜头时重新估计，避免投影跳变形成假速度。
        choices = []
        for track in self.tracks:
            last = track[-1]
            dt = t-last["time_s"]
            if last["camera"] != hit["camera"] or dt <= 0:
                continue
            distance = math.dist(last["center"], hit["center"])
            if distance <= min(3., 1.2+6*dt):
                choices.append((distance, track))
        if not choices:
            self.tracks.append([hit])
            return
        track = min(choices, key=lambda item: item[0])[1]
        if track[-1].get("moving"):
            # 已确认的移动车短暂停住时，关联尚未中断，仍不登记成停车点。
            hit["moving"] = True
            self.latest = (t, *hit["center"], 0., 0.)
        track.append(hit)
        window = [v for v in track if t-v["time_s"] <= cfg.MOTION_WINDOW_S]
        span = t-window[0]["time_s"]
        if len(window) < 4 or span < .7:
            return
        # 用多帧线性拟合抑制车底像素抖动。主车移动已由相机外参和每帧位姿补偿。
        times = np.array([v["time_s"] for v in window])
        xy = np.array([v["center"] for v in window])
        dt = times-times.mean()
        velocity = (dt @ xy)/(dt @ dt)
        travel = np.linalg.norm(velocity)*span
        if travel < cfg.MOTION_MIN_TRAVEL_M:
            return
        # 车底深度随角度漂移时，各帧中心视线仍穿过同一个位置。
        # 只有纵向变化时要求更长的位移，避免把这种深度误差认成运动。
        rays = np.asarray([v["ray"] for v in window])
        normals = np.column_stack((-rays[:, 1], rays[:, 0]))
        origins = np.asarray([v["origin"][:2] for v in window])
        lateral = abs(((xy.mean(axis=0)-origins)*normals).sum(axis=1))
        if lateral.mean() < .30 and travel < CAR_LENGTH:
            return
        fitted = xy.mean(axis=0) + dt[:, None]*velocity
        if np.mean(np.sum((xy-fitted)**2, axis=1)) > cfg.MOTION_MAX_RESIDUAL_M**2:
            return
        # 回收该段最初尚未判明的观测，避免每经过一处就留下停车点。
        for v in track:
            v["moving"] = True
        self.latest = (t, *map(float, fitted[-1]), *map(float, velocity))


def stationary(near):
    """同一世界位置必须有持续近景支持。远景射线可能恰好穿过移动轨迹。"""
    times = {v["time_s"] for v in near}
    if len(times) < 2:
        return False
    span = max(times)-min(times)
    if len(times) >= cfg.STATIC_NEAR_TIMES and span >= cfg.STATIC_MIN_SPAN_S:
        return True
    # 稀疏采样时可由分离的观察位置或连续重合的车心确认。
    if span < 1.:
        return False
    xy = np.asarray([v["center"] for v in near])
    spread = np.linalg.norm(np.ptp(xy, axis=0))
    baseline = np.ptp([v["origin"][:2] for v in near], axis=0)
    return ((np.linalg.norm(baseline) > 3. and spread <= cfg.MAX_TRACK_SHIFT)
            or (spread <= .55 and len(times) >= 3 and span >= cfg.STATIC_MIN_SPAN_S))
