"""只用于路线排序。本车越线许可仍逐帧由实测灯态和整车净空决定。"""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from core.world import CFG


@dataclass(frozen=True)
class Forecast:
    duration: float
    waits: tuple
    risk: float

    def info(self):
        return {
            "耗时_s": round(self.duration, 2),
            "临界余量代价_s": round(self.risk, 2),
            "灯控": list(self.waits),
        }


class LightClock:
    """根据当前局倒计时修正各进口的绿灯起点。相位冲突时禁用同组推断。"""

    def __init__(self, m):
        self.group = {a.road_id: a.signal_group for a in m.scene.traffic_signal_approaches}
        self.history = {}
        self.period, self.green, self.yellow = CFG["light_profile_s"]
        self.ends = {"green": self.green, "yellow": self.green + self.yellow, "red": self.period}

    def delta(self, t):
        return (t + self.period / 2) % self.period - self.period / 2

    def observe(self, lights, now):
        for rid, lamp in lights.items():
            if rid not in self.group or lamp.color not in self.ends:
                continue
            left = float(lamp.seconds_until_change)
            maximum = {
                "green": self.green,
                "yellow": self.yellow,
                "red": self.period - self.green - self.yellow,
            }[lamp.color]
            if not isfinite(left) or not 0 <= left <= maximum + 0.5:
                self.history.pop(rid, None)
                continue
            anchor = now + left - self.ends[lamp.color]
            old = self.history.get(rid)
            samples = 1
            if old and abs(self.delta(anchor - old[0])) < 0.9:
                samples = old[2] + 1
            self.history[rid] = (anchor, now, samples)

    def origin(self, rid, now):
        if rid not in self.group:
            return None
        direct = self.history.get(rid)
        if direct and now - direct[1] <= 2 * self.period:
            return direct[0]
        # 仅在同组多个进口的倒计时一致时外推，避免借用相位不同的远端路口。
        peers = [
            anchor
            for road, (anchor, stamp, count) in self.history.items()
            if self.group[road] == self.group[rid] and count >= 2 and now - stamp <= 2.5 * self.period
        ]
        if len(peers) < 2:
            return None
        offsets = [self.delta(t - peers[0]) for t in peers]
        if max(offsets) - min(offsets) > 1.0:
            return None
        return peers[0] + float(np.median(offsets))

    def arrival(self, trip, start, now):
        """按行驶方向依次累计停车和再起步时间，不会把第一盏灯的等待漏出后续到达时刻。"""
        delay = risk = 0.0
        waits = []
        for rid, travel, velocity in trip.arrivals:
            arrival = start + travel + delay
            origin = self.origin(rid, now)
            if origin is None:
                wait = 8.0
                source = "缺少灯相"
            else:
                phase = (arrival - origin) % self.period
                # 车辆到线后还须整车通过。接近绿灯尾段的路线不按理想通过时间排名。
                reserve = 2.3 + 5.8 / max(2.5, velocity)
                margin = self.green - phase - reserve
                wait = 0.0 if margin >= 0 else self.period - phase
                if 0 <= margin < 3:
                    risk += (3 - margin) * 5
                if wait > 0:
                    wait += min(3.5, velocity / 2.4)
                source = (
                    "本口"
                    if rid in self.history and now - self.history[rid][1] <= 2 * self.period
                    else "同组"
                )
            delay += wait
            waits.append(
                {"road": rid, "arrival_s": round(arrival, 2), "wait_s": round(wait, 2), "source": source}
            )
        return Forecast(trip.motion + delay, tuple(waits), risk)


def timing(p, speeds, front, vehicle=None):
    """曲率、限速区、锥桶、泊车和车头过线时刻。使用运输车实测的加速能力。"""
    s = p.s
    dual = vehicle is not None and getattr(vehicle, "dual", False)
    if dual:
        ratio = p.k / vehicle.par["curvature"]
        # 与实车转向余量和急弯上限一致，按保守一档的跟踪误差估计到达时间。
        lateral = 1.34 + (CFG["dual_curve_accel"]["Cargo"] - 1.34) * np.clip((.98-ratio)/.29, 0., 1.) * .8
        cruise = min(CFG["dual_cruise_kmh"] / 3.6, vehicle.max_speed)
        v2 = np.minimum(cruise**2, np.maximum(2.25**2, lateral / np.maximum(p.k, 1e-5)))
        v2[ratio > .80] = np.minimum(v2[ratio > .80], 3.05**2)
    else:
        v2 = np.minimum(CFG["cruise"] ** 2, np.maximum(2.25**2, 1.15 / np.maximum(p.k, 1e-5)))
    for start, end, _, limit, _ in speeds.intervals(p):
        zone = (s >= start - 8) & (s <= end + 8)
        v2[zone] = np.minimum(v2[zone], (min(CFG["zone_target_kmh"], limit - 0.2) / 3.6) ** 2)
    for x, half in p.slow:
        slow = (s >= x - half - 16) & (s <= x + half + 10)
        v2[slow] = np.minimum(v2[slow], (3.35 if dual and half < 2 else 2.95)**2)
    d = s[-1] - s
    dock = d <= 8
    v2[dock] = np.minimum(v2[dock], np.clip(d[dock] * 0.65, 0.26, 1.35) ** 2)
    v2[0] = 1
    v2[-1] = 0
    v2 = np.minimum.accumulate(v2 - 2.55 * s) + 2.55 * s
    v2 = np.minimum.accumulate((v2 + 3.2 * s)[::-1])[::-1] - 3.2 * s
    v = np.sqrt(np.maximum(v2, 0.01))
    time = np.r_[0, np.cumsum(2 * np.diff(s) / (v[1:] + v[:-1]))]
    p.travel_seconds = time
    arrivals = tuple(
        (rid, float(np.interp(x - front, s, time)), float(np.interp(x - front, s, v)))
        for rid, x in sorted(p.lights, key=lambda pair: pair[1])
        if x > front
    )
    return float(time[-1]) + CFG["park_dwell_s"], arrivals
