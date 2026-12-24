"""在第二版根目录运行 python -B -m fusion.evaluate_association。

从相机投影后的世界坐标观测开始，检验关联和滤波。只给评分器目标真值，
两版跟踪器收到相同的乱序观测，各自持有独立副本。无需照片或仿真连接。

每个场景长 8 秒，首秒仅预热。以目标帧为单位，包含遮挡期间的外推，
只评估已确认轨迹。真值每次匹配到不同于上次的 ID 即记一次切换。
静止误判率和运动召回率的分母包括未知、漏检与短时遮挡。
弱检测场景主动注入高密度碎片以检查压力下的稳定性，不代表实采频率。
"""
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from artifacts.temporal_baseline.fusion.tracking import Tracker as PreviousTracker
from .geometry import Observation
from .tracking import Tracker

ROOT = Path(__file__).resolve().parents[1]
SCENES = ("crossing", "parallel", "oncoming", "parked", "camera_handoff",
          "weak_clutter", "restart", "uneven_time")
SEED = 14219
GATE = 1.35  # 真值中心与轨迹中心之间的最大允许距离，米


def centers(scene, t):
    """局部平面真值。交叉通行的两车分时过路口，相邻车道间隔至少 2.7 m。"""
    if scene == "crossing":
        return [(3.*(t-2.5), 5.), (0., 5.+2.8*(t-5.7))]
    if scene == "parallel":
        return [(v*(t-4.), y) for v, y in ((2.4, 5.), (2.9, 7.8), (2.6, 10.6))]
    if scene == "oncoming":
        return [(2.8*(t-4.), 5.), (-3.2*(t-4.), 7.8), (0., 10.6)]
    if scene == "parked":
        return [(10., y) for y in (-4.05, -1.35, 1.35, 4.05)]
    if scene == "camera_handoff":
        return [(r*math.cos(a), r*math.sin(a)) for r, a in
                ((7., .38*t-.47), (10.5, 2.3-.29*t))]
    if scene == "weak_clutter":
        return [(9., 2.7*(t-4.)), (12., .1), (6., -4.)]
    if scene == "restart":
        u = min(2., max(0., t-3.))
        return [(8., -4.+.65*u*u+2.6*max(0., t-5.)), (10.8, -4.)]
    if scene == "uneven_time":
        return [(3.7*(t-4.), 7.), (2.1*(t-4.), 10.), (-3.1*(t-4.), 4.)]
    raise ValueError(scene)


def frames(scene, seed):
    rng = np.random.default_rng(seed)
    a = rng.uniform(-math.pi, math.pi)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    origin = rng.uniform(-40., 40., size=2)
    # 相机坐标系相对局部轨迹随机转向，覆盖前右左后视野交接。
    heading = rng.uniform(-math.pi, math.pi)
    if scene == "crossing":
        origin_ego = np.array([-4., -1.])
    else:
        origin_ego = np.zeros(2)
    t = 0.
    while t <= 8.:
        points = np.array(centers(scene, t))
        speeds = np.linalg.norm((points-np.array(centers(scene, t-.001)))*1000., axis=1)
        truth = origin+points@rot.T
        full = set()
        observations = []
        bias = rng.normal(0., .06, 2)  # 同帧全部相机共用主车定位抖动
        for k, xy in enumerate(truth):
            # 短时遮挡、掉帧与边缘裁切。保留其余目标以测试错误关联。
            hidden = ((scene == "crossing" and abs(t-(2.5+3.2*k)) < .36)
                      or (scene in ("parallel", "oncoming") and k == 1 and abs(t-4.) < .43)
                      or (scene == "camera_handoff" and k == 0 and 5. < t < 5.55))
            if hidden or rng.random() < (.18 if scene == "weak_clutter" else .055):
                continue
            direction = points[k]-origin_ego
            dist = np.linalg.norm(direction)
            ray = rot@direction/dist
            angle = math.atan2(direction[1], direction[0])-heading
            for cam, offset in zip("0213", (0., math.pi/2, -math.pi/2, math.pi)):
                offaxis = abs(math.remainder(angle-offset, 2.*math.pi))
                if offaxis > math.radians(60):
                    continue
                partial = offaxis > math.radians(52) or rng.random() < .04
                weak = rng.random() < (.6 if scene == "weak_clutter" else .12)
                score = rng.uniform(.25, .53) if weak else rng.uniform(.73, .98)
                sigma = math.hypot(.23, .0035*dist**2, .27*weak, 1.35*partial)
                # 框底像素误差主要放大纵深方向的不确定度。
                noise = rng.normal(0., .32*sigma, 2) + ray*rng.normal(0., .78*sigma)
                observations.append((xy+bias+noise, score, sigma, cam, partial))
                if not partial:
                    full.add(k)
                if scene == "weak_clutter" and rng.random() < .34:
                    # 同一相机中车身碎片和旁侧虚警，缺少跨帧稳定性。
                    clutter = xy+rng.normal(0., 1.30, 2)
                    observations.append((clutter, rng.uniform(.25, .42), .84, cam, False))
        rng.shuffle(observations)
        yield t, truth, speeds, full, observations
        t += rng.uniform(.095, .48) if scene == "uneven_time" else rng.uniform(.14, .26)


def assign(truth, tracks):
    """少量真值的精确匹配，先最多配对，再最小化总距离。独立于被测关联器。"""
    states = {0: (0., {})}
    for item in tracks:
        before = tuple(states.items())
        for k, xy in enumerate(truth):
            d = math.dist(xy, item["xy_m"])
            if d > GATE:
                continue
            # 一条轨迹不能同时分配给两个真值。
            for mask, (cost, pairs) in before:
                if mask & (1 << k):
                    continue
                new = mask | (1 << k)
                if new not in states or cost+d < states[new][0]:
                    states[new] = cost+d, {**pairs, k: (item, d)}
    best = min(states, key=lambda key: (-key.bit_count(), states[key][0]))
    return states[best][1]


class Score:
    def __init__(self):
        self.counts = Counter()
        self.errors = []

    def summarize(self):
        c = self.counts
        def ratio(a, b):
            return round(c[a]/c[b], 5) if c[b] else None
        return dict(**c, coverage=ratio("matched", "targets"),
                    gap_coverage=ratio("gap_matched", "no_full_measurement"),
                    same_id_recovery=ratio("recovered", "gaps"),
                    static_false_motion_rate=ratio("false_moving", "static_targets"),
                    static_recall=ratio("static_correct", "static_targets"),
                    moving_recall=ratio("moving_correct", "moving_targets"),
                    mean_error_m=round(float(np.mean(self.errors)), 4),
                    p95_error_m=round(float(np.percentile(self.errors, 95)), 4))

    def run(self, factory, sequence):
        previous_id, last_full = {}, {}
        tracker = factory()
        c = self.counts
        for t, truth, speeds, full, raw in sequence:
            obs = [Observation(xy.copy(), "vehicle", score, sigma, {cam}, partial)
                   for xy, score, sigma, cam, partial in raw]
            tracks = [u for u in tracker.update(obs, t) if u["confirmed"]]
            if t < 1.:
                continue
            pairs = assign(truth, tracks)
            c["targets"] += len(truth)
            c["matched"] += len(pairs)
            c["unmatched_confirmed"] += len(tracks)-len(pairs)
            for k, speed in enumerate(speeds):
                track, error = pairs.get(k, ({}, None))
                uid = track.get("id")
                if uid is not None:
                    self.errors.append(error)
                    c["id_switches"] += int(previous_id.get(k, uid) != uid)
                    previous_id[k] = uid
                if speed < .01:
                    c["static_targets"] += 1
                    c["false_moving"] += int(track.get("motion") == "moving")
                    c["static_correct"] += int(track.get("motion") == "stationary")
                if speed >= 1.:
                    c["moving_targets"] += 1
                    c["moving_correct"] += int(track.get("motion") == "moving")
                if k not in full:
                    c["no_full_measurement"] += 1
                    c["gap_matched"] += int(uid is not None)
                    continue
                # 分母只由输入决定。遮挡前后都要求同一确认轨迹被完整观测更新，
                # 不能把仅靠外推保留的旧轨迹当作重捕获。
                valid = uid if track and not track["partial"] and track["missed_s"] == 0. else None
                if k in last_full:
                    then, old = last_full[k]
                    if .5 <= t-then <= 1.25:
                        c["gaps"] += 1
                        c["recovered"] += int(valid is not None and valid == old)
                last_full[k] = t, valid


def evaluate(trials=12):
    models = {"previous": PreviousTracker, "updated": Tracker}
    totals = {key: Score() for key in models}
    reports = {}
    for index, scene in enumerate(SCENES):
        scores = {key: Score() for key in models}
        for trial in range(trials):
            sequence = tuple(frames(scene, SEED+1000*index+trial))
            for key, factory in models.items():
                scores[key].run(factory, sequence)
        for key, score in scores.items():
            totals[key].counts.update(score.counts)
            totals[key].errors.extend(score.errors)
        reports[scene] = {k: v.summarize() for k, v in scores.items()}
    return dict(seed=SEED, trials_per_scene=trials, gate_m=GATE, warmup_s=1.,
                overall={k: v.summarize() for k, v in totals.items()}, scenes=reports)


if __name__ == "__main__":
    result = evaluate()
    (ROOT/"artifacts"/"association_check.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(result["overall"], indent=2))
