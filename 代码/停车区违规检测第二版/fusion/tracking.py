"""世界平面上的跨相机关联与变步长速度估计。"""
import math
import numpy as np

from .geometry import Observation
from .forecast import MotionHistory


def distance(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])


def combine(observations):
    """置信度、距离和截断决定排序。每组同一相机最多一个框，防止相邻路锥合并。"""
    groups = []
    for obs in sorted(observations, key=lambda o: (o.partial, o.sigma, -o.confidence)):
        nearest = None
        max_dist = {"vehicle": 1.55, "cone": .34, "barrier": .68}[obs.label]
        if obs.label == "vehicle" and obs.partial:
            max_dist = 2.35
        for other in groups:
            if other.label != obs.label or obs.cameras & other.cameras:
                continue
            d = distance(obs.xy, other.xy)
            if d < max_dist and d < 2.6*math.hypot(other.sigma, obs.sigma):
                nearest, max_dist = other, d
        if nearest is None:
            groups.append(obs)
            continue
        nearest.cameras |= obs.cameras
        if nearest.label == "barrier":
            nearest.radius = max(nearest.radius, obs.radius)
            if nearest.subtype is None or (not obs.partial and obs.confidence>nearest.confidence):
                nearest.subtype = obs.subtype or nearest.subtype
        if obs.partial and not nearest.partial:
            continue
        factor = nearest.sigma**2 / (nearest.sigma**2 + obs.sigma**2)
        nearest.xy += factor * (obs.xy - nearest.xy)
        # 相机共用同一 GNSS 位姿和尺寸先验，避免把误差当作完全独立。
        nearest.sigma *= max(.84, math.sqrt(1-factor))
        nearest.confidence = max(nearest.confidence, obs.confidence)
    return groups


def limited(vector, maximum):
    return vector * min(1., maximum / max(1e-6, math.hypot(*vector)))


def _assign(costs):
    """矩形匈牙利匹配。每行可独立放弃，0 表示不匹配，只选取负代价的有效边。"""
    if not costs:
        return []
    rows, cols = len(costs), len(costs[0])
    # 每个观测都有一个代价为零的空位，允许门限外的测量另起轨迹。
    n = cols + rows
    u, v = [0.] * (rows + 1), [0.] * (n + 1)
    owner, prev = [0] * (n + 1), [0] * (n + 1)
    for i in range(1, rows + 1):
        owner[0] = i
        j = 0
        slack, used = [math.inf] * (n + 1), [False] * (n + 1)
        while owner[j]:
            used[j] = True
            r = owner[j]
            step, nxt = math.inf, 0
            row = costs[r-1]
            for k in range(1, n + 1):
                if used[k]:
                    continue
                cost = row[k-1] if k <= cols else 0.
                diff = cost - u[r] - v[k]
                if diff < slack[k]:
                    slack[k], prev[k] = diff, j
                if slack[k] < step:
                    step, nxt = slack[k], k
            for k in range(n + 1):
                if used[k]:
                    u[owner[k]] += step
                    v[k] -= step
                else:
                    slack[k] -= step
            j = nxt
        while j:
            owner[j] = owner[prev[j]]
            j = prev[j]
    return [(j-1, owner[j]-1) for j in range(1, cols+1)
            if owner[j] and costs[owner[j]-1][j-1] < 0.]


def associations(tracks, observations):
    """同类目标只在物理门限内竞争。孤立匹配直接返回，歧义匹配最大化总收益。"""
    for label in {o.label for o in observations}:
        candidates = [i for i,t in enumerate(tracks) if t.label == label]
        if not candidates:
            continue
        rows, indices, occupied = [], [], set()
        ambiguous = False
        for j, obs in enumerate(observations):
            if obs.label != label:
                continue
            # 完整框优先延续已有轨迹。边缘框只能提供存在证据，不能抢占有效接地点。
            reject = 4.7 - 1.25 * obs.partial - 1.1 * (1.-obs.confidence)
            row = [tracks[i].match_cost(obs) - reject for i in candidates]
            edges = [k for k, cost in enumerate(row) if cost < 0.]
            if not edges:
                continue
            ambiguous |= len(edges) > 1 or edges[0] in occupied
            occupied.add(edges[0])
            rows.append(row)
            indices.append(j)
        if ambiguous:
            for col, row in _assign(rows):
                yield candidates[col], indices[row]
        else:
            for row, j in zip(rows, indices):
                yield candidates[row.index(min(row))], j


class Track:
    def __init__(self, number: int, obs: Observation, now: float):
        self.number = number
        self.label = obs.label
        self.vehicle = obs.label == "vehicle"
        self.x = np.r_[obs.xy, 0., 0.]
        velocity_var = 3.**2 if self.vehicle else 0.
        self.cov = np.diag([obs.sigma**2]*2 + [velocity_var]*2)
        self.first = self.last = self.updated = now
        self.first_full = None if obs.partial else now
        self.first_xy = self.x[:2].copy()
        self.full_xy = self.first_xy
        self.last_full = self.first_full
        self.hits = int(not obs.partial)
        self.evidence = self.hits * self._support(obs)
        self.confidence = obs.confidence
        self.cameras = obs.cameras
        self.partial = obs.partial
        self.motion = "unknown"
        self.subtype_scores = {obs.subtype: obs.confidence} if obs.subtype else {}
        self.radius = obs.radius
        self.history = MotionHistory() if self.vehicle else None
        if self.vehicle and not obs.partial:
            self.history.append(now, obs, self.x[2:], 3.)

    @property
    def confirmed(self):
        # 两个弱响应不足以确认实体。保留未确认占用，后续完整框可继续积累证据。
        return self.hits >= 2 and self.evidence >= .85

    def _support(self, obs):
        if not self.vehicle:
            return obs.confidence
        # 弱小、远距离碎片必须在更长时间内保持一致，才有足够的身份依据。
        return obs.confidence * min(1., max(obs.confidence/.7, .4/max(.1, obs.sigma)))

    def predict(self, now):
        dt = now - self.updated
        self.updated = now
        if not self.vehicle:
            self.cov[0, 0] = self.cov[1, 1] = self.cov[0, 0] + .003 * dt
            return
        displacement = dt * self.x[2:]
        if self.motion == "moving" and self.last_full is not None:
            # 漏帧后沿最近有证据的弧线或速度趋势推进。只补当前时间区间，
            # 不能把上一帧已经外推过的位移重复加到坐标上。
            age = now - self.last_full
            model = self.history.estimate
            if .30 <= age <= .85 and model.sigma_v < .85:
                delta = model.advance(age)[0] - model.advance(max(0., age-dt))[0]
                displacement += limited(delta-displacement, 2.*dt) * (.85 - .60*model.sigma_v)
        self.x[:2] += displacement
        # 两轴相同且独立，直接传播三个协方差元素，避免逐目标创建多个小矩阵。
        q = (1.8 * dt)**2
        pos, cross, vel = self.cov[0, 0], self.cov[0, 2], self.cov[2, 2]
        self.cov[0, 0] = self.cov[1, 1] = pos + dt*(2.*cross + dt*(vel + .25*q))
        self.cov[0, 2] = self.cov[1, 3] = self.cov[2, 0] = self.cov[3, 1] = cross + dt*(vel + .5*q)
        self.cov[2, 2] = self.cov[3, 3] = vel + q

    def match_cost(self, obs):
        if self.label != obs.label:
            return math.inf
        d = distance(obs.xy, self.x)
        sigma = math.hypot(self.sigma, obs.sigma)
        limit = {"vehicle": 2.1, "cone": .6, "barrier": 1.1}[self.label]
        if self.vehicle:
            limit += min(1.7, (self.updated-self.last)*3.3)
            if obs.partial or self.partial:
                limit += 1.
        if d > min(limit, 3.6*sigma + .15):
            return math.inf
        # 新建碎片或长期仅见截断框的轨迹，不能仅凭较大方差抢走稳定目标。
        gap = self.updated - self.last
        cost = d / sigma + .35*sigma + .35*obs.partial
        cost += .8*(not self.confirmed) + .48*(self.hits == 0) + .4*max(0.,gap-.35)
        if self.vehicle:
            # 用投影尺度对归一化距离补偿，宽泛的弱候选不应抢走同位置的精确观测。
            cost += .60*math.log(max(.35, sigma)) + .50*(1.-obs.confidence)
        if self.label == "barrier" and obs.subtype and self.subtype_scores:
            best = max(self.subtype_scores, key=self.subtype_scores.get)
            cost += .65*(best != obs.subtype)
        if self.vehicle and self.hits >= 2:
            # 轻微偏好同镜头的连续测量，但仍允许正常跨镜头切换。
            cost += .10 * self.cameras.isdisjoint(obs.cameras)
            # 静止锚点跨遮挡不应因速度方差增大而吸附远处驶入的车辆。
            if self.motion == "stationary" and not obs.partial:
                cost += .65*max(0., d - max(.45, 1.5*obs.sigma))
        return cost

    @property
    def sigma(self):
        return math.sqrt(max(.01, self.cov[0, 0]))

    def correct(self, obs, now):
        innovation = obs.xy - self.x[:2]
        variance = obs.sigma**2
        if self.vehicle:
            variance *= 1.+max(0., .65-obs.confidence)
        dt = now-self.last
        self.cameras = obs.cameras
        self.confidence = .65*self.confidence + .35*obs.confidence
        self.partial = obs.partial
        self.last = now
        if self.label == "barrier":
            for kind in self.subtype_scores:
                self.subtype_scores[kind] *= .85
            if obs.subtype:
                self.subtype_scores[obs.subtype] = self.subtype_scores.get(obs.subtype,0.) + obs.confidence
            self.radius = max(self.radius, obs.radius)
        if obs.partial:
            # 截断目标只延续存在证据，不能用图像边缘作为精确车轮接地点。
            if self.last_full is None or now-self.last_full > .55:
                self.x[:2] += .35 * innovation
                self.x[2:] *= .6
                self.motion = "unknown"
            return
        if self.first_full is None:
            self.__init__(self.number, obs, now)
            return

        if not self.confirmed:
            self.evidence *= math.exp(-.7*(now-self.last_full))
            self.evidence += self._support(obs)
        self.hits += 1
        self.last_full = now
        # 一次框底跳动无法给出可信瞬时速度，限制单帧修正量并降低异常量测权重。
        ratio = math.hypot(*innovation) / math.hypot(self.sigma, obs.sigma)
        variance *= max(1., ratio / 2.0)**2
        gain = self.cov[:, :2] / (self.cov[0, 0] + variance)
        correction = gain @ innovation
        self.x[:2] += limited(correction[:2], .32 + 3.0*dt)
        self.full_xy = self.x[:2].copy()
        self.x[2:] = limited(self.x[2:] + limited(correction[2:], .60 + 3.5*dt), 6.)
        self.cov -= gain @ self.cov[:2]
        sigma_v = math.sqrt(max(0., self.cov[2, 2]))
        span = now - self.first_full
        if not self.vehicle:
            self.motion = "stationary"
            return
        self.history.append(now, obs, self.x[2:], sigma_v)
        fit = self.history.estimate
        speed = math.hypot(*fit.velocity)
        if self.hits >= 4 and span >= .48:
            precise = fit.sigma_v < .20 and obs.sigma < .28 and span >= 1.25
            threshold = (.36 if precise else .60) if self.motion == "moving" else (.50 if precise else .88)
            # 姿态和框底偏差会缓慢漂移。只有运动幅度超出投影误差才允许确认移动。
            if not precise:
                threshold = max(threshold, min(1.42, obs.sigma*2.12))
            if fit.parked:
                self.motion = "stationary"
                self.x[2:] *= .8
            elif speed > max(threshold, 1.40*fit.sigma_v, 1.33*sigma_v) and (
                    precise or math.hypot(*self.x[2:])>max(.60 if self.motion=="moving" else .88, 1.4*sigma_v)):
                # 弱框首次判动时，从历史位置再验证速度方向，避免孤立偏差误触发。
                if (self.motion == "moving" or precise or self.confidence > .55
                        or self._direction_confirmed(fit.velocity)):
                    self.motion = "moving"
                else:
                    self.motion = "unknown"
            elif speed < .35 and span >= .85 and fit.sigma_v < .60:
                self.motion = "stationary"
            else:
                self.motion = "unknown"

    def _direction_confirmed(self, velocity):
        points = list(self.history.samples)
        if len(points) < 4:
            return False
        n = min(3, len(points)//2)
        travel = 0.
        variance = 0.
        for left, right in zip(points[:n], points[-n:]):
            travel += (right[1]-left[1])*velocity[0] + (right[2]-left[2])*velocity[1]
            variance += left[3]**2 + right[3]**2
        return travel > 1.8 * math.sqrt(variance) * math.hypot(*velocity)

    def output(self, now):
        missed = now - self.last
        sigma = math.hypot(self.sigma, 1.0 if self.partial else 0.)
        motion = self.motion if missed <= .75 else "unknown"
        forecast = (self.history.forecast(now, self.x[:2], sigma, motion, self.partial) if self.vehicle
                    else dict(motion=motion, vxy_mps=[0., 0.], predictions=[]))
        # 远处车辆的速度置信区间收敛比制动窗口慢。提供短时位移线索供规划
        # 预留横穿空间，保留原始运动类别，不据此判违停或给车道写入永久障碍。
        if (self.vehicle and motion == "unknown" and self.confirmed and self.confidence >= .60
                and now-self.last_full <= .28 and .18 <= self.last_full-self.first_full <= 1.1):
            delta = self.full_xy-self.first_xy
            v = delta/(self.last_full-self.first_full)
            if (.72 <= math.hypot(*delta) and 1.6 <= math.hypot(*v) <= 5.5
                    and self.sigma < 1.25 and v @ self.x[2:] > 0.):
                forecast["tentative_vxy_mps"] = v.round(3).tolist()
        if self.label == "barrier":
            forecast["subtype"] = max(self.subtype_scores, key=self.subtype_scores.get, default=None)
            forecast["occupancy_radius_m"] = round(float(self.radius or .85),3)
        return dict(id=self.number, label=self.label, confidence=round(self.confidence, 3),
                    xy_m=self.x[:2].round(3).tolist(),
                    confirmed=self.confirmed, age_s=round(now-self.first, 3),
                    missed_s=round(missed, 3), sigma_m=round(sigma, 3), cameras=sorted(self.cameras),
                    partial=self.partial, full_hits=self.hits, **forecast)


class Tracker:
    def __init__(self):
        self.tracks = []
        self.uid = 0

    def update(self, observations, now):
        # 连续截断也不能无限延长旧的已确认身份。保留新半框作为不确定占用。
        self.tracks = [t for t in self.tracks if now-t.last <= (1.20 if t.confirmed else .65)
                       and (t.last_full is None or now-t.last_full <= 1.20)]
        for track in self.tracks:
            track.predict(now)
        observations = combine(observations)
        taken = set()
        for i, j in associations(self.tracks, observations):
            self.tracks[i].correct(observations[j], now)
            taken.add(j)
        for j, obs in enumerate(observations):
            if j not in taken:
                self.uid += 1
                self.tracks.append(Track(self.uid, obs, now))
        return [t.output(now) for t in self.tracks]
