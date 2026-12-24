"""在共享路段和冲突点，按预计占用次序让行。"""

from itertools import combinations

import numpy as np

from control.tracking import target_speed
from core.world import CFG, dist, norm
from planning.topology import closest


class _Track:
    """每个外部目标单独记轨迹。只按实际行驶距离采样，停车不反复写入。"""

    def __init__(self):
        self.samples = np.empty((0, 5))  # 时刻、位置、行进方向
        self.period = None
        self.matched = -1e6

    def observe(self, obj, now):
        self.obj = obj
        self.stamp = now
        speed = norm(obj.vel)
        h = self.samples
        if speed < .35 or (len(h) and now - h[-1, 0] < 1. and dist(obj.p, h[-1, 1:3]) < .7):
            return
        u = obj.vel / speed
        # 在历史上找同向经过同一位置的最近一次。不能用逆行或过街车辆推断周期。
        if len(h) and now - h[0, 0] > 15.:
            delta = obj.p - h[:, 1:3]
            distance2 = np.sum(delta * delta, axis=1)
            match = np.flatnonzero((distance2 < 1.5**2) & (h[:, 3:] @ u > .94)
                                   & (h[:, 0] < now - 15.))
            if len(match):
                recent = match[h[match, 0] > h[match[-1], 0] - 3.]
                i = recent[distance2[recent].argmin()]
                self.match_lag = now - h[i, 0] - float(delta[i] @ u) / speed
                # 路段只看到部分车流时，匹配点可能来自好几圈以前。
                # 只在新间隔近似原周期的整数倍时折算，避免漏看一圈后误把周期拉长。
                cycles = round(self.match_lag / self.period) if self.period else 1
                if cycles > 1 and abs(self.match_lag - cycles*self.period) < 2.:
                    self.period = self.match_lag / cycles
                else:
                    self.period = self.match_lag
                self.matched = now
        self.samples = np.vstack((h[-1999:], [now, *obj.p, *u]))

    def preview(self, now):
        """短期采用最新速度，有同向历史轨迹时还原前方变道。失去观测不连接两段轨迹。"""
        obj = self.obj
        age = now - self.stamp
        t = np.arange(0., 6.01, .2)
        xy = obj.p + (t + age)[:, None] * obj.vel
        u = np.tile(obj.direction, (len(t), 1))
        if now - self.matched < 1.2 and norm(obj.vel) > .35:
            h = self.samples
            at = now + t - self.match_lag
            j = np.clip(h[:, 0].searchsorted(at), 1, len(h) - 1)
            span = h[j, 0] - h[j-1, 0]
            valid = (span < 1.5) & (at >= h[j-1, 0]) & (at <= h[j, 0])
            f = ((at - h[j-1, 0]) / np.maximum(.001, span))[:, None]
            old = h[j-1, 1:3] + f * (h[j, 1:3] - h[j-1, 1:3])
            if valid[0] and dist(old[0], xy[0]) < 1.6:
                # 中间缺帧时只保留缺口以前的连续预测。
                use = np.logical_and.accumulate(valid) & (t > .45)
                xy[use] = old[use] + (xy[0] - old[0]) * np.exp(-t[use, None])
                u[use] = h[j[use], 3:]
        return t, xy, u


class TrafficMemory:
    """本局四车共享外部交通。历史预测只参与排序和停车选址，不直接发制动指令。"""

    def __init__(self, fleet_ids, m=None):
        self.fleet = set(fleet_ids)
        self.tracks = {}
        self.live = {}
        self.rider_caps = {}
        self.now = 0.
        # SDK 路网有停止线、分岔且无灯的直行进口，可能遇到从支路转入的货车。
        self.unsignaled = {}
        if m is not None:
            for rid, road in m.roads.items():
                if rid in m.stop or not road.stop_line or len(m.edges[rid]) < 2:
                    continue
                for successor in m.edges[rid]:
                    if m.angles.get(successor, 180.) < 15.:
                        xy, u = m.data[rid][0]
                        self.unsignaled[rid, successor] = xy[-1], u[-1]

    def approach_cap(self, c):
        """无灯交叉口只在进入感知盲区之前预留舒适减速距离。"""
        p = c.path
        if not self.unsignaled or getattr(c, "rev", False):
            return float("inf")
        if not hasattr(p, "unsignaled_entries"):
            p.unsignaled_entries = []
            for edge in zip(p.roads, p.roads[1:]):
                if edge in self.unsignaled:
                    point, heading = self.unsignaled[edge]
                    j, gap = closest(p.xy, point)
                    if gap < 3. and p.u[j] @ heading > .95:
                        p.unsignaled_entries.append(p.s[j])
        gap = min((x - p.s[c.idx] for x in p.unsignaled_entries if x >= p.s[c.idx]),
                  default=float("inf"))
        if not np.isfinite(gap):
            return float("inf")
        # 货车转弯时车头外扫，另留感知和执行余量。路口通过后恢复原巡航上限。
        speed = target_speed(CFG["observe_m"] - c.dim[0]/2 - 9.)
        room = gap - CFG["observe_m"] - .45 * abs(c.v)
        return float(np.sqrt(speed*speed + 2*CFG["preview_decel"]*max(0., room)))

    def update(self, traffic, now):
        self.now = now
        for obj in traffic:
            if obj.key in self.fleet or obj.kind.lower() not in (
                    "car", "bus", "suv", "truck", "box_truck", "van", "vehicle", "special_vehicle",
                    "motorcycle", "two_wheeler", "bike", "bicycle", "rider", "pedestrian", "person",
                    "roadblock"):
                continue
            if obj.key not in self.tracks:
                self.tracks[obj.key] = _Track()
            self.tracks[obj.key].observe(obj, now)
        self.live = {k: tr.preview(now) for k, tr in self.tracks.items() if now - tr.stamp < .7}

        # 仅保留持续观测到的交会，目标通过、离开或感知过期后允许恢复车速。
        self.rider_caps = {pair: status for pair, status in self.rider_caps.items()
                           if pair[1] in self.live and now - status[0] < .75}

    @staticmethod
    def _gaps(c, point, heading, obj, xy, u):
        """依实时长宽和相对朝向计算车身纵横向剩余空间。"""
        delta = xy - point
        side = np.stack((-heading[..., 1], heading[..., 0]), axis=-1)
        ca = np.abs(np.sum(u * heading, axis=-1))
        sa = np.abs(np.sum(u * side, axis=-1))
        x = np.abs(np.sum(delta * heading, axis=-1)) - (c.dim[0] + obj.length*ca + obj.width*sa)/2
        y = np.abs(np.sum(delta * side, axis=-1)) - (c.dim[1] + obj.width*ca + obj.length*sa)/2
        return x, y

    def parking_risk(self, c, point, heading=None):
        """长期驻车需避开曾有车辆行经的区域，包括目前不可见的两轮车。"""
        u = np.asarray(c.u if heading is None else heading)
        for key, tr in self.tracks.items():
            h = tr.samples
            if len(h) > 1:
                x, y = self._gaps(c, point, u, tr.obj, h[:, 1:3], h[:, 3:])
                if np.any((x < .65) & (y < .5)):
                    return True
            if key in self.live:
                _, xy, direction = self.live[key]
                x, y = self._gaps(c, point, u, tr.obj, xy, direction)
                if np.any((x < .8) & (y < .55)):
                    return True
        return False

    @staticmethod
    def _eta(c, path, start, stop, delay):
        if hasattr(path, "travel_seconds"):
            times = path.travel_seconds
            return delay + times[start:stop] - times[start]
        # 信号车按实速和弯道估时，静止时用有限加速度起步。
        d = path.s[start:stop] - path.s[start]
        v = np.minimum(14., np.sqrt(abs(c.v)**2 + 4*d))
        v = np.minimum(v, np.sqrt(2.1 / np.maximum(.001, path.k[start:stop])))
        return delay + np.r_[0., np.cumsum(2*np.diff(d) / np.maximum(.5, v[1:] + v[:-1]))]

    def route_cost(self, c, path, *, delay=0., start=0, limit=None):
        """返回预计冲突的排序代价秒。按预测相遇时刻比较，禁止把历史车流永久封路。"""
        if not self.tracks or not path or start >= len(path.s):
            return 0.
        stop = len(path.s) if limit is None else path.s.searchsorted(path.s[start] + limit, side="right")
        if start >= stop:
            return 0.
        eta = self._eta(c, path, start, stop, delay)

        def meet(obj, t, xy, u):
            valid = (t >= eta[0]) & (t <= eta[-1] + .25)
            if not valid.any():
                return False
            j = start + np.minimum(len(eta)-1, eta.searchsorted(t[valid]))
            x, y = self._gaps(c, path.xy[j], path.u[j], obj, xy[valid], u[valid])
            return np.any((x < 1.9) & (y < .65))

        for key, predicted in self.live.items():
            if meet(self.tracks[key].obj, *predicted):
                return 22.
        # 周期仅推测下一次经过，不把前一次的间隔写死。时刻偏差留出有限余量。
        for key, tr in self.tracks.items():
            if tr.period is None:
                continue
            h = tr.samples
            dt = h[:, 0] + tr.period - self.now
            ids = np.flatnonzero((dt > (6. if key in self.live else 0.)) & (dt <= 60.))
            if len(ids) and any(meet(tr.obj, dt[ids]+j, h[ids, 1:3], h[ids, 3:])
                                for j in (-1.5, 0., 1.5)):
                return 12.
        return 0.

    def speed_cap(self, c):
        """只给可能相遇的车辆提前减速。停车、灯态和紧急制动仍由逐帧净空检查决定。"""
        p = c.path
        if not p or c.ring_granted or getattr(p, "parking_threat", None):
            return float("inf")
        # 只约束预警目标的单步下降幅度，净空冲突、灯控、过期等硬制动仍独立判定。
        cap = max(abs(c.v)-.65, self.approach_cap(c))
        if not self.live:
            return cap
        i = c.idx
        eta = self._eta(c, p, i, i+300, 0.)
        for key, (t, xy, u) in self.live.items():
            obj = self.tracks[key].obj
            if (dist(c.p, obj.p) > 60 or norm(obj.vel) < .35 or
                    (obj.p - c.p) @ p.u[i] < -c.dim[0]/2):
                continue
            j = i + np.minimum(len(eta)-1, eta.searchsorted(t))
            x, y = self._gaps(c, p.xy[j], p.u[j], obj, xy, u)
            # 对向两轮车可能突然借道。相邻同向车及已经先行通过的车不作扩大处理。
            bike = obj.kind in ("two_wheeler", "bike", "bicycle", "rider", "motorcycle")
            margin = np.where((p.u[j] @ obj.vel < -1.) & bike, 3.3, .65)
            hits = np.flatnonzero((t <= eta[-1]+.3) & (x < 1.9) & (y < margin))
            if not len(hits):
                continue
            k = hits[0]
            # 保留前进能力，制动从较小的速度差开始，避免前方仅有风险就立刻全刹。
            gap = p.s[j[k]] - p.s[i] - c.dim[0]/2
            desired = 2.6
            if bike and p.u[j[k]] @ obj.vel < -1.:
                # 出弯时留出对向两轮车绕障借道的时间。按相遇处车道方向判断横移，
                # 不把本车转向产生的相对运动当成对方横穿。
                heading = p.u[j[k]]
                side = np.array([-heading[1], heading[0]])
                across = (xy[0] - p.xy[j[k]]) @ side
                drift = -np.sign(across) * (obj.vel @ side)
                pair = (c.id, key)
                previous = self.rider_caps.get(pair)
                bend = np.any(p.k[max(0, i-50):j[k]+1] > .025)
                narrow = any(p.s[i] - 7 < s < p.s[j[k]] + 7 for s, _ in p.slow)
                if y[k] > 1.55 and (drift < -.25 or (
                        not previous and not bend and not narrow and drift < .25)):
                    continue  # 直路稳定邻车或正向外侧避让
                desired = .65 if drift > .25 or y[k] < .9 else 2.3
                if previous:
                    desired = min(desired, previous[1])
                self.rider_caps[pair] = (self.now, desired)
            cap = min(cap, max(abs(c.v)-.65, np.sqrt(desired**2 + 3.*max(0., gap-17.))))
        return float(cap)


def reservations(cars, lights=None):
    def ahead(c):
        p = c.path
        end = c.idx + 218
        if lights and getattr(c, "dual", False) and abs(c.v) < .15:
            for rid, s in p.lights:
                signal = lights.get(rid)
                # 红灯静止车只预约到本侧停止线。车身本身仍参与逐帧矩形避碰。
                gap = s - p.s[c.idx] - c.dim[0]/2
                if (signal and signal.color == "red" and signal.seconds_until_change > 4.
                        and .1 < gap < 6. and (rid, s) not in p.cleared):
                    end = min(end, int(p.s.searchsorted(s - c.dim[0]/2)) + 1)
        return p.xy[c.idx:end:4]

    wait = {c.id: 999.0 for c in cars}
    active = [c for c in cars if c.path is not None]
    for a, b in combinations(active, 2):
        if dist(a.p, b.p) > 110:
            continue
        pa, pb = ahead(a), ahead(b)
        d = pa[:, None, :] - pb[None, :, :]
        separation = (a.dim[1] + b.dim[1]) * .5 + .75
        ia, ib = np.nonzero(np.sum(d * d, axis=2) < separation**2)
        if not len(ia):
            continue
        j = np.argmin(ia + ib)
        opposite = a.path.u[a.idx + 4 * ia[j]] @ b.path.u[b.idx + 4 * ib[j]] < -0.80
        # 对向窄口存在一整段轨迹重叠。双方各自按驶入端计算停车距离，不能让车停在重叠段内。
        ka = int(ia.min() if opposite else ia[j]) * 4 + a.idx
        kb = int(ib.min() if opposite else ib[j]) * 4 + b.idx
        da = float(a.path.s[ka] - a.path.s[a.idx])
        db = float(b.path.s[kb] - b.path.s[b.idx])
        if min(da, db) > 58:
            continue

        # 优先让已在冲突区内的车辆驶离，在较远端按距离与任务优先级排序。
        def order(c, s):
            kind, label = c.mission or ("", "")
            # 已在冲突区和持环岛通行权的车辆先清场。其余按实际任务，不能依赖日志文案。
            if c.ring_granted or (kind == "patrol" and label in ("pullout", "avoid")):
                priority = 0
            elif kind in ("signal", "probe", "entry", "side", "brake"):
                priority = 1
            elif kind == "search":
                priority = 2
            elif kind == "patrol":
                priority = 3
            else:
                priority = 4
            return (s > 4, s > 10, priority, s, c.id)

        loser, s = (b, db) if order(a, da) < order(b, db) else (a, da)
        buffer = .5*(a.dim[0] + b.dim[0]) + (2.85 if opposite else .6)
        wait[loser.id] = min(wait[loser.id], s - buffer)
    return wait
