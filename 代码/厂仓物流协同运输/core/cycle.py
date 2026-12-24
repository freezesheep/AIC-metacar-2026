"""将观测分批采样，车队每周期使用最新的全车状态，权限和交互只读当轮响应。"""

from time import monotonic

from metacar_multiagent import ScenarioTaskState

from core.world import CFG, dist


class Cycle:
    def __init__(self, clock=monotonic):
        self.clock = clock
        self.cache = {}
        self.seen = {}
        self.cost = 0.018
        self.previous = None
        self.period = CFG["period"]
        self.delay = 0.02
        self.timings = {}
        self.last_state = 0.0
        self.dt = CFG["period"]
        self.age = {}
        self.started = None

    def begin(self, tick):
        self.started = tick
        self.timings = {}

    def timed(self, key, fn, *args):
        t = self.clock()
        result = fn(*args)
        delta = self.clock() - t
        self.timings[key] = round(self.timings.get(key, 0.0) + delta, 5)
        return result

    def record(self, vid, obs, start, end):
        if obs.vehicle_id != vid:
            raise RuntimeError("观测车辆 ID 不匹配")
        self.cost = 0.7 * self.cost + 0.3 * min(0.4, max(0.001, end - start))
        self.cache[vid] = obs
        self.seen[vid] = start

    def order(self, cars, sig, t):
        def priority(c):
            if c.id not in self.seen:
                return 1000.0
            urgency = 1.0
            if c.mission:
                kind, name = c.mission
                if (
                    kind in ("signal", "probe", "entry")
                    and name in sig.known
                    and dist(c.p, sig.known[name]) < 18.0
                ):
                    urgency = 1.65
                elif kind == "patrol" and name in ("gate", "F"):
                    urgency = 1.5
                elif kind == "haul" and name in ("cross", "drive", "adjust") and c.remaining < 65:
                    urgency = 1.3
                elif not c.path and kind == "haul":
                    urgency = 0.42
            age = t - self.seen[c.id]
            return age * urgency + (2.0 if age > 1.0 and c.path else 0.0)

        return sorted(cars.values(), key=priority, reverse=True)

    def read(self, api, cars, ts, sig):
        # 交通灯为全图信息。链路慢时优先刷新最久未观测或正在交互的车辆。
        fresh = []
        for c in self.order(cars, sig, self.clock()):
            if fresh and self.clock() - self.started + 2.5 * self.cost > CFG["cycle_budget_s"]:
                break
            start = self.clock()
            ob = self.timed("observations", api.get_observation, c.id)
            self.record(c.id, ob, start, self.clock())
            fresh.append(ob)
        latest = fresh[-1]
        # 观测带有完整共享状态。阶段切换或旧客户端缺字段时再向任务接口核实。
        keys = tuple(k for k in ScenarioTaskState.model_fields if k != "instance_seed")
        if (
            ts is None
            or not all(hasattr(latest, k) for k in keys)
            or (
                str(latest.phase).lower() == "transport"
                and "intersection_owner" not in getattr(latest, "model_fields_set", keys)
            )
            or latest.phase != ts.phase
            or latest.total_signal_count != 3
            or not latest.shared_task_objects
            or not latest.phase
        ):
            ts = self.timed("task", api.get_task_state)
        else:
            ts = ts.model_copy(update={k: getattr(latest, k) for k in keys})
        return fresh, ts

    def update_period(self, t):
        self.dt = max(0.025, t - self.previous) if self.previous is not None else CFG["period"]
        h = max(CFG["period"], min(0.75, self.dt))
        self.period += (0.33 if h > self.period else 0.12) * (h - self.period)
        self.previous = t

    def states(self, api, cars, refresh=False):
        start = self.clock()
        states = self.timed("fleet", api.get_vehicle_states)
        if len(states) != len(cars) or {s.vehicle_id for s in states} != set(cars):
            raise RuntimeError("车辆状态不完整")
        t = self.clock()
        self.last_state = start
        for s in states:
            c = cars[s.vehicle_id]
            c.refresh(s)
            c.advance()
        if not refresh:
            self.update_period(t)
        self.previous = t
        return states

    def perception(self, cars):
        t = self.clock()
        self.age = {vid: max(0.0, t - stamp) for vid, stamp in self.seen.items()}
        pose = t - self.last_state
        for c in cars.values():
            c.cycle_s = self.period
            c.sensor_age = self.age.get(c.id, 99.0)
            # 最新一帧保留真实年龄用于过期保护，速度预算只缓慢解除，避免轮询引起油门脉冲。
            c.sensor_budget = max(
                c.sensor_age if c.id in self.seen else 0.0, min(1.55, c.sensor_budget) - 0.20 * self.dt
            )
            c.pose_age = pose
            c.act_delay = min(0.35, 0.5 * pose + self.delay)
        self.timings.update(dt=round(self.dt, 4), period=round(self.period, 4), pose_age=round(pose, 4))
        # 旧帧先合并，若同一目标被多车看见，采用时间最近的那份。
        return [
            self.cache[vid]
            for vid in sorted(self.seen, key=self.seen.get)
            if self.age[vid] <= CFG["sensor_timeout_s"]
        ]

    def applied(self):
        self.delay = 0.75 * self.delay + 0.25 * self.timings["write"]
