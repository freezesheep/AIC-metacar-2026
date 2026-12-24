"""平面为公开 GNSS X、Y，SDK 航向角为顺时针角度，内部为逆时针弧度。"""

import json
from math import atan2, cos, hypot, pi, radians, sin
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def settings(name):
    return json.loads((ROOT / "config" / (name + ".json")).read_text(encoding="utf8"))


PARAM = settings("vehicle")
CFG = settings("strategy")


def cruise_speed(c):
    if getattr(c, "dual", False) and not c.rev:
        return min(CFG["dual_cruise_kmh"] / 3.6, getattr(c, "max_speed", float("inf")))
    return min(CFG["cruise"], CFG["max_kmh"] / 3.6)


def ring_speed(c):
    if c.cycle_s >= 0.2 or abs(c.offset) >= 0.32:
        return 2.95
    if (getattr(c, "dual", False) and abs(c.offset) < .22 and c.cycle_s < .16
            and c.sensor_age < .30 and c.pose_age < .19):
        return CFG["dual_ring_mps"]
    return min(CFG["ring_speed_mps"], c.par["turn_speed"])


def pos(p):
    return np.array([p.x, p.y], dtype=float)


def unit(h):
    return np.array([cos(h), sin(h)])


def left(u):
    return np.array([-u[1], u[0]])


def angle(u):
    return atan2(u[1], u[0])


def wrap(t):
    return (t + pi) % (2 * pi) - pi


def dist(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def norm(a):
    return hypot(a[0], a[1])


def pretty(a):
    return tuple(round(float(v), 2) for v in a)


class Car:
    def __init__(self, v):
        self.id = v.vehicle_id
        self.name = v.display_name or v.vehicle_id
        self.cargo = v.role == "Cargo"
        self.dim = (v.length_m, v.width_m)
        self.scan_parked = False
        self.patrol_finished = False
        self.max_speed = getattr(v, "maximum_speed_mps", 0.) or float("inf")
        self.par = PARAM[v.role]
        self.path = None
        self.goal = ""
        self.why = "待命"
        self.passed = self.delivered = False
        self.ring_granted = False
        self.patrol_wait = False
        self.shift_brake = 0.0
        self.boost = 0.0
        self.integral = 0.0
        self.lastmove = 0.0
        self.lastcmd = 0.0
        self.idx = 0
        self.rev = False
        self.speed = 0.0
        self.pose_age = self.sensor_age = self.sensor_budget = self.act_delay = 0.0
        self.cycle_s = CFG["period"]
        self.stale = False
        self.remaining = 0.0
        self.hold = 0.0
        self.next_plan = 0.0
        self.mission = None
        self.banned = {}
        self.zone = None
        self.permitted = CFG["cruise"]
        self.offset = 0.0
        self.stick = 0.0

    def refresh(self, state):
        # 当前 SDK 在工单中给出车身尺寸。有实时尺寸时逐项更新，不用零缺省值覆盖。
        self.dim = tuple(value if value and np.isfinite(value) and value > 0 else prev
                         for value, prev in zip((getattr(state, "length_m", None),
                                                 getattr(state, "width_m", None)), self.dim))
        self.p = np.array([state.pose.pos_x, state.pose.pos_y])
        self.h = -radians(state.pose.ori_z)
        self.u = unit(self.h)
        self.v = state.speed_mps
        if not np.isfinite([*self.p, self.h, self.v]).all():
            raise ValueError(self.name + " 位姿或速度无效")
        self.rear = self.p - self.u * self.par["rear"]
        self.state = state.state
        self.feedback = (
            [
                round(state.control.throttle, 3),
                round(state.control.brake, 3),
                round(state.control.steering, 4),
                state.control.gear.value,
            ]
            if getattr(state, "control", None)
            else None
        )

    def path_to(self, path, job, rev=False):
        if self.scan_parked or self.patrol_finished:
            # 终点锁仅接受经过停车避险校验的短轨迹，扫码回执前连短移也不允许。
            if not self.patrol_finished or (path is not None and not hasattr(path, "parking_threat")):
                return
        self.goal = job
        self.path = path
        self.idx = 0
        self.boost = 0.0
        self.integral = 0.0
        self.rev = rev
        self.remaining = self.offset = self.stick = 0.0
        self.advance()

    def advance(self):
        if self.path is None:
            return
        p = self.path
        self.idx = p.near(self.p, self.idx)
        err = p.xy[self.idx] - self.p
        self.remaining = float(p.s[-1] - p.s[self.idx] + err @ p.u[self.idx])
        self.offset = float(err @ left(p.u[self.idx]))
