"""连续场景 5 带刹重启后的间歇牵引。来自 algorithm_20261224_121147_629925.log。

11633–11635 为松刹前后初态，11636–11879 覆盖松刹后到开始速度跟踪。
按每帧纵速差、回显踏板估计随时间变化的等效驱动增益，假定同一波动力
下牵引与实际油门局部成正比。只在起点初始化纵速，随后独立积分。
该模型检验本次峰值附近的响应，无法确定平台内部扭矩或唯一的轮端延迟。
"""

import csv
import itertools
import math
import unittest
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import main
from aic_algo.tasks.slope_parking.longitudinal import Gear, Sample, SlopeDrive


GRADE = .1806615776
GRAVITY = 9.81 * math.sin(math.atan(GRADE))
RELEASE = 2


class Recorded(NamedTuple):
    line: int
    dt: float
    v: float
    throttle: float
    echo: float
    brake_echo: float
    target_kmh: float


class Frame(NamedTuple):
    line: int
    t: float
    x: float
    v: float
    a: float
    throttle: float
    brake: float
    echo: float
    phase: str


@lru_cache(maxsize=1)
def history():
    path = Path(__file__).with_name("fixtures") / "hill_release_1211.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        assert next(rows) == list(Recorded._fields)
        return tuple(Recorded(int(n), *map(float, data)) for n, *data in rows)


def cases():
    for lag, rounded, wheel_lag in itertools.product((1, 2, 4), (False, True), (0, 1, 2)):
        yield dict(lag=lag, rounded=rounded, wheel_lag=wheel_lag)


def simulate(lag=2, rounded=True, wheel_lag=0, settings=None, *, recorded=False):
    """lag 是命令到回显的帧数，wheel_lag 是回显至轮端的附加帧数。

    recorded=True 仅用原回显检验模型能否复原原始轨迹。闭环时延迟队列
    中只有松刹前已经发出的踏板延用历史数据，其余均来自实际控制代码。
    """
    if lag < 1 or not 0 <= wheel_lag <= RELEASE:
        raise ValueError("延迟超出可回放范围")
    data = history()
    start = data[RELEASE]
    t = x = 0.
    v = start.v
    drive = SlopeDrive((GRADE, 0.), hill_start=settings or main.HILL_START, resume_uphill=True)
    drive.requested_gear = Gear.D
    drive.stopping = False
    drive.started = drive.motion_established = drive.traction_retry = True
    drive.launch_origin = (0., 0.)
    drive.last = drive.motion_anchor = Sample(t, x, 0., 0., 0., v, v, Gear.D, start.echo, start.brake_echo)
    drive.filtered_speed = v
    drive.motion_speed = drive.position_speed = .1544  # 11635 定位纵速
    drive.hill_throttle = start.throttle
    drive._begin_hill_roll(t, v, start.throttle)
    rows = [Frame(start.line, t, x, v, (v-data[RELEASE-1].v)/start.dt, start.throttle,
                  0., start.echo, "松刹")]
    brake_echo = start.brake_echo
    for i, old in enumerate(data[RELEASE+1:], RELEASE+1):
        prev = data[i-1]
        # 用上一帧回显估计到本帧的驱动力。负残差保留为附加阻力，避免出现负油门增益。
        measured = (old.v - prev.v)/old.dt + GRAVITY + .15 + .065*prev.v + 40.*prev.brake_echo
        gain = max(measured, 0.) / data[i-1-wheel_lag].echo
        applied = rows[-1-wheel_lag].echo if len(rows) > wheel_lag else data[i-1-wheel_lag].echo
        force = gain*applied + min(measured, 0.) - GRAVITY
        free = v + force*old.dt
        drag = .15 + .065*abs(v) + 40.*brake_echo
        new_v = math.copysign(max(0., abs(free)-drag*old.dt), free)
        a = (new_v-v)/old.dt
        x += (new_v+v)*.5*old.dt
        t += old.dt
        v = new_v
        if recorded or len(rows) < lag:
            echo, brake_echo = old.echo, old.brake_echo
        else:
            echo, brake_echo = rows[-lag].throttle, rows[-lag].brake
            if rounded:
                echo, brake_echo = round(echo, 3), round(brake_echo, 3)
        if recorded:
            gas, brake, phase = old.throttle, 0., "历史回显"
        else:
            sample = Sample(t, x, 0., x*GRADE, 0., v, abs(v), Gear.D, echo, brake_echo)
            cmd = drive.update(sample, old.target_kmh/3.6, Gear.D, assist_uphill=True)
            gas, brake, phase = cmd.throttle, cmd.brake, cmd.phase
        rows.append(Frame(old.line, t, x, v, a, gas, brake, echo, phase))
    return rows


class HillRelease1211Test(unittest.TestCase):
    def test_model_recovers_measured_peak_with_recorded_actuation(self):
        for delay in (0, 1, 2):
            rows = simulate(wheel_lag=delay, recorded=True)
            self.assertEqual(len(rows), len(history()) - RELEASE)
            for row, old in zip(rows, history()[RELEASE:]):
                self.assertAlmostEqual(row.v, old.v, places=7)
            peak = max(rows, key=lambda r: abs(r.a))
            self.assertEqual(peak.line, 11664)
            self.assertAlmostEqual(peak.a, 6.39, places=2)

    def test_closed_loop_after_brake_release(self):
        # 既检查加速度是否正负翻转，也检查同号尖峰的帧间跳变量能否小于旧记录。
        def peak_step(frames):
            return max(abs(row.a - prev.a) for prev, row in zip(frames, frames[1:]))

        old_step = peak_step(simulate(recorded=True))
        for kw in cases():
            with self.subTest(**kw):
                rows = simulate(**kw)
                peak = max(rows, key=lambda r: abs(r.a))
                self.assertLess(abs(peak.a), 5., peak)
                self.assertLess(peak_step(rows), old_step)
                self.assertGreaterEqual(min(r.v for r in rows), 0.)
                self.assertGreater(rows[-1].v, 1.5)
                for prev, row in zip(rows, rows[1:]):
                    self.assertFalse(prev.a*row.a < 0. and min(abs(prev.a), abs(row.a)) > 1., row)
