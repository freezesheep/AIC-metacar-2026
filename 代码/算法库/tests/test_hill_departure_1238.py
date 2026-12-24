"""首脚至速度跟踪的闭环回归，数据来自 algorithm_20261224_123802_693711.log。

纵速只在第一帧初始化。沿用这段路上实测的时变牵引特性，改变踏板后逐帧
积分速度和位置。踏板对牵引力的局部线性关系及轮端延迟是建模假设。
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


class Row(NamedTuple):
    line: int
    dt: float
    v: float
    gas: float
    brake: float
    echo: float
    pressure: float
    target_kmh: float
    rollback: float


class Step(NamedTuple):
    line: int
    t: float
    x: float
    v: float
    a: float
    gas: float
    brake: float
    echo: float
    phase: str


@lru_cache(maxsize=2)
def samples(filename="hill_departure_1238.csv"):
    with Path(__file__).with_name("fixtures").joinpath(filename).open(
            encoding="utf8", newline="") as stream:
        rows = csv.reader(stream)
        assert next(rows) == list(Row._fields)
        return tuple(Row(int(n), *map(float, data)) for n, *data in rows)


def simulate(wheel_lag=0, rounded=True, *, recorded=False, scale=1., settings=None,
             source=None, onset_gain=None):
    """按起步时实测的单帧回显建立闭环。wheel_lag 为回显到轮端的附加帧数。

    recorded=True 时用实测踏板校验标定。闭环只沿用实测时间步、目标车速和
    反推的时变动力，不能据此预测换挡耗时或踏板回显延迟变化后的行为。
    可传入另一段实测数据及首次牵引突增时由两次实跑差分标定的局部斜率。
    """
    if wheel_lag not in (0, 1, 2) or scale <= 0.:
        raise ValueError("轮端延迟或牵引倍率无效")
    if source is None:
        source = samples()
    drive = SlopeDrive((GRADE, 0.), hill_start=settings or main.HILL_START, resume_uphill=True)
    rows = []
    t = x = pressure = 0.
    v = source[0].v
    for i, row in enumerate(source):
        a = 0.
        if i:
            prev = source[i-1]
            j = max(0, i-1-wheel_lag)
            ref = source[j].echo
            # 用前一帧回显反推本帧净牵引。后滑时制动指向前方，负残差作为额外阻力。
            sign = math.copysign(1., row.v)
            measured = (row.v-prev.v)/row.dt
            traction = measured + GRAVITY + sign * (.15 + 40.*prev.pressure) + .065*prev.v
            gain = max(0., traction)/ref if ref else 0.
            if onset_gain is not None and i == onset_gain[0]:
                gain = onset_gain[1]
            free = v + (traction + gain * (scale*rows[j].echo-ref) - GRAVITY - .065*v)*row.dt
            # 制动和滚阻只能阻止过零，不能单独令车辆反向加速。
            new_v = math.copysign(max(0., abs(free)-(.15+40.*pressure)*row.dt), free)
            a = (new_v-v)/row.dt
            x += .5*(v+new_v)*row.dt
            t += row.dt
            v = new_v
        if recorded:
            gas, brake, echo, pressure = row.gas, row.brake, row.echo, row.pressure
            phase = "原始回显"
        else:
            if i == 0:
                echo = pressure = 0.
            else:
                prior = rows[-1]
                echo, pressure = prior.gas, prior.brake
                if rounded:
                    echo, pressure = round(echo, 3), round(pressure, 3)
            state = Sample(t, x, 0., GRADE*x, 0., v, abs(v), Gear.D, echo, pressure)
            cmd = drive.update(state, row.target_kmh / 3.6, Gear.D, assist_uphill=True)
            gas, brake, phase = cmd.throttle, cmd.brake, cmd.phase
        rows.append(Step(row.line, t, x, v, a, gas, brake, echo, phase))
    return rows


def cases():
    for lag, rounded, percent in itertools.product(range(3), (False, True), range(950, 1051, 5)):
        yield dict(wheel_lag=lag, rounded=rounded, scale=percent / 1000.)


class HillDepartureTest(unittest.TestCase):
    def test_recorded_echo_reconstructs_peaks(self):
        for lag in range(3):
            trace = simulate(lag, recorded=True)
            for old, frame in zip(samples(), trace):
                self.assertAlmostEqual(frame.v, old.v, places=6)
            waves = trace[:23], trace[23:45], trace[45:65]
            peaks = [max(wave, key=lambda f: f.a) for wave in waves]
            self.assertEqual([p.line for p in peaks], [11551, 11575, 11593])
            self.assertEqual([round(p.a, 2) for p in peaks], [8.40, 5.19, 6.06])
            self.assertAlmostEqual(-min(z.x for z in trace), max(r.rollback for r in samples()), delta=.002)

    def test_keep_first_pull_and_trim_before_brake_release(self):
        trace = simulate()
        self.assertAlmostEqual(trace[0].gas, .0172, places=4)
        self.assertEqual(trace[0].brake, 0.)
        self.assertAlmostEqual(max(z.gas for z in trace[:8]), .0222, places=4)
        for old, new in zip(samples()[:8], trace):
            self.assertAlmostEqual(new.gas, old.gas, places=4)
        self.assertTrue(trace[7].gas > trace[8].gas > trace[9].gas > trace[10].gas)
        self.assertLess(trace[9].v, 0.)
        self.assertGreater(trace[9].brake, trace[10].brake)
        self.assertGreater(trace[10].brake, 0.)
        self.assertLess(trace[10].brake, samples()[10].brake)
        self.assertIn("坡道补油限幅", [z.phase for z in trace[23:57]])
        self.assertEqual(trace[-1].phase, "速度跟踪")

    def test_departure_to_speed_tracking(self):
        for case in cases():
            with self.subTest(**case):
                trace = simulate(**case)
                self.assertLess(max(abs(z.a) for z in trace), 4.9)
                self.assertLess(max(abs(z.a-p.a) for p, z in zip(trace, trace[1:])), 4.)
                self.assertFalse(any(p.a*z.a < 0. and min(abs(p.a), abs(z.a)) > 1.
                                     for p, z in zip(trace, trace[1:])))
                self.assertLessEqual(max(z.brake for z in trace), .055)
                self.assertLessEqual(max(z.gas for z in trace[21:57]), .014)
                # 从首帧 D 挡开始积分，包括防溜介入前的真实位移。
                self.assertLess(-min(z.x for z in trace), .055)
                forward = next(i for i, z in enumerate(trace) if z.v > 0.)
                self.assertGreater(min(z.v for z in trace[forward:]), 0.)
                self.assertEqual(max(z.brake for z in trace[forward:]), 0.)
                self.assertGreater(trace[-1].v, 2.)

    def test_controller_with_original_motion_limits_both_later_waves(self):
        # 另用原轨迹直接驱动控制器，独立检查保护是否跨过速度跟踪接管点。
        drive = SlopeDrive((GRADE, 0.), hill_start=main.HILL_START, resume_uphill=True)
        for frame, row in zip(simulate(recorded=True), samples()):
            state = Sample(frame.t, frame.x, 0., GRADE*frame.x, 0., frame.v, abs(frame.v),
                           Gear.D, row.echo, row.pressure)
            cmd = drive.update(state, row.target_kmh/3.6, Gear.D, assist_uphill=True)
            if row.line in (11546, 11547, 11548):
                self.assertLess(cmd.throttle, row.gas)
            if row.line in (11574, 11575, 11593):
                self.assertLessEqual(cmd.throttle, main.HILL_START.surge_throttle_max)
                self.assertEqual(cmd.brake, 0.)

    def test_new_stop_or_crest_cancels_refill(self):
        for stop in (True, False):
            drive = SlopeDrive((GRADE, 0.), hill_start=main.HILL_START, resume_uphill=True)
            trace = simulate()
            for i, z in enumerate(trace[:18]):
                pressure = round(trace[i-1].brake, 3) if i else 0.
                state = Sample(z.t, z.x, 0., GRADE*z.x, 0., z.v, abs(z.v), Gear.D, z.echo, pressure)
                drive.update(state, samples()[i].target_kmh / 3.6, Gear.D, assist_uphill=True)
            self.assertIsNotNone(drive.surge_start)
            z = trace[18]
            state = Sample(z.t, z.x, 0., GRADE*z.x, 0., z.v, abs(z.v), Gear.D, z.echo, 0.)
            cmd = drive.update(state, 0. if stop else 2., Gear.D, assist_uphill=True,
                               preview_gradient=GRADE if stop else 0.)
            self.assertIsNone(drive.surge_start)
            if stop:
                self.assertEqual(cmd.throttle, 0.)
