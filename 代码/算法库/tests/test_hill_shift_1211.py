"""坡道 P → D 零刹启动。从 12:18:30 的数据反推空载滑退、制动迟滞及零速回显。

回显开度小于 0.020 时，日志没有足够证据区分动力迟到与开度太低。
因此分别测试开度门槛、固定空窗及两者共存。每次都从 D 挡第一帧开始积分，
控制器只能看到仿真的传感器，不读未来车速。此处的假设不代表平台内部实现。
"""
import csv
import itertools
import math
import unittest
from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import main
from aic_algo.tasks.slope_parking.longitudinal import Gear, Sample, SlopeDrive


GRADE = .1806615776
GRAVITY = 9.81 * math.sin(math.atan(GRADE))


class Record(NamedTuple):
    line: int
    dt: float
    v: float
    retreat: float
    throttle: float
    brake: float
    gas_echo: float
    brake_echo: float
    target_kmh: float


@lru_cache(maxsize=1)
def samples():
    path = Path(__file__).with_name("fixtures") / "hill_shift_1211.csv"
    with path.open(encoding="utf8", newline="") as stream:
        rows = csv.reader(stream)
        assert next(rows) == list(Record._fields)
        return tuple(Record(int(n), *map(float, data)) for n, *data in rows)


class Frame(NamedTuple):
    t: float
    x: float
    v: float
    a: float
    gas: float
    brake: float
    echo: float
    pressure: float
    phase: str


def cases():
    for lag, gain, (threshold, delay) in itertools.product(
            (1, 2), (115., 160., 210.), ((.020, 0), (.021, 0), (.022, 0), (0., 8), (.020, 10))):
        yield dict(lag=lag, gain=gain, threshold=threshold, delay=delay)


def simulate(lag=1, gain=160., threshold=.021, delay=0, *, settings=None, recorded=False):
    """delay 是换入 D 后无牵引的帧数，lag 为指令到踏板回显的帧数。"""
    data = samples()
    drive = SlopeDrive((GRADE, 0.), hill_start=settings or main.HILL_START, resume_uphill=True)
    pending = deque([(0., 0.)] * lag)
    # 用上一次回显作用于下一步积分。回显到制动力以三帧滑动平均近似。
    history = deque([0.] * 3, maxlen=3)
    idle = [(b.v-a.v)/b.dt for a, b in zip(data, data[1:11])]
    # 11579–11599 稳定制动期间的近零振荡。去掉慢漂移，仅注入速度测量。
    ripple = [r.v for r in data[22:43]]
    mean = sum(ripple) / len(ripple)
    v, x, t, factor, last = data[0].v, 0., 0., 0., data[0].v
    engaged = False
    # 防溜仲裁期间原目标被零覆盖，用两端放行时的目标插值，避免凭空产生目标跳变。
    left = next(i for i, r in enumerate(data) if r.target_kmh == 0.) - 1
    right = next(i for i in range(left+1, len(data)) if data[i].target_kmh > 0.)
    frames = []
    for i in range(len(data) if recorded else 180):
        row = data[min(i, len(data)-1)]
        dt = row.dt
        echo, brake = pending.popleft()
        echo, brake = round(echo, 3), round(brake, 3)
        if recorded:
            echo, brake = row.gas_echo, row.brake_echo
        sensed = v
        if abs(v) < .035 and brake:
            sensed += (ripple[i % len(ripple)] - mean) * min(1., brake/.10)
        if recorded:
            gas, pressure, phase = row.throttle, row.brake, '历史踏板'
        else:
            goal = row.target_kmh
            if left < i < right:
                goal = data[left].target_kmh + ((i-left)/(right-left)) * (
                    data[right].target_kmh - data[left].target_kmh)
            frame = Sample(t, x, 0., x*GRADE, 0., sensed, abs(sensed), Gear.D, echo, brake)
            cmd = drive.update(frame, goal/3.6, Gear.D, assist_uphill=True)
            gas, pressure, phase = cmd.throttle, cmd.brake, cmd.phase
        pending.append((gas, pressure))
        frames.append(Frame(t, x, sensed, (sensed-last)/dt, gas, pressure, echo, brake, phase))
        last = sensed
        history.append(brake)
        # 起步耦合后继续按实际油门变化，避免把起步阈值误当成全程死区。
        engaged |= i >= delay and echo >= threshold and echo > 0.
        if engaged:
            factor = min(1., factor + dt / .10)
        # 11558–11567 尚无有效牵引和制动，先沿用实测净滑退加速度。
        # 动力建立后逐步切换到完整坡阻和双向滚阻模型。
        next_dt = data[min(i+1, len(data)-1)].dt
        fall = idle[i] if i < len(idle) else sum(idle)/len(idle)
        free = v + ((1.-factor)*fall + factor*(gain*echo-GRAVITY))*next_dt
        drag = 37.*sum(history)/len(history) + factor*(.15+.065*abs(v))
        new_v = math.copysign(max(0., abs(free)-drag*next_dt), free)
        x += .5*(v+new_v)*next_dt
        v = new_v
        t += next_dt
    return frames


class HillShift1211Test(unittest.TestCase):
    def test_original_roll_and_brake_oscillation(self):
        # 时钟、初始速度、踏板、近零回显均来自 algorithm_20261224_121147_629925.log。
        rows = simulate(recorded=True)
        data = samples()
        self.assertEqual((data[0].line, data[0].brake_echo), (11557, 0.))
        self.assertAlmostEqual(rows[8].v, -.358, places=3)
        self.assertAlmostEqual(-rows[8].x, data[8].retreat, delta=.005)
        self.assertAlmostEqual(-min(r.x for r in rows), max(r.retreat for r in data), delta=.02)
        self.assertGreater(sum(p.a*r.a < 0 and min(abs(p.a), abs(r.a)) > 1.
                               for p, r in zip(rows, rows[1:])), 15)

    def test_zero_brake_shift_and_weak_traction(self):
        for kw in cases():
            with self.subTest(**kw):
                rows = simulate(**kw)
                self.assertEqual(rows[0].brake, 0.)
                self.assertTrue(all(r.gas > 0. for r in rows[:10]))
                self.assertLessEqual(max(r.brake for r in rows), .055)
                self.assertLessEqual(sum(p.brake == 0. and r.brake > 0.
                                         for p, r in zip(rows, rows[1:])), 1)
                self.assertGreaterEqual(min(r.x for r in rows), -.051)
                self.assertLess(max(abs(r.a) for r in rows), 5.)
                self.assertGreater(rows[-1].v, 3.)
                self.assertFalse(any('重启' in r.phase or '防溜制动' in r.phase for r in rows))
                for p, r in zip(rows, rows[1:]):
                    self.assertFalse(p.a*r.a < 0. and min(abs(p.a), abs(r.a)) > 1., r)

    def test_stop_overrides_pending_boost(self):
        drive = SlopeDrive((GRADE, 0.), hill_start=main.HILL_START, resume_uphill=True)
        for i, r in enumerate(samples()[:4]):
            frame = Sample(i/30, -r.retreat, 0., -GRADE*r.retreat, 0., r.v, abs(r.v),
                           Gear.D, r.gas_echo, r.brake_echo)
            cmd = drive.update(frame, 0. if i == 3 else .4, Gear.D, assist_uphill=True)
            if i == 2:
                self.assertGreater(cmd.throttle, .020)
                self.assertGreater(cmd.brake, 0.)
        self.assertEqual(cmd.throttle, 0.)
        self.assertGreater(cmd.brake, 0.)

    def test_slow_echo_and_high_gain(self):
        # 超出本次回显范围的压力测试。强牵引突然到达可能有单次跳变，
        # 另检查绝对峰值、是否陷入反复补压、是否能实际向前行驶。
        for lag, gain, (threshold, delay) in itertools.product(
                (1, 2, 3, 4), (115., 160., 210., 240., 300., 380.),
                ((.020, 0), (.022, 0), (0., 8), (.020, 10))):
            with self.subTest(lag=lag, gain=gain, threshold=threshold, delay=delay):
                rows = simulate(lag, gain, threshold, delay)
                self.assertLess(max(abs(r.a) for r in rows), 5.)
                self.assertGreater(rows[-1].v, 3.)
                self.assertLessEqual(sum(p.brake == 0. and r.brake > 0.
                                         for p, r in zip(rows, rows[1:])), 1)
                self.assertFalse(any('重启' in r.phase for r in rows))
