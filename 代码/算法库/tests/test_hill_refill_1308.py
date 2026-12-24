"""连续场景 5 坡后起步至稳定爬坡，algorithm_20261224_130836_063471.log 第 11552～11831 行。

根据实测反推的每帧等效牵引随时间变化。闭环测试只用第一帧纵速，后续速度与位移
由控制输出积分。平台评分与真实轮端延迟不能从这两次日志唯一反推。
"""
import unittest

from .test_hill_departure_1238 import GRADE, Gear, Sample, SlopeDrive, cases, main, samples, simulate


def history():
    return samples("hill_departure_1308.csv")


def peak(trace, first, last):
    return max((p for p in trace if first <= p.line <= last), key=lambda p: p.a)


def reach(trace, kmh):
    return next((p.t for p in trace if p.v * 3.6 >= kmh), float("inf"))


def replay(trace):
    """独立检查原始状态下控制器发出的命令，避免仅检验模型中预测的车速。"""
    drive = SlopeDrive((GRADE, 0.), hill_start=main.HILL_START, resume_uphill=True)
    for frame, row in zip(trace, history()):
        state = Sample(frame.t, frame.x, 0., frame.x*GRADE, 0., frame.v, abs(frame.v), Gear.D,
                       row.echo, row.pressure)
        cmd = drive.update(state, row.target_kmh/3.6, Gear.D, assist_uphill=True)
        yield frame, row, cmd, drive


class HillRefillTest(unittest.TestCase):
    def test_reconstruct_actual_motion_and_echo(self):
        rows = history()
        self.assertEqual((len(rows), rows[0].line, rows[-1].line), (280, 11552, 11831))
        for a, b in zip(rows, rows[1:]):
            self.assertAlmostEqual(a.gas, b.echo, delta=.00051)
            self.assertAlmostEqual(a.brake, b.pressure, delta=.00051)
        trace = simulate(source=rows, recorded=True)
        for p, row in zip(trace, rows):
            self.assertAlmostEqual(p.v, row.v, places=6)
        self.assertEqual([(p.line, round(p.a, 2)) for p in trace if p.a > 5.],
                         [(11565, 5.85), (11566, 6.27), (11625, 5.73), (11664, 5.19)])

    def test_anticipate_both_pulses_and_release_by_motion(self):
        trace = simulate(source=history(), recorded=True)
        for frame, row, cmd, drive in replay(trace):
            if row.line < 11560:
                self.assertAlmostEqual(cmd.throttle, row.gas, places=4)
            if row.line in (11563, 11564):
                self.assertLessEqual(cmd.throttle, .014)
                self.assertLess(cmd.throttle, row.gas)
            if row.line in (11620, 11659):
                # 此时车速仍在下降，提前收油，不能等到本波已经出现正加速度。
                self.assertLess(frame.a, 0.)
                self.assertLess(cmd.throttle, row.echo)
                self.assertEqual(cmd.brake, 0.)
            if row.line in (11623, 11663, 11664):
                self.assertIsNotNone(drive.surge_start)
                self.assertLess(cmd.throttle, row.gas)
                self.assertEqual(cmd.brake, 0.)
            if row.line == 11725:
                self.assertIsNone(drive.surge_start)
                self.assertGreater(cmd.throttle, .014)

    def test_peak_and_efficiency(self):
        actual = simulate(source=history(), recorded=True)
        trace = simulate(source=history())
        for bounds in ((11560, 11573), (11615, 11635), (11654, 11674)):
            self.assertLess(peak(trace, *bounds).a, min(4.8, peak(actual, *bounds).a))
        for kmh in (5., 8., 10., 12., 15.):
            self.assertLessEqual(reach(trace, kmh), reach(actual, kmh) + (.4 if kmh < 10 else .15))
        self.assertGreater(trace[189].x, .90 * actual[189].x)

    def test_first_surge_sensitivity_across_two_runs(self):
        # 首次强牵引时两轮回显为 .017 和 .010。用两点差分斜率替代从零开始
        # 的正比假设，保留不能由这一帧油门解释的部分，独立检验收油余量。
        prior = simulate(recorded=True)
        recent = simulate(source=history(), recorded=True)
        i = next(i for i, p in enumerate(recent) if p.a > 5.)
        self.assertEqual(prior[i].line, 11551)
        slope = (prior[i].a - recent[i].a) / (prior[i-1].echo - recent[i-1].echo)
        for scale in (.95, 1., 1.05):
            for rounded in (True, False):
                trace = simulate(source=history(), scale=scale, rounded=rounded, onset_gain=(i, slope))
                self.assertLess(max(abs(p.a) for p in trace), 5.)
                self.assertGreater(min(p.v for p in trace[15:]), 0.)

    def test_no_second_retreat_or_oscillation(self):
        for case in cases():
            with self.subTest(**case):
                trace = simulate(source=history(), **case)
                self.assertLess(max(abs(p.a) for p in trace), 4.9)
                self.assertLess(max(abs(p.a-q.a) for p, q in zip(trace, trace[1:])), 3.5)
                self.assertFalse(any(p.a*q.a < 0. and min(abs(p.a), abs(q.a)) > 1.
                                     for p, q in zip(trace, trace[1:])))
                self.assertLessEqual(max(p.brake for p in trace), .055)
                self.assertLess(-min(p.x for p in trace), .055)
                forward = next(i for i, p in enumerate(trace) if p.v > 0.)
                self.assertGreater(min(p.v for p in trace[forward:]), 0.)
                self.assertEqual(max(p.brake for p in trace[forward:]), 0.)
                self.assertLess(reach(trace, 15.), 9.)
