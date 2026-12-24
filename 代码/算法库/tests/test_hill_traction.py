"""坡道放行后的加速度、短时掉速和轮端延迟回归。测试不连接平台。"""

import csv
import itertools
import math
import unittest
from collections import deque
from copy import deepcopy
from pathlib import Path

import main
from aic_algo.tasks.slope_parking.longitudinal import Gear, Sample, SlopeDrive


GRADE = .181
# 与坡道起步回归.py 的间歇牵引模型一致，改变动力增益，不改写车速。
PULSE = (0., 0., 0., 0., 0., 0., 0., .16, .30, .65,
         .80, .93, 1., .65, .55, .54, .35, .27, .11, 0.)


def replay(last_line):
    """回放 algorithm_20261224_101125_075139.log。旧速度只能检验控制指令。"""
    # 首个 D 挡样本以日志 0.07 s 为基准，后续累加差分间隔。前移前用
    # “距最前位置”还原毫米级微溜，越过原点后用位姿 x 相对 2387.08 m 的距离。
    path = Path(__file__).with_name("fixtures") / "hill_departure_1224.csv"
    drive = SlopeDrive((GRADE, 0.), hill_start=main.HILL_START, resume_uphill=True)
    drive.hill_engaging = True
    commands = {}
    with path.open(encoding="utf-8", newline="") as data:
        for r in csv.DictReader(data):
            number = int(r["line"])
            x, v = int(r["x_mm"]) / 1000, int(r["v_mmps"]) / 1000
            sample = Sample(int(r["t_us"]) / 1e6, x, 0., x*GRADE, 0., v, abs(v), Gear.D,
                            int(r["throttle_milli"]) / 1000, int(r["brake_milli"]) / 1000)
            commands[number] = drive.update(sample, float(r["target_kmh"]) / 3.6, Gear.D, assist_uphill=True)
            if number == last_line:
                return drive, commands
    raise AssertionError("坡起回放样本缺失")


class HillTractionTest(unittest.TestCase):
    def test_first_drive_frame_scales_with_grade_without_braking(self):
        openings = []
        for grade in (.08, GRADE, .23):
            drive = SlopeDrive((grade, 0.), hill_start=main.HILL_START, resume_uphill=True)
            drive.hill_engaging = True
            frame = Sample(0., 0., 0., 0., 0., 0., 0., Gear.D, 0., 0.)
            cmd = drive.update(frame, 4.3, Gear.D, assist_uphill=True)
            self.assertEqual(cmd.brake, 0.)
            self.assertGreater(cmd.throttle, 0.)
            self.assertLessEqual(cmd.throttle, main.HILL_START.initial_throttle_max)
            openings.append(cmd.throttle)
        self.assertLess(openings[0], openings[1])
        self.assertLess(openings[1], openings[2])

    def test_delayed_strong_traction_through_speed_handoff(self):
        # 极端延迟下从第一帧起直接承受坡阻。验证防溜、重新起步及交接时的加速度。
        grade = .23
        gravity = 9.81 * math.sin(math.atan(grade))
        for rounded in (False, True):
            drive = SlopeDrive((grade, 0.), hill_start=main.HILL_START, resume_uphill=True)
            drive.hill_engaging = True
            pedals = deque([(0., 0.)] * 6)
            torque = deque([0.] * 9)
            x = v = 0.
            for i in range(180):
                gas, brake = pedals.popleft()
                if rounded:
                    gas, brake = round(gas, 3), round(brake, 3)
                frame = Sample(i/30, x, 0., grade*x, 0., v, abs(v), Gear.D, gas, brake)
                cmd = drive.update(frame, 4.3, Gear.D, assist_uphill=True)
                if abs(v) < .01:
                    self.assertLessEqual(cmd.brake, .10)
                pedals.append((cmd.throttle, cmd.brake))
                torque.append(gas)
                force = 380. * torque.popleft() - gravity
                drag = 40. * brake + .15 + .065 * abs(v)
                free = v + force/30
                new_v = math.copysign(max(0., abs(free) - drag/30), free)
                if abs(v) < .001 and 0. < force < drag + .45:
                    new_v = 0.
                self.assertLess(abs(new_v - v)*30, 5., (rounded, i, cmd.phase))
                v = new_v
                x += v/30
            self.assertGreater(v, 3.)
            self.assertGreater(x, 0.)

    def test_direct_climb_with_delayed_drive_and_rounded_echo(self):
        # 18.1% 坡，踏板与轮端各延迟两帧。旧定时起步到 3 m/s 需要 4.50 s。
        drive = SlopeDrive((GRADE, 0.), hill_start=main.HILL_START, resume_uphill=True)
        gas, torque = deque([0., 0.]), deque([0., 0.])
        gravity = 9.81 * math.sin(math.atan(GRADE))
        x = v = 0.
        for i in range(91):
            echo = round(gas.popleft(), 3)
            frame = Sample(i/30, x, 0., GRADE*x, 0., v, abs(v), Gear.D, echo, 0.)
            cmd = drive.update(frame, 4.3, Gear.D, assist_uphill=True)
            self.assertGreater(cmd.throttle, 0.)
            self.assertEqual(cmd.brake, 0.)
            if v >= 3.:
                break
            gas.append(cmd.throttle)
            torque.append(echo)
            free = v + (160.*torque.popleft() - gravity)/30
            new_v = math.copysign(max(0., abs(free) - (.15 + .065*abs(v))/30), free)
            self.assertLess(abs(new_v - v)*30, 5.)
            v = new_v
            x += v/30
        self.assertGreaterEqual(v, 3.)
        self.assertLess(drive.max_rollback_m, drive.ROLLBACK_LIMIT_M)

    def test_dec24_unpowered_rollback_increases_before_protective_braking(self):
        # 10:44:33 的 11546–11554 行，回显已有油门，纵速和定位同时确认后退。
        distance_mm = (0, 1, 4, 8, 14, 21, 30, 40, 52)
        velocity_mmps = (-3, -33, -89, -131, -174, -230, -273, -315, -372)
        drive = SlopeDrive((GRADE, 0.), hill_start=main.HILL_START, resume_uphill=True)
        gas = []
        for i, (back, velocity) in enumerate(zip(distance_mm, velocity_mmps)):
            x, v = -back/1000., velocity/1000.
            frame = Sample(i/30, x, 0., x*GRADE, 0., v, -v, Gear.D, .017 if i else 0., 0.)
            cmd = drive.update(frame, 4.3, Gear.D, assist_uphill=True)
            if i < 2:
                self.assertEqual(cmd.brake, 0.)
            elif i < 8:
                # 已有连续的定位后退和负加速度时，不能等满 5 cm 才防溜。
                self.assertGreater(cmd.brake, 0.)
                self.assertLessEqual(cmd.brake, .055)
            gas.append(cmd.throttle)
        self.assertGreater(gas[2], gas[0])
        self.assertLessEqual(gas[2], main.HILL_START.recovery_throttle)
        # 首次补偿已提前，回显仍卡在 0.017 时不能继续叠加开度。
        self.assertEqual(gas[2:8], [gas[2]] * 6)
        self.assertLess(gas[8], gas[7])
        self.assertTrue(drive.launch_aborting)

    def test_repeated_short_peaks_cannot_freeze_throttle(self):
        # 10:44 的日志 12010–12029，约 0.67 s 一轮。用重复的实测速度检查控制输出，
        # 不把回放数据当作改动后的实车加速度。
        cycle = (1542, 1576, 1626, 1693, 1791, 1853, 1913, 1945, 1966, 1980,
                 1973, 1951, 1907, 1866, 1820, 1755, 1706, 1660, 1607, 1578)
        drive = SlopeDrive((GRADE, 0.), hill_start=main.HILL_START, resume_uphill=True)
        # 从周期开始前的行驶状态接续，避免把 0 → 1.54 m/s 当成一帧加速。
        drive.requested_gear = Gear.D
        drive.stopping = False
        drive.started = True
        drive.launch_origin = (0., 0.)
        drive.last = Sample(0., 0., 0., 0., 0., 1.543, 1.543, Gear.D, .013, 0.)
        drive.motion_anchor = drive.last
        drive.position_speed = drive.motion_speed = 1.543
        drive.motion_established = drive.traction_retry = True
        drive.hill_direct = drive.hill_active = False
        drive.filtered_speed = cycle[0]/1000.
        drive.hill_throttle = .0127
        drive._begin_hill_roll(0., drive.filtered_speed, drive.hill_throttle)
        x, guards, gas = 0., 0, deque([.0127] * 2)
        for i, velocity in enumerate(cycle * 4, 1):
            v = velocity / 1000.
            x += v/30
            frame = Sample(i/30, x, 0., x*GRADE, 0., v, v, Gear.D, round(gas.popleft(), 3), 0.)
            cmd = drive.update(frame, 4.3, Gear.D, assist_uphill=True)
            self.assertEqual(cmd.brake, 0.)
            self.assertLessEqual(cmd.throttle - gas[-1], main.HILL_START.launch_rise_per_s/30 + 1e-9)
            guards += int(drive.hill_accel_guard)
            gas.append(cmd.throttle)
        self.assertGreaterEqual(guards, 3)
        self.assertGreater(cmd.throttle, .014)

    def test_guard_survives_release_and_rejects_speed_dip(self):
        drive, cmds = replay(11597)
        self.assertEqual(cmds[11583].phase, "坡道松刹加速预保护")
        self.assertLess(cmds[11583].throttle, cmds[11582].throttle)
        self.assertLess(drive.last.t - drive.hill_last_surge, main.HILL_START.stall_window_s)
        for i in range(11584, 11598):
            self.assertLessEqual(cmds[i].throttle, cmds[i-1].throttle)
            self.assertLessEqual(cmds[i].brake, cmds[i-1].brake)
        self.assertGreater(cmds[11597].throttle, 0.)
        _, cmds = replay(11601)
        # 2.85 m/s² 且增速仍在上升，应在 5.01、8.28 两个旧峰值前介入。
        self.assertEqual(cmds[11599].phase, "坡道加速预保护")

    def test_direct_start_protects_before_limit(self):
        drive = SlopeDrive((GRADE, 0.), hill_start=main.HILL_START, resume_uphill=True)
        gas = 0.
        for i, v in enumerate((0., .04, .10, .17, .28)):
            x = (0., .002, .006, .013, .024)[i]
            sample = Sample(i/30, x, 0., x*GRADE, 0., v, v, Gear.D, gas, 0.)
            cmd = drive.update(sample, 4.3, Gear.D, assist_uphill=True)
            self.assertEqual(cmd.brake, 0.)
            if i == 0:
                self.assertEqual(cmd.throttle, main.HILL_START.launch_throttle)
            gas = cmd.throttle
        self.assertLess(drive.speed_rate, 3.5)
        self.assertTrue(drive.hill_accel_guard)
        self.assertLess(gas, main.HILL_START.launch_throttle)
        self.assertGreater(gas, 0.)

    def test_intermittent_drive_after_loaded_restart(self):
        # 仅回放到原日志 11590 行。下一帧开始使用新指令、独立车速积分和踏板延迟队列。
        template, history = replay(11590)
        self.assertTrue(template.traction_retry)
        cases = itertools.product((500., 550., 610.), (1, 2, 4), (False, True), (0, 2), (3, 12))
        for gain, lag, quantize, offset, cycles in cases:
            with self.subTest(gain=gain, lag=lag, rounded=quantize, offset=offset, cycles=cycles):
                drive = deepcopy(template)
                queue = deque(list(history.values())[-lag:])
                x, v, previous = .13, .495, 0.
                gravity = 9.81 * math.sin(math.atan(GRADE))
                for i in range(400):
                    applied = queue.popleft()
                    gas, brake = applied.throttle, applied.brake
                    if quantize:
                        gas, brake = round(gas, 3), round(brake, 3)
                    sample = Sample(template.last.t + (i+1)/30, x, 0., x*GRADE, 0., v, abs(v), Gear.D, gas, brake)
                    cmd = drive.update(sample, 4.3, Gear.D, assist_uphill=True)
                    self.assertIsNone(drive.fault)
                    self.assertLessEqual(cmd.brake, .10)
                    queue.append(cmd)
                    power = gain * PULSE[(i + offset) % len(PULSE)] if i < cycles*len(PULSE) else 160.
                    free = v + (power*gas - gravity)/30
                    drag = .15 + .065*abs(v) + brake*40.
                    new_v = math.copysign(max(0., abs(free) - drag/30), free)
                    accel = (new_v - v)*30
                    self.assertLess(abs(accel), 5.)
                    self.assertFalse(accel*previous < 0. and min(abs(accel), abs(previous)) > 1.)
                    self.assertGreaterEqual(new_v, 0.)
                    v, previous = new_v, accel
                    x += v/30
                    if x >= 3.:
                        break
                self.assertGreaterEqual(x, 3.)
