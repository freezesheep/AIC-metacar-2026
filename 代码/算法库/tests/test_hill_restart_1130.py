"""连续场景 5 松刹后的控制回归。回放旧纵速只检验指令，不预测新车速。"""

import unittest

import main
from aic_algo.tasks.slope_parking.longitudinal import Gear, Sample, SlopeDrive


def replay(speeds, initial, *, positions=None, echoes=None):
    """模拟带刹重启后的 D 挡，按 30 Hz 输入日志片段。位置用 mm，速度用 mm/s。"""
    grade = .181
    drive = SlopeDrive((grade, 0.), hill_start=main.HILL_START, resume_uphill=True)
    drive.requested_gear = Gear.D
    drive.stopping = False
    drive.started = drive.motion_established = drive.traction_retry = True
    drive.launch_origin = (0., 0.)
    v = speeds[0] / 1000
    drive.last = drive.motion_anchor = Sample(0., 0., 0., 0., 0., v, abs(v), Gear.D, initial, 0.)
    drive.filtered_speed = drive.position_speed = drive.motion_speed = v
    drive.hill_throttle = initial
    drive._begin_hill_roll(0., v, initial)
    x, gas = 0., initial
    for i, value in enumerate(speeds[1:], 1):
        v = value / 1000
        x = x + v/30 if positions is None else positions[i] / 1000
        echo = round(gas, 3) if echoes is None else echoes[i] / 1000
        frame = Sample(i/30, x, 0., grade*x, 0., v, abs(v), Gear.D, echo, 0.)
        cmd = drive.update(frame, 4.3, Gear.D, assist_uphill=True)
        gas = cmd.throttle
        yield cmd


class HillRestartTest(unittest.TestCase):
    # algorithm_20261224_113055_531840.log。截取各段纵速，分别从松刹状态接续。
    def test_slow_acceleration_gets_power_before_old_wait_expires(self):
        # 11857–11872，半秒内平均加速度仅 0.75 m/s²，车速始终低于 0.65 m/s。
        speeds = (246, 267, 289, 317, 336, 362, 381, 400, 427, 449, 471, 503, 529, 556, 593, 621)
        initial = .0192
        cmds = list(replay(speeds, initial))
        self.assertGreater(max(c.throttle for c in cmds), initial)
        self.assertTrue(all(c.brake == 0. for c in cmds))

    def test_no_brake_while_still_climbing_after_short_surge(self):
        # 11751–11760，先快速前移随后掉速。旧控制器在 +0.314 m/s 已经叠加制动。
        speeds = (0, 56, 160, 240, 306, 363, 379, 370, 314, 258)
        echoes = (11, 11, 11, 11, 12, 13, 13, 13, 13, 13)
        for cmd in replay(speeds, .0111, echoes=echoes):
            self.assertGreater(cmd.throttle, 0.)
            self.assertEqual(cmd.brake, 0.)

    def test_receding_rollback_keeps_traction(self):
        # 11648–11658，位置相对首帧。后退到 13 mm 时反向速度已从 116 降到 89 mm/s。
        speeds = (333, 284, 206, 147, 88, 10, -42, -78, -112, -116, -89)
        positions = (0, 9, 16, 20, 23, 24, 22, 20, 17, 13, 11)
        echoes = (11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14)
        for cmd in replay(speeds, .0121, positions=positions, echoes=echoes):
            self.assertGreater(cmd.throttle, 0.)
            self.assertEqual(cmd.brake, 0.)

    def test_accelerating_rollback_still_brakes(self):
        # 人工构造持续后退，确保消除微溜误判后仍有失控保护。
        speeds = (10, -40, -90, -140, -190, -240, -290, -340, -390, -440, -490, -540, -590)
        cmds = list(replay(speeds, .0121))
        self.assertTrue(any(c.brake > 0. and c.throttle == 0. for c in cmds))
