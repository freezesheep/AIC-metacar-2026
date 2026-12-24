"""辅路起步回归。位姿、踏板回显及车速由测试输入，闭环动力另见连续场景回归。"""

import math
import unittest

from aic_algo.core.model import ObservedVehicle, VehicleState as PlatformState
from aic_algo.tasks.side_road.controller import (
    PolylinePath, SideRoadController, SideRoadSettings, VehicleState,
)


DT = 0.05


def controller():
    return SideRoadController(PolylinePath(((0., 0.), (300., 0.))), SideRoadSettings())


def step(driver, frame, x=-25., speed=0., *, y=0., gear="D", brake=0., echo=None, traffic=()):
    return driver.update(
        VehicleState(x, y, 0., speed), frame * DT, DT,
        gear_echo=gear, brake_echo=brake, throttle_echo=echo, obstacles=traffic,
    )


def vehicle(x, y=0.):
    return ObservedVehicle(1, x, y, 0., 0., 0., 4.6, 1.8)


class SideRoadLaunchTest(unittest.TestCase):
    def test_forward_motion_before_on_and_after_route_start(self):
        for offset, yaw in ((-25.02, -math.pi / 2), (-8., math.pi), (0., 0.7), (42., -1.)):
            with self.subTest(offset=offset, yaw=yaw):
                def point(s):
                    return 134. + s * math.cos(yaw), -219. + s * math.sin(yaw)

                path = PolylinePath((point(0.), point(300.)))
                driver = SideRoadController(path, SideRoadSettings())
                commands = []
                for i in range(20):
                    distance = 0.5 * (i * DT) ** 2
                    state = VehicleState(*point(offset + distance), yaw, i * DT)
                    commands.append(driver.update(state, i * DT, DT, gear_echo="D",
                                                  brake_echo=0., throttle_echo=0.004))
                handoffs = [i for i, c in enumerate(commands) if c.phase == "交接低速控制"]
                self.assertEqual(len(handoffs), 1)
                i = handoffs[0]
                if offset < 0.:
                    self.assertEqual(commands[i].station_m, 0.)
                self.assertAlmostEqual(commands[i].throttle, commands[i - 1].throttle)
                self.assertTrue(all(c.throttle > 0. and c.brake == 0. for c in commands))

    def test_sideways_drift_and_rollback_do_not_confirm_launch(self):
        for dx, dy in ((0., .01), (-.01, 0.)):
            driver = controller()
            for i in range(24):
                cmd = step(driver, i, -25. + i * dx, min(i * .025, .15), y=i * dy, echo=.004)
                self.assertEqual(cmd.phase, "静止起步")
                self.assertLessEqual(cmd.throttle, driver.tracker.MAX_START_THROTTLE)

    def test_release_interlock_and_delayed_quantized_echo(self):
        driver = controller()
        for i, (gear, brake) in enumerate((("P", 1.), ("N", 0.), ("D", .003))):
            cmd = step(driver, i, gear=gear, brake=brake)
            self.assertEqual(cmd.phase, "起步等待松刹")
            self.assertEqual((cmd.throttle, cmd.brake), (0., 0.))
        for i in range(3, 18):
            self.assertAlmostEqual(step(driver, i, echo=0.).throttle, .0044)
        cmd = step(driver, 18, echo=.004)
        self.assertAlmostEqual(cmd.throttle, .0044)
        for i in range(19, 44):
            cmd = step(driver, i, echo=.004)
        self.assertAlmostEqual(cmd.throttle, .0048)
        for i in range(44, 110):
            prev = cmd.throttle
            cmd = step(driver, i, echo=round(prev, 3))
            self.assertLessEqual(cmd.throttle - prev, .0004001)
        self.assertAlmostEqual(cmd.throttle, driver.tracker.MAX_START_THROTTLE)

    def test_late_echo_cannot_trap_a_moving_vehicle(self):
        driver = controller()
        for i in range(15):
            cmd = step(driver, i, -25. + .5 * (i * DT) ** 2, i * DT, echo=0.)
            if cmd.phase == "交接低速控制":
                self.assertAlmostEqual(cmd.throttle, .0044)
                return
        self.fail("已实际前移，仍在等待油门回显")

    def test_crossing_zero_uses_signed_longitudinal_speed(self):
        driver = controller()
        first = step(driver, 0)
        for i, vx in enumerate((-.07, .08), 1):
            state = PlatformState(-25., 0., 0., abs(vx), longitudinal_speed_mps=vx)
            cmd = driver.update(state, i * DT, DT, gear_echo="D", brake_echo=0.)
        # 过零一帧加速度为 3.0 m/s²，按速度大小差分只会得到 0.2。
        self.assertLess(cmd.throttle, first.throttle)
        self.assertEqual(cmd.brake, 0.)

    def test_acceleration_guard_before_and_after_handoff(self):
        driver = controller()
        initial = step(driver, 0)
        eased = step(driver, 1, -24.996, .16, echo=.004)
        self.assertLess(eased.throttle, initial.throttle)
        for i in range(2, 6):
            self.assertLessEqual(step(driver, i, -25. + .008 * i, .16).throttle, eased.throttle)
        for i in range(6, 20):
            cmd = step(driver, i, -25. + .008 * i, .16)
            if cmd.phase == "交接低速控制":
                break
        self.assertEqual(cmd.phase, "交接低速控制")
        surge = step(driver, i + 1, -25. + .008 * i + .013, .35)
        self.assertLess(surge.throttle, cmd.throttle)
        self.assertEqual(surge.brake, 0.)

    def test_lead_before_start_interrupts_probe_and_release_restarts(self):
        driver = controller()
        initial = step(driver, 0, traffic=(vehicle(-31.), vehicle(-20., 3.5)))
        self.assertGreater(initial.throttle, 0.)
        for i in range(1, 22):
            cmd = step(driver, i, traffic=(vehicle(-20.),))
            self.assertEqual((cmd.throttle, cmd.target_speed_mps), (0., 0.))
        self.assertEqual(step(driver, 22, brake=.005).throttle, 0.)
        self.assertAlmostEqual(step(driver, 23).throttle, initial.throttle)
        # 前车已越过起点，自车仍在起点前，不能把 28 m 车距当成 3 m。
        self.assertGreater(step(driver, 24, traffic=(vehicle(3.),)).target_speed_mps, 0.)

    def test_rolling_entry_and_restart_after_stop(self):
        driver = controller()
        rolling = step(driver, 0, speed=2., echo=.018)
        self.assertAlmostEqual(rolling.throttle, .018)
        for i in range(1, 33):
            speed = max(0., 2. - i * .1)
            cmd = step(driver, i, speed=speed, traffic=(vehicle(-20.),))
            self.assertEqual(cmd.throttle, 0.)
        self.assertEqual(step(driver, 33, brake=.03).throttle, 0.)
        self.assertEqual(step(driver, 34).phase, "静止起步")

    def test_passing_speed_cap_band_does_not_request_full_throttle(self):
        driver = controller()
        for i in range(16):
            cmd = step(driver, i, -25. + .24 * i, 4.66 + .02 * i, echo=.02)
            self.assertLess(cmd.throttle, 1.)


if __name__ == "__main__":
    unittest.main()
