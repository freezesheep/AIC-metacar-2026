import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from hill_parking.controller import HillParking
from hill_parking.demo import simulate


class ParkingTests(unittest.TestCase):
    def setUp(self):
        self.car = HillParking((0, 0, 0), (20, 0, 0), 14)

    def frame(self, t, x=20, y=0, speed=0):
        return self.car.update(t, x, y, 0, speed, abs(speed))

    def test_both_slopes_and_distances(self):
        for grade in (-15, 15):
            for length, dt in ((8, 0.01), (55, 0.02), (140, 0.05)):
                with self.subTest(grade=grade, length=length):
                    result = simulate(grade, length=length, dt=dt)
                    self.assertEqual(result.phase, "完成")
                    self.assertLessEqual(result.error_m, 0.2)
                    self.assertLessEqual(result.time_s, 200)
                    self.assertGreaterEqual(result.still_s, 5)
                    self.assertLess(result.max_cross_m, 0.75)

    def test_final_metre_with_flat_entry_and_delayed_pedals(self):
        # 与日志中的 80 m 水平距离、7.13 m 高差相近，终点局部坡角为 ±15°。
        for grade in (15, -15):
            for lag in (0, 0.08, 0.12):
                with self.subTest(grade=grade, lag=lag):
                    result = simulate(grade, length=81, flat_entry_m=53.4, pedal_lag_s=lag)
                    self.assertEqual(result.phase, "完成")
                    self.assertLess(result.final_speed_rebound_mps, 0.02)
                    self.assertLessEqual(result.peak_accel_mps2, 5)
                    self.assertLessEqual(result.error_m, 0.2)
                    self.assertGreaterEqual(result.still_s, 5)

    def test_braking_stays_latched_during_small_rollback(self):
        self.assertEqual(self.frame(0, x=19.85, speed=0.4).phase, "制动")
        for i, remaining in enumerate((0.17, 0.19, 0.20), start=1):
            cmd = self.frame(i / 10, x=20 - remaining, speed=-0.06)
            self.assertEqual(cmd.throttle, 0)
            self.assertGreater(cmd.brake, 0)
        self.assertTrue(self.frame(0.4, x=19.81).park)
        self.assertGreater(self.frame(0.5, x=19.74).throttle, 0)

    def test_parking_speed_spikes_do_not_switch_back_to_drive(self):
        # 按训练日志停车段的速度和时间间隔回放，再注入一次已挂 P 后的反向读数。
        samples = [(23.84, 0.148, 0.834), (24.17, 0.008, -0.056),
                   (24.24, 0.005, 0.036), (24.27, 0.004, -0.155),
                   (24.30, 0.003, 0.023), (24.33, 0.003, -0.155)]
        commands = [self.frame(t, x=20 - distance, speed=v) for t, distance, v in samples]
        self.assertEqual([cmd.park for cmd in commands], [False] * 4 + [True, True])
        self.assertTrue(all(cmd.throttle == 0 and cmd.brake < 0.25 for cmd in commands))

    def test_stop_with_varied_brake_gain_and_frame_rate(self):
        for grade in (-15, 15):
            for gain in (32, 70):
                for dt in (0.01, 1 / 30):
                    with self.subTest(grade=grade, gain=gain, dt=dt):
                        result = simulate(grade, length=81, flat_entry_m=53.4, dt=dt,
                                          pedal_lag_s=0.08, brake_gain=gain)
                        self.assertGreaterEqual(result.min_final_accel_mps2, -5.0)
                        self.assertLess(result.final_speed_rebound_mps, 0.02)
                        self.assertEqual(result.phase, "完成")
                        self.assertLessEqual(result.error_m, 0.2)
                        self.assertGreaterEqual(result.still_s, 5)

    def test_motion_restarts_full_hold(self):
        for i in range(50):
            self.frame(i / 10)
        self.assertEqual(self.frame(5, speed=-0.08).held_s, 0)
        self.assertEqual(self.frame(5.1).held_s, 0)  # 速度归零，但本帧仍有减速度
        for i in range(52, 102):
            self.assertNotEqual(self.frame(i / 10).phase, "完成")
        self.assertEqual(self.frame(10.3).phase, "完成")

    def test_drift_and_repeated_time(self):
        for i in range(40):
            self.frame(i / 10)
        self.assertEqual(self.frame(4, x=19.99).held_s, 0)
        for _ in range(100):
            self.assertEqual(self.frame(4, x=19.99).held_s, 0)

    def test_outside_position_tolerance(self):
        for x, y in ((20.3, 0), (20, 0.25)):
            self.setUp()
            for i in range(60):
                cmd = self.frame(i / 10, x=x, y=y)
            self.assertTrue(cmd.park)
            self.assertEqual(cmd.phase, "目标区外制动")
            self.assertEqual(cmd.held_s, 0)

    def test_timeout_boundary(self):
        for i in range(1949, 2001):
            cmd = self.frame(i / 10)
        self.assertEqual(cmd.phase, "完成")  # 恰在第 200 秒完成
        self.setUp()
        self.frame(199.9)
        self.assertEqual(self.frame(200.1).phase, "超时")

    def test_input_and_frame_gap(self):
        self.frame(0)
        for t in (math.nan, -0.1, 1.0):
            with self.assertRaises(ValueError):
                self.frame(t)
        with self.assertRaises(ValueError):
            self.frame(0.02, x=math.inf)

    def test_sdk_restart_and_hold(self):
        from metacar import GearMode
        from metacar.geometry import Vector3
        from hill_parking.runner import drive_scene

        end = Vector3(0, 20, -5.36)
        scene = SimpleNamespace(name="上下坡驻车", start_point=Vector3(0, 0, 0), end_point=end)
        api = Mock()
        api.get_scene_static_data.return_value.sub_scenes = [scene]

        def frames():
            for t, y in [(0, 0), (0.1, 5), (0, 0)] + [(i / 10, 20) for i in range(1, 54)]:
                yield SimpleNamespace(
                    scene_status=SimpleNamespace(sub_scene_name=scene.name, used_time=t,
                                                 end_point=None),
                    pose_gnss=SimpleNamespace(pos_x=0, pos_y=y, pos_z=0, ori_z=-90,
                                              vel_x=0, vel_y=0, vel_z=0),
                    main_vehicle=SimpleNamespace(speed=0),
                ), []

        api.main_loop.return_value = frames()
        self.assertEqual(drive_scene(api, 14), 0)
        commands = [call.args[0] for call in api.set_vehicle_control.call_args_list]
        self.assertEqual(len(commands), 56)
        self.assertEqual(commands[2].gear, GearMode.DRIVE)
        self.assertAlmostEqual(commands[0].steering, 0)
        self.assertEqual(commands[-1].gear, GearMode.PARKING)
        self.assertGreater(commands[-1].brake, 0)
        self.assertLess(commands[-1].brake, 0.25)


if __name__ == "__main__":
    unittest.main()
