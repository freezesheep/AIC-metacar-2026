"""只读复核让行和重新起步。旧日志只用于比较指令，闭环响应另用延迟模型验证。"""
import csv
from collections import deque
import math
from pathlib import Path
from unittest import TestCase

from metacar import GearMode

from control.loop_drive import LoopDrive, RESTART_THROTTLE, RESTART_SPEED_MPS
from navigation import settings as cfg
from navigation.connector import sample_segments
from navigation.feedback import Feedback
from perception.hazards import Hazard
from test_survey_drive import synthetic_scene


class YieldLaunch(TestCase):
    def _prepare(self):
        static, self.msg, self.frames = synthetic_scene()
        path = sample_segments((-.15, 0., 0.), [(130., 0.)])
        self.drive = LoopDrive(self.msg, path[:, :3])
        self.nav = Feedback(static.vla_extension.model_dump(mode="json")["regions"], [])
        self.drive.enable_feedback(self.nav, self.msg)
        self.tr = self.nav.traffic
        self.tr.tracker.observe = lambda *args: self.tr.tracker.snapshot
        self.msg.main_vehicle.gear = GearMode.DRIVE

    def test_glancing_oncoming_car_causes_one_continuous_yield(self):
        # 12 月 22 日 14:48 的 #11。用事件里的两次冲突和中间照片估速复现，
        # 只验无可行驶离路径时的放行判据。两次报警之间制动已改变预计到达时间。
        self._prepare()
        tr = self.tr
        path = sample_segments((51.783, 3.041, math.pi/2), [(30., 0.)])
        self.nav.points, self.nav.arc = path[:, :3], path[:, 3]
        tr.avoidance.choose = lambda *args: None
        observations = ((32.457, 46.31, 14.42, .39, -1.83),
                        (32.760, 46.51, 12.75, .55, -2.64),
                        (33.300, 46.44, 12.76, .21, -1.21),
                        (33.568, 46.44, 12.76, .21, -1.21),
                        (33.835, 46.32, 10.26, .32, -2.25),
                        (34.375, 45.98, 10.34, -.43, -2.25),
                        (35.380, 44.71, 7.57, -1.27, -2.77))
        for t, x, y, vx, vy in observations:
            tr.t = tr.last_try = t
            tr.xy_yaw = ((51.783, 3.041, math.radians(75.)) if t < 33.
                         else (51.826, 3.803, math.radians(79.886)))
            h = Hazard(x, y, 2.5, vx, vy, "vehicle", 33.3 if t == 33.568 else t, True, True, 11)
            tr.items = (h,)
            tr.avoidance.turn_conflicts = lambda *args: [(0., h)] if t in (32.457, 33.835) else []
            speed = tr.protect(self.nav, tr.xy_yaw[1]-3.041, 90., 2.)
            self.assertEqual(speed > 0., t == observations[-1][0], t)
        self.assertEqual([e["action"] for e in tr.events], ["让行", "恢复"])

    def test_passed_car_and_stationary_clear_side_do_not_keep_lock(self):
        self._prepare()
        tr = self.tr
        tr.xy_yaw = (0., 0., 0.)
        for x, y, vx in ((-3., 1., -2.), (4., 0., 2.), (7.5, 4.31, 0.)):
            with self.subTest(x=x, y=y):
                tr.t = 2.
                tr._crossings = {7: 1.}
                tr.items = (Hazard(x, y, 2.5, vx, 0., "vehicle", 2., True, True, 7),)
                risks = tr._conflicts(self.nav, 0.)
                self.assertFalse(tr._crossing_pending(self.nav, 0., risks))

    def _after_stop(self):
        self._prepare()
        self.drive.started = self.drive.first_move = 1.
        self.drive.station = 81.2925
        self.drive.last_progress = (54., self.drive.station)
        self.msg.pose_gnss.pos_x = self.drive.origin[0]+self.drive.station
        self.msg.main_vehicle.brake = .02
        self.tr.holding, self.tr.hold_since, self.tr.clear_since = True, 48., 54.

    def test_recorded_second_throttle_pulse_is_reduced(self):
        path = Path(__file__).resolve().parents[1]/"runs"/"20261222_144816_716331"/"controls.csv"
        if not path.is_file():
            self.skipTest("未保留 12 月 22 日 14:48 的控制日志")
        self._after_stop()
        old, new = [], []
        with path.open(encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                t = float(row["t_s"])
                if not 54.87 < t < 56.93:
                    continue
                self.msg.scene_status.used_time = t
                self.msg.pose_gnss.pos_x = self.drive.origin[0]+float(row["progress_m"])
                self.msg.main_vehicle.speed = float(row["speed_mps"])
                self.msg.main_vehicle.brake = float(row["brake_echo"])
                cmd = self.drive.update(self.msg, self.frames)
                self.assertIsNone(self.drive.reason)
                if t < 55.81:
                    self.assertIsNone(self.drive.first_move)
                    self.assertLessEqual(self.drive.ref, .85)
                if 56.2 < t < 56.7:
                    old.append(float(row["throttle_cmd"]))
                    new.append(cmd.throttle)
                if float(row["accel_mps2"]) >= 4.2:
                    self.assertEqual(cmd.throttle, 0.)
        self.assertGreater(max(new), 0.)
        self.assertLessEqual(max(new), RESTART_THROTTLE)
        self.assertLess(max(new), .85*max(old))
        self.assertFalse(self.drive.restarting)

    def test_restart_with_actuator_delay_and_low_speed_deadband(self):
        # 15 Hz，包含松刹回显、起步延迟、不同油门增益及死区。
        for gain, lag, deadband, delay in ((180, 2, 0., 0.), (900, 3, .002, .5), (450, 2, .005, .5)):
            with self.subTest(gain=gain):
                self._after_stop()
                car = self.msg.main_vehicle
                pending = deque([(0., .02)]*lag)
                for i in range(90):
                    self.msg.scene_status.used_time = 54.875+i/15
                    cmd = self.drive.update(self.msg, self.frames)
                    self.assertIsNone(self.drive.reason)
                    self.assertEqual(cmd.throttle*cmd.brake, 0.)
                    if car.brake > .005:
                        self.assertEqual(cmd.throttle, 0.)
                    if car.speed >= RESTART_SPEED_MPS:
                        break
                    pending.append((cmd.throttle, cmd.brake))
                    car.throttle, car.brake = pending.popleft()
                    v = car.speed
                    accel = gain*max(0., car.throttle-deadband)-48*car.brake-.2
                    car.speed = max(0., v+accel/15) if i/15 > delay else 0.
                    self.msg.pose_gnss.pos_x += (v+car.speed)/30.
                self.assertGreaterEqual(car.speed, RESTART_SPEED_MPS)
                self.assertFalse(self.drive.restarting)
                self.assertLess(self.drive.peak_accel, cfg.MAX_ACCEL_MPS2)

    def test_new_obstacle_immediately_brakes_during_restart(self):
        self._after_stop()
        for t in (54.875, 55.075):
            self.msg.scene_status.used_time = t
            self.msg.main_vehicle.brake = 0.
            cmd = self.drive.update(self.msg, self.frames)
        self.assertGreater(cmd.throttle, 0.)
        self.msg.scene_status.used_time = t = 55.275
        x = self.msg.pose_gnss.pos_x
        self.tr.tracker.snapshot = (Hazard(x+2.9, 0., .35, 0., 0., "barrier", t, track_id=8),)
        cmd = self.drive.update(self.msg, self.frames)
        self.assertTrue(self.tr.holding)
        self.assertEqual(cmd.throttle, 0.)
        self.assertGreater(cmd.brake, 0.)
