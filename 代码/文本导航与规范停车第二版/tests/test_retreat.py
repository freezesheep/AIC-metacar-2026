"""合成退车走廊。世界坐标向北行驶，地图局部坐标向 +X 行驶。"""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import metacar
import numpy as np
from shapely import Point, box

import config
from control.retreat import RetreatGuard, ShortRetreat
from control.speed import DriveLimits
from navigation.campus import Frame
from tests.example import message
from tests.test_obstacle_map import hit


class RetreatGuardTests(unittest.TestCase):
    def setUp(self):
        self.guard = RetreatGuard()
        self.msg = msg = message(2.0, x=637.0, gear=metacar.GearMode.DRIVE)
        msg.pose_gnss.ori_z = 270.0
        self.other = msg.obstacles[-1]
        msg.obstacles = []
        self.cam = cam = msg.sensor.ego_rgb_cams[1]
        cam.orientation.ori_z = 180.0
        cam.position.x, cam.position.z = -2.17, 1.91
        cam.image_width, cam.image_height = 640, 480
        cam.intrinsic_matrix = [123.168, 0, 320, 0, 123.168, 240, 0, 0, 1]
        self.image = np.full((480, 640, 3), [130, 150, 163], dtype=np.uint8)
        self.image[:240] = [203, 186, 160]
        self.frames = [metacar.CameraFrame(id=cam.id, frame=self.image)]
        self.site = SimpleNamespace(
            frame=Frame(637, 0, math.pi / 2),
            geometry=box(-8, -5, 8, 5), length=4.8, width=2.1,
        )
        self.course = SimpleNamespace(site=self.site)
        self.world = SimpleNamespace(confirmed=(), pending=())
        for i in range(11):
            msg.pose_gnss.pos_y = -2.0 + 0.2 * i
            msg.scene_status.used_time = 2.0 + 0.1 * i
            msg.main_vehicle.speed = 2.0 if i < 10 else 0.0
            self.guard.record(msg)

    def check(self, remaining=1.5):
        self.guard.check(self.course, self.msg, self.frames, self.world, remaining)

    def reversing(self):
        self.check()
        start = self.msg.scene_status.used_time
        retreat = ShortRetreat(self.guard, DriveLimits(30, 5), start)
        retreat.stage, retreat.release = "直退", start
        self.msg.main_vehicle.gear = metacar.GearMode.REVERSE
        self.msg.scene_status.used_time += 0.2
        return retreat

    def reverse_tick(self, retreat, speed, accel=0.0, dt=1 / 15):
        self.msg.main_vehicle.speed = -speed
        self.msg.scene_status.used_time += dt
        monitor = SimpleNamespace(dt=dt, accel=-accel, speed_drop=accel * dt)
        return retreat.update(self.course, self.msg, self.frames, self.world, monitor)

    def test_measured_creep_transition_keeps_traction(self):
        retreat = self.reversing()
        # 20261222_133215_409209，60.16 秒实测。原算法会从 0.007 突降至 0.0042。
        retreat.pedal, retreat.filtered_speed = 0.007, 0.098
        self.msg.pose_gnss.pos_y = -0.069
        cmd = self.reverse_tick(retreat, 0.126, 0.42)
        self.assertGreaterEqual(cmd.throttle, 0.007)
        self.assertLessEqual(cmd.throttle, 0.007 + 0.009 / 15)
        self.assertEqual(cmd.brake, 0)

    def test_creep_speeds_up_gradually_and_cuts_on_excess_acceleration(self):
        retreat = self.reversing()
        previous = 0.0
        for i in range(20):
            self.msg.pose_gnss.pos_y = -0.004 * i
            cmd = self.reverse_tick(retreat, 0.06)
            self.assertLessEqual(cmd.throttle, previous + 0.009 / 15 + 1e-8)
            self.assertLessEqual(cmd.throttle, config.RETREAT_THROTTLE_MAX)
            previous = cmd.throttle
        self.assertGreater(previous, 0.007)
        self.assertEqual(self.reverse_tick(retreat, 0.16, 1.5).throttle, 0)

    def test_slow_rear_image_limits_speed_and_brake_echo_blocks_throttle(self):
        retreat = self.reversing()
        self.frames[0].frame[0, 0, 0] = 18
        cmd = self.reverse_tick(retreat, 0.37, dt=0.10)
        self.assertLessEqual(retreat.reference, 0.27)
        self.assertGreater(cmd.brake, 0)
        self.assertEqual(cmd.throttle, 0)
        self.msg.main_vehicle.brake = 0.004
        self.assertEqual(self.reverse_tick(retreat, 0.21).throttle, 0)
        self.msg.pose_gnss.pos_y = -0.11
        with self.assertRaisesRegex(ValueError, "后视画面未更新"):
            self.reverse_tick(retreat, 0.21)

    def test_retreat_terminal_brake_and_timeout_remain_latched(self):
        retreat = self.reversing()
        self.msg.pose_gnss.pos_y = -1.38
        self.frames[0].frame[0, 0, 0] = 10
        cmd = self.reverse_tick(retreat, 0.35)
        self.assertEqual(retreat.stage, "短退制动")
        self.assertEqual(cmd.throttle, 0)
        self.assertGreater(cmd.brake, 0)
        self.assertEqual(self.reverse_tick(retreat, 0.04).throttle, 0)
        self.msg.scene_status.used_time = retreat.start + config.RETREAT_TIMEOUT_S
        with self.assertRaisesRegex(ValueError, "超时"):
            self.reverse_tick(retreat, 0.0)

    def test_stationary_repeated_view_and_safe_retreat(self):
        self.check()
        self.msg.scene_status.used_time += 1.0
        self.check()
        self.msg.pose_gnss.pos_y = -0.07
        self.check(1.43)
        for n in range(1, 16):
            self.msg.pose_gnss.pos_y = -0.1 * n
            self.msg.scene_status.used_time += 0.2
            self.frames[0].frame[0, 0, 0] = n
            self.check(max(0, 1.5 - 0.1 * n))

    def test_reused_frame_limit_is_cumulative(self):
        self.check()
        self.msg.pose_gnss.pos_y = -0.06
        self.check(1.44)
        self.msg.pose_gnss.pos_y = -0.12
        with self.assertRaisesRegex(ValueError, "后视画面未更新"):
            self.check(1.38)

    def test_short_or_stale_history_cannot_prove_blind_zone(self):
        with self.assertRaisesRegex(ValueError, "已驶过"):
            self.check(2.0)
        self.msg.scene_status.used_time += 16
        with self.assertRaisesRegex(ValueError, "已驶过"):
            self.check()

    def test_curved_inbound_or_drifting_reverse_is_refused(self):
        self.msg.pose_gnss.ori_z = 278
        with self.assertRaisesRegex(ValueError, "航向"):
            self.check()
        self.msg.pose_gnss.ori_z = -90
        self.check()
        self.msg.pose_gnss.pos_x += 0.16
        with self.assertRaisesRegex(ValueError, "偏移"):
            self.check()

    def test_stop_first_and_never_extend_the_original_target(self):
        self.msg.main_vehicle.speed = 0.35
        with self.assertRaisesRegex(ValueError, "停稳"):
            self.check()
        self.msg.main_vehicle.speed = 0.0
        self.check()
        self.msg.pose_gnss.pos_y = -0.35
        with self.assertRaisesRegex(ValueError, "里程"):
            self.check()

    def test_reserved_bay_and_map_edge_at_end_of_sweep(self):
        self.course.reserved = [box(-5, -1, -4, 1)]
        with self.assertRaisesRegex(ValueError, "车位"):
            self.check()
        self.course.reserved = []
        self.site.geometry = box(-4.5, -3, 5, 3)
        with self.assertRaisesRegex(ValueError, "边界"):
            self.check()

    def test_new_unconfirmed_side_target_blocks_reused_image(self):
        self.check()
        self.world.pending = (Point(638.6, -3.3).buffer(0.25),)
        with self.assertRaisesRegex(ValueError, "净空"):
            self.check()

    def test_platform_slot_and_crossing_pedestrian(self):
        item = self.other
        self.msg.obstacles = [item]
        item.pos_y, item.pos_x = -3.6, 637.0
        item.type = metacar.ObstacleType.PARKING_SLOT
        with self.assertRaisesRegex(ValueError, "车位"):
            self.check()
        item.type = metacar.ObstacleType.PEDESTRIAN
        item.length = item.width = 0.50
        item.pos_x, item.vel_x = 641.0, -2.0
        with self.assertRaisesRegex(ValueError, "净空"):
            self.check()

    def test_wrong_camera_duplicate_missing_or_flat_frame(self):
        self.cam.orientation.ori_z = 90
        with self.assertRaisesRegex(ValueError, "后视相机"):
            self.check()
        self.cam.orientation.ori_z = 180
        frames = self.frames
        for self.frames in ([], frames * 2):
            with self.assertRaisesRegex(ValueError, "缺帧"):
                self.check()
        self.frames = frames
        self.frames[0].frame[:] = 120
        with self.assertRaisesRegex(ValueError, "画面无效"):
            self.check()

    def test_rear_calibration_shift_after_first_check(self):
        self.check()
        self.cam.position.x += 0.05
        with self.assertRaisesRegex(ValueError, "标定"):
            self.check()

    def test_near_occlusion_fails_even_without_a_detection(self):
        self.frames[0].frame[350:420, 270:350] = 0
        with patch("control.retreat.detect_obstacles", return_value=[]):
            with self.assertRaisesRegex(ValueError, "遮挡"):
                self.check()

    def test_single_rear_candidate_and_virtual_camera(self):
        with patch("control.retreat.detect_obstacles", return_value=[hit(4.0)]) as detect:
            with self.assertRaisesRegex(ValueError, "发现障碍"):
                self.check()
            data = detect.call_args.args[1]
            self.assertAlmostEqual(data["position"]["x"], 2.17)
            self.assertAlmostEqual(data["orientation"]["ori_z"], 0)
            self.assertEqual(self.cam.position.x, -2.17)
            self.assertEqual(self.cam.orientation.ori_z, 180)
