"""巡检离线回归。图像为合成路面，车辆为带两帧响应延时的自行车模型。"""
from collections import deque
import math
import unittest
from unittest.mock import Mock

from metacar import GearMode

import config
from control.loop_drive import LoopDrive
from navigation.connector import sample_segments
from navigation.perimeter import plan_loop
from navigation import settings as cfg
from patrol import begin_loop
from perimeter_fixture import begin_perimeter
from test_survey_drive import synthetic_scene


class LoopDriveTest(unittest.TestCase):
    def test_lap_with_delayed_feedback(self):
        self.run_lap(adaptive=False)

    def test_vehicle_guided_lap(self):
        self.run_lap(adaptive=True, perimeter=True)

    def test_second_scene_with_retake_windows(self):
        self.run_lap(adaptive=True, wide=True, perimeter=True)

    def test_automatic_route_with_delayed_feedback(self):
        for wide in (False, True):
            with self.subTest(wide=wide):
                self.run_lap(adaptive=True, wide=wide)

    def run_lap(self, adaptive, wide=False, perimeter=False):
        static, msg, images = synthetic_scene()
        if wide:
            zone = static.vla_extension.regions[1]
            zone.pos_y, zone.length, zone.width = 26.1, 40., 40.
            msg.scene_status.sub_scene_name = "停车区违规检测任务(二）"
        if adaptive:
            start = begin_perimeter if perimeter else begin_loop
            drive, _ = start(static, msg, images)
            settings = drive.settings()
            self.assertIn(settings["kind"], ("sweep", "perimeter"))
            self.assertEqual(settings["kind"], drive.feedback.outcome()["selection"]["kind"])
            status = msg.scene_status
            usable = status.time_limit - status.used_time - config.RESERVE_S - cfg.RETAKE_MARGIN_S
            self.assertEqual(settings["long_route"], drive.limit > cfg.READ_MPS * usable)
        else:
            regions = static.vla_extension.model_dump(mode="json")["regions"]
            route = plan_loop(regions, msg.model_dump(mode="json"))
            drive = LoopDrive(msg, route, regions)
        dense = clear = False
        if perimeter:
            # 固定站距的目标和补拍窗口只对这条已知的外圈成立。
            self.assertEqual(settings["kind"], "perimeter")
            targets = ((33., 20.), (26., 31.))
            if wide:
                # 仅为离线控制模型提供虚拟待核位置，不代表当轮识别结果。
                targets = ((9.32, 7.52), (13., 12.), (23., 22.), (38., 32.), (17., 40.))
                drive.feedback.set_pending(targets)
            drive.feedback.positions.guidance = Mock(return_value=targets)
        car, pose = msg.main_vehicle, msg.pose_gnss
        pending = deque([(0., 0., 0.)] * 2)
        # 以车身中心后方 1.1 m 为模型参考点，速度单位 m/s，15 Hz。
        x, y, yaw = pose.pos_x-1.1, pose.pos_y, 0.
        previous = 0.
        for k in range(15 * msg.scene_status.time_limit):
            msg.scene_status.used_time = k / 15
            if adaptive and drive.station > 32:
                drive.feedback.publish({"survey": drive.telemetry()})
            command = drive.update(msg, images)
            if adaptive:
                dense |= (drive.sample_spacing == cfg.FOCUS_SPACING_M
                          and drive.speed <= drive.feedback.read_mps + 1e-6)
                clear |= drive.speed > drive.feedback.shift_mps
            self.assertEqual(command.throttle*command.brake, 0)
            self.assertLessEqual(abs(command.steering), 0.85)
            self.assertGreaterEqual(drive.station, previous)
            self.assertLess(drive.station-previous, 0.30)
            previous = drive.station
            if command.gear == GearMode.PARKING:
                self.assertLessEqual(abs(car.speed), 0.05)
                self.assertGreater(drive.station, drive.limit-0.65)
            if drive.parked:
                break
            car.gear = command.gear
            pending.append((command.throttle, command.brake, command.steering))
            car.throttle, car.brake, car.steering = pending.popleft()
            accel = 180*car.throttle - 48*car.brake - 0.18
            v = car.speed
            car.speed = max(0., v+accel/15) if car.gear == GearMode.DRIVE else 0.
            ds = (v+car.speed)/30
            turn = -math.tan(0.70*car.steering)*ds/2.70
            x += ds*math.cos(yaw+turn/2)
            y += ds*math.sin(yaw+turn/2)
            yaw += turn
            pose.pos_x, pose.pos_y = x+1.1*math.cos(yaw), y+1.1*math.sin(yaw)
            pose.ori_z = -math.degrees(yaw) % 360
        self.assertTrue(drive.result()["completed"], drive.result())
        self.assertEqual(car.gear, GearMode.PARKING)
        self.assertLess(drive.peak_accel, 5)
        self.assertLess(drive.peak_cross, 0.5)
        self.assertLess(msg.scene_status.used_time, msg.scene_status.time_limit-config.RESERVE_S)
        if adaptive:
            self.assertLess(drive.peak_speed, 3)
        if perimeter:
            self.assertTrue(dense and clear)
            self.assertGreaterEqual(drive.result()["adjustments"], 1)
            if wide:
                self.assertGreater(len(drive.feedback.retakes), 0)
                retake_mps = cfg.LONG_ROUTE_RETAKE_MPS if settings["long_route"] else cfg.RETAKE_MPS
                self.assertTrue(all(r["speed_mps"] == retake_mps for r in drive.feedback.retakes))
            else:
                self.assertLess(msg.scene_status.used_time, 90)

    def test_complete_circle_never_jumps_to_finish(self):
        for direction in (1, -1):
            _, msg, images = synthetic_scene()
            route = sample_segments((-0.15, 0, 0), [(6*math.tau, direction/6)])[:, :3]
            drive = LoopDrive(msg, route)
            for k in range(14):
                msg.scene_status.used_time = k/15
                cmd = drive.update(msg, images)
            self.assertAlmostEqual(drive.station, 0)
            self.assertLess(cmd.steering*direction, 0)
            self.assertGreater(cmd.throttle, 0)
            self.assertFalse(drive.result()["completed"])

    def test_stop_latches(self):
        for fault in ("外部停止", "换场", "后溜", "缺相机", "近障", "定位跳变", "航向", "时限", "超速"):
            with self.subTest(fault=fault):
                _, msg, images = synthetic_scene()
                route = sample_segments((-0.15, 0, 0), [(10, 0)])[:, :3]
                drive = LoopDrive(msg, route)
                drive.update(msg, images)
                msg.main_vehicle.speed = 1.
                msg.scene_status.used_time = 0.1
                good = msg.model_copy(deep=True)
                if fault == "换场":
                    msg.scene_status.sub_scene_name = "新场景"
                elif fault == "后溜":
                    msg.main_vehicle.speed = -0.4
                elif fault == "缺相机":
                    images.pop()
                elif fault == "近障":
                    images[0].frame[278:380, 260:380] = 0
                elif fault == "定位跳变":
                    msg.pose_gnss.pos_x += 2.
                elif fault == "航向":
                    msg.pose_gnss.ori_z = 60.
                elif fault == "时限":
                    msg.scene_status.time_limit = 5
                elif fault == "超速":
                    msg.main_vehicle.speed = 4.
                else:
                    drive.halt(fault)
                command = drive.update(msg, images)
                self.assertEqual(command.throttle, 0)
                self.assertGreater(command.brake, 0)
                self.assertTrue(drive.reason)
                _, _, restored = synthetic_scene()
                good.scene_status.used_time = 0.2
                self.assertGreater(drive.update(good, restored).brake, 0)
                self.assertFalse(drive.result()["completed"])

    def test_actual_car_clearance(self):
        _, msg, images = synthetic_scene()
        route = sample_segments((-0.15, 0, 0), [(10, 0)])[:, :3]
        blocked = dict(pos_x=3.6, pos_y=0., ori_z=0., length=2., width=2.)
        drive = LoopDrive(msg, route, [blocked])
        self.assertEqual(drive.update(msg, images).throttle, 0)
        self.assertIn("接近", drive.reason)
        with self.assertRaises(ValueError):
            LoopDrive(msg, route[8:])


if __name__ == "__main__":
    unittest.main()
