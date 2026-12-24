"""短距离低速直行回归。使用合成场景，不占用 MetaCar 端口。"""

from collections import deque
import math
import unittest

import metacar
import numpy as np

from survey_drive import SurveyDrive
from test_capture import message, region, scene



def synthetic_scene():
    # 参照 12 月 18 日开场记录，图像、车辆反馈为模拟数据。
    regular = dict(region("16606", 0, 26.2, 0), pos_y=0, length=30, width=6)
    forbidden = dict(region("16846", 1, 26.2, 0), pos_y=21.9, length=30, width=30)
    static = scene([regular, forbidden])
    msg = message(0.0, name="停车区违规检测任务", x=-0.15)
    msg.pose_gnss.pos_y = msg.pose_gnss.ori_z = 0
    msg.main_vehicle.length, msg.main_vehicle.width = 4.814, 2.18
    msg.scene_status.time_limit = 120
    msg.obstacles = []
    frames = []
    positions = [(1.67, 0), (0, -1.09), (0, 1.09), (-2.17, 0)]
    for i, cam in enumerate(msg.sensor.ego_rgb_cams):
        cam.id = str(i)
        cam.image_width, cam.image_height = 640, 480
        cam.position.x, cam.position.y = positions[i]
        cam.position.z = 1.91
        cam.fov = 120
        cam.intrinsic_matrix = [184.752, 0, 320, 0, 138.564, 240, 0, 0, 1]
        frame = np.full((480, 640, 3), (140, 155, 160), dtype=np.uint8)
        frames.append(metacar.CameraFrame(id=cam.id, frame=frame))
    return static, msg, frames


class ShortDriveTests(unittest.TestCase):
    def test_delayed_vehicle_feedback(self):
        # 15 Hz 近似直线模型。不同踏板增益、延迟和静摩擦持续时间覆盖起步与刹停。
        for gain, delay, friction_s in [(75, 1, 0), (180, 2, 0), (400, 2, 1.35)]:
            with self.subTest(gain=gain, delay=delay):
                static, msg, frames = synthetic_scene()
                drive = SurveyDrive(static, msg)
                car, p = msg.main_vehicle, msg.pose_gnss
                x0 = p.pos_x
                peak_speed = 0.0
                first_gas = None
                pending = deque([(0.0, 0.0)] * delay)
                for i in range(300):
                    msg.scene_status.used_time = t = i / 15
                    command = drive.update(msg, frames)
                    self.assertEqual(command.throttle * command.brake, 0.0)
                    self.assertAlmostEqual(command.steering, 0.0, places=6)
                    if command.gear == metacar.GearMode.PARKING:
                        self.assertLessEqual(abs(car.speed), 0.05)
                        self.assertEqual(command.throttle, 0)
                    if drive.parked:
                        self.assertEqual(car.gear, metacar.GearMode.PARKING)
                        break
                    car.gear = command.gear
                    pending.append((command.throttle, command.brake))
                    car.throttle, car.brake = pending.popleft()
                    if car.throttle > 0 and first_gas is None:
                        first_gas = t
                    accel = gain * car.throttle - 48 * car.brake - 0.18
                    if first_gas is not None and t - first_gas < friction_s:
                        accel = 0.0
                    previous = car.speed
                    car.speed = max(0.0, previous + accel / 15)
                    if car.gear == metacar.GearMode.PARKING:
                        car.speed = 0
                    self.assertLessEqual(abs(car.speed - previous) * 15, 5.0)
                    peak_speed = max(peak_speed, car.speed)
                    p.vel_x = car.speed
                    p.pos_x += 0.5 * (previous + car.speed) / 15
                self.assertTrue(drive.parked, drive.reason)
                self.assertTrue(drive.result()["completed"], drive.reason)
                self.assertAlmostEqual(drive.station, p.pos_x - x0, delta=0.01)
                self.assertGreaterEqual(drive.station, 3.0)
                self.assertLessEqual(drive.station, 4.0)
                self.assertGreater(peak_speed, 0.6)
                self.assertLess(peak_speed, 1.8)

    def test_camera_and_pose_faults_latch_stop(self):
        for fault in ("缺前视", "黑屏", "横偏", "偏航", "超速", "后溜", "定位失效", "时间回退"):
            with self.subTest(fault=fault):
                static, msg, frames = synthetic_scene()
                drive = SurveyDrive(static, msg)
                for i in range(30):
                    msg.scene_status.used_time = i / 15
                    if drive.update(msg, frames).throttle > 0:
                        break
                else:
                    self.fail(f"未进入给油状态，{drive.reason}")
                msg.main_vehicle.speed = 0.6
                msg.scene_status.used_time += 1 / 15
                good = msg.model_copy(deep=True)
                if fault == "缺前视":
                    frames = frames[1:]
                elif fault == "黑屏":
                    frames[0].frame.fill(0)
                elif fault == "横偏":
                    msg.pose_gnss.pos_y += 1.0
                elif fault == "偏航":
                    msg.pose_gnss.ori_z += 12
                elif fault == "超速":
                    msg.main_vehicle.speed = 2.5
                elif fault == "后溜":
                    msg.main_vehicle.speed = -0.5
                elif fault == "定位失效":
                    msg.pose_gnss.pos_x = math.nan
                elif fault == "时间回退":
                    msg.scene_status.used_time = 0.0
                cmd = drive.update(msg, frames)
                self.assertTrue(drive.reason)
                self.assertEqual(cmd.throttle, 0)
                self.assertGreater(cmd.brake, 0)
                _, _, restored = synthetic_scene()
                for _ in range(4):
                    good.scene_status.used_time += 1 / 15
                    self.assertEqual(drive.update(good, restored).throttle, 0)
                self.assertFalse(drive.result()["completed"])

    def test_signed_acceleration_crosses_zero(self):
        static, msg, frames = synthetic_scene()
        msg.main_vehicle.speed = -0.08
        drive = SurveyDrive(static, msg)
        drive.update(msg, frames)
        msg.scene_status.used_time = 0.1
        msg.main_vehicle.speed = 0.12
        drive.update(msg, frames)
        self.assertAlmostEqual(drive.telemetry()["accel_mps2"], 2.0)

    def test_loss_of_image_during_final_braking(self):
        static, msg, frames = synthetic_scene()
        drive = SurveyDrive(static, msg)
        for i in range(65):
            msg.scene_status.used_time = i / 15
            msg.main_vehicle.speed = 0 if i < 15 else 1
            msg.pose_gnss.pos_x = -0.15 + max(0, i-15) / 15
            cmd = drive.update(msg, frames)
            if drive.reason:
                break
        self.assertGreater(drive.station, 2.5)
        self.assertGreater(cmd.brake, 0)
        reason = drive.reason
        msg.scene_status.used_time += 1 / 15
        msg.pose_gnss.pos_x += 1 / 15
        emergency = drive.update(msg, frames[1:])
        self.assertNotEqual(drive.reason, reason)
        self.assertEqual(emergency.throttle, 0)
        self.assertGreater(emergency.brake, cmd.brake)
        self.assertFalse(drive.result()["completed"])

    def test_reject_insufficient_space(self):
        static, msg, frames = synthetic_scene()
        # 将停车区近沿移到车头前 1 m 内，目标距离应无法满足。
        static.vla_extension.regions[0].pos_x = 18
        try:
            drive = SurveyDrive(static, msg)
        except ValueError:
            return
        for i in range(45):
            msg.scene_status.used_time = i / 15
            self.assertEqual(drive.update(msg, frames).throttle, 0)
        self.assertTrue(drive.reason)
        self.assertFalse(drive.result()["completed"])

    def test_stationary_brake_echo_prevents_throttle(self):
        static, msg, frames = synthetic_scene()
        drive = SurveyDrive(static, msg)
        msg.main_vehicle.brake = 0.1
        for i in range(28):
            msg.scene_status.used_time = i / 15
            self.assertEqual(drive.update(msg, frames).throttle, 0)
        self.assertEqual(drive.station, 0)
        self.assertFalse(drive.result()["completed"])


if __name__ == "__main__":
    unittest.main()
