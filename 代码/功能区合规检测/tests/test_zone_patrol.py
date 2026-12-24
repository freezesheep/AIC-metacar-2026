"""只使用模拟 SDK、简化纵向动力学和单轨模型，不连接元动力。"""
from __future__ import annotations

import math
import tempfile
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch, Mock

import metacar
import numpy as np
import cv2

import zone_drive
import zone_patrol
import zone_run
from .test_zone_approach import DemoApi, AREA
from .test_zone_capture import images as sample_images, message, scene
from zone_board import BoardReader
from zone_data import read_json
from zone_drive import PatrolDrive, RouteHints, near_blocked
from zone_patrol import run_patrol


class Sim:
    """车速为带符号 m/s，方向盘指令正右，主车参考点在后轴前 1.1 m。"""
    def __init__(self, start=(30.68, -4.05, 180.), t=14., gain=255., delay=1):
        self.x, self.y, yaw = start
        self.a = -math.radians(yaw)
        self.t, self.v, self.gain, self.gear = t, 0., gain, 3
        self.queue = [metacar.VehicleControl(gear=metacar.GearMode.PARKING)] * delay
        self.frames = [metacar.CameraFrame(id=c.id, frame=np.full((48, 64, 3), 150, np.uint8))
                       for c in message(t).sensor.ego_rgb_cams]
        self.peak = 0.
        self.frozen = False

    def state(self):
        msg = message(self.t, speed=self.v, gear=self.gear, x=self.x)
        msg.pose_gnss.pos_y = self.y
        msg.pose_gnss.ori_z = -math.degrees(self.a)
        return msg

    def advance(self, cmd):
        dt = 1/15
        if cmd.throttle*cmd.brake or (cmd.gear.value == 3 and self.v > .11):
            raise AssertionError("踏板冲突或有速度时换 P 挡")
        self.queue.append(cmd)
        u = self.queue.pop(0)
        self.gear = u.gear.value
        new = max(0., self.v + (self.gain*u.throttle - 50*u.brake - .27)*dt)
        if self.gear == 3 or self.v == 0 and u.throttle < .0064:
            new = 0.
        step = (new+self.v)*.5*dt
        da = -step*math.tan(.70*u.steering)/2.7
        self.x += step*math.cos(self.a+da/2)+1.1*(math.cos(self.a+da)-math.cos(self.a))
        self.y += step*math.sin(self.a+da/2)+1.1*(math.sin(self.a+da)-math.sin(self.a))
        self.a += da
        self.t += dt
        self.v = new
        if not self.frozen:
            # 模拟地面纹理随车角度和位置逐帧变化，旧帧仍可由后台保存。
            front = self.frames[0]
            frame = front.frame.copy()
            frame[30:32, 5:15] = 140+int(self.t*15)%20
            self.frames[0] = metacar.CameraFrame(id=front.id, frame=frame)
        self.peak = max(new, self.peak)


class SyncWriter:
    """离线快速喂帧时将写盘和推理与仿真时钟同步，避免线程调度主导测试。"""
    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    @staticmethod
    def submit(fn, *args):
        f = Future()
        f.set_result(fn(*args))
        return f


class Session(DemoApi):
    def __init__(self):
        super().__init__()
        self.sim = None
        self.count = 0

    def set_vehicle_control(self, command, vla_extension=None):
        self.count += 1
        if self.sim is None:
            if self.car.gear == 3 and command.gear == metacar.GearMode.DRIVE:
                raise AssertionError("进入巡检前提前给了 D 挡")
            return super().set_vehicle_control(command, vla_extension)
        if vla_extension is not None:
            raise AssertionError("不得提交")
        self.sim.advance(command)

    def main_loop(self):
        for msg, frames in super().main_loop():
            yield msg, frames
            if self.car.gear == 3:
                # 停够 0.8 秒，并允许读牌完成后在同一连接中切换到四路模拟画面。
                if not hasattr(self, "parked_at"):
                    self.parked_at = self.car.t
                if self.car.t-self.parked_at > .81:
                    break
        self.sim = Sim(start=(34.6-self.car.x, -4.05, 180.), t=self.car.t)
        for _ in range(1800):
            msg = self.sim.state()
            yield msg, self.sim.frames
            if msg.scene_status.used_time >= 119.:
                return


class PatrolTests(unittest.TestCase):
    def test_survey_drains_recognition_in_order_including_last_view(self):
        seen = []

        def identify(data, frames):
            self.assertEqual(len(frames), 4)
            self.assertTrue(all(meta["sha256"] for meta, _ in frames))
            seen.append(data["scene_status"]["used_time"])

        with (tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=1) as recognition,
              ThreadPoolExecutor(max_workers=1) as writer):
            rec = zone_patrol.Survey(Path(tmp), scene(), message(0.).scene_status, writer, recognition,
                                     Mock(scan=identify))
            for t in (0., .31, .62):
                msg = message(t)
                rec.push(msg, sample_images(msg), metacar.VehicleControl(),
                         detail=dict(phase="巡检", completed=False),
                         final_reason="结束" if t == .62 else None)
            rec.check(wait=True)
            self.assertFalse(rec.failed)
            self.assertFalse(rec.scans)
            self.assertEqual(seen, [0., .31, .62])

    def test_survey_signals_inference_error(self):
        inv = Mock()
        inv.scan.side_effect = ValueError("无效标定")
        with (tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=1) as recognition,
              ThreadPoolExecutor(max_workers=1) as writer):
            rec = zone_patrol.Survey(Path(tmp), scene(), message(0.).scene_status, writer, recognition, inv)
            msg = message(0.)
            rec.push(msg, sample_images(msg), metacar.VehicleControl(), final_reason="结束")
            with self.assertLogs("zone_capture", level="ERROR"):
                rec.check(wait=True)
            self.assertTrue(rec.failed)

    def test_planning_votes_ignore_frozen_images_and_single_detections(self):
        hints = RouteHints()
        frame = np.full((48, 64, 3), 150, np.uint8)
        with patch.object(zone_drive, zone_drive.observed.__name__,
                          side_effect=lambda views, pose, fixed: [(1., 3.)] if views else []):
            for t in (0., .3, .7):
                hints.update({0: ({}, frame)}, {}, t)
            self.assertFalse(hints.stable())
            for i in (1, 2):
                frame[38, 5] += 1
                hints.update({0: ({}, frame)}, {}, .8+.25*i)
        self.assertEqual(hints.stable(), [(1., 3.)])

    def test_dense_side_views_after_passing_and_route_locked_after_turn(self):
        sim = Sim()
        drive = PatrolDrive(AREA, [], sim.state())
        for _ in range(30):
            sim.advance(drive.update(sim.state(), sim.frames))
        old = drive.points
        drive.track["turn"] = True
        drive.rescan = 0.
        pt = (sim.x+8., sim.y+5.)
        drive.update(sim.state(), sim.frames, [(pt, None)])
        self.assertIs(drive.points, old)
        self.assertTrue(drive.telemetry()["dense"])
        self.assertEqual(drive.retakes, [])
        sim.advance(metacar.VehicleControl(gear=metacar.GearMode.DRIVE))
        drive.update(sim.state(), sim.frames, [(pt, "B-01")])
        self.assertFalse(drive.telemetry()["dense"])
        self.assertIs(drive.points, old)

    def test_repeated_camera_stops_after_real_displacement(self):
        sim = Sim()
        sim.frozen = True
        drive = PatrolDrive(AREA, [], sim.state())
        for _ in range(90):
            cmd = drive.update(sim.state(), sim.frames)
            if drive.failed:
                break
            sim.advance(cmd)
        else:
            self.fail("前视画面冻结后没有触发保护")
        self.assertIn("未更新", drive.reason)
        self.assertLess(drive.track["progress_m"], 1.)
        self.assertEqual(cmd.throttle, 0.)
        self.assertGreater(cmd.brake, 0.)

    def test_blue_floor_and_dark_occlusion(self):
        floor = np.full((480, 640, 3), (113, 189, 204), np.uint8)
        frame = cv2.cvtColor(floor, cv2.COLOR_HSV2BGR)
        self.assertFalse(near_blocked(frame))
        frame[300:380, 288:352] = [60, 45, 35]
        self.assertTrue(near_blocked(frame))

    def test_recovery_after_delayed_throttle_preserves_cruise_speed(self):
        # 模拟连续 0.8 秒给油无响应，之后按延迟队列恢复动力。
        for target in (zone_drive.CRUISE, zone_drive.CORNER):
            for initial in (1., 1.5, 1.9, 2.1, 2.25, 2.45, 2.60, 2.75):
                for gain in (240, 310, 460, 580, 640):
                    for lag in (1, 2, 3, 4):
                        case = target, initial, gain, lag
                        ctrl = zone_drive.Cruise()
                        ctrl.last = v = initial
                        ctrl.launch = -1.2
                        queue = [(0., 0.)]*lag
                        speeds = []
                        for step in range(150):
                            queue.append(ctrl.update(v, target, 1/15, step/15))
                            throttle, brake = queue.pop(0)
                            a = (gain if step >= 12 else 0.)*throttle - 50*brake - .27
                            self.assertLessEqual(abs(a), 5., case)
                            v = max(0., v+a/15)
                            speeds.append(v)
                        self.assertLessEqual(max(speeds), zone_drive.MAX_SPEED, case)
                        self.assertAlmostEqual(sum(speeds[-45:])/45, target, delta=.10, msg=case)

    def test_closed_loop_with_retake_and_stop(self):
        for gain, lag in ((240, 1), (310, 2)):
            sim = Sim(gain=gain, delay=lag)
            drive = PatrolDrive(AREA, [], sim.state())
            marks = [((18., .75), None), ((17., 11.6), "K-05"), ((6., -17.9), None)]
            for _ in range(1650):
                cmd = drive.update(sim.state(), sim.frames, marks)
                sim.advance(cmd)
                if drive.done:
                    break
            self.assertTrue(drive.done and not drive.failed, (gain, drive.reason, sim.t, sim.peak))
            self.assertLess(sim.peak, 3.)
            self.assertLess(sim.t, 113.)
            self.assertEqual(sim.gear, 3)
            self.assertGreaterEqual(len(drive.retakes), 1)
            self.assertLessEqual(len(drive.retakes), 2)
            self.assertLess(math.dist(drive.points[-1], (sim.x, sim.y)), .8)

    def test_failures_lock_out_throttle(self):
        for reason in ("相机", "STOP", "横偏", "临近时限", "黑屏", "近车", "异常速度", "时钟", "遮挡"):
            sim = Sim()
            drive = PatrolDrive(AREA, [], sim.state())
            for _ in range(35):
                sim.advance(drive.update(sim.state(), sim.frames))
            msg, frames = sim.state(), sim.frames
            if reason == "相机":
                frames = frames[1:]
            if reason == "横偏":
                msg.pose_gnss.pos_y += 1.2
            if reason == "临近时限":
                msg.scene_status.time_limit = sim.t+5
            if reason == "黑屏":
                frames[0].frame[:] = 0
            if reason == "异常速度":
                msg.main_vehicle.speed = 3.1
            if reason == "时钟":
                msg.scene_status.used_time += .8
            if reason == "遮挡":
                frames[0].frame[28:40, 25:40] = 0
            targets = [((sim.x-4., sim.y), None)] if reason == "近车" else []
            cmd = drive.update(msg, frames, targets, halt=reason == "STOP")
            self.assertTrue(drive.failed, reason)
            if reason == "近车":
                self.assertEqual(drive.blocker["xy"], targets[0][0])
                self.assertEqual(drive.blocker["source"], "多帧定位")
            self.assertGreater(cmd.brake, 0.)
            self.assertEqual(cmd.throttle, 0.)
            for _ in range(55):
                sim.advance(cmd)
                cmd = drive.update(sim.state(), sim.frames)
                self.assertEqual(cmd.throttle, 0.)
            self.assertTrue(drive.done)
            self.assertEqual(sim.gear, 3)

    @unittest.skipUnless(Path("C:/Windows/Fonts/msyh.ttc").exists(), "合成中文牌需要微软雅黑")
    @patch.object(zone_run, ThreadPoolExecutor.__name__, SyncWriter)
    @patch.object(zone_patrol, ThreadPoolExecutor.__name__, SyncWriter)
    def test_entry_to_patrol_same_connection(self):
        api = Session()
        with tempfile.TemporaryDirectory() as output:
            folder = run_patrol(api, BoardReader(), Path(output))
            read = read_json(folder/"rules.json")
            self.assertTrue(read["approach_completed"])
            result = read_json(folder/"patrol.json")
            self.assertTrue(result["completed"], result["reason"])
            self.assertEqual(result["rules"], read["rules"])
            self.assertEqual(result["region_id"], AREA["id"])
            self.assertGreater(len(result["route"]), 250)
            self.assertEqual(result["vehicles"], [])
            self.assertTrue((folder/"survey/index.html").is_file())
            self.assertTrue((folder/"patrol.html").is_file())
            self.assertFalse(read_json(folder/"survey/summary.json")["warnings"])
            self.assertGreaterEqual(read_json(folder/"survey/recording.json")["patrol"]["control_ms"], 0.)
            self.assertEqual(api.sim.gear, 3)

    @unittest.skipUnless(Path("C:/Windows/Fonts/msyh.ttc").exists(), "合成中文牌需要微软雅黑")
    def test_failed_read_does_not_continue(self):
        reader = Mock()
        reader.read.return_value = []
        api = DemoApi()
        with tempfile.TemporaryDirectory() as output, patch.object(zone_run, ThreadPoolExecutor.__name__, SyncWriter):
            folder = run_patrol(api, reader, Path(output))
            self.assertFalse((folder/"survey").exists())
            self.assertEqual(read_json(folder/"rules.json")["status"], "review")
            self.assertEqual(api.car.gear, 3)


if __name__ == "__main__":
    unittest.main()
