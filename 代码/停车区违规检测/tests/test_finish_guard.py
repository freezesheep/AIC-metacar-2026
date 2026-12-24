"""离线复核禁停区入口、出口选择和原驻车上报条件。"""
from collections import deque
from concurrent.futures import Future
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import cv2
from metacar import GearMode
import numpy as np
import shapely

from control.loop_drive import LoopDrive, TIMEOUT_STOP
from controller import Inspection
from navigation import settings as cfg
from navigation.connector import sample_segments
from navigation.feedback import Feedback
from navigation.site import path_gap
from perception.hazards import Hazard
from test_survey_drive import synthetic_scene


class FinishGuardTests(TestCase):
    def route(self, station):
        _, msg, _ = synthetic_scene()
        drive = LoopDrive(msg, sample_segments((-.15, 0., 0.), [(72., 0.)])[:, :3])
        nav = Feedback([], [])
        nav.restricted = shapely.box(14., -9., 54., 9.)
        drive.enable_feedback(nav, msg)
        tr = nav.traffic
        tr.t, tr.speed, tr.xy_yaw = 100., 2., (station-.15, 0., 0.)
        return nav, tr

    def test_gate_before_long_grid(self):
        nav, tr = self.route(5.8)
        check = nav.drive.finish_guard.review
        self.assertFalse(check(nav, 5.8, 75.))
        tr.t += 1.
        self.assertTrue(check(nav, 5.8, 20.))
        tr.protect(nav, 5.8, 15., 2.)
        self.assertTrue(tr.avoidance.stop_selected)
        self.assertLess(nav.arc[-1], 11.)
        self.assertEqual(path_gap(nav.points[-1:], nav.size, nav.restricted, planning=True), 1)

    def test_exit_blocked_by_silver_car_and_new_cone(self):
        for sign in (1., -1.):
            nav, tr = self.route(34.)
            nav.forbidden = shapely.box(0., sign*4., 70., sign*9.)
            check = nav.drive.finish_guard.review
            # 一侧有墙，另一侧有来车。即使预算不足也不能强行转出。
            tr.items = (Hazard(40., -10.*sign, 2.5, 0., 2.*sign, "vehicle", tr.t,
                               moving=True, confirmed=True, track_id=9),)
            self.assertFalse(check(nav, 34., 12.))
            self.assertFalse(tr.avoidance.stop_requested)
            tr.items = ()
            tr.t += 1.
            self.assertTrue(check(nav, 34., 11.))
            self.assertLess(sign*nav.points[-1, 1], -9.)
            self.assertEqual(path_gap(nav.points, nav.size, nav.forbidden, planning=True), len(nav.points))
            # 选好出口后插入路障，当帧仍要制动让行。
            tr.items = (Hazard(36., 0., .45, 0., 0., "barrier", tr.t, confirmed=True, track_id=10),)
            self.assertEqual(tr.protect(nav, 34., 6., 2.), 0.)
            self.assertTrue(tr.holding)
            self.assertFalse(tr.avoidance.park_here)

    def test_waiting_can_select_exit_without_releasing_brake(self):
        nav, tr = self.route(34.)
        tr.holding, tr.hold_since, tr.speed = True, tr.t-4., 0.
        self.assertTrue(nav.drive.finish_guard.review(nav, 34., 11.))
        self.assertEqual(tr.protect(nav, 34., 6., 2.), 0.)
        self.assertTrue(tr.holding)
        self.assertFalse(tr.avoidance.park_here)
        tr.t += cfg.CLEAR_HOLD_S+.1
        self.assertGreater(tr.protect(nav, 34., 5., 2.), 0.)
        self.assertFalse(tr.holding)

    def test_dec23_delayed_feedback_and_submission_gate(self):
        folder = Path(__file__).resolve().parents[1]/"runs"/"20261223_194411_439493"

        def read(name):
            if not (folder/name).is_file():
                self.skipTest("本机未保留此批次运行数据")
            return json.loads((folder/name).read_text("utf8"))

        result = read("detect.json")
        points = np.asarray(result["route"])
        heading = np.unwrap(np.arctan2(*np.gradient(points, axis=0).T[::-1]))
        _, msg, frames = synthetic_scene()
        drive = LoopDrive(msg, np.column_stack((points, heading)))
        nav = Feedback(read("static.json")["vla_extension"]["regions"], [])
        drive.enable_feedback(nav, msg)
        tr = nav.traffic
        # 回放从 95 秒开始，静止车先验只取此前已经看见的坐标。
        nav.stationary = tuple(tuple(np.median(seen, axis=0)) for m in result["markers"]
                               if (seen := [v["center"] for v in m["views"] if v["time_s"] < 94.]))
        events = read("route.json")["traffic"]
        # 用原位姿重建障碍轨迹。改向后只回放同一时刻的世界坐标目标，
        # 不能把旧视角照片当成新相机画面。
        snapshots = {}
        for n in range(550, 664):
            sample = read(f"samples/{n:05d}.json")
            t = sample["scene_status"]["used_time"]
            if snapshots and t-max(snapshots) < cfg.HAZARD_INTERVAL_S:
                continue
            images = {}
            for im in sample["images"]:
                path = folder/im["file"]
                if not path.is_file():
                    self.skipTest("本机未保留实拍图像")
                images[im["id"]] = cv2.imdecode(np.fromfile(path, np.uint8), 1)
            tr.tracker.observe(sample, images, nav.stationary)
            snapshots[t] = tr.tracker.snapshot

        def observe(*args):
            t = msg.scene_status.used_time
            tr.tracker.snapshot = snapshots[max(s for s in snapshots if s <= t)] if t <= max(snapshots) else ()

        tr.tracker.observe = observe
        car, pose = msg.main_vehicle, msg.pose_gnss
        car.gear = GearMode.DRIVE
        drive.started = drive.first_move = 1.
        with (folder/"controls.csv").open(encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                t = msg.scene_status.used_time = float(row["t_s"])
                if t < 95.:
                    continue
                drive.station = float(row["progress_m"])
                drive.last_progress = (t, drive.station)
                car.speed = drive.ref = float(row["speed_mps"])
                car.throttle, car.brake = float(row["throttle_cmd"]), float(row["brake_echo"])
                car.steering = float(row["steering_cmd"])
                pose.pos_x, pose.pos_y, pose.ori_z = (float(row[k]) for k in ("x_m", "y_m", "yaw_deg"))
                tr.events[:] = [e for e in events if e["time_s"] < t]
                cmd = drive.update(msg, frames)
                if tr.avoidance.stop_requested:
                    break
        self.assertEqual(tr.events[-1]["action"], "提前驶出禁停区")
        self.assertLess(t, 103.)
        start, preview = t, None
        yaw = -math.radians(pose.ori_z)
        x, y = pose.pos_x-1.1*math.cos(yaw), pose.pos_y-1.1*math.sin(yaw)
        delay = deque([(car.throttle, car.brake, car.steering)]*2)
        for i in range(1, 15*30):
            car.gear = cmd.gear
            delay.append((cmd.throttle, cmd.brake, cmd.steering))
            car.throttle, car.brake, car.steering = delay.popleft()
            v = car.speed
            car.speed = max(0., v+(180*car.throttle-48*car.brake-.18)/15)
            ds = (v+car.speed)/30
            turn = -math.tan(.7*car.steering)*ds/2.7
            x += ds*math.cos(yaw+turn/2)
            y += ds*math.sin(yaw+turn/2)
            yaw += turn
            pose.pos_x, pose.pos_y = x+1.1*math.cos(yaw), y+1.1*math.sin(yaw)
            pose.ori_z = -math.degrees(yaw) % 360
            t = msg.scene_status.used_time = start+i/15
            cmd = drive.update(msg, frames)
            if not preview and (drive.station >= .90*drive.limit or t >= 105.):
                preview = t
            if drive.parked:
                break
        self.assertEqual(car.gear, GearMode.PARKING)
        self.assertTrue(drive.parked)
        self.assertEqual(drive.reason, TIMEOUT_STOP)
        self.assertLess(t, 118.5)
        self.assertLess(preview, t)
        self.assertLess(drive.peak_accel, cfg.MAX_ACCEL_MPS2)
        body = shapely.Polygon(nav.size.corners([[pose.pos_x, pose.pos_y, yaw]])[0])
        self.assertGreater(body.distance(nav.restricted), cfg.BODY_MARGIN_M)

        # 仅模拟预读任务已完成，各项发送门限和防重逻辑照常执行。
        with TemporaryDirectory() as temp:
            mission = Inspection(None, None)
            mission.folder = Path(temp)
            mission.preview = Future()
            mission.preview.set_result(dict(answer=["B-02"], end_s=preview, distinct_frames=2, markers=[]))
            api = Mock()
            rec = SimpleNamespace(failed=False, name=msg.scene_status.sub_scene_name, survey=drive, skipped=0)
            self.assertFalse(mission.send_if_ready(api, msg, cmd, rec))
            msg.scene_status.used_time = 118.6
            self.assertTrue(mission.send_if_ready(api, msg, cmd, rec))
            self.assertFalse(mission.send_if_ready(api, msg, cmd, rec))
            api.set_vehicle_control.assert_called_once()
