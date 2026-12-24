"""按旧巡检路线和实拍位置只读复查。没有保留照片时跳过实拍用例。"""
import json
from pathlib import Path
from unittest import TestCase

import cv2
import numpy as np

from control.loop_drive import LoopDrive
from navigation.feedback import Feedback
from navigation.site import path_gap
from patrol import begin_loop
from test_survey_drive import synthetic_scene


class WaitReplay(TestCase):
    def test_dec22_one_continuous_yield_and_safe_finish_request(self):
        """沿录像的实测位姿复核决策，不能用新指令推断录像以外的真实车辆位置。"""
        from metacar import GearMode
        from navigation import settings as cfg
        folder = Path(__file__).resolve().parents[1]/"runs"/"20261222_141749_997322"

        def read(name):
            if not (folder/name).is_file():
                self.skipTest("本机未保留该批次数据")
            return json.loads((folder/name).read_text("utf8"))

        xy = np.asarray(read("detect.json")["route"])
        yaw = np.unwrap(np.arctan2(*np.gradient(xy, axis=0).T[::-1]))
        regions = read("static.json")["vla_extension"]["regions"]
        for indices in (range(295, 327), range(770, 774)):
            _, msg, frames = synthetic_scene()
            drive = LoopDrive(msg, np.column_stack((xy, yaw)))
            nav = Feedback(regions, [])
            drive.enable_feedback(nav, msg)
            tr = nav.traffic
            for i in indices:
                row = read(f"samples/{i:05d}.json")
                t = msg.scene_status.used_time = row["scene_status"]["used_time"]
                if t-tr.scanned < cfg.HAZARD_INTERVAL_S:
                    continue
                for name in ("pos_x", "pos_y", "ori_z"):
                    setattr(msg.pose_gnss, name, row["pose_gnss"][name])
                msg.main_vehicle.gear = GearMode.DRIVE
                msg.main_vehicle.speed = row["main_vehicle"]["speed"]
                files = {im["id"]: folder/im["file"] for im in row["images"] if im["file"]}
                for f in frames:
                    if f.id not in files or not files[f.id].is_file():
                        self.skipTest("本机未保留该批次原图")
                    f.frame = cv2.imdecode(np.fromfile(files[f.id], np.uint8), 1)
                pos = msg.pose_gnss.pos_x, msg.pose_gnss.pos_y
                station = drive.arc[np.argmin(np.linalg.norm(xy-pos, axis=1))]
                if i < 770:
                    tr.tracker.observe(row, {f.id: f.frame for f in frames})
                    tr.scanned = t
                    tr.observe(msg, {}, None)
                    tr.protect(nav, station, 115.-t, cfg.NEAR_MPS)
                else:
                    drive.station = station
                    drive.started = drive.first_move = 1.
                    drive.last_progress = (t, station)
                    cmd = drive.update(msg, frames)
                    self.assertEqual(cmd.gear, GearMode.DRIVE, i)
                    self.assertIsNone(drive.reason, i)
                    self.assertFalse(tr.avoidance.park_here, i)
                    self.assertGreater(drive.speed, 0., i)
            if indices.start == 295:
                # 更早发现停车点受威胁，但没有可行的驶离曲线。只应产生一次让行和一次恢复。
                self.assertEqual([e["action"] for e in tr.events], ["驶离受阻", "让行", "恢复"])
                warning, wait, resume = tr.events
                self.assertEqual(warning["track_id"], wait["track_id"])
                self.assertLess(warning["time_s"], wait["time_s"])
                self.assertGreater(warning["stop_risk_s"], 0.)
                self.assertGreater(resume["waited_s"], cfg.CLEAR_HOLD_S)
            else:
                self.assertTrue(tr.avoidance.stop_requested)
                self.assertEqual(path_gap(nav.points[-1:], nav.size, nav.restricted, planning=True), 1)

    def test_red_car_grid_and_subsequent_real_silver_car(self):
        folder = Path(__file__).resolve().parents[1]/"runs"/"20261222_122247_344909"
        if not (folder/"detect.json").exists() or not (folder/"frames/00348_00.png").exists():
            self.skipTest("本机未保留该批次录像")

        def read(name):
            return json.loads((folder/name).read_text("utf8"))

        regions = read("static.json")["vla_extension"]["regions"]
        route = np.asarray(read("detect.json")["route"])
        yaw = np.unwrap(np.arctan2(*np.gradient(route, axis=0).T[::-1]))
        _, msg, _ = synthetic_scene()
        drive = LoopDrive(msg, np.column_stack((route, yaw)))
        nav = Feedback(regions, [])
        drive.enable_feedback(nav, msg)
        tr = nav.traffic
        for i in [*range(270, 287), *range(336, 349)]:
            sample = read(f"samples/{i:05d}.json")
            t = sample["scene_status"]["used_time"]
            frames = {im["id"]: cv2.imdecode(np.fromfile(folder/im["file"], np.uint8), 1)
                      for im in sample["images"]}
            msg.scene_status.used_time = t
            msg.main_vehicle.speed = sample["main_vehicle"]["speed"]
            for k in ("pos_x", "pos_y", "ori_z"):
                setattr(msg.pose_gnss, k, sample["pose_gnss"][k])
            tr.tracker.observe(sample, frames)
            tr.scanned = t
            tr.observe(msg, {}, None, stationary=((40.23, 13.34),))
            station = drive.arc[np.argmin(np.linalg.norm(route-tr.xy_yaw[:2], axis=1))]
            if 277 <= i <= 285:
                self.assertFalse(tr._conflicts(nav, station), i)
                self.assertGreater(tr.protect(nav, station, 60., 2.), 0.)
            if i == 348:
                self.assertTrue(any(h.kind == "vehicle" and h.moving and h.vy < -1.
                                    for _, h in tr._conflicts(nav, station)))
                self.assertEqual(tr.protect(nav, station, 30., 2.), 0.)
                self.assertTrue(tr.holding)

    def test_dec22_rear_corner_and_late_crossing(self):
        from perception.hazards import Hazard
        folder = Path(__file__).resolve().parents[1]/"runs"/"20261222_133513_562852"
        if not (folder/"detect.json").exists():
            self.skipTest("本机未保留该批次路线")
        xy = np.asarray(json.loads((folder/"detect.json").read_text("utf8"))["route"])
        yaw = np.unwrap(np.arctan2(*np.gradient(xy, axis=0).T[::-1]))
        _, msg, _ = synthetic_scene()
        drive = LoopDrive(msg, np.column_stack((xy, yaw)))
        nav = Feedback([], [])
        drive.enable_feedback(nav, msg)
        tr = nav.traffic
        # 原日志两次后侧误停。第二次弯道以后仍有潜在冲突，不能回推到车旁。
        for t, pose, v, other in (
                (96.551, (8.182, 16.466, -3.36447), .209, (12.79, 18.43, .07, 2.36)),
                (97.433, (8.113, 16.474, -3.35910), 0., (11.33, 18.86, -1.52, .44))):
            tr.xy_yaw, tr.speed, tr.t = pose, v, t
            tr.items = (Hazard(*other[:2], 2.5, *other[2:], "vehicle", t, True, True, 32),)
            station = drive.arc[np.argmin(np.linalg.norm(xy-pose[:2], axis=1))]
            self.assertGreater(tr.protect(nav, station, 115-t, 2.), 1.9)
            self.assertFalse(tr.holding)
        # 单独从被困时的原始姿态决策。此时无法验证任何出口，不能强行加速。
        tr.t, tr.xy_yaw, tr.speed = 100.469, (7.741, 16.511, -3.33326), .908
        tr.items = (Hazard(8.5, 8.24, 2.5, -1.72, 2.68, "vehicle", tr.t, True, True, 33),)
        station = drive.arc[np.argmin(np.linalg.norm(xy-tr.xy_yaw[:2], axis=1))]
        self.assertEqual(tr.protect(nav, station, 115-tr.t, 2.), 0.)
        self.assertEqual(tr.events[-2]["action"], "驶离受阻")
        self.assertLess(tr.events[-2]["stop_risk_s"], 2.)

    def test_dec22_grid_dips_do_not_end_patrol(self):
        from metacar import GearMode
        folder = Path(__file__).resolve().parents[1]/"runs"/"20261222_140413_482719"
        if not (folder/"detect.json").exists():
            self.skipTest("本机未保留该批次路线")
        regions = json.loads((folder/"static.json").read_text("utf8"))["vla_extension"]["regions"]
        xy = np.asarray(json.loads((folder/"detect.json").read_text("utf8"))["route"])
        yaw = np.unwrap(np.arctan2(*np.gradient(xy, axis=0).T[::-1]))
        for i in (502, 503, 504, 505, 506, 673):
            path = folder/"samples"/f"{i:05d}.json"
            if not path.is_file():
                self.skipTest("本机未保留相机数据")
            s = json.loads(path.read_text("utf8"))
            _, msg, frames = synthetic_scene()
            cam_type = type(msg.sensor.ego_rgb_cams[0])
            msg.sensor.ego_rgb_cams = [cam_type.model_validate(c, by_name=True)
                                       for c in s["sensor"]["ego_rgb_cams"]]
            drive = LoopDrive(msg, np.column_stack((xy, yaw)))
            nav = Feedback(regions, [])
            drive.enable_feedback(nav, msg)
            paths = {p["id"]: folder/p["file"] for p in s["images"] if p["file"]}
            for im in frames:
                if im.id not in paths or not paths[im.id].is_file():
                    self.skipTest("本机未保留实拍照片")
                im.frame = cv2.imdecode(np.fromfile(paths[im.id], np.uint8), 1)
            for k in ("pos_x", "pos_y", "ori_z"):
                setattr(msg.pose_gnss, k, s["pose_gnss"][k])
            msg.main_vehicle.gear = GearMode.DRIVE
            msg.main_vehicle.speed = s["main_vehicle"]["speed"]
            t = msg.scene_status.used_time = s["scene_status"]["used_time"]
            pos = msg.pose_gnss.pos_x, msg.pose_gnss.pos_y
            drive.station = drive.arc[np.argmin(np.linalg.norm(xy-pos, axis=1))]
            drive.started = drive.first_move = 1.
            drive.last_progress = (t, drive.station)
            cmd = drive.update(msg, frames)
            self.assertEqual(cmd.gear, GearMode.DRIVE, i)
            self.assertIsNone(drive.reason, i)
            self.assertFalse(nav.traffic.holding, i)

    def test_photo_shift_preserves_clearance_beside_parking_row(self):
        from unittest.mock import patch
        from perimeter_fixture import begin_reference_sweep
        static, msg, images = synthetic_scene()
        zone = static.vla_extension.regions[1]
        zone.pos_y, zone.length, zone.width = 26.1, 40., 40.
        with patch("patrol.locate", return_value=[dict(center=(12., .1), coarse=False),
                                                  dict(center=(13., 8.9), coarse=False)]):
            drive, patrol = begin_reference_sweep(static, msg, images)
        nav = patrol.feedback
        nav.sightings = (24.41, ((12.21, .08), (13.01, 8.9), (15.46, 24.69), (39.64, 13.26)))
        nav.speed(24.41, 90.)
        section = drive.points[(drive.arc >= 27.) & (drive.arc < 47.)]
        self.assertTrue(nav.changes)
        self.assertEqual(path_gap(section, drive.size, nav.parking_rows, planning=True), len(section))
