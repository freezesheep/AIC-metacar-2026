"""合成车位与相机，检查请求 P 挡、收到回显和补采画面的时序。"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import cv2
import metacar
import numpy as np

import config
from control.parking import ParkingEntry
from control.speed import DriveLimits
from control.steering import Tracker
from controller import Navigator
from navigation.parking import plan_parking
from run_log import RunLog
from tests.drive_model import Inline
from tests.test_open_parking import campus


class ParkingArrivalTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ext, start, self.msg, task = campus()
        course, path = plan_parking(ext, start, self.msg, task=task)
        limits = DriveLimits(30, 5)
        record = RunLog(Path(tmp.name), ext, limits, scene="车位到达留图")
        self.folder = record.folder
        self.api = Mock()
        nav = self.nav = Navigator(ext, limits, None, Inline(), record)
        self.addCleanup(nav.close)
        # 接续已复核车位的最后一步，模拟主车停在库心前 4 cm。
        nav.task, nav.course = task, course
        nav.tracker = Tracker(path)
        nav.tracker.index = len(path.points) - 1
        nav.goal_s = nav.tracker.end
        nav.tracker.s = nav.goal_s - 0.04
        nav.parking = ParkingEntry(course)
        nav.parking.frames = config.PARK_CLEAR_FRAMES
        nav.parking.confirmed = True
        nav.phase = "停稳"
        self.center = course.bay.record(course.site)["center_m"]
        self.msg.pose_gnss.pos_x = self.center[0] - 0.04
        self.msg.pose_gnss.pos_y = self.center[1]
        self.msg.main_vehicle.gear = metacar.GearMode.DRIVE
        self.views = [
            metacar.CameraFrame(id=cam.id, frame=np.full((540, 960, 3), 210 + i, np.uint8))
            for i, cam in enumerate(self.msg.sensor.ego_rgb_cams)
        ]

    def tick(self, t, frames):
        self.msg.scene_status.used_time = t
        self.nav.respond(self.api, self.msg, frames)
        self.assertNotEqual(self.nav.phase, "保护停车", self.nav.reason)

    def events(self, name):
        rows = (self.folder / "events.jsonl").read_text(encoding="utf-8").splitlines()
        return [event for event in map(json.loads, rows) if event["event"] == name]

    def test_cached_side_view_saved_only_after_gear_feedback(self):
        self.tick(1.0, self.views)
        self.tick(1.2, self.views)
        self.assertTrue(self.nav.park.requested)
        self.assertFalse(self.events("车位到达画面"))
        self.assertFalse(list(self.folder.glob("arrival_*.png")))
        self.views[1].frame[:] = 0  # 平台复用旧缓冲区，回显帧只有前视。
        self.msg.main_vehicle.gear = metacar.GearMode.PARKING
        self.tick(1.3, self.views[:1])
        self.tick(1.4, self.views)
        self.assertTrue(self.nav.parked and self.nav.saved_arrival)
        event, = self.events("车位到达画面")
        self.assertEqual(event["time_s"], self.events("确认P挡")[0]["time_s"])
        self.assertEqual(event["slot"]["center_m"], list(self.center))
        self.assertAlmostEqual(event["pose_check"]["along_m"], -0.04)
        self.assertTrue(event["pose_check"]["inside"])
        self.assertFalse(self.events("入口到达画面"))
        records = {item["id"]: item for item in event["images"]}
        self.assertEqual(set(records), {str(cam["id"]) for cam in event["cameras"]})
        side = records[str(self.views[1].id)]
        self.assertEqual(side["time_s"], 1.2)
        self.assertAlmostEqual(side["pose"]["pos_x"], self.center[0] - 0.04)
        image = cv2.imdecode(np.fromfile(self.folder / side["file"], np.uint8), 1)
        self.assertTrue(np.all(image == 211))
        self.assertEqual(len(list(self.folder.glob("arrival_*.png"))), len(self.views))

    def test_late_camera_fills_only_missing_view(self):
        for t in (1.0, 1.2):
            self.tick(t, self.views[:1])
        self.msg.main_vehicle.gear = metacar.GearMode.PARKING
        self.tick(1.3, self.views[:1])
        self.assertFalse(self.nav.saved_arrival)
        self.tick(1.5, self.views)
        self.assertTrue(self.nav.saved_arrival)
        records = [item for e in self.events("车位到达画面") for item in e["images"]]
        self.assertEqual([item["id"] for item in records], [str(v.id) for v in self.views])
        self.assertEqual([item["time_s"] for item in records], [1.3, 1.5])
        self.assertFalse(self.events("车位到达画面缺失"))
