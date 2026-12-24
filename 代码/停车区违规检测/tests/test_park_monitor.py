"""驻车后取证只写独立目录，不改变本轮控制、上报和原始采集。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2
import numpy as np
from metacar import GearMode

from control.loop_drive import LoopDrive
from navigation.connector import sample_segments
from replay import read_json
from survey import _ParkMonitor, run_survey
from test_survey_drive import synthetic_scene


class ParkMonitorTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.static, self.msg, self.images = synthetic_scene()
        path = sample_segments((-.15, 0., 0.), [(12., 0.)])[:, :3]
        self.drive = LoopDrive(self.msg, path)
        self.drive.halt("前方近处路面异常")

    def play(self, times, *, loop=True, parked=True, mission=None, change=False):
        api = Mock()
        api.get_scene_static_data.return_value = self.static

        def stream():
            for i, t in enumerate(times):
                self.msg.scene_status.used_time = t
                if change and i == 1:
                    self.msg.scene_status.sub_scene_name = "其他场景"
                self.msg.main_vehicle.gear = GearMode.PARKING if parked else GearMode.DRIVE
                self.msg.pose_gnss.pos_x = -.15 + .3*i
                self.msg.pose_gnss.pos_y = .4*i
                yield self.msg, self.images

        api.main_loop.return_value = stream()
        with patch("patrol.begin_loop", return_value=(self.drive, None)), \
                patch("survey.SurveyDrive", return_value=self.drive):
            folder = run_survey(api, self.root, loop=loop, mission=mission)
        self.assertEqual(api.set_vehicle_control.call_count, len(times))
        self.assertFalse(any(c.args[0].throttle for c in api.set_vehicle_control.call_args_list))
        return folder

    def test_after_park_does_not_extend_replay_or_resend(self):
        mission = Mock()

        def send(api, msg, cmd, rec):
            if mission.send_if_ready.call_count != 1:
                return False
            api.set_vehicle_control(cmd, vla_extension={})
            return True
        mission.send_if_ready.side_effect = send
        folder = self.play([0., .1, .4, .8, .1, 1.6], mission=mission)
        self.assertEqual(read_json(folder/"summary.json")["samples"], 1)
        self.assertEqual(read_json(folder/"recording.json")["received"], 1)
        self.assertEqual(mission.observe.call_count, 1)
        self.assertEqual(mission.finish.call_count, 1)
        mission.cancel.assert_called()
        post = folder/"after_park"
        records = [json.loads(line) for line in (post/"track.jsonl").read_text("utf8").splitlines()]
        self.assertEqual([r["t_s"] for r in records], [0., .4, .8])
        self.assertAlmostEqual(records[-1]["displacement_m"], 1.5)
        self.assertEqual(records[-1]["gear_echo"], "PARKING")
        self.assertEqual(set(records[-1]["images"]), {"front", "right", "left", "rear"})
        for name in records[-1]["images"].values():
            image = cv2.imdecode(np.fromfile(post/name, np.uint8), 1)
            self.assertEqual(image.shape, (480, 640, 3))

    def test_only_confirmed_loop_and_same_scene(self):
        self.assertFalse((self.play([0.], loop=False)/"after_park").exists())
        self.drive.parked = False
        self.assertFalse((self.play([0.], parked=False)/"after_park").exists())
        folder = self.play([0., .4, .8], change=True)
        self.assertEqual(len((folder/"after_park/track.jsonl").read_text("utf8").splitlines()), 1)

    def test_slow_writer_bounded_and_stop_latched(self):
        monitor = _ParkMonitor(self.root, self.drive.cams)
        gate = Event()
        with patch.object(monitor, "_save", side_effect=lambda *_: gate.wait(5)):
            try:
                for i in range(20):
                    self.msg.scene_status.used_time = .5*i
                    monitor.push(self.msg, self.images)
                self.assertEqual(monitor.count, 3)
                (self.root/"STOP").touch()
                self.msg.scene_status.used_time = 10.
                monitor.push(self.msg, self.images)
                self.assertTrue(monitor.stopped)
            finally:
                gate.set()
                monitor.close()

    def test_diagnostic_failure_never_stops_controls_or_submission(self):
        mission = Mock()
        mission.send_if_ready.return_value = False
        encode = cv2.imencode

        def fail_jpeg(ext, *args):
            if ext == ".jpg":
                raise OSError("模拟诊断写入故障")
            return encode(ext, *args)

        with patch("survey.cv2.imencode", side_effect=fail_jpeg), self.assertLogs("survey", "WARNING"):
            folder = self.play([0., .4, .8], mission=mission)
        self.assertEqual(mission.send_if_ready.call_count, 2)
        self.assertEqual(read_json(folder/"recording.json")["received"], 1)
