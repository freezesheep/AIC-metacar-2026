"""模拟正式模式和巡检模式的开场规划失败，验证先制动、只保存首帧。"""
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from controller import run_task
from patrol import Patrol, decode
from replay import latest_recording, read_json, read_samples, require_project
from survey import run_survey
from test_capture import FakeApi
from test_survey_drive import synthetic_scene


class StartFailureTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        static, self.msg, self.images = synthetic_scene()
        self.api = FakeApi([(self.msg, self.images)] * 2)
        self.api.static = static
        self.error = ValueError("没有满足净空要求的巡检路线")

    def test_hold_before_record_and_rebuild_without_submission(self):
        with patch("patrol.plan_inspection", side_effect=self.error), patch("capture.datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 18, 21, 25)
            for formal in (True, False):
                self.api.commands.clear()
                before = set(self.root.rglob("static.json"))

                def hold(command):
                    self.assertEqual(set(self.root.rglob("static.json")), before)
                    self.assertGreater(command.brake, 0)
                    FakeApi.set_vehicle_control(self.api, command)

                with patch.object(self.api, "set_vehicle_control", side_effect=hold), \
                        self.assertRaises(ValueError) as caught:
                    if formal:
                        run_task(self.api, self.root, None)
                    else:
                        run_survey(self.api, self.root, loop=True)
                self.assertIs(caught.exception, self.error)
                self.assertEqual(len(self.api.commands), 1)
        with self.assertRaises(ValueError):
            latest_recording(self.root)
        folders = list((self.root / "start_failures").iterdir())
        self.assertEqual(len(folders), 2)
        for folder in folders:
            self.assertEqual(read_json(folder / "recording.json")["reason"], str(self.error))
            self.assertFalse((folder / "submission.json").exists())
            self.assertTrue((folder / "index.html").exists())
            sample, = read_samples(folder)
            self.assertNotIn("obstacles", sample)
            self.assertEqual(sample["command"]["throttle"], 0)
            self.assertGreater(sample["command"]["brake"], 0)
            images = {v["id"]: decode(folder, v["file"]) for v in sample["images"]}
            for camera in self.images:
                np.testing.assert_array_equal(images[camera.id], camera.frame)
            patrol = Patrol(require_project(folder)["vla_extension"], sample, images)
            self.assertGreater(patrol.length, 0)

    def test_diagnostic_write_error_preserves_planning_error(self):
        with patch("patrol.begin_loop", side_effect=self.error), \
                patch("survey.Recording", side_effect=OSError("模拟写入失败")), \
                self.assertLogs("survey", level="ERROR"), self.assertRaises(ValueError) as caught:
            run_survey(self.api, self.root, loop=True)
        self.assertIs(caught.exception, self.error)
        self.assertEqual(len(self.api.commands), 1)
        self.assertGreater(self.api.commands[0].brake, 0)
