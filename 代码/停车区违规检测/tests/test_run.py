"""真实 SDK 输出类型，所有通信都由本地替身接收。"""
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from metacar import GearMode, VehicleControl

from controller import Inspection, TIMEOUT_STOP, run_task
from detection.result import make_payload
from replay import read_json
from test_capture import message
from test_survey_drive import synthetic_scene


def ready(value):
    job = Future()
    job.set_result(value)
    return job


class SubmitTest(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder = Path(root.name)
        self.msg = message(106, name="停车区违规检测任务")
        self.msg.scene_status.time_limit = 120
        self.api = Mock()
        self.cmd = VehicleControl(gear=GearMode.PARKING)
        self.car = dict(mark="T01", center=[2, 1], status="violation", report_id="B-06",
                        reasons=["占用禁停区"], id_reason="完整编号一致")
        self.result = dict(answer=["B-06"], end_s=105, distinct_frames=60, markers=[self.car],
                           stats=dict(bad_images=0, cameras={str(i): 20 for i in range(4)}))
        self.mission = Inspection(None, None)
        self.mission.folder = self.folder
        self.mission.final = ready(self.result)
        self.rec = SimpleNamespace(name="停车区违规检测任务", skipped=0, failed=False, survey=Mock())
        self.outcome = dict(completed=True, parked=True, reason="目标制动")
        self.rec.survey.result.return_value = self.outcome

    def send(self):
        return self.mission.send_if_ready(self.api, self.msg, self.cmd, self.rec)

    def test_wait_then_once(self):
        self.msg.main_vehicle.gear = GearMode.DRIVE
        self.assertFalse(self.send())
        self.msg.main_vehicle.gear = GearMode.PARKING
        self.assertTrue(self.send())
        self.assertFalse(self.send())
        self.api.set_vehicle_control.assert_called_once_with(self.cmd, vla_extension=make_payload(["B-06"]))
        journal = read_json(self.folder/"submission.json")
        self.assertEqual(journal["payload"], {"ParkingResult":{"violatingStickerIds":["B-06"]}})
        self.assertEqual(journal["state"], "sent")
        self.assertEqual(make_payload(["B-06","B-06"]), make_payload(["B-06"]))

    def test_exclusion_on_completed_final_snapshot(self):
        self.result["markers"].append(dict(self.car, mark="T02", report_id=None))
        self.result.update(answer=["B-02", "B-06"], exclusion=dict(
            direct_ids=["B-06"], inferred_ids=["B-02"], unresolved_marks=["T02"]))
        self.assertTrue(self.send())
        self.assertFalse(self.send())
        journal = read_json(self.folder/"submission.json")
        self.assertEqual(journal["ids"], ["B-02", "B-06"])
        self.assertEqual(journal["exclusion"], self.result["exclusion"])

    def test_early_stop_keeps_full_violation_count(self):
        self.result["markers"].append(dict(self.car, mark="T02", report_id=None))
        self.result.update(answer=["B-02", "B-06"], exclusion=dict(
            direct_ids=["B-06"], inferred_ids=["B-02"]))
        self.outcome.update(completed=False, reason=TIMEOUT_STOP)
        self.assertTrue(self.send())
        journal = read_json(self.folder/"submission.json")
        self.assertEqual(journal["ids"], ["B-02", "B-06"])
        self.assertEqual(journal["violation_count"], 2)
        self.assertEqual(journal["exclusion"], self.result["exclusion"])

    def test_preview_keeps_inferred_positive_ids(self):
        self.car["report_id"] = None
        self.result.update(answer=["B-02"], exclusion=dict(direct_ids=[], inferred_ids=["B-02"]))
        self.mission.preview, self.mission.final = self.mission.final, Future()
        self.msg.scene_status.used_time = 119
        self.assertTrue(self.send())
        self.assertEqual(read_json(self.folder/"submission.json")["ids"], ["B-02"])

    def test_uncertain_id_still_sent_once_and_logged_as_guess(self):
        from detection.result import complete_ids
        self.car["report_id"] = None
        self.result["markers"].append(dict(self.car, mark="T02", center=[7., 2.]))
        ids, _, fallback = complete_ids(self.result["markers"], self.result["stats"])
        self.result.update(answer=ids, fallback=fallback)
        self.assertTrue(self.send())
        self.assertFalse(self.send())
        self.assertEqual(self.api.set_vehicle_control.call_count, 1)
        j = read_json(self.folder/"submission.json")
        self.assertEqual(j["violation_count"], 2)
        self.assertEqual(j["ids"], j["fallback"]["guessed_ids"])
        self.assertEqual(len(set(j["payload"]["ParkingResult"]["violatingStickerIds"])), 2)

    def test_invalid_ids_are_removed_from_payload_and_journal(self):
        self.result["answer"] = ["B-08", "B-06", "B-00", "B-06", "A-03"]
        self.assertTrue(self.send())
        self.api.set_vehicle_control.assert_called_once_with(self.cmd, vla_extension=make_payload(["B-06"]))
        self.assertEqual(read_json(self.folder/"submission.json")["ids"], ["B-06"])

    def test_invalid_only_never_sends_empty(self):
        self.result["answer"] = ["B-07", "B-00", "8-01"]
        self.assertFalse(self.send())
        self.api.set_vehicle_control.assert_not_called()
        self.assertEqual(read_json(self.folder/"submission.json")["state"], "not_sent")

    def test_empty_after_complete_normal_inspection(self):
        self.result["answer"] = []
        self.car.update(status="normal", reasons=[])
        self.assertTrue(self.send())
        self.api.set_vehicle_control.assert_called_once_with(self.cmd, vla_extension=make_payload([]))

    def test_incomplete_or_failed_does_not_mean_no_violations(self):
        for case in ("empty", "unknown", "camera", "skipped", "uncertain"):
            with self.subTest(case=case):
                self.mission.blocked = None
                self.result["answer"] = None if case=="unknown" else []
                self.result["markers"] = [] if case=="empty" else [self.car]
                self.car["status"] = "uncertain" if case=="uncertain" else "normal"
                self.rec.skipped = int(case=="skipped")
                self.result["stats"]["bad_images"] = int(case=="camera")
                self.assertFalse(self.send())
        self.api.set_vehicle_control.assert_not_called()

    def test_timeout_uses_fresh_positive_snapshot_only(self):
        self.outcome.update(completed=False, reason=TIMEOUT_STOP)
        self.mission.preview = ready(self.result)
        self.mission.final = Future()
        self.msg.scene_status.used_time = 116
        self.assertFalse(self.send())
        self.msg.scene_status.used_time = 119
        self.result["answer"] = []
        self.assertFalse(self.send())
        self.result["answer"] = ["B-06"]
        self.assertTrue(self.send())
        self.assertEqual(read_json(self.folder/"submission.json")["source"], "preview")

    def test_halt_and_deadline(self):
        for case in ("scene", "expired", "protection", "vision", "stop"):
            with self.subTest(case=case):
                self.mission.blocked = None
                self.outcome.update(completed=case!="protection", reason="横偏超限")
                self.msg.scene_status.sub_scene_name = "其他" if case=="scene" else self.rec.name
                self.msg.scene_status.used_time = 120 if case=="expired" else 107
                self.mission.final = ready(self.result)
                if case=="vision":
                    self.mission.final = Future()
                    self.mission.final.set_exception(RuntimeError("OCR failed"))
                if case=="stop":
                    (self.folder/"STOP").touch()
                self.assertFalse(self.send())
                self.assertIsNotNone(self.mission.blocked)
        self.api.set_vehicle_control.assert_not_called()

    def test_connection_failure_cannot_resend(self):
        self.api.set_vehicle_control.side_effect = ConnectionResetError
        with self.assertRaises(ConnectionResetError):
            self.send()
        self.assertFalse(self.send())
        self.assertEqual(self.api.set_vehicle_control.call_count, 1)
        self.assertEqual(read_json(self.folder/"submission.json")["state"], "delivery_unknown")

    def test_restart_discards_old_round(self):
        static, msg, images = synthetic_scene()
        api = Mock()
        api.get_scene_static_data.return_value = static
        def stream():
            for t in (0., .1, .2, 0., .1, .2, .3):
                msg.scene_status.used_time = t
                yield msg, images
        api.main_loop.return_value = stream()
        with patch("metacar.SceneAPI", side_effect=AssertionError("离线测试不能联网")):
            folder = run_task(api, self.folder, None)
        self.assertEqual(api.set_vehicle_control.call_count, 7)
        self.assertTrue(all(not c.kwargs and not c.args[0].throttle for c in api.set_vehicle_control.call_args_list))
        self.assertEqual(read_json(folder/"submission.json")["state"], "not_sent")

