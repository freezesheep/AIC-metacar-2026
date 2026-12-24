"""沿途读号的排队、定位与异常回退。"""
from concurrent.futures import Future
from unittest import TestCase
from unittest.mock import Mock, patch

from controller import NumberCheck
from patrol import begin_loop
from test_survey_drive import synthetic_scene


class NumberCheckTest(TestCase):
    def setUp(self):
        _, patrol = begin_loop(*synthetic_scene())
        self.feedback = patrol.feedback
        self.pool = Mock()
        self.pool.submit.return_value = Future()
        self.check = NumberCheck(self.feedback, None, None, self.pool)
        self.normal, self.pending = [(s.centroid.x, s.centroid.y)
                                     for r, s in sorted(self.feedback.positions.zones,
                                                        key=lambda item: item[0]["type"])]
        self.feedback.sightings = (30., (self.normal, self.pending))
        self.hits = [dict(box=[100, 100, 38, 9])]

    def test_async_snapshot_and_no_backlog(self):
        self.check.update(self.hits)
        self.assertEqual(self.feedback.pending, (self.pending,))
        self.hits.append(dict(box=[50, 50, 45, 11]))
        self.feedback.sightings = (34., (self.pending,))
        self.check.update(self.hits)
        self.assertEqual(self.pool.submit.call_count, 1)
        self.assertEqual(len(self.pool.submit.call_args.args[-1]), 1)
        self.check.job.set_result([self.pending])
        self.pool.submit.return_value = Future()
        self.check.update(self.hits)
        self.assertFalse(self.feedback.pending)
        self.assertEqual(self.pool.submit.call_count, 2)
        self.check.job.set_result([])
        self.check.update(self.hits)
        self.assertEqual(self.feedback.pending, (self.pending,))

    def test_failure_keeps_target_and_never_supplies_answer(self):
        self.check.update(self.hits)
        self.check.job.set_exception(ValueError("OCR failed"))
        with self.assertLogs("parking.run", level="ERROR"):
            self.check.update(self.hits)
        self.assertEqual(self.feedback.pending, (self.pending,))
        self.assertTrue(self.check.disabled)

    def test_far_hints_do_not_consume_retake_budget(self):
        self.feedback.positions.reviewable = set()
        self.check.update(self.hits)
        self.assertFalse(self.feedback.pending)
        self.pool.submit.assert_not_called()
        self.feedback.sightings = (35., (self.normal, self.pending))
        self.feedback.positions.reviewable.add(self.pending)
        self.check.update(self.hits)
        self.assertEqual(self.feedback.pending, (self.pending,))

    def test_only_current_scene_and_confirmed_coordinates_suppress_retake(self):
        with patch("controller.recognize_all") as recognize:
            def confirm(folder, hits, cars, reader, quick):
                self.assertTrue(quick)
                cars[0]["report_id"] = "L-54"
                cars[1]["report_id"] = None
            recognize.side_effect = confirm
            self.assertEqual(self.check._read((self.normal, self.pending), self.hits), (self.normal,))
        self.check.checked = (self.normal,)
        self.check.update([])
        self.assertEqual(self.feedback.pending, (self.pending,))
        self.feedback.sightings = (40., ())
        self.check.update([])
        self.assertFalse(self.feedback.pending)
        other = NumberCheck(self.feedback, None, None, self.pool)
        self.assertFalse(other.checked)
        self.assertIsNone(other.job)
