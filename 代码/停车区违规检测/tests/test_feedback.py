"""现场目标只影响其后可通行的路径和采样密度，不能沿用上一轮结果。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

import config
from capture import Recording
from navigation import settings as cfg
from perimeter_fixture import begin_perimeter
from test_survey_drive import synthetic_scene


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.static, self.msg, self.images = synthetic_scene()
        self.drive, patrol = begin_perimeter(self.static, self.msg, self.images)
        self.f = patrol.feedback

    def test_no_target_and_no_repeated_shift(self):
        f = self.f
        east = np.flatnonzero(np.isclose(f.base[:, 0], f.base[:, 0].max()))
        middle = east[len(east)//2]
        before = f.arc[east[0]] - 2.
        goal = tuple(f.base[middle, :2] - [11., 0.])
        f.speed(before-1., 100.)
        np.testing.assert_array_equal(f.points, f.base)
        self.assertFalse(f.focus.any())
        f.sightings = (before, (goal,))
        f.speed(before, 100.)
        planned = f.points.copy()
        self.assertLess(planned[middle, 0], f.base[middle, 0]-.5)
        self.assertEqual(len(f.changes), 1)
        for step in (1., 4., 6.):
            f.sightings = (before+step, ((goal[0]-.5, goal[1]),))
            f.speed(before+step, 90.)
        np.testing.assert_array_equal(f.points, planned)
        self.assertEqual(len(f.changes), 1)
        # 场景重启不能保留已变形路线、车辆坐标或上一轮拍摄窗口。
        other, _ = begin_perimeter(self.static, self.msg, self.images)
        self.assertFalse(other.feedback.changes)
        self.assertFalse(other.feedback.focus.any())
        np.testing.assert_array_equal(other.points, f.base)

    def test_far_window_dense_and_time_budget(self):
        f = self.f
        f.sightings = (35., ((33., 20.),))
        f.speed(35., 95.)
        focus = np.flatnonzero(f.focus & (f.arc > 35.))
        self.assertTrue(len(focus))
        s = f.arc[focus[len(focus)//2]]
        self.assertAlmostEqual(f.speed(s, 100.), cfg.READ_MPS)
        self.assertTrue(f.dense)
        self.assertGreater(f.speed(s, 20.), cfg.READ_MPS)
        self.assertLessEqual(f.speed(s, 20.), cfg.BEND_MPS)
        self.assertTrue(f.dense)

    def test_long_route_is_selected_by_time_not_scene_name(self):
        zone = self.static.vla_extension.regions[1]
        zone.pos_y, zone.length, zone.width = 26.1, 40., 40.
        long, _ = begin_perimeter(self.static, self.msg, self.images)
        self.assertTrue(long.feedback.long_route)
        self.assertAlmostEqual(long.settings()["read_mps"], cfg.READ_MPS + cfg.LONG_ROUTE_GAIN_MPS)
        self.assertEqual(long.settings()["retake_budget_s"], cfg.LONG_ROUTE_RETAKE_BUDGET_S)
        self.msg.scene_status.time_limit = 160
        relaxed, _ = begin_perimeter(self.static, self.msg, self.images)
        self.assertFalse(relaxed.feedback.long_route)
        self.assertFalse(self.f.long_route)
        self.assertEqual(self.drive.settings()["read_mps"], cfg.READ_MPS)
        self.assertEqual(relaxed.settings()["retake_mps"], cfg.RETAKE_MPS)

    def test_retake_both_views_without_changing_route(self):
        f = self.f
        target = (33., 20.)
        f.sightings = (42., (target,))
        f.speed(42., 100.)
        route = f.points.copy()
        phases = set()
        previous = None
        for s in np.arange(56., 86., .1):
            f.set_pending((target,))
            speed = f.speed(float(s), 90.)
            if previous is not None:
                self.assertLess(abs(speed-previous), .25)
            previous = speed
            if speed == cfg.RETAKE_MPS:
                self.assertTrue(f.dense)
                phases.add(f.phase)
        self.assertEqual(phases, {"前视补拍", "后视补拍"})
        events = f.outcome()["retakes"]
        self.assertEqual([e["camera"] for e in events], ["front", "rear"])
        for event in events:
            self.assertEqual(event["target"], target)
            self.assertLess(event["at_m"], event["from_m"])
        np.testing.assert_array_equal(f.points, route)

    def test_pending_snapshot_locked_then_cleared(self):
        f = self.f
        targets = [[33., 20.]]
        f.set_pending(targets)
        targets[0][1] = 0.
        for s in np.arange(56., 68., .1):
            f.speed(float(s), 90.)
            if f.retakes:
                break
        self.assertEqual(len(f.retakes), 1)
        event = f.retakes[0].copy()
        self.assertEqual(event["target"], (33., 20.))
        f.set_pending(((33., 20.3),))
        self.assertAlmostEqual(f.speed(event["from_m"], 90.), cfg.RETAKE_MPS)
        f.set_pending(())
        self.assertAlmostEqual(f.speed(event["to_m"]-.1, 90.), cfg.RETAKE_MPS)
        self.assertGreater(f.speed(event["to_m"]+.5, 90.), cfg.RETAKE_MPS)
        for s in np.arange(70., 86., .1):
            self.assertGreater(f.speed(float(s), 90.), cfg.RETAKE_MPS)
        self.assertEqual(f.retakes, [event])
        other, _ = begin_perimeter(self.static, self.msg, self.images)
        self.assertFalse(other.feedback.pending)
        self.assertFalse(other.feedback.outcome()["retakes"])

    def test_retake_never_uses_reserved_time(self):
        f = self.f
        f.set_pending(((33., 20.),))
        for s in np.arange(56., 68., .1):
            self.assertGreater(f.speed(float(s), 20.), cfg.RETAKE_MPS)
        self.assertFalse(f.retakes)
        for s in np.arange(70., 80., .1):
            f.speed(float(s), 90.)
            if f.retakes:
                break
        self.assertEqual(len(f.retakes), 1)
        self.assertGreater(f.speed(f.retakes[0]["from_m"], 1.), cfg.RETAKE_MPS)
        self.assertNotIn("补拍", f.phase)

    def test_short_budget_covers_different_cars_and_far_view(self):
        f = self.f
        f.sightings = (40., ((33., 20.),))
        f.speed(40., 100.)
        with patch.object(cfg, "RETAKE_BUDGET_S", 5.):
            for s in np.arange(55., 90., .1):
                f.set_pending(((33., 20.) if not f.retakes else (31.1, 21.2),))
                f.speed(float(s), 90.)
        self.assertEqual(len(f.retakes), 1)
        # 横距 16 m 的远车也有机会在直线上补拍。
        _, patrol = begin_perimeter(self.static, self.msg, self.images)
        f = patrol.feedback
        far = (float(f.points[:, 0].max())-16., 20.)
        f.set_pending((far,))
        with patch.object(cfg, "RETAKE_BUDGET_S", 5.):
            for s in np.arange(50., 90., .1):
                f.speed(float(s), 90.)
        self.assertTrue(f.retakes)
        self.assertEqual(f.retakes[0]["target"], far)

    def test_per_round_budget_and_invalid_centers(self):
        f = self.f
        f.set_pending(((float("nan"), 1.), (0., float("inf"))))
        self.assertFalse(f.pending)
        f.set_pending(((33., 20.),))
        with patch.object(cfg, "RETAKE_BUDGET_S", 2.):
            for s in np.arange(56., 86., .1):
                f.speed(float(s), 100.)
        self.assertEqual(len(f.retakes), 1)

    def test_late_result_does_not_force_instant_braking(self):
        f = self.f
        f.sightings = (42., ((33., 20.),))
        f.speed(42., 100.)
        before = f.speed(65., 80.)
        f.set_pending(((33., 20.),))
        self.assertAlmostEqual(f.speed(65., 80.), before, places=3)
        self.assertLess(f.speed(65.2, 79.9), before)
        self.assertEqual(len(f.retakes), 1)

    def test_entering_window_can_sample_before_next_regular_picture(self):
        with TemporaryDirectory() as root:
            pool = Mock()
            pool.submit.return_value.done.return_value = True
            d = self.drive
            rec = Recording(Path(root), self.static, self.msg.scene_status, 120., .5, pool, survey=d)
            cmd = d.update(self.msg, self.images)
            rec.push(self.msg, self.images, cmd)
            self.assertEqual(rec.count, 1)
            d.station = .1
            self.msg.scene_status.used_time = .06
            rec.push(self.msg, self.images, cmd)
            self.assertEqual(rec.count, 1)
            d.sample_spacing = cfg.FOCUS_SPACING_M
            rec.push(self.msg, self.images, cmd)
            self.assertEqual(rec.count, 2)
            self.assertLess(rec.next_station, config.SURVEY_SPACING_M)
            self.assertGreater(rec.next_station, d.station)

