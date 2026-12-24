"""移动目标只影响当下的安全检查，不能进入静态停车地图。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from shapely import Point

from navigation.coverage import plan_inspection
from patrol import begin_loop
from perimeter_fixture import begin_perimeter
from platform_api import observation
from test_survey_drive import synthetic_scene


class MovingSafetyTest(TestCase):
    def setUp(self):
        self.static, self.msg, self.images = synthetic_scene()
        self.drive, self.patrol = begin_loop(self.static, self.msg, self.images)
        self.f = self.patrol.feedback

    def test_initial_visual_obstacle_is_not_a_permanent_structure(self):
        hit = dict(center=[-7., 14.], coarse=False)
        with patch("patrol.locate", return_value=[hit]), \
                patch("patrol.plan_inspection", wraps=plan_inspection) as plan:
            _, patrol = begin_loop(self.static, self.msg, self.images)
        self.assertEqual(len(plan.call_args.args[2]), 1)
        self.assertEqual(plan.call_args.kwargs["targets"], [tuple(hit["center"])])
        self.assertFalse(patrol.feedback.forbidden.covers(Point(hit["center"])))

    def test_occupied_shift_is_skipped_without_changing_fixed_map(self):
        _, patrol = begin_perimeter(self.static, self.msg, self.images)
        f = patrol.feedback
        east = np.flatnonzero(np.isclose(f.base[:, 0], f.base[:, 0].max()))
        middle = east[len(east)//2]
        station = float(f.arc[east[0]]-2.)
        car = tuple(f.base[middle, :2] - [11., 0.])
        moving = tuple(f.base[middle, :2])
        f.sightings = (station, (car,))
        f.speed(station, 100., obstacle=moving)
        np.testing.assert_array_equal(f.points, f.base)
        self.assertFalse(f.forbidden.covers(Point(moving)))
        self.assertFalse(f.retakes)
        f.sightings = (station+1., (car,))
        f.speed(station+1., 99.)
        self.assertLess(f.points[middle, 0], f.base[middle, 0]-.5)
        self.assertEqual(f.changes[0]["targets"], (car,))

    def test_only_forward_braking_corridor_requires_yield(self):
        for x, y, speed, danger in [(6.5, 0., 2., True), (6.5, 0., 0., False),
                                    (15., 0., 2., False), (-4., 0., 2., False),
                                    (4., 5., 2., False)]:
            with self.subTest(x=x, y=y, speed=speed):
                self.msg.main_vehicle.speed = 0.
                drive, patrol = begin_perimeter(self.static, self.msg, self.images)
                self.msg.main_vehicle.speed = speed
                pos = (self.msg.pose_gnss.pos_x+x, self.msg.pose_gnss.pos_y+y)
                with patch.object(patrol.feedback.positions.motion, "obstacle", return_value=pos) as read:
                    cmd = drive.update(self.msg, self.images)
                read.assert_called_once_with(self.msg.scene_status.used_time)
                self.assertIsNone(drive.reason)
                self.assertEqual(patrol.feedback.traffic.holding, danger)
                if danger:
                    self.assertEqual(drive.stage, "停车让行")
                    self.assertEqual(cmd.throttle, 0.)
                    self.assertGreater(cmd.brake, 0.)
                self.msg.main_vehicle.speed = 0.

    def test_route_log_separates_unverified_hints(self):
        fixed, distant = (9., 8.), (37., 29.)
        self.f.sightings = (15., (fixed, distant))
        self.f.positions.reviewable = {fixed}
        report = self.f.outcome()
        self.assertEqual(report["last_targets"], [fixed])
        self.assertEqual(report["distant_hints"], [distant])

    def test_no_stale_coordinate_or_bypass_of_camera_protection(self):
        motion = self.f.positions.motion
        for i in range(6):
            motion.observe(dict(time_s=i*.25, center=[9.-i, 0.], camera="0", coarse=False,
                                origin=[1.67, 0., 1.91], ray=[1., 0.]))
        self.assertIsNotNone(motion.obstacle(1.25))
        self.msg.scene_status.used_time = 2.25
        self.drive.update(self.msg, self.images)
        self.assertIsNone(self.drive.reason)
        self.images[0].frame[278:380, 260:380] = 0
        self.msg.scene_status.used_time += .1
        self.drive.update(self.msg, self.images)
        self.assertIn("路面", self.drive.reason)

    def test_live_and_offline_maps_share_only_fixed_targets(self):
        sample = dict(observation(self.msg), survey={"progress_m": 0.}, images=[])
        views = [dict(time_s=i//2, camera=str(i%2)) for i in range(16)]
        fixed = dict(center=[23., 15.], zone="禁停区", region_id="r", sightings=8, views=views)
        with TemporaryDirectory() as tmp, patch.object(self.f.positions, "vehicles", return_value=[fixed]), \
                patch.object(self.patrol.tracker, "markers", side_effect=AssertionError("原始目标不能直接写入地图")), \
                patch.object(self.patrol.tracker, "observe") as record, patch("patrol.read_numbers"):
            folder = Path(tmp)
            self.patrol.observe(folder, sample, {}, live=True)
            self.assertIn("T01", (folder/"map.svg").read_text(encoding="utf8"))
            self.patrol.observe(folder, sample, {})
            for call in record.call_args_list:
                self.assertIs(call.kwargs["positions"], self.f.positions)
            marker, = self.patrol.finish(folder, {}, [sample])["markers"]
            self.assertFalse(marker["coarse"])
            self.assertEqual(marker["center"], fixed["center"])
            self.assertEqual(len({v["time_s"] for v in marker["views"]}), 6)
