"""检查自动选路、区域穿行、已知占用与开放路线复查。"""
import math
import unittest
from unittest.mock import patch

import numpy as np
import shapely

import config
from navigation import settings as cfg
from navigation.coverage import plan_inspection
from navigation.site import Size, path_gap, region_shape
from patrol import begin_loop
from perception.hazards import Hazard
from platform_api import observation
from test_surface import crosshatch
from test_survey_drive import synthetic_scene


class CoverageTest(unittest.TestCase):
    def setUp(self):
        self.static, self.msg, self.frames = synthetic_scene()
        self.regions = self.static.vla_extension.model_dump(mode="json")["regions"]
        self.sample = observation(self.msg)
        self.size = Size.of(self.sample["main_vehicle"])

    def check_path(self, route):
        path = np.asarray(route)
        ds = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
        self.assertTrue(np.all((ds > 0.) & (ds <= cfg.PATH_STEP_M+1e-6)))
        self.assertLess(np.max(abs(np.diff(path[:, 2])) / ds), 1.001/cfg.TURN_RADIUS_M)
        yellow = region_shape(self.regions[1])
        self.assertTrue(shapely.contains_xy(yellow, *path[:, :2].T).any())
        self.assertEqual(path_gap(path[-1:], self.size, yellow, planning=True), 1)

    def test_open_route_and_metadata(self):
        drive, patrol = begin_loop(self.static, self.msg, self.frames)
        info = patrol.feedback.outcome()["selection"]
        self.assertEqual(info["kind"], "sweep")
        self.assertEqual(info["near_fraction"], [1., 1.])
        self.assertLess(info["length_m"], info["perimeter_m"])
        self.assertTrue(drive.forbidden.is_empty and patrol.feedback.forbidden.is_empty)
        self.assertIsNone(patrol.feedback.loop)
        self.check_path(drive.points)

    def test_rotated_and_translated(self):
        angle = math.radians(37.)
        for r in [*self.regions, self.sample["pose_gnss"]]:
            x, y = r["pos_x"], r["pos_y"]
            r.update(pos_x=48.+x*math.cos(angle)-y*math.sin(angle),
                     pos_y=-10.+x*math.sin(angle)+y*math.cos(angle), ori_z=-37.)
        path, info = plan_inspection(self.regions, self.sample)
        self.assertEqual(info["kind"], "sweep")
        self.assertAlmostEqual(path[0][2], angle)
        self.check_path(path)

    def test_wall_blocks_ring_but_not_internal_route(self):
        wall = shapely.box(46., 6., 53., 25.)
        path, info = plan_inspection(self.regions, self.sample, [list(wall.exterior.coords)])
        self.assertIsNone(info["perimeter_m"])
        self.assertEqual(path_gap(path, self.size, wall, planning=True), len(path))
        self.check_path(path)
        with self.assertRaisesRegex(ValueError, "起点车身"):
            plan_inspection(self.regions, self.sample, [list(shapely.box(-1., -1., 1., 1.).exterior.coords)])

    def test_first_frame_can_select_a_clear_aisle_before_detouring(self):
        self.regions[1].update(pos_y=26.1, length=40., width=40.)
        cars = ((9.91, 25.42), (12.2, .16), (24.99, 21.74), (24.99, 31.67),
                (26.77, 10.15), (39.9, -.04))
        obstacles = [shapely.Point(p).buffer(cfg.PARKED_RADIUS_M) for p in cars]
        obstacles.append(shapely.Point(34., -6.).buffer(.35))
        path, info = plan_inspection(self.regions, self.sample,
                                     [list(p.exterior.coords) for p in obstacles], targets=cars)
        self.assertGreater(info["obstructed"], 0)
        self.assertFalse(info["repaired"])
        self.assertLess(info["length_m"], 170.)
        self.assertEqual(info["targets_in_range"], len(cars))
        self.assertLess(info["length_m"], info["perimeter_m"])
        blocked = shapely.union_all(obstacles)
        self.assertEqual(path_gap(path, self.size, blocked, planning=True), len(path))
        self.check_path(path)

    def test_multiple_cones_repair_and_time_independent_camera_coverage(self):
        self.regions[1].update(pos_y=26.1, length=40., width=40.)
        cars = ((12.04, .17), (12.97, 9.06), (15.03, 24.73), (40.01, -.15),
                (40.19, 14.32), (40.53, 32.88))
        cones = ((23., -6.), (21., 16.5), (26., 39.1))
        fixed = [shapely.Point(p).buffer(cfg.PARKED_RADIUS_M) for p in cars]
        fixed.extend(shapely.Point(p).buffer(.35) for p in cones)
        polygons = [list(p.exterior.coords) for p in fixed]
        path, info = plan_inspection(self.regions, self.sample, polygons, targets=cars)
        self.assertTrue(info["repaired"])
        self.assertEqual(info["targets_in_range"], len(cars))
        self.assertEqual(info["near_fraction"], [1., 1.])
        self.assertLess(info["length_m"], 200.)
        self.assertEqual(path_gap(path, self.size, shapely.union_all(fixed), planning=True), len(path))
        self.check_path(path)
        self.sample["scene_status"].update(time_limit=120., used_time=119.)
        self.assertEqual((path, info), plan_inspection(self.regions, self.sample, polygons, targets=cars))

    def test_late_obstacle_can_change_future_aisle_without_replacing_driven_prefix(self):
        cars = ((12.22, .52), (9.17, 11.18))
        with patch("patrol.locate", return_value=[dict(center=p, coarse=False) for p in cars]):
            drive, patrol = begin_loop(self.static, self.msg, self.frames)
        nav = patrol.feedback
        old = drive.points.copy()
        cone = (39., 25.9)
        blocked = shapely.Point(cone).buffer(.4)
        self.assertLess(path_gap(old, drive.size, blocked, planning=True), len(old))
        nav.traffic.items = (Hazard(*cone, .4, 0., 0., "barrier", 1., confirmed=False),)
        nav._plan(2., ())
        self.assertFalse(nav.reroutes)
        nav.traffic.items = (Hazard(*cone, .4, 0., 0., "barrier", 2., confirmed=True),)
        nav._plan(3., cars)
        self.assertEqual(len(nav.reroutes), 1)
        self.assertGreater(nav.reroutes[0]["branch_m"], 3.+cfg.MAX_LOOKAHEAD_M)
        i = np.searchsorted(drive.arc, nav.reroutes[0]["branch_m"]-.1)
        np.testing.assert_allclose(drive.points[:i], old[:i])
        self.assertEqual(path_gap(drive.points, drive.size, blocked, planning=True), len(drive.points))
        self.check_path(drive.points)
        self.assertTrue(np.all(np.diff(drive.arc) > 0.))
        nav._plan(4., cars)
        self.assertEqual(len(nav.reroutes), 1)

    def test_narrow_site_does_not_require_a_turnaround(self):
        self.regions[0].update(pos_x=22., pos_y=-3., width=5.)
        self.regions[1].update(pos_x=22., pos_y=3., width=5.)
        path, info = plan_inspection(self.regions, self.sample)
        self.assertEqual(info["kind"], "sweep")
        self.assertEqual(info["near_fraction"], [1., 1.])
        self.assertLess(info["length_m"], 50.)
        self.assertTrue(np.all(np.diff(np.asarray(path)[:, 0]) > 0.))

    def test_grid_is_neither_a_wall_nor_a_parked_car(self):
        self.msg.pose_gnss.pos_x, self.msg.pose_gnss.pos_y = 22., 21.
        self.frames[0].frame = crosshatch()
        drive, patrol = begin_loop(self.static, self.msg, self.frames)
        self.assertIsNone(patrol.feedback.plan["perimeter_m"])
        drive.update(self.msg, self.frames)
        self.assertIsNone(drive.reason)
        self.assertGreater(drive.ground, config.SURVEY_GROUND_MIN)
        self.assertFalse(patrol.feedback.traffic.holding)
        self.frames[0].frame[270:390, 230:410] = 0
        drive.update(self.msg, self.frames)
        self.assertEqual(drive.reason, "前方近处路面异常")

    def test_known_parked_car_must_be_avoided_but_can_be_photographed(self):
        car = (23., 2.)
        with patch("patrol.locate", return_value=[dict(center=car, coarse=False)]):
            drive, patrol = begin_loop(self.static, self.msg, self.frames)
        f = patrol.feedback
        footprint = shapely.Point(car).buffer(cfg.PARKED_RADIUS_M)
        self.assertEqual(path_gap(drive.points, drive.size, footprint, planning=True), len(drive.points))
        f.traffic.observe(self.msg, {}, None, stationary=(car,))
        self.assertTrue(f.traffic.geometry().covers(footprint))
        self.assertTrue(f._blockers().is_empty)
        f._windows((car,))
        self.assertTrue(f.views)
        moving = Hazard(*car, 2.5, 0., 1., "vehicle", 0., True, True, 5)
        f.traffic.tracker.snapshot = (moving,)
        f.traffic.observe(self.msg, {}, None, stationary=(car,))
        self.assertEqual(f.traffic.items, (moving,))

    def test_open_revisit_and_early_stop_outside_grid(self):
        drive, patrol = begin_loop(self.static, self.msg, self.frames)
        f = patrol.feedback
        f.solved = True
        inside = np.flatnonzero(shapely.contains_xy(f.restricted, *drive.points[:, :2].T))
        f.speed(f.arc[inside[len(inside)//2]]-6., 45.)
        self.assertFalse(f.early_end)
        f.solved = False
        original = drive.points.copy()
        f.set_pending(((26., 17.),))
        f.sightings = (drive.limit-8., f.pending)
        f.speed(drive.limit-8., 10.)
        self.assertIsNone(f.extension)
        f.speed(drive.limit-7., 35.)
        self.assertIsNotNone(f.extension)
        np.testing.assert_allclose(original, drive.points[:len(original)], atol=1e-8)
        self.assertLessEqual(f.extension["extra_m"], cfg.REVISIT_MAX_S*f.read_mps)
        self.check_path(drive.points)
