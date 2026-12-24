"""弯中离线回放与旋转、镜像、封路复核。所有新障碍均为人工注入。"""

import math
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import metacar
import numpy as np
from shapely import Point, box

import config
from control.safety import body
from control.speed import DriveLimits
from controller import navigate
from navigation.entrance import CampusEntrance
from navigation.mission import Course
from navigation.parking import _parking_bend, plan_parking
from navigation.passage import bend_detour
from navigation.planner import Planner, check_body, free_domain, sample_segments
from platform_api import observation
from replay import read_json
from tests.drive_model import CAPTURE, Inline, ModelScene
from tests.example import message
from tests.test_open_parking import campus
from tests.test_planning import synthetic


RUN = config.RUNS / "20261223_131057_849426"
HAS_ROUTE = all((RUN / name).is_file() for name in
                ("static.json", "opening.json", "path_01.csv", "result.json"))


def _curve(sign=-1, heading=0., *, offset=10., second=False):
    r = config.TURN_RADIUS_M
    start = (22., -43., heading - sign * math.radians(50))
    arc = r * math.radians(50)
    parts = [(arc, sign / r), (40., 0.)]
    if second:
        parts.extend(((r * math.radians(40), -sign / r), (28., 0.)))
    prior = sample_segments(start, parts)
    blocked = prior[np.searchsorted(prior[:, 3], arc + offset), :2]
    return start, prior, Point(*blocked).buffer(0.3)


def _residential_slot():
    msg = message(0, x=0)
    ext = {"buildings": [b.info for b in synthetic().blocks], "regions": []}
    msg.pose_gnss.pos_y, msg.pose_gnss.ori_z = 0., 270.
    slot = msg.obstacles[0]
    slot.pos_x, slot.pos_y, slot.ori_z = 57., 20., 0.
    msg.obstacles = [slot]
    return ext, observation(msg), msg, None


def _parking_curve(course, sign):
    goal = course.bay
    _, prior, _ = _curve(sign, goal.heading)
    prior[:, :2] += np.array([goal.x, goal.y]) - prior[-1, :2]
    cone = Point(*prior[np.searchsorted(prior[:, 3], prior[-1, 3] - 30.), :2]).buffer(.3)
    return prior, cone


class BendReplanTests(unittest.TestCase):
    def setUp(self):
        self.site = SimpleNamespace(
            geometry=box(-140, -140, 140, 140), length=4.814, width=2.18,
            radius=math.hypot(4.814, 2.18) / 2,
        )

    def check_bypass(self, site, pose, goal, objects, path):
        p = path.points
        self.assertEqual(path.method, "passage")
        self.assertEqual(path.expanded, 0)
        np.testing.assert_allclose(p[0, :4], (*pose, 0.), atol=1e-8)
        np.testing.assert_allclose(p[-1, :2], goal[:2], atol=1e-6)
        self.assertAlmostEqual(math.remainder(p[-1, 2] - goal[2], math.tau), 0.)
        ds = np.diff(p[:, 3])
        self.assertTrue(np.all((ds > 0.) & (ds <= config.PATH_STEP_M + 1e-7)))
        self.assertLessEqual(np.max(np.abs(p[:, 4])), 1 / config.TURN_RADIUS_M + 1e-8)
        np.testing.assert_allclose(np.diff(np.unwrap(p[:, 2])), ds * p[1:, 4], atol=1e-7)
        # 禁止在切换点横跳或将起点吸附到旧弧上。
        unwrapped = np.unwrap(p[:, 2])
        yaw = (unwrapped[:-1] + unwrapped[1:]) / 2
        chord = ds * np.sinc(ds * p[1:, 4] / math.tau)
        np.testing.assert_allclose(np.diff(p[:, :2], axis=0),
                                   np.column_stack((np.cos(yaw), np.sin(yaw))) * chord[:, None],
                                   atol=1e-7)
        domain = free_domain(site.geometry, objects)
        gap = check_body(p, site, domain, measure_domain=True)
        self.assertAlmostEqual(gap, path.clearance)
        self.assertGreaterEqual(gap, config.BODY_MARGIN_M)

    @unittest.skipUnless(HAS_ROUTE, "缺少 G 栋历史轨迹与地图")
    def test_recorded_g_turn_with_obstacle_14_m_ahead(self):
        start = read_json(RUN / "opening.json")
        task = SimpleNamespace(**read_json(RUN / "result.json")["task"])
        course = Course.build(read_json(RUN / "static.json"), start, task)
        route = np.loadtxt(RUN / "path_01.csv", delimiter=",", skiprows=1)
        i, k = np.searchsorted(route[:, 3], [85, 99])
        prior, pose = route[i:], tuple(route[i, :3])
        objects = [Point(*route[k, :2]).buffer(.30)]
        objects.extend(course.site.frame.rectangle(o, obstacle=True)
                       for o in start["obstacles"] if o["type"] == 30)
        solver = Planner(course.site, hypothesis=True, obstacles=objects)
        with self.assertRaises(ValueError):
            check_body(prior, course.site, solver.domain, measure_domain=True)
        goal = course.stop_x, course.stop_y, prior[-1, 2]
        path = solver.route(goal[:2], pose=pose, prior=prior)
        self.check_bypass(course.site, pose, goal, objects, path)

    @unittest.skipUnless(HAS_ROUTE and (CAPTURE / "static.json").is_file(), "缺少离线驾驶采样")
    def test_recorded_g_turn_moving_replan_and_park(self):
        api = ModelScene("G", 2, missing=True)
        ext, start = read_json(RUN / "static.json"), read_json(RUN / "opening.json")
        task = SimpleNamespace(**read_json(RUN / "result.json")["task"])
        api.task = task.ocr_text
        api.static.vla_extension = metacar.VLAExtension.model_validate(ext, by_name=True)
        api.msg.pose_gnss = type(api.msg.pose_gnss).model_validate(start["pose_gnss"], by_name=True)
        api.heading = math.radians(-api.msg.pose_gnss.ori_z % 360)
        api.msg.obstacles = [metacar.ObstacleInfo.model_validate(o, by_name=True)
                             for o in start["obstacles"]]
        course = Course.build(ext, start, task)
        route = np.loadtxt(RUN / "path_01.csv", delimiter=",", skiprows=1)
        i, k = np.searchsorted(route[:, 3], [85., 99.])
        world = np.array([course.site.frame.world(*row[:2]) for row in route])
        block = message(0).obstacles[-1].model_copy(deep=True)
        block.type = metacar.ObstacleType.ROAD_OBSTACLE
        block.id, block.ori_z = 556, 0.
        block.pos_x, block.pos_y = world[k]
        block.width = block.length = 0.6
        x, y = world[k]
        shape = box(x - .3, y - .3, x + .3, y + .3)
        original = api.main_loop
        clearance = math.inf
        inserted = False

        def traffic():
            nonlocal clearance, inserted
            for msg, images in original():
                pos = msg.pose_gnss
                car = body(msg.main_vehicle, (pos.pos_x, pos.pos_y, api.heading))
                clearance = min(clearance, car.distance(shape))
                if not inserted and np.argmin(np.sum((world - (pos.pos_x, pos.pos_y)) ** 2,
                                                     axis=1)) >= i:
                    self.assertGreater(msg.main_vehicle.speed, 1.)
                    msg.obstacles.append(block)
                    inserted = True
                yield msg, images

        api.main_loop = traffic
        # 此项只注入 SDK 障碍，隔离摄像头检测，逐帧按模拟车辆真实位姿独立测距。
        with (TemporaryDirectory() as tmp, patch("controller.save_image", return_value="mock.png"),
              patch("control.avoidance.detect_obstacles", return_value=[])):
            folder = navigate(api, Path(tmp), DriveLimits(30, 5), api, executor=Inline())[-1]
            result = read_json(folder / "result.json")
            self.assertIn("接入绕行路线", (folder / "events.jsonl").read_text(encoding="utf8"))
        self.assertTrue(inserted and result["parked"], result)
        self.assertEqual((result["replans"], result["retreats"]), (1, 0))
        self.assertGreaterEqual(clearance, config.BODY_MARGIN_M)
        self.assertLess(result["last_pose"][0], task.deadline_s)
        self.assertLess(result["abs_accel_peak_mps2"], 5.)
        goal = course.site.frame.world(course.stop_x, course.stop_y)
        self.assertLess(math.dist(result["last_pose"][2:], goal), .5)

    def test_rotated_entrances_rejoin_before_second_turn_from_measured_pose(self):
        for sign in (-1, 1):
            for heading in (0., math.pi, math.radians(37), math.radians(-83)):
                with self.subTest(sign=sign, heading=heading):
                    start, prior, cone = _curve(sign, heading, second=True)
                    original = prior.copy()
                    pose = tuple(np.array(start) + [0.08, -0.1, math.radians(1.2)])
                    goal = prior[-1, :3]
                    course = CampusEntrance(self.site, "西", (0., 0.), *goal, {})
                    path = course.plan(pose, [cone], prior=prior)
                    self.check_bypass(self.site, pose, goal, [cone], path)
                    np.testing.assert_array_equal(prior, original)
                    np.testing.assert_array_equal(path.points[-100:, :3], prior[-100:, :3])

    def test_blocked_exit_turns_early_and_avoids_forbidden_side(self):
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                pose, prior, cone = _curve(sign, offset=2.)
                goal = prior[-1, :3]
                # 障碍紧贴出弯点，沿原弧走到底会碰撞，必须提前接出。
                domain = free_domain(self.site.geometry, [cone])
                path = bend_detour(self.site, pose, goal, [cone], domain, prior)
                self.check_bypass(self.site, pose, goal, [cone], path)
                first_change = np.flatnonzero(np.abs(np.diff(path.points[1:, 4])) > 1e-6)[0] + 1
                self.assertLess(path.points[first_change, 3], config.TURN_RADIUS_M * math.radians(50))
        pose, prior, cone = _curve()
        forbidden = box(cone.centroid.x - 4, -140, cone.centroid.x + 3, cone.centroid.y - 1.7)
        self.site.geometry = self.site.geometry.difference(forbidden)
        goal = prior[-1, :3]
        domain = free_domain(self.site.geometry, [cone])
        path = bend_detour(self.site, pose, goal, [cone], domain, prior)
        self.check_bypass(self.site, pose, goal, [cone], path)
        closest = np.argmin(abs(path.points[:, 0] - cone.centroid.x))
        self.assertGreater(path.points[closest, 1], cone.centroid.y + 2)

    def test_blocked_prefix_suffix_and_exit_are_not_reused(self):
        pose, prior, cone = _curve(second=True)
        goal = prior[-1, :3]
        for extra in (Point(*prior[18, :2]).buffer(.3), Point(*goal[:2]).buffer(.3),
                      box(cone.centroid.x, -140, cone.centroid.x + 1, 140)):
            objects = [cone, extra]
            domain = free_domain(self.site.geometry, objects)
            self.assertIsNone(bend_detour(self.site, pose, goal, objects, domain, prior))

    def test_straight_campus_rejoin_without_obstacle(self):
        pose = (24., 14., 0.)
        prior = sample_segments(pose, [(35., 0)])
        course = CampusEntrance(self.site, "西", (0., 0.), *prior[-1, :3], {})
        path = course.plan(pose, [], prior=prior)
        self.assertEqual(path.method, "rejoin")
        np.testing.assert_allclose(path.points, prior, atol=1e-7)

    def test_parking_replan_in_housing_and_rotated_campus(self):
        for ext, start, msg, task in (_residential_slot(), campus(38.)):
            course, _ = plan_parking(ext, start, msg, task=task)
            frame = course.site.frame
            for sign in (-1, 1):
                with self.subTest(layout=course.layout, sign=sign):
                    prior, local = _parking_curve(course, sign)
                    pose, goal = prior[0, :3], prior[-1, :3]
                    msg.pose_gnss.pos_x, msg.pose_gnss.pos_y = frame.world(*pose[:2])
                    msg.pose_gnss.ori_z = -math.degrees(pose[2] + frame.angle) % 360
                    cone = Point(*frame.world(local.centroid.x, local.centroid.y)).buffer(.3)
                    with patch("navigation.parking.bend_detour", wraps=bend_detour) as bend:
                        chosen, path = plan_parking(ext, start, msg, task=task, previous=course,
                                                    world_obstacles=[cone], prior=prior)
                    bend.assert_called_once()
                    self.assertEqual(chosen.bay.id, course.bay.id)
                    if task:
                        self.assertEqual(chosen.selection["method"], "bend")
                        self.assertEqual(chosen.selection["slot_number"], task.slot_number)
                    self.check_bypass(chosen.site, pose, goal, [frame.to_local_shape(cone)], path)
                    last = np.flatnonzero(path.points[:, 4])[-1]
                    self.assertGreaterEqual(path.points[-1, 3] - path.points[last, 3],
                                            config.PARK_REVIEW_M - 1e-7)

    def test_parking_prefix_must_match_current_frame_goal_and_entry(self):
        ext, start, msg, task = campus()
        course, _ = plan_parking(ext, start, msg, task=task)
        site, bay = course.site, course.bay
        prior, cone = _parking_curve(course, 1)
        free = free_domain(site.geometry, [cone])
        foreign = SimpleNamespace(frame=replace(site.frame, x=site.frame.x + 5))
        args = dict(site=site, pose=prior[0, :3], target=bay, objects=[cone], free=free,
                    reserved=[], previous=course, prior=prior, lead=0.)
        self.assertIsNotNone(_parking_bend(**args))
        with patch("navigation.parking.bend_detour") as bend:
            for override in (
                dict(previous=None), dict(previous=replace(course, site=foreign)),
                dict(target=replace(bay, heading=bay.heading + math.pi)),
                dict(target=replace(bay, x=bay.x - 2.)),
                dict(target=replace(bay, shape=bay.shape.buffer(.5))),
                dict(prior=prior[:-10]), dict(prior=prior[-10:]),
                dict(pose=prior[-10, :3]), dict(pose=(1., 0., 0.)), dict(lead=2.),
            ):
                self.assertIsNone(_parking_bend(**(args | override)))
            bend.assert_not_called()

    def test_parking_reserves_neighbour_bays_during_turn_and_alignment(self):
        ext, start, msg, task = campus()
        course, _ = plan_parking(ext, start, msg, task=task)
        site, bay = course.site, course.bay
        prior, cone = _parking_curve(course, -1)
        free = free_domain(site.geometry, [cone])
        x, y = cone.centroid.x, cone.centroid.y
        reserved = [box(x - 2.6, y - 4.6, x + 2.6, y - 1.8)]
        args = (site, prior[0, :3], bay, [cone], free, reserved, course, prior, 0.)
        path = _parking_bend(*args)
        self.assertIsNotNone(path)
        check_body(path.points, site, free, measure_domain=True, reserved=reserved)
        self.assertGreater(path.points[np.argmin(abs(path.points[:, 0] - x)), 1], y + 2.)
        # 另一车位跨过入库直线时，不得为解决绕障缩短库前复核长度。
        reserved.append(box(bay.x - 9., bay.y - 2., bay.x - 7., bay.y + 2.))
        self.assertIsNone(_parking_bend(*args))
