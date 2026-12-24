"""仿真中横停车排、出口锥桶和起步限幅的离线回归。"""

import json
import math
import unittest
from types import SimpleNamespace

import cv2
import numpy as np
import shapely
from metacar import GearMode

import config
from control.speed import DriveLimits, Longitudinal
from navigation.mission import Course
from navigation.obstacle_map import Track
from navigation.passage import passage_path
from navigation.planner import free_domain
from perception.obstacle_vision import detect_obstacles
from replay import read_json
from tests.test_obstacle_vision import _blank, _camera
from tests.test_planning import synthetic


class VehicleVisionTests(unittest.TestCase):
    def test_silver_vehicle_without_red_pixels(self):
        image = _blank()
        # 上半部蓝黑色窗、银灰色门板和两只轮胎，画面中没有锥桶或尾灯。
        cv2.rectangle(image, (273, 245), (366, 273), (148, 138, 125), -1)
        cv2.rectangle(image, (285, 246), (354, 255), (91, 51, 23), -1)
        for x in (290, 350):
            cv2.circle(image, (x, 273), 6, (48, 28, 21), -1)
        edges = detect_obstacles(image, _camera())
        self.assertGreaterEqual(len(edges), 2)
        self.assertTrue(all(d.kind == "parked_car" for d in edges))
        self.assertTrue(any(abs(d.right) < 1.5 and 6 < d.forward < 11 for d in edges))

    def test_ground_shadow_alone_does_not_close_the_corridor(self):
        image = _blank()
        image[245:310, 80:550] = (124, 125, 129)
        image[300:316, 300:380] = (55, 42, 36)
        self.assertFalse([d for d in detect_obstacles(image, _camera()) if d.kind == "parked_car"])

    def _recorded(self, path):
        if not path.is_file():
            self.skipTest(f"未保留该轮原图 {path.name}")
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        return detect_obstacles(image, _camera())

    def test_recorded_turn_before_impact(self):
        frame = config.RUNS / "20261220_204139_830847" / "before_9.9675.png"
        edges = [d for d in self._recorded(frame) if d.kind == "parked_car"]
        self.assertTrue(any(-4 < d.right < 0 and d.forward < 10 for d in edges))
        self.assertTrue(any(d.right > 1 for d in edges))

    def test_recorded_aisle_keeps_middle_open(self):
        frame = config.SURVEYS / "20261220_193932_667101" / "frames" / "00040_00.png"
        edges = [d for d in self._recorded(frame) if d.kind == "parked_car"]
        self.assertTrue(any(d.right < -2 for d in edges))
        self.assertTrue(any(d.right > 2 for d in edges))
        self.assertTrue(all(abs(d.right) > 1.09 + d.radius for d in edges))

    def test_recorded_cone_right_of_exit(self):
        frame = config.SURVEYS / "20261220_193932_667101" / "frames" / "00075_00.png"
        self.assertTrue(any(d.kind == "cone" and 0.5 < d.right < 2.2 for d in self._recorded(frame)))


class PassageTests(unittest.TestCase):
    pose = (0.0, 0.0, math.pi / 2)

    def test_recorded_cone_at_first_confirmation_before_hard_stop(self):
        folder = config.RUNS / "20261222_133215_409209"
        files = ("static.json", "opening.json", "result.json", "obstacles.jsonl")
        if not all((folder / name).is_file() for name in files):
            self.skipTest("缺少场景四楼前锥桶记录")
        task = SimpleNamespace(**read_json(folder / "result.json")["task"])
        course = Course.build(read_json(folder / "static.json"), read_json(folder / "opening.json"), task)
        frame = course.site.frame
        with (folder / "obstacles.jsonl").open(encoding="utf8") as src:
            sample = next(row for row in map(json.loads, src) if abs(row["time_s"] - 52.93044) < .001)
        x, y, yaw = sample["pose"]
        pose = (*frame.local(x, y), -math.radians(yaw) - frame.angle)
        shapes = [frame.to_local_shape(Track(**track).shape) for track in sample["tracks"]
                  if track["confirmed"]]
        self.assertTrue(shapes)
        path = course.plan(pose, shapes)
        self.assertGreaterEqual(path.clearance, config.BODY_MARGIN_M)
        self.assertGreater(np.max(abs(path.points[:, 1] - pose[1])), 1.0)
        np.testing.assert_allclose(path.points[-1, :2], [course.stop_x, course.stop_y], atol=0.01)

    def test_delayed_turn_toward_either_back_building(self):
        cars = [shapely.box(-8, 11, -3.3, 20), shapely.box(3.3, 11, 8, 20)]
        for side, name in ((-1, "E"), (1, "H")):
            with self.subTest(name=name):
                site = synthetic(target=name)
                course = Course(site, side * 98, 61.5)
                path = course.plan(self.pose, cars)
                self.assertEqual(path.method, "passage")
                rows = path.points
                self.assertLess(np.max(np.abs(rows[rows[:, 3] < 19, 0])), 0.2)
                self.assertGreaterEqual(path.clearance, config.BODY_MARGIN_M)
                np.testing.assert_allclose(rows[-1, :2], [course.stop_x, course.stop_y], atol=0.01)

    def test_cone_after_parked_cars_requires_lateral_adjustment(self):
        site = synthetic()
        objects = [shapely.box(-8, 7, -3.6, 15), shapely.box(3.6, 7, 8, 15),
                   shapely.Point(1.25, 24).buffer(0.28)]
        path = passage_path(site, self.pose, (98, 61.5, 0), objects,
                            free_domain(site.geometry, objects), lead=1, tail=4)
        self.assertIsNotNone(path)
        p = path.points
        self.assertLess(p[np.argmin(abs(p[:, 1] - 24)), 0], -0.5)
        self.assertGreaterEqual(path.clearance, config.BODY_MARGIN_M)
        self.assertTrue(np.all(np.diff(p[:, 3]) > 0))

    def test_no_path_when_gate_is_closed(self):
        site = synthetic()
        objects = [shapely.box(-8, 12, -1.25, 14), shapely.box(1.25, 12, 8, 14)]
        corridor = shapely.box(-6, -4, 6, 55)
        path = passage_path(site, self.pose, (0, 43, math.pi/2), objects,
                            free_domain(corridor, objects), lead=0, tail=10)
        self.assertIsNone(path)

    def test_front_row_parking_has_straight_final_approach(self):
        site = synthetic()
        objects = [shapely.box(-8, 10, -3.2, 17), shapely.box(3.2, 10, 8, 17)]
        domain = shapely.box(-15, -5, 100, 30)
        target = (85, 26, math.pi / 2)
        path = passage_path(site, self.pose, target, objects,
                            free_domain(domain, objects), lead=6.5, tail=10)
        self.assertIsNotNone(path)
        rows = path.points
        np.testing.assert_allclose(rows[-1, :3], target, atol=1e-6)
        self.assertTrue(np.all(abs(rows[rows[:, 3] > rows[-1, 3] - 9.9, 4]) < 1e-7))


class LaunchTests(unittest.TestCase):
    def test_low_acceleration_probe_needs_echo_clear_route_and_standstill(self):
        lim = DriveLimits(30, 1)
        car = SimpleNamespace(speed=0.0, brake=0.0, gear=GearMode.DRIVE, throttle=0.0)
        for allow, echo in ((False, True), (True, False), (True, True)):
            motor = Longitudinal(lim)
            car.throttle = 0
            for i in range(51):
                cmd = motor.update(car, i / 10, .1, 0, 2, 20, 0, clear_start=allow)
                if echo:
                    car.throttle = cmd.throttle
                self.assertLessEqual(cmd.throttle, 0.007)
            self.assertEqual(cmd.throttle > lim.launch_cap, allow and echo)
            cmd = motor.update(car, 5.1, .1, 0.95, 2, 20, 0, clear_start=allow)
            self.assertEqual(cmd.throttle, 0)
