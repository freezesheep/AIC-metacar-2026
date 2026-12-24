"""实采回归。按时间读各轮原图，未实际行驶的路段只用简化车模验证。"""
import math
import unittest
from pathlib import Path

import cv2
import numpy as np
from metacar import SimCarMsg

from .test_zone_patrol import Sim
from zone_board import BoardReader
from zone_data import PATROLS, image_error, read_json
from zone_drive import PatrolDrive, position
from zone_inventory import Inventory
from zone_numbers import NumberReader
from zone_roster import CODES
from zone_route import RouteTracker

RUN = PATROLS/"20261219_002711_992096"
SECOND = PATROLS/"20261219_004306_643419"
THIRD = PATROLS/"20261219_010042_512732"
# 仅用于独立检测路线净空，来自本轮不同视角的射线交会估计。规划时不提供这些点。
CENTERS = ((17.67, 1.14), (17.13, 11.37), (4.89, -18.43),
           (-9.82, -18.52), (-18.81, 12.17), (-.48, 19.99))
RED = CENTERS[4]


def replay(run=RUN, check=None) -> tuple[PatrolDrive, Inventory]:
    folder = run/"survey"
    extension = read_json(folder/"static.json")["vla_extension"]
    rules = read_json(run/"rules.json")
    region, = [r for r in extension["regions"] if r["id"] == rules["region_id"]]
    inventory = Inventory(extension["regions"], rules["rules"], NumberReader(BoardReader(), allowed=CODES))
    drive = None
    files: list[Path] = list((folder/"samples").glob("*.json"))
    files.sort()
    for path in files:
        sample = read_json(path)
        images = []
        for item in sample["images"]:
            error = image_error(folder, item, path.stem)
            if error:
                raise ValueError(f'{item["file"]} {error}')
            images.append((item, cv2.imdecode(np.fromfile(folder/item["file"], np.uint8), 1)))
        planning = drive is None or not drive.track["turn"]
        if planning or check:
            msg = SimCarMsg.model_validate(dict(sample, sensor=dict(sample["sensor"], v2x_cams=[]),
                                                 trajectory=[], obstacles=sample.get("obstacles", []),
                                                 traffic_light_groups=[]),
                                           by_name=True)
            specs = {s["id"]: s for s in sample["sensor"]["ego_rgb_cams"]}
            views = {specs[i["id"]]["orientation"]["ori_z"]: (specs[i["id"]], f) for i, f in images}
            if check:
                targets, retake_points = inventory.target_snapshot
                check(msg, views, targets, sample["patrol"], retake_points=retake_points)
            if planning:
                if drive is None:
                    drive = PatrolDrive(region, extension["buildings"], msg)
                # 采样组比控制帧稀疏，使用实采直道里程。只可读取本组以前的识别快照。
                drive.pose = position(msg)
                drive.last = msg.scene_status.used_time
                drive.track["progress_m"] = sample["patrol"]["progress_m"]
                drive._plan(msg, views, inventory.targets)
                drive.track = drive.planner.track(drive.pose, msg.main_vehicle.speed, 0.)
        inventory.scan(sample, images)
    if drive is None:
        raise AssertionError("实采巡检目录缺少样本")
    return drive, inventory


def simulate(plan, gain, delay, targets=None):
    sim = Sim(start=plan.origin, t=plan.start, gain=gain, delay=delay)
    drive = PatrolDrive(plan.region, plan.buildings, sim.state())
    drive.points = plan.points
    drive.planner = RouteTracker(plan.points)
    drive.first_straight = False
    if targets is None:
        targets = [(xy, None) for xy in CENTERS]
    for _ in range(1650):
        msg = sim.state()
        msg.main_vehicle.length, msg.main_vehicle.width = 4.814, 2.18
        sim.advance(drive.update(msg, sim.frames, targets))
        if drive.done:
            break
    return drive, sim


class RecordedBraking:
    """以原路线、实采位姿和当前帧之前的定位快照逐点复查制动。"""
    def __init__(self, run):
        self.route = read_json(run/"route.json")
        self.planner = RouteTracker(self.route["points"])
        self.failures = []
        self.at_stop = None

    def __call__(self, msg, views, targets, detail, *, retake_points=None):
        t = msg.scene_status.used_time
        stop = self.route["blocker"]
        if t > stop["time_s"]:
            return
        drive = PatrolDrive({}, [], msg)
        drive.points, drive.planner = self.route["points"], self.planner
        drive.track.update(detail)
        drive._speed(msg, views, targets, retake_points)
        if drive.failed:
            self.failures.append((t, drive.reason, drive.blocker))
        if t == stop["time_s"]:
            self.at_stop = targets
            drive._speed(msg, views, [(stop["xy"], None)])
            if not drive.failed or drive.blocker is None:
                raise AssertionError("原制动位置和旧定位没有复现停车，需核查判据")


@unittest.skipUnless((SECOND/"survey/samples").is_dir(), "需要第二轮巡检原图")
class SecondFieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guard = RecordedBraking(SECOND)
        cls.plan, cls.inventory = replay(SECOND, cls.guard)

    def test_multi_view_identity(self):
        cars = self.inventory.results()
        self.assertEqual(len(cars), 6)
        self.assertEqual((self.inventory.frames, self.inventory.duplicates), (827, 229))
        blue = [v for v in cars if v["color"] == "蓝色"]
        self.assertEqual(len(blue), 4)
        self.assertCountEqual([v["sticker_id"] for v in blue], ["C-01", "C-02", "C-06", None])
        self.assertCountEqual([v["sticker_id"] for v in cars if v["status"] == "confirmed"],
                              ["C-01", "C-02", "C-03", "C-05", "C-06"])

    def test_protection_uses_refined_positions(self):
        self.assertEqual(self.guard.failures, [])
        self.assertIsNotNone(self.guard.at_stop)
        front = [xy for xy, _ in self.guard.at_stop if math.dist(xy, (5., -18.5)) < 3]
        self.assertEqual(len(front), 1)
        self.assertLess(math.dist(front[0], (5., -18.5)), 1.)

    def test_replanned_route_with_unread_targets(self):
        for gain, delay in ((240, 1), (310, 2)):
            drive, sim = simulate(self.plan, gain, delay, self.guard.at_stop)
            self.assertTrue(drive.done and not drive.failed, (gain, drive.reason, drive.blocker))
            self.assertEqual(sim.gear, 3)
            self.assertLess(sim.t, 113.)
            self.assertTrue(any(math.dist(r["xy"], (-10, -19)) < 2 for r in drive.retakes))


@unittest.skipUnless((THIRD/"survey/samples").is_dir(), "需要第三轮巡检原图")
class FullPatrolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.inventory = replay(THIRD)
        cls.cars = cls.inventory.results()

    def test_six_distinct_cars_on_completed_route(self):
        info = read_json(THIRD/"survey/recording.json")
        self.assertTrue(info["patrol"]["completed"])
        self.assertIsNotNone(info["park_echo_s"])
        self.assertEqual((self.inventory.frames, self.inventory.duplicates), (1083, 325))
        self.assertEqual(len(self.cars), 6)
        self.assertTrue(all(v["status"] == "confirmed" and v["number_votes"] >= 2 for v in self.cars))
        self.assertCountEqual([v["sticker_id"] for v in self.cars if v["color"] == "蓝色"],
                              ["C-01", "C-02", "C-03", "C-06"])
        red, = [v for v in self.cars if v["color"] == "红色"]
        self.assertEqual(red["sticker_id"], "C-05")
        trike, = [v for v in self.cars if v["vehicle_type"] == "三轮车"]
        self.assertEqual(trike["sticker_id"], "C-04")
        rear = next(r for r in trike["observations"] if r["file"] == "frames/00276_03.png")
        self.assertEqual(rear["position_prior"], "三轮车")
        self.assertIsNone(rear["vehicle_type"])

    def test_weak_character_misreads_are_not_votes(self):
        for code, filename in (("C-06", "00211_00"), ("C-06", "00214_02"), ("C-05", "00096_02")):
            car, = [v for v in self.cars if v["sticker_id"] == code]
            row, = [r for r in car["observations"] if r["file"] == f"frames/{filename}.png"]
            self.assertTrue(row["raw_text"])
            self.assertIsNone(row["sticker_id"])
            self.assertLess(row["char_min"], .94)


@unittest.skipUnless((RUN/"survey/samples").is_dir(), "需要首轮巡检原图")
class FieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.inventory = replay()

    def test_replan_before_turn(self):
        original = read_json(RUN/"route.json")["points"]
        self.assertLess(min(math.dist(RED, p) for p in original), 2.)
        self.assertTrue(any(r["progress_m"] < 30 and any(math.dist(RED, pt) < 2. for pt in r["hints"])
                            for r in self.plan.revisions))
        self.assertGreater(min(math.dist(RED, p) for p in self.plan.points), 4.2)

    def test_static_car_clearance_and_parking(self):
        for gain, delay in ((240, 1), (310, 2)):
            drive, sim = simulate(self.plan, gain, delay)
            self.assertTrue(drive.done and not drive.failed, (gain, drive.reason, drive.blocker))
            self.assertEqual(sim.gear, 3)
            self.assertLess(sim.peak, 3.)
            self.assertLess(sim.t, 113.)

    def test_car_evidence(self):
        cars = self.inventory.results()
        self.assertEqual(len(cars), 5)
        trike, = [v for v in cars if v["vehicle_type"] == "三轮车"]
        self.assertEqual((trike["sticker_id"], trike["status"]), ("C-03", "confirmed"))
        red, = [v for v in cars if v["color"] == "红色"]
        self.assertEqual(red["vehicle_type"], "小轿车")
        self.assertTrue(any(r["sticker_id"] == "C-04" for r in red["observations"]))
        self.assertEqual((red["sticker_id"], red["status"]), ("C-04", "confirmed"))
        for v in cars:
            if v["color"] == "蓝色":
                self.assertIsNone(v["sticker_id"])


if __name__ == "__main__":
    unittest.main()
