"""双柱裁边、近处遮挡与三根小立柱的离线回归。"""

import csv
import math
import unittest
from pathlib import Path

import cv2
import metacar
import numpy as np

import config
from control.avoidance import Surroundings
from perception.guardrail import find_guardrails
from replay import read_json
from tests.test_guardrail_vision import detect, render
from tests.test_obstacle_vision import _camera


def read_image(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


class PartialRailTests(unittest.TestCase):
    def test_slant_with_one_end_hidden(self):
        center, edge = (7., .4), (.8, 1.)
        source = render(_camera(), center, edge)
        full, = find_guardrails(source)
        for end in (0, -1):
            with self.subTest(end=end):
                image = source.copy()
                x = int(full.feet[end][0])
                if end == 0:
                    image[:, :x + 4] = (160, 176, 183)
                else:
                    image[:, x - 4:] = (160, 176, 183)
                observed, = find_guardrails(image)
                self.assertEqual(len(observed.feet), 2)
                item, = detect(image)
                self.assertEqual(item.kind, "guardrail")
                self.assertLess(item.confidence, full.confidence)
                self.assertLess(math.dist(center, (item.forward, item.right)), .38)
                self.assertGreater(math.hypot(*item.half_edge), .8)

    def test_unconnected_posts_and_long_fence_are_rejected(self):
        for count, beam in ((3, False), (5, True)):
            image = np.full((480, 640, 3), (168, 187, 198), np.uint8)
            for i in range(count):
                x = 300 + i * 8
                image[248:256, x:x + 2] = (139, 132, 127)
            if beam:
                image[248:250, 300:x + 2] = (142, 137, 135)
            self.assertFalse(find_guardrails(image))

    def test_two_cropped_examples_and_unrelated_targets(self):
        prefix = Path.home() / "Desktop"
        for suffix, expected in (("22", True), ("29", True), ("39", False), ("48", False)):
            with self.subTest(capture=suffix):
                path = prefix / f"PixPin_2026-12-23_13-11-{suffix}.png"
                if not path.is_file():
                    self.skipTest("本机没有对应的裁剪图")
                rails = find_guardrails(read_image(path))
                self.assertEqual(bool(rails), expected)
                if expected:
                    self.assertEqual(len(rails[0].feet), 2)

    def test_recorded_partial_then_distant_side_reacquisition(self):
        folder = config.RUNS / "20261223_131057_849426"
        names = ("yolo_0_19.1896", "side_1_22.2357", "side_1_22.4428", "side_1_22.7173")
        required = ["telemetry.csv", "opening.json", "static.json", *(n + ".png" for n in names)]
        if not all((folder / name).is_file() for name in required):
            self.skipTest("本机没有场景四护栏原图和标定")
        opening = read_json(folder / "opening.json")
        opening.pop("frames")
        opening["sensor"]["v2x_cams"] = []
        msg = metacar.SimCarMsg.model_validate(
            dict(opening, trajectory=[], traffic_light_groups=[]), by_name=True
        )
        with (folder / "telemetry.csv").open(encoding="utf-8-sig") as stream:
            telemetry = {round(float(r["t_s"]), 4): r for r in csv.DictReader(stream)}
        world = Surroundings(read_json(folder / "static.json")["buildings"])
        camera = opening["sensor"]["ego_rgb_cams"][0]
        frame = read_image(folder / (names[0] + ".png"))
        side_ids = set()
        for i, name in enumerate(names):
            row = telemetry[float(name.rsplit("_", 1)[1])]
            msg.scene_status.used_time = float(row["t_s"])
            msg.pose_gnss.pos_x, msg.pose_gnss.pos_y = float(row["x_m"]), float(row["y_m"])
            msg.pose_gnss.ori_z = float(row["yaw_deg"])
            msg.main_vehicle.speed = float(row["speed_mps"])
            # 未采集的前视帧重复使用同一图，不能给任何目标补票。
            views = [metacar.CameraFrame(id="1", frame=read_image(folder / (name + ".png")))] if i else []
            world.observe(msg, frame, camera, views)
            rail, = [o for o in world.tracks
                     if o.kind == "guardrail" and o.last_seen == msg.scene_status.used_time]
            self.assertFalse(any(o.confirmed and o.views == (0,) for o in world.tracks))
            self.assertEqual(rail.confirmed, i >= 2)
            if i:
                side_ids.add(rail.id)
                self.assertEqual(rail.hits, i)
                self.assertEqual(rail.views, (1,))
                self.assertLess(math.dist((rail.x, rail.y), (687.5, 27.2)), .5)
        self.assertEqual(len(side_ids), 1)
        self.assertEqual(len(world.planning_shapes()), 1)
