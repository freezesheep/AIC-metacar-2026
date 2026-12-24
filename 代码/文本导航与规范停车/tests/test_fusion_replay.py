"""左侧护栏历史检测重放及前侧视重叠区的合成像素测试。全程离线。"""

import csv
import json
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import metacar
import numpy as np

import config
from control.avoidance import Surroundings
from control.speed import DriveLimits
from control.steering import Tracker, local_pose
from navigation.campus import Frame
from navigation.planner import Path
from perception.obstacle_vision import Detection
from replay import read_json
from tests.example import message
from tests.test_guardrail_vision import render
from tests.test_obstacle_vision import _blank, _camera


class FusionReplayTests(unittest.TestCase):
    def test_recorded_rail_stays_one_track_while_passing(self):
        folder = config.RUNS / "20261223_122241_486651"
        required = ("opening.json", "static.json", "events.jsonl", "obstacles.jsonl",
                    "path_01.csv", "telemetry.csv")
        if not all((folder / name).is_file() for name in required):
            self.skipTest("缺少场景四左视护栏采样")

        opening = read_json(folder / "opening.json")
        opening.pop("frames")
        opening["sensor"]["v2x_cams"] = []
        msg = metacar.SimCarMsg.model_validate(
            dict(opening, trajectory=[], traffic_light_groups=[]), by_name=True
        )
        front = opening["sensor"]["ego_rgb_cams"][0]
        world = Surroundings(read_json(folder / "static.json")["buildings"])
        with (folder / "events.jsonl").open(encoding="utf-8") as src:
            plan = next(e for e in map(json.loads, src) if e["event"] == "车位路线")
        points = np.loadtxt(folder / "path_01.csv", delimiter=",", skiprows=1)
        tracker = Tracker(Path(points, plan["clearance_m"], plan["expanded"]))
        car = msg.main_vehicle
        site = SimpleNamespace(frame=Frame(**plan["frame"]), length=car.length, width=car.width,
                               radius=math.hypot(car.width, car.length) / 2)
        course, limits = SimpleNamespace(site=site), DriveLimits(30., 5.)
        with (folder / "telemetry.csv").open(encoding="utf-8-sig") as src:
            telemetry = {float(r["t_s"]): r for r in csv.DictReader(src)}
        with (folder / "obstacles.jsonl").open(encoding="utf-8") as src:
            rows = list(map(json.loads, src))

        # 旧日志未保存该时段的侧视原图。仅对有左视采样证据的时刻重放检测结果，
        # 不得将其它控制帧或延迟返回的推理完成时刻误算成空检。
        times = {box["capture_s"] for row in rows for box in row["yolo"]
                 if box["camera_id"] == "2" and 21.19 < box["capture_s"] < 26.95}
        samples = [r for r in rows if r["time_s"] in times]
        self.assertEqual(len(samples), 25)
        tracker.s = float(telemetry[samples[0]["time_s"]]["path_s_m"])
        tracker.index = int(np.searchsorted(points[:, 3], tracker.s))
        image, left = _blank(), metacar.CameraFrame(id="2", frame=_blank())
        track_ids, confirmations, hits = [], [], 0
        for i, row in enumerate(samples):
            t = msg.scene_status.used_time = row["time_s"]
            msg.pose_gnss.pos_x, msg.pose_gnss.pos_y, msg.pose_gnss.ori_z = row["pose"]
            car.speed = float(telemetry[t]["speed_mps"])
            pose = local_pose(site, msg)
            tracker.update(pose)
            image[0, 0, 0] = left.frame[0, 0, 0] = i

            def recorded(frame, camera, **kwargs):
                items = row["side_detections"].get("2", []) if camera["id"] == "2" else row["detections"]
                return [Detection(**d) for d in items]

            with patch("control.avoidance.detect_obstacles", side_effect=recorded):
                world.observe(msg, image, front, [left])
            self.assertEqual(world.sides[-1].stamp, t)
            hits += sum(d.kind == "guardrail" for d in world.sides[-1].detections)
            risk = world.assess(course, tracker, pose, msg, limits)
            self.assertFalse(risk.blocked or risk.stopping or risk.emergency, t)
            self.assertTrue(math.isinf(risk.gap), t)
            rails = [o for o in world.tracks if o.kind == "guardrail"]
            self.assertEqual(len(rails), 1, t)
            rail, = rails
            track_ids.append(rail.id)
            confirmations.append(rail.confirmed)
            self.assertEqual(rail.hits, hits, t)  # 保留占用期间不得虚增观测次数
            if 23.7 < t < 24.5:
                self.assertTrue(rail.remembered, t)
                self.assertEqual(len(world.planning_shapes()), 1)
            elif row["side_detections"].get("2"):
                self.assertFalse(rail.remembered, t)
                self.assertEqual(rail.last_seen, t)
        self.assertEqual(hits, 8)
        self.assertEqual(len(set(track_ids)), 1, track_ids)
        self.assertEqual(confirmations, [False] + [True] * (len(samples) - 1))
        self.assertEqual(len(world.planning_shapes()), 1)

    def test_front_to_each_side_with_rotated_pose_and_real_pixels(self):
        # 三帧内由前视转到前侧重叠区，最后由侧视独立观测。用非零航向和任意相机编号。
        for side in (-1, 1):
            with self.subTest(side=side):
                msg = message(0., speed=4.)
                msg.obstacles = []
                front = dict(_camera(), id="main")
                lateral = dict(_camera(), id="flank")
                lateral["orientation"]["ori_z"] = side * 90.
                lateral["position"].update(x=0., y=-side * 1.09)
                cam = type(msg.sensor.ego_rgb_cams[0])
                msg.sensor.ego_rgb_cams = [cam.model_validate(d, by_name=True) for d in (front, lateral)]
                virtual = _camera()
                virtual["position"]["x"] = 1.09
                msg.pose_gnss.ori_z = -37.
                yaw = math.radians(37.)
                c, s = math.cos(yaw), math.sin(yaw)
                expected = (42 + 8 * c + side * 6 * s, 17 + 8 * s - side * 6 * c)
                world = Surroundings()
                ids = set()
                for step in range(9):
                    msg.scene_status.used_time = step * .25
                    msg.pose_gnss.pos_x, msg.pose_gnss.pos_y = 42 + step * c, 17 + step * s
                    image = render(front, (8 - step, side * 6), (.9, -side * .9)) if step < 4 else _blank()
                    image[0, 0, 0] = step
                    frames = []
                    if step >= 1:
                        left_or_right = render(virtual, (6, -side * (8 - step)), (-.9, -side * .9))
                        frames.append(metacar.CameraFrame(id="flank", frame=left_or_right))
                    world.observe(msg, image, front, frames)
                    self.assertEqual(len(world.tracks), 1, (step, [o.id for o in world.tracks]))
                    track, = world.tracks
                    ids.add(track.id)
                    self.assertEqual(track.kind, "guardrail")
                    self.assertLess(math.dist((track.x, track.y), expected), .3)
                    self.assertLessEqual(len(world.planning_shapes()), 1)
                    if step == 2:
                        self.assertTrue(world.detections and world.sides[side].detections)
                        self.assertEqual(set(track.views), {0, side})
                        self.assertEqual(len(world.planning_shapes()), 1)
                self.assertFalse(world.detections)
                self.assertTrue(world.sides[side].detections)
                self.assertTrue(track.confirmed)
                self.assertAlmostEqual(track.last_seen, msg.scene_status.used_time)
                self.assertEqual(len(ids), 1)
