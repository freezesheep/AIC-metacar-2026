"""同一局部图案在不同道路位置、光照和车辆前后关系下的锥桶复核。"""

import json
import math
import unittest
from dataclasses import replace

import cv2
import numpy as np

import config
from navigation.cone_gate import filter_cones
from navigation.obstacle_map import Track
from navigation.vehicle_gate import VehicleGate
from perception.obstacle_vision import Detection, detect_obstacles
from replay import read_json
from tests.test_obstacle_vision import _blank, _camera, _cone
from tests.test_vehicle_gate import _building


class ConeGateTests(unittest.TestCase):
    def setUp(self):
        self.frame = _blank()
        self.pose = (0., 0., 0.)
        self.camera = _camera()
        self.gate = VehicleGate([])
        self.cone = Detection("cone", 13.5, 0., .2, .8, .63, (319, 255, 3, 5))

    def check_candidates(self, *tracks, item=None):
        return filter_cones([item or self.cone], self.pose, self.camera, self.frame, self.gate, tracks, 2.)

    def test_texture_without_contrast_and_dark_base(self):
        self.frame[255:260, 316:325] = (90, 116, 132)
        self.frame[255:260, 319:322] = (80, 105, 124)
        self.assertFalse(self.check_candidates())
        self.frame[259, 319:322] = (8, 9, 11)
        self.assertEqual(self.check_candidates(), [self.cone])

    def test_rotated_wall_needs_both_proximity_and_upward_continuation(self):
        self.pose = (23., 17., -math.pi / 2)
        self.frame[255:260, 319:322] = (34, 35, 48)
        self.frame[250:255, 319:322] = (26, 29, 44)
        self.assertTrue(self.check_candidates())
        self.gate = VehicleGate([_building(23., 1., length=4., yaw=90.)])
        self.assertFalse(self.check_candidates())
        self.frame[250:255, 319:322] = (138, 144, 150)
        self.assertTrue(self.check_candidates())
        self.frame[250:255, 319:322] = (26, 29, 44)
        self.frame[257, 319:322] = (220, 220, 220)
        self.assertTrue(self.check_candidates())
        _cone(self.frame, 320, 259, 1, 4)
        self.assertTrue(self.check_candidates())

    def test_tail_light_only_removed_with_recent_confirmed_vehicle_behind_pixels(self):
        self.frame[255:260, 319:322] = (65, 46, 128)
        car = Track(7, "parked_car", 9., 0., .36, .22, 5, True, 1.8, 0., 0., .1, 0., .2,
                    half_edge=(0., 1.2))
        self.assertFalse(self.check_candidates(car))
        for other in (replace(car, confirmed=False), replace(car, last_seen=.9), replace(car, y=2.),
                      replace(car, x=15.), replace(car, kind="cone")):
            with self.subTest(track=other):
                self.assertTrue(self.check_candidates(other))
        _cone(self.frame, 320, 259, 1, 4)
        self.assertTrue(self.check_candidates(car))

    def test_other_obstacles_preserved_in_original_order(self):
        items = [replace(self.cone, kind=k) for k in ("barrier", "guardrail", "parked_car")]
        self.assertEqual(filter_cones(items, self.pose, self.camera, self.frame, self.gate), items)

    def _replay(self, run, cone_times, expected):
        folder = config.RUNS / run
        if not all((folder / name).is_file() for name in
                   ("opening.json", "static.json", "events.jsonl", "obstacles.jsonl")):
            self.skipTest(f"缺少现场锥桶图片和标定 {run}")
        sensor = read_json(folder / "opening.json")["sensor"]["ego_rgb_cams"]
        gate = VehicleGate(read_json(folder / "static.json")["buildings"])
        previous, frames = (), {}
        with (folder / "obstacles.jsonl").open(encoding="utf-8-sig") as src:
            for row in map(json.loads, src):
                frames[row["time_s"]] = row["pose"], previous
                previous = row["tracks"]
        with (folder / "events.jsonl").open(encoding="utf-8-sig") as src:
            events = list(map(json.loads, src))
        accepted = 0
        for event in events:
            if event["event"] != "障碍观测" and not (event.get("source") == "side" and event["boxes"]):
                continue
            t = event["time_s"]
            (x, y, yaw), known = frames[t]
            camera, pose = sensor[0], (x, y, -math.radians(yaw))
            if event.get("source") == "side":
                pose = event["view_pose_xy_yaw_rad"]
                side = next(c for c in sensor if str(c["id"]) == str(event["camera_id"]))
                camera = dict(side, position=dict(side["position"], x=abs(side["position"]["y"]), y=0.),
                              orientation=sensor[0]["orientation"])
            path = folder / event["image"]
            if not path.is_file():
                self.skipTest(f"缺少现场原图 {path.name}")
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            raw = detect_obstacles(image, camera, vehicle_cues=False)
            visible, _ = gate.filter(pose, camera, raw, roadblocks=True)
            tracks = [Track(**o) for o in known]
            items = filter_cones(visible, pose, camera, image, gate, tracks, t)
            count = sum(o.kind == "cone" for o in items)
            with self.subTest(image=path.name):
                self.assertEqual(count, int(cone_times[0] <= t <= cone_times[1]))
            accepted += count
        self.assertEqual(accepted, expected)

    def test_real_two_cones_keep_front_and_side_views_without_tail_light_or_wall(self):
        # 此次已留图的真实锥桶出现在 33～53 秒，含 41.49 秒触发绕行的前视帧。
        self._replay("20261223_131057_849426", (33., 53.), 26)

    def test_another_trip_with_different_route_and_lighting(self):
        self._replay("20261223_193811_889904", (11., 18.), 9)
