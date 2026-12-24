"""同图车尾去重和跨镜头交接。使用实跑记录的已投影框，离线复原异步处理顺序。"""

import json
import math
import unittest
from dataclasses import replace

from shapely import Point

import config
from navigation.fusion import FusionMap, deduplicate_cars
from navigation.obstacle_map import ObstacleMap, PREDICT_S
from perception.obstacle_vision import Detection
from replay import read_json
from tests.test_fusion import item


def update(world, t, front, side):
    return world.update(t, (0., 0., 0.), 0., {0: front, 1: side}, {}, lambda *_: False)


class VehicleFusionRunTests(unittest.TestCase):
    def test_partial_box_extends_once_and_cannot_hide_neighbor(self):
        full = Detection("parked_car", 7., 4., .36, .25, .82, (100, 244, 110, 37), (0., 2.2))
        tail = replace(full, forward=8., right=4.5, confidence=.39,
                       box=(174, 243, 64, 31), half_edge=(0., 1.54))
        merged, = deduplicate_cars([tail, full])
        self.assertEqual(merged.box, full.box)
        self.assertEqual(merged.confidence, full.confidence)
        self.assertAlmostEqual(merged.right - merged.half_edge[1], full.right - full.half_edge[1])
        self.assertGreater(merged.right + merged.half_edge[1], full.right + full.half_edge[1])
        self.assertEqual(deduplicate_cars([full, tail, tail]), [merged])
        for distinct in (replace(tail, forward=11.), replace(tail, right=6.),
                         replace(tail, confidence=.72), replace(tail, kind="motorcycle")):
            with self.subTest(box=distinct):
                self.assertEqual(len(deduplicate_cars([full, distinct])), 2)

    def test_cross_view_edges_intersect_without_collapsing_two_distinct_cars(self):
        end = item(10, 1., kind="parked_car", hits=2, half_edge=(0., 1.1))
        side = replace(end, id=20, x=end.x + 1.7, half_edge=(2.2, 0.))
        both, = update(FusionMap(), 1., [end], [side])
        self.assertTrue(both.shape.buffer(1e-6).covers(end.shape))
        self.assertTrue(both.shape.buffer(1e-6).covers(side.shape))
        # 相邻车体平行、线段相交仅限误差带、运动相反、拍摄时间差过大，均不得合并。
        for a, b in ((end, replace(side, half_edge=end.half_edge)),
                     (end, replace(side, half_edge=(1.4, 0.))),
                     (replace(end, vx=-2.), replace(side, vx=1.)),
                     (end, replace(side, last_seen=.1))):
            self.assertEqual(len(update(FusionMap(), 1., [a], [b])), 2)

    def test_handoff_stale_view_cannot_split_a_continuing_track(self):
        end = item(10, 1., kind="parked_car", hits=2, half_edge=(0., 1.1))
        side = replace(end, id=20, x=end.x + 1.7, half_edge=(2.2, 0.))
        world = FusionMap()
        start, = update(world, 1., [end], [side])
        later, = update(world, 1.6, [end], [replace(side, last_seen=1.6, x=side.x+.1)])
        self.assertEqual(start.id, later.id)
        self.assertEqual(later.last_seen, 1.6)
        self.assertFalse(later.support)

    def test_riders_and_pedestrians_require_matching_classes_and_close_contact(self):
        for kind, spacing in (("motorcycle", .90), ("pedestrian", .55)):
            first = item(10, 1., kind=kind, weak_vehicle=True)
            other = replace(first, id=20, x=first.x+.1)
            world = FusionMap()
            for i in range(3):
                t = 1. + i / 10
                seen, = update(world, t, [replace(first, last_seen=t)], [replace(other, last_seen=t)])
                self.assertEqual(seen.hits, i + 1)
                self.assertEqual(seen.confirmed, i == 2)
            self.assertEqual(len(update(FusionMap(), 1., [first], [replace(other, y=spacing)])), 2)
            self.assertEqual(len(update(FusionMap(), 1., [first], [replace(other, kind="parked_car")])), 2)

    def test_recorded_two_cars_each_keep_one_confirmed_id(self):
        folder = config.RUNS / "20261223_131057_849426"
        if not all((folder / file).is_file() for file in ("opening.json", "obstacles.jsonl")):
            self.skipTest("缺少含银车和蓝车的场景四日志")
        cameras = {}
        for camera in read_json(folder / "opening.json")["sensor"]["ego_rgb_cams"]:
            angle = math.radians(camera["orientation"]["ori_z"])
            c, s = math.cos(angle), math.sin(angle)
            p = camera["position"]
            p["x"], p["y"] = c * p["x"] - s * p["y"], s * p["x"] + c * p["y"]
            camera["orientation"]["ori_z"] = 0.
            cameras[camera["id"]] = camera
        maps = {k: ObstacleMap(n * 1_000_000) for n, k in enumerate((0, 1, -1), 3)}
        world = FusionMap()
        confirmed, views = {-1: set(), 1: set()}, {-1: set(), 1: set()}
        original, duplicate_count = set(), 0
        with (folder / "obstacles.jsonl").open(encoding="utf-8") as src:
            for row in map(json.loads, src):
                now = row["time_s"]
                x, y, yaw = row["pose"]
                original.update(o["id"] for o in row["tracks"] if o["confirmed"] and o["kind"] == "parked_car")
                for record in row["yolo"]:
                    if record["stale"]:
                        continue
                    items = [Detection(**d) for d in record["accepted"]]
                    deduped = deduplicate_cars(items)
                    duplicate_count += len(items) - len(deduped)
                    maps[record["view"]].update(record["capture_s"], record["pose_xy_yaw_rad"],
                                                 deduped, cameras[record["camera_id"]])
                streams = {
                    view: [o for o in local.predict_at(now)
                           if o.unseen_s <= (PREDICT_S if o.moving else 8.) or o.shape.distance(Point(x, y)) <= 7.]
                    for view, local in maps.items()
                }
                merged = world.update(now, (x, y, -math.radians(yaw)), 0., streams, {}, lambda *_: False)
                # 这段行程先经过左侧银车，后经过右侧蓝车，中途视野内没有其他汽车。
                side = -1 if now < 45. else 1
                active = [o for o in merged if o.confirmed]
                self.assertLessEqual(len(active), 1, now)
                for o in active:
                    confirmed[side].add(o.id)
                    views[side].update(o.views)
                if 24.5 < now < 28.6 or 54.0 < now < 63.5:
                    self.assertEqual(len(active), 1, now)
        self.assertEqual(len(original), 5)
        self.assertEqual(duplicate_count, 4)
        self.assertEqual(views, {-1: {-1, 0}, 1: {0, 1}})
        self.assertEqual(len(confirmed[-1]), 1)
        self.assertEqual(len(confirmed[1]), 1)
        self.assertTrue(confirmed[-1].isdisjoint(confirmed[1]))
