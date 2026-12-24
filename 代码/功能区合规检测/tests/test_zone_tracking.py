"""动静区分、掉帧和停车名单的离线回归。无 SDK 连接。"""
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import zone_tracking
from .test_zone_inventory import evidence, spec
from .test_zone_vehicles import scene
from zone_data import ROOT, read_json
from zone_inventory import Inventory, _moving_match, silver_continuation
from zone_obstacle_report import diagnose
from zone_projection import View
from zone_tracking import ObstacleTracker, candidates

RUNS = [ROOT/"submissions"/s for s in ("20261219_124122_317358", "20261219_125614_211455")]
FULL = ROOT/"submissions/20261219_141639_499731"


def car(t, x, y=0., camera="1", **kw):
    return dict(kind="银色车", camera_id=camera, center_xy=[x, y], clipped=False,
                file=f"frames/{t}_{camera}.png", box=(100, 240, 70, 35)) | kw


class MotionTests(unittest.TestCase):
    def test_fragment_needs_independent_motion_and_same_camera_overlap(self):
        def frame(t, x):
            return dict(evidence(t, (x, 0.), code=None, color="蓝色"), camera_id="0",
                        track_id=3, reason="同图重合", box=(100, 242, 80, 30))

        a, b = frame(0., 0.), frame(.3, 1.2)
        tail = frame(.8, 3.4)
        separate = dict(frame(1., 4.), box=(250, 242, 80, 30))
        expected = {tail["file"]: b["file"]}
        self.assertEqual(silver_continuation(3, [tail, separate], [a, b]), expected)
        self.assertFalse(silver_continuation(3, [tail], [a]))
        self.assertFalse(silver_continuation(3, [frame(.8, 1.)], [a, b]))
        for change in (dict(track_id=4), dict(sha256=a["sha256"]), dict(reason="银车断轨衔接")):
            self.assertFalse(silver_continuation(3, [tail], [a, dict(b, **change)]), change)
        for change in (dict(time_s=1.4), dict(camera_id="1"), dict(color="红色"), dict(vehicle_type="三轮车"),
                       dict(sticker_id="C-02"), dict(conflicts=["C-01", "C-03"]), dict(tags=[tail["box"]]),
                       dict(number_box=tail["box"]), dict(sticker_color="红色"), dict(number_only=True)):
            self.assertFalse(silver_continuation(3, [dict(tail, **change)], [a, b]), change)

    def test_stationary_review_can_use_partial_overlap_of_unmarked_car(self):
        row = dict(evidence(0., code=None, color="蓝色"), box=(389, 242, 29, 20))
        boxes = [(389, 243, 25, 16)]
        self.assertFalse(_moving_match(row, boxes))
        self.assertTrue(_moving_match(row, boxes, final=True))
        self.assertFalse(_moving_match(row, [(389, 243, 21, 16)], final=True))
        for change in (dict(sticker_id="C-01"), dict(vehicle_type="三轮车"), dict(color="棕色"),
                       dict(sticker_color="红色"), dict(tags=[(389, 243, 24, 8)]),
                       dict(conflicts=["C-01", "C-02"])):
            self.assertFalse(_moving_match(dict(row, **change), boxes, final=True))

    def test_end_review_uses_only_same_direction_observed_tail(self):
        tracker = ObstacleTracker()
        for t in (0., .3, .6):
            tracker.update(t, [car(t, 6*t)])
        segment = tracker.tracks[0]["points"]
        tail = dict(segment[-1], state="uncertain", time_s=.8, files=["tail"])
        segment.append(tail)
        self.assertNotIn("tail", tracker.moving_boxes())
        self.assertIn("tail", tracker.moving_boxes(include_tail=True))
        for change in (dict(velocity=None), dict(velocity=[-6., 0.]), dict(velocity=[0., 6.]),
                       dict(velocity=[.4, 0.]), dict(time_s=1.1), dict(state="stationary")):
            segment[-1] = dict(tail, **change)
            self.assertNotIn("tail", tracker.moving_boxes(include_tail=True))

    def test_fuse_handoff_and_duplicate(self):
        tracker = ObstacleTracker()
        a, b = car(0, 0.), car(0, .2, camera="2")
        tracker.update(0, [b, a])
        tracker.update(.1, [a])
        tracker.update(.3, [car(.3, 1.9, camera="2")])
        tracker.update(.6, [car(.6, 3.7, camera="3")])
        track, = tracker.tracks
        p, q, r = track["points"]
        self.assertEqual(len(p["files"]), 2)
        self.assertEqual((p["state"], q["state"], r["state"]), ("uncertain", "uncertain", "moving"))
        self.assertEqual(r["velocity"], [6., 0.])
        self.assertEqual(track["first_moving_s"], .6)
        self.assertEqual(len(tracker.moving_boxes()), 4)

    def test_two_cars_passing_and_swapped_input_order(self):
        tracker = ObstacleTracker()
        for i in range(6):
            t = i*.3
            rows = [car(t, -4.5+6*t, 0.), car(t, 4.5-6*t, 2.)]
            tracker.update(t, rows if i % 2 else rows[::-1])
        left, right = tracker.tracks
        self.assertGreater(left["points"][-1]["velocity"][0], 5.)
        self.assertLess(right["points"][-1]["velocity"][0], -5.)
        self.assertEqual([len(tr["points"]) for tr in tracker.tracks], [6, 6])

    def test_short_prediction_is_never_evidence(self):
        tracker = ObstacleTracker()
        for i in range(3):
            tracker.update(.3*i, [car(.3*i, 1.8*i)])
        tracker.update(.9, [car(.9, 30, clipped=True)])
        held, = tracker.current
        self.assertTrue(held["predicted"])
        self.assertEqual(held["xy"], [5.4, 0.])
        self.assertEqual(held["age_s"], .3)
        self.assertEqual(len(tracker.moving_boxes()), 3)
        tracker.update(1.4, [])
        self.assertFalse(tracker.current)
        tracker.update(1.8, [car(1.8, 10.8)])
        self.assertEqual([len(t["points"]) for t in tracker.tracks], [3, 1])

    def test_unlabelled_motion_across_inventory_tracks(self):
        tracker = ObstacleTracker()
        for t in (0., .3, .6):
            tracker.update(t, [car(t, 6*t)])
        tracker.update(2., [])
        original = tracker.moving_boxes()

        def body(t, **extra) -> dict:
            return dict(file=f"frames/{t}.png", time_s=t, xy=[6*t, 0.], camera_id="2",
                        box=[30, 240, 52, 30], vehicle_type="小轿车", color="蓝色") | extra

        a, b = body(1.1), body(1.4)
        matched = tracker.moving_fragments([[a], [b]])
        self.assertEqual(matched, {(o["file"], tuple(o["box"])) for o in (a, b)})
        self.assertFalse(tracker.current)
        self.assertEqual(tracker.moving_boxes(), original)
        # 单点、位置不动、逆向、不同机位、重复帧、其他时间的过路车均无充分证据。
        for tracks in ([[a]], [[a], [body(1.4, xy=a["xy"])]], [[body(1.1, xy=b["xy"]), body(1.4, xy=a["xy"])]],
                       [[a], [body(1.4, camera_id="1")]], [[a], [body(1.4, file=a["file"])]],
                       [[body(4.), body(4.3)]], [[a, body(1.9, xy=a["xy"])], [b]]):
            self.assertFalse(tracker.moving_fragments(tracks), tracks)
        for known in (dict(sticker_id="C-05"), dict(vehicle_type="三轮车"), dict(sticker_color="红色"),
                      dict(conflicts=["C-01", "C-03"]), dict(number_box=(1, 2, 25, 8))):
            self.assertFalse(tracker.moving_fragments([[a], [dict(b, **known)]]))

    def test_stationary_silver_is_not_an_anchor(self):
        tracker = ObstacleTracker()
        for t in (0., .3, .6, .9, 1.2):
            tracker.update(t, [car(t, 3.)])
        self.assertFalse(tracker.moving_fragments([[car(.9, 3.), car(1.2, 5.)]]))

    @unittest.skipUnless((FULL/"tracks.json").exists(), "需要场景三首次完整巡检记录")
    def test_silver_crossing_split_between_parked_tracks(self):
        patrol = read_json(FULL/"patrol.json")
        tracker = ObstacleTracker()
        tracker.tracks = read_json(FULL/"tracks.json")["tracks"]
        rows = {car["track_id"]: car["observations"].copy() for car in patrol["vehicles"]}
        for excluded in patrol["moving_excluded"]:
            rows.setdefault(excluded["track_id"], []).append(excluded)
        matches = tracker.moving_fragments(rows.values())
        # 原片中的同一辆银车从前视经过。它曾被当作多辆蓝色轿车。
        files = {file for file, box in matches}
        for i in (430, 439, 447):
            self.assertIn(f"frames/{i:05}_00.png", files)
        for i in (1, 2, 3, 9, 12, 13, 16, 17):
            for row in rows[i]:
                self.assertNotIn((row["file"], tuple(row["box"])), matches)

    def test_outlier_and_unstable_direction(self):
        tracker = ObstacleTracker()
        for i, xy in enumerate([(2, 1), (0, 0), (0, 2), (0, 4), (0, 6), (5, 6)]):
            tracker.update(.3*i, [car(.3*i, *xy)])
        strong, noise = tracker.tracks
        self.assertAlmostEqual(strong["first_moving_s"], .9)
        self.assertEqual(strong["points"][-1]["velocity"], [0., round(2/.3, 3)])
        self.assertEqual(noise["state"], "uncertain")
        self.assertNotIn(car(1.5, 5)["file"], tracker.moving_boxes())

    def test_ego_rotation_does_not_create_motion(self):
        tracker = ObstacleTracker()
        frame = scene()
        for i in range(7):
            pose = dict(pos_x=i*.4, pos_y=0., ori_z=i*4.)
            view = View(spec(), pose)
            u, v = view.ground_pixel((2., -10.))
            box = (round(u)-23, round(v)-23, 46, 24)
            with patch.object(zone_tracking, zone_tracking.silver_boxes.__name__, return_value=[box]):
                row, = candidates(frame, spec(), pose)
            self.assertLess(math.dist(row["foot_xy"], [2., -10.]), .4)
            tracker.update(.25*i, [dict(row, camera_id="1", file=str(i))])
        track, = tracker.tracks
        self.assertEqual(track["state"], "stationary")
        self.assertFalse(tracker.moving_boxes())

    def test_only_exclude_overlapping_unidentified_moving_car(self):
        inv = Inventory([], [], None)
        for i in range(3):
            t = .3*i
            obj = car(t, t*6)
            inv.obstacles.update(t, [obj])
            row = dict(evidence(t, code=None), file=obj["file"], box=obj["box"])
            if not i:
                inv.tracks = [[row], [dict(row, box=(10, 240, 70, 35))],
                              [dict(row, vehicle_type="三轮车")], [row, evidence(.8, code="C-02")]]
                inv.supplements[0] = [dict(row, score=.3, raw_text="1", number_only=True)]
        self.assertEqual([v["track_id"] for v in inv.results()], [2, 3, 4])
        self.assertEqual(len(inv.moving_excluded), 1)
        self.assertEqual(len(inv._vehicles()), 4)
        self.assertEqual(len(inv.moving_excluded), 1)


@unittest.skipUnless(all((p/"survey/samples").is_dir() for p in RUNS), "需要场景三两轮本地录像")
class SceneThreeTests(unittest.TestCase):
    def test_two_replays(self):
        maps = []
        for run, count in zip(RUNS, (596, 784)):
            with self.subTest(run=run.name), TemporaryDirectory() as folder:
                out = Path(folder)
                views = diagnose(run, out)
                self.assertEqual((views["checked"], views["warnings"]), (count, []))
                self.assertTrue((out/"tracks.html").is_file())
                result = read_json(out/"tracks.json")
                self.assertCountEqual([o["kind"] for o in result["fixed"]], ["锥桶", "水马", "水马"])
                maps.append(sorted(o["xy"] for o in result["fixed"]))
                moving = [tr for tr in result["tracks"] if tr["state"] == "moving"]
                # 两车同时出现，分别有至少三个可用于测速的时间点。
                entry = [tr for tr in moving if tr["first_moving_s"] <= 7.5 <= tr["last_s"]]
                self.assertEqual(len(entry), 2)
                crossing, = [tr for tr in moving if tr["first_s"] < 28 and tr["last_s"] > 31.5]
                self.assertLess(crossing["points"][-1]["velocity"][1], -3)
                side, = [tr for tr in moving if 36 < tr["first_s"] < 38]
                self.assertLess(side["first_moving_s"], 38.2)
                self.assertGreater(side["last_s"], 38.8)
                self.assertLess(side["last_s"], 39.1)
                self.assertTrue(4 < side["points"][-1]["velocity"][1] < 8)
                held = [p for p in result["predictions"] if p["id"] == side["id"] and p["time_s"] > 39]
                self.assertTrue(held)
                self.assertTrue(all(p["predicted"] and 0 < p["age_s"] <= .7 for p in held))
                self.assertTrue(all(pt["files"] for tr in moving for pt in tr["points"]))
        if len(maps) == 2:
            for a, b in zip(*maps):
                self.assertLess(math.dist(a, b), .25)
