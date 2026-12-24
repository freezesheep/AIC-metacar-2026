"""合成相机和临时原图验证投影、完整编号、冲突与重复帧。"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import zone_inventory
from .test_zone_approach import AREA
from .test_zone_vehicles import scene, sedan
from zone_board import BoardReader
from zone_data import FORMAT, PROJECT, save_sample, write_json
from zone_inventory import Inventory, _canopy_part, close_views, vote
from zone_patrol import inspect_recording
from zone_projection import View, zone_for


def evidence(t, xy=(1., 2.), code: str | None = "M-12", color: str | None = "红色", digest=None):
    return dict(file=str((t, xy)), time_s=t, xy=xy, color=color, sha256=digest or str(t),
                sticker_id=code, vehicle_type="小轿车", sticker_color=None)


def spec():
    return dict(id="右", image_width=640, image_height=480, fov=120.,
                position=dict(x=0., y=-1.09, z=1.91), orientation=dict(ori_z=90.),
                intrinsic_matrix=[184.752, 0., 320., 0., 138.564, 240., 0., 0., 1.])


class EvidenceTests(unittest.TestCase):
    @staticmethod
    def parking_track(index, x, code=None):
        rows = []
        for i in range(12):
            name = f"{index}-{i}"
            row = evidence(i*.25, xy=(x, 0.), code=code, digest=name)
            row.update(camera_id=str(i % 2), file=name, ray=(1., 0.))
            rows.append(row)
        return [index], rows, []

    def test_terminal_merge_preserves_distinct_cars_and_keeps_original_tracks(self):
        groups = [self.parking_track(i, i*5.) for i in range(6)]
        duplicate = self.parking_track(7, 1.6)
        fragment = ([8], [dict(evidence(0., code=None), camera_id="2")], [])
        joined, rejected = zone_inventory._parking_groups(groups+[duplicate, fragment], [])
        self.assertEqual([g[0] for g in joined], [[0, 7], [1], [2], [3], [4], [5]])
        self.assertEqual(rejected[0]["track_id"], 8)
        self.assertEqual(len(groups[0][1]), 12)
        # 只要同框出现，就不能依据车心接近合并。
        duplicate[1][0]["file"] = groups[0][1][0]["file"]
        self.assertEqual(len(zone_inventory._parking_groups(groups+[duplicate], [])[0]), 7)
        groups[0] = self.parking_track(0, 0., "C-01")
        different = self.parking_track(7, 1.6, "C-02")
        self.assertEqual(len(zone_inventory._parking_groups(groups+[different], [])[0]), 7)
        fragment[1][0]["sticker_id"] = "C-03"
        self.assertEqual(len(zone_inventory._parking_groups(groups+[fragment], [])[0]), 7)

    def test_single_camera_distant_track_requires_parallax_and_unique_location(self):
        groups = [self.parking_track(i, i*5.) for i in range(6)]
        # 深度多估 1.4 米，各视线仍指向车位。只有一个机位，主车移动产生视差。
        rows = []
        for j in range(12):
            ray = (1., (j-5.5)*.08)
            rows.append(dict(evidence(j*.25, xy=(1.4, 1.4*ray[1]), code=None), ray=ray,
                             file=f"far-{j}", camera_id="1", distance_m=16.))

        def check(sample, parking=None):
            if parking is None:
                parking = groups
            return zone_inventory._parking_groups(parking+[([8], sample, [])], [])[0]

        merged = check(rows)
        self.assertEqual(len(merged), 6)
        self.assertEqual(merged[0][0], [0, 8])
        self.assertEqual(merged[0][1], groups[0][1])
        self.assertEqual(len(merged[0][2]), len(rows))
        self.assertTrue(all(r["distant_match"] for r in merged[0][2]))
        self.assertEqual(groups[0][2], [])
        # 单幅同框或相异车号、外观冲突、近景以及缺少视差都不能当作重复远景。
        for change in (dict(file="0-0"), dict(sticker_id="C-03"), dict(conflicts=["C-02", "C-04"]),
                       dict(color="蓝色"), dict(distance_m=10.), dict(vehicle_type="三轮车")):
            self.assertEqual(len(check([dict(rows[0], **change)]+rows[1:])), 7, change)
        for change in (dict(ray=(1., 0.)), dict(xy=(1.4, 1.5)), dict(sha256="duplicate")):
            self.assertEqual(len(check([dict(r, **change) for r in rows])), 7, change)
        self.assertEqual(len(check(rows, [groups[0], self.parking_track(1, 3.)]+groups[2:])), 7)
        partial = check(rows, groups[:5])
        self.assertEqual(len(partial), 5)
        self.assertEqual(partial[0][0], [0, 8])

    def test_mixed_track_needs_independent_synchronized_tricycle_views(self):
        groups = [self.parking_track(i, i*5.) for i in range(6)]
        for r in groups[0][1]:
            r.update(vehicle_type="三轮车", sticker_id="C-03", color=None)
        other = dict(evidence(-4., (2.6, 0.), code=None), file="passing")
        trikes = [dict(evidence(t, (1.5, .2), code=None, color=None), ray=(1., 0.),
                       file=f"side-{t}", camera_id="2", vehicle_type="三轮车") for t in (.5, .75, .9)]

        def check(rows):
            return zone_inventory._parking_groups(groups+[([7], [other]+rows, [])], [])

        merged, excluded = check(trikes)
        self.assertEqual(len(merged), 6)
        self.assertEqual(merged[0][0], [0, 7])
        self.assertEqual(len(merged[0][2]), 3)
        self.assertTrue(all(r["simultaneous_match"] for r in merged[0][2]))
        self.assertEqual(excluded[0]["observations"], [other])
        for change in (dict(file="0-2"), dict(time_s=1.93), dict(camera_id="0"),
                       dict(xy=(1., 1.2)), dict(sticker_id="C-02"), dict(conflicts=["C-03", "C-05"]),
                       dict(sha256=trikes[1]["sha256"])):
            self.assertEqual(len(check([dict(trikes[0], **change)]+trikes[1:])[0]), 7, change)

    def test_edge_number_can_use_two_recent_independent_side_views(self):
        tag = dict(evidence(5., (0., 1.1), "C-02"), camera_id="3", ray=(1., 0.))
        a = dict(evidence(4.7, (0., .4), None), camera_id="2", ray=(1., 0.))
        b = dict(a, file="second", time_s=5.2, sha256="second")
        self.assertTrue(zone_inventory._recent_match(tag, [a, b], (0., 0.)))
        for change in (dict(camera_id="3"), dict(sha256=a["sha256"]), dict(time_s=7.),
                       dict(xy=(0., -.2)), dict(xy=(1., .5), ray=(0., 1.))):
            self.assertFalse(zone_inventory._recent_match(tag, [a, dict(b, **change)], (0., 0.)), change)

    def test_tricycle_fragment_requires_an_unambiguous_match(self):
        def car(track, start, count, code):
            rows = []
            for i in range(start, start+count):
                row = evidence(.25*i, (0., 0.), code, color=None)
                row.update(camera_id="3", distance_m=8. if track == 1 else 15., ray=(1., 0.),
                           box=(380-5*i, 242, 32, 20), vehicle_type="三轮车")
                rows.append(row)
            return dict(track_id=track, observations=rows, vehicle_type="三轮车", xy=[0., 0.],
                        sticker_id=code, region_id="east")

        main = car(1, 0, 12, "C-01")
        short = car(2, 15, 3, "C-01")
        tail = car(3, 19, 2, None)

        def merge(*cars):
            return zone_inventory.merge_tricycle_fragments(list(cars), [])

        for cars in ([main, short, tail], [tail, short, main]):
            result, = merge(*cars)
            self.assertCountEqual(result["merged_tracks"], [1, 2, 3])
            self.assertEqual(result["number_votes"], 15)
        self.assertEqual(len(main["observations"]), 12)
        for change in (dict(sticker_id="C-02"), dict(conflicts=["C-01", "C-02"]),
                       dict(file=main["observations"][0]["file"]), dict(vehicle_type="小轿车"),
                       dict(xy=(0., 2.))):
            other = dict(short, observations=[dict(r, **change) for r in short["observations"]])
            self.assertEqual(len(merge(main, other)), 2, change)
        for change in (dict(box=(450, 242, 32, 20)), dict(camera_id="1"), dict(time_s=10.)):
            other = dict(tail, observations=[dict(r, **change) for r in tail["observations"]])
            self.assertEqual(len(merge(main, other)), 2, change)
        self.assertEqual(len(merge(main, tail, dict(main, track_id=4))), 3)

    def test_distant_tricycle_fragment_must_follow_one_continuous_image_path(self):
        def row(t, distance, offset, code=None):
            return dict(evidence(t, (0., offset), code, color=None), camera_id="2", distance_m=distance,
                        vehicle_type="三轮车", ray=(1., 0.), box=(300-20*t, 242, 18, 16))

        main = dict(track_id=1, region_id="east", vehicle_type="三轮车", xy=[0., 0.],
                    observations=[row(t, 8., 0., "C-06") for t in (0., .2, .4, .6, .8, 1., 1.2, 3.)])
        gap = dict(track_id=39, region_id="east", vehicle_type="三轮车", xy=[0., 1.45],
                   observations=[row(t, 15., 1.45) for t in (1.6, 1.9, 2.2, 2.5)])
        gap["observations"][0]["vehicle_type"] = None
        merged, = zone_inventory.merge_tricycle_fragments([main, gap], [])
        self.assertEqual(merged["merged_tracks"], [1, 39])
        self.assertEqual(len(merged["observations"]), 12)
        self.assertEqual(len(main["observations"]), 8)
        for change in (dict(camera_id="1"), dict(file=main["observations"][0]["file"]),
                       dict(sticker_id="C-03"), dict(box=(291, 242, 18, 16)), dict(distance_m=8.)):
            rows = list(gap["observations"])
            rows[1] = dict(rows[1], **change)
            cars = [main, dict(gap, observations=rows)]
            self.assertEqual(len(zone_inventory.merge_tricycle_fragments(cars, [])), 2, change)
        cars = [main, gap, dict(main, track_id=2)]
        self.assertEqual(len(zone_inventory.merge_tricycle_fragments(cars, [])), 3)

    def test_tricycle_gap_must_be_bracketed_by_the_same_camera(self):
        def obs(t, x):
            return dict(evidence(t, (1., 0.), code=None, color=None), vehicle_type="三轮车",
                        box=(x, 242, 18, 16), camera_id="2", ray=(1., 0.))

        a, b = obs(0., 310), obs(1.6, 270)
        support = [dict(a, sticker_id="C-04"), dict(b, sticker_id="C-04")]
        middle = [obs(.4, 301), obs(1.2, 278)]

        def joins(rows, near, more):
            return zone_inventory._tricycle_gap(rows, near, more, (0., 0.))

        self.assertTrue(joins(middle, [a, b], support))
        self.assertFalse(joins(middle, [a, b], []))
        for change in (dict(camera_id="1"), dict(time_s=2.4), dict(time_s=1.1),
                       dict(box=(340, 242, 18, 16))):
            self.assertFalse(joins(middle, [a, dict(b, **change)], support), change)
        for change in (dict(box=(301, 257, 18, 16)), dict(box=(301, 242, 40, 16)),
                       dict(color="蓝色"), dict(xy=(0., 2.))):
            self.assertFalse(joins([dict(middle[0], **change), middle[1]], [a, b], support), change)

    def test_mixed_silver_box_needs_both_cars_and_an_independent_camera(self):
        camera = dict(spec(), position=dict(x=0., y=0., z=1.91), orientation=dict(ori_z=0.))
        cameras = {"mixed": (camera, dict(pos_x=-14., pos_y=0.))}
        _, near, _ = self.parking_track(0, 0., "C-03")
        for r in near:
            r.update(vehicle_type="三轮车", distance_m=10.)
        row = dict(evidence(1.2, code=None, color="蓝色"), file="mixed", camera_id="1",
                   box=(300, 242, 90, 22))
        motion = dict(time_s=1.2, xy=(0., -5.), cameras=["3"], files=["rear"], state="moving")

        def check(body=row, point=motion, parked=near):
            return zone_inventory._silver_overlaps([parked, [body]], {}, cameras, [dict(points=[point])])

        self.assertEqual(check(), {("mixed", row["box"]): "rear"})
        for change in (dict(state="uncertain"), dict(cameras=["1"]), dict(time_s=1.3),
                       dict(xy=(0., 5.)), dict(xy=(0., -1.))):
            self.assertFalse(check(point=dict(motion, **change)), change)
        for change in (dict(sticker_id="C-01"), dict(conflicts=["C-01", "C-05"]),
                       dict(vehicle_type="三轮车"), dict(color="红色"), dict(sticker_color="蓝色"),
                       dict(box=(300, 242, 47, 22))):
            self.assertFalse(check(body=dict(row, **change)), change)
        self.assertFalse(check(parked=[dict(r, time_s=r["time_s"]+5.) for r in near]))
        self.assertFalse(check(parked=[dict(near[0], file="mixed")]+near[1:]))

    def test_driving_target_needs_independent_body_positions_after_motion_filter(self):
        inv = Inventory([AREA], [], None)
        old = dict(evidence(1., code=None), box=(10, 240, 70, 30))
        passing = dict(old, time_s=26., sha256="silver", file="silver")
        inv.tracks = [[old, passing]]
        inv.supplements[0] = [dict(passing, file="edge", sha256="edge", number_only=True)]
        sample = dict(scene_status=dict(used_time=27.), sensor=dict(ego_rgb_cams=[]))
        with patch.object(inv.obstacles, inv.obstacles.moving_boxes.__name__,
                          return_value={"silver": [passing["box"]]}):
            inv.scan(sample, [])
            self.assertFalse(inv.targets)
            self.assertEqual(len(inv.results()[0]["observations"]), 2)
            inv.tracks[0].append(dict(old, time_s=26.5, file="repeat"))
            inv.scan(sample, [])
            self.assertFalse(inv.targets)
            inv.tracks[0].append(dict(old, time_s=26.8, file="parked", sha256="new"))
            inv.scan(sample, [])
            self.assertEqual(inv.targets, ((old["xy"], None),))

    def test_short_far_track_needs_two_overlapping_boxes_on_a_known_car(self):
        groups = [self.parking_track(i, i*5., f"C-{i+1:02}") for i in range(6)]
        for row in groups[0][1]:
            row["box"] = (150, 244, 35, 16)
        fragment = [dict(evidence(2.8+i*.2, xy=(1.5, 0.), code=None), camera_id="1",
                         distance_m=16., ray=(1., 0.), box=(154+i, 244, 35, 15)) for i in range(6)]

        def count(rows):
            return len(zone_inventory._parking_groups(groups+[([8], rows, [])], [])[0])

        self.assertEqual(count(fragment), 6)
        for change in (dict(color="蓝色"), dict(camera_id="2"), dict(box=(200, 244, 30, 16)),
                       dict(box=(153, 250, 34, 18)), dict(sticker_id="C-02"), dict(time_s=8.)):
            self.assertEqual(count([dict(r, **change) for r in fragment]), 7, change)
        self.assertEqual(count([dict(fragment[0], file="0-1")]+fragment[1:]), 7)
        for row in groups[0][1]:
            row["sticker_id"] = None
        self.assertEqual(count(fragment), 7)

    def test_distant_multiview_position_needs_parallax_and_simultaneous_support(self):
        groups = [self.parking_track(i, i*6.) for i in range(6)]
        for o in groups[0][1]:
            o.update(ray=(0., 1.), distance_m=10.)
        fragment = []
        for i in range(12):
            slope = (i-5.5)*.06
            fragment.append(dict(evidence(.25*i, (1.5, 1.5*slope), code=None, color=None),
                                 file=f"far-{i}", camera_id=str(2+i%2), ray=(1., slope),
                                 distance_m=16., vehicle_type=None))

        def check(rows):
            return zone_inventory._parking_groups([([7], rows, [])]+groups, [])[0]

        self.assertEqual(len(check(fragment)), 6)
        self.assertEqual(len(zone_inventory._parking_groups(groups+[([7], fragment, [])], [])[0]), 6)
        for change in (dict(ray=(1., 0.)), dict(camera_id="0", time_s=9.)):
            self.assertEqual(len(check([dict(r, **change) for r in fragment])), 7)
        self.assertEqual(len(check([dict(r, time_s=r["time_s"]+5.) for r in fragment])), 7)
        for change in (dict(file="0-1"), dict(sticker_id="C-04"), dict(distance_m=10.)):
            self.assertEqual(len(check([dict(fragment[0], **change)]+fragment[1:])), 7)

    def test_short_two_camera_handoff_needs_unique_continuous_followup(self):
        groups = [self.parking_track(i, 8.*i, f"C-{i+1:02}") for i in range(6)]
        for o in groups[0][1]:
            o["box"] = (380, 245, 42, 14)
        rows = [dict(evidence(.25*i-1.05, (2.4 if i < 4 else .2, 0.), code=None),
                     file=f"switch-{i}", camera_id="2" if i < 4 else "0",
                     distance_m=16.5, ray=(1., 0.), box=(384, 245, 40, 14)) for i in range(5)]

        def count(sample):
            return len(zone_inventory._parking_groups(groups+[([7], sample, [])], [])[0])

        self.assertEqual(count(rows), 6)
        for change in (dict(file="0-0"), dict(color="蓝色"), dict(sticker_id="C-05"),
                       dict(box=(200, 245, 40, 14)), dict(time_s=1.)):
            self.assertEqual(count(rows[:-1]+[dict(rows[-1], **change)]), 7, change)
        self.assertEqual(count([dict(rows[0], ray=(0., 1.))]+rows[1:]), 7)
        groups[0][1][2]["box"] = (200, 245, 40, 14)
        self.assertEqual(count(rows), 7)

    def test_paint_rejects_only_one_distant_reflection(self):
        close = [dict(evidence(.2*i, color="棕色"), distance_m=12.) for i in range(3)]
        far = dict(evidence(1., color="蓝色"), distance_m=16.)
        self.assertEqual(zone_inventory._paint(close+[far]), "棕色")
        self.assertIsNone(zone_inventory._paint(close[:2]+[far]))
        self.assertIsNone(zone_inventory._paint(close+[dict(far, distance_m=12.)]))
        self.assertIsNone(zone_inventory._paint(close+[far, dict(far, time_s=1.3, sha256="blue")]))

    def test_one_distant_silhouette_does_not_override_close_type(self):
        close = [dict(evidence(.25*i, color="棕色"), distance_m=12.) for i in range(3)]
        far = dict(evidence(1., code=None, color=None), vehicle_type="三轮车", distance_m=14.2)
        self.assertEqual(zone_inventory._body_type(close+[far]), "小轿车")
        self.assertIsNone(zone_inventory._body_type(close[:2]+[far]))
        for change in (dict(distance_m=12.), dict(sticker_id="C-01"), dict(sticker_color="蓝色"),
                       dict(tags=[(10, 20, 30, 12)]), dict(conflicts=["C-02", "C-04"])):
            self.assertIsNone(zone_inventory._body_type(close+[dict(far, **change)]))
        self.assertIsNone(zone_inventory._body_type(close+[far, dict(far, time_s=1.4, sha256="next")]))

    def test_stationary_camera_needs_reprojection_and_independent_continuity(self):
        groups = [self.parking_track(i, 8.*i, f"C-{i+1:02}") for i in range(6)]
        for _, rows, _ in groups:
            for r in rows:
                r.update(box=(301, 244, 38, 14), distance_m=10.)
        camera = dict(spec(), position=dict(x=0., y=0., z=1.91), orientation=dict(ori_z=0.))
        pose = dict(pos_x=-14., pos_y=0.)
        fragment = [dict(evidence(3.+i*.2, (2.6, 0.), code=None), file=f"wait-{i}",
                         camera_id="1", distance_m=16.6, box=(301, 244, 38, 14), ray=(1., 0.))
                    for i in range(12)]

        def resolve(sample, frame_pose=pose, parking=groups):
            cameras = {r["file"]: (camera, frame_pose) for r in sample}
            return zone_inventory._parking_groups(parking+[([9], sample, [])], [], cameras)[0]

        result = resolve(fragment)
        self.assertEqual(len(result), 6)
        self.assertEqual(result[0][0], [0, 9])
        self.assertTrue(all(r["projected_match"] == "连续车身框" for r in result[0][2]))
        self.assertEqual(result[0][1], groups[0][1])
        self.assertNotIn("projected_match", fragment[0])
        # 框不变而相机位姿改变时不能归并。相距太久、颜色冲突、同框或有其他读数也不行。
        for change in (dict(pos_y=6.), dict(pos_x=-5.)):
            self.assertEqual(len(resolve(fragment, dict(pose, **change))), 7)
        for change in (dict(file="0-0"), dict(color="蓝色"), dict(sticker_id="C-02"),
                       dict(conflicts=["C-01", "C-02"])):
            self.assertEqual(len(resolve([dict(fragment[0], **change)]+fragment[1:])), 7)
        self.assertEqual(len(resolve([dict(r, time_s=r["time_s"]+10.) for r in fragment])), 7)
        self.assertEqual(len(resolve([dict(r, sha256="same") for r in fragment])), 7)
        self.assertEqual(len(resolve(fragment, parking=groups[:-1])), 5)
        self.assertEqual(len(resolve(fragment, parking=list(reversed(groups)))), 6)
        for r in groups[1][1]:
            r["xy"] = (5., 0.)
        self.assertEqual(len(resolve(fragment)), 7)

    def test_late_number_needs_unique_close_position_and_recent_view(self):
        groups = [self.parking_track(i, i*5.) for i in range(6)]
        row = dict(evidence(2.8, xy=(.2, 0.), code="C-05"), ray=(1., 0.), number_only=True)
        for changes, count in (({}, 1), (dict(time_s=5.), 0), (dict(xy=(0., 1.3)), 0),
                               (dict(file="0-0"), 0)):
            joined, _ = zone_inventory._parking_groups(groups, [dict(row, **changes)])
            self.assertEqual(len(joined[0][2]), count)
        groups[1] = self.parking_track(1, 3.5)
        joined, _ = zone_inventory._parking_groups(groups, [dict(row, xy=(1.7, 0.))])
        self.assertFalse(any(extra for _, _, extra in joined))

    def test_canopy_only_filters_empty_interior_fragment(self):
        part: dict = dict(vehicle_type=None, color=None, sticker_color=None, tags=[], coarse=False,
                          box=(115, 250, 30, 32), distance_m=8.)
        outer = dict(part, box=(100, 246, 100, 62), vehicle_type="三轮车", distance_m=5.)
        self.assertTrue(_canopy_part(part, [part, outer]))
        for change in (dict(vehicle_type="小轿车"), dict(color="蓝色"), dict(sticker_color="红色"),
                       dict(tags=[(116, 250, 27, 9)]), dict(box=(100, 241, 30, 32)),
                       dict(box=(115, 276, 30, 32)), dict(box=(100, 247, 88, 48))):
            self.assertFalse(_canopy_part(dict(part, **change), [outer]), change)
        for change in (dict(vehicle_type=None), dict(vehicle_type="小轿车"), dict(coarse=True),
                       dict(distance_m=19.)):
            self.assertFalse(_canopy_part(part, [dict(outer, **change)]), change)

    def test_canopy_above_body_needs_overlapping_yellow_roof(self):
        part: dict = dict(vehicle_type=None, color=None, sticker_color=None, tags=[], coarse=False,
                          box=(110, 246, 30, 32), distance_m=8.)
        roof = dict(vehicle_type="三轮车", box=(100, 251, 90, 54), coarse=False, distance_m=4.,
                    tags=[(109, 241, 37, 29)], tag_kinds=["roof"])
        self.assertTrue(_canopy_part(part, [roof]))
        for update in (dict(tag_kinds=["door"]), dict(tags=[(134, 241, 37, 29)]),
                       dict(tags=[]), dict(box=(100, 254, 90, 54))):
            self.assertFalse(_canopy_part(part, [dict(roof, **update)]))
        self.assertFalse(_canopy_part(dict(part, color="蓝色"), [roof]))

    def test_canopy_with_false_roof_keeps_independent_evidence(self):
        part: dict = dict(vehicle_type=None, color=None, sticker_color=None, coarse=False,
                          box=(105, 248, 33, 33), tags=[(109, 244, 22, 14)], tag_kinds=["roof"])
        outer = dict(vehicle_type="三轮车", box=(104, 250, 90, 58), coarse=False, distance_m=4.)
        weak = dict(sticker_id=None, score=.14, raw_text="1")
        frame = scene()
        self.assertFalse(_canopy_part(part, [outer], frame, weak))
        frame[248:277, 106:132] = (15, 180, 225)
        self.assertTrue(_canopy_part(part, [outer], frame, weak))
        for update in (dict(sticker_id="C-02"), dict(conflicts=["C-01", "C-02"]),
                       dict(raw_text="C-0"), dict(score=.92)):
            self.assertFalse(_canopy_part(part, [outer], frame, dict(weak, **update)))
        for update in (dict(tag_kinds=["door"]), dict(tags=[(109, 235, 22, 14)]),
                       dict(box=(94, 248, 33, 33)), dict(box=(105, 248, 33, 51))):
            self.assertFalse(_canopy_part(dict(part, **update), [outer], frame, weak))

    def test_second_clipped_read_uses_last_reliable_position(self):
        inv = Inventory([AREA], [], None)
        inv.add(dict(evidence(.3, code=None), camera_id="右"))
        inv.add(dict(evidence(.9, code=None), camera_id="右"))
        img = dict(id="前", file="frame")
        anchor = dict(evidence(.6), camera_id="前", box=(0, 255, 168, 65))
        inv.supplements[0] = [anchor]
        first: dict = dict(clipped=True, tags=[(47, 275, 42, 13)], box=(0, 258, 149, 38),
                           distance_m=11., xy=(3.5, 2.5), ray=(1., 0.))
        self.assertEqual(inv._number_track(first, img, .9), 0)
        far = dict(evidence(.9, xy=first["xy"]), camera_id="前", box=first["box"])
        inv.supplements[0].append(far)
        second: dict = dict(first, box=(0, 259, 135, 38), xy=(3.8, 2.7))
        self.assertEqual(inv._number_track(second, img, 1.04), 0)
        self.assertIsNone(inv._number_track(dict(second, box=(0, 252, 135, 38)), img, 1.04))
        self.assertIsNone(inv._number_track(second, img, 1.12))
        inv.supplements[0] = [far]
        self.assertIsNone(inv._number_track(second, img, 1.04))

    def test_clipped_number_extension_requires_continuity_and_other_view(self):
        inv = Inventory([AREA], [], None)
        inv.add(dict(evidence(.3, code=None), camera_id="右"))
        inv.add(dict(evidence(.9, code=None), camera_id="右"))
        img = dict(id="前", file="frame")
        car = dict(clipped=True, tags=[(24, 25, 36, 12)], box=(0, 16, 90, 37),
                   distance_m=11., xy=(3.6, 2.4), ray=(1., 0.))
        self.assertIsNone(inv._number_track(car, img, 1.))
        prior = dict(evidence(.6, code=None), camera_id="前", box=(0, 10, 120, 55))
        inv.supplements[0] = [prior]
        self.assertEqual(inv._number_track(car, img, 1.), 0)
        for change in (dict(ray=(0., 1.)), dict(tags=[(24, 25, 23, 7)]),
                       dict(box=(530, 16, 110, 37)), dict(distance_m=16.)):
            self.assertIsNone(inv._number_track(dict(car, **change), img, 1.), change)
        self.assertIsNone(inv._number_track(car, img, 1.5))
        inv.tracks[0][-1]["camera_id"] = "前"
        self.assertIsNone(inv._number_track(car, img, 1.))
        inv.tracks[0][-1]["camera_id"] = "右"
        inv.add(evidence(.9, xy=(6., 2.)))
        self.assertIsNone(inv._number_track(car, img, 1.))

    def test_camera_handoff_requires_same_bearing_and_fresh_appearance(self):
        def far(t, xy, camera, **attrs):
            return dict(evidence(t, xy, code=None, color="蓝色"),
                        camera_id=camera, distance_m=16., ray=[1., 0.]) | attrs

        origin = far(0., (0., 1.), "前")
        for other, count in ((far(.3, (2.5, 1.2), "左"), 1),
                             (far(.3, (0., 3.5), "左"), 2),
                             (far(.3, (2.5, 1.2), "左", color="红色"), 2),
                             (far(.3, (2.5, 1.2), "左", distance_m=7.), 2),
                             (far(.3, (2.5, 1.2), "前"), 2),
                             (far(2., (2.5, 1.2), "左"), 2)):
            inv = Inventory([AREA], [], None)
            inv.add(origin)
            inv.add(other)
            self.assertEqual(len(inv.tracks), count, other)

    def test_near_views_do_not_override_number_or_motion_conflict(self):
        rows = [dict(evidence(0., code="X-09"), distance_m=16.)]
        rows.extend(dict(evidence(i*.3, xy=(1+.4*i, 2.)), distance_m=8.) for i in range(1, 9))
        self.assertEqual(len(close_views(rows[:4])), 4)
        self.assertEqual(len(close_views(rows)), 8)
        inv = Inventory([AREA], [], None)
        inv.tracks.append(rows)
        result, = inv.results()
        self.assertIsNone(result["sticker_id"])
        self.assertTrue(any("位置变化" in reason for reason in result["issues"]))

    def test_partial_body_only_supplements_unique_recent_track(self):
        reader = Mock()
        reader.read.return_value = dict(sticker_id="M-12", box=(24, 20, 29, 9), raw_text="M-12", score=.99)
        inv = Inventory([AREA], [], reader)
        car = dict(coarse=True, clipped=True, distance_m=9., tags=[(24, 20, 29, 9)],
                   box=(0, 24, 80, 45), xy=(2.2, 2.), vehicle_type=None, color=None, sticker_color=None)

        def scan(t):
            sample = dict(scene_status=dict(used_time=t), pose_gnss={}, sensor=dict(ego_rgb_cams=[spec()]))
            with patch.object(zone_inventory, zone_inventory.project_cars.__name__, return_value=[car]):
                inv.scan(sample, [(dict(id="右", file=str(t), sha256=str(t)), None)])

        scan(0.)
        self.assertFalse(inv.tracks)
        inv.add(evidence(.1, code=None))
        inv.add(evidence(.5))
        scan(.8)
        result, = inv.results()
        self.assertEqual(result["xy"], [1., 2.])
        self.assertEqual(result["sticker_id"], "M-12")
        self.assertTrue(result["observations"][-1]["number_only"])
        scan(1.8)  # 已离开该视角
        inv.add(evidence(1.9))
        inv.add(evidence(2., xy=(3.8, 2.)))
        scan(2.2)  # 两车皆可能
        self.assertEqual(reader.read.call_count, 1)

    def test_single_distant_untyped_blob_kept_apart(self):
        inv = Inventory([AREA], [], None)
        inv.add(dict(evidence(0., code=None), distance_m=15., vehicle_type=None))
        self.assertEqual(inv.results(), [])
        self.assertTrue(inv.isolated(inv.tracks[0]))
        inv.add(dict(evidence(.3), distance_m=15.))
        self.assertEqual(len(inv.results()), 1)

    def test_far_fragment_needs_unique_reprojected_tricycle(self):
        inv = Inventory([AREA], [], None)
        for t in (1., 1.3):
            inv.add(dict(evidence(t, color=None), vehicle_type="三轮车", camera_id="后",
                         box=(320, 242, 26, 17), distance_m=14.))
        candidate = dict(vehicle_type=None, color=None, sticker_color=None, tag_kinds=["roof"],
                         box=(301, 242, 16, 16), xy=(3.8, 2.), ray=(1., 0.), distance_m=16.)
        with patch.object(zone_inventory, View.__name__) as view:
            view.return_value.locate.return_value = dict(xy=(2.8, 2.), distance_m=15.)
            for pixel, prior in [((312., 258.), True), ((320., 258.), False),
                                 ((312., 250.), False), (None, False)]:
                view.return_value.ground_pixel.return_value = pixel
                car = candidate.copy()
                inv._refine_position(car, dict(id="后"), 1.6, {}, {})
                self.assertEqual("position_prior" in car, prior)
                self.assertIsNone(car["vehicle_type"])
            view.return_value.ground_pixel.return_value = (312., 258.)
            for change in (dict(color="蓝色"), dict(tag_kinds=[])):
                car = dict(candidate, **change)
                inv._refine_position(car, dict(id="后"), 1.6, {}, {})
                self.assertNotIn("position_prior", car)
            inv.add(evidence(1.4, xy=(5., 2.)))
            inv._refine_position(candidate, dict(id="后"), 1.6, {}, {})
            self.assertNotIn("position_prior", candidate)

    def test_projection_and_rotated_area(self):
        camera = View(spec(), dict(pos_x=10., pos_y=0., ori_z=180.))
        car = camera.locate(dict(box=[220, 243, 200, 77]))
        self.assertAlmostEqual(car["foot"][0], 10.)
        self.assertAlmostEqual(car["foot"][1], 4.09, delta=.02)
        column, row = camera.ground_pixel(car["foot"])
        self.assertAlmostEqual(column, 320., delta=.1)
        self.assertAlmostEqual(row, 319., delta=.1)
        self.assertIsNone(camera.ground_pixel((10., -10.)))
        self.assertIsNone(camera.locate(dict(box=[220, 140, 200, 70])))
        zone = dict(AREA, ori_z=90., width=10.)
        self.assertEqual(zone_for((1., 17.), [zone]), "A35")
        self.assertIsNone(zone_for((4.8, 10.), [zone]))
        self.assertIsNone(zone_for((1., 17.), [zone, AREA]))

    def test_one_vote_per_image_and_time(self):
        pair = [evidence(0.), evidence(.3)]
        self.assertEqual(vote(pair, "sticker_id"), "M-12")
        for other in (evidence(.05), evidence(.4, digest="0.0"), evidence(.5, code="K-32")):
            self.assertIsNone(vote([pair[0], other], "sticker_id"))
        self.assertIsNone(vote(pair+[evidence(1., code="M-13")], "sticker_id"))

    def test_shared_id_keeps_both_cars_and_their_missing_sticker_colors(self):
        inv = Inventory([AREA], [dict(vehicle_type="小轿车", color_source="sticker")], None)
        for t in (0., .4, .8):
            inv.add(evidence(t, code="C-02"))
            inv.add(evidence(t, xy=(8., 3.), code="C-02"))
        a, b = inv.results()
        self.assertNotEqual(a["xy"], b["xy"])
        for item in (a, b):
            self.assertEqual(item["sticker_id"], "C-02")
            self.assertEqual(item["number_votes"], 3)
            self.assertEqual(item["status"], "review")
            self.assertIn("标识颜色待核", item["issues"])

    def test_motion_or_color_conflict_is_for_review(self):
        inv = Inventory([AREA], [dict(vehicle_type="小轿车", color_source="vehicle")], None)
        for i in range(8):
            inv.add(evidence(i*.3, xy=(i*.4, 3.), color="蓝色" if i == 0 else "红色"))
        vehicle, = inv.results()
        self.assertEqual(vehicle["status"], "review")
        self.assertIsNone(vehicle["color"])
        self.assertTrue(any("位置变化" in s for s in vehicle["issues"]))

    def test_scene_to_ocr_and_replay_with_corrupt_frame(self):
        reader = BoardReader()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/"run"
            survey = source/"survey"
            (survey/"frames").mkdir(parents=True)
            (survey/"samples").mkdir()
            write_json(survey/"static.json", dict(project=PROJECT, format=FORMAT, mode="patrol",
                                                  vla_extension=dict(regions=[AREA])))
            write_json(source/"rules.json", dict(rules=[dict(vehicle_type="小轿车", color_source="vehicle")]))
            for i in range(2):
                img = scene()
                sedan(img, code="C-01")
                img[245, 250, 0] += i
                sample = dict(pose_gnss=dict(pos_x=10.-.2*i, pos_y=0., ori_z=180.),
                              scene_status=dict(used_time=i*.35), sensor=dict(ego_rgb_cams=[spec()]))
                save_sample(survey, i, sample, [SimpleNamespace(id="右", frame=img)])
            result = inspect_recording(source, root/"first", reader)
            car, = result["vehicles"]
            self.assertEqual((car["status"], car["sticker_id"], car["region_id"]), ("confirmed", "C-01", "A35"))
            self.assertEqual((car["color"], car["vehicle_type"]), ("蓝色", "小轿车"))
            self.assertFalse(result["completed"])
            self.assertIn("data:image/png", (root/"first/patrol.html").read_text(encoding="utf8"))
            (survey/"frames/00001_00.png").write_bytes(b"bad image")
            checked = inspect_recording(source, root/"second", reader)
            self.assertEqual(checked["vehicles"][0]["status"], "review")
            self.assertTrue(any("原图校验失败" in w for w in checked["warnings"]))


if __name__ == "__main__":
    unittest.main()
