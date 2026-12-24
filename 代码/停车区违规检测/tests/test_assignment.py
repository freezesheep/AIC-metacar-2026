"""六车唯一编号复核。使用合成读数，不依赖历史照片、车位顺序或平台答案。"""
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from detection.assignment import reconcile
from detection.identification import recognize
from detection.votes import resolve
from perception.door_ocr import _retry_separator
from perception.small_text import left_edge_tail


def reading(text="B-01", score=.96, variant="原色"):
    return dict(text=text, score=score, variant=variant)


def photo(t, cam, code="B-01", score=.96):
    return dict(file=f"{t}.png", time_s=t, camera=cam, source="door",
                reads=[reading(code, score)])


def pending(*views, groups=()):
    return dict(report_id=None, id_reason="待核", observations=views, fusion=groups,
                **resolve(views, groups))


def scene(*unknown):
    return list(unknown) + [dict(report_id=f"B-{i:02d}") for i in range(len(unknown)+1, 7)]


class AssignmentTest(TestCase):
    def test_roof_and_independent_door_tail(self):
        roof = dict(photo(1, "front", score=.92), source="roof")
        tail = dict(photo(2, "rear", "8-01"), reads=[reading("8-01"), reading("-01", .97, "尾部")])
        car = pending(roof, tail)
        reconcile(scene(car, pending()))
        self.assertEqual(car["report_id"], "B-01")
        self.assertTrue(car["assignment"]["evidence"][1]["tail"])
        self.assertEqual(car["votes"], {"B-01": 1})
        for bad in (dict(tail, camera="front"), dict(tail, time_s=1), dict(tail, file="1.png"),
                    dict(tail, clipped="left"), dict(tail, reads=[reading("8-01")]),
                    dict(tail, reads=[reading("-02", .98, "尾部")]),
                    dict(tail, reads=[reading("-01", .89, "尾部")]),
                    dict(tail, reads=[reading("-01", .98, "尾部"), reading("B-02")])):
            with self.subTest(other=bad):
                car = pending(roof, bad)
                reconcile(scene(car, pending()))
                self.assertIsNone(car["report_id"])

    def test_one_bad_photo_and_its_tail_cannot_veto_two_cameras(self):
        bad = photo(3, "front", "B-06", .99)
        bad["reads"].append(reading("-06", .98, "尾部"))
        car = pending(photo(1, "front"), photo(2, "rear"), bad)
        reconcile(scene(car))
        self.assertEqual(car["report_id"], "B-01")
        self.assertEqual(car["assignment"]["previous"], "待核")
        self.assertEqual([e["files"] for e in car["assignment"]["evidence"]], [["1.png"], ["2.png"]])

    def test_two_sources_must_be_distinct_and_legible(self):
        a, b = photo(1, "front"), photo(2, "rear")
        for other in [dict(b, file=a["file"]), dict(b, time_s=1), dict(b, camera="front"),
                      dict(b, clipped="left"), photo(2, "rear", "B-09"),
                      photo(2, "rear", score=.73), dict(b, reads=[reading("-01", .98, "尾部")]),
                      dict(b, reads=[reading(), reading("B-02")])]:
            with self.subTest(other=other):
                car = pending(a, other)
                reconcile(scene(car))
                self.assertIsNone(car["report_id"])

    def test_independent_camera_stack_needs_valid_source_files(self):
        a, b, c = photo(1, "front"), photo(2, "rear", "?"), photo(3, "rear", "?")
        for files, expected in [(["2.png", "3.png"], "B-01"), (["1.png", "2.png"], None),
                                (["2.png", "2.png"], None), (["3.png", "4.png"], None)]:
            car = pending(a, b, c, groups=[dict(files=files, reads=[reading()])])
            reconcile(scene(car, pending()))
            self.assertEqual(car["report_id"], expected)

    def test_missing_id_cannot_be_filled_by_elimination(self):
        for car in [pending(), pending(photo(1, "front")),
                    pending(photo(1, "front", "B-06"), photo(2, "rear", "B-06"))]:
            reconcile(scene(car))
            self.assertIsNone(car["report_id"])

    def test_minority_cannot_override_repeated_other_code(self):
        car = pending(photo(1, "front"), photo(2, "rear"),
                      *[photo(i, "rear", "B-05") for i in range(3, 9)])
        reconcile(scene(car))
        self.assertIsNone(car["report_id"])

    def test_invalid_inventory_and_coarse_tracks(self):
        car = pending(photo(1, "a"), photo(2, "b"))
        for others in [scene(car)[:-1], scene(car, pending())+[pending()],
                       scene(car, dict(pending(), coarse=True)), scene(car, dict(report_id="B-03"))]:
            reconcile(others)
            self.assertIsNone(car["report_id"])

    def test_conflicting_pairings_are_left_open(self):
        a = pending(photo(1, "a"), photo(2, "b"), photo(3, "a", "B-02"), photo(4, "b", "B-02"))
        b = pending(photo(5, "a"), photo(6, "b"), photo(7, "a", "B-02"), photo(8, "b", "B-02"))
        reconcile(scene(a, b))
        self.assertEqual([a["report_id"], b["report_id"]], [None, None])
        c = pending(photo(9, "a"), photo(10, "b"))
        reconcile(scene(a, c))
        self.assertEqual([a["report_id"], c["report_id"]], ["B-02", "B-01"])

    def test_two_cars_cannot_claim_one_id(self):
        a = pending(photo(1, "a"), photo(2, "b"))
        b = pending(photo(3, "a"), photo(4, "b"))
        c = pending(photo(5, "a", "B-03"), photo(6, "b", "B-03"))
        reconcile(scene(a, b, c))
        self.assertIsNone(a["report_id"])
        self.assertIsNone(b["report_id"])
        self.assertEqual(c["report_id"], "B-03")

    def test_review_of_tied_frame_cannot_block_another_car(self):
        clear = pending(photo(1, "a"), photo(2, "b"))
        tied = photo(3, "a", score=.83)
        tied["reads"].append(reading("B-02", .82))
        tied["review_reads"] = [reading("B-01", .94)]
        weak = pending(tied, photo(4, "b"))
        reconcile(scene(clear, weak))
        self.assertEqual(clear["report_id"], "B-01")
        self.assertIsNone(weak["report_id"])

    def test_final_single_candidate_needs_its_own_reads_and_stable_fusion(self):
        views = [photo(1, "a", score=.78), photo(2, "a", "?"), photo(3, "b", "?")]
        group = dict(files=["1.png", "2.png", "3.png"], reads=[reading(), reading(variant="反色")])
        car = pending(*views, groups=[group])
        reconcile(scene(car, pending()))
        self.assertIsNone(car["report_id"])
        reconcile(scene(car))
        self.assertEqual(car["report_id"], "B-01")
        for changed, groups in [
                ([photo(1, "a", "?"), *views[1:]], [group]),
                ([*views[:2], dict(views[2], camera="a")], [group]),
                (views, [dict(group, reads=[reading(), reading()])]),
                (views, [group, dict(group, reads=[reading("B-02")])]),
                (views, [dict(group, files=["1.png", "2.png", "2.png"])])]:
            car = pending(*changed, groups=groups)
            reconcile(scene(car))
            self.assertIsNone(car["report_id"])

    def test_six_frame_check_needs_both_triplets_and_their_union(self):
        views = [photo(i, "a" if i < 3 else "b", "?") for i in range(6)]

        def group(items):
            return dict(files=[v["file"] for v in items], reads=[reading(), reading(variant="反色")])

        a, b, both = group(views[:3]), group(views[3:]), group(views)
        car = pending(*views, groups=[a, b, both])
        reconcile(scene(car))
        self.assertEqual(car["report_id"], "B-01")
        self.assertFalse(car["votes"])
        for groups in ([a, b], [a, a, both], [a, b, group(views[:5])],
                       [a, b, dict(both, reads=[reading()])]):
            car = pending(*views, groups=groups)
            reconcile(scene(car))
            self.assertIsNone(car["report_id"])

    def test_partial_tail_only_confirms_another_camera(self):
        a = photo(1, "a", score=.86)
        b = dict(photo(2, "b", "?"), clipped="left",
                 review_reads=[reading("-01", variant="左缘尾号复读")])
        car = pending(a, b)
        reconcile(scene(car))
        self.assertEqual(car["report_id"], "B-01")
        self.assertEqual(car["votes"], {"B-01": 1})
        for other in [dict(b, time_s=1), dict(b, camera="a"), dict(b, clipped="right"),
                      dict(b, review_reads=[reading("-02", variant="左缘尾号复读")])]:
            car = pending(a, other)
            reconcile(scene(car))
            self.assertIsNone(car["report_id"])

    def test_quick_read_uses_ordinary_photos_only(self):
        car = dict(center=[0, 0], assignment={"previous": "旧快照"})
        hit = dict(photo(1, "front"), box=[14, 20, 36, 9], quality=1.)
        with patch("detection.identification.associate", return_value=0), \
                patch("detection.identification.reco_door", return_value=[]) as read, \
                patch("detection.identification.reconcile") as assign:
            recognize([hit], [car], lambda f: None, None, quick=True)
            self.assertFalse(read.call_args.kwargs["retry"])
            self.assertNotIn("assignment", car)
            assign.assert_not_called()


class SeparatorTest(TestCase):
    def setUp(self):
        self.row = np.zeros((48, 160), np.uint8)
        self.reads = [reading("B.01"), reading("B.01", variant="亮字")]
        self.reader = Mock()

    def test_two_polarities_only_one_vote(self):
        self.reader._text.side_effect = [[("B-01", .99)], [("B-01", .94)]]
        extra = _retry_separator(self.row, self.reads, self.reader)
        self.assertEqual([(r["text"], r["score"]) for r in extra], [("B-01", .94)])
        self.assertEqual(resolve([dict(time_s=1, reads=self.reads+extra)], [])["votes"], {"B-01": 1})

    def test_clipped_tail_requires_two_widths_and_legal_digits(self):
        image = np.zeros((40, 90, 3), np.uint8)
        with patch("perception.small_text.straighten", return_value=self.row):
            for left, right, expected in [("-02", "-02", True), ("-02", "-03", False),
                                          ("-09", "-09", False), ("02", "02", False)]:
                self.reader._text.side_effect = [[(left, .94)], [(right, .89)]]
                self.assertEqual(bool(left_edge_tail(image, [0, 12, 36, 9], self.reader)), expected)
            self.assertFalse(left_edge_tail(image, [1, 12, 36, 9], self.reader))

    def test_bad_prefix_digits_or_existing_legal_result_do_not_trigger_retry(self):
        for raw in [self.reads[:1], self.reads+[reading("B-03")], [reading("8.01")]*2,
                    [reading("B.08")]*2, [reading("B001")]*2, [reading("B.01", .65)]*2]:
            self.assertFalse(_retry_separator(self.row, raw, self.reader))
        self.reader._text.assert_not_called()

    def test_retry_requires_agreement_with_original_digits(self):
        for a, b in [("B-01", "B-03"), ("B-02", "B-02"), ("B-09", "B-09"), ("B.01", "B.01")]:
            self.reader._text.side_effect = [[(a, .98)], [(b, .98)]]
            self.assertFalse(_retry_separator(self.row, self.reads, self.reader))
        self.reader._text.side_effect = [[("B-01", .99)], [("B-01", .89)]]
        self.assertFalse(_retry_separator(self.row, self.reads, self.reader))
