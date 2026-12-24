"""使用虚构的相机编号、车号及时间，避免把实采场景当作固定答案。"""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from detection.identification import _select, candidates
from detection.refine import refine
from detection.votes import resolve
from perception.door_ocr import stack_doors


def view(i, cam, text, score, suffix=None):
    reads = [dict(text=text, score=score)]
    if suffix:
        reads.append(dict(text=suffix, score=.95, variant="尾部"))
    return dict(source="door", camera=cam, file=f"{i}.png", time_s=i, reads=reads)


def group(views, code, score=.98):
    return dict(files=[v["file"] for v in views],
                reads=[dict(text=code, score=score, variant=name) for name in ("原色", "反色")])


def result(views, groups=()):
    item = dict(observations=views, fusion=groups)
    return refine([item])[0]["report_id"]


@patch("config.STICKER_IDS", {"X-47", "X-41", "X-42", "Z-38", "Z-37", "Z-39", "S-72", "S-73",
                              "S-12", "V-17", "M-23", "M-28", "P-32", "P-37", "C-09", "C-08",
                              "C-07", "D-59", "D-55", "A-23", "A-21"})
class ReviewTest(TestCase):
    def test_minimum_size_is_checked_before_both_ocr_paths(self):
        im = np.zeros((80, 160, 3), dtype=np.uint8)
        camera = Mock(cx=80., cy=40., fx=40., fy=40., orientation=np.eye(3), origin=np.zeros(3))
        hits = [dict(box=[10, 30, w, h], quality=.9) for w, h in [(21, 7), (30, 5), (24, 6)]]
        with patch("detection.identification.find_doors", return_value=hits), \
                patch("detection.identification.find_roofs", return_value=hits):
            boxes = list(candidates(im, camera, "test.png", 1.))
        self.assertEqual([(b["source"], b["box"][2:]) for b in boxes],
                         [("door", [24, 6]), ("roof", [24, 6])])

    def test_partial_line_is_not_stretched_even_if_box_is_inside_frame(self):
        records = [dict(view(i, "west", text, .99), box=[4, 9, 34, 10], quality=.9)
                   for i, text in enumerate(["T-0", "T-", "-01", "01"])]
        records[0]["reads"].append(dict(text="T-07", score=.99, variant="尾部"))
        for review in (False, True):
            load = Mock(side_effect=AssertionError("残行不应参与任何合读"))
            self.assertEqual(stack_doors(records, load, None, review=review), [])

    def test_tied_votes_require_two_disjoint_camera_pairs(self):
        a, b = view(1, "a", "X-47", .82), view(2, "a", "X-41", .81)
        c, d = view(3, "b", "X-42", .90), view(4, "b", "8-47", .77, "-47")
        views = [a, b, c, d]
        front, rear = group([a, b], "X-47"), group([c, d], "X-47")
        both = [front, rear]
        self.assertEqual(result(views, both), "X-47")
        self.assertIsNone(result(views, [front, front]))
        self.assertIsNone(result(views, [front, group([c, d], "X-47", .94)]))
        self.assertIsNone(result([a, b, c, dict(d, time_s=1)], both))
        self.assertIsNone(result([a, b, dict(c, camera="a"), dict(d, camera="a")], both))
        self.assertIsNone(result([a, b, c, dict(d, clipped="left")], both))
        self.assertIsNone(result([a, b, view(3, "b", "X-42", .97), d], both))
        self.assertIsNone(result([a, b, view(3, "b", "X-42", .8, "-42"), d], both))
        self.assertIsNone(result(views, [front, rear, group(views, "X-42")]))

    def test_six_frame_confirmation_is_not_an_extra_vote(self):
        views = [view(i, "left" if i < 3 else "right", "Z-?", .62) for i in range(6)]
        views[0] = view(0, "left", "Z-38", .86)
        views[3] = view(3, "right", "Z-38", .78, "-38")
        views[4]["reads"].append(dict(text="37", score=.97, variant="尾部"))
        views[2]["review_reads"] = [dict(text="Z-37", score=.76, variant="窄行复读")]
        groups = [group(part, "Z-37") for part in (views[:3], views[3:], views)]
        fusion = [group(views[:4], "Z-37")]
        car = dict(observations=views, fusion=fusion, review_fusion=groups, **resolve(views, fusion))
        self.assertIsNone(result(views, fusion))
        self.assertEqual(refine([car])[0]["report_id"], "Z-37")
        self.assertEqual(car["votes"], {"Z-38": 2})
        self.assertEqual(car["suffix_votes"], {"-38": 1})
        for case in ("缺合读", "复用照片", "同一时刻", "无单帧", "不同号", "强反证", "多帧反证", "尾号反证"):
            bad = deepcopy(car)
            obs, extra = bad["observations"], bad["review_fusion"]
            if case == "缺合读":
                extra.pop()
            elif case == "复用照片":
                obs[5]["file"] = obs[0]["file"]
            elif case == "同一时刻":
                obs[4]["time_s"] = obs[1]["time_s"]
            elif case == "无单帧":
                obs[2].pop("review_reads")
            elif case == "不同号":
                extra[1]["reads"][1]["text"] = "Z-39"
            elif case == "强反证":
                obs[1]["review_reads"] = [dict(text="Z-38", score=.98, variant="窄行复读")]
            elif case == "多帧反证":
                obs[3]["reads"][0]["score"] = .91
            else:
                obs[4]["reads"][-1]["text"] = "-38"
            self.assertIsNone(refine([bad])[0]["report_id"], case)

    def test_clear_majority_can_resolve_a_mixed_stack_but_not_two_cars(self):
        views = [view(i, str(i % 2), "S-72", .98, "-72") for i in range(4)]
        views.append(view(4, "0", "S-73", .81))
        groups = [group(views[:4], "S-12"), group(views[:4:2], "S-72"), group(views[1:4:2], "S-72")]
        self.assertEqual(result(views, groups), "S-72")
        self.assertIsNone(result(views, groups[:2]))
        car = dict(observations=views, fusion=groups, **resolve(views, groups))
        self.assertTrue(all(not c["report_id"] for c in refine([car, deepcopy(car)])))

    def test_clipped_doors_are_never_full_votes_or_merged(self):
        im = np.zeros((30, 160, 3), dtype=np.uint8)
        hits = [dict(box=[x, 10, 40, 8], quality=4.) for x in (0, 120)]
        camera = Mock(cx=80., cy=15., fx=40., fy=40., orientation=np.eye(3), origin=np.zeros(3))
        with patch("detection.identification.find_doors", return_value=hits), \
                patch("detection.identification.find_roofs", return_value=[]):
            left, right = candidates(im, camera, "v.png", 0)
        for item in (left, right):
            item["reads"] = view(1, "east", "V-17", .99, "-17")["reads"]
        self.assertEqual(left["clipped"], "left")
        self.assertEqual(right["clipped"], "right")
        self.assertEqual(resolve([left], [])["parts"], {"-17": 1})
        self.assertEqual(resolve([right], [])["parts"], {"V-": 1})
        self.assertIsNone(result([left, right]))
        partial = dict(view(3, "east", "17", .99), box=[4, 10, 24, 7])
        load = Mock(side_effect=AssertionError("不应加载残缺行"))
        self.assertEqual(stack_doors([left, right, partial], load, None), [])

    def test_clipped_does_not_displace_better_frames(self):
        clipped = dict(source="door", quality=9., clipped="right")
        good = dict(source="door", quality=2.)
        records = [clipped]*15 + [good]*5
        self.assertEqual(_select(records, "door", quick=True), [good]*4)
        self.assertEqual(_select(records, "door", quick=False), [good]*5+[clipped]*2)

    def test_two_cameras_and_dominant_full_votes(self):
        a = view(1, "east", "M-23", .99, "-23")
        b = view(2, "west", "M-23", .89)
        c = view(3, "east", "M-28", .81)
        fusion = [group([a, b], "M-23")]
        self.assertEqual(result([a, b, c], fusion), "M-23")
        self.assertIsNone(result([a, dict(b, camera="east"), c], fusion))
        self.assertIsNone(result([a, b, view(3, "east", "M-28", .95)], fusion))
        self.assertIsNone(result([a, b, view(3, "east", "M-28", .81, "-28")], fusion))
        self.assertIsNone(result([a, b, c], [group([a, b], "M-28")]))

    def test_single_conflict_cannot_veto_independent_camera_evidence(self):
        a = view(1, "west", "P-32", .96)
        b = view(2, "east", "P-32", .74)
        c = view(3, "east", "P.32", .69)
        d = view(4, "west", "P-37", .84)
        good = [group([a, b, c], "P-32", .96), group([b, c], "P-32", .93)]
        noisy = group([a, b, c, d], "P-37", .88)
        groups = good + [noisy]
        self.assertEqual(result([a, b, c, d], groups), "P-32")
        self.assertIsNone(result([a, b, c, d], [good[0], noisy]))
        self.assertIsNone(result([a, b, c, d], [good[1], group([a, b, c, d], "P-32"), noisy]))
        self.assertIsNone(result([a, b, c, d], groups + [group([b, c], "P-37", .86)]))
        for bad in [view(4, "west", "P-37", .95), view(4, "west", "P-37", .84, "-37")]:
            self.assertIsNone(result([a, b, c, bad], groups))
        self.assertIsNone(result([a, b, c, d, view(5, "east", "P-37", .81)], groups))
        self.assertIsNone(result([a, b, dict(c, time_s=2), d], groups))
        self.assertIsNone(result([dict(a, camera="east"), b, c, d], groups))

    def test_small_letter_and_two_separate_tails(self):
        a = view(1, "east", "C-09", .68)
        a["review_reads"] = [dict(text="C-09", score=.88, variant="小字复读"),
                             dict(text="C", score=.90, variant="首字母")]
        b = view(2, "east", "8-09", .95, "-09")
        c = view(3, "west", "3-09", .82, "-09")
        self.assertEqual(result([a, b, c]), "C-09")
        self.assertFalse(resolve([a, b, c], [])["votes"])
        self.assertIsNone(result([a, b, dict(c, time_s=1)]))
        self.assertIsNone(result([a, b, dict(c, file=b["file"])]))
        self.assertIsNone(result([a, b, c, view(4, "west", "8-08", .88, "-08")]))
        self.assertIsNone(result([a, b, c], [group([b, c], "C-08")]))
        wrong = deepcopy(a)
        wrong["review_reads"][1]["text"] = "O"
        self.assertIsNone(result([wrong, b, c]))
        self.assertIsNone(result([dict(a, reads=[]), b, c]))
        self.assertEqual(result([a, view(2, "east", "C-07", .97),
                                 view(3, "west", "C-07", .92)]), "C-07")

    def test_weak_read_needs_two_cameras_and_strong_stack(self):
        a = view(1, "east", "D-59", .62)
        b = view(2, "west", "D-59", .66)
        c = view(3, "east", "0-59", .93, "-59")
        b["review_reads"] = [dict(text="D-59", score=.77, variant="小字复读")]
        stack = [group([a, b, c], "D-59")]
        self.assertEqual(result([a, b, c], stack), "D-59")
        self.assertIsNone(result([a, b, c]))
        self.assertIsNone(result([a, dict(b, camera="east"), c], stack))
        self.assertIsNone(result([a, b, c, view(4, "west", "0-55", .98, "-55")], stack))

    def test_two_disjoint_pairs_with_a_mixed_cross_check(self):
        views = [view(1, "east", "A-23", .96), view(2, "west", "A-23", .77),
                 view(3, "east", "A-21", .64), view(4, "west", "8-2I", .71)]
        mixed = group(views, "A-21")
        front, rear = [group(views[i::2], "A-21", .94) for i in range(2)]
        self.assertEqual(result(views, [front, rear, mixed]), "A-21")
        self.assertIsNone(result(views, [front, front, mixed]))
        self.assertIsNone(result(views, [rear, mixed]))
        shared = [*views[:3], dict(views[3], time_s=3)]
        self.assertIsNone(result(shared, [front, rear, mixed]))
        views[2]["reads"] = []
        self.assertIsNone(result(views, [front, rear, mixed]))
