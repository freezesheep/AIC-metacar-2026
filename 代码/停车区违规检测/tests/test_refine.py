"""仅合成 OCR 读数，不依赖训练端、历史场景或模型。"""
from copy import deepcopy
import unittest
from unittest.mock import patch

from detection.refine import refine
from detection.votes import resolve


def frame(t, text, score=.93, tail=None):
    reads = [dict(text=text, score=score)]
    if tail:
        reads.append(dict(text=tail, score=.97, variant="尾部"))
    return dict(time_s=t, file=f"frame_{t}", reads=reads)


def marker(views, *stack_reads):
    fusion = []
    if stack_reads:
        fusion.append(dict(files=[v["file"] for v in views],
                           reads=[dict(text=t, score=s) for t, s in stack_reads]))
    return dict(observations=views, fusion=fusion, **resolve(views, fusion))


@patch("config.STICKER_IDS", {"Z-09", "Z-08", "X-09", "V-37", "J-37", "W-81", "D-47", "D-48",
                              "N-72", "N-73", "P-13", "P-18", "G-51", "G-57", "K-38", "K-36",
                              "P-58", "R-58", "L-23"})
class RefineTests(unittest.TestCase):
    def check_id(self, car, expected):
        before = deepcopy({k: v for k, v in car.items() if k not in ("report_id", "id_reason")})
        refine([car])
        self.assertEqual(car["report_id"], expected, car["id_reason"])
        self.assertTrue(car["id_reason"])
        self.assertEqual(before, {k: car[k] for k in before})

    def test_stack_requires_independent_support_for_both_parts(self):
        views = [frame(1, "Z-"), frame(2, "Z-0", tail="-09"), frame(3, "8-09", tail="-09")]
        combined = ("Z-09", .85)
        self.check_id(marker(views, combined), "Z-09")
        self.check_id(marker(views), None)
        self.check_id(marker(views[1:], combined), None)
        self.check_id(marker(views[:-1], combined), None)
        self.check_id(marker(views, combined, ("X-09", .86)), None)
        self.check_id(marker(views+[frame(4, "8-08", tail="-08")], combined), None)
        self.check_id(marker([frame(1, "8-09", tail="-09"), frame(2, "8-09", tail="-09")],
                             combined), None)

    def test_single_strong_full_read_needs_additional_evidence(self):
        views = [frame(1, "V-37", tail="-37"), frame(2, "V-3", tail="-37")]
        self.check_id(marker(views), "V-37")
        self.check_id(marker(views[:1]), None)
        self.check_id(marker([views[0], frame(2, "8-37", tail="-37")]), None)
        self.check_id(marker([views[0], frame(2, "8-37", tail="-37")], ("V-37", .92)), "V-37")
        self.check_id(marker([frame(1, "V-37", .75, "-37"), views[1]]), None)
        self.check_id(marker(views, ("J-37", .98)), None)

    def test_duplicate_sources_are_not_independent(self):
        views = [frame(1, "W-81", tail="-81"), frame(2, "W-81", tail="-81")]
        self.check_id(marker(views), "W-81")
        self.check_id(marker([views[0], dict(views[1], time_s=1)], ("W-81", .99)), None)
        self.check_id(marker([views[0], dict(views[1], file="frame_1")], ("W-81", .99)), None)

    def test_compact_single_read_with_stack_and_separate_suffix(self):
        views = [frame(1, "D-47", .79), frame(2, "D-", .66), frame(3, "?-47", tail="-47")]
        item = marker(views, ("D-47", .91), ("D-47", .89))
        self.check_id(item, None)  # 重复同一条叠加读数不能构成独立复核
        item["fusion"][0]["reads"][1]["variant"] = "其他预处理"
        self.check_id(item, "D-47")
        alt = deepcopy(item)
        alt["observations"][2] = frame(3, "?-47", tail="-48")
        self.check_id(alt, None)
        same_time = deepcopy(item)
        same_time["observations"][2]["time_s"] = 1
        self.check_id(same_time, None)
        missing = deepcopy(item)
        missing["observations"][1] = frame(2, "8-47")
        self.check_id(missing, None)

    def test_single_vote_stack_threshold_and_independent_tail(self):
        photos = [frame(1, "N-72", .83), frame(2, "N-7", .68), frame(3, "8-72", tail="-72")]

        def stacked(views, first, second):
            car = marker(views, ("N-72", first), ("N-72", second))
            car["fusion"][0]["reads"][1]["variant"] = "反色"
            return car

        self.check_id(stacked(photos, .85, .85), "N-72")
        self.check_id(stacked(photos, .88, .8499), None)
        self.check_id(stacked(photos[:2], .88, .86), None)
        self.check_id(stacked(photos + [frame(4, "8-73", tail="-73")], .88, .86), None)
        self.check_id(stacked(photos + [frame(4, "N-73", .83)], .88, .86), None)
        competing = stacked(photos, .88, .86)
        competing["fusion"][0]["reads"].append(dict(text="N-73", score=.81))
        self.check_id(competing, None)
        self.check_id(stacked([*photos[:2], dict(photos[2], time_s=1)], .88, .86), None)

    def test_majority_and_sharp_roof_corroboration(self):
        support = [frame(t, "P-13", tail="-13") for t in range(4)]
        weak = frame(5, "P-18", .83)
        self.check_id(marker(support+[weak]), "P-13")
        self.check_id(marker(support+[frame(5, "P-18", .96)]), None)
        self.check_id(marker(support+[frame(5, "P-18", .83, "-18")]), None)
        roof = [dict(frame(i, "G-51"), source="roof", camera=str(i)) for i in (1, 2)]
        self.check_id(marker(roof+[weak]), "G-51")
        self.check_id(marker(roof+[frame(3, "G-57", .94)]), None)
        roof[1]["camera"] = roof[0]["camera"]
        self.check_id(marker(roof+[weak]), None)

    def test_conflicting_suffixes(self):
        views = [frame(1, "K-38", tail="-38"), frame(2, "K-38", tail="-38"),
                 frame(3, "K-36")]
        self.check_id(marker(views), None)
        self.check_id(marker(views, ("K-38", .97)), "K-38")
        self.check_id(marker(views, ("K-36", .98)), None)
        self.check_id(marker(views[:2]+[frame(3, "K-36", tail="-36")], ("K-38", .97)), None)
        self.check_id(marker(views+[frame(4, "K-36")], ("K-38", .97)), None)

    def test_prefix_tie_needs_unique_strong_stack(self):
        views = [frame(1, "P-58", .86), frame(2, "R-58", .85, "-58")]
        self.check_id(marker(views), None)
        self.check_id(marker(views, ("P-58", .96)), "P-58")
        self.check_id(marker(views, ("P-58", .93)), None)
        self.check_id(marker(views, ("P-58", .96), ("R-58", .94)), None)

    def test_no_cross_vehicle_inference(self):
        group = marker([frame(1, "L-23"), frame(2, "L-23")])
        cars = [group, deepcopy(group), marker([])]
        for _ in range(2):
            refine(cars)
            self.assertEqual([c["report_id"] for c in cars], [None, None, None])
            self.assertEqual(group["sticker"], "L-23")
        self.check_id(dict(group, coarse=True), None)


if __name__ == "__main__":
    unittest.main()
