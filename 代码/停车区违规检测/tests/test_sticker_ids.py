"""使用本题实际编号范围验证投票、复核和提交，保留未过滤的 OCR 记录以便排查。"""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import config
from detection.refine import refine
from detection.result import make_payload
from detection.votes import resolve
from perception.door_ocr import reco_door
from perception.sticker import sticker_id


def photo(t, *texts, tail=None):
    reads = [dict(text=text, score=.99) for text in texts]
    if tail:
        reads.append(dict(text=tail, score=.99, variant="尾部"))
    return dict(file=f"{t}.png", time_s=t, source="door", camera=str(t % 2), reads=reads)


class StickerRangeTest(TestCase):
    def test_exact_six_numbers_including_endpoints(self):
        valid = ["B-01", "B-02", "B-03", "B-04", "B-05", "B-06"]
        self.assertEqual(sorted(config.STICKER_IDS), valid)
        for text in valid:
            self.assertEqual(sticker_id(text), text)
            self.assertEqual(resolve([photo(1, text)], [])["votes"], {text: 1})
        self.assertEqual(list(make_payload(valid[::-1]).parking_result.violating_sticker_ids), valid)

    def test_invalid_codes_cannot_vote_or_supply_parts(self):
        bad = ("B-00", "B-07", "B-08", "B-12", "B-99", "R-03", "8-03", "B-3", "B-013", "03")
        photos = [photo(1, *bad, tail="-00"), photo(2, *bad, tail="-08")]
        photos.append(dict(photo(3, *bad), clipped="right"))
        groups = [dict(files=["1.png", "2.png"], reads=photos[0]["reads"])]
        evidence = resolve(photos, groups)
        for key in ("votes", "suffix_votes", "parts", "stack_scores"):
            self.assertEqual(evidence[key], {})
        for item in photos:
            item["review_reads"] = [dict(variant="小字复读", text="B-08", score=.99)]
        car = dict(observations=photos, fusion=groups, **evidence)
        self.assertIsNone(refine([car])[0]["report_id"])
        with self.assertRaises(ValueError):
            make_payload(bad)

    def test_out_of_range_noise_does_not_override_valid_evidence(self):
        photos = [photo(t, "B-06", tail="-06") for t in range(4)]
        photos[0]["reads"].append(dict(text="B-08", score=1.))
        photos.extend([photo(4, "B-00", tail="-00"), photo(5, "R-04", tail="-00")])
        fusion = [dict(files=["0.png", "1.png"], reads=[dict(text=t, score=.99)])
                  for t in ("B-08", "B-06")]
        original = deepcopy((photos, fusion))
        evidence = resolve(photos, fusion)
        self.assertEqual(evidence["votes"], {"B-06": 4})
        self.assertEqual(evidence["parts"], {"B-": 4, "-06": 4})
        self.assertEqual(evidence["suffix_votes"], {"-06": 4})
        self.assertEqual(evidence["stack_scores"], {"B-06": .99})
        car = dict(observations=photos, fusion=fusion, **evidence)
        self.assertEqual(refine([car])[0]["report_id"], "B-06")
        self.assertEqual((photos, fusion), original)

    def test_valid_conflict_and_unknown_vehicle_are_not_filled_in(self):
        self.assertIsNone(resolve([photo(1, "B-04"), photo(2, "B-05")], [])["sticker"])
        cars = [dict(observations=[photo(1, text), photo(2, text)])
                for text in ["B-01", "B-02", "B-03", "B-04", "B-05", "B-09"]]
        self.assertIsNone(refine(cars)[-1]["report_id"])

    def test_out_of_range_high_score_does_not_skip_next_ocr_variant(self):
        reader = Mock()
        reader._text.side_effect = [[("B-08", .999)], [], [], [], [("B-06", .91)]]
        with patch("perception.door_ocr.straighten", return_value=np.zeros((48, 160), np.uint8)):
            reads = reco_door(np.zeros((32, 80, 3), np.uint8), [10, 10, 36, 9], reader)
        self.assertEqual(reads[-1]["variant"], "压缩宽度")
        self.assertEqual(resolve([dict(time_s=1, reads=reads)], [])["votes"], {"B-06": 1})
