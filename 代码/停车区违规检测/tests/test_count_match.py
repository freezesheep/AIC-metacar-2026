"""名单补齐只使用本轮证据，完全离线验证数量、去重和猜选标记。"""
from copy import deepcopy
import json
from unittest import TestCase

import config
from detection.result import complete_ids, make_payload


def photo(t, code, score=.65, variant="原图"):
    return dict(time_s=t, file=f"{t}.png", reads=[dict(text=code, score=score, variant=variant)])


def car(i, *photos, code=None, status="violation"):
    return dict(mark=f"T{i}", status=status, report_id=code, center=[4*i, 0.], zone="禁停区",
                footprint_source="silhouettes", votes={}, stack_scores={}, observations=photos)


class CountMatchTest(TestCase):
    stats = dict(bad_images=0, cameras={str(i): 12 for i in range(4)})

    def test_zero_direct_and_strict_exclusion(self):
        self.assertEqual(complete_ids([], self.stats), ([], None, None))
        self.assertEqual(complete_ids([car(1, status="uncertain")], self.stats), ([], None, None))
        self.assertEqual(complete_ids([car(1, code="B-06")], self.stats), (["B-06"], None, None))
        cars = [car(1, code="B-02", status="normal"), car(2, code="B-03"),
                car(3, code="B-05", status="uncertain"), car(4), car(5), car(6)]
        ids, proof, fallback = complete_ids(cars, self.stats)
        self.assertEqual(ids, ["B-01", "B-03", "B-04", "B-06"])
        self.assertEqual(proof["inferred_ids"], ["B-01", "B-04", "B-06"])
        self.assertIsNone(fallback)

    def test_no_evidence_returns_one_unique_valid_id_per_violation(self):
        for count in range(1, 9):
            cars = [car(i) for i in range(count)]
            ids, proof, fallback = complete_ids(cars, self.stats)
            self.assertEqual(ids, sorted(config.STICKER_IDS)[:count])
            self.assertIsNone(proof)
            self.assertEqual(fallback["guessed_ids"], ids)
            self.assertEqual(fallback["violation_count"], count)
            self.assertEqual(list(make_payload(ids).parking_result.violating_sticker_ids), ids)
            json.dumps(fallback, allow_nan=False)

    def test_global_assignment_and_no_rewrite(self):
        cars = [car(1, photo(1, "B-03", .65), photo(2, "B-06", .6)),
                car(2, photo(3, "B-03", .56)), car(3, code="B-05")]
        before = deepcopy(cars)
        for group in (cars, cars[::-1]):
            ids, _, info = complete_ids(group, self.stats)
            self.assertEqual(ids, ["B-03", "B-05", "B-06"])
            self.assertEqual(info["direct_ids"], ["B-05"])
            self.assertEqual(info["added_ids"], ["B-03", "B-06"])
            self.assertEqual(info["guessed_ids"], [])
            self.assertEqual({r["mark"]: r["code"] for r in info["choices"]},
                             {"T1": "B-06", "T2": "B-03"})
        self.assertEqual(cars, before)

    def test_reserve_confirmed_and_consider_unconfirmed_parking_ids(self):
        cars = [car(1, photo(1, "B-01"), photo(2, "B-02"), photo(3, "B-03"), photo(4, "B-04", .4)),
                car(2, code="B-01", status="normal"), car(3, code="B-02", status="uncertain"),
                car(4, photo(5, "B-03", .9), status="normal")]
        self.assertEqual(complete_ids(cars, self.stats)[0], ["B-04"])

    def test_independent_times_files_and_exact_tail_only(self):
        same = photo(1, "B-04", .7)
        same["review_reads"] = same["reads"] * 3
        item = car(1, same, dict(same, file="other.png"), dict(same, time_s=2),
                   photo(3, "B-06", .37), photo(4, "-06", .9, "尾部"),
                   photo(5, "8-05", .99), photo(6, "B-07", .99), photo(7, "03", .99, "尾部"),
                   dict(photo(8, "B-03", 1.), clipped="right"))
        ids, _, info = complete_ids([item], self.stats)
        self.assertEqual(ids, ["B-06"])
        self.assertEqual(info["choices"][0]["weights"], {"B-04": .7, "B-06": .82})
        self.assertEqual(info["guessed_ids"], [])

    def test_duplicates_invalid_and_ambiguous_codes(self):
        cars = [car(1, code="B-02"), car(2, photo(1, "B-04"), code="B-02"),
                car(3, photo(2, "B-09"), code="B-09")]
        ids, _, info = complete_ids(cars, self.stats)
        self.assertEqual(ids, ["B-01", "B-02", "B-04"])
        self.assertEqual(info["guessed_ids"], ["B-01"])
        item = car(1, photo(1, "B-03"), photo(2, "B-05"))
        ids, _, info = complete_ids([item], self.stats)
        self.assertEqual(ids, ["B-03"])
        self.assertEqual(info["guessed_ids"], ["B-03"])
