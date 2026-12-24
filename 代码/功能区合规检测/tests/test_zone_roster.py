"""逐车核号、按规则去重、缺号和多候选测试。"""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from .test_zone_numbers import sticker
from .test_zone_verdict import records
from zone_inventory import DRIFT_ISSUE, SHORT_TRACK_ISSUE, number_issue
from zone_numbers import NumberReader
from zone_roster import CODES, resolve_roster
from zone_verdict import evaluate, extension


def update(car, *codes):
    rows = []
    for n, code in enumerate(codes):
        rows.append(dict(time_s=1.+n*.4, sha256=f"{car['track_id']}-{n}", sticker_id=code,
                         xy=car["xy"], vehicle_type=car["vehicle_type"]))
    car.update(observations=rows, sticker_id=None, status="review", number_votes=0)
    car["issues"] = [number_issue(car)]


class RosterTests(unittest.TestCase):
    def setUp(self):
        self.entry, self.patrol = records()
        self.cars = self.patrol["vehicles"]

    def judge(self):
        return evaluate(self.entry, self.patrol)

    def test_out_of_range_cannot_win_or_veto(self):
        for wrong in ("C-00", "C-07", "C-08", "C-10", "D-01"):
            update(self.cars[0], wrong, wrong, wrong, "C-01", "C-01")
            result = self.judge()
            self.assertTrue(result["ready"], result["issues"])
            self.assertEqual(result["vehicles"][0]["number_counts"], {"C-01": 2})
            self.assertEqual(result["rules"][0]["sticker_ids"], ["C-01"])

    def test_same_frame_invalid_alternative_is_not_an_in_range_conflict(self):
        frame, box = sticker("C-06", size=(42, 14), door=True)
        reader = Mock()
        reader.recognizer.return_value = SimpleNamespace(
            txts=("C-08", "C-06"), scores=(.999, .979),
            word_results=[SimpleNamespace(confs=[.98]*4)]*2)
        number = NumberReader(reader, allowed=CODES).read(frame, dict(tags=[box], tag_kinds=["door"]))
        self.assertEqual(number["sticker_id"], "C-06")
        self.assertEqual(number["out_of_range"], ["C-08"])
        reader.recognizer.return_value.txts = ("C-08", "C-08")
        rejected = NumberReader(reader, allowed=CODES).read(frame, dict(tags=[box], tag_kinds=["door"]))
        self.assertIsNone(rejected["sticker_id"])
        self.assertEqual(rejected["char_min"], .98)
        self.assertEqual(rejected["out_of_range"], ["C-08"])

    def test_unscored_outlier_cannot_displace_independent_reads(self):
        update(self.cars[0], "C-01", "C-01", "C-02")
        result = self.judge()
        self.assertTrue(result["ready"], result["issues"])
        self.assertEqual(result["vehicles"][0]["number_source"], "ocr")
        self.assertEqual(result["vehicles"][0]["number_votes"], 2)
        self.assertIsNone(self.cars[0]["sticker_id"])

    def test_best_valid_frame_wins_even_when_another_car_has_that_id(self):
        car = self.cars[0]
        update(car, "C-01", "C-01", "C-02")
        for i, row in enumerate(car["observations"]):
            row.update(file=f"{i}.png", raw_text=row["sticker_id"], score=(.96, .95, .998)[i],
                       char_min=.96, number_box=[15, 20, 40, 12])
        for _ in range(2):
            car["observations"].reverse()
            result = self.judge()
            self.assertTrue(result["ready"], result["issues"])
            winner = result["vehicles"][0]
            self.assertEqual(winner["number_source"], "confidence")
            self.assertEqual(winner["number_scores"], {"C-01": .96, "C-02": .998})
            self.assertEqual(winner["number_votes"], 1)
            self.assertEqual(winner["duplicate_id"], "C-02")
            self.assertEqual(extension(result).function_zone_result.violations[0].sticker_ids, ["C-02"])
        car["observations"] = car["observations"][1:]
        for row, score in zip(car["observations"], (.91, .94)):
            row.update(score=score, char_min=.90)
        self.assertEqual(self.judge()["vehicles"][0]["sticker_id"], "C-02")
        car["observations"][0]["score"] = .94
        self.assertFalse(self.judge()["ready"])

    def test_missing_sixth_number_is_never_inferred_from_the_other_five(self):
        update(self.cars[0], None, None)
        self.cars[0].update(sticker_id="C-01", number_source="remaining")
        result = self.judge()
        self.assertFalse(result["ready"])
        self.assertTrue(result["warnings"])
        unknown = result["vehicles"][0]
        self.assertEqual(unknown["number_source"], "unread")
        self.assertEqual(unknown["number_votes"], 0)
        self.assertIsNone(unknown["sticker_id"])
        self.assertEqual(unknown["violations"], ["R07"])
        with self.assertRaises(ValueError):
            extension(result)

    def test_two_missing_and_nonunique_permutations_block(self):
        for options in ((None, None), ("C-01", "C-01", "C-02", "C-02")):
            update(self.cars[0], *options)
            update(self.cars[1], *options)
            self.assertFalse(self.judge()["ready"], options)

    def test_compliant_numbers_may_be_unknown_or_interchangeable(self):
        for options in ((None, None), ("C-02", "C-02", "C-03", "C-03")):
            for car in self.cars[1:3]:
                update(car, *options)
            result = self.judge()
            self.assertTrue(result["ready"], result["issues"])
            self.assertEqual(extension(result).function_zone_result.violations[0].sticker_ids, ["C-01"])
            for car in result["vehicles"][1:3]:
                self.assertEqual(car["number_source"], "not_required")
                self.assertIsNone(car["sticker_id"])
                self.assertEqual(car["violations"], [])
            # 复核已落盘的巡检结果仍须重新核对车型、规则和定位。
            copy = dict(self.patrol, vehicles=result["vehicles"])
            self.assertTrue(evaluate(self.entry, copy)["ready"])
            copy["vehicles"][1]["observations"] = []
            self.assertFalse(evaluate(self.entry, copy)["ready"])

    def test_missing_number_leaves_other_identified_violations_intact(self):
        entry, patrol = records("R01禁止蓝色轿车", "R02仅允许蓝色标识车辆")
        a, b = patrol["vehicles"][1:3]
        for car in (a, b):
            update(car, None, None)
        result = evaluate(entry, patrol)
        self.assertTrue(result["ready"], result["issues"])
        self.assertEqual([r["sticker_ids"] for r in result["rules"]], [["C-01"], ["C-01"]])
        for color in (None, "红色"):
            a["sticker_color"] = color
            partial = evaluate(entry, patrol)
            self.assertTrue(partial["ready"], partial["issues"])
            self.assertTrue(partial["warnings"])
            sent = extension(partial).function_zone_result.violations
            self.assertEqual([r.sticker_ids for r in sent], [["C-01"], ["C-01"]])
        a["sticker_color"] = "蓝色"
        a["issues"].append("位置变化较大")
        result = evaluate(entry, patrol)
        self.assertTrue(result["ready"], result["issues"])
        self.assertEqual(result["vehicles"][1]["tracking_warnings"], ["位置变化较大"])

    def test_tracking_warnings_do_not_veto_identified_violators(self):
        del self.cars[2:]
        a, b = self.cars
        a.update(status="review", issues=[DRIFT_ISSUE, SHORT_TRACK_ISSUE])
        update(b, None, None)
        b["issues"].append(DRIFT_ISSUE)
        result = self.judge()
        self.assertTrue(result["ready"], result["issues"])
        self.assertEqual(extension(result).function_zone_result.violations[0].sticker_ids, ["C-01"])
        self.assertEqual(result["vehicles"][0]["tracking_warnings"], a["issues"])
        self.assertEqual(result["vehicles"][1]["number_source"], "not_required")
        self.assertEqual(a["status"], "review")
        again = evaluate(self.entry, dict(self.patrol, vehicles=result["vehicles"]))
        self.assertTrue(again["ready"], again["issues"])
        self.assertEqual(again["vehicles"][1]["tracking_warnings"], [DRIFT_ISSUE])
        b.update(vehicle_type="小轿车", color="蓝色")
        partial = self.judge()
        self.assertTrue(partial["warnings"])
        self.assertEqual(extension(partial).function_zone_result.violations[0].sticker_ids, ["C-01"])
        update(b, "C-01", "C-01")
        b["issues"].append(DRIFT_ISSUE)
        result = self.judge()
        self.assertTrue(result["ready"], result["issues"])
        self.assertEqual(extension(result).function_zone_result.violations[0].sticker_ids, ["C-01"])

    def test_duplicate_between_compliant_and_violating_cars_does_not_block(self):
        for car in self.cars[1:3]:
            update(car, "C-02", "C-02")
            car["duplicate_id"] = "C-02"
            car["issues"] = [number_issue(car)]
        result = self.judge()
        self.assertTrue(result["ready"], result["issues"])
        self.assertEqual(extension(result).function_zone_result.violations[0].sticker_ids, ["C-01"])
        self.assertEqual([c["sticker_id"] for c in result["vehicles"][1:3]], ["C-02", "C-02"])
        self.cars[1].update(color="蓝色", vehicle_type="小轿车")
        result = self.judge()
        self.assertTrue(result["ready"], result["issues"])
        self.assertEqual(extension(result).function_zone_result.violations[0].sticker_ids, ["C-01", "C-02"])
        self.assertEqual(result["vehicles"][2]["violations"], [])

    def test_extension_cannot_drop_or_add_a_violation(self):
        for car in self.cars[1:3]:
            update(car, None, None)
        for wrong in ([], ["C-01", "C-02"]):
            result = self.judge()
            result["rules"][0]["sticker_ids"] = wrong
            with self.assertRaises(ValueError):
                extension(result)
        result = self.judge()
        result["rules"][0]["sticker_ids"] = ["C-01", "C-01"]
        self.assertEqual(extension(result).function_zone_result.violations[0].sticker_ids, ["C-01"])
        result["vehicles"][0]["sticker_id"] = None
        with self.assertRaises(ValueError):
            extension(result)
        result["vehicles"][0]["sticker_id"] = "C-05"
        result["rules"][0]["sticker_ids"] = ["C-05"]
        with self.assertRaises(ValueError):
            extension(result)

    def test_cross_view_needs_a_strong_anchor_and_independent_matching_image(self):
        # 锚点低于清晰单帧门槛，必须有另一机位的同号证据。
        update(self.cars[1], None, None)
        first = self.cars[0]
        update(first, "C-01", None)
        anchor, support = first["observations"]
        for i, row in enumerate((anchor, support)):
            row.update(file=f"{i}.png", camera_id=str(i), raw_text="C-01", score=.94 if not i else .92,
                       char_min=.91, number_box=(20, 24, 30, 9))
        result = self.judge()
        self.assertTrue(result["ready"], result["issues"])
        self.assertEqual(result["vehicles"][0]["number_source"], "cross_view")
        self.assertEqual(result["vehicles"][0]["number_votes"], 1)
        self.assertIsNone(support["sticker_id"])
        for change in (dict(file="0.png"), dict(sha256=anchor["sha256"]), dict(camera_id="0"),
                       dict(time_s=1.03), dict(score=.88), dict(char_min=.85), dict(raw_text="C-02"),
                       dict(raw_text="C-1"), dict(xy=[7., 7.]), dict(conflicts=["C-01", "C-03"])):
            first["observations"] = [anchor, dict(support, **change)]
            self.assertFalse(self.judge()["ready"], change)
        first["observations"] = [dict(anchor, sticker_id=None), support]
        self.assertFalse(self.judge()["ready"])

    def test_reporting_does_not_depend_on_the_number_of_compliant_cars(self):
        for size in range(1, 7):
            result = evaluate(self.entry, dict(self.patrol, vehicles=self.cars[:size]))
            self.assertTrue(result["ready"], result["issues"])
            self.assertEqual(extension(result).function_zone_result.violations[0].sticker_ids, ["C-01"])
        for n in range(7, 10):
            extra = dict(self.cars[-1], track_id=n, xy=[90., 4.*n])
            update(extra, None, None)
            self.cars.insert(0, extra)
            result = self.judge()
            self.assertTrue(result["ready"], result["issues"])
            self.assertEqual(len(result["vehicles"]), n)
            self.assertEqual(extension(result).function_zone_result.violations[0].sticker_ids, ["C-01"])

    def test_extra_track_sharing_number_or_missing_number_does_not_block(self):
        extra = dict(self.cars[0], track_id=7, xy=[90., 10.])
        self.cars.append(extra)
        result = self.judge()
        self.assertTrue(result["ready"], result["issues"])
        self.assertEqual(len(result["vehicles"]), 7)
        self.assertEqual(extension(result).function_zone_result.violations[0].sticker_ids, ["C-01"])
        update(extra, None, None)
        result = self.judge()
        self.assertEqual(len(result["vehicles"]), 7)
        self.assertEqual(result["vehicles"][-1]["number_source"], "unread")
        self.assertEqual(extension(result).function_zone_result.violations[0].sticker_ids, ["C-01"])

    def test_repeated_labels_cannot_fill_in_a_different_violators_number(self):
        update(self.cars[0], None, None)
        update(self.cars[1], "C-03", "C-03")
        result = self.judge()
        self.assertFalse(result["ready"])
        with self.assertRaises(ValueError):
            extension(result)

    def test_close_positions_do_not_veto_independent_violator_ids(self):
        a, b, c = self.cars[:3]
        b.update(vehicle_type="小轿车", color="蓝色")
        c["xy"] = a["xy"]
        for x in (5., 6.42, 7.24):
            b["xy"] = [x, 7.]
            result = self.judge()
            self.assertTrue(result["ready"], result["issues"])
            self.assertEqual(extension(result).function_zone_result.violations[0].sticker_ids,
                             ["C-01", "C-02"])
        # 位置接近时不猜号。已有可靠的同号证据时，按规则去重。
        update(b, None, None)
        result = self.judge()
        self.assertTrue(result["warnings"])
        self.assertEqual(extension(result).function_zone_result.violations[0].sticker_ids, ["C-01"])
        update(b, "C-01", "C-01")
        result = self.judge()
        self.assertTrue(result["ready"], result["issues"])
        self.assertEqual(extension(result).function_zone_result.violations[0].sticker_ids, ["C-01"])

    def test_ambiguous_compliant_labels_cannot_consume_violation_codes(self):
        for car in self.cars[1:]:
            update(car, "C-01", "C-01", "C-02", "C-02")
        result = self.judge()
        self.assertTrue(result["ready"], result["issues"])
        self.assertEqual(extension(result).function_zone_result.violations[0].sticker_ids, ["C-01"])
        self.assertTrue(all(c["sticker_id"] is None for c in result["vehicles"][1:]))

    def test_incomplete_roster_never_guesses_the_missing_violator(self):
        self.cars.pop()
        for codes in ((None, None), ("C-01", None), ("C-01", "C-01", "C-06", "C-06")):
            update(self.cars[0], *codes)
            result = self.judge()
            self.assertFalse(result["ready"])
            with self.assertRaises(ValueError):
                extension(result)

    def test_clear_single_read_requires_complete_label_and_verified_location(self):
        del self.cars[1:]
        car = self.cars[0]
        update(car, "C-01", None)
        read, other = car["observations"]
        read.update(file="frames/00001_00.png", score=.985, char_min=.96, raw_text="C-01",
                    number_box=[11, 24, 42, 12])
        result = self.judge()
        self.assertTrue(result["ready"], result["issues"])
        self.assertEqual(result["vehicles"][0]["number_source"], "clear_read")
        self.assertEqual(result["vehicles"][0]["number_votes"], 1)
        car["observations"] = [dict(read, score=.95, char_min=.90, number_box=[11, 24, 20, 6])]
        self.assertTrue(self.judge()["ready"])
        for change in (dict(score=.92), dict(char_min=.89), dict(number_box=[11, 24, 19, 5]),
                       dict(raw_text="C-1"), dict(xy=[18., 22.]), dict(file=None)):
            car["observations"] = [dict(read, **change), other]
            self.assertFalse(self.judge()["ready"], change)
        for change in (dict(raw_text="C-03"), dict(conflicts=["C-01", "C-02"]),
                       dict(number_only=True), dict(sha256=read["sha256"])):
            car["observations"] = [read, dict(other, **change)]
            self.assertEqual(self.judge()["vehicles"][0]["sticker_id"], "C-01", change)

    def test_location_appearance_and_stops_cannot_be_repaired_by_number(self):
        update(self.cars[0], None, None)
        self.cars[0]["issues"].append("车型待核")
        self.assertFalse(self.judge()["ready"])
        self.cars[0]["issues"].pop()
        self.patrol["completed"] = False
        self.assertFalse(self.judge()["ready"])
        self.assertIsNone(self.judge()["vehicles"][0]["sticker_id"])

    def test_four_different_permutations_are_independent_of_track_order(self):
        for step in (0, 1, 2, 5):
            ids = CODES[step:]+CODES[:step]
            for i, code in enumerate(ids):
                update(self.cars[i], code, code)
            result, issue = resolve_roster(list(reversed(self.cars)), "east")
            self.assertIsNone(issue)
            self.assertEqual([c["sticker_id"] for c in result], list(reversed(ids)))
            self.assertEqual(self.judge()["rules"][0]["sticker_ids"], [ids[0]])
