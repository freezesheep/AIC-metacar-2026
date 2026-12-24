"""违规条件组合、证据约束和原始巡检目录离线验收。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import zone_verdict
from zone_data import PATROLS, ROOT, read_json
from zone_rules import parse_rules
from zone_verdict import evaluate, extension, judge_recording, violates


def vehicle(code="C-01", **changes):
    row = dict(sticker_id=code, status="confirmed", track_id=1, region_id="east",
               vehicle_type="小轿车", color="蓝色", sticker_color="红色", xy=[5., 7.],
               observations=[dict(sticker_id=code, time_s=t, sha256=str(t)) for t in (1., 2.)])
    return dict(row, **changes)


def records(*lines) -> tuple[dict, dict]:
    rules = parse_rules(list(lines) or ["R07禁止蓝色小轿车"])["rules"]
    common = dict(source="round", region_id="east", rules=rules)
    entry = dict(common, scene="模拟功能区", status="consistent", approach_completed=True)
    others = [vehicle(f"C-{i:02d}", track_id=i, xy=[5., 7.+4*i], color="白色",
                      vehicle_type="货车", sticker_color="蓝色") for i in range(2, 7)]
    patrol = dict(common, completed=True, vehicles=[vehicle(), *others],
                  regions=[dict(type=2, id=z) for z in ("east", "west")])
    return entry, patrol


class ConditionsTests(unittest.TestCase):
    def test_match_all_conditions_both_directions(self):
        for wording, positive in [("禁止", True), ("仅允许", False)]:
            rule, = parse_rules([f"R21{wording}蓝色轿车"])["rules"]
            self.assertIs(violates(rule, vehicle()), positive)
            self.assertIs(violates(rule, vehicle(color="红色")), not positive)
            self.assertIs(violates(rule, vehicle(vehicle_type="三轮车", color=None)), not positive)
            self.assertIsNone(violates(rule, vehicle(color=None)))

    def test_sticker_is_not_body_paint(self):
        entry, patrol = records("R03禁止蓝色标识车辆")
        self.assertEqual(evaluate(entry, patrol)["vehicles"][0]["violations"], [])
        entry, patrol = records("R04仅允许蓝色标识车辆")
        result = evaluate(entry, patrol)
        self.assertTrue(result["ready"])
        self.assertEqual(result["vehicles"][0]["violations"], ["R04"])
        patrol["vehicles"][0]["sticker_color"] = None
        self.assertFalse(evaluate(entry, patrol)["ready"])

    def test_unobserved_power_source(self):
        rule, = parse_rules(["R08禁止电动三轮车"])["rules"]
        self.assertIsNone(violates(rule, vehicle(vehicle_type="三轮车")))

    def test_per_rule_dedup_and_region_filter(self):
        entry, patrol = records("R09禁止小轿车", "R15禁止红色标识车辆")
        patrol["vehicles"] += [vehicle(), vehicle("X-04", region_id="west")]
        result = evaluate(entry, patrol)
        self.assertTrue(result["ready"])
        self.assertEqual(result["vehicles"][0]["violations"], ["R09", "R15"])
        self.assertEqual([r["sticker_ids"] for r in result["rules"]], [["C-01"], ["C-01"]])

    def test_clear_rule_retains_empty_group(self):
        entry, patrol = records("R16禁止三轮车")
        result = evaluate(entry, patrol)
        self.assertEqual(extension(result).function_zone_result.violations[0].sticker_ids, [])
        patrol["vehicles"].clear()
        with self.assertRaises(ValueError):
            extension(evaluate(entry, patrol))

    def test_inconsistent_inputs_block_all_groups(self):
        entry, patrol = records()
        for update in [dict(source="other"), dict(completed=False), dict(region_id="west"),
                       dict(preview=True), dict(rules=[]), dict(regions=[]),
                       dict(vehicles=[vehicle(), vehicle(xy=[24., float("nan")])]),
                       dict(vehicles=[vehicle(region_id=None)]), dict(vehicles=[vehicle(status="review")])]:
            with self.subTest(update=update):
                self.assertFalse(evaluate(entry, dict(patrol, **update))["ready"])
        for update in [dict(status="review"), dict(approach_completed=False)]:
            self.assertFalse(evaluate(dict(entry, **update), patrol)["ready"])
        entry["rules"].append(entry["rules"][0])
        self.assertFalse(evaluate(entry, patrol)["ready"])

    def test_code_needs_distinct_consistent_evidence(self):
        for update in [dict(time_s=1.05), dict(time_s=None), dict(sha256="1.0"),
                       dict(sha256=None), dict(sticker_id="B-11")]:
            entry, patrol = records()
            patrol["vehicles"][0]["observations"][1].update(update)
            with self.subTest(update=update):
                self.assertFalse(evaluate(entry, patrol)["ready"])

    def test_same_id_reported_once_per_matching_rule_across_separate_tracks(self):
        entry, patrol = records("R09禁止小轿车", "R15禁止红色标识车辆")
        patrol["vehicles"] = [vehicle(), vehicle(track_id=7, xy=[24., 5.]),
                              vehicle(track_id=8, vehicle_type="三轮车", xy=[31., 4.])]
        result = evaluate(entry, patrol)
        self.assertTrue(result["ready"], result["issues"])
        self.assertEqual([r["sticker_ids"] for r in result["rules"]], [["C-01"], ["C-01"]])
        self.assertEqual([r.sticker_ids for r in extension(result).function_zone_result.violations],
                         [["C-01"], ["C-01"]])
        self.assertEqual(result["vehicles"][2]["violations"], ["R15"])


RUN = PATROLS / "20261219_011346_566993"
SILVER_HANDOFF = ROOT / "submissions/20261219_183746_961307"


@unittest.skipUnless((SILVER_HANDOFF/"patrol.json").is_file(), "需要场景三原始银车断轨记录")
class SilverReviewTests(unittest.TestCase):
    def test_original_patrol_needs_motion_evidence_for_each_frame(self):
        entry = read_json(SILVER_HANDOFF/"rules.json")
        patrol = read_json(SILVER_HANDOFF/"patrol.json")
        self.assertFalse(evaluate(entry, dict(patrol, moving_excluded=[]))["ready"])
        partial = [r for r in patrol["moving_excluded"] if r["camera_id"] != "2"]
        self.assertFalse(evaluate(entry, dict(patrol, moving_excluded=partial))["ready"])
        with tempfile.TemporaryDirectory() as folder:
            result = judge_recording(SILVER_HANDOFF, Path(folder))
        self.assertTrue(result["ready"], result["issues"])
        check, = result["silver_rechecked"]
        self.assertEqual(check["track_id"], 16)
        self.assertEqual(len(check["matches"]), 6)
        self.assertEqual([r["sticker_ids"] for r in result["rules"]], [["C-01", "C-03", "C-04"], ["C-02"]])

    def test_missing_silver_source_image_does_not_authorize_exclusion(self):
        verified = zone_verdict._verified

        def damaged(path, row):
            return row["file"] != "frames/00117_00.png" and verified(path, row)

        with tempfile.TemporaryDirectory() as folder, patch.object(zone_verdict, "_verified", side_effect=damaged):
            result = judge_recording(SILVER_HANDOFF, Path(folder))
            self.assertFalse(result["ready"])
            self.assertIn("跟踪 16 的银车复核原图校验失败", result["issues"])
            self.assertFalse((Path(folder)/"payload.json").exists())


@unittest.skipUnless((RUN/"patrol.json").is_file(), "需本机第四轮巡检原图")
class FieldVerdictTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name)

    def test_recorded_fourth_patrol(self):
        result = judge_recording(RUN, self.output)
        self.assertTrue(result["ready"], result["issues"])
        self.assertEqual(result["delivery"], "offline")
        cars = {c["sticker_id"]: c for c in result["vehicles"]}
        self.assertEqual({k: v["number_votes"] for k, v in cars.items()},
                         {"C-01": 15, "C-02": 2, "C-03": 4, "C-04": 12, "C-05": 8, "C-06": 3})
        self.assertEqual(cars["C-05"]["violations"], [])
        self.assertEqual(read_json(self.output/"payload.json")["FunctionZoneResult"]["violations"],
                         [{"ruleCode": "R01", "stickerIds": ["C-02", "C-03", "C-04", "C-06"]},
                          {"ruleCode": "R02", "stickerIds": ["C-01"]}])

    def test_rejects_missing_board_and_corrupt_number_evidence(self):
        def damaged(path):
            data = read_json(path)
            if path.name == "rules.json":
                data["views"] = []
            if path.name == "patrol.json":
                row = next(r for r in data["vehicles"][0]["observations"] if r.get("sticker_id"))
                row["sha256"] = "0"*64
            return data

        with patch.object(zone_verdict, read_json.__name__, side_effect=damaged):
            result = judge_recording(RUN, self.output)
        self.assertFalse(result["ready"])
        self.assertGreaterEqual(len(result["issues"]), 2)
        self.assertFalse((self.output/"payload.json").exists())
