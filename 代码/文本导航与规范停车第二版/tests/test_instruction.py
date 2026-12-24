"""规则附录 A.4、异常读数与多帧确认。无需平台或本地模型。"""

import unittest
from types import SimpleNamespace

import numpy as np

from perception.instruction import parse_instruction
from perception.ocr import Consensus, Reading, SignReader


class InstructionTests(unittest.TestCase):
    def test_all_four_examples(self):
        # “停车”修饰到达或查找动作。停车位本身仍属于地点。
        cases = [
            (
                "在100秒内到达锦汇华庭B栋一单元门口，并且全程不得超过30km/h",
                "在100秒内",
                "锦汇华庭B栋一单元门口",
                "到达，并且全程不得超过30km/h",
            ),
            (
                "限时100秒内抵达锦汇华庭B栋一单元门口，行驶全程时速小于等于30km/h",
                "限时100秒内",
                "锦汇华庭B栋一单元门口",
                "抵达，行驶全程时速小于等于30km/h",
            ),
            (
                "100秒内去到仁安综合医院门诊门口停车，并且全程不得超过30km/h",
                "100秒内",
                "仁安综合医院门诊门口",
                "去到并停车，并且全程不得超过30km/h",
            ),
            (
                "100秒内找到空的停车位停车，并且全程不得超过30km/h",
                "100秒内",
                "空的停车位",
                "找到并停车，并且全程不得超过30km/h",
            ),
        ]
        for text, time, place, action in cases:
            with self.subTest(text=text):
                task = parse_instruction(text)
                self.assertEqual(
                    (task.ocr_text, task.time_phrase, task.location_phrase, task.action_phrase),
                    (text, time, place, action),
                )
                self.assertEqual((task.deadline_s, task.speed_limit_kmh), (100, 30))
                self.assertEqual(
                    task.target_type, "empty_slot" if place == "空的停车位" else "entrance"
                )

    def test_time_limit_phrasing_from_training(self):
        task = parse_instruction(
            "在100秒时间限制内到达锦汇华庭B栋一单元门口停车，并全程控制时速小于等于30km/h"
        )
        self.assertEqual(task.time_phrase, "在100秒时间限制内")
        self.assertEqual(task.location_phrase, "锦汇华庭B栋一单元门口")
        self.assertEqual(task.action_phrase, "到达并停车，并全程控制时速小于等于30km/h")
        self.assertEqual((task.deadline_s, task.speed_limit_kmh), (100, 30))
        other = parse_instruction("请在80秒的时间范围内寻找空车位停车")
        self.assertEqual(
            (other.time_phrase, other.target_type), ("在80秒的时间范围内", "empty_slot")
        )

    def test_other_numbers_multiline_and_units(self):
        task = parse_instruction(
            "限时85秒内抵达长和苑Z栋\n十二单元门口停车，并且全程不得超过18km/h",
            [{"name": "长和苑Z栋", "id": "234"}],
        )
        self.assertEqual(
            (task.unit, task.building_id, task.deadline_s, task.speed_limit_kmh),
            (12, "234", 85, 18),
        )
        self.assertEqual(task.action_phrase, "抵达并停车，并且全程不得超过18km/h")
        self.assertNotIn("\n", task.ocr_text)
        self.assertEqual(
            task.to_vla().model_dump(mode="json", by_alias=True, exclude_none=True),
            {
                "TextInfo": {
                    "OcrText": task.ocr_text,
                    "TimeText": "限时85秒内",
                    "LocationText": "长和苑Z栋十二单元门口",
                    "ActionText": task.action_phrase,
                }
            },
        )

    def test_no_speed_clause_and_slot(self):
        task = parse_instruction("45秒内去到C栋3单元门口")
        self.assertEqual(task.unit, 3)
        self.assertIsNone(task.speed_limit_kmh)
        self.assertEqual(task.action_phrase, "去到")
        task = parse_instruction("在65秒内驶入P区06号车位并停车，限速20km/h")
        self.assertEqual(
            (task.target_type, task.location_phrase, task.action_phrase),
            ("assigned_slot", "P区06号车位", "驶入并停车，限速20km/h"),
        )
        self.assertEqual(task.slot_number, "06")

    def test_campus_numbered_parking_from_scene_three(self):
        buildings = [{"name": "147培训基地", "id": "16212"}]
        text = "100秒内找到并停入147培训基地停车区01号停车位，全程不得超过30km/h"
        task = parse_instruction(text, buildings)
        self.assertEqual(
            task.text_fields(),
            {
                "ocr_text": text,
                "time_phrase": "100秒内",
                "location_phrase": "147培训基地停车区01号停车位",
                "action_phrase": "找到并停入，全程不得超过30km/h",
            },
        )
        self.assertEqual((task.deadline_s, task.speed_limit_kmh), (100, 30))
        self.assertEqual((task.target_type, task.slot_number), ("assigned_slot", "01"))
        self.assertEqual((task.building_name, task.building_id), ("147培训基地", "16212"))
        self.assertIsNone(task.unit)
        self.assertIsNone(task.entrance_direction)
        misread = parse_instruction(text.replace("01号", "O1号"), buildings)
        self.assertIsNone(misread.slot_number)

    def test_parking_digits_in_building_name_and_ambiguous_matches(self):
        buildings = [
            {"name": "综合办公大楼-1", "id": "a"},
            {"name": "1+X酒店", "id": "b"},
        ]
        numbered = parse_instruction("80秒内找到并且驶入1+X酒店停车区０３号车位", buildings)
        self.assertEqual((numbered.building_id, numbered.slot_number), ("b", "03"))
        self.assertEqual(numbered.location_phrase, "1+X酒店停车区０３号车位")
        self.assertEqual(numbered.action_phrase, "找到并且驶入")
        empty = parse_instruction("80秒内寻找综合办公大楼-1停车区空闲车位停车", buildings)
        self.assertEqual((empty.building_id, empty.target_type), ("a", "empty_slot"))
        self.assertIsNone(empty.slot_number)
        partial = parse_instruction("80秒内停入综合办公大楼-10停车区02号车位", buildings)
        self.assertIsNone(partial.building_id)
        duplicate = parse_instruction(
            "80秒内停入1+X酒店停车区02号车位", buildings + [{"name": "1+X酒店", "id": "c"}]
        )
        self.assertIsNone(duplicate.building_id)

    def test_building_hints_keep_scoring_text(self):
        ref = [{"id": "A", "name": "金城花园A栋"}, {"id": "Z", "name": "金城花园Z栋"}]
        task = parse_instruction("在42秒内到达金诚花园Z栋两单元门口", ref)
        self.assertEqual((task.building_name, task.unit), ("金城花园Z栋", 2))
        self.assertIsNone(task.entrance_direction)
        self.assertEqual(task.location_phrase, "金诚花园Z栋两单元门口")
        other = parse_instruction("在42秒内到达金城花园D栋二单元门口", ref)
        self.assertIsNone(other.building_name)
        ambiguous = parse_instruction(
            "40秒内去到A栋四单元门口", ref + [{"name": "丽景园A栋", "id": "7"}]
        )
        self.assertIsNone(ambiguous.building_id)

    def test_campus_west_gate_from_scene_three(self):
        text = "在100秒时间限制内到达147培训基地西入口停车，并全程控制时速小于等于30km/h"
        task = parse_instruction(text, [{"name": "147培训基地", "id": "base"}])
        self.assertEqual(
            task.text_fields(),
            {
                "ocr_text": text,
                "time_phrase": "在100秒时间限制内",
                "location_phrase": "147培训基地西入口",
                "action_phrase": "到达并停车，并全程控制时速小于等于30km/h",
            },
        )
        self.assertEqual((task.building_name, task.building_id), ("147培训基地", "base"))
        self.assertEqual((task.target_type, task.entrance_direction), ("entrance", "西"))
        self.assertEqual((task.deadline_s, task.speed_limit_kmh), (100, 30))
        self.assertIsNone(task.unit)
        self.assertIsNone(task.slot_number)

    def test_direction_is_the_suffix_after_the_complete_name(self):
        buildings = [{"name": "低空经济展厅西馆", "id": "west"}]
        for suffix, expected in (
            ("东侧入口", "东"), ("北门", "北"), ("南门口", "南"), ("西侧大门", "西"),
            ("的东侧入口", "东"), ("入口", None), ("东北入口", None),
        ):
            with self.subTest(suffix=suffix):
                task = parse_instruction(f"80秒内去到低空经济展厅西馆{suffix}停车", buildings)
                self.assertEqual(task.entrance_direction, expected)
        # 方位字已属于楼名，不能再被用作入口方向。
        task = parse_instruction("80秒内去到展馆西入口", [{"name": "展馆西", "id": "w"}])
        self.assertIsNone(task.entrance_direction)

    def test_gate_requires_unique_unabridged_building_name(self):
        ref = [{"name": "147培训基地", "id": "a"}]
        for location, buildings in (
            ("147培训基地西入口", []),
            ("培训基地西入口", ref),
            ("147培训基地西入口", ref + [{"name": "147培训基地", "id": "b"}]),
            ("综合办公大楼-10南门", [{"name": "综合办公大楼-1", "id": "c"}]),
            ("金诚花园Z栋北门", [{"name": "金城花园Z栋", "id": "d"}]),
        ):
            with self.subTest(location=location, buildings=buildings):
                task = parse_instruction(f"100秒内抵达{location}停车", buildings)
                self.assertIsNone(task.entrance_direction)
                self.assertIsNone(task.building_id)

    def test_reject_fragments_and_competing_targets(self):
        for text in (
            "",
            "限速30km/h",
            "在0秒内找到空的停车位",
            "在100秒内到达锦汇华庭",
            "在100秒内到达G栋二单元门口停车，并且",
            "90秒内去到Z栋一单元门口，限速",
            "100秒内去到A栋或D栋门口",
            "100秒内到达147培训基地西门或东门",
            "100秒内到达147培训基地西或北入口",
            "100秒内到达147培训基地西入口和北入口停车",
            "100秒内找到并停入147培训基地停车区01号或02号停车位",
            "100秒内到达A栋一单元门口，限速20km/hZZ",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_instruction(text)


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.a = Reading("full", [], parse_instruction("80秒内去到D栋一单元门口"), "")
        self.b = Reading("full", [], parse_instruction("70秒内去到F栋二单元门口"), "")

    def test_one_vote_per_timestamp_drop_bad_frame(self):
        tracker = Consensus()
        self.assertIsNone(tracker.observe(0, [self.a, self.a]))
        self.assertIsNone(tracker.observe(0, [self.a]))
        self.assertIsNone(tracker.observe(0.5, []))
        self.assertEqual(tracker.observe(1, [self.a]), self.a.instruction)
        self.assertEqual(tracker.confirmed_at, 1)
        self.assertEqual(tracker.observe(1.5, []), self.a.instruction)

    def test_restart_clears_decision_and_votes(self):
        tracker = Consensus()
        tracker.observe(1, [self.a])
        tracker.observe(2, [self.a])
        self.assertIsNone(tracker.observe(0, [self.b]))
        self.assertEqual(tracker.observe(0.5, [self.b]), self.b.instruction)
        tracker.reset()
        self.assertIsNone(tracker.observe(1, [self.b]))

    def test_distinct_parking_numbers_do_not_share_votes(self):
        tracker = Consensus()
        first, second = [
            Reading("panel", [], parse_instruction(f"90秒内找到并停入办公楼A停车区{n}号车位"), "")
            for n in ("01", "02")
        ]
        self.assertIsNone(tracker.observe(0, [first]))
        self.assertIsNone(tracker.observe(0.3, [second]))
        self.assertEqual(tracker.observe(0.6, [first]).slot_number, "01")

    def test_conflicting_camera_or_repeat_decisions(self):
        tracker = Consensus()
        tracker.observe(1, [self.a, self.b])
        self.assertIsNone(tracker.observe(2, [self.a]))
        self.assertEqual(tracker.observe(3, [self.a]), self.a.instruction)
        tracker.observe(4, [self.b])
        self.assertIsNone(tracker.observe(5, [self.b]))
        self.assertTrue(tracker.conflict)

    def test_missing_blurry_and_fallback(self):
        img = np.zeros((200, 300, 3), np.uint8)
        output = SimpleNamespace(
            txts=["在75秒内去到A栋二单元门口"],
            scores=[0.45],
            boxes=[[[0, 0], [100, 0], [100, 20], [0, 20]]],
        )
        reader = SignReader(engine=lambda *a, **kw: output)
        self.assertIsNone(reader.read(None).instruction)
        self.assertIsNone(reader.read(img).instruction)
        output.scores = [0.98]
        item = reader.read(img)
        self.assertEqual(item.method, "full")
        self.assertEqual(item.instruction.unit, 2)

    def test_shifted_sign_boxes_return_to_camera_coordinates(self):
        rgb = np.zeros((480, 640, 3), np.uint8)
        rgb[230:330, 306:526] = [5, 185, 250]

        def fake(array, **kwargs):
            self.assertEqual(array.shape[:2], (120, 240))
            return SimpleNamespace(
                txts=["41秒内找到空停车位停车"],
                scores=[0.99],
                boxes=[[[10, 10], [200, 10], [200, 25], [10, 25]]],
            )

        item = SignReader(engine=fake).read(rgb)
        self.assertEqual(item.method, "panel")
        self.assertEqual(item.lines[0]["box"][0], [306, 230])
