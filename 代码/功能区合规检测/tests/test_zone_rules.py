"""仅用构造的文字测试规则解析，无需相机、OCR 模型或平台。"""
import unittest

from zone_rules import parse_rules


class RuleTests(unittest.TestCase):
    def test_color_and_vehicle_are_joint_conditions(self):
        lines = ["R01 不允许蓝色小轿车", "R02 禁止三轮车"]
        self.assertEqual(parse_rules(lines), {
            "rules": [
                dict(rule_code="R01", mode="forbid", color="蓝色", color_source="vehicle", vehicle_type="小轿车",
                     raw_text=lines[0]),
                dict(rule_code="R02", mode="forbid", color=None, color_source=None, vehicle_type="三轮车",
                     raw_text=lines[1]),
            ],
            "unresolved": [],
        })

    def test_sentence_order_and_polarity(self):
        for body, mode, color, source, car in [
            ("本区域仅允许贴蓝色标识的车辆停放。", "only_allow", "蓝色", "sticker", None),
            ("禁止蓝色标识", "forbid", "蓝色", "sticker", None),
            ("三轮车不得停入本区域。", "forbid", None, None, "三轮车"),
            ("本区域内禁止停放红色的轿车", "forbid", "红色", "vehicle", "轿车"),
            ("只允许带有白色贴纸的车辆进入", "only_allow", "白色", "sticker", None),
            ("仅限黄色车辆", "only_allow", "黄色", "vehicle", None),
            ("小汽车禁止在此区域停车", "forbid", None, None, "小汽车"),
            ("三轮车禁停", "forbid", None, None, "三轮车"),
            ("只允许货车驶入", "only_allow", None, None, "货车"),
        ]:
            with self.subTest(body=body):
                line = "R17：" + body
                self.assertEqual(parse_rules([line]), {
                    "rules": [dict(rule_code="R17", mode=mode, color=color, color_source=source,
                                   vehicle_type=car, raw_text=line)], "unresolved": [],
                })

    def test_multi_box_and_multiple_codes_in_one_box(self):
        lines = ["【ｒ ０８】", "仅 允 许", "贴 绿 色 标 识 的 车 辆 停 放。",
                 "R09：禁止三轮车；R10 禁止蓝色卡车\nＲ１１禁止摩托车"]
        result = parse_rules(lines)
        self.assertEqual(result["unresolved"], [])
        rules = result["rules"]
        self.assertEqual([r["rule_code"] for r in rules], ["R08", "R09", "R10", "R11"])
        self.assertEqual(rules[0]["raw_text"], "\n".join(lines[:3]))
        self.assertEqual(rules[0]["color"], "绿色")
        self.assertEqual(rules[-1]["vehicle_type"], "摩托车")

    def test_no_guessing_when_ocr_is_ambiguous(self):
        bad = ["801 不允许建些小新车", "102 禁止三抢车", "RO1禁止三轮车", "17532禁止三轮车",
               "禁止三轮车", "R02颁止三抢车", "R01 允许蓝色车辆", "R03 禁止非蓝色车辆",
               "R04禁止", "R05 仅限车辆", "R06 仅允许蓝色", "R07 仅允许贴有蓝色标识的",
               "R08 不禁止三轮车", "R09 禁止蓝色和红色小轿车", "R10禁止三轮车，周日除外"]
        self.assertEqual(parse_rules(bad), {"rules": [], "unresolved": bad})
        self.assertEqual(parse_rules(["", "  "]), {"rules": [], "unresolved": []})

    def test_split_subject_does_not_change_scope(self):
        result = parse_rules(["R12 禁止蓝色标识", "的三轮车停放"])
        self.assertEqual(result["unresolved"], [])
        self.assertEqual(result["rules"][0]["vehicle_type"], "三轮车")
        self.assertEqual(result["rules"][0]["color"], "蓝色")
        for partial in ("的特种车", "或红色小轿车", "周日除外"):
            lines = ["R12 禁止蓝色标识", partial]
            self.assertEqual(parse_rules(lines), {"rules": [], "unresolved": lines})

    def test_duplicates_and_conflicts(self):
        ok = "R99 仅允许蓝色标识"
        conflicts = ["R05 禁止白色小轿车", "R05 禁止黑色小轿车",
                     "R06 禁止三轮车", "R07 只允许三轮车", "R08 禁止红色车辆", "R08 禁止"]
        data = parse_rules([ok, "R99：仅允许蓝色标识", *conflicts])
        self.assertEqual([r["raw_text"] for r in data["rules"]], [ok])
        self.assertCountEqual(data["unresolved"], conflicts)

    def test_sticker_and_vehicle_colors_are_distinct(self):
        sticker = "R31 仅允许贴有蓝色标识的车辆"
        body = "R32 禁止蓝色车辆"
        rules = parse_rules([sticker, body])["rules"]
        self.assertEqual([r["color_source"] for r in rules], ["sticker", "vehicle"])
        conflict = [sticker, "R31 仅允许蓝色车辆"]
        self.assertEqual(parse_rules(conflict), {"rules": [], "unresolved": conflict})

    def test_unknown_lines_are_retained(self):
        lines = ["功能区", "R01", "R02禁止小轿车", "额外提示"]
        data = parse_rules(lines)
        self.assertEqual(data["unresolved"], ["功能区", "R01", "额外提示"])
        self.assertEqual([r["rule_code"] for r in data["rules"]], ["R02"])


if __name__ == "__main__":
    unittest.main()
