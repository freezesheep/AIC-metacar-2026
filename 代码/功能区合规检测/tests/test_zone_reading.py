"""用临时采集目录验证 OCR 证据、靠近状态与报告。不会连接训练端。"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from .test_zone_board import sign
from zone_data import FORMAT, PROJECT, read_json, save_sample, write_json
from zone_reading import consensus, recognize


def lines(text="R31 禁止三轮车", score=.97, height=16):
    return [dict(text=text, score=score, ink_height=height)]


class ReadingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "sample001"
        self.report = Path(temp.name) / "report"
        (self.source / "samples").mkdir(parents=True)
        (self.source / "frames").mkdir()
        self.n = 0

    def add(self, t, phase, width=240):
        frame, _ = sign(width)
        data = dict(scene_status=dict(used_time=t), approach=dict(phase=phase),
                    sensor=dict(ego_rgb_cams=[dict(id="前视", orientation=dict(ori_z=0),
                                                  image_width=640, image_height=480)]))
        save_sample(self.source, self.n, data, [SimpleNamespace(id="前视", frame=frame)])
        self.n += 1

    def report_for(self, completed, zone_ids=("区-A",)):
        mode = "capture" if completed is None else "approach"
        meta = dict(project=PROJECT, format=FORMAT, mode=mode, scene="测试",
                    vla_extension=dict(regions=[dict(id=zone_id, type=2) for zone_id in zone_ids]))
        write_json(self.source / "static.json", meta)
        info = {} if completed is None else dict(
            reason="拍摄完成" if completed else "异常保护",
            approach=dict(completed=completed, failed=not completed, zone_id="区-A"))
        write_json(self.source / "recording.json", info)
        reader = Mock()
        reader.read.side_effect = lambda *_: lines()
        result = recognize(self.source, self.report, reader)
        self.assertEqual(result, read_json(self.report / "rules.json"))
        self.assertIs(result["approach_completed"], completed)
        page = (self.report / "rules.html").read_text(encoding="utf-8")
        self.assertIn("sample001", page)
        return result, page

    def test_protection_preserves_candidate_only(self):
        self.add(.2, "制动", 280)
        self.add(.6, "保护驻车", 230)
        self.add(.9, "保护驻车", 241)
        result, page = self.report_for(False)
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["rules"], [])
        self.assertEqual(result["candidate_rules"][0]["rule_code"], "R31")
        self.assertEqual(result["reason"], "异常保护")
        self.assertIn("3 张独立原图", result["ocr_reason"])
        self.assertEqual([v["phase"] for v in result["views"]], ["保护驻车", "保护驻车", "制动"])
        self.assertIn("诊断候选", page)
        self.assertIn("不可上报", page)
        self.assertNotIn("读牌通过", page)

    def test_two_distinct_parking_frames_pass(self):
        self.add(.1, "制动", 225)
        self.add(.4, "驻车近拍", 225)
        self.add(.6, "驻车近拍", 226)
        result, page = self.report_for(True)
        self.assertEqual(result["status"], "consistent")
        self.assertEqual(result["candidate_rules"], result["rules"])
        self.assertEqual(result["detected_frames"], 3)
        self.assertEqual([v["time_s"] for v in result["views"]], [.6, .4])
        self.assertIn("读牌通过", page)
        self.assertNotIn("诊断候选", page)

    def test_repeated_parked_image_does_not_count_twice(self):
        self.add(.1, "靠近", 180)
        self.add(.4, "驻车近拍")
        self.add(.8, "驻车近拍")
        result, _ = self.report_for(True)
        self.assertEqual(result["status"], "review")
        self.assertEqual(result["reason"], "有效驻车读数不足两帧")
        self.assertEqual(result["rules"], [])
        self.assertEqual(len(result["views"]), 2)
        self.assertEqual(len(result["candidate_rules"]), 1)

    def test_unverified_region_keeps_candidates_only(self):
        self.add(.4, "驻车近拍", 225)
        self.add(.6, "驻车近拍", 226)
        result, _ = self.report_for(True, ("区-B", "区-C"))
        self.assertIsNone(result["region_id"])
        self.assertEqual(result["rules"], [])
        self.assertEqual(len(result["candidate_rules"]), 1)
        self.assertEqual(result["status"], "review")

    def test_compare_rules_before_counting_text_lines(self):
        one = "R01 禁止蓝色小轿车"
        two = "R02 禁止三轮车"
        combined = dict(time_s=0, lines=lines(one + " " + two))
        split = lines("R01 禁止") + lines("蓝色小轿车")
        views = [combined, dict(time_s=.5, lines=split), dict(time_s=1, lines=split)]
        self.assertEqual(consensus(views)[0], [])
        self.assertEqual(len(consensus([combined, dict(time_s=1, lines=split + lines(two))])[0]), 2)
        extra = dict(time_s=2, lines=lines(one) + lines("识别不清"))
        self.assertEqual(consensus([dict(time_s=t, lines=lines(one)) for t in (0, 1)] + [extra])[0], [])

    def test_static_and_copies_too_close_in_time(self):
        self.add(.1, "静止采集")
        self.add(.15, "静止采集", 222)
        self.add(.7, "静止采集")
        result, page = self.report_for(None)
        self.assertEqual(len(result["views"]), 1)
        self.assertEqual(result["candidate_rules"], [])
        self.assertIn("静止采集", page)

    def test_conflicting_incomplete_or_low_quality_readings(self):
        first = dict(time_s=0., sha256="one", lines=lines())
        for data in (lines("R31 仅允许三轮车"), lines(score=.79), lines(height=10),
                     lines() + lines("R32 禁止红色小轿车"), lines("暂未读清")):
            second = dict(time_s=1, sha256="two", lines=data)
            self.assertEqual(consensus([first, second])[0], [])
        self.assertEqual(consensus([first, dict(first, time_s=1)])[0], [])
        self.assertEqual(consensus([first, dict(first, time_s=.1, sha256="two")])[0], [])


if __name__ == "__main__":
    unittest.main()
