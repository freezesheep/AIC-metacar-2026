"""仅用临时文件验证第四阶段报告，不连接平台。"""
import hashlib
import tempfile
import unittest
from pathlib import Path
from urllib.parse import unquote

import cv2
import numpy as np

from zone_verdict_report import render_verdict


class VerdictReportTests(unittest.TestCase):
    car: dict
    obs: dict

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name)/"巡检 #1"
        self.output = Path(temp.name)/"离线"
        self.obs = dict(file="frames/00009_01.png", camera_id="1", time_s=1.2, score=.98,
                        box=[5, 5, 45, 35], number_box=[10, 14, 24, 9],
                        sticker_id="X-12", raw_text="X-12")
        self.car = dict(index=4, track_id=9, sticker_id="X-12", number_votes=2,
                        status="confirmed", issues=[], vehicle_type="小轿车", color="蓝色",
                        xy=[-1.4, 3.8], violations=["R01"], observations=[self.obs])
        self.rule = dict(rule_code="R01", raw_text="R01 禁止蓝色小轿车", sticker_ids=["X-12"])
        self.result = dict(source="巡检 #1", region_id="A", ready=True, issues=[],
                           rules=[self.rule], vehicles=[self.car], online=False,
                           delivery="offline", reason="本轮判定完成")

    def photo(self):
        path = self.source/"survey"/self.obs["file"]
        path.parent.mkdir(parents=True)
        data = cv2.imencode(".png", np.full((60, 90, 3), 160, np.uint8))[1].tobytes()
        self.obs["sha256"] = hashlib.sha256(data).hexdigest()
        path.write_bytes(data)

    def render(self):
        render_verdict(self.result, self.source, self.output)
        return (self.output/"verdict.html").read_text(encoding="utf-8")

    def test_offline_links_and_distinct_violators(self):
        self.photo()
        self.output.mkdir()
        for path in (self.source/"rules.html", self.source/"patrol.html",
                     self.output/"verdict.json", self.output/"payload.json"):
            path.touch()
        self.result["rules"].append(dict(self.rule, rule_code="R02", raw_text="R02 禁止小轿车"))
        self.car["violations"].append("R02")
        page = self.render()
        for text in ("离线复核 · 未提交", "本报告不含平台评分回执", "功能区 A", "R01 禁止蓝色小轿车",
                     "其中 1 辆违规", "违反 R01、R02", "车身颜色　蓝色", "2 次独立整号读数",
                     'id="car-0"', 'href="payload.json"', 'href="verdict.json"', "%23", "98.0%"):
            self.assertIn(text, page)
        self.assertEqual(page.count('href="#car-0">X-12'), 2)
        self.assertEqual(page.count("data:image/png;base64,"), 2)
        for suffix in ("rules.html", "patrol.html#car-4", "survey/frames/00009_01.png"):
            self.assertIn(f'href="../巡检 #1/{suffix}"', unquote(page))

    def test_replay_links_to_rebuilt_track_and_original_delivery(self):
        self.photo()
        self.output.mkdir()
        for folder in (self.source, self.output):
            (folder/"patrol.html").touch()
        (self.source/"verdict.html").touch()
        page = unquote(self.render())
        self.assertIn('href="patrol.html#car-4"', page)
        self.assertNotIn('href="../巡检 #1/patrol.html#', page)
        self.assertIn('href="../巡检 #1/verdict.html">原始上报状态', page)

    def test_online_delivery_does_not_change_verdict(self):
        self.photo()
        self.output = self.source
        self.result["online"] = True
        self.car["violations"] = []
        self.rule["sticker_ids"] = []
        for delivery, label in (("pending", "等待发送"), ("sent", "已发送"),
                                ("skipped", "已跳过提交"), ("unknown", "发送结果未知")):
            with self.subTest(delivery=delivery):
                self.result["delivery"] = delivery
                page = self.render()
                for text in ("在线运行 · "+label, "不含平台评分回执", "无违规车辆", "未违反本轮规则",
                             'href="survey/frames/00009_01.png"'):
                    self.assertIn(text, page)

    def test_repeated_track_does_not_double_count_vehicle_or_link_arbitrarily(self):
        self.result["vehicles"].append(dict(self.car, index=8, track_id=17))
        page = self.render()
        self.assertIn("2 条车辆记录，已确认 1 个违规编号", page)
        self.assertNotIn('href="#car-', page)
        for text in ("跟踪 9", "跟踪 17"):
            self.assertIn(text, page)

    def test_partial_report_keeps_an_empty_group_distinct_from_compliance(self):
        self.result["warnings"] = ["跟踪 17 违反 R02，编号未确认"]
        self.result["rules"].append(dict(self.rule, rule_code="R02", raw_text="R02 禁止三轮车", sticker_ids=[]))
        self.result["vehicles"].append(dict(self.car, track_id=17, vehicle_type="三轮车",
                                            status="review", sticker_id=None, number_source="unread",
                                            violations=["R02"], issues=["编号未通过单帧或多帧确认"]))
        page = self.render()
        for phrase in ("有违规车，编号未确认", "已确认 1 个违规编号，另有待核记录", "跟踪 17 违反 R02",
                       "违反 R02 · 编号待核，未列入"):
            self.assertIn(phrase, page)
        self.assertNotIn("无违规车辆", page)

    def test_counts_each_compliant_car_without_an_id(self):
        for track_id in (10, 11):
            self.result["vehicles"].append(dict(self.car, track_id=track_id, sticker_id=None,
                                                number_source="not_required", number_votes=0, violations=[]))
        page = self.render()
        self.assertIn("已判定 3 辆车，其中 1 辆违规", page)
        self.assertEqual(page.count("编号 无需上报"), 2)
        self.assertNotIn("编号 待核", page)

    def test_unresolved_is_not_zero_violations(self):
        self.output.mkdir()
        (self.output/"payload.json").touch()
        self.result.update(ready=False, issues=["巡检不完整"])
        self.rule["sticker_ids"] = []
        self.car.update(status="review", violations=[], sticker_id=None, issues=["编号冲突"])
        page = self.render()
        for text in ("判定待核", "巡检不完整", "编号冲突", "暂无可核验"):
            self.assertIn(text, page)
        for text in ("payload.json", "无违规车辆", "未违反", "0 辆违规", "patrol.html"):
            self.assertNotIn(text, page)
        self.result.update(vehicles=[], rules=[])
        page = self.render()
        self.assertIn("暂无车辆证据", page)
        self.assertIn("没有可供判定的规则", page)

    def test_unsafe_text_and_missing_or_changed_image(self):
        self.photo()
        (self.source/"patrol.html").touch()
        bad = '<script>alert("x")</script>'
        self.result.update(source=bad, reason=bad, region_id=bad, issues=[bad])
        self.car.update(index=bad, track_id=bad, sticker_id=bad, color=bad, violations=[bad],
                        number_votes=bad, issues=[bad])
        self.rule.update(rule_code=bad, raw_text=bad, sticker_ids=[bad])
        self.obs.update(raw_text=bad, camera_id=bad)
        page = self.render()
        self.assertNotIn("<script", page)
        self.assertIn("&lt;script&gt;", page)
        self.assertNotIn("patrol.html#", page)
        for changed in (dict(sha256="changed"), dict(file="../00009_01.png")):
            self.car["observations"] = [dict(self.obs, **changed)]
            page = self.render()
            self.assertNotIn("data:image/png", page)
            self.assertIn("暂无可核验", page)


if __name__ == "__main__":
    unittest.main()
