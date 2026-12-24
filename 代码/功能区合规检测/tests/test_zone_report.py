"""用临时目录核对巡检页的地图、相对链接、证据取舍和输入边界。"""
import hashlib
import tempfile
import unittest
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree

import cv2
import numpy as np

from zone_report import render_patrol


class ReportTests(unittest.TestCase):
    obs: dict
    car: dict
    result: dict

    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.base = Path(root.name)
        self.run = self.base / "巡检 #01"
        self.survey = self.run / "survey"
        (self.survey / "frames").mkdir(parents=True)
        (self.survey / "index.html").touch()
        (self.run / "rules.html").touch()
        data = cv2.imencode(".png", np.full((75, 180, 3), 175, np.uint8))[1].tobytes()
        self.obs = dict(file="frames/00001_00.png", time_s=2.4, camera_id="左视",
                        box=(5, 2, 140, 64), number_box=(40, 5, 40, 12),
                        sticker_id="X-12", score=.97, raw_text="X-12",
                        sha256=hashlib.sha256(data).hexdigest())
        (self.survey / self.obs["file"]).write_bytes(data)
        self.car = dict(track_id=3, xy=[1, 4], status="confirmed", region_id="A", sticker_id="X-12",
                        color="蓝色", sticker_color="红色", vehicle_type="小轿车", issues=[],
                        observations=[self.obs])
        self.result = dict(source="测试", completed=True, reason="已驻车",
                           regions=[dict(id="A", type=2, pos_x=0, pos_y=0, length=25, width=30, ori_z=17)],
                           route=[[-3, 6], [7, 4]], trajectory=[[-3, 6], [6.5, 3.8]],
                           warnings=[], vehicles=[self.car])

    def report(self, destination=None):
        folder = destination or self.run
        folder.mkdir(parents=True, exist_ok=True)
        (folder/"patrol.json").touch()
        render_patrol(self.result, self.survey, folder)
        return (folder/"patrol.html").read_text(encoding="utf-8")

    def test_route_and_crops(self):
        self.result["retakes"] = [dict(xy=[1.15, 4.25], time_s=1.4)]
        page = self.report()
        for text in ("路线已走完并驻车", "车身颜色　蓝色", "标识颜色　红色", "编号 X-12",
                     "仅记录观测结果", "97.0%", "左视", 'href="survey/index.html"',
                     'href="rules.html"', 'href="patrol.json"', 'href="survey/frames/00001_00.png"',
                     'href="#car-0"', 'id="car-0"', "rotate(17)", "触发 1 次补拍"):
            self.assertIn(text, page)
        self.assertEqual(page.count("<polyline"), 2)
        self.assertEqual(page.count("data:image/png;base64,"), 2)
        ElementTree.fromstring(page[page.index("<svg"):page.index("</svg>")+6])

    def test_recovery_and_obstacle_markers(self):
        self.result.update(fixed=[dict(id="F1", kind="水马", xy=[2., 3.])], detours=[{}],
                           traffic=[dict(action="让行", xy=[-1., 2.], time_s=13.),
                                    dict(action="恢复", time_s=18., wait_s=5.)])
        page = self.report()
        for text in ("开始让行", "水马　F1", "局部改线 1 次", "恢复，等待 5.00 秒"):
            self.assertIn(text, page)
        ElementTree.fromstring(page[page.index("<svg"):page.index("</svg>")+6])

    def test_approach_uses_same_directory_for_board_and_replay(self):
        self.survey = self.run
        (self.run / "index.html").touch()
        self.result.update(completed=False, vehicles=[], route=[], reason="仅试读")
        page = self.report(self.base/"inspections"/"试读")
        self.assertIn("入口试读", page)
        self.assertIn("入口回放", page)
        self.assertIn("入口规则", page)

    def test_review_directory_and_evidence_selection(self):
        observations = []
        for i in range(6):
            name = f"frames/{i:05d}_00.png"
            (self.survey/name).write_bytes((self.survey/self.obs["file"]).read_bytes())
            observations.append(dict(self.obs, file=name, time_s=i, raw_text=f"读数{i}",
                                     sticker_id="X-13" if i == 5 else "X-12", number_box=None))
        self.car.update(observations=observations, status="review", sticker_id=None, issues=["编号冲突"])
        page = self.report(self.base/"inspections"/"复核")
        self.assertEqual(page.count("data:image/png;base64,"), 3)
        self.assertIn("读数5", page)
        self.assertIn("编号冲突", page)
        self.assertIn('href="../../巡检 #01/rules.html"', unquote(page))
        self.assertIn("%23", page)

    def test_foreign_paths_invalid_crop_and_tampered_photo(self):
        foreign = self.run/"00003_00.png"
        foreign.write_bytes((self.survey/self.obs["file"]).read_bytes())
        self.car.update(observations=[dict(self.obs, file="../00003_00.png"),
                                      dict(self.obs, file=foreign.as_posix()),
                                      dict(self.obs, file="frames/00007_00.png"),
                                      dict(self.obs, box=[-1, 0, 100, 60])])
        for _ in range(2):
            page = self.report()
            self.assertNotIn("data:image/png", page)
            self.assertNotIn("00003_00.png", page)
            self.assertIn("暂无可核验", page)
            self.car["observations"] = [dict(self.obs, sha256="changed")]

    def test_untrusted_text_is_escaped(self):
        text = '<script>alert("bad")</script>'
        self.result.update(source=text, warnings=[text])
        self.car.update(sticker_id=text, issues=[text])
        self.obs.update(camera_id=text, raw_text=text)
        page = self.report()
        self.assertNotIn("<script>", page)
        self.assertIn("&lt;script&gt;", page)

    def test_no_observations(self):
        self.result.update(vehicles=[], route=[], trajectory=[], regions=[],
                           completed=False, reason="时间不足")
        page = self.report()
        for text in ("巡检未完成", "时间不足", "暂无有效地图坐标", "尚未获得可跟踪车辆"):
            self.assertIn(text, page)


if __name__ == "__main__":
    unittest.main()
