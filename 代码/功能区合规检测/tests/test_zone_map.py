"""用合成的 SDK 公开字段检查地图，无需启动训练端。"""
import re
import unittest
from xml.etree import ElementTree

from zone_map import render_map


ZONE: dict = dict(id="019", type=2, pos_x=10, pos_y=5, ori_z=90, length=42, width=16)


class ZoneMapTest(unittest.TestCase):
    def test_rotated_zone_and_heading(self):
        svg = render_map({"regions": [ZONE]}, dict(pos_x=0, pos_y=0, ori_z=45))
        root = ElementTree.fromstring(svg)
        self.assertIn("功能区 019", svg)
        self.assertNotIn("暂无可绘制", svg)
        groups = [g for g in root.findall("{*}g") if g.find("{*}title") is not None]
        zone, ego = groups
        self.assertIn("rotate(90)", zone.attrib["transform"])
        self.assertEqual(ego.findtext("{*}title"), "主车")
        self.assertEqual(ego.findall("{*}path")[0].attrib["transform"], "rotate(45)")
        # 世界坐标 X 增大向右、Y 增大向上，主车应位于区域中心的左下方。
        def center(group):
            match = re.search(r"translate\(([^)]+)\)", group.get("transform"))
            assert match is not None
            return map(float, match[1].split())

        x, y = center(zone)
        x0, y0 = center(ego)
        self.assertGreater(x, x0)
        self.assertLess(y, y0)
        self.assertAlmostEqual(x - x0, 2 * (y0 - y), delta=.03)
        # 长边旋转为纵向后仍应完整落在绘图框内。
        half = float(zone.findall("{*}rect")[0].attrib["width"]) / 2
        self.assertTrue(58 <= y - half < y + half <= 554)

    def test_other_regions_and_untrusted_labels(self):
        zones = [dict(ZONE, type=i, pos_x=i * 30, id=f"A{i}") for i in (0, 1, 7)]
        building = dict(ZONE, name="甲&乙</text><script>\x00", pos_x=-20)
        svg = render_map(dict(regions=zones, buildings=[building]), None)
        root = ElementTree.fromstring(svg)
        for label in ("停车区 A0", "禁停区 A1", "其他区域 A7", "甲&乙</text><script>"):
            self.assertIn(label, "".join(root.itertext()))
        self.assertNotIn("<script>", svg)
        self.assertIn("主车定位缺失", svg)

    def test_missing_geometry_and_invalid_heading(self):
        ElementTree.fromstring(render_map({}, None))
        bad = [None, {}, dict(ZONE, pos_y=float("nan")), dict(ZONE, ori_z=float("inf")),
               dict(ZONE, width=-1), dict(ZONE, length=0)]
        svg = render_map(dict(regions=bad, buildings=None), dict(pos_x=2, pos_y=4, ori_z=None))
        ElementTree.fromstring(svg)
        self.assertIn("跳过 6 个无效矩形", svg)
        self.assertIn("主车朝向缺失", svg)
        self.assertNotIn("rotate(", svg)
        self.assertNotIn("nan", svg)
        self.assertNotIn("inf", svg)
