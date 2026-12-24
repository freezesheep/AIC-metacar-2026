"""楼对推定方位的独立回归。所有角度都对照世界系，而非开场车头。"""

import json
import math
import unittest

import config
from navigation.campus import Block, Frame
from navigation.compass import infer_east
from navigation.open_campus import OpenCampus
from replay import read_json


RUN = config.RUNS / "20261218_154837_049776"


def block(frame, name, x, y, angle=0.0):
    info = {
        "name": name, "pos_x": x, "pos_y": y, "ori_z": -math.degrees(angle),
        "length": 12.0, "width": 10.0,
    }
    return Block(info, frame.rectangle(info))


class CompassTests(unittest.TestCase):
    @unittest.skipUnless(
        (RUN / "static.json").is_file() and (RUN / "opening.json").is_file(),
        "缺少办公楼 B 西入口的实采地图",
    )
    def test_recorded_offset_halls_share_nine_meters(self):
        site = OpenCampus(read_json(RUN / "static.json"), read_json(RUN / "opening.json"), [])
        east, details = infer_east(site.blocks, site.frame)
        self.assertAlmostEqual(east, -math.pi / 2)
        self.assertEqual(details["source"], "paired_buildings")
        self.assertEqual(details["east_deg"], -90.0)
        (pair,) = details["pairs"]
        self.assertAlmostEqual(pair["gap_m"], 0)
        self.assertAlmostEqual(pair["overlap_m"], 9)
        json.dumps(details, allow_nan=False)

    def test_rotated_facades_with_offset_and_different_vehicle_heading(self):
        frame = Frame(-28, 4, math.radians(63))
        for angle in (math.radians(23), math.radians(-90), math.radians(178)):
            with self.subTest(angle=angle):
                c, s = math.cos(angle), math.sin(angle)
                west = block(frame, "科技园西馆", 15, 80, angle)
                east = block(
                    frame, "科技园东馆", 15 + 13 * c - 6 * s, 80 + 13 * s + 6 * c, angle,
                )
                bearing, details = infer_east([east, west], frame)
                self.assertAlmostEqual(math.remainder(bearing - angle, math.tau), 0)
                self.assertEqual(details["pairs"][0]["gap_m"], 1.0)
                self.assertEqual(details["pairs"][0]["overlap_m"], 4.0)

    def test_north_south_and_east_west_agree_or_conflict(self):
        frame = Frame(120, 70, -0.5)
        north_south = [block(frame, "科研南楼", 0, 0), block(frame, "科研北楼", 12, 0)]
        west = block(frame, "文化西馆", 45, 0)
        east = block(frame, "文化东馆", 45, -10)
        for evidence in (north_south, [*north_south, west, east]):
            self.assertAlmostEqual(infer_east(evidence, frame)[0], -math.pi / 2)
        opposite = block(frame, "文化东馆", 45, 10)
        bearing, details = infer_east([*north_south, west, opposite], frame)
        self.assertEqual(bearing, 0.0)
        self.assertEqual(details["source"], "fallback")
        self.assertEqual(len(details["pairs"]), 2)

    def test_missing_or_unreliable_evidence_keeps_world_x(self):
        frame = Frame(1, -8, 0.7)
        west = block(frame, "科技西馆", 0, 0)
        east = block(frame, "科技东馆", 0, -10)
        for evidence in (
            [], [west], [west, east, east],
            [west, block(frame, "教育东馆", 0, -10)],
            [west, block(frame, "科技东楼", 0, -10)],
            [block(frame, "甲西馆", 0, 0), block(frame, "甲东馆", 0, -10)],
            [west, block(frame, "科技东馆", 10, -10)],  # 共边过短
            [west, block(frame, "科技东馆", 12, -10)],  # 角点接触
            [west, block(frame, "科技东馆", 0, -7)],   # 楼体重叠
            [west, block(frame, "科技东馆", 0, -30)],  # 相距过远
            [west, block(frame, "科技东馆", 0, -10, math.radians(10))],
        ):
            with self.subTest(evidence=[b.info for b in evidence]):
                bearing, details = infer_east(evidence, frame)
                self.assertEqual(bearing, 0.0)
                self.assertEqual(details["east_deg"], 0.0)
                self.assertEqual(details["source"], "fallback")
                self.assertFalse(details["pairs"])
