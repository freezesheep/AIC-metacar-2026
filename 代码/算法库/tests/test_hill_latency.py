"""坡后接续只加速静态投影，不改变实时位姿、路权、行人及车辆的判定。"""

import math
import random
import unittest
from unittest.mock import patch

from aic_algo.tasks.junction.controller import PolylinePath
from . import test_hill_regression, test_signed_accel


class HillLatencyTest(unittest.TestCase):
    def test_projection_matches_full_scan_with_overlaps_and_station_hints(self):
        # 相邻往返线距离跨过 5 cm 消歧边界，再加入交叉线、重合线与最后一个短块。
        points = [(x, y) for j, y in enumerate((0., .05, .10001, 0.))
                  for x in (range(74) if j % 2 == 0 else reversed(range(74)))]
        points.extend([(26., -15.), (43., 16.), (60., -11.)])
        reference, indexed = PolylinePath(points), PolylinePath(points)
        indexed.prepare_projection_index()
        self.assertFalse(reference._projection_blocks)
        self.assertTrue(indexed._projection_blocks)
        self.assertLess(len(list(indexed._projection_segments(3., 0.))), len(points) // 2)
        rng = random.Random(731)
        queries = [(3., 0.), (24., .025), (71., .05), (43., 16.), (-200., 30.)]
        queries.extend((rng.uniform(-5., 79.), rng.uniform(-20., 20.)) for _ in range(40))
        for x, y in queries:
            for hint in (None, 0., 120., 195., indexed.length_m):
                self.assertEqual(indexed.project(x, y, hint), reference.project(x, y, hint))
        with self.assertRaises(ValueError):
            indexed.project(math.nan, 0.)

    def test_only_preplanned_hill_connection_builds_index(self):
        for gap in (0, 80):
            dispatcher = test_hill_regression.HillDepartureTimingTest.dispatcher(gap=gap)
            dispatcher.prepare_hill_departures()
            planned, = dispatcher._hill_departures.values()
            self.assertEqual(bool(planned.approach.path._projection_blocks), gap > 0)

    def test_timing_is_appended_only_during_hill_departure(self):
        static = test_hill_regression.HillDepartureTimingTest.dispatcher().static_data
        frames = []
        for i in range(9):
            name = "上下坡驻车" if i < 7 else "丁字路口通行"
            gear = "DRIVE" if i < 3 or i == 8 else "PARKING"
            frame = test_signed_accel._frame(i * .05, 0., name=name, gear=gear, x=19.87)
            frame.pose_gnss.pos_z = 4.98
            frame.main_vehicle.throttle = 0.
            frame.main_vehicle.brake = 1. if gear == "PARKING" else 0.
            frame.obstacles = ()
            frames.append(frame)
        with patch.object(test_signed_accel.fixtures, "_static", return_value=static):
            rows, _ = test_signed_accel.SignedAccelerationTest()._run(*frames)
        self.assertFalse(any("坡后控制计算" in line for line in rows[:7]))
        for line in rows[7:]:
            self.assertRegex(line, r"差分间隔 .*本次后溜 .*防溜重试 .*坡后控制计算 [\d.]+ ms .*指令提交 [\d.]+ ms")
