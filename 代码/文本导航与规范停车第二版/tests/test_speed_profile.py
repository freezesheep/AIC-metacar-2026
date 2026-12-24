"""路线速度剖面的离线回归：巡航变量封顶、弯道/门前/泊车限速与加减速可达性。"""

import math
import unittest
from unittest.mock import patch

import numpy as np

import config
from control.speed import DriveLimits
from control.steering import path_bends
from navigation.planner import Path, sample_segments
from navigation.speed_profile import build_speed_profile


def _line_path(length=150.0):
    s = np.arange(0.0, length + 1e-9, config.PATH_STEP_M)
    return Path(np.column_stack((s, np.zeros_like(s), np.zeros_like(s), s, np.zeros_like(s))), 2.0, 0)


def _path_with_right_turn():
    radius = config.TURN_RADIUS_M
    straight = sample_segments((0, 0, 0), [(40, 0), (math.pi * radius / 2, -1 / radius), (60, 0)])
    return Path(straight, 2.0, 0)


class SpeedProfileTests(unittest.TestCase):
    def test_straight_route_follows_user_cruise_variable(self):
        path = _line_path()
        with patch.object(config, "RESIDENTIAL_CRUISE_KMH", 17.0):
            profile = build_speed_profile(path, DriveLimits(30, 5), "entrance")
        self.assertLessEqual(float(profile.v.max()) * 3.6, 17.0 + 1e-6)
        self.assertAlmostEqual(float(profile.v.max()) * 3.6, 17.0, places=3)
        with patch.object(config, "RESIDENTIAL_CRUISE_KMH", 24.0):
            faster = build_speed_profile(path, DriveLimits(30, 5), "entrance")
        self.assertAlmostEqual(float(faster.v.max()) * 3.6, 24.0, places=3)
        # 任务限速 20 km/h 时，即使巡航变量更大也被 92% 封顶。
        with patch.object(config, "RESIDENTIAL_CRUISE_KMH", 24.0):
            capped = build_speed_profile(path, DriveLimits(20, 5), "entrance")
        self.assertAlmostEqual(float(capped.v.max()) * 3.6, 0.92 * 20, places=3)

    def test_bend_and_door_and_end_limits(self):
        path = _path_with_right_turn()
        limits = DriveLimits(30, 5)
        profile = build_speed_profile(path, limits, "entrance")
        s = profile.s
        bend = path_bends(path.points, None)[0]
        self.assertLessEqual(bend.speed * 3.6, config.TURN_90_SPEED_KMH + 1e-6)
        # 弯中速度不超过该弯的规划限速。
        in_bend = (s >= bend.start) & (s <= bend.end)
        self.assertLessEqual(float(profile.v[in_bend].max()), bend.speed + 1e-6)
        # 入弯前按提前量减速：弯前 2 m 已低于巡航且向弯内递减。
        before = profile.at(max(0.0, bend.start - 2.0))
        before_1m = profile.at(max(0.0, bend.start - 1.0))
        self.assertLess(before, limits.cruise)
        self.assertLessEqual(before_1m, before + 1e-9)
        # 入弯前单调减速，且相邻点速度满足加速度/减速度上限。
        end = float(s[-1])
        near_door = end - s <= config.DOOR_APPROACH_M
        self.assertLessEqual(float(profile.v[near_door].max()) * 3.6, config.DOOR_APPROACH_KMH + 1e-3)
        self.assertEqual(float(profile.v[-1]), 0.0)
        ds = np.diff(s)
        rise = profile.v[1:] ** 2 - profile.v[:-1] ** 2
        self.assertLessEqual(float(np.max(rise / (2 * ds))), limits.accel + 1e-6)
        self.assertLessEqual(float(np.max(-rise / (2 * ds))), limits.decel + 1e-6)
        # 插值与摘要可用。
        self.assertAlmostEqual(profile.at(0.0), float(profile.v[0]))
        self.assertEqual(profile.at(end + 5.0), 0.0)
        summary = profile.summary()
        self.assertIn("slow_segments", summary)
        self.assertTrue(any(seg["reason"] == "bend" for seg in summary["slow_segments"]))
        self.assertIn("door", set(profile.reason))
        self.assertLessEqual(summary["min_kmh"], 0.001)
        table = profile.table()
        self.assertEqual(table.shape, (len(s), 3))

    def test_parking_and_campus_approach_caps(self):
        path = _line_path(120.0)
        limits = DriveLimits(30, 5)
        parking = build_speed_profile(path, limits, "parking")
        remaining = float(parking.s[-1]) - parking.s
        close = remaining <= config.PARK_REVIEW_M + 1.5
        self.assertLessEqual(float(parking.v[close].max()) * 3.6, config.PARK_ENTRY_KMH + 1.0)
        campus = build_speed_profile(path, DriveLimits(30, 5, campus_entrance=True), "campus")
        creep_zone = remaining <= config.FACE_WALL_CREEP_M
        self.assertLessEqual(float(campus.v[creep_zone].min()), config.FACE_WALL_CREEP_MPS + 0.05)
        self.assertLessEqual(float(campus.v.max()) * 3.6, config.CAMPUS_CRUISE_KMH + 1e-3)


if __name__ == "__main__":
    unittest.main()
