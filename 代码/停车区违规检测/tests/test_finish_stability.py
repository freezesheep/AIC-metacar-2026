"""驻车终点的方向抖动、近程冲突、实车复核。所有用例都只在本地运行。"""
import math
from unittest import TestCase

import shapely

from control.loop_drive import LoopDrive
from navigation import settings as cfg
from navigation.connector import sample_segments
from navigation.feedback import Feedback
from navigation.site import path_gap
from perception.hazards import Hazard
from test_survey_drive import synthetic_scene


def _straight(length=14., start=(-.15, 0., 0.)):
    _, msg, _ = synthetic_scene()
    msg.pose_gnss.pos_x, msg.pose_gnss.pos_y = start[:2]
    drive = LoopDrive(msg, sample_segments(start, [(length, 0.)])[:, :3])
    nav = Feedback([], [])
    drive.enable_feedback(nav, msg)
    tr = nav.traffic
    tr.xy_yaw, tr.speed = start, 1.4
    return nav, tr


def _car(t, x, y, vx, vy, track=1):
    return Hazard(x, y, 2.5, vx, vy, "vehicle", t, True, True, track)


class FinishStability(TestCase):
    def test_dec22_track32_switches_once_on_recorded_observations(self):
        # 20261222_144816_716331 的 route.json 记录四次换点，前三次无窗内风险时刻。
        # 取同刻 controls.csv 位姿，按原始终点重建直段，不把后续实测位姿当作新路线仿真。
        nav, tr = _straight(15., (35.2, 39.1, 0.))
        nav.restricted = shapely.box(6.2, 6.1, 46.2, 46.1)
        for t, x, y, yaw, speed, hx, hy, vx, vy in (
                (107.927, 36.860, 39.269, 351.972, 2.418, 27.79, 36.97, 2.19, .48),
                (108.824, 38.902, 39.307, 357.491, 2.224, 30.65, 36.89, 2.98, -.01),
                (109.141, 39.637, 39.333, 357.515, 2.486, 31.51, 36.69, 1.95, .49),
                (109.878, 41.492, 39.303,   1.205, 2.503, 33.73, 36.53, 2.78, .34)):
            tr.t, tr.speed, tr.xy_yaw = t, speed, (x, y, -math.radians(yaw))
            tr.items = (_car(t, hx, hy, vx, vy, 32),
                        Hazard(40.68, 32.82, cfg.PARKED_RADIUS_M, 0., 0., "parked", t,
                               confirmed=True, track_id=31))
            self.assertGreater(tr.protect(nav, x-35.2, 0., 2.3), 0.)
        self.assertEqual([(e["action"], e["time_s"]) for e in tr.events], [("更换停车点", 108.824)])
        self.assertIsNotNone(tr.events[0]["stop_risk_s"])
        self.assertGreater(nav.points[-1, 1], 43.)
        self.assertEqual(path_gap(nav.points[-1:], nav.size, nav.restricted, planning=True), 1)

    def test_repeated_frame_and_other_track_cannot_confirm_far_lane(self):
        nav, tr = _straight()
        for t, seen, track in ((0., 0., 1), (.12, 0., 1), (.25, 0., 1), (.26, .26, 1),
                               (.39, .39, 2), (.52, .52, 2), (.65, .65, 2)):
            tr.t = t
            tr.items = (_car(seen, -12.6+1.2*seen, 0., 1.2, 0., track),)
            tr.protect(nav, 0., 0., 2.)
            self.assertEqual(tr.avoidance.relocated, t == .65)
        self.assertIsNone(tr.events[0]["stop_risk_s"])
        self.assertGreater(abs(nav.points[-1, 1]), 3.)

    def test_lost_car_or_clear_frame_breaks_confirmation(self):
        for gap, free_frame in ((.65, False), (.13, True)):
            nav, tr = _straight()
            for t in (0., .13, .13+gap, .26+gap):
                tr.t = t
                tr.items = (() if free_frame and t == .13+gap else
                            (_car(t, -12.6+1.2*t, 0., 1.2, 0.),))
                tr.protect(nav, 0., 0., 2.)
                self.assertFalse(tr.avoidance.relocated)

    def test_near_conflict_prefers_side_clear_of_recent_motion(self):
        for vy in (-.52, .52):
            nav, tr = _straight(10.)
            tr.t, tr.speed = 0., 2.
            tr.items = (_car(0., -9.5, -.15*vy, 3., vy),)
            tr.avoidance.predict(tr)
            tr.avoidance.last_search = .1  # 上一次避让搜索刚结束，不能阻止眼前的撞车风险应答。
            tr.t = .15
            tr.items = (_car(.15, -9., 0., 3., 0.),)
            tr.protect(nav, 0., 0., 2.3)
            self.assertTrue(tr.avoidance.relocated)
            self.assertLess(nav.points[-1, 1]*vy, 0.)

    def test_actual_park_does_not_wait_for_confirmation(self):
        nav, tr = _straight()
        tr.t, tr.speed, tr.xy_yaw = 1., 0., tuple(nav.points[-1])
        tr.items = (_car(1., tr.xy_yaw[0]-17., 0., 1.5, 0.),)
        tr.protect(nav, nav.arc[-1], 0., 2.)
        self.assertFalse(tr.avoidance.park_here)
        self.assertTrue(tr.avoidance.relocated)
        self.assertIsNone(tr.events[0]["stop_risk_s"])

    def test_grid_blocks_immediately_even_if_lane_is_unconfirmed(self):
        nav, tr = _straight()
        nav.restricted = shapely.box(13., -3., 15., 3.)
        tr.t, tr.items = 0., (_car(0., -10., 0., 1.5, 0.),)
        tr.protect(nav, 0., 0., 2.)
        self.assertTrue(tr.avoidance.relocated)
        self.assertEqual(path_gap(nav.points[-1:], nav.size, nav.restricted, planning=True), 1)
