"""合成弯道和车流，不依赖本机历史照片。"""
import math
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import shapely

from control.loop_drive import LoopDrive
from navigation import settings as cfg
from navigation.avoidance import _sustained_turn
from navigation.connector import sample_segments
from navigation.feedback import Feedback
from navigation.site import path_gap
from perception.hazards import Hazard
from test_survey_drive import synthetic_scene


def _navigation(pieces):
    route = sample_segments((-.15, 0., 0.), pieces)[:, :3]
    _, msg, _ = synthetic_scene()
    nav = Feedback([], [])
    LoopDrive(msg, route).enable_feedback(nav, msg)
    tr = nav.traffic
    tr.xy_yaw, tr.speed, tr.t = tuple(route[0]), 2.1, 1.
    return nav, tr


class PredictiveEscape(TestCase):
    def test_inside_parked_car_both_turn_directions(self):
        for side in (-1., 1.):
            nav, tr = _navigation([(13., 0.), (1.32*5.5, side/5.5), (30., 0.)])
            goal = nav.points[-1].copy()
            tr.items = (Hazard(12.7, side*5.3, 2.55, 0., 0., "parked", 1., False, True, 9),)
            self.assertGreater(tr.protect(nav, 0., 100., 2.4), 0.)
            self.assertEqual(tr.events[0]["action"], "弯前预留会车空间")
            self.assertLess(nav.points[55, 1]*side, -2.)
            self.assertEqual(path_gap(nav.points, nav.size, tr.geometry(), planning=True), len(nav.arc))
            np.testing.assert_allclose(nav.points[-1], goal)
            tr.t += 1.
            tr.protect(nav, 0., 100., 2.4)
            self.assertEqual(len(tr.events), 1)

    def test_no_room_outside_bend_preserves_original_path(self):
        nav, tr = _navigation([(13., 0.), (1.32*5.5, 1./5.5), (30., 0.)])
        nav.forbidden = shapely.box(0., -10., 14., -3.)
        tr.items = (Hazard(12.7, 5.3, 2.55, 0., 0., "parked", 1., False, True, 9),)
        original = nav.points
        tr.protect(nav, 0., 100., 2.4)
        self.assertIs(nav.points, original)
        self.assertFalse(tr.holding)

    def test_lost_rejoin_does_not_force_stop_in_car_path(self):
        nav, tr = _navigation([(65., 0.)])
        original_goal = nav.points[-1].copy()
        tr.items = (Hazard(-12., 0., 2.5, 4., 0., "vehicle", 1., True, True, 5),)
        with patch("navigation.avoidance.direct", return_value=None):
            self.assertGreater(tr.protect(nav, 0., 100., 2.1), 0.)
        self.assertIsNotNone(tr.avoidance.pending)
        self.assertFalse(tr.holding)
        self.assertGreater(abs(nav.points[-1, 1]), 3.)
        tr.t += 1.
        tr.items = ()
        for _ in range(2):
            tr.protect(nav, 0., 100., 2.)
        self.assertIsNone(tr.avoidance.pending)
        np.testing.assert_allclose(nav.points[-1], original_goal, atol=1e-6)
        self.assertTrue(np.all(np.diff(nav.arc) > 0.))

    def test_real_turn_crossing_pi_and_bearing_jitter(self):
        def samples(angles):
            return [Hazard(10., 5., 2.5, 3*math.cos(a), 3*math.sin(a), "vehicle",
                           .2*i, True, True, 5) for i, a in enumerate(angles)]
        self.assertTrue(_sustained_turn(samples([2.6, 2.9, -3.1, -2.8])))
        self.assertFalse(_sustained_turn(samples([.2, 1., .3, 1.1])))

    def test_observed_corridor_is_temporary_and_does_not_block_traffic(self):
        nav, tr = _navigation([(50., 0.)])
        for t in (0., .25, .5, .75):
            tr.t = t
            tr.items = (Hazard(10.+3*t, 0., 2.5, 3., 0., "vehicle", t, True, True, 5),)
            tr.avoidance.predict(tr)
        lanes = tr.avoidance.lanes
        self.assertGreater(lanes.cost(nav.points, nav.size), 0.)
        self.assertEqual(lanes.cost(nav.points+[0., 6., 0.], nav.size), 0.)
        tr.items = ()
        self.assertEqual(tr.protect(nav, 0., 90., 2.), 2.)
        tr.t += cfg.LANE_MEMORY_S+1.
        tr.avoidance.predict(tr)
        self.assertEqual(lanes.cost(nav.points, nav.size), 0.)
