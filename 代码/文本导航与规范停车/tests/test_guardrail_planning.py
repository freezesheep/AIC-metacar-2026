"""从银色护栏的落地线段开始，检查融合、整车扫掠、重规划与制动。"""

import math
import unittest
from unittest.mock import patch

from shapely import LineString, Point

import config
from control.safety import body, path_gap
from perception.obstacle_vision import Detection
from tests import test_live_avoidance as live
from tests.test_obstacle_map import hit


def rail(forward, right=0.0, edge=(0.0, 1.25)):
    return Detection("guardrail", forward, right, .10, .12, .91, (450, 300, 92, 38), half_edge=edge)


class GuardrailPlanningTests(unittest.TestCase):
    def setUp(self):
        # 复用楼前直道、同步规划器和虚拟车辆，沿 +X 从 (22, 61.5) 开往 (98, 61.5)。
        scene = self.scene = live.LiveAvoidanceTests()
        self.addCleanup(scene.doCleanups)
        scene.setUp()
        self.tick = scene.tick
        self.nav = scene.nav

    def test_only_tip_blocks_lane_slow_then_detour_around_whole_rail(self):
        nav = self.nav
        site = nav.course.site
        center = Point(36., 59.25).buffer(.10)
        self.assertTrue(math.isinf(path_gap(site, nav.tracker, (22., 61.5, 0.), [center], 22.)))

        command = self.tick(6., 22., [rail(14., 2.25)])
        self.assertTrue(math.isfinite(nav.conflict.pending))
        self.assertLess(nav.conflict.speed_cap, 4.)
        self.assertEqual(command.throttle, 0)
        self.assertGreater(command.brake, 0)
        self.assertFalse(nav.conflict.blocked)
        self.assertEqual(nav.replans, 0)

        self.tick(6.1, 22.4, [rail(13.6, 2.25)])
        self.assertTrue(nav.conflict.blocked)
        self.assertEqual(nav.job_kind, "detour")
        self.assertEqual(nav.replans, 1)
        shape, = nav.world.planning_shapes()
        beam = LineString([(36., 58.), (36., 60.5)])
        self.assertTrue(shape.covers(beam))

        self.tick(6.2, 22.8, [rail(13.2, 2.25)])
        self.assertEqual(nav.phase, "行驶", nav.reason)
        self.assertEqual(nav.active_plan, 2)
        self.assertFalse(nav.conflict.blocked)
        points = nav.tracker.points
        self.assertAlmostEqual(points[-1, 0], 98.)
        self.assertAlmostEqual(points[-1, 1], 61.5)
        actual = beam.buffer(.10)
        clearance = min(body(site, p[:3]).distance(actual) for p in points)
        self.assertGreaterEqual(clearance, config.BODY_MARGIN_M)

    def test_same_center_parallel_rail_does_not_trigger_detour(self):
        for i in range(3):
            self.tick(6. + .1 * i, 22. + .4 * i, [rail(14. - .4 * i, 2.25, (1.25, 0.))])
        track, = self.nav.world.tracks
        self.assertTrue(track.confirmed)
        self.assertTrue(math.isinf(self.nav.conflict.gap))
        self.assertEqual(self.nav.replans, 0)
        self.assertEqual(self.nav.active_plan, 1)

    def test_resume_original_route_only_after_sustained_clear_views(self):
        original = self.nav.tracker
        for i in range(3):
            self.tick(6. + .1 * i, 22. + .2 * i, [rail(14. - .2 * i, 2.25)], speed=2.)
        self.assertEqual(self.nav.active_plan, 2)
        # 单次漏检不能使车辆转回原路线。连续空检期间横梁两端均在可见范围内。
        self.tick(6.3, 22.6, speed=2.)
        self.assertEqual(self.nav.active_plan, 2)
        for i in range(4, 14):
            self.tick(6. + .1 * i, 22. + .2 * i, speed=2.)
        self.assertFalse(self.nav.world.tracks)
        self.assertIs(self.nav.tracker, original)
        self.assertEqual(self.nav.active_plan, 1)

    def test_rail_too_close_to_turn_stays_braked(self):
        for t, x, speed in ((6., 22., 1.4), (6.1, 22.12, 1.1), (6.2, 22.21, .8),
                            (6.3, 22.28, .5), (6.4, 22.31, .2)):
            command = self.tick(t, x, [rail(25.2 - x)], speed=speed)
            self.assertEqual(self.nav.phase, "避障制动", self.nav.reason)
            self.assertEqual(command.throttle, 0)
            self.assertGreater(command.brake, 0)
        self.assertTrue(self.nav.conflict.blocked)
        # 车头距离横梁不足安全裕量，停稳复查后也没有可用的前进路线。
        for i in range(8):
            command = self.tick(6.5 + .1 * i, 22.32, [rail(2.88)], speed=0.)
            self.assertEqual(command.throttle, 0)
            self.assertGreater(command.brake, 0)
        self.assertEqual(self.nav.replans, 1)
        self.assertGreater(self.nav.retry_at, 7.2)
        self.assertEqual(self.nav.active_plan, 1)

    def test_real_cone_in_same_frame_still_triggers_emergency_braking(self):
        self.tick(6., 22., [rail(14., 3.9)])
        command = self.tick(6.1, 22.4, [rail(13.6, 3.9), hit(3.3, .1)])
        tracks = {item.kind: item for item in self.nav.world.tracks}
        self.assertTrue(tracks["guardrail"].confirmed)
        self.assertFalse(tracks["cone"].confirmed)
        self.assertTrue(self.nav.conflict.emergency)
        self.assertEqual(command.throttle, 0)
        self.assertGreater(command.brake, 0)

    def test_side_camera_rotates_both_endpoints_into_world_frame(self):
        view = self.nav.world.sides[1]
        camera = self.scene.msg.sensor.ego_rgb_cams[1]
        image = self.scene.frames[0].frame
        with patch("control.avoidance.detect_obstacles", return_value=[rail(5., 1.)]):
            view.update(1., (22., 61.5, 0.), camera, image)
            image[0, 0] = 0
            view.update(1.3, (22., 61.5, 0.), camera, image)
        track, = view.tracks
        self.assertTrue(track.confirmed)
        self.assertTrue(track.shape.covers(LineString([(19.75, 56.5), (22.25, 56.5)])))
