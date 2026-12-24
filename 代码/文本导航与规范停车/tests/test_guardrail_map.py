"""护栏地面线段的方向、占用范围、投票与可见性复核。"""

import math
import unittest
from dataclasses import asdict, replace

from shapely import Point

import config
from navigation.obstacle_map import ObstacleMap, Track
from perception.obstacle_vision import Detection
from tests.test_obstacle_map import CAMERA, hit


def rail(forward=10., right=0., edge=(0., 1.3), sigma=.12):
    return Detection("guardrail", forward, right, .12, sigma, .85, (300, 255, 40, 15), edge)


class GuardrailMapTests(unittest.TestCase):
    def setUp(self):
        self.world = ObstacleMap()

    def tick(self, t, *items, pose=(0., 0., 0.)):
        return self.world.update(t, pose, items, CAMERA)

    def test_both_ends_represented_without_car_body_extension(self):
        self.tick(0., rail())
        track, = self.tick(.1, rail())
        self.assertTrue(track.confirmed)
        self.assertFalse(track.moving)
        for y in (-1.3, 0., 1.3):
            self.assertTrue(track.shape.covers(Point(10., y)))
        self.assertFalse(track.shape.covers(Point(10.9, 0.)))
        self.assertTrue(Track(**asdict(track)).shape.equals(track.shape))

    def test_reversed_endpoints_changes_in_pose_and_slight_length_errors(self):
        # 世界横梁位于 (9, 1)，朝向 (0.2, 1.4)。转向后两端在图上反序。
        first, = self.tick(0., rail(9., -1., (.2, -1.4)))
        other = rail(8., 0., (-1.36, -.19))
        second, = self.tick(.1, other, pose=(9., -7., math.pi / 2))
        self.assertEqual(first.id, second.id)
        self.assertTrue(second.confirmed)
        self.assertLess(math.dist(second.half_edge, (.2, 1.4)), .05)
        self.assertTrue(second.shape.covers(Point(9.2, 2.4)))
        self.assertTrue(second.shape.covers(Point(8.8, -.4)))
        for i in range(2, 9):
            updated, = self.tick(i / 10, rail(9. + .02 * i, -1., (.2, -1.4)))
            self.assertFalse(updated.moving)
        self.assertLess(updated.sigma, first.sigma)

    def test_distant_depth_quantization_does_not_duplicate_the_same_beam(self):
        first, = self.tick(0., rail(20., -1.6, (0., .76), sigma=1.30))
        second, = self.tick(.1, rail(19.8, -1.6, (1.1, .65), sigma=1.25))
        self.assertEqual(first.id, second.id)
        self.assertTrue(second.confirmed)
        self.assertAlmostEqual(second.radius, .12)
        self.assertIsNotNone(second.measured_edge)

    def test_single_vote_at_a_time_and_fresh_confirmations_only(self):
        a = rail(5.2)
        first, = self.tick(0., a, replace(a, half_edge=(0., -1.3)))
        self.assertEqual(self.tick(0., a)[0].hits, 1)
        delayed, = self.tick(1.3, a)
        self.assertFalse(delayed.confirmed)
        self.assertEqual(first.id, delayed.id)
        self.assertTrue(self.tick(1.5, a)[0].confirmed)
        self.assertFalse(self.tick(.2, a)[0].confirmed)  # 场景重开
        self.world.reset()
        self.assertEqual(self.tick(0., rail(edge=(0., 0.)), rail(edge=(math.nan, 2.))), [])

    def test_nearby_segments_remain_independent(self):
        # 高测距误差不能让两道平行栏、共用支柱的相邻栏和垂直交叉栏互相确认。
        a = rail(sigma=1.2)
        for b in (rail(11., sigma=1.2), rail(right=2.6), rail(edge=(1.3, 0.))):
            with self.subTest(b=b):
                self.world.reset()
                self.tick(0., a)
                tracks = self.tick(.1, b)
                self.assertEqual(len(tracks), 2)
                self.assertFalse(any(tr.confirmed for tr in tracks))
                self.tick(.2, b, a)
                tracks = self.tick(.3, a, b)
                self.assertEqual(len(tracks), 2)
                self.assertTrue(all(tr.confirmed for tr in tracks))

    def test_visible_miss_interrupts_pending_votes_and_far_idle_vote_expires(self):
        a = rail()
        first, = self.tick(0., a)
        self.tick(.1)
        repeated, = self.tick(.2, a)
        self.assertEqual(first.id, repeated.id)
        self.assertEqual(repeated.hits, 1)
        self.assertFalse(repeated.confirmed)
        fresh, = self.tick(1.2, a)
        self.assertNotEqual(first.id, fresh.id)
        self.assertFalse(fresh.confirmed)
        self.assertTrue(self.tick(1.3, a)[0].confirmed)

    def test_unseen_endpoint_and_obstruction_retain_whole_rail(self):
        self.tick(0., rail())
        original, = self.tick(.1, rail())
        for i in range(2, 13):
            # 梁心在图内，一端已被右边界裁切。
            kept, = self.tick(i / 10, pose=(5., 7., 0.))
            self.assertEqual(kept.id, original.id)
        for i in range(13, 23):
            # 近处一个锥桶挡住右端。梁心本身并未被挡。
            tracks = self.tick(i / 10, hit(6., .68))
            self.assertIn(original.id, [tr.id for tr in tracks])
        # 同一张空图片的重复时刻不累计；跨越很久的空检也不能拼成连续观测。
        for t in (2.3, 2.4, 2.5, 2.6, 5., 5., 5.2, 5.4, 5.6):
            self.assertIn(original.id, [tr.id for tr in self.tick(t)])
        self.assertNotIn(original.id, [tr.id for tr in self.tick(5.8)])

    def test_endpoint_in_near_blind_zone_and_end_on_view_are_not_empty_votes(self):
        far = CAMERA["position"]["x"] + config.GUARDRAIL_VIEW_M - .5
        for a in (rail(5., edge=(1.5, .8)), rail(10., edge=(1.4, 0.)),
                  rail(far, edge=(1., 1.3))):
            with self.subTest(a=a):
                self.world.reset()
                self.tick(0., a)
                self.tick(.1, a)
                for t in (.2, .4, .6, .8, 1., 9.):
                    kept, = self.tick(t)
                    self.assertTrue(kept.confirmed)

    def test_one_endpoint_hidden_by_wall_is_not_a_clear_view(self):
        self.tick(0., rail())
        known, = self.tick(.1, rail())

        def blocked(lens, point):
            self.assertAlmostEqual(lens[0], CAMERA["position"]["x"])
            return point[1] > 1.

        for i in range(2, 16):
            tracks = self.world.update(.1 * i, (0., 0., 0.), [], CAMERA, blocked=blocked)
            self.assertEqual(tracks[0].id, known.id)
            self.assertTrue(tracks[0].confirmed)

    def test_far_hidden_rail_drops_out_of_local_map(self):
        self.tick(0., rail())
        self.tick(.1, rail())
        self.assertFalse(self.tick(10., pose=(0., config.STATIC_MEMORY_RANGE_M + 3., 0.)))

    def test_retire_only_after_passing_both_ends(self):
        a = rail(right=3., edge=(1.4, .3))
        self.tick(0., a)
        self.tick(.1, a)
        kept, = self.tick(5., pose=(14.5, 0., 0.))
        self.assertTrue(kept.confirmed)
        self.assertEqual(self.tick(6., pose=(16., 0., 0.)), [])
