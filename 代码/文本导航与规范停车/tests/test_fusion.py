"""跨镜头关联、同帧去重、静态记忆的保留与撤销。"""

import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import config
from control.avoidance import Surroundings
from navigation.fusion import FusionMap
from navigation.obstacle_map import Track
from tests.example import message
from tests.test_obstacle_map import hit
from tests.test_obstacle_vision import _blank, _camera


def item(key, stamp, *, y=0., x=9., kind="cone", hits=1, **values):
    return Track(key, kind, x, y, .20, .12, hits, hits >= 2, stamp, 0., 0., .08, 0., 0., **values)


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.map = FusionMap()
        self.frame = _blank()
        self.pose = (0., 0., 0.)

    def tick(self, t, front=(), right=(), left=(), *, clear=False, blocked=False, speed=0.):
        views = {0: (self.pose, _camera(), self.frame)} if clear else {}
        return self.map.update(t, self.pose, speed, {0: front, 1: right, -1: left},
                               views, lambda *_: blocked)

    def test_two_views_one_vote_per_time_and_handoff(self):
        for kind, threshold in (("cone", 2), ("barrier", 3), ("guardrail", 2)):
            with self.subTest(kind=kind):
                self.map = FusionMap()
                edge = (0., 1.6) if kind == "guardrail" else (0., 0.)
                a = item(3, .1, kind=kind, half_edge=edge)
                b = replace(a, id=2000007, x=9.03, half_edge=(0., -edge[1]))
                first, = self.tick(.1, [a], left=[b])
                self.assertEqual((first.hits, first.confirmed), (1, False))
                self.assertEqual(first.source_ids, (a.id, b.id))
                same, = self.tick(.17, [a], left=[b])
                self.assertEqual(same.hits, 1)
                second, = self.tick(.2, left=[replace(b, last_seen=.2)])
                self.assertEqual((second.id, second.hits), (first.id, 2))
                self.assertEqual(second.confirmed, threshold == 2)
                third, = self.tick(.3, [replace(a, last_seen=.3)])
                self.assertEqual((third.id, third.hits, third.confirmed), (first.id, 3, True))

    def test_tiny_cone_and_wall_candidates_cannot_be_promoted_by_simultaneous_views(self):
        for kind in ("parked_car", "cone"):
            self.map = FusionMap()
            a = item(3, 0., kind=kind, tiny_cone=kind == "cone", wall_suspect=kind == "parked_car")
            b = replace(a, id=1000020)
            for i in range(2):
                t = i * .2
                o, = self.tick(t, [replace(a, last_seen=t)], [replace(b, last_seen=t)])
                self.assertFalse(o.confirmed)
                self.assertEqual(o.hits, i + 1)

    def test_weak_vehicle_across_three_cameras_counts_by_time(self):
        for i in range(3):
            stamp = .15 * i
            views = [[item(key, stamp, kind="parked_car", weak_vehicle=True)]
                     for key in (3000001, 4000001, 5000001)]
            merged, = self.tick(stamp, *views)
            self.assertEqual(merged.hits, i + 1)
            self.assertEqual(merged.confirmed, i == 2)

    def test_adjacent_objects_and_perpendicular_rails_are_distinct(self):
        cones = [item(7, 0., y=-.35), item(8, 0., y=.35)]
        other = [replace(o, id=o.id + 1000000, y=o.y + .02) for o in cones]
        tracks = self.tick(0., cones, other[::-1])
        self.assertEqual({t.source_ids for t in tracks}, {(7, 1000007), (8, 1000008)})
        a = item(9, .1, kind="guardrail", half_edge=(0., 1.5))
        b = replace(a, id=1000009, half_edge=(1.5, 0.))
        c = replace(a, id=2000009, x=10.)
        self.assertEqual(len(self.tick(.1, [a], [b], [c])), 3)

    def test_complementary_vehicle_edges_survive_async_arrival(self):
        a = item(3000001, .1, kind="parked_car", half_edge=(0., 1.), hits=2)
        b = replace(a, id=4000002, x=9.5, y=.5, sight_rad=-math.pi / 2, half_edge=(1.8, 0.))
        first, = self.tick(.14, [a])
        both, = self.tick(.19, [a], [b])
        self.assertEqual(both.id, first.id)
        self.assertEqual(both.hits, first.hits)
        self.assertTrue(both.shape.buffer(1e-6).covers(a.shape))
        self.assertTrue(both.shape.buffer(1e-6).covers(b.shape))
        side, = self.tick(.32, right=[replace(b, last_seen=.28)])
        self.assertEqual(side.id, first.id)
        self.assertEqual(side.source_ids, (b.id,))
        self.assertFalse(side.remembered)
        self.assertEqual(self.tick(.9), [])

    def test_two_independent_cars_dont_merge_when_travelling_apart(self):
        a = replace(item(3000001, .1, kind="parked_car", hits=5), vx=2.)
        b = replace(a, id=4000002, vx=-2., y=.4)
        self.assertEqual(len(self.tick(.16, [a], [b])), 2)

    def test_car_tracks_can_separate_without_reusing_a_source_twice(self):
        a = item(3000001, .1, kind="parked_car", hits=2)
        b = replace(a, id=4000001, y=.1)
        self.assertEqual(len(self.tick(.11, [a], [b])), 1)
        a = replace(a, last_seen=.3, y=-.7)
        b = replace(b, last_seen=.3, y=.7)
        split = self.tick(.35, [a], [b])
        self.assertEqual(len(split), 2)
        self.assertEqual(sorted(s for o in split for s in o.source_ids), [a.id, b.id])
        self.assertEqual(len(self.tick(.45, [a], [replace(b, last_seen=.4, y=1.8)])), 2)

    def test_occlusion_blindness_and_bad_frames_never_give_clear_votes(self):
        a = item(2, .1, hits=2)
        original, = self.tick(.1, [a])
        for i in range(2, 18):
            o, = self.tick(.1 * i, clear=True, blocked=True)
            self.assertTrue(o.confirmed)
        self.frame.fill(0)
        for i in range(18, 31):
            self.assertEqual(self.tick(.1 * i, clear=True)[0].id, original.id)
        self.frame = _blank()
        self.pose = (7., 0., 0.)
        for t in (3.4, 5., 18., 22.):
            kept, = self.tick(t, clear=True)
            self.assertTrue(kept.remembered)
            self.assertEqual(kept.last_seen, .1)
        self.pose = (2., 0., 0.)
        for t in (22.2, 22.4, 22.6, 22.8):
            self.assertTrue(self.tick(t, clear=True))
        self.assertEqual(self.tick(23.1, clear=True), [])

    def test_unseen_nearby_rail_cannot_expire_by_elapsed_time_on_approach(self):
        rail = item(2, 0., x=13., kind="guardrail", half_edge=(0., 1.4), hits=2)
        self.tick(0., [rail])
        retained, = self.tick(config.STATIC_MEMORY_S + 1.)
        self.assertTrue(retained.remembered)
        self.pose = (60., 0., 0.)
        self.assertFalse(self.tick(config.STATIC_MEMORY_S + 2.))

    def test_no_update_after_repeated_pixels_or_scene_reset(self):
        world, camera = Surroundings(), _camera()
        msg = message(0., speed=1.)
        with patch("control.avoidance.detect_obstacles", return_value=[hit(10)]):
            for i in range(2):
                self.frame[0, 0] = i
                msg.scene_status.used_time = 1. + i / 10
                world.observe(msg, self.frame, camera)
            self.assertTrue(world.tracks[0].confirmed)
            msg.scene_status.used_time = 3.
            world.observe(msg, self.frame, camera)
            self.assertEqual(world.tracks[0].hits, 2)
            self.assertTrue(world.tracks[0].remembered)
        msg.scene_status.used_time = .1
        world.observe(msg, self.frame, camera)
        self.assertFalse(world.tracks)
        self.assertFalse(world.planning_shapes())
