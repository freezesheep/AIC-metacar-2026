"""侧视节流与异步推理调度。只使用本地模拟帧、模拟时间和可控 Future。"""

import math
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import config
from control.avoidance import Surroundings
from control.side_rate import SideRate
from navigation.obstacle_map import Track
from perception.vehicle_stream import VehicleStream
from perception.yolo import VehicleBox
from tests.drive_model import Inline
from tests.example import message
from tests.test_guardrail_vision import render
from tests.test_obstacle_vision import _blank, _camera


class SideRateTests(unittest.TestCase):
    def setUp(self):
        self.policy = SideRate()
        self.car = SimpleNamespace(steering=0.)
        self.image = _blank()
        self.camera = dict(_camera(), id="side")
        self.pose = (0., 0., 0.)
        self.stream = VehicleStream(Mock(return_value=[]), Inline(), [])
        self.addCleanup(self.stream.close)

    def sample(self, t, yaw=0., tracks=()):
        period = self.policy.update(t, (0., 0., yaw), self.car, tracks, self.stream)
        self.assertEqual(period, self.stream.side_period)
        return period

    def offer(self, key, t):
        self.stream.offer(key, t, self.pose, self.camera, self.image)

    def test_turn_by_steering_or_yaw_rate_and_hysteresis(self):
        self.assertEqual(self.sample(1.), config.SIDE_VIEW_PERIOD_S)
        self.car.steering = -.3
        self.assertEqual(self.sample(1.1), config.SIDE_FAST_PERIOD_S)
        self.car.steering = 0.
        self.assertEqual(self.sample(1.2), config.SIDE_FAST_PERIOD_S)
        self.assertEqual(self.sample(2.), config.SIDE_VIEW_PERIOD_S)
        self.assertEqual(self.sample(2.1, math.radians(1.2)), config.SIDE_FAST_PERIOD_S)
        self.assertEqual(self.policy.reason, "turn")
        # 场景时间回退与航向跨过 ±180° 时不能把历史角度当成急转弯。
        self.assertEqual(self.sample(.0, math.radians(179.9)), config.SIDE_VIEW_PERIOD_S)
        self.assertEqual(self.sample(.1, math.radians(-179.9)), config.SIDE_VIEW_PERIOD_S)

    def test_rail_tip_triggers_fast_mode_without_a_detector(self):
        edge = Track(1, "guardrail", config.SIDE_NEAR_M + 1., 0., .15, .1, 2,
                     True, 0., 0., 0., .1, 0., 0., half_edge=(1.5, 0.))
        self.assertEqual(self.policy.update(1., self.pose, self.car, [edge], None),
                         config.SIDE_FAST_PERIOD_S)
        self.assertEqual(self.policy.reason, "near")
        self.assertEqual(self.sample(1.2), config.SIDE_FAST_PERIOD_S)
        self.assertEqual(self.sample(2.), config.SIDE_VIEW_PERIOD_S)

    def test_period_changes_apply_to_the_next_yolo_submission(self):
        self.sample(0.)
        self.offer(-1, 0.)
        self.stream.poll(0., self.pose)
        self.offer(-1, .1)
        self.stream.poll(.1, self.pose)
        self.assertFalse(self.stream.jobs)
        self.car.steering = .2
        self.sample(.11)
        self.stream.poll(.11, self.pose)
        self.assertEqual(self.stream.jobs[-1][0].time, .1)

    def test_front_priority_fair_sides_and_bounded_backlog(self):
        self.stream.pool = Mock()
        self.stream.pool.submit.side_effect = lambda *args: Future()
        for t in (0., .05, .10, .15):
            for key in (-1, 1, 0):
                self.offer(key, t)
            self.stream.poll(t, self.pose)
        self.assertEqual(list(self.stream.jobs), [0, 1])
        self.assertEqual(self.stream.pool.submit.call_count, 2)
        self.offer(-1, .05)
        self.assertEqual([f.time for f in self.stream.latest.values()], [.15] * 3)
        for _, job in self.stream.jobs.values():
            job.set_result(([], [], 0, 0, 20.))
        self.stream.poll(.16, self.pose)
        self.assertEqual(list(self.stream.jobs), [0, -1])
        self.assertEqual(self.stream.jobs[-1][0].time, .15)

    def test_busy_front_overrides_turn_and_expired_side_never_votes(self):
        self.stream.pool = Mock()
        self.stream.pool.submit.side_effect = lambda *args: Future()
        self.car.steering = -.3
        self.offer(0, 0.)
        self.stream.poll(0., self.pose)
        self.offer(1, .2)
        self.assertEqual(self.sample(.2), config.SIDE_BUSY_PERIOD_S)
        self.assertEqual(self.policy.reason, "busy")
        self.stream.poll(.2, self.pose)
        self.assertNotIn(1, self.stream.jobs)
        self.stream.jobs[0][1].set_result(([], [], 0, 0, 130.))
        self.stream.poll(.3, self.pose)
        self.assertEqual(self.sample(.32), config.SIDE_BUSY_PERIOD_S)
        self.stream.jobs[1][1].set_result(([], [], 0, 0, 30.))
        self.assertEqual(self.stream.poll(.65, self.pose), [])
        self.assertTrue(self.stream.records[0]["stale"])
        self.assertEqual(self.stream.processed, 1)
        self.assertFalse(self.stream.track_views)
        self.assertEqual(self.sample(.66), config.SIDE_BUSY_PERIOD_S)
        self.stream.poll(.75, self.pose)
        self.assertEqual(self.sample(1.4), config.SIDE_FAST_PERIOD_S)

    def test_repeat_side_stamp_never_counts_twice_and_view_is_recorded(self):
        self.stream.detector.return_value = [VehicleBox(290, 235, 60, 40, .9)]
        self.offer(-1, 0.)
        self.stream.poll(0., self.pose)
        self.offer(-1, 0.)
        self.assertNotIn(-1, self.stream.latest)
        first, = self.stream.poll(.05, self.pose)
        self.assertEqual(self.stream.track_views, {first.id: -1})
        self.offer(-1, 0.)
        self.stream.poll(.21, self.pose)
        single, = self.stream.poll(.23, self.pose)
        self.assertEqual(single.hits, 1)
        self.assertEqual(self.stream.detector.call_count, 1)
        self.offer(-1, .25)
        self.stream.poll(.25, self.pose)
        second, = self.stream.poll(.31, self.pose)
        self.assertTrue(second.confirmed)
        self.assertEqual(self.stream.track_views, {first.id: -1})


class SideIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.msg = message(0.)
        self.cam = dict(_camera(), id="front")
        cameras = self.msg.sensor.ego_rgb_cams
        camera_type = type(cameras[0])
        cameras[:] = [camera_type.model_validate(self.cam, by_name=True)]
        self.views = []
        for name, angle in (("right", 90.), ("left", 270.)):
            camera = camera_type.model_validate(dict(_camera(), id=name), by_name=True)
            camera.orientation.ori_z = angle
            camera.position.x = 0.
            camera.position.y = -1.09 if angle == 90. else 1.09
            cameras.append(camera)
            self.views.append(SimpleNamespace(id=name, frame=_blank()))
        self.world = Surroundings(detector=Mock(return_value=[]), vehicle_pool=Inline())
        self.addCleanup(self.world.vehicles.close)

    def tick(self, t, steer=0., redraw=True):
        self.msg.scene_status.used_time = t
        self.msg.main_vehicle.steering = steer
        front = _blank()
        front[0, 0] = round(t * 100)
        if redraw:
            for image in self.views:
                image.frame[0, 0] = front[0, 0]
        self.world.observe(self.msg, front, self.cam, self.views)
        return [s.stamp for s in self.world.sides.values()]

    def test_roadblocks_and_yolo_share_cadence_and_alternate_sides(self):
        cadence = []
        for step in range(11):
            t = step / 20
            stamps = self.tick(t, steer=.2 if step >= 6 else 0.)
            self.assertEqual(stamps[0], stamps[1])
            if stamps[0] == t:
                cadence.append(t)
            if step == 0:
                self.assertEqual(list(self.world.vehicles.jobs), [0, 1])
            self.assertLessEqual(len(self.world.vehicles.jobs), 2)
        self.assertEqual(cadence, [0., .2, .3, .4, .5])
        self.assertEqual(self.world.vehicles.last_dispatch[1], .5)
        self.assertEqual(self.world.vehicles.last_dispatch[-1], .45)
        self.assertEqual(self.tick(.6, redraw=False), [.5, .5])
        self.assertEqual(self.tick(.65), [.65, .65])

    def test_real_side_pixels_trigger_fast_recheck_and_second_vote(self):
        side = dict(_camera(), position=dict(x=1.09, y=0., z=1.91))
        self.views[1].frame = render(side, (8., .4))
        self.tick(0.)
        rail, = self.world.tracks
        self.assertFalse(rail.confirmed)
        self.assertEqual(self.tick(.1), [.1, .1])
        self.assertEqual(self.world.side_rate.reason, "near")
        confirmed, = self.world.tracks
        self.assertTrue(confirmed.confirmed)
        self.assertEqual(rail.id, confirmed.id)
        self.assertEqual(self.tick(.2, redraw=False), [.1, .1])

    def test_sdk_only_near_vehicle_but_not_slot_or_ego(self):
        car = self.msg.main_vehicle
        p = self.msg.pose_gnss
        slot, other = self.msg.obstacles[0], self.msg.obstacles[-1]
        self.msg.obstacles = [slot, other]
        for o in self.msg.obstacles:
            o.pos_x, o.pos_y = p.pos_x + 5., p.pos_y
        other.id = car.id
        self.tick(0.)
        self.assertEqual(self.world.side_rate.reason, "cruise")
        other.id = car.id + 1
        self.tick(.1)
        self.assertEqual(self.world.side_rate.reason, "near")

    def test_front_delay_also_limits_roadblock_work(self):
        pool = Mock()
        pool.submit.side_effect = lambda *args: Future()
        self.world.vehicles.pool = pool
        self.assertEqual(self.tick(0.), [0., 0.])
        self.assertEqual(self.tick(.2, steer=.3), [0., 0.])
        self.assertEqual(self.world.side_rate.reason, "busy")
        self.assertEqual(self.tick(.35), [.35, .35])
        self.assertEqual(pool.submit.call_count, 2)
