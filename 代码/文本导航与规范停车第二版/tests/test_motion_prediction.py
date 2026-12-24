import math
import unittest
from dataclasses import replace

import metacar

from control.motion_prediction import MotionHistory, predict_motion
from control.speed import DriveLimits
from control.steering import Tracker
from navigation.campus import Frame
from navigation.fusion import _combined
from navigation.obstacle_map import ObstacleMap, Track
from navigation.planner import Path, sample_segments
from tests.example import message
from tests.test_obstacle_map import CAMERA, hit
from tests.test_planning import synthetic


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.site = synthetic()
        self.limits = DriveLimits(30., 5.)
        self.pose = (0., 0., 0.)
        self.tracker = Tracker(Path(sample_segments(self.pose, [(35., 0.)]), 1.8, 0))
        self.msg = message(6., speed=4.)
        self.stub = self.msg.obstacles[-1]
        self.msg.obstacles = []

    def add(self, x, y, vx, vy, *, length=.8, width=1.8, heading=0.):
        obj = self.stub.model_copy(deep=True)
        obj.id = 100 + len(self.msg.obstacles)
        obj.type = metacar.ObstacleType.MOTORCYCLE
        obj.length, obj.width, obj.ori_z = length, width, -math.degrees(heading)
        obj.pos_x, obj.pos_y, obj.vel_x, obj.vel_y = x, y, vx, vy
        self.msg.obstacles.append(obj)
        return obj

    def predict(self, tracks=(), **kwargs):
        return predict_motion(self.site, self.tracker, self.pose, self.msg, self.limits, tracks, **kwargs)

    def test_distant_crossing_clears_before_arrival(self):
        # 原来的 2 秒静态扫掠会把这台摩托车当成挡路。
        self.add(17., 3.5, 0., -4.)
        risk = self.predict()
        self.assertFalse(risk.yielding)
        self.assertEqual(risk.sdk_indices, {0})
        self.assertTrue(math.isinf(risk.gap))
        self.assertTrue(math.isinf(risk.speed_cap))

    def test_early_crossing_beyond_fixed_sweep_and_higher_latency(self):
        self.add(12., 10., 0., -3.)
        risk = self.predict()
        self.assertEqual(risk.mode, "yield")
        self.assertLess(risk.speed_cap, self.msg.main_vehicle.speed)
        self.assertGreater(risk.ttc, 2.)
        self.assertTrue(8. < risk.gap < 9.)
        delayed = self.predict(latency_s=.35)
        self.assertEqual(delayed.mode, "stop")
        self.assertLessEqual(delayed.speed_cap, risk.speed_cap)

    def test_fast_crossing_takes_priority_over_lead(self):
        self.add(12., 0., 1., 0.)
        lead = self.predict()
        self.assertEqual(lead.mode, "follow")
        self.assertTrue(1. < lead.speed_cap < 4.)
        self.assertTrue(math.isinf(lead.gap))
        self.add(7., 7., 0., -5.)
        risk = self.predict()
        self.assertEqual(risk.sdk_indices, {0, 1})
        self.assertEqual(risk.mode, "stop")
        self.assertLess(risk.gap, 4.)
        self.assertLess(risk.ttc, 1.)
        self.assertLessEqual(risk.speed_cap, lead.speed_cap)

    def test_oncoming_and_receding_inside_braking_distance(self):
        car = self.add(25., 0., -5., 0.)
        self.assertEqual(self.predict().mode, "oncoming")
        car.vel_x = 5.
        self.assertFalse(self.predict().yielding)
        car.pos_x = 8.
        self.assertLess(self.predict().gap, 5.)

    def test_stopped_holds_until_object_departed(self):
        self.msg.main_vehicle.speed = 0.
        o = self.add(7., 1., 0., -5.)
        self.assertEqual(self.predict().speed_cap, 0.)
        o.pos_y = -4.
        self.assertFalse(self.predict().yielding)
        o.vel_y = 5.
        self.assertEqual(self.predict().speed_cap, 0.)

    def test_both_turns_check_path_not_current_tangent(self):
        for side in (-1, 1):
            with self.subTest(side=side):
                self.msg.obstacles = []
                self.add(-4., 9. * side, 4., 0.)
                self.tracker = Tracker(Path(sample_segments(self.pose, [(35., 0.)]), 1.8, 0))
                self.assertFalse(self.predict().yielding)
                samples = sample_segments(self.pose, [(math.pi * 4., side / 8.), (20., 0.)])
                self.tracker = Tracker(Path(samples, 1.8, 0))
                risk = self.predict()
                self.assertEqual(risk.mode, "yield")
                self.assertTrue(8. < risk.gap < 11.)

    def test_rotated_map_preserves_time_and_distance(self):
        o = self.add(7., 7., 0., -5.)
        expected = self.predict()
        theta = math.radians(112.)
        self.site.frame = frame = Frame(20., -65., theta)
        o.pos_x, o.pos_y = frame.world(7., 7.)
        o.vel_x, o.vel_y, o.ori_z = 5. * math.sin(theta), -5. * math.cos(theta), -112.
        actual = self.predict()
        self.assertAlmostEqual(actual.gap, expected.gap)
        self.assertAlmostEqual(actual.ttc, expected.ttc)
        self.assertAlmostEqual(actual.speed_cap, expected.speed_cap)

    def test_unreliable_tracks_and_static_objects_stay_geometric(self):
        self.add(6., 0., 0., 0.)
        ego = self.add(6., 0., 2., 0.)
        ego.type, ego.id = self.stub.type, self.msg.main_vehicle.id
        slot = self.add(5., 0., 5., 0.)
        slot.type = metacar.ObstacleType.PARKING_SLOT
        car = Track(30, "motorcycle", 7., 7., .4, .15, 4, True, 6., 0., -5., .07, 0., 0.)
        for obj in (replace(car, confirmed=False), replace(car, last_seen=4.),
                    replace(car, last_seen=7.),
                    replace(car, wall_suspect=True), replace(car, kind="guardrail"), replace(car, vy=0.)):
            risk = self.predict([obj])
            self.assertFalse(risk.track_ids or risk.sdk_indices)
        self.assertEqual(self.predict([car]).track_ids, {30})

    def test_real_filter_delayed_two_frame_warning_before_velocity_stable(self):
        # 模拟相机每 133 ms 拍一次，推理延迟也为 133 ms。位移预警不能移除原几何。
        history = MotionHistory()
        objects = ObstacleMap()
        for i in range(4):
            t = 6. + i * .133
            obs = hit(7. - 4. * (t - 6.), -7. + 5. * (t - 6.), .18, "motorcycle")
            objects.update(t, (4. * (t - 6.), 0., 0.), [obs], CAMERA)
            now = t + .133
            tracks = objects.predict_at(now)
            self.msg.scene_status.used_time = now
            self.tracker.s = 4. * (now - 6.)
            self.pose = (self.tracker.s, 0., 0.)
            history.update(now, tracks)
            risk = self.predict(tracks, history=history, latency_s=.133)
            if i == 0:
                self.assertFalse(risk.yielding)
            else:
                self.assertEqual(risk.mode, "stop")
                self.assertLess(risk.gap, 2.5)
            self.assertEqual(risk.track_ids, {tracks[0].id} if i >= 3 else set())

    def test_history_rejects_same_stamp_jitter_and_resets(self):
        h = MotionHistory()
        first = Track(25, "pedestrian", 7., 7., .4, .3, 2, True, 6., 0., 0., .1, 0., 0.)
        h.update(6., [first])
        h.update(6.1, [replace(first, y=6.3)])
        self.assertIsNone(h.hint(first.id))
        h.update(6.15, [replace(first, x=7.4, last_seen=6.15)])
        self.assertIsNone(h.hint(first.id))
        h.update(6.20, [replace(first, y=6., last_seen=6.20)])
        self.assertIsNotNone(h.hint(first.id))
        h.update(0., [first])
        self.assertIsNone(h.hint(first.id))

    def test_view_handoff_alone_does_not_indicate_speed(self):
        h = MotionHistory()
        o = Track(31, "parked_car", 7., 3., .6, .2, 5, True, 6., 0., 0., .05, 0., 0., views=(0,))
        h.update(6., [o])
        h.update(6.15, [replace(o, last_seen=6.15, y=2.1, views=(1,))])
        self.assertIsNone(h.hint(o.id))

    def test_multiple_cameras_do_not_double_predict(self):
        primary = Track(7, "motorcycle", 8., 20., .4, .15, 5, True, 6., 0., -4., .07, 0., 0.)
        side = replace(primary, id=8, x=7.8, y=20.2, sigma=.18, unseen_s=.1, last_seen=5.9)
        fused = _combined([primary, side])
        self.assertTrue(fused.motion_support)
        self.assertLess(min(y for x, y in fused.support), 15.)  # 静态扫掠仍然保留
        self.assertGreater(min(y for x, y in fused.motion_support), 19.)
        self.assertGreater(max(y for x, y in fused.motion_support), 20.5)  # 侧视的最后实测点
        # 摩托车还未到达时，主车已通过交叉点。重复计入未来的边缘会产生假冲突。
        self.assertFalse(self.predict([fused]).yielding)
        self.assertTrue(self.predict([replace(fused, motion_support=())]).yielding)
