"""以固定检测框隔离推理精度，检查时序、目标几何和避障输入。"""

import math
import unittest
from concurrent.futures import Future
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
from shapely import Point

import config
from navigation.obstacle_map import ObstacleMap
from perception.camera import GroundProjection
from perception.vehicle_stream import VehicleStream, project_vehicle
from perception.yolo import VehicleBox
from tests.drive_model import Inline
from tests.test_obstacle_vision import _blank, _camera


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.img = _blank()
        self.cam = dict(_camera(), id="front", frame_shape=list(self.img.shape))
        self.model = GroundProjection.from_camera(self.cam, self.img.shape)
        self.box = VehicleBox(290, 235, 60, 40, 0.41)
        self.origin = (0., 0., 0.)
        self.detector = Mock(return_value=[self.box])
        self.stream = VehicleStream(self.detector, Inline(), [])

    def offer(self, t, pose=None):
        self.stream.offer(0, t, pose or self.origin, self.cam, self.img)
        return self.stream.poll(t, pose or self.origin)

    def test_rejects_overheight_facades_before_they_can_trigger_braking(self):
        # 23.09 s、27.41 s，两次整楼误检的框底都投到了墙前。
        for box in (VehicleBox(421, 0, 219, 272, .93), VehicleBox(449, 1, 188, 276, .84)):
            self.assertIsNone(project_vehicle(box, self.model, self.img.shape))
        car = VehicleBox(244, 241, 87, 28, .81)
        self.assertIsNotNone(project_vehicle(car, self.model, self.img.shape))

    def test_recorded_hood_boxes_never_enter_tracking_even_on_first_frame(self):
        # 本轮 50.45 秒和停稳以后。同一引擎盖框底在倒数第一、二行之间跳动。
        for t, box in ((50.45, VehicleBox(192, 427, 261, 51, .383)),
                       (51.26, VehicleBox(188, 427, 258, 52, .401)),
                       (52.89, VehicleBox(188, 427, 259, 51, .364)),
                       (53.43, VehicleBox(188, 427, 259, 51, .358))):
            self.detector.return_value = [box]
            self.stream.offer(0, t, self.origin, self.cam, self.img, ego_size=(4.814, 2.18))
            self.stream.poll(t, self.origin)
            self.assertEqual(self.stream.poll(t + .07, self.origin), [])
            record, = self.stream.records
            self.assertEqual(record["hood_rejected"], 1)
            self.assertEqual(record["accepted"], [])
            self.assertEqual(record["projection_rejected"], 0)
        self.assertEqual(self.stream.hood_rejected, 4)

    def test_hood_filter_scales_and_preserves_real_near_vehicles(self):
        hood = VehicleBox(192, 427, 261, 51, .95)
        for scale in (1, 2):
            shape = (480 * scale, 640 * scale, 3)
            model = GroundProjection.from_camera(self.cam, shape)
            box = VehicleBox(hood.x * scale, hood.y * scale, hood.w * scale, hood.h * scale, hood.score)
            self.assertIsNone(project_vehicle(box, model, shape, ego_size=(4.814, 2.18)))
            self.assertIsNotNone(project_vehicle(box, model, shape, front=False))
            self.assertIsNotNone(project_vehicle(replace(box, x=5 * scale), model, shape))
            self.assertIsNotNone(project_vehicle(replace(box, y=280 * scale, h=198 * scale), model, shape))
            self.assertIsNotNone(project_vehicle(box, model, shape, ego_size=(7.2, 2.18)))
        # 同一帧同时检测到前车和本车，前车仍要进入地图。
        self.detector.return_value = [hood, self.box]
        self.offer(1.)
        item, = self.stream.poll(1.05, self.origin)
        self.assertGreater(item.x, 6.)
        self.assertEqual(self.stream.records[0]["hood_rejected"], 1)

    def _facade(self):
        # 20261222_140222_908394，前视在 22.3314 秒将左侧楼角识别为车。
        wall = dict(pos_x=578.7, pos_y=35.66, length=49.4, width=18.23, ori_z=0.)
        self.stream = VehicleStream(self.detector, Inline(), [wall])
        self.detector.return_value = [VehicleBox(0, 2, 190, 415, .574)]
        self.start = (607.355, 45.645, -math.radians(225))
        self.offer(0., self.start)
        track, = self.stream.poll(.06, self.start)
        self.assertTrue(track.wall_suspect)
        self.assertFalse(track.confirmed)
        self.assertAlmostEqual(track.x, 603.51, places=2)
        self.assertAlmostEqual(track.y, 46.05, places=2)
        return track

    def _left_review(self, t, *, blank=False, boxes=()):
        stopped = (605.976, 47.024, -math.radians(225))
        side = (*stopped[:2], stopped[2] + math.pi / 2)
        cam = {**self.cam, "id": "left", "position": dict(x=1.09, y=0., z=1.91)}
        self.detector.return_value = []
        self.img[0, 0] = int(t * 100) % 256
        self.stream.offer(0, t, stopped, self.cam, self.img.copy())
        self.stream.poll(t, stopped)
        pixels = np.zeros_like(self.img)
        if not blank:
            pixels[:] = 110
            pixels[:, ::5] = 48
            pixels[0, 0] = int(t * 100) % 256
        self.detector.return_value = list(boxes)
        self.stream.offer(-1, t, side, cam, pixels)
        self.stream.poll(t, stopped)
        return self.stream.poll(t + .04, stopped)

    def test_close_facade_needs_independent_clear_view_after_stopping(self):
        first = self._facade()
        # 侧图过暗、遮挡和没有新图都不能提供空票。原来的前视落地点已进入盲区。
        self.assertTrue(self._left_review(.25))
        self.assertTrue(self._left_review(.50, blank=True))
        self.assertTrue(self._left_review(.75, boxes=[VehicleBox(370, 320, 95, 160, .7)]))
        self.assertTrue(self._left_review(1.))
        self.assertTrue(self._left_review(1.25))
        self.assertTrue(self.stream.poll(1.4, (605.976, 47.024, self.start[2])))
        self.assertEqual(self._left_review(1.50), [])
        review, = self.stream.cleared
        self.assertEqual((review["track"], review["view"], review["frames"]), (first.id, -1, 3))
        self.assertEqual(self.stream.maps[0].predict_at(2.), [])

    def test_consistent_near_wall_car_is_never_erased_by_another_view(self):
        first = self._facade()
        self.img[0, 0] = 25
        self.offer(.25, self.start)
        second, = self.stream.poll(.3, self.start)
        self.assertEqual(second.hits, 2)
        self.assertFalse(second.confirmed)
        self.img[0, 0] = 50
        self.offer(.50, self.start)
        third, = self.stream.poll(.55, self.start)
        self.assertTrue(third.confirmed)
        self.assertFalse(self.stream.maps[0].clear_candidate(first))
        for t in (.80, 1.05, 1.30):
            current, = self._left_review(t)
            self.assertEqual(current.id, first.id)
            self.assertTrue(current.confirmed)

    def test_similar_edge_box_without_nearby_wall_and_normal_car_stay_ordinary(self):
        self._facade()
        tall = project_vehicle(self.detector.return_value[0], self.model, self.img.shape)
        car = project_vehicle(VehicleBox(0, 252, 190, 165, .65), self.model, self.img.shape)
        assert tall is not None and car is not None
        offsite, _ = self.stream.gate.filter((0., 0., 0.), self.cam, [tall])
        near, _ = self.stream.gate.filter(self.start, self.cam, [car])
        self.assertFalse(offsite[0].wall_suspect)
        self.assertFalse(near[0].wall_suspect)

    def test_pose_at_capture_not_pose_at_delivery_and_no_repeat_vote(self):
        self.assertEqual(self.offer(1.), [])
        turned = (1., 0., math.pi / 2)
        first, = self.stream.poll(1.1, turned)
        d = project_vehicle(self.box, self.model, self.img.shape)
        assert d is not None
        self.assertAlmostEqual(first.x, d.forward)
        self.assertAlmostEqual(first.y, 0)
        self.assertFalse(first.confirmed)
        self.assertEqual(first.last_seen, 1.)
        same, = self.stream.poll(1.15, turned)
        self.assertEqual(same.hits, 1)
        self.assertEqual(self.detector.call_count, 1)
        self.offer(1.2)
        second, = self.stream.poll(1.25, self.origin)
        self.assertEqual(second.id, first.id)
        self.assertTrue(second.confirmed)

    def test_no_wait_backlog_or_reuse_after_close(self):
        waiting = Future()
        pool = Mock()
        pool.submit.return_value = waiting
        self.stream = VehicleStream(self.detector, pool, [])
        for i in range(8):
            self.assertEqual(self.offer(i * 0.05), [])
        pool.submit.assert_called_once()
        self.assertAlmostEqual(self.stream.latest[0].time, 0.35)
        self.stream.close()
        self.assertTrue(waiting.cancelled())
        self.assertFalse(self.stream.latest or self.stream.jobs)

    def test_stale_output_never_votes_and_stationary_first_frame_can_retry(self):
        self.offer(0.)
        late = config.YOLO_MAX_AGE_S + 0.05
        self.assertEqual(self.stream.poll(late, self.origin), [])
        self.assertTrue(self.stream.records[0]["stale"])
        self.assertFalse(self.stream.ready)
        observed, = self.stream.poll(late + 0.02, self.origin)
        self.assertEqual(observed.hits, 1)
        self.assertTrue(self.stream.ready)
        self.stream.poll(4., self.origin)
        with self.assertRaisesRegex(ValueError, "未刷新"):
            self.stream.poll(4.1, (2., 0., 0.))

    def test_building_rejection_is_logged(self):
        walls = [dict(pos_x=10, pos_y=0, length=5, width=6, ori_z=35)]
        self.stream = VehicleStream(self.detector, Inline(), walls)
        self.offer(0.)
        self.assertEqual(self.stream.poll(0.1, self.origin), [])
        self.assertEqual(self.stream.records[0]["building_rejected"], 1)
        self.assertEqual(self.stream.rejected, 1)

    def test_front_worker_timeout_cannot_be_masked_by_later_frames(self):
        pool = Mock()
        pool.submit.return_value = Future()
        self.stream = VehicleStream(self.detector, pool, [])
        self.offer(0.)
        with self.assertRaisesRegex(ValueError, "持续超时"):
            self.offer(config.YOLO_TIMEOUT_S + 0.1)
        self.assertFalse(self.stream.ready)
        self.stream.close()

    def test_start_recheck_discards_late_job_and_never_votes_twice(self):
        self.offer(0.)
        first, = self.stream.poll(0.1, self.origin)
        self.assertTrue(self.stream.ready)
        self.stream.offer(0, 0.2, self.origin, self.cam, self.img, recheck_stamp=0.)
        self.stream.poll(0.2, self.origin)
        # 帧间隔比识别超时还长，旧结果不能恢复起步资格。
        self.stream.offer(0, 2., self.origin, self.cam, self.img, recheck_stamp=0.)
        self.stream.poll(2., self.origin)
        self.assertFalse(self.stream.ready)
        second, = self.stream.poll(2.1, self.origin)
        self.assertTrue(self.stream.ready)
        self.assertEqual((second.id, second.hits), (first.id, 1))
        self.assertFalse(second.confirmed)

    def test_ground_projection_keeps_aisle_and_rejects_invalid_bottom(self):
        for y in (150, 209, 440):
            self.assertIsNone(project_vehicle(replace(self.box, y=y), self.model, self.img.shape))
        self.detector.return_value = [replace(self.box, x=x) for x in (168, 408)]
        self.offer(0.)
        left, right = self.stream.poll(0.1, self.origin)
        self.assertGreater(left.y, right.y)
        for tr in (left, right):
            self.assertGreater(tr.shape.distance(Point(tr.x, 0)), 1.6)
            self.assertTrue(tr.shape.covers(Point(tr.x, tr.y + 1)))

    def test_moving_car_sweeps_future_space_while_stationary_car_stays_put(self):
        view = ObstacleMap()
        car = project_vehicle(self.box, self.model, self.img.shape)
        assert car is not None
        for i in range(13):
            t = i / 10
            view.update(t, (t, 0., 0.), [
                replace(car, forward=10 - t, right=-4., sigma=0.12),
                replace(car, forward=7 - t, right=2.6 - 1.6 * t, sigma=0.12),
            ], self.cam)
        parked, moving = view.predict_at(1.3)
        self.assertFalse(parked.moving)
        self.assertGreater(moving.vy, 1.)
        self.assertTrue(moving.shape.covers(Point(7., moving.y + 1.5)))
