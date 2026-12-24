"""多相机视觉避障。以下图形是带已知几何的合成样本，无需 SDK 连接。"""
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from perception.hazards import Hazard, HazardTracker
from perception.settings import CAR_LENGTH, CAR_WIDTH


def camera(key="front", yaw=0):
    return dict(id=key, position=dict(x=1.67, y=0., z=1.91),
                orientation=dict(ori_z=yaw), image_width=640, image_height=480,
                intrinsic_matrix=[123.168, 0, 320, 0, 123.168, 240, 0, 0, 1])


def sample(t, *, x=0., yaw=0., cams=()):
    return dict(scene_status=dict(used_time=t), pose_gnss=dict(pos_x=x, pos_y=0., ori_z=yaw),
                sensor=dict(ego_rgb_cams=list(cams) or [camera()]))


def road():
    return np.full((480, 640, 3), (120, 145, 160), np.uint8)


def cone(u=320, bottom=260):
    frame = road()
    cv2.fillConvexPoly(frame, np.int32([[u, bottom-8], [u-3, bottom], [u+3, bottom]]), (5, 93, 240))
    cv2.line(frame, (u-1, bottom-4), (u+1, bottom-4), (235, 235, 235))
    return frame


def draw_cone(frame, u, bottom, half, height):
    cv2.fillConvexPoly(frame, np.int32([[u-half, bottom], [u+half, bottom], [u, bottom-height]]),
                       (5, 93, 240))
    line = bottom-height//2
    cv2.line(frame, (u-1, line), (u+1, line), (235, 235, 235))


def car(frame, u, paint=(148, 138, 125)):
    cv2.rectangle(frame, (u-47, 245), (u+46, 273), paint, -1)
    cv2.rectangle(frame, (u-35, 246), (u+34, 255), (91, 51, 23), -1)
    for x in (u-30, u+30):
        cv2.circle(frame, (x, 273), 6, (48, 28, 21), -1)
    return frame


class HazardTests(unittest.TestCase):
    def setUp(self):
        self.tracker = HazardTracker()

    def see(self, t, image, **kwargs):
        return self.tracker.observe(sample(t, **kwargs), {"front": image})

    def test_cone_projection_and_rotation(self):
        hit, = self.see(0, cone(), yaw=90.)
        self.assertEqual(hit.kind, "barrier")
        self.assertAlmostEqual(hit.x, 0., delta=.1)
        self.assertAlmostEqual(hit.y, -1.67-123.168*1.91/20, delta=.1)
        self.assertFalse(hit.confirmed)
        self.assertLess(hit.radius, .5)

    def test_roadblock_and_white_lines(self):
        frame = road()
        frame[260:280, 290:350] = (5, 55, 240)
        for x in (300, 320, 340):
            frame[260:280, x:x+10] = 235
        hit, = self.see(0., frame)
        self.assertEqual(hit.kind, 'barrier')
        self.assertGreater(hit.radius, 1.3)

    def test_collinear_cones_on_road_and_touching_near_tip(self):
        for bottom in (263, 266, 270):
            with self.subTest(bottom=bottom):
                image = road()
                draw_cone(image, 320, 254, 2, 5)
                draw_cone(image, 320, bottom, 3, 8)
                hits = HazardTracker().observe(sample(0.), {"front": image})
                near, far = sorted(hits, key=lambda h: h.x)
                for hit, v in ((near, bottom), (far, 254)):
                    self.assertEqual(hit.kind, 'barrier')
                    self.assertAlmostEqual(hit.x, 1.67+123.168*1.91/(v-240), delta=.1)
                self.assertLess(far.radius, .45)

    def test_single_wide_reflective_band_is_not_split(self):
        image = road()
        draw_cone(image, 320, 315, 9, 30)
        image[294:306, 312:329] = 235
        hit, = self.see(0., image)
        self.assertEqual(hit.kind, 'barrier')
        self.assertAlmostEqual(hit.x, 1.67+123.168*1.91/75, delta=.1)

    def test_three_touching_bases_are_visible_on_first_frame(self):
        frame = road()
        for u in (315, 320, 325):
            draw_cone(frame, u, 259, 2, 7)
        for i in range(2):
            frame[305, 0] = i
            hits = self.see(.2*i, frame)
            self.assertEqual(len(hits), 3)
            for hit, y in zip(sorted(hits, key=lambda h: h.y), (-.5, 0., .5)):
                self.assertAlmostEqual(hit.y, y, delta=.05)
                self.assertEqual(hit.confirmed, bool(i))

    def test_fence_adjacent_cones_are_separate(self):
        frame = road()
        for u in (303, 337):
            draw_cone(frame, u, 261, 3, 8)
        for i in range(6):
            frame[253:264, 305+5*i:310+5*i] = (5, 55, 240) if i%2 == 0 else 235
        hits = self.see(0., frame)
        left, center, right = sorted(hits, key=lambda h: h.y)
        self.assertGreater(center.radius, 1.2)
        self.assertAlmostEqual(center.y, 0., delta=.1)
        for hit in (left, right):
            self.assertEqual(hit.kind, 'barrier')
            self.assertLess(hit.radius, .5)
            self.assertAlmostEqual(abs(hit.y), 1.6, delta=.2)

    def test_distant_cone_survives_pixel_quantization_without_repeated_votes(self):
        image = road()
        draw_cone(image, 320, 253, 2, 5)
        for i in range(4):
            hit, = self.see(.2*i, image, x=.3*i)
            self.assertFalse(hit.confirmed)
        fresh = road()
        draw_cone(fresh, 320, 254, 2, 5)
        hit, = self.see(.8, fresh, x=1.2)
        self.assertTrue(hit.confirmed)
        self.assertAlmostEqual(hit.x, 20., delta=.6)

    def test_far_cone_depth_step_does_not_duplicate_tracks(self):
        # 两只远锥接地点同时跳一行，近锥与一只远锥共线。相机交接不能合并或复制目标。
        cams = (camera("front"), camera("aux"))
        for i, bottom in enumerate((252, 252, 253, 253)):
            frame = road()
            draw_cone(frame, 320, bottom, 1, 5)
            draw_cone(frame, 324, bottom, 1, 5)
            draw_cone(frame, 320, 264+i, 3, 8)
            frame[305, 0] = i
            hits = self.tracker.observe(sample(.2*i, x=.3*i, cams=cams), dict(front=frame, aux=frame))
            self.assertEqual(len(hits), 3)
            self.assertEqual({h.track_id for h in hits}, {1, 2, 3})
            self.assertEqual(sum(h.x > 18. for h in hits), 2)
            self.assertTrue(all(h.confirmed == bool(i) for h in hits))

    def test_partial_overlap_preserves_neighboring_cone(self):
        cams = (camera("front"), camera("aux"))
        front, aux = road(), road()
        for frame in (front, aux):
            draw_cone(frame, 315, 259, 2, 7)
        draw_cone(aux, 320, 259, 2, 7)
        hits = self.tracker.observe(sample(0., cams=cams), dict(front=front, aux=aux))
        self.assertEqual(len(hits), 2)
        self.assertFalse(any(h.confirmed for h in hits))

    def test_yellow_grid_road_shadow_and_red_car_do_not_create_barriers(self):
        frame = road()
        frame[254:315, :280] = (65, 57, 54)
        for x in range(5, 240, 40):
            cv2.line(frame, (x, 258), (x+45, 313), (10, 217, 250), 5)
            cv2.line(frame, (x, 313), (x+45, 258), (10, 217, 250), 5)
        frame[245:285, 310:415] = (20, 20, 172)
        frame[245:257, 331:394] = (91, 51, 23)
        frame[310:325, 300:380] = (55, 42, 36)
        cv2.line(frame, (340, 260), (468, 350), (240, 240, 240), 3)
        hit, = self.see(0., frame)
        self.assertEqual(hit.kind, "parked")
        self.assertAlmostEqual(hit.radius, math.hypot(CAR_LENGTH, CAR_WIDTH)/2)

    def test_painted_car_separate_from_silver_car_and_cone(self):
        for paint in ((20, 20, 172), (23, 154, 23), (190, 15, 15)):
            with self.subTest(paint=paint):
                image = car(car(cone(), 185, paint), 450)
                hits = HazardTracker().observe(sample(0.), {"front": image})
                self.assertCountEqual([h.kind for h in hits], ["parked", "barrier", "vehicle"])

    def test_painted_car_two_cameras_jitter_and_dropout(self):
        cams = (camera("front"), camera("aux"))
        for i, u in enumerate((320, 322, 319, 321, 318)):
            images = dict(front=car(road(), u, (20, 20, 172)), aux=car(road(), u+1))
            hit, = self.tracker.observe(sample(i*.2, cams=cams), images)
            self.assertEqual(hit.confirmed, i > 0)
            self.assertEqual(hit.kind, "parked")
            self.assertFalse(hit.moving)
            self.assertEqual(hit.track_id, 1)
        self.assertEqual(self.see(4., road()), (hit,))
        self.assertEqual(self.see(4.9, road()), ())

    def test_painted_car_can_move(self):
        for i in range(5):
            hit, = self.see(i*.2, car(road(), 280+i*20, (20, 20, 172)))
        self.assertEqual(hit.kind, "parked")
        self.assertTrue(hit.moving and hit.confirmed)
        self.assertLess(hit.vy, -2.)
        self.assertEqual(self.see(1.8, road()), ())

    def test_sparse_painted_motion_and_intrusive_projection_step(self):
        # 大角度相机切换，一次强跳变夹在小幅定位波动中。
        positions = [(41.77, 17.63), (41.37, 17.53), (41.70, 17.71),
                     (40.56, 16.30), (40.30, 16.62)]
        for i, (x, y) in enumerate(positions):
            t = .2*i
            hit = Hazard(x-23., y-15., 2.5, 0., 0., 'parked', t)
            frame = road()
            frame[301, 0] = i
            with patch('perception.hazards._detections', return_value=[hit]):
                target, = self.see(t, frame)
            self.assertFalse(target.moving)
        # 稀疏实测的横穿或纵向接近要能跟踪，不能把真实起步滤掉。
        for vx, vy in ((0., 3.), (-2., 0.)):
            self.tracker = HazardTracker()
            for i in range(4):
                t = .5*i
                hit = Hazard(16.+vx*t, -2.+vy*t, 2.5, 0., 0., 'parked', t)
                frame[301, 0] = i
                with patch('perception.hazards._detections', return_value=[hit]):
                    target, = self.see(t, frame)
            self.assertTrue(target.moving)
            self.assertGreater(vx*target.vx+vy*target.vy, 1.)

    def test_moving_silver_occluded_by_paint_does_not_transfer_velocity(self):
        silver = list(self._track([-2., -1., 0.], kind='vehicle'))[-1]
        self.assertTrue(silver.moving)
        red = Hazard(8., 1., 2.5, 0., 0., 'parked', .6)
        with patch('perception.hazards._detections', return_value=[red]):
            hits = self.see(.6, road())
        self.assertEqual(len(hits), 2)
        self.assertIn(silver, hits)
        self.assertFalse(next(h for h in hits if h.kind == 'parked').moving)

    def _track(self, offsets, *, stationary=(), kind='parked'):
        # 注入世界坐标测量，仅隔离图像投影，保留时间、关联、估速、过期等真实逻辑。
        for i, y in enumerate(offsets):
            t = i*.2
            image = road()
            image[300, 0] = i
            hit = Hazard(8., y, 2.5, 0., 0., kind, t)
            with patch('perception.hazards._detections', return_value=[hit]):
                known, = self.tracker.observe(sample(t), {'front': image}, stationary)
            yield known

    def test_mapped_car_recovers_from_false_motion_and_keeps_occupancy(self):
        data = [-4., -3., -2., -1., 0., .06, -.03, .16, .08, -.09]
        hits = list(self._track(data, stationary=((8., 0.),)))
        self.assertTrue(any(h.moving for h in hits[:5]))
        for h in hits[-3:]:
            self.assertEqual(h.track_id, hits[0].track_id)
            self.assertTrue(h.confirmed and not h.moving)
            self.assertEqual((h.vx, h.vy), (0., 0.))
            self.assertLess(abs(h.y), .1)

    def test_painted_car_lock_rejects_jumps_and_unlocks_when_leaving(self):
        for targets in ((), ((8., 0.),)):
            with self.subTest(stationary=targets):
                self.tracker = HazardTracker()
                data = [0., .01, -.08, .04, 1.6, -.05, 0., .35, .70, 1.05]
                hits = list(self._track(data, stationary=targets))
                self.assertFalse(any(h.moving for h in hits[:7]))
                self.assertTrue(hits[-1].moving)
                self.assertGreater(hits[-1].vy, 1.5)
                self.assertEqual(hits[-1].track_id, hits[0].track_id)

    def test_paint_anchor_does_not_pin_silver_vehicle(self):
        hits = list(self._track([-1.2, -.75, -.3, .15, .6], stationary=((8., 0.),),
                                kind='vehicle'))
        self.assertTrue(hits[-1].moving)
        self.assertGreater(hits[-1].vy, 2.)

    def test_wheel_and_grid_without_silver_body_are_not_a_car(self):
        frame = road()
        frame[290:376, 322:472] = (75, 66, 59)
        cv2.circle(frame, (347, 306), 16, (83, 42, 22), -1)
        cv2.line(frame, (330, 350), (460, 376), (25, 19, 13), 6)
        self.assertEqual(self.see(0., frame), ())

    def test_silver_car_clipped_at_bottom_and_right_edge(self):
        frame = road()
        frame[244:430, 385:] = (148, 138, 125)
        frame[254:305, 420:615] = (91, 51, 23)
        frame[370:420, 405:609] = (48, 28, 21)
        hit, = self.see(0., frame)
        self.assertEqual(hit.kind, "vehicle")
        self.assertLess(math.hypot(hit.x, hit.y), 5.)

    def test_sparse_silver_observations_still_estimate_motion(self):
        for i in range(4):
            hit, = self.see(i*.53, car(road(), 260+24*i))
        self.assertTrue(hit.confirmed and hit.moving)
        self.assertLess(hit.vy, -2.)

    def test_distant_silver_pixel_jitter_and_real_motion(self):
        # 从约 20 米的同一距离看静止车、横穿车和靠近的车。地面纹理在变，
        # 低分辨率下车轮接地点可能连续数帧落在同一像素。
        for vx, vy in ((0., 0.), (0., 2.), (-2., 0.)):
            tracker = HazardTracker()
            for i in range(9):
                t, ego = .2*i, .3*i
                image = road()
                image[305, 0] = i
                scale = 123.168/(20.+vx*t-.925-ego-1.67)
                u, bottom = 320-round((vy*t-2.)*scale), 240+round(1.91*scale)
                w, h, r = round(2.3*scale), round(1.68*scale), round(.27*scale)
                image[bottom-h:bottom-r+1, u-w:u+w+1] = (148, 138, 125)
                image[bottom-h+1:bottom-h+h//3+1, u-3*w//4:u+3*w//4+1] = (91, 51, 23)
                for p in (u-2*w//3, u+2*w//3):
                    cv2.circle(image, (p, bottom-r), r, (48, 28, 21), -1)
                hit, = tracker.observe(sample(t, x=ego), {"front": image})
                if not (vx or vy):
                    self.assertFalse(hit.moving, i)
            self.assertTrue(hit.confirmed)
            if vx or vy:
                self.assertTrue(hit.moving)
                self.assertGreater(vx*hit.vx+vy*hit.vy, 1.)

    def test_partial_silver_car_behind_painted_car_both_sides(self):
        image = road()
        image[243:263, 241:302] = (148, 138, 125)
        image[244:251, 249:294] = (91, 51, 23)
        for p in (251, 292):
            cv2.circle(image, (p, 262), 3, (48, 28, 21), -1)
        image[244:272, 276:365] = (20, 20, 172)
        image[245:254, 287:354] = (91, 51, 23)
        for p in (290, 350):
            cv2.circle(image, (p, 271), 5, (48, 28, 21), -1)
        for sign in (-1, 1):
            tracker = HazardTracker()
            for i in range(2):
                image[305, 0] = i
                hits = tracker.observe(sample(.2*i, x=.9), {'front': image[:, ::sign]})
            silver, = [h for h in hits if h.kind == 'vehicle']
            self.assertTrue(silver.confirmed and not silver.moving)
            self.assertLess(math.hypot(silver.x-13., silver.y-sign*3.8), 1.5)

    def test_repeated_occupancy_without_votes_and_expiry_after_moving_away(self):
        hit, = self.see(0., cone())
        repeated, = self.see(.7, cone())
        self.assertFalse(repeated.confirmed)
        self.assertEqual(repeated.track_id, hit.track_id)
        self.assertEqual(self.see(1.4, cone(), x=.8), ())

    def test_two_cameras_one_time_do_not_confirm_or_duplicate(self):
        frame = cone()
        cams = (camera("front"), camera("aux"))
        hit, = self.tracker.observe(sample(0., cams=cams), dict(front=frame, aux=frame))
        self.assertFalse(hit.confirmed)
        hit, = self.see(.2, cone(321))
        self.assertTrue(hit.confirmed)
        self.assertEqual(self.tracker.snapshot, (hit,))
        self.assertEqual(self.see(1., road()), (hit,))
        self.assertEqual(self.see(5.3, road()), ())

    def test_approaching_cone_compensates_ego_motion(self):
        for i, row in enumerate((260, 261, 262, 263, 264, 265)):
            distance = 123.168*1.91/(row-240)
            hit, = self.see(i*.2, cone(bottom=row), x=14.-distance-1.67)
            self.assertAlmostEqual(hit.x, 14., delta=.1)
            self.assertFalse(hit.moving)

    def test_two_cars_crossing_and_stationary(self):
        for i in range(5):
            hits = self.see(i*.2, car(car(road(), 180+i*16), 453))
            self.assertEqual(len(hits), 2)
        moving, fixed = sorted(hits, key=lambda h: -h.y)
        self.assertTrue(moving.confirmed and moving.moving)
        self.assertLess(moving.vy, -2.)
        self.assertTrue(fixed.confirmed and not fixed.moving)
        for i in range(1, 10):
            hits = self.see(.8+i*.2, car(car(road(), 244), 453))
        moving, fixed = sorted(hits, key=lambda h: -h.y)
        self.assertTrue(moving.moving)
        self.assertEqual(moving.vy, 0.)
        self.assertEqual(len(self.see(3., road())), 2)
        self.assertEqual(self.see(3.7, road()), (fixed,))
        self.assertEqual(self.see(5.2, road()), ())

    def test_time_reversal_and_missing_observation_never_make_votes(self):
        first = self.see(.3, car(road(), 315))
        self.assertTrue(first)
        self.assertEqual(self.see(.1, car(road(), 314)), first)
        self.assertEqual(self.tracker.observe(sample(.4), {}), first)
        self.assertEqual(self.tracker.observe(sample(.97), {}), ())

    def test_recorded_painted_car_at_camera_overlap_if_available(self):
        base = Path(__file__).resolve().parents[1]/"runs"/"20261220_190801_973128"
        if not (base/"samples"/"00080.json").is_file():
            self.skipTest("未保留该轮巡检照片")
        for i in range(53, 81):
            row = json.loads((base/"samples"/f"{i:05}.json").read_text("utf8"))
            images = {str(k): cv2.imdecode(np.fromfile(base/"frames"/f"{i:05}_{k:02}.png", np.uint8), 1)
                      for k in (0, 2)}
            hits = self.tracker.observe(row, images)
            if i >= 58:
                target, = [h for h in hits if 23 < h.x < 30 and 7 < h.y < 14]
                self.assertEqual(target.kind, "parked")
                self.assertTrue(target.confirmed and not target.moving)
                self.assertLess(math.hypot(target.x-26.77, target.y-10.15), 1.7)

    def test_recorded_silver_car_before_turn_if_available(self):
        base = Path(__file__).resolve().parents[1]/"runs"/"20261220_190801_973128"
        if not (base/"samples"/"00223.json").is_file():
            self.skipTest("未保留该轮巡检照片")
        for i in range(199, 224):
            row = json.loads((base/"samples"/f"{i:05}.json").read_text("utf8"))
            frame = cv2.imdecode(np.fromfile(base/"frames"/f"{i:05}_00.png", np.uint8), 1)
            hits = self.tracker.observe(row, {"0": frame})
        self.assertTrue(any(h.moving and h.kind == "vehicle" and 42 < h.x < 49 for h in hits))
        self.assertFalse(any(h.confirmed and h.kind == "barrier" for h in hits))

    def _dec22(self, index, cameras):
        base = Path(__file__).resolve().parents[1]/"runs"/"20261222_122247_344909"
        sample_path = base/"samples"/f"{index:05}.json"
        if not sample_path.is_file():
            self.skipTest("未保留本轮巡检记录")
        row = json.loads(sample_path.read_text("utf8"))
        frames = {}
        for k in cameras:
            path = base/row["images"][k]["file"]
            if not path.is_file():
                self.skipTest("未保留本轮巡检照片")
            frames[str(k)] = cv2.imdecode(np.fromfile(path, np.uint8), 1)
        self.recorded_time = row["scene_status"]["used_time"]
        return self.tracker.observe(row, frames)

    def test_recorded_distant_vehicle_does_not_leave_stationary_copy(self):
        for i in range(179, 196):
            hits = self._dec22(i, (0, 2))
            cars = [h for h in hits if h.kind == "vehicle" and 42 < h.x < 49]
            self.assertEqual(len(cars), 1, i)
        self.assertTrue(cars[0].moving)
        self.assertLess(cars[0].y, 12.)

    def test_recorded_red_car_on_grid_and_passing_vehicle(self):
        for i in range(264, 349):
            hits = self._dec22(i, (2,))
            parked, = [h for h in hits if h.kind == "parked" and
                       math.hypot(h.x-40.23, h.y-13.34) < 1.25]
            self.assertFalse(parked.moving)
            self.assertFalse(any(h.kind == "vehicle" and math.hypot(h.x-40.24, h.y-16.62) < 1.1
                                 for h in hits), i)
            if i == 293:
                self.assertTrue(any(h.kind == "vehicle" and h.confirmed and 35 < h.x < 39
                                    and 17 < h.y < 21 for h in hits))

    def test_recorded_oncoming_vehicle_stays_visible_at_frame_edge(self):
        for i in range(336, 350):
            hits = self._dec22(i, (0, 1))
            approach, = [h for h in hits if h.kind == "vehicle" and 43 < h.x < 49]
            if i == 342:
                visible_id = approach.track_id
            if i >= 342:
                self.assertEqual(approach.track_id, visible_id)
                self.assertTrue(approach.moving, i)
                self.assertLess(approach.vy, -.5)
            if i >= 348:
                self.assertLess(approach.y, 20.)
                self.assertAlmostEqual(approach.seen_s, self.recorded_time)
