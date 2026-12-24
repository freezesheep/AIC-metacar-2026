"""世界坐标运动、静止证据、贴纸与最终数量的离线测试。"""
import math
from unittest import TestCase
from unittest.mock import patch

from detect import analyze, task_vehicles
from detection.motion import Motion, stationary
from detection.positions import PositionMap
from test_positions import camera


def hit(t, x, y, camera_id="2", ego=(0., 0.)):
    distance = math.dist((x, y), ego)
    return dict(center=[x, y], coarse=False, score=1., box=[305, 246, 30, 21],
                distance=distance, time_s=t, camera=camera_id, origin=[*ego, 1.9],
                ray=[(x-ego[0])/distance, (y-ego[1])/distance])


class MotionTest(TestCase):
    def test_changing_world_position_is_temporary_even_with_pauses(self):
        motion = Motion()
        frames = []
        for i in range(50):
            t = i*.2
            v = hit(t, 10., min(6., max(0., (t-3.)*2.5)))
            frames.append(v)
            motion.observe(v)
            if i == 25:
                x, y = motion.obstacle(t+.1)
                self.assertAlmostEqual(x, 10.)
                self.assertLess(abs(y-5.25), .6)
        self.assertTrue(all(v.get("moving") for v in frames))
        self.assertIsNotNone(motion.obstacle(10.))
        self.assertIsNone(motion.obstacle(11.))
        self.assertIsNone(Motion().obstacle(10.))

    def test_depth_error_or_moving_camera_does_not_make_parked_car_move(self):
        motion = Motion()
        samples = []
        for i in range(13):
            v = hit(i*.2, 10.+i*.26, 0., ego=(i*.35, 0.))
            motion.observe(v)
            samples.append(v)
        self.assertTrue(stationary(samples))
        self.assertFalse(any(v.get("moving") for v in samples))
        self.assertIsNone(motion.obstacle(2.4))

    def test_passing_car_cannot_leave_static_map_or_retake_targets(self):
        region = dict(id="area", type=1, pos_x=10, pos_y=0, ori_z=0, length=15, width=22)
        positions = PositionMap([region])
        model = camera(0, 0)
        for i in range(23):
            t = .2*i
            rows = []
            for y in (-6., -2.+2*t):
                v = hit(t, 10., y)
                v["box"] = [round(320-12.8*y)-15, 245, 30, 20]
                rows.append(v)
            positions.add(model, f"{i}.png", t, rows)
        only, = positions.vehicles()
        self.assertAlmostEqual(only["center"][1], -6., delta=.2)
        self.assertGreater(positions.stats["moving_views"], 0)
        self.assertIsNotNone(positions.motion.obstacle(4.4))
        self.assertEqual(len(positions.guidance()), 1)
        self.assertEqual(len(positions.reviewable), 1)

    def test_more_candidates_than_ids_use_label_and_static_support(self):
        cars = [dict(center=[i*5, 0], static_times=10+i, static_span_s=4.) for i in range(7)]
        with patch("detect.associate", side_effect=lambda v, _: v["i"]):
            selected = task_vehicles(cars, [dict(i=i, time_s=1) for i in range(6)])
        self.assertEqual(selected, cars[:6])
        self.assertEqual(task_vehicles(cars[:5], []), cars[:5])

    def test_low_confidence_keeps_count_in_analyze(self):
        car = dict(center=[3., 8.], mark="T01", zone="禁停区", report_id=None, candidate=None,
                   observations=[dict(file="a.png", time_s=2., reads=[dict(text="B-04", score=.41)])])
        snap = dict(markers=[car], hits=[], slots=[], stats=dict(bad_images=0))
        with patch("detect.recognize_all"), patch("detection.footprint.estimate", return_value={
            "status": "violation", "reasons": ["占用禁停区"]}):
            result = analyze(None, [], snap)
        self.assertEqual(result["answer"], ["B-04"])
        self.assertEqual(result["stats"]["violation_count"], 1)
        self.assertEqual(result["fallback"]["guessed_ids"], [])
        self.assertIsNone(car["report_id"])
