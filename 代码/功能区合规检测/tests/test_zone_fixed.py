"""仅使用模拟接地点检查多相机、跨帧静态障碍融合。"""
import json
import math
import unittest

from zone_fixed import FixedMap


def observation(x, **changes):
    return dict(kind="锥桶", foot_xy=[x, 2.], camera_id="0", box=[8, 40, 12, 32]) | changes


class FixedMapTests(unittest.TestCase):
    def test_repeated_image_and_multiple_views_count_once(self):
        fixed = FixedMap()
        rows = [observation(0., sha256="front"), observation(.1, camera_id="1", sha256="side")]
        for t in (0., .2, .4):
            fixed.update(t, rows)
        fixed.update(.6, [observation(.1, file="a.png")])
        self.assertEqual(fixed.results(), [])
        fixed.update(.8, [observation(.1, file="b.png")])
        point, = fixed.results()
        self.assertEqual((point["votes"], point["cameras"]), (3, ["0", "1"]))
        self.assertEqual((point["first_s"], point["last_s"]), (0., .8))
        self.assertEqual(point["file"], "a.png")

    def test_neighboring_cones_in_one_camera(self):
        fixed = FixedMap()
        for t in (0., .2, .4):
            image = str(t)
            fixed.update(t, [observation(1., sha256=image),
                             observation(1.5, sha256=image, box=[80, 40, 12, 32])])
        left, right = fixed.results()
        self.assertNotEqual(left["id"], right["id"])
        self.assertEqual((left["xy"], right["xy"]), ([1., 2.], [1.5, 2.]))

    def test_far_depth_error_keeps_one_landmark_but_separate_boxes_win(self):
        for kind, offset in (("锥桶", 1.), ("水马", 1.8)):
            with self.subTest(kind=kind):
                fixed = FixedMap()
                for i in range(10):
                    fixed.update(i*.25, [observation(0., kind=kind, camera_id=str(i % 2))])
                distant = observation(offset, kind=kind, camera_id="3", camera_xy=[-10., 2.])
                for t in (3., 3.25, 3.5):
                    fixed.update(t, [distant])
                one, = fixed.results()
                self.assertEqual((one["xy"], one["merged_ids"]), ([0., 2.], ["F02"]))
                fixed.update(4., [distant, observation(0., kind=kind, camera_id="3", box=[60, 40, 12, 32])])
                self.assertEqual(len(fixed.results()), 2)

    def test_near_or_side_by_side_tracks_are_not_depth_duplicates(self):
        for origin in ([-3., 2.], [1., -10.], None):
            fixed = FixedMap()
            for i in range(10):
                fixed.update(i*.25, [observation(0., camera_id=str(i % 2))])
            for t in (3., 3.25, 3.5):
                fixed.update(t, [observation(1., camera_xy=origin)])
            self.assertEqual(len(fixed.results()), 2)

    def test_barrier_endpoints_and_outlier(self):
        fixed = FixedMap()
        for n, x in enumerate((9.4, 10.6, 10., 10., 11.4)):
            fixed.update(n*.25, [observation(x, kind="水马")])
        point, = fixed.results()
        self.assertEqual((point["votes"], point["xy"], point["last_s"]), (4, [10., 2.], .75))
        self.assertIsNone(point["file"])
        json.dumps(point, allow_nan=False)

    def test_invalid_or_short_lived_observations(self):
        fixed = FixedMap()
        for t in (0., .15, .3, .8, 1., 1.2):
            fixed.update(t, [observation(0., kind="银色车"), observation(2., clipped=True),
                             observation(math.nan), observation(4., foot_xy=None),
                             observation(6., clipped=t >= .4)])
        self.assertEqual(fixed.results(), [])
