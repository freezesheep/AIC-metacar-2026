"""巡检地图的关联、读号、异常停车和回放。全程使用离线数据。"""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree

import numpy as np
from metacar import GearMode

from detection.tracking import Tracker, read_numbers
from main import main
from patrol import begin_loop
from replay import latest_recording, read_json
from survey import run_survey
from test_survey_drive import synthetic_scene


class MapTest(unittest.TestCase):
    def setUp(self):
        static, _, _ = synthetic_scene()
        self.tracker = Tracker(static.vla_extension.model_dump(mode="json")["regions"])

    def push(self, t, key, cars):
        sample = dict(images=[dict(id=i, file=f"frames/{key}-{i}.png", sha256=key) for i in "02"],
                      scene_status=dict(used_time=t))
        hits = [dict(camera=cam, center=xy, coarse=far, score=0.8, distance=8, box=[10, 10, 76, 33])
                for cam, xy, far in cars]
        with patch("detection.tracking.locate", return_value=hits):
            self.tracker.observe(sample, {"0": True, "2": True})

    def test_duplicate_two_cameras_and_near_view(self):
        hits = [("0", [20, 14], True), ("2", [21, 15], True)]
        self.push(0, "a", hits)
        self.push(1, "a", hits)
        self.assertEqual(self.tracker.markers(), [])
        self.assertEqual(self.tracker.duplicates, 1)
        self.push(2, "b", hits)
        coarse, = self.tracker.markers()
        self.assertTrue(coarse["coarse"])
        self.assertEqual(coarse["sightings"], 2)
        reader = Mock()
        read_numbers([coarse], reader, None)
        reader.sticker.assert_not_called()
        for n in range(3, 6):
            self.push(n, str(n), [("0", [19, 14], False), ("2", [19.1, 14.2], False)])
        row, = self.tracker.markers()
        self.assertFalse(row["coarse"])
        self.assertEqual(row["sightings"], 3)
        self.assertEqual(row["zone"], "禁停区")
        reader.sticker.return_value = "B-01", 0.9
        read_numbers([row], reader, lambda _: np.zeros((64, 96, 3), np.uint8))
        self.assertEqual(row["sticker"], "B-01")
        self.assertEqual(reader.sticker.call_count, 3)

    def test_separate_cars_boundaries_and_conflicts(self):
        for i in range(2):
            self.push(i, str(i), [("0", [12.3, 0.2], False), ("0", [14.9, 0.1], False)])
        rows = self.tracker.markers()
        self.assertEqual([r["zone"] for r in rows], ["停车区", "停车区"])
        self.assertEqual(self.tracker.zone([12.3, 2.8], False), (None, "停车区边缘"))
        self.assertEqual(self.tracker.zone([12, 4], False), (None, "待确认"))
        reader = Mock()
        reader.sticker.return_value = ("B-01", .92)
        load = lambda _: np.zeros((64, 96, 3), np.uint8)
        read_numbers(rows, reader, load)
        self.assertTrue(all(r["sticker"] is None and r["conflict"] for r in rows))
        rows = self.tracker.markers()
        reader.sticker.side_effect = [("B-01", .8), ("B-07", .8), ("B-03", .8), (None, 0)]
        read_numbers(rows, reader, load)
        self.assertTrue(all(r["sticker"] is None for r in rows))


class PatrolIntegration(unittest.TestCase):
    def test_data_flow_no_submission_and_protective_stop(self):
        static, msg, images = synthetic_scene()
        controls = []

        def stream():
            for i in range(20):
                msg.scene_status.used_time = i/15
                # 在起步前触发前方近障，之后恢复路面也不能再次启动。
                if i == 2:
                    images[0].frame = images[0].frame.copy()
                    images[0].frame[275:380, 265:375] = 0
                yield msg, images
                self.assertEqual(len(controls), i+1)
                msg.main_vehicle.gear = controls[-1].gear

        api = Mock()
        api.get_scene_static_data.return_value = static
        api.main_loop.return_value = stream()
        api.set_vehicle_control.side_effect = controls.append
        with tempfile.TemporaryDirectory() as tmp:
            folder = run_survey(api, Path(tmp), loop=True)
            self.assertEqual(latest_recording(Path(tmp)), folder)
            self.assertEqual(controls[-1].gear, GearMode.PARKING)
            self.assertFalse(any(c.throttle for c in controls))
            meta = read_json(folder/"static.json")
            self.assertEqual(meta["mode"], "patrol")
            route = read_json(folder/"route.json")
            selected = route["selection"]
            self.assertIn(selected["kind"], ("sweep", "perimeter"))
            self.assertEqual(selected["kind"], meta["survey"]["kind"])
            self.assertGreater(selected["length_m"], 0.)
            self.assertAlmostEqual(selected["length_m"], meta["survey"]["distance_m"], delta=.01)
            self.assertAlmostEqual(read_json(folder/"plan.json")["route_m"], route["planned_m"], delta=.01)
            summary = read_json(folder/"summary.json")
            self.assertFalse(summary["survey"]["completed"])
            self.assertTrue(summary["survey"]["parked"])
            self.assertIn("路面", summary["survey"]["reason"])
            self.assertFalse(any("输入发生变化" in w for w in summary["warnings"]))
            self.assertIn("紫色虚线", (folder/"map.svg").read_text(encoding="utf8"))
            ElementTree.parse(folder/"map.svg")
            with patch("metacar.SceneAPI", side_effect=AssertionError("离线模式不可连接平台")), \
                    patch("config.RUNS", Path(tmp)), redirect_stdout(io.StringIO()):
                self.assertEqual(main(["plan", "--input", str(folder), "--no-open"]), 0)
                self.assertEqual(main(["replay", "--patrol", "--no-open"]), 0)

    def test_map_not_scene_name_determines_start(self):
        static, msg, images = synthetic_scene()
        original, _ = begin_loop(static, msg, images)
        msg.scene_status.sub_scene_name = "另一组地图"
        renamed, _ = begin_loop(static, msg, images)
        np.testing.assert_array_equal(original.points, renamed.points)
        static.vla_extension.regions.pop()
        with self.assertRaisesRegex(ValueError, "停车区和禁停区"):
            begin_loop(static, msg, images)
        static.vla_extension = None
        with self.assertRaisesRegex(ValueError, "VLA"):
            begin_loop(static, msg, images)

