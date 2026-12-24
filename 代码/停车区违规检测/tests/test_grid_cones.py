"""黄网格上的真实锥桶、合成锥桶和无障碍对照。"""
import json
import math
from pathlib import Path
import unittest

from patrol import decode
from perception.hazards import HazardTracker
from test_hazards import sample, draw_cone
from test_surface import crosshatch


class GridConeTest(unittest.TestCase):
    def test_cone_on_line_and_in_dark_cell(self):
        for x in (238, 258, 272, 304, 318, 333, 343, 352, 373, 401):
            with self.subTest(x=x):
                frame = crosshatch()
                tracker = HazardTracker()
                self.assertFalse(tracker.observe(sample(0.), {"front": frame}))
                draw_cone(frame, x, 266, 4, 10)
                candidate, = tracker.observe(sample(.2), {"front": frame})
                self.assertEqual(candidate.kind, "barrier")
                self.assertFalse(candidate.confirmed)
                repeat, = tracker.observe(sample(.4), {"front": frame})
                self.assertFalse(repeat.confirmed)

    def test_recorded_grid_cone_confirmed_across_camera_change(self):
        folder = Path(__file__).resolve().parents[1]/"runs"/"20261222_144816_716331"
        tracker = HazardTracker()
        identities = set()
        for index in (445, 447, 451, 458):
            file = folder/f"samples/{index:05d}.json"
            if not file.is_file():
                self.skipTest("未保留该批次记录")
            row = json.loads(file.read_text(encoding="utf8"))
            files = {v["id"]: v["file"] for v in row["images"] if v["file"]}
            if any(not (folder/name).is_file() for name in files.values()):
                self.skipTest("未保留该批次原图")
            images = {key: decode(folder, name) for key, name in files.items()}
            cones = [h for h in tracker.observe(row, images) if h.kind == "barrier"]
            self.assertEqual(len(cones), 1)
            cone, = cones
            identities.add(cone.track_id)
            self.assertAlmostEqual(cone.seen_s, row["scene_status"]["used_time"])
            self.assertLess(math.dist((cone.x, cone.y), (26., 25.5)), 1.)
            self.assertEqual(cone.confirmed, index != 445)
        self.assertEqual(len(identities), 1)
