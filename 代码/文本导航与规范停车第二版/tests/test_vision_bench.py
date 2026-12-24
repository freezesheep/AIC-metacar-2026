"""视觉评测集与回归脚本的离线自检（不加载检测模型）。"""

import json
import unittest
from pathlib import Path

from vision_bench.common import iou, match_boxes, xywh_to_xyxy
from vision_bench.evaluate import check_gates

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "vision_bench"


class CommonTests(unittest.TestCase):
    def test_iou_and_greedy_match(self):
        self.assertAlmostEqual(iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertEqual(iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)
        # 两个预测争同一个标注：IoU 更高的配对胜出，另一个保持未匹配。
        matched, extra, missed = match_boxes(
            [[0, 0, 10, 10], [0, 0, 6, 10]], [[0, 0, 10, 10], [50, 50, 60, 60]], 0.3)
        self.assertEqual([(pi, gi) for pi, gi, _ in matched], [(0, 0)])
        self.assertEqual(extra, [1])
        self.assertEqual(missed, [1])
        self.assertEqual(xywh_to_xyxy((1, 2, 3, 4)), [1.0, 2.0, 4.0, 6.0])


class GateTests(unittest.TestCase):
    def _report(self):
        return {"suites": {
            "dec20_silver": {"frame_hits": 70, "frame_total": 70, "barrier_preds": 0},
            "clean_street": {"frames": 178, "vehicle_preds": 0, "barrier_preds": 0, "cone_hits": 8},
            "synthetic": {"cases": [
                {"kind": "纯橙挡板", "depth_m": 4, "hit": True},
                {"kind": "红白挡板", "depth_m": 8, "hit": True},
            ]},
        }}

    def test_pass_and_failures(self):
        thresholds = {"dec20_silver": {"min_frame_recall": 1.0, "max_barrier_fp": 0},
                      "clean_street": {"max_vehicle_fp": 0, "max_barrier_fp": 0, "min_cone_hits": 8},
                      "synthetic": {"required_hits": [["纯橙挡板", 4], ["红白挡板", 8]]}}
        self.assertEqual(check_gates(self._report(), thresholds), [])
        report = self._report()
        report["suites"]["clean_street"]["vehicle_preds"] = 2
        report["suites"]["dec20_silver"]["frame_hits"] = 69
        report["suites"]["synthetic"]["cases"][1]["hit"] = False
        failures = check_gates(report, thresholds)
        self.assertEqual(len(failures), 3)
        self.assertTrue(any("车辆误报" in item for item in failures))
        self.assertTrue(any("帧命中" in item for item in failures))
        self.assertTrue(any("红白挡板" in item for item in failures))


class DatasetTests(unittest.TestCase):
    def test_dataset_schema_and_labels(self):
        dataset = json.loads((BENCH / "dataset.json").read_text(encoding="utf-8"))
        entries = dataset["entries"]
        suites = {}
        for entry in entries:
            suites[entry["suite"]] = suites.get(entry["suite"], 0) + 1
            self.assertIn(entry["root"], ("original", "local"))
            self.assertIn("labels", entry)
            for key in ("vehicle", "cone", "barrier"):
                self.assertIn(key, entry["labels"])
            for label in entry["labels"]["vehicle"] + entry["labels"]["cone"] + entry["labels"]["barrier"]:
                x1, y1, x2, y2 = label["box"]
                self.assertLess(x1, x2)
                self.assertLess(y1, y2)
            if entry["suite"] == "clean_street":
                self.assertEqual(entry["labels"]["vehicle"], [])
                self.assertEqual(entry["labels"]["barrier"], [])
            if entry["suite"] == "dec20_silver":
                self.assertTrue(entry["labels"]["vehicle"])
        self.assertGreater(suites.get("dec20_silver", 0), 0)
        self.assertGreater(suites.get("clean_street", 0), 0)

    def test_thresholds_reference_existing_cases(self):
        dataset = json.loads((BENCH / "dataset.json").read_text(encoding="utf-8"))
        thresholds = json.loads((BENCH / "thresholds.json").read_text(encoding="utf-8"))
        spec = dataset["synthetic"]
        for kind, depth in thresholds["synthetic"]["required_hits"]:
            self.assertIn(kind, spec["kinds"])
            self.assertIn(depth, spec["depths_m"])


if __name__ == "__main__":
    unittest.main()
