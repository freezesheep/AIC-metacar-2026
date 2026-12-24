"""完整公开输入探测。FakeApi 对每条控制指令检查零油门、零转向、无提交。"""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from metacar import ObstacleType, TrafficLightGroupInfo, Vector3
from probe import run_probe
from main import main
from test_capture import FakeApi, images, message, scene


def read(folder, name="summary.json"):
    return json.loads((folder / name).read_text(encoding="utf-8-sig"))


class ProbeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.api = FakeApi([])

    def test_full_input_and_late_objects(self):
        first, late, pair, end, after = [message(t) for t in (7, 9, 10, 12, 13)]
        first.obstacles.clear()
        obj = late.obstacles[0]
        pair.obstacles.append(obj.model_copy(update=dict(id=101, extra_info=None)))
        end.obstacles = [obj.model_copy(update=dict(id=102, extra_info=None)),
                         obj.model_copy(update=dict(id=200, type=ObstacleType.PARKING_SLOT))]
        late.trajectory = [Vector3(1, 2, 3)]
        late.traffic_light_groups = [TrafficLightGroupInfo.model_validate(
            dict(id="路口", traffic_lights=[]), by_name=True)]
        late.sensor.v2x_cams = [late.sensor.ego_rgb_cams[0].model_copy(update=dict(id="V2X"))]
        after.obstacles[0].id = 999
        self.api.frames = [(first, [])] + [(m, images(m)) for m in (late, pair, end, after)]
        folder, = run_probe(self.api, output=self.root)
        self.assertEqual(len(self.api.commands), 5)  # 记录结束后仍驻车
        self.assertEqual(read(folder, "scene.json"), self.api.static.model_dump(mode="json"))
        rows = [json.loads(line) for line in (folder / "messages.jsonl").read_text(
            encoding="utf-8-sig").splitlines()]
        self.assertEqual([r["message"] for r in rows],
                         [m.model_dump(mode="json") for m in (first, late, pair, end)])
        self.assertCountEqual([(f["id"], f["width"], f["height"]) for f in rows[1]["images"]],
                              [(f.id, 96, 64) for f in images(late)])
        summary = read(folder)
        self.assertEqual(summary["frames"], 4)
        self.assertTrue(summary["completed"])
        expected = dict(obstacles=(0, 2, 3), trajectory=(0, 1, 1), traffic_light_groups=(0, 1, 1),
                        ego_rgb_cams=(4, 4, 4), v2x_cams=(0, 1, 1), frames=(0, 4, 3))
        for key, counts in expected.items():
            entry = summary["lists"][key]
            self.assertEqual((entry["min"], entry["max"], entry["nonempty_frames"]), counts, key)
        for key, counts in {"CAR": (3, 2, 1), "PARKING_SLOT": (1, 1, 1)}.items():
            entry = summary["types"][key]
            self.assertEqual((entry["unique_ids"], entry["max_per_frame"], entry["extra_ids"]),
                             counts, key)

    def test_empty_lists_and_exit_after(self):
        for t in (2, 3, 4):
            msg = message(t)
            msg.obstacles.clear()
            self.api.frames.append((msg, []))
        folder, = run_probe(self.api, output=self.root, duration=1, exit_after=True)
        self.assertEqual(len(self.api.commands), 2)
        summary = read(folder)
        self.assertEqual(summary["frames"], 2)
        self.assertEqual(summary["lists"]["obstacles"]["max"], 0)
        self.assertEqual(summary["types"], {})

    def test_restart_switch_and_early_end(self):
        def stream():
            for t in (10, 11, 0):
                yield message(t), []
            self.api.static = scene([])
            last = message(0.5, name="另一停车区违规检测")
            last.obstacles.clear()
            yield last, []

        self.api.frames = stream()
        folders = run_probe(self.api, output=self.root, duration=1)
        self.assertEqual(len(set(folders)), 3)
        summaries = [read(f) for f in folders]
        self.assertEqual([(s["frames"], s["completed"]) for s in summaries],
                         [(2, True), (1, False), (1, False)])
        self.assertEqual(read(folders[-1], "scene.json"), self.api.static.model_dump(mode="json"))
        self.assertEqual(summaries[-1]["types"], {})
        self.assertEqual(len(self.api.commands), 4)

    def test_no_valid_message(self):
        for frames in ([], [(message(math.nan), [])]):
            with self.assertRaises(RuntimeError):
                run_probe(FakeApi(frames), output=self.root)

    def test_probe_entry_and_geometry(self):
        bad = message(0)
        bad.obstacles[0].length = 0
        bad.obstacles[0].extra_info = " "
        good = message(1)
        good.obstacles[0].extra_info = "示例|附加值"
        good.obstacles.append(good.obstacles[0].model_copy(update=dict(id=201, width=0, extra_info=None)))
        self.api.frames = [(bad, images(bad)), (good, images(good)), (message(2), [])]
        self.api.connect = lambda: None
        with patch("metacar.SceneAPI", return_value=self.api), patch("config.LOGS", self.root), \
                patch("logging.basicConfig"), patch("logging.FileHandler"):
            rc = main(["probe", "--output", str(self.root), "--duration", "1", "--exit-after-probe"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(self.api.commands), 2)
        summary, = self.root.glob("*/summary.json")
        folder = summary.parent
        types = read(folder)["types"]
        self.assertEqual(types["CAR"]["geometry_ids"], 1)
        self.assertEqual(types["CAR"]["extra_ids"], 1)
        self.assertEqual(read(folder, "first.json")["message"]["obstacles"][0]["length"], 0)
        self.assertIn(r"示例\|附加值", (folder / "report.md").read_text(encoding="utf8"))

