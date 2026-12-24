"""离线回归测试。使用真实 SDK 模型，不占用训练端口。"""

import csv
import io
import json
import math
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree

import cv2
import metacar
import numpy as np

from capture import record
from main import cli
from platform_api import Standstill
from replay import build_report, latest_recording, read_json, read_samples
from tests.example import OfflineScene, images, message, static_data


class ControlTests(unittest.TestCase):
    def test_jitter_does_not_reset_position_timer(self):
        hold = Standstill()
        # 第一次实采出现瞬时速度抖动，尽管位置只变化 1 mm。
        series = [
            (-0.006, 0),
            (-0.065, 0),
            (0.122, 0.001),
            (-0.054, -0.001),
            (-0.041, 0),
            (0.083, 0),
        ]
        commands = [
            hold.update(message(i * 0.06, x=637 + dx, speed=v, gear=1))
            for i, (v, dx) in enumerate(series)
        ]
        self.assertEqual([c.gear.value for c in commands], [1, 1, 1, 1, 3, 3])
        self.assertTrue(all(c.brake == 0.02 for c in commands[:4]))
        self.assertTrue(all(c.brake == 0 for c in commands[4:]))

    def test_wait_for_quiet_then_park(self):
        hold = Standstill()
        for t in (0, 0.03, 0.06, 0.09):
            c = hold.update(message(t))
            self.assertEqual(c.gear, metacar.GearMode.DRIVE)
            self.assertTrue(0 < c.brake <= 0.1)
            self.assertEqual(c.throttle, 0)
        for t in (0.11, 0.21):
            c = hold.update(message(t))
            self.assertEqual(c.gear, metacar.GearMode.PARKING)
            self.assertEqual((c.throttle, c.brake, c.steering), (0, 0, 0))

    def test_motion_and_bad_values_do_not_request_park(self):
        hold = Standstill()
        hold.update(message(0))
        for t, x, v in (
            (0.11, -12.98, 0.02),
            (0.22, -12.98, -0.2),
            (0.35, -12.98, math.nan),
            (0.42, -12.98, 0.0),
            (math.inf, -12.98, 0.0),
        ):
            c = hold.update(message(t, x=x, speed=v, gear=2))
            self.assertEqual(c.gear, metacar.GearMode.REVERSE)
            self.assertTrue(0 < c.brake <= 0.1 and c.throttle == 0)

    def test_invalid_sampling_parameters(self):
        for option, value in (
            ("--duration", "-1"),
            ("--interval", "0"),
            ("--duration", "inf"),
            ("--interval", "nan"),
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli(["capture", option, value])


class CaptureTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "示例 用户"

    def save(self, frames, **kwargs):
        self.api = OfflineScene(frames)
        return record(self.api, output=self.root, duration=1, interval=0.5, **kwargs)

    def test_sampling_storage_and_roundtrip(self):
        seq = [message(t) for t in (10, 10.01, 10.49, 10.5, 10.51, 11, 11.5)]
        pics = images(seq[0])
        (folder,) = self.save((m, pics) for m in seq)
        self.assertEqual(latest_recording(self.root), folder)
        self.assertEqual(len(self.api.commands), len(seq))
        self.assertTrue(all(c.throttle == c.steering == 0 for c in self.api.commands))
        meta = read_json(folder / "static.json")
        self.assertEqual(
            meta["vla_extension"], self.api.static.vla_extension.model_dump(mode="json")
        )
        data = list(read_samples(folder))
        self.assertEqual([s["scene_status"]["used_time"] for s in data], [10, 10.5, 11])
        self.assertEqual(len(data[0]["sensor"]["ego_rgb_cams"][0]["intrinsic_matrix"]), 9)
        self.assertEqual(len(data[0]["obstacles"]), 9)
        for im, orig in zip(data[0]["images"], pics):
            self.assertEqual(im["id"], orig.id)
            self.assertEqual(Path(im["file"]).parent, Path("frames"))
            self.assertTrue(
                np.array_equal(
                    cv2.imdecode(np.frombuffer((folder / im["file"]).read_bytes(), np.uint8), 1),
                    orig.frame,
                )
            )
        summary = build_report(folder)
        self.assertTrue(summary["has_controls"])
        with (folder / "controls.csv").open(encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(
            [float(r["t_s"]) for r in rows],
            [m.scene_status.used_time for m in seq if m.scene_status.used_time <= 11],
        )
        self.assertEqual(len(rows), summary["recording"]["received"])
        self.assertEqual(
            (
                summary["samples"],
                summary["images"],
                summary["slots"],
                summary["regions"],
                summary["vehicles"],
            ),
            (3, 6, 7, 3, 2),
        )
        self.assertEqual(summary["warnings"], [])
        svg = ElementTree.parse(folder / "map.svg")
        self.assertIn("主车", "".join(svg.getroot().itertext()))
        self.assertIn("rotate(-14", (folder / "map.svg").read_text(encoding="utf-8"))

    def test_cutoff_and_missing_images(self):
        m = message(0)
        a, _ = images(m)
        a.frame = None
        (folder,) = self.save([(m, [a]), (message(1), []), (message(1.1), [])], exit_after=True)
        self.assertEqual(len(self.api.commands), 2)
        result = build_report(folder)
        self.assertEqual(result["images"], 0)
        self.assertTrue(any("缺图" in text for text in result["warnings"]))
        self.assertTrue((folder / "index.html").is_file())

    def test_replay_detects_corrupted_or_removed_image_without_editing_sample(self):
        m = message(0.4)
        (folder,) = self.save([(m, images(m))])
        sample = folder / "samples" / "00000.json"
        original = sample.read_bytes()
        a, b = sorted((folder / "frames").glob("*.png"))
        a.write_bytes(b"bad image")
        b.unlink()
        result = build_report(folder)
        self.assertEqual(result["images"], 0)
        self.assertGreaterEqual(len(result["warnings"]), 3)
        self.assertEqual(sample.read_bytes(), original)

    def test_restart_new_session_and_duplicate_time(self):
        frames = [(message(t, gear=1), []) for t in (0, 0.15, 0.15, 0)]
        frames.append((message(0, name="模拟子场景二", gear=1), []))
        folders = self.save(frames)
        self.assertEqual(len(set(folders)), 3)
        self.assertEqual(len(self.api.commands), 5)
        self.assertEqual([c.gear.value for c in self.api.commands], [1, 3, 3, 1, 1])
        self.assertEqual([len(list(read_samples(f))) for f in folders], [1, 1, 1])
        self.assertEqual(read_json(folders[2] / "static.json")["scene"], "模拟子场景二")

    def test_missing_and_invalid_frames(self):
        with self.assertRaisesRegex(RuntimeError, "有效的仿真帧"):
            self.save([])
        with self.assertLogs("capture", level="WARNING"):
            (folder,) = self.save([(message(math.nan), []), (message(0), [])])
        self.assertEqual(len(self.api.commands), 2)
        self.assertEqual(len(list(read_samples(folder))), 1)

    def test_anonymous_slots_are_counted_by_position(self):
        m = message(0.3)
        for obj in m.obstacles:
            if obj.type == metacar.ObstacleType.PARKING_SLOT:
                obj.id = -1
        (folder,) = self.save(
            [(m, []), (m.model_copy(update={"scene_status": message(0.9).scene_status}), [])]
        )
        summary = build_report(folder)
        self.assertEqual(summary["slots"], 7)
        self.assertEqual(summary["vehicles"], 2)

    def test_non_vla(self):
        api = OfflineScene([])
        api.static.vla_extension = None
        with self.assertRaisesRegex(ValueError, "VLA"):
            record(api, output=self.root, duration=1, interval=0.5)
        self.assertEqual(api.commands, [])

    def test_nonfinite_speed_does_not_lose_camera_data(self):
        m = message(0, speed=float("nan"))
        (folder,) = self.save([(m, images(m))])
        result = build_report(folder)
        self.assertIsNone(result["max_speed_mps"])
        self.assertEqual(result["images"], 2)
        self.assertTrue(any("速度无效" in warning for warning in result["warnings"]))

    def test_speed_peak_between_images(self):
        (folder,) = self.save(
            [
                (message(0), []),
                (message(0.25, speed=-0.122), []),
                (message(0.5), []),
                (message(1), []),
            ]
        )
        result = build_report(folder)
        self.assertEqual(result["motion_source"], "controls.csv")
        self.assertEqual(result["max_speed_mps"], 0.122)
        self.assertEqual(result["recording"]["park_echo_s"], 0.25)

    def test_multiple_attempts_do_not_overwrite(self):
        m = message(0)
        (a,) = self.save([(m, [])])
        content = (a / "static.json").read_bytes()
        (b,) = self.save([(message(4), [])])
        self.assertNotEqual(a, b)
        self.assertEqual((a / "static.json").read_bytes(), content)
        self.assertEqual(latest_recording(self.root), b)

    def test_markup_in_object_labels_is_data(self):
        api = OfflineScene([(message(0), [])])
        label = "</script><script>throw 1</script>&<img/>"
        api.static.vla_extension.buildings[0].name = label
        (folder,) = record(api, output=self.root, duration=1, interval=0.5)
        self.assertNotIn(label, (folder / "index.html").read_text(encoding="utf-8"))
        ElementTree.parse(folder / "map.svg")

    def test_sdk_protocol_in_memory(self):
        # 模拟接口的字节流。握手、解码、逐帧控制和结束由本机 MetaCar 实际执行。
        self.root.mkdir(parents=True)
        (self.root / "empty.json").write_text("[]", encoding="utf-8")
        ext = static_data().vla_extension.model_dump(mode="json", by_alias=True)
        start = {
            "code": 1,
            "MapInfo": {
                "path": str(self.root),
                "route": "empty.json",
                "map": "empty.json",
                "SubSceneInfo": [],
            },
            "VLAExtension": ext,
        }
        seq = [message(0), message(0.5), message(1)]
        messages = (
            [start]
            + [{"code": 3, "SimCarMsg": m.model_dump(mode="json", by_alias=True)} for m in seq]
            + [{"code": 5}]
        )
        pixels = [cv2.imencode(".png", i.frame)[1].tobytes() for m in seq for i in images(m)]
        with patch("metacar.sockets.RawSocket") as raw:
            model, stream = unittest.mock.Mock(), unittest.mock.Mock()
            raw.side_effect = [model, stream]
            model.recv.side_effect = [json.dumps(m).encode("utf-8") for m in messages]
            stream.recv.side_effect = pixels
            api = metacar.SceneAPI()
            api.connect()
            (folder,) = record(api, output=self.root, duration=1, interval=0.5)
        sent = [json.loads(c.args[0]) for c in model.send.call_args_list]
        self.assertEqual([m["code"] for m in sent], [2, 4, 4, 4])
        for frame in sent[1:]:
            self.assertIsNone(frame["SimCarMsg"]["VLAExtension"])
            control = frame["SimCarMsg"]["VehicleControl"]
            self.assertEqual(
                (control["throttle"], control["movetoend"], control["movetostart"]), (0, 0, 0)
            )
        self.assertEqual(build_report(folder)["images"], 6)
        model.close.assert_called_once()
        stream.close.assert_called_once()
