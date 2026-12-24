"""通过正式入口验证默认采样、原图校验和离线回放。"""
import contextlib
import io
import logging
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from main import cli, main
from replay import latest_recording, read_json, build_report
from test_capture import FakeApi, message, images


class EntryTests(unittest.TestCase):
    def test_invalid_parameters(self):
        for arg in ("--duration", "--interval"):
            for value in ("nan", "0", "-1", "inf"):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    cli(["capture", arg, value])

    def test_default_window_and_offline_replay(self):
        import time

        def stream():
            for frame in range(82):
                msg = message(frame / 16)
                yield msg, images(msg)
                # 留出后台写盘的时间，不要求在瞬时写入全部样本。
                time.sleep(0.006)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fake = FakeApi(stream())
            fake.connect = lambda: None
            with patch("metacar.SceneAPI", return_value=fake), patch("config.LOGS", root), \
                    patch("logging.FileHandler", return_value=logging.NullHandler()), \
                    patch("logging.basicConfig"), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["capture", "--output", temp]), 0)
                folder = latest_recording(root)
                summary = read_json(folder / "summary.json")
                self.assertEqual((summary["samples"], summary["images"]), (11, 44))
                self.assertEqual(summary["warnings"], [])
                self.assertEqual(len(fake.commands), 82)
                self.assertEqual(summary["recording"]["received"], 81)
                self.assertTrue(summary["checked_png"])
                with patch("metacar.SceneAPI", side_effect=AssertionError("回放不得联网")):
                    self.assertEqual(main(["replay", "--input", str(folder), "--no-open"]), 0)
                a,b = sorted((folder / "frames").glob("*.png"))[:2]
                a.write_bytes(b.read_bytes())
                self.assertEqual(build_report(folder)["images"], 43)

