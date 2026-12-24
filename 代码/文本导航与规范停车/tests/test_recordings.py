"""离线回放测试。"""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from replay import load_recognition, read_samples

# 逐字核对原图，按 A.4 中“去到…门口停车”与“到达…”的格式独立标注。


class ReplayTests(unittest.TestCase):
    def test_ocr_expires_if_frame_is_replaced(self):
        # 相同文件名和尺寸，像素不同。不得将旧的识别结果叠加到新画面。
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "samples").mkdir()
            (root / "frames").mkdir()
            name = "frames/00001_00.png"
            meta = {"created_at": "2026-12-17T00:00:00"}
            sample = {"images": [{"file": name, "width": 80, "height": 60}]}
            (root / "samples/00001.json").write_text(json.dumps(sample), encoding="utf-8")
            first = cv2.imencode(".png", np.zeros((60, 80, 3), np.uint8))[1].tobytes()
            (root / name).write_bytes(first)
            saved = {**meta, "images": {name: {"sha256": hashlib.sha256(first).hexdigest()}}}
            (root / "ocr.json").write_text(json.dumps(saved), encoding="utf-8")
            warnings = []
            self.assertEqual(load_recognition(root, meta, read_samples(root), warnings), saved)
            self.assertEqual(warnings, [])
            (root / name).write_bytes(
                cv2.imencode(".png", np.ones((60, 80, 3), np.uint8))[1].tobytes()
            )
            self.assertIsNone(load_recognition(root, meta, read_samples(root), warnings))
            self.assertIn("ocr", warnings[0])
