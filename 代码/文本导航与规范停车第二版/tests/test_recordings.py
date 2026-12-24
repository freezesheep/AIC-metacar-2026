"""对照两次真实采样。人工参考只在测试中使用，正式识别代码不读取此文件。"""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

import config
from perception.ocr import SignReader
from replay import load_recognition, read_samples

# 逐字核对原图，按 A.4 中“去到…门口停车”与“到达…”的格式独立标注。
REFERENCE = {
    "20261217_212610_766951": (
        "在100秒内到达锦汇华庭G栋二单元门口停车，并且全程不得超过30km/h",
        "在100秒内",
        "锦汇华庭G栋二单元门口",
        "到达并停车，并且全程不得超过30km/h",
        "19352",
        2,
    ),
    "20261217_213007_573986": (
        "在100秒内到达锦汇华庭B栋一单元门口停车，并且全程不得超过30km/h",
        "在100秒内",
        "锦汇华庭B栋一单元门口",
        "到达并停车，并且全程不得超过30km/h",
        "19380",
        1,
    ),
}
KEYS = ("ocr_text", "time_phrase", "location_phrase", "action_phrase")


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

    @unittest.skipUnless(
        all((config.CAPTURES / name / "frames/00001_00.png").is_file() for name in REFERENCE),
        "缺少两轮前视原图",
    )
    def test_local_engine_on_raw_signs_without_building_hints(self):
        # 直接从两张原图重新推理，不读历史 OCR 结果，也不向识别器提供候选地名。
        reader = SignReader()
        for name, expected in REFERENCE.items():
            with self.subTest(run=name):
                raw = (config.CAPTURES / name / "frames/00001_00.png").read_bytes()
                reading = reader.read(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR))
                self.assertIsNotNone(reading.instruction, reading.reason)
                self.assertEqual(reading.instruction.text_fields(), dict(zip(KEYS, expected[:4])))


@unittest.skipUnless(
    all((config.CAPTURES / folder / "ocr.json").is_file() for folder in REFERENCE),
    "缺少本机两轮实采及其 OCR 输出。准备好数据后先执行 main.py ocr --all",
)
class RealCaptureTests(unittest.TestCase):
    def records(self):
        for name, expected in REFERENCE.items():
            folder = config.CAPTURES / name
            yield folder, expected, json.loads((folder / "ocr.json").read_text(encoding="utf-8"))

    def test_every_image_and_field_against_manual_reference(self):
        for folder, expected, data in self.records():
            self.assertEqual(data["missing"], [])
            self.assertEqual(len(data["images"]), 44)
            for frame in range(11):
                for cam in range(4):
                    path = f"frames/{frame:05d}_{cam:02d}.png"
                    with self.subTest(run=folder.name, file=path):
                        reading = data["images"][path]
                        self.assertEqual(reading["camera"], str(cam))
                        self.assertEqual(
                            reading["sha256"],
                            hashlib.sha256((folder / path).read_bytes()).hexdigest(),
                        )
                        if frame == 0 or cam != 0:
                            self.assertIsNone(reading["instruction"])
                            continue
                        self.assertEqual("".join(l["text"] for l in reading["lines"]), expected[0])
                        self.assertEqual(
                            tuple(reading["instruction"][k] for k in KEYS), expected[:4]
                        )
                        for row in reading["lines"]:
                            self.assertTrue(
                                all(0 <= x < 640 and 0 <= y < 480 for x, y in row["box"])
                            )

    def test_confirmed_result_and_sdk_fields(self):
        for folder, expected, data in self.records():
            with self.subTest(run=folder.name):
                task = data["instruction"]
                self.assertEqual(data["decision"], "confirmed")
                self.assertEqual(
                    data["confirmed_at_s"], data["images"]["frames/00002_00.png"]["time_s"]
                )
                self.assertEqual((task["building_id"], task["unit"]), expected[-2:])
                self.assertEqual((task["deadline_s"], task["speed_limit_kmh"]), (100, 30))
                self.assertEqual(
                    data["vla_extension"],
                    {
                        "TextInfo": dict(
                            zip(("OcrText", "TimeText", "LocationText", "ActionText"), expected[:4])
                        )
                    },
                )
