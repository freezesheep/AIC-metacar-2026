"""开场画面和任务牌裁剪回归检查，不依赖 OCR 权重。"""

import unittest
from types import SimpleNamespace

import cv2
import numpy as np

import config
from perception.ocr import SignReader, board_present


def _output(text, score=0.99, scale=1):
    box = np.array([[[4, 4], [88, 4], [88, 22], [4, 22]]]) * scale
    return SimpleNamespace(txts=[text], scores=[score], boxes=box)


class BoardViewTests(unittest.TestCase):
    def test_missing_or_incomplete_frame(self):
        reader = SignReader(engine=lambda *a, **kw: self.fail("无效帧不应进入 OCR"))
        for frame in (None, np.empty((0, 0, 3), np.uint8), np.zeros((480, 640), np.uint8)):
            self.assertFalse(board_present(frame))
            self.assertIsNone(reader.read(frame).instruction)
        first = np.zeros((480, 640, 3), np.uint8)
        first[220:228, 20:36] = [5, 185, 250]
        self.assertFalse(board_present(first))

    def test_recorded_blank_start_and_loaded_board(self):
        early = config.RUNS / "20261218_112330_861792" / "stop_0.png"
        loaded = config.RUNS / "20261218_111646_665347" / "board_0.2667.png"
        if not early.is_file() or not loaded.is_file():
            self.skipTest("缺少训练原图")
        for path, expected in ((early, False), (loaded, True)):
            frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(frame)
            self.assertEqual(board_present(frame), expected)

    def test_small_off_center_board_retries_in_original_camera_coordinates(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[510:546, 1130:1222] = [5, 185, 250]
        calls = []

        def engine(image, **kwargs):
            calls.append(image.shape[:2])
            if len(calls) == 1:
                return _output("75秒内去到C栋一单元门口", score=0.3)
            return _output("75秒内去到G栋二单元门口", scale=3)

        self.assertTrue(board_present(frame))
        item = SignReader(engine=engine).read(frame)
        self.assertEqual(calls, [(44, 100), (132, 300)])
        self.assertEqual(item.instruction.location_phrase, "G栋二单元门口")
        self.assertEqual(item.lines[0]["box"][0], [1130, 510])

    def test_conflicting_boards_never_select_larger_target(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[230:330, 306:526] = [5, 185, 250]
        frame[510:546, 1130:1222] = [5, 185, 250]
        outputs = iter([_output("75秒内去到C栋一单元门口"), _output("75秒内去到G栋二单元门口")])
        item = SignReader(engine=lambda *a, **kw: next(outputs)).read(frame)
        self.assertIsNone(item.instruction)
        self.assertIn("不同的任务牌", item.reason)
