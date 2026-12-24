"""黄色规则牌定位和 OCR 测试。合成图只在内存中生成，无需连接训练端。"""
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import zone_board
from zone_board import BoardReader, _lines, _rank, detect_board


def sign(width, x=100, y=45, labels=("R08 STOP", "R60 TEST")):
    frame = np.full((480, 640, 3), 128, np.uint8)
    height = round(.44 * width)
    frame[y:y+height, x:x+width] = (5, 184, 205)
    for i, text in enumerate(labels):
        pos = x + width // 5, y + (i + 1) * height // 4
        cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, height * .0066,
                    (5, 5, 5), 2, cv2.LINE_AA)
    return frame, (x, y, width, height)


class BoardTests(unittest.TestCase):
    def test_ignore_blank_black_clipped_and_failed_images(self):
        blank, _ = sign(260, labels=())
        clipped, _ = sign(255, y=0)
        for frame in (None, np.zeros((0, 0, 3), np.uint8), np.zeros((90, 180), np.uint8),
                      np.zeros_like(blank), blank, clipped):
            self.assertIsNone(detect_board(frame))

    def test_projection_and_box_scale(self):
        for width, x, y in ((180, 195, 145), (300, 72, 28)):
            for n in (1, 2, 3):
                frame, box = sign(width, x, y, ("R27 TEST",) * n)
                self.assertEqual(detect_board(frame), box)
                rows = _lines(frame, box)
                self.assertEqual(len(rows), n)
                for (left, top, w, h), ink in rows:
                    self.assertTrue(x < left < left + w <= x + width)
                    self.assertTrue(y <= top < top + h <= y + box[3])
                    self.assertTrue(4 <= ink <= h)

    def test_inner_panel_surrounded_by_yellow_rim(self):
        frame, box = sign(270)
        x, y, w, h = box
        cv2.rectangle(frame, (x-6, y-6), (x+w+6, y+h+6), (0, 0, 0), 4)
        cv2.rectangle(frame, (x-12, y-12), (x+w+12, y+h+12), (5, 184, 205), 5)
        self.assertEqual(detect_board(frame), box)

    def test_ambiguous_signs_do_not_select_largest(self):
        frame, _ = sign(110, x=265, y=140)
        side, (x, y, w, h) = sign(128, x=386, y=112, labels=("R31 WRONG",))
        self.assertIsNotNone(detect_board(frame))
        self.assertIsNotNone(detect_board(side))
        frame[y:y+h, x:x+w] = side[y:y+h, x:x+w]
        self.assertIsNone(detect_board(frame))

    def test_ocr_candidates_do_not_invent_codes(self):
        hits = _rank(["801 禁车", "801禁车", "R", "", "R08"], [.8, .81, .99, .9, np.nan])
        self.assertEqual(hits[0], dict(text="801禁车", votes=2, score=.81))
        self.assertEqual(len(hits), 2)
        self.assertFalse(_rank(["", " "], [.9, .7]))

    def test_local_model_and_row_order(self):
        frame, box = sign(270)
        with patch.object(zone_board, "MODEL_SHA256", "wrong"):
            with self.assertRaises(RuntimeError):
                BoardReader()
        with patch("rapidocr.utils.download_file.DownloadFile.run", side_effect=AssertionError):
            reader = BoardReader()
            for invalid in (None, (-1, 3, 100, 45), (0, 0, 900, 100)):
                self.assertEqual(reader.read(frame, invalid), [])
            rows = reader.read(frame, box)
        self.assertEqual([row["text"].replace(" ", "") for row in rows], ["R08STOP", "R60TEST"])
        for row in rows:
            self.assertGreater(row["score"], .8)
            self.assertEqual(sum(hit["votes"] for hit in row["candidates"]), 3)
            self.assertGreaterEqual(row["ink_height"], 12)
        json.dumps(rows, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
