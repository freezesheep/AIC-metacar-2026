"""车辆编号 OCR 的离线测试。预处理与真实模型用合成贴纸验证。"""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

from zone_board import BoardReader
from zone_data import ROOT
from zone_numbers import NumberReader, _number
from zone_vehicles import detect_vehicles

EDGE = ROOT / "submissions/20261219_141639_499731/survey/frames"
RED = ROOT / "submissions/20261219_152924_856184/survey/frames"
FINISH = ROOT / "submissions/20261219_155650_365467/survey/frames"


def sticker(text, *, door=False, mirrored=False, size=(44, 14)):
    panel = np.empty((90, 260, 3), np.uint8)
    panel[:] = (185, 35, 6) if door else (0, 180, 225)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, h), _ = cv2.getTextSize(text, font, 2.1, 5)
    color = (255, 255, 255) if door else (20, 20, 20)
    cv2.putText(panel, text, ((260-w)//2, (90+h)//2), font, 2.1, color, 5, cv2.LINE_AA)
    small = cv2.resize(panel, size, interpolation=cv2.INTER_AREA)
    frame = np.zeros((100, 160, 3), np.uint8)
    x, y = 40, 20
    w, h = size
    frame[y:y+h, x:x+w] = cv2.flip(small, 1) if mirrored else small
    return frame, (x, y, w, h)


class NumberTests(unittest.TestCase):
    def test_slanted_edge_door_retains_complete_digits(self):
        frames = ROOT/"submissions/20261219_165419_136811/survey/frames"
        if not frames.is_dir():
            self.skipTest("需要停车让行后蓝车斜拍原图")
        reader = NumberReader(BoardReader(), allowed={f"C-{k:02}" for k in range(1, 7)})
        for name in ("00523_00", "00526_00"):
            with self.subTest(frame=name):
                image = cv2.imdecode(np.fromfile(frames/f"{name}.png", np.uint8), 1)
                blue, = [c for c in detect_vehicles(image) if c["clipped"] and c["box"][0] == 0]
                self.assertIn("door", blue["tag_kinds"])
                number = reader.read(image, blue)
                self.assertEqual(number["sticker_id"], "C-03")
                self.assertGreater(number["char_min"], .9)
                self.assertNotIn("conflicts", number)

    @unittest.skipUnless(FINISH.is_dir(), "需要场景三完成巡检轮次的车门原图")
    def test_short_edge_door_reads_keep_weak_digits_out(self):
        reader = NumberReader(BoardReader(), allowed={f"C-{k:02}" for k in range(1, 7)})
        for name, expected in (("00352_00", "C-04"), ("00420_03", "C-04"),
                               ("00302_00", "C-05"), ("00394_03", None)):
            with self.subTest(frame=name):
                image = cv2.imdecode(np.fromfile(FINISH/f"{name}.png", np.uint8), 1)
                self.assertIsNotNone(image)
                result, = [reader.read(image, c) for c in detect_vehicles(image)
                           if c["clipped"] and any(w >= 28 for _, _, w, _ in c["tags"])]
                self.assertEqual(result["sticker_id"], expected)
                self.assertEqual(result["raw_text"], expected or "C-04")
                self.assertNotIn("conflicts", result)

    def test_door_score_relaxation_keeps_character_and_size_limits(self):
        fake = Mock()
        reader = NumberReader(fake, allowed={"C-04"})
        for size, score, weakest, expected in (
                ((32, 9), .87, .85, "C-04"), ((32, 9), .863, .85, None),
                ((32, 9), .87, .79, None), ((30, 8), .935, .931, "C-04"),
                ((30, 8), .935, .92, None), ((30, 8), .92, .99, None)):
            with self.subTest(size=size, score=score, weakest=weakest):
                frame, box = sticker("C-04", door=True, size=size)
                fake.recognizer.return_value = SimpleNamespace(
                    txts=("C-04", ""), scores=(score, 0.),
                    word_results=[SimpleNamespace(confs=[.99, .99, .99, weakest]), None])
                result = reader.read(frame, dict(tags=[box], tag_kinds=["door"]))
                self.assertEqual(result["sticker_id"], expected)

    @unittest.skipUnless(RED.is_dir(), "需要场景三误停轮次的红车原图")
    def test_front_and_back_door_reads_keep_alternative_scores(self):
        reader = NumberReader(BoardReader(), allowed={f"C-{k:02}" for k in range(1, 7)})
        for name in ("00282_00", "00283_00", "00295_03"):
            image = cv2.imdecode(np.fromfile(RED/f"{name}.png", np.uint8), 1)
            if image is None:
                self.fail(f"原图解码失败 {name}")
            read, = [reader.read(image, c) for c in detect_vehicles(image) if c["clipped"] and c["tags"]]
            if name == "00283_00":
                self.assertEqual(set(read["candidate_scores"]), {"C-01", "C-03"})
                self.assertIn(read["sticker_id"], read["candidate_scores"])
            else:
                self.assertEqual(read["sticker_id"], "C-01")

    @unittest.skipUnless(EDGE.is_dir(), "需要场景三边缘车门原图")
    def test_stretched_edge_letters_preserve_independent_reads(self):
        reader = NumberReader(BoardReader(), allowed={f"C-{k:02}" for k in range(1, 7)})
        for name, label, trusted in (("00328_00", "C-02", True), ("00359_03", "C-02", False),
                                     ("00467_00", "C-06", True), ("00509_03", "C-06", True)):
            with self.subTest(frame=name):
                image = cv2.imdecode(np.fromfile(EDGE/f"{name}.png", np.uint8), 1)
                if image is None:
                    self.fail(f"原图解码失败 {name}")
                rows = [reader.read(image, c) for c in detect_vehicles(image) if c["clipped"]]
                result, = [r for r in rows if r["raw_text"] == label]
                self.assertEqual(result["sticker_id"], label if trusted else None)
                self.assertGreater(result["char_min"], .8)
                self.assertGreater(result["score"], .88)
                self.assertNotIn("conflicts", result)

    def test_door_at_image_edge_requires_intact_outer_margin(self):
        fake = Mock()
        fake.recognizer.return_value = SimpleNamespace(
            txts=("C-06", ""), scores=(.98, 0.),
            word_results=[SimpleNamespace(confs=[.99]*4), None])
        image, (x, y, w, h) = sticker("C-06", door=True)
        reader = NumberReader(fake)
        for left in (True, False):
            frame = image[:, x:].copy() if left else image[:, :x+w].copy()
            row = dict(tags=[(0 if left else x, y, w, h)], tag_kinds=["door"], clipped=True)
            self.assertEqual(reader.read(frame, row)["sticker_id"], "C-06")
            fake.reset_mock()
            self.assertIsNone(reader.read(frame, dict(row, clipped=False))["sticker_id"])
            self.assertIsNone(reader.read(frame, dict(row, tag_kinds=["roof"]))["sticker_id"])
            frame[y+h//2, 0 if left else -1] = 255
            self.assertIsNone(reader.read(frame, row)["sticker_id"])
            fake.recognizer.assert_not_called()

    def test_weak_complete_read_kept_for_review_without_getting_a_vote(self):
        fake = Mock()
        fake.recognizer.return_value = SimpleNamespace(
            txts=("C-08", "C-02"), scores=(.99, .92),
            word_results=[SimpleNamespace(confs=[.99]*4), SimpleNamespace(confs=[.99, .99, .93, .9])])
        image, box = sticker("C-02", door=True, size=(28, 9))
        result = NumberReader(fake, allowed={"C-02"}).read(image, dict(tags=[box], tag_kinds=["door"]))
        self.assertIsNone(result["sticker_id"])
        self.assertEqual(result["raw_text"], "C-02")
        self.assertEqual(result["char_min"], .9)
        self.assertEqual(result["out_of_range"], ["C-08"])

    def test_character_filter_keeps_the_valid_higher_scoring_variant(self):
        fake = Mock()
        fake.recognizer.return_value = SimpleNamespace(
            txts=("P-03", "P-08"), scores=(.884, .982),
            word_results=[SimpleNamespace(confs=[.92, .99, .99, .64]),
                          SimpleNamespace(confs=[.99, .99, .99, .95])])
        frame, box = sticker("P-03", size=(32, 10), door=True)
        result = NumberReader(fake).read(frame, dict(tags=[box], tag_kinds=["door"]))
        self.assertEqual(result["sticker_id"], "P-08")
        self.assertEqual(result["candidate_scores"], {"P-03": .884, "P-08": .982})

    def test_single_bad_digit_does_not_hide_behind_mean_score(self):
        fake = Mock()
        numbers = NumberReader(fake)
        for kind, size, scores, expected in [
                ("door", (27, 9), [.99, .99, .99, .91], None),
                ("door", (27, 9), [.99, .99, .99, .96], "P-58"),
                ("roof", (45, 14), [.59, .99, .99, .99], None),
                ("roof", (28, 8), [.91, .99, .96, .99], "P-58"),
                ("door", (45, 14), [.96, .68, .99, .94], "P-58"),
                ("door", (45, 14), [.99, .99, .99], None),
                ("door", (45, 14), [.99, .99, np.nan, .99], None)]:
            frame, box = sticker("P-58", size=size, door=kind == "door")
            fake.recognizer.return_value = SimpleNamespace(
                txts=("P-58", ""), scores=(.97, 0.), word_results=[SimpleNamespace(confs=scores), None])
            result = numbers.read(frame, dict(tags=[box], tag_kinds=[kind]))
            self.assertEqual(result["sticker_id"], expected, (kind, scores))
            self.assertEqual(result["raw_text"], "P-58")
            self.assertTrue(fake.recognizer.call_args.args[0].return_word_box)
            json.dumps(result, allow_nan=False)

    def test_format_does_not_invent_digits_or_prefix(self):
        self.assertEqual(_number(" Ｋ – ０４ "), "K-04")
        self.assertEqual(_number("b-73"), "B-73")
        for bad in ("", "48", "K-4", "-04", "K-0O", "3-04", "K04", "K.04", "K-04A", "R01禁止"):
            self.assertIsNone(_number(bad))

    def test_real_model_roof_back_and_door(self):
        numbers = NumberReader(BoardReader())
        for text, door, mirrored in [("K-42", False, False), ("M-09", False, True), ("C-03", True, False)]:
            with self.subTest(text=text):
                frame, box = sticker(text, door=door, mirrored=mirrored)
                result = numbers.read(frame, dict(tags=[box]))
                self.assertEqual(result["sticker_id"], text)
                self.assertEqual(result["box"], box)
                self.assertGreater(result["score"], .9)
                json.dumps(result, allow_nan=False)

    def test_small_roof_ids_and_background_edges(self):
        numbers = NumberReader(BoardReader())
        for text, size, mirrored in [("P-37", (28, 9), True), ("T-46", (30, 7), False)]:
            frame, box = sticker(text, mirrored=mirrored, size=size)
            x, y, w, h = box
            # 广角边缘的小号牌上下混入一行天空和车漆，左右端保留原有笔画。
            frame[y, x:x+w] = (245, 220, 180)
            frame[y+h-1, x:x+w] = (40, 20, 180)
            result = numbers.read(frame, dict(tags=[box], tag_kinds=["roof"]))
            self.assertEqual(result["sticker_id"], text)
            self.assertGreaterEqual(result["score"], .94)
            frame[y+1:y+h-1, x:x+w] = (0, 180, 225)
            self.assertIsNone(numbers.read(frame, dict(tags=[box], tag_kinds=["roof"]))["sticker_id"])

    def test_small_slanted_door_digits_use_two_variants(self):
        # 车门白字斜穿 20 × 10 像素的紧框。先高分辨率绘制，再模拟原图的下采样。
        panel = np.full((100, 200, 3), (155, 42, 6), np.uint8)
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, 46/21
        (w, h), _ = cv2.getTextSize("P-07", font, scale, 5)
        cv2.putText(panel, "P-07", ((200-w)//2, (100+h)//2), font, scale,
                    (230, 230, 230), 9, cv2.LINE_AA)
        matrix = np.float32([[1, 0, 0], [-.21, 1, 21]])
        panel = cv2.warpAffine(panel, matrix, (200, 100), borderMode=cv2.BORDER_REPLICATE)
        patch = cv2.resize(panel, (20, 10), interpolation=cv2.INTER_AREA)
        frame = cv2.copyMakeBorder(patch, 6, 6, 6, 6, cv2.BORDER_REPLICATE)
        reader = BoardReader()
        reader.recognizer = Mock(wraps=reader.recognizer)
        result = NumberReader(reader).read(frame, dict(tags=[(6, 6, 20, 10)], tag_kinds=["door"]))
        self.assertEqual(result["sticker_id"], "P-07")
        self.assertGreaterEqual(result["score"], .94)
        self.assertEqual(reader.recognizer.call_count, 1)
        self.assertEqual(len(reader.recognizer.call_args.args[0].img), 2)

    def test_invalid_boxes_and_blank_images_skip_inference(self):
        fake = Mock()
        numbers = NumberReader(fake)
        frame, box = sticker("T-19")
        for raw in (None, (), [0, 20, 40, 9], [130, 10, 35, 11], [40, 20, 19, 7],
                    [40, 20, 40, 4], [40, 20, 40, np.nan], [42, 1, 42, 15]):
            self.assertIsNone(numbers.read(frame, dict(tags=[raw]))["sticker_id"])
        self.assertIsNone(numbers.read(None, dict(tags=[box]))["sticker_id"])
        self.assertIsNone(numbers.read(frame, {})["sticker_id"])
        fake.recognizer.assert_not_called()

    def test_low_score_partial_and_conflicting_reads_preserve_evidence(self):
        fake = Mock()
        numbers = NumberReader(fake)
        frame, box = sticker("T-19")
        for texts, scores, expected in [(("19", "91"), (.99, .99), None), (("T-19", ""), (.87, 0.), None),
                                        (("T-19", "T-14"), (.98, .95), "T-19"),
                                        (("T-19", "T-14"), (.95, .98), "T-14"),
                                        (("T-19", "T-14"), (.98, .98), None),
                                        (("T-19", "T-14"), (np.nan, .87), None)]:
            fake.recognizer.return_value = SimpleNamespace(
                txts=texts, scores=scores, word_results=[SimpleNamespace(confs=[.99]*4)]*2)
            result = numbers.read(frame, dict(tags=[box, box], tag_kinds=["roof", "roof"]))
            self.assertEqual(result["sticker_id"], expected)
            if scores == (.98, .98):
                self.assertEqual(result["conflicts"], ["T-14", "T-19"])
            self.assertTrue(result["raw_text"])
            self.assertEqual(result["box"], box)
            self.assertEqual(len(fake.recognizer.call_args.args[0].img), 2)
            json.dumps(result, allow_nan=False)

    def test_tiny_stickers_need_stronger_evidence(self):
        fake = Mock()
        fake.recognizer.return_value = SimpleNamespace(
            txts=("H-02", ""), scores=(.92, 0.), word_results=[SimpleNamespace(confs=[.99]*4), None])
        frame, box = sticker("H-02", size=(28, 8))
        self.assertIsNone(NumberReader(fake).read(frame, dict(tags=[box]))["sticker_id"])


if __name__ == "__main__":
    unittest.main()
