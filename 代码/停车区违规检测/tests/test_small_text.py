"""小字复读只提供原始证据，不能纠正或凑出未读到的编号。"""
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from perception.small_text import reread


class SmallTextTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((48, 96, 3), np.uint8)
        cv2.putText(self.image, "K-07", (15, 27), cv2.FONT_HERSHEY_SIMPLEX, .4,
                    (210, 220, 230), 1, cv2.LINE_AA)
        self.box = cv2.boundingRect(self.image[:, :, 0])
        self.reader = Mock()

    def test_two_passes_preserve_letter_and_leading_zero(self):
        original = self.image.copy()
        self.reader._text.side_effect = [[("K-07", .86)], [("K", .91)]]
        result = reread(self.image, self.box, self.reader)
        self.assertEqual(result, [
            dict(text="K-07", score=.86, variant="小字复读", mirrored=False),
            dict(text="K", score=.91, variant="首字母", mirrored=False),
        ])
        calls = self.reader._text.call_args_list
        self.assertEqual([(c.args[0].shape, c.args[1]) for c in calls],
                         [((48, 88, 3), False), ((48, 36, 3), False)])
        np.testing.assert_array_equal(self.image, original)

    def test_no_guess_or_reassignment_between_crops(self):
        self.reader._text.side_effect = [[("8-07", .99)], [("K-", .91)]]
        self.assertEqual(reread(self.image, self.box, self.reader),
                         [dict(text="K-", score=.91, variant="首字母", mirrored=False)])
        self.reader._text.side_effect = [[("K07", .99)], [("K-07", .99)]]
        self.assertFalse(reread(self.image, self.box, self.reader))

    def test_skips_clipped_tiny_and_blank_boxes(self):
        for box in [(0, 15, 50, 14), (56, 15, 40, 14), (18, 17, 17, 9), (12, 34, 34, 7)]:
            self.assertFalse(reread(self.image, box, self.reader))
        with self.assertRaises(ValueError):
            reread(self.image, (85, 10, 25, 7), self.reader)
        self.reader._text.assert_not_called()
