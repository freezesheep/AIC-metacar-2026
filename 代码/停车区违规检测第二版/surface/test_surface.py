"""从第二版目录执行 python -B -m unittest surface.test_surface。"""

import hashlib
import json
import unittest

import numpy as np

from . import SurfaceModel
from .dataset import HERE, IGNORE, load_dataset, load_example


class SurfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = SurfaceModel()
        cls.samples = load_dataset()

    def test_input(self):
        bgr = np.zeros((115, 203, 3), np.uint8)
        for bad in [bgr.astype(np.float32), bgr[:, :, 0], bgr[:0]]:
            with self.assertRaises(ValueError):
                self.model.predict(bad)
        with self.assertRaises(ValueError):
            self.model.predict(bgr, horizon=-0.1)
        self.assertFalse(self.model.predict(bgr, horizon=1).any())

    def test_geometry(self):
        image, _ = load_example(self.samples[0])
        copy = image.copy()
        pred = self.model.predict(image)
        self.assertEqual(image.shape[:2], pred.shape)
        self.assertEqual(pred.dtype, np.uint8)
        self.assertFalse(pred[:240].any())
        self.assertTrue(self.model.predict(image, camera_id="0")[470, 320] == 0)
        self.assertTrue(np.array_equal(image, copy))
        self.assertTrue(np.array_equal(pred, self.model.predict(image, 1)))

    def test_dataset_and_reports(self):
        digest = hashlib.sha256((HERE / "surface.npz").read_bytes()).hexdigest()
        for split in ("val", "test"):
            saved = json.loads((HERE / f"{split}.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["model_sha256"], digest)
            cm = np.zeros((4, 4), np.int64)
            for sample in self.samples:
                if sample["split"] != split:
                    continue
                self.assertFalse(sample["synthetic"])
                bgr, labels = load_example(sample)
                pred = self.model.predict(bgr, int(sample["image"][-6:-4]))
                valid = labels != IGNORE
                self.assertTrue(valid.any())
                self.assertTrue(np.all(pred < 4))
                self.assertTrue(np.all(labels[valid] < 4))
                cm += np.bincount(labels[valid] * 4 + pred[valid], minlength=16).reshape(4, 4)
            self.assertEqual(cm.tolist(), saved["confusion_truth_by_prediction"])


if __name__ == "__main__":
    unittest.main()
