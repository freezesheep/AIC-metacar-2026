"""CPU 串并行对照，以及可选 CUDA 图的补位和重用测试。"""
import unittest
from contextlib import closing

import numpy as np

from corpus import ROOT, image, read
from detector import Detector
from inference import select_device
from pipeline import Perception


def sample(num):
    root = ROOT / "demo"
    meta = read(root/"samples"/f"{num:05}.json")
    return meta, {str(r["id"]):image(root/r["file"]) for r in meta["images"]}


class RealtimeTests(unittest.TestCase):
    def test_parallel_no_camera_skipped(self):
        with closing(Perception(threads=1)) as serial, closing(Perception(threads=4)) as parallel:
            for num in (116,117,118):
                item, frames = sample(num)
                if num == 117:
                    frames.pop("1")
                a, b = serial.process(item, frames), parallel.process(item, frames)
                self.assertEqual(a["fresh_cameras"],b["fresh_cameras"])
                self.assertEqual(a["warnings"],b["warnings"])
                self.assertEqual(a["detections"],b["detections"])
                self.assertEqual(a["tracks"],b["tracks"])
                np.testing.assert_array_equal(serial.fusion.grid,parallel.fusion.grid)

    def test_torch_replays_smaller_batches_without_stale_rows(self):
        if select_device("auto") != "torch":
            self.skipTest("本解释器无 PyTorch CUDA")
        import torch
        original = torch.backends.cudnn.allow_tf32
        with closing(Detector(device="torch")) as gpu, closing(Detector(device="cpu")) as cpu:
            for n,keys in [(117,"0123"),(118,"3"),(116,"20"),(117,"123"),(117,"0123")]:
                _,frames = sample(n)
                selected = {key:frames[key] for key in keys}
                actual, expected = gpu.predict(selected), cpu.predict(selected)
                self.assertEqual(list(actual), list(selected))
                for key in keys:
                    self.assertEqual([o["label"] for o in actual[key]],
                                     [o["label"] for o in expected[key]])
                    np.testing.assert_allclose([o["xyxy"] for o in actual[key]],
                                               [o["xyxy"] for o in expected[key]],atol=.1)
        self.assertEqual(torch.backends.cudnn.allow_tf32,original)


if __name__ == "__main__":
    unittest.main()
