"""相机异步存档测试。所有样本、原图和页面仅写入临时目录。"""
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from camera_log import CameraLog
from patrol.realtime import Source


def group(seq, values, fresh="0123"):
    frames = {str(i): np.full((5, 8, 3), v, dtype=np.uint8) for i, v in enumerate(values)}
    sample = dict(scene_status={"used_time": seq*.1}, images=[
        dict(id=k, width=8, height=5) for k in frames])
    obs = dict(fresh_cameras=list(fresh), time_s=seq*.1,
               detections={"0": [dict(label="vehicle", xyxy=[0, 1, 3, 4], confidence=.83)]},
               tracks=[dict(id=7, xy_m=[1., 2.], motion="moving", vxy_mps=[1., 0.])])
    return Source(seq, 0, 0., sample), frames, obs


class CameraRecordingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)/"照片"
        self.writer = CameraLog(self.folder, [], reserve_bytes=0, capacity=4)
        self.addCleanup(self.writer.close)

    def record(self, seq):
        return json.loads((self.folder/"samples"/f"{seq:05d}.json").read_text(encoding="utf-8"))

    def test_lossless_source_and_reuse_across_missing_sequence(self):
        first = group(2, [1, 2, 3, 4])
        second = group(4, [7, 2, 3, 4], "0")
        self.writer.offer(*first)
        self.writer.offer(*second)
        self.writer.offer(*group(6, [7, 2, 3, 4], ""))
        result = self.writer.close()
        self.assertIsNone(result["error"])
        self.assertEqual((result["samples"], result["png_files"]), (3, 5))
        self.assertEqual(self.record(4)["perception"], second[2])
        self.assertEqual([i["source_seq"] for i in self.record(6)["images"]], [4, 2, 2, 2])
        self.assertEqual(self.record(4)["images"], self.record(6)["images"])
        for i in self.record(4)["images"]:
            bgr = cv2.imdecode(np.fromfile(self.folder/i["file"], dtype=np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(bgr, second[1][i["id"]])
        page = Path(result["viewer"]).read_text(encoding="utf-8")
        self.assertIn("frames/00004_0.png", page)
        self.assertIn('"xyxy":[0,1,3,4]', page)

    def test_no_overwrite_and_low_disk(self):
        self.writer.close()
        sentinel = self.folder/"static.json"
        sentinel.write_text("keep", encoding="utf-8")
        for name, reserve in [(self.folder, 0), (self.folder/"out", 2**65)]:
            log = CameraLog(name, [], reserve_bytes=reserve)
            log.offer(*group(1, range(4)))
            summary = log.close()
            self.assertTrue(summary["error"])
            self.assertEqual(summary["dropped_samples"], 1)
            self.assertEqual(summary["png_files"], 0)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_throttled_frames_keep_source_and_final_frame(self):
        self.writer.note_load(1.6, "aging_plan")
        self.writer.offer(*group(1, range(4)))
        self.writer.offer(*group(2, [7, 1, 2, 3], "0"))
        for seq in range(3, 7):
            self.writer.offer(*group(seq, [7, 1, 2, 3], ""))
        summary = self.writer.close()
        self.assertEqual((summary["samples"], summary["png_files"]), (3, 5))
        self.assertEqual((summary["dropped_samples"], summary["throttled_samples"]), (3, 3))
        self.assertFalse((self.folder / "samples/00002.json").exists())
        self.assertEqual([i["source_seq"] for i in self.record(5)["images"]], [2, 1, 1, 1])
        self.assertEqual(self.record(6)["images"][0]["source_t"], .2)
        self.assertEqual(self.record(6)["perception"]["fresh_cameras"], [])
        bgr = cv2.imdecode(np.fromfile(self.folder/"frames/00002_0.png", dtype=np.uint8), 1)
        self.assertTrue(np.all(bgr == 7))
        self.assertEqual(self.writer.close(), summary)

    def test_recovers_full_rate_only_after_load_settles(self):
        self.writer.note_load(1.5)
        self.writer.offer(*group(1, range(4)))
        self.writer.note_load(.4)
        for seq in range(2, 8):
            self.writer.offer(*group(seq, range(4), ""))
        self.assertEqual(self.writer.close()["throttled_samples"], 3)
        self.assertEqual(sorted(int(p.stem) for p in (self.folder/"samples").glob("*.json")),
                         [1, 5, 6, 7])

    def test_new_hazard_and_warning_bypass_throttle_once(self):
        for seq in range(1, 7):
            self.writer.note_load(1.4, "new_hazard" if seq >= 2 else "aging_plan")
            src, frames, obs = group(seq, range(4))
            if seq >= 3:
                obs["warnings"] = ["sensor_warning"]
            self.writer.offer(src, frames, obs)
        self.assertEqual(self.writer.close()["throttled_samples"], 2)
        self.assertEqual(sorted(int(p.stem) for p in (self.folder/"samples").glob("*.json")),
                         [1, 2, 3, 6])

    def test_load_increase_and_new_epoch_are_kept(self):
        for seq in range(1, 6):
            self.writer.note_load(.9 if seq < 4 else 1.5)
            src, frames, obs = group(seq, range(4))
            self.writer.offer(replace(src, epoch=int(seq == 5)), frames, obs)
        self.assertEqual(self.writer.close()["throttled_samples"], 1)
        self.assertEqual(sorted(int(p.stem) for p in (self.folder/"samples").glob("*.json")),
                         [1, 3, 4, 5])

    def test_queue_pressure_recovers_dropped_fresh_image(self):
        # 让写盘线程暂时卡住，验证感知不会等磁盘，恢复后不把早先图片关联到新帧。
        started, release = Event(), Event()
        original = self.writer._save
        def delayed(*args):
            started.set()
            if not release.wait(4):
                raise TimeoutError()
            return original(*args)

        with patch.object(self.writer, "_save", side_effect=delayed):
            try:
                self.writer.offer(*group(1, range(4)))
                self.assertTrue(started.wait(3))
                for seq in range(2, 6):
                    self.writer.offer(*group(seq, range(4), ""))
                self.writer.offer(*group(6, [9, 1, 2, 3], "0"))
                self.assertEqual(self.writer.dropped, 1)
            finally:
                release.set()
        from time import sleep, perf_counter
        until = perf_counter()+3
        while self.writer.frames < 5 and perf_counter() < until:
            sleep(.005)
        self.writer.offer(*group(7, [9, 1, 2, 3], ""))
        result = self.writer.close()
        self.assertIsNone(result["error"])
        self.assertEqual(self.record(7)["images"][0]["source_seq"], 6)
        self.assertTrue((self.folder/"frames"/"00006_0.png").is_file())
