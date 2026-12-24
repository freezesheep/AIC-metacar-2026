"""离线检查园区入口接近画面的采样时机、快照与异常隔离。"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from run_log import RunLog


class ApproachLogTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.record = RunLog(
            Path(tmp.name), {"buildings": [], "regions": []},
            SimpleNamespace(speed_kmh=30, accel_mps2=5), scene="园区入口",
        )
        self.addCleanup(self.record.close, SimpleNamespace(result=lambda: {}))
        self.nav = SimpleNamespace(
            phase="行驶", active_plan=1, remaining=22, pool=Mock(),
            task=SimpleNamespace(location_phrase="教学楼北入口", building_name="教学楼", building_id="5"),
            entrance={"direction": "北", "stop_world": (10, 20), "wall_midpoint_world": (10, 16.5)},
        )
        self.pose = {"pos_x": 10, "pos_y": 40, "ori_z": 90}
        self.frames = [
            SimpleNamespace(id=key, frame=np.full((8, 12, 3), 50 + i, np.uint8))
            for i, key in enumerate(("前", "侧/右", "侧/左", "后"))
        ]
        self.snapshot = {
            "pose_gnss": self.pose,
            "sensor": {"ego_rgb_cams": [{"id": f.id} for f in self.frames]},
        }
        self.msg = SimpleNamespace(
            scene_status=SimpleNamespace(used_time=3.0),
            model_dump_json=lambda **kwargs: json.dumps(self.snapshot),
        )

    def sample(self, distance):
        self.nav.remaining = distance
        self.record.approach(self.nav, self.msg, self.frames)

    def flush(self):
        for call in self.nav.pool.submit.call_args_list:
            func, *args = call.args
            func(*args)
        self.nav.pool.submit.reset_mock()

    def events(self):
        rows = (self.record.folder / "events.jsonl").read_text(encoding="utf-8").splitlines()
        return list(map(json.loads, rows))

    def test_three_snapshots_survive_replan_and_camera_buffer_reuse(self):
        self.sample(22.1)
        self.nav.pool.submit.assert_not_called()
        self.sample(21.9)
        self.nav.active_plan = 2
        self.pose["pos_y"] = 31
        self.msg.scene_status.used_time = 6.0
        self.frames[0].frame[:] = 91
        for distance in (26, 22, 21, 12, 11, 5.9, 5):
            self.sample(distance)
        self.assertEqual(self.nav.pool.submit.call_count, 3)
        self.assertFalse(list(self.record.folder.glob("approach_*.png")))
        self.flush()
        events = self.events()
        self.assertEqual([e["threshold_m"] for e in events], [22, 12, 6])
        self.assertEqual([e["plan"] for e in events], [1, 2, 2])
        self.assertEqual([e["time_s"] for e in events], [3, 6, 6])
        self.assertEqual(events[0]["pose"]["pos_y"], 40)
        self.assertEqual(events[0]["remaining_m"], 21.9)
        self.assertEqual(events[0]["distance_to_stop_m"], 20)
        for event in events:
            self.assertEqual(event["event"], "入口接近画面")
            self.assertEqual(event["target"], "教学楼北入口")
            self.assertEqual(event["stop_world"], [10, 20])
            self.assertFalse(event["missing_camera_ids"])
            self.assertEqual([i["id"] for i in event["images"]], [c["id"] for c in event["cameras"]])
            for index, image in enumerate(event["images"]):
                self.assertEqual(image["file"], f"approach_{event['threshold_m']:02d}m_{index}.png")
                path = self.record.folder / image["file"]
                pixels = cv2.imdecode(np.fromfile(path, np.uint8), 1)
                expected = 50 + index if index or event["plan"] == 1 else 91
                self.assertTrue(np.all(pixels == expected))

    def test_skip_other_phases_and_do_not_duplicate_a_short_route(self):
        for self.nav.phase in ("规划", "避障制动", "保护停车", "停稳", "已驻车"):
            self.sample(12)
        self.nav.phase = "行驶"
        entrance = self.nav.entrance
        self.nav.entrance = None
        self.sample(12)
        self.nav.entrance = entrance
        self.record.approach(self.nav, self.msg, [])
        self.nav.pool.submit.assert_not_called()
        self.sample(11.9)
        self.sample(20)
        self.sample(11)
        self.flush()
        self.assertEqual([e["threshold_m"] for e in self.events()], [12])

    def test_recording_failures_do_not_interrupt_driving(self):
        with self.assertLogs("run_log", level="WARNING"):
            self.nav.pool.submit.side_effect = RuntimeError("后台任务停止")
            self.sample(22)
            self.nav.pool.submit.side_effect = None
            self.nav.pool.submit.reset_mock()
            self.frames[-1].frame = None
            self.sample(12)
            with patch("run_log.save_image", side_effect=[None, OSError("写入失败"), None]):
                self.flush()
            event, = self.events()
            self.assertEqual([i["id"] for i in event["images"]], ["前", "侧/左"])
            self.assertEqual(set(event["missing_camera_ids"]), {"侧/右", "后"})
            self.sample(6)
            with patch.object(self.record, "event", side_effect=OSError("事件写入失败")):
                self.flush()
        self.assertEqual(self.nav.phase, "行驶")
