"""只使用真实 SDK 数据模型、模拟消息和本地原图，不连接训练端。"""
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from metacar.models import ObstacleInfo

import zone_obstacle_report
from .test_zone_capture import FakeApi, images, message
from zone_capture import record
from zone_data import ROOT, read_json
from zone_obstacles import sdk_status


THIRD = ROOT/"submissions/20261219_124122_317358"


def obstacle(**changes):
    fields = dict(id=12, type=6, pos_x=1.5, pos_y=-2., pos_z=0., vel_x=-3., vel_y=4.,
                  vel_z=0., ori_x=0., ori_y=0., ori_z=90., length=4., width=2., height=1.6,
                  extra_info="模拟车辆")
    return ObstacleInfo.model_validate(fields | changes, by_name=True)


class ObstacleTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name)

    def capture(self, messages):
        api = FakeApi()
        api.frames = [(m, images(m)) for m in messages]
        folders = record(api, output=self.output, duration=1., interval=.5)
        self.assertEqual(len(api.commands), len(messages))
        return folders

    def test_nonempty_between_camera_samples_and_after_capture(self):
        frames = [message(t) for t in (0., .1, .5, 1., 1.1)]
        frames[1].obstacles = [obstacle(), obstacle(type=29, id=45, pos_x=math.nan)]
        frames[2].obstacles = [obstacle(vel_y=math.inf)]
        frames[4].obstacles = [obstacle(type=7, id=45)]
        folder, = self.capture(frames)
        info = read_json(folder/"obstacles.json")
        self.assertTrue(info["final"])
        self.assertEqual(info["stages"]["capture"], {"empty": 2, "nonempty": 3})
        self.assertEqual((info["frames"], info["first_nonempty_s"], info["peak"]), (5, .1, 2))
        self.assertEqual(info["types"], {"CAR": 2, "ROAD_OBSTACLE": 1, "STATIC": 1})
        self.assertEqual((info["located"], info["with_velocity"]), (3, 2))
        self.assertEqual(info["ids"], [12, 45])
        rows = [json.loads(s) for s in (folder/"obstacles.jsonl").read_text(encoding="utf8").splitlines()]
        self.assertEqual([q["time_s"] for q in rows], [0., .1, .5, 1., 1.1])
        self.assertEqual(rows[1]["obstacles"][0], obstacle().model_dump(mode="json"))
        self.assertIsNone(rows[1]["obstacles"][1]["pos_x"])
        self.assertIsNone(rows[2]["obstacles"][0]["vel_y"])
        sample = read_json(folder/"samples/00001.json")
        self.assertEqual(sample["obstacles"], rows[2]["obstacles"])
        self.assertEqual(sample["pose_gnss"], rows[2]["pose_gnss"])
        self.assertEqual(read_json(folder/"obstacle_views.json")["sdk"], info)

    def test_no_mix_across_scene_change_and_clock_reset(self):
        a, b, c = message(.3), message(.1), message(.2, name="另一场")
        a.obstacles = [obstacle()]
        old, reset, switched = self.capture([a, b, c])
        for folder in (old, reset, switched):
            result = read_json(folder/"obstacles.json")
            self.assertEqual(result["frames"], 1)
            self.assertEqual(result["nonempty_frames"], int(folder == old))
        self.assertIn("均为空列表", read_json(switched/"obstacles.json")["status"])

    def test_missing_or_invalid_is_not_empty(self):
        self.assertIn("无法判断", sdk_status(None))
        first, last = message(0), message(1.)
        del first.obstacles
        last.obstacles = [obstacle(pos_x=math.nan)]
        folder, = self.capture([first, last])
        info = read_json(folder/"obstacles.json")
        self.assertEqual((info["empty_frames"], info["unavailable_frames"], info["nonempty_frames"]), (0, 1, 1))
        self.assertIn("未找到有效平面坐标", info["status"])

    def test_detector_error_does_not_discard_sdk_or_fail_capture(self):
        with (patch.object(zone_obstacle_report, zone_obstacle_report.candidates.__name__,
                           side_effect=RuntimeError("模拟失败")),
              self.assertLogs("zone_obstacles", level="ERROR")):
            folder, = self.capture([message(0), message(1.)])
        self.assertEqual(read_json(folder/"obstacles.json")["empty_frames"], 2)
        self.assertTrue((folder/"index.html").is_file())

    @unittest.skipUnless((THIRD/"survey/samples").is_dir(), "需要场景三原图")
    def test_historical_images_do_not_prove_sdk_empty(self):
        result = zone_obstacle_report.diagnose(THIRD, self.output)
        self.assertIsNone(result["sdk"])
        self.assertEqual((result["checked"], result["warnings"]), (596, []))
        rows = {row["file"]: row for row in result["observations"] if row["kind"] == "银色车"}
        self.assertTrue(all(f"survey/frames/{i:05d}_02.png" in rows for i in range(85, 94)))
        self.assertIsNone(rows["survey/frames/00093_02.png"]["foot_xy"])
        self.assertTrue(all(result["counts"][kind] > 0 for kind in ("水马", "锥桶", "银色车")))
        self.assertIn("没有采集记录", (self.output/"obstacles.html").read_text(encoding="utf8"))
