"""用场景三实采地图和西入口任务牌检查导航、停车及留图。车辆运动由单车模型模拟。"""

import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import metacar
import numpy as np

import config
from control.speed import DriveLimits
from controller import navigate
from perception.ocr import SignReader
from replay import read_json
from tests.drive_model import CAPTURE, Inline, ModelScene


RUN = config.RUNS / "20261218_132947_206478"
BOARD = "在100秒时间限制内到达147培训基地西入口停车，并全程控制时速小于等于30km/h"


class CampusArrivalTests(unittest.TestCase):
    @unittest.skipUnless(
        (RUN / "opening.json").is_file()
        and (RUN / "static.json").is_file()
        and (CAPTURE / "static.json").is_file(),
        "缺少场景三西入口实采或离线模型基础采样",
    )
    def test_recorded_west_entrance_with_simulated_motion(self):
        api = ModelScene("E", 1, missing=True)
        ext, start = read_json(RUN / "static.json"), read_json(RUN / "opening.json")
        api.static.vla_extension = metacar.VLAExtension.model_validate(ext, by_name=True)
        api.msg.pose_gnss = type(api.msg.pose_gnss).model_validate(start["pose_gnss"], by_name=True)
        # 同一地图还下发了停车位，入口任务不能切到入库分支。
        api.msg.obstacles = [
            metacar.ObstacleInfo.model_validate(o, by_name=True) for o in start["obstacles"]
        ]
        api.heading = -math.radians(api.msg.pose_gnss.ori_z)
        api.msg.scene_status.sub_scene_name = "任意名称"
        api.blank[:] = (216, 217, 218)
        files = sorted(RUN.glob("board_*.png"), key=lambda f: float(f.stem.split("_")[1]))
        if len(files) < 2:
            self.skipTest("缺少西入口实采任务牌画面")
        photos = [cv2.imdecode(np.fromfile(f, np.uint8), 1) for f in files[:3]]
        self.assertTrue(all(frame is not None for frame in photos))
        original = api.main_loop

        def frames():
            for msg, views in original():
                if api.steps <= 15:
                    views[0].frame = photos[min(api.steps // 5, len(photos) - 1)]
                elif msg.main_vehicle.gear == metacar.GearMode.PARKING:
                    # 模拟回显帧左视缺失，仍应能取到请求挂挡时缓存的左视图。
                    views = views[:2] + views[3:]
                yield msg, views

        api.main_loop = frames
        with TemporaryDirectory() as tmp:
            folder = navigate(api, Path(tmp), DriveLimits(30, 5), SignReader(), executor=Inline())[-1]
            result = read_json(folder / "result.json")
            self.assertTrue(result["parked"], result)
            events = [
                json.loads(line)
                for line in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            parked = [e["time_s"] for e in events if e["event"] == "确认P挡"]
            saved = [e for e in events if e["event"] == "入口到达画面"]
            self.assertTrue(parked and saved)
            self.assertGreaterEqual(saved[0]["time_s"], min(parked))
            cameras = {str(c.id) for c in api.msg.sensor.ego_rgb_cams}
            records = [item for event in saved for item in event["images"]]
            self.assertEqual({item["id"] for item in records}, cameras)
            self.assertTrue(any(item["time_s"] < min(parked) for item in records))
            images = list(folder.glob("arrival_*.png"))
            self.assertEqual({img.name for img in images}, {item["file"] for item in records})
            for image in images:
                self.assertIsNotNone(cv2.imdecode(np.fromfile(image, np.uint8), 1))

        self.assertEqual(len(api.texts), 1)
        submitted = api.texts[0].text_info
        self.assertEqual(submitted.ocr_text, BOARD)
        self.assertEqual(submitted.time_phrase, "在100秒时间限制内")
        self.assertEqual(submitted.location_phrase, "147培训基地西入口")
        self.assertEqual(submitted.action_phrase, "到达并停车，并全程控制时速小于等于30km/h")
        self.assertEqual(result["map_layout"], "open")
        self.assertEqual(result["task"]["entrance_direction"], "西")
        self.assertIsNone(result["unit"])
        self.assertIsNone(result["parking"])
        entrance = result["entrance"]
        self.assertEqual(entrance["direction"], "西")
        self.assertEqual(entrance["compass"]["east_deg"], -90)
        self.assertEqual(entrance["approach"], "parallel")
        np.testing.assert_allclose(entrance["wall_midpoint_world"], [220, -21.5], atol=1e-6)
        np.testing.assert_allclose(entrance["stop_world"], [220, -18], atol=1e-6)
        self.assertLess(math.dist(result["last_pose"][2:], entrance["stop_world"]), 0.4)
        self.assertLess(abs(entrance["along_error_m"]), 0.20)
        self.assertEqual(
            [e["threshold_m"] for e in events if e["event"] == "入口接近画面"], [22, 12, 6]
        )
        self.assertLess(result["last_pose"][0], 100)
        self.assertEqual(api.commands[-1].gear, metacar.GearMode.PARKING)
