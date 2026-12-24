"""静止采集与回放回归。使用真实 MetaCar 数据模型和合成四路画面，完全离线。"""

import csv
import json
import math
import unittest
from datetime import datetime
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import cv2
import metacar
import numpy as np

from capture import record
from platform_api import Standstill
from replay import build_report, latest_recording, read_json, read_samples


def region(key, kind, x, yaw):
    return dict(id=key, type=kind, pos_x=x, pos_y=10, pos_z=0, length=5.5,
                width=2.6, ori_x=0, ori_y=0, ori_z=yaw)


def scene(regions=None):
    if regions is None:
        regions = [region("P-01", 0, -4, 90), region("禁停<&>", 1, 4, 45)]
    return metacar.SceneStaticData.model_validate(
        dict(roads=[], route=[], sub_scenes=[],
             vla_extension=dict(buildings=[], regions=regions)),
        by_name=True,
    )


def message(t, *, speed=0.0, name="模拟停车区违规检测", gear=None, x=-13):
    cameras = [
        dict(id=label, position=dict(x=1.2, y=0, z=1.5),
             orientation=dict(ori_x=0, ori_y=0, ori_z=yaw),
             fov=90, intrinsic_matrix=[48, 0, 48, 0, 48, 32, 0, 0, 1],
             image_width=96, image_height=64)
        for label, yaw in [("前视 / CAM-01", 0), ("右视:02", 90), ("左视", 270), ("后视", 180)]
    ]
    car = dict(
        id=1, speed=speed, gear=gear if gear is not None else (1 if t < 0.2 else 3),
        throttle=0, brake=0, steering=0, length=4.8, width=2.1, height=1.6,
        left_blinker_on=False, right_blinker_on=False, hazard_lights_on=False,
        brake_lights_on=False, headlights_on=False,
    )
    obj = region(100, 6, 4, 45)
    obj.update(height=1.7, vel_x=0, vel_y=0, vel_z=0, extra_info="不应写入样本")
    return metacar.SimCarMsg.model_validate(
        dict(trajectory=[], main_vehicle=car, traffic_light_groups=[], obstacles=[obj],
             scene_status=dict(sub_scene_name=name, used_time=t, time_limit=240, end_point=None),
             pose_gnss=dict(pos_x=x, pos_y=-3, pos_z=0, ori_x=0, ori_y=0, ori_z=-14,
                            vel_x=speed, vel_y=0, vel_z=0),
             sensor=dict(ego_rgb_cams=cameras, v2x_cams=[])),
        by_name=True,
    )


def images(msg):
    frames = []
    for i, camera in enumerate(msg.sensor.ego_rgb_cams):
        # 用不同的 BGR 和通道内梯度检查像素顺序、方向和通道错配。
        frame = np.full((64, 96, 3), (123, 41*i, 13), np.uint8)
        frame[:, :, 2] = np.arange(96)
        frames.append(metacar.CameraFrame(id=camera.id, frame=frame))
    return frames[::-1]


class FakeApi:
    def __init__(self, frames):
        self.frames = frames
        self.static = scene()
        self.commands = []

    def get_scene_static_data(self):
        return self.static

    def main_loop(self):
        yield from self.frames

    def set_vehicle_control(self, command, vla_extension=None):
        if vla_extension is not None:
            raise AssertionError("静止采集不能上报 VLA 结果")
        if command.throttle or command.steering:
            raise AssertionError("静止采集不能给油或转向")
        self.commands.append(command)


class StandstillTests(unittest.TestCase):
    def test_park_only_after_low_speed_and_quiet_position(self):
        hold = Standstill()
        seq = [(0, 0), (0.06, -0.08), (0.12, 0.122), (0.18, -0.041)]
        commands = [hold.update(message(t, speed=v, gear=1)) for t, v in seq]
        self.assertEqual([c.gear.value for c in commands], [1, 1, 1, 3])
        self.assertTrue(all(c.brake > 0 for c in commands[:3]))

    def test_drift_reverse_motion_and_invalid_values_never_request_park(self):
        hold = Standstill()
        hold.update(message(0))
        for t, x, speed in [(0.11, -12, 0), (0.22, -12, -0.3), (0.35, -12, math.nan),
                            (math.inf, -12, 0), (0.5, math.nan, 0)]:
            cmd = hold.update(message(t, x=x, speed=speed, gear=2))
            self.assertEqual(cmd.gear, metacar.GearMode.REVERSE)
            self.assertGreater(cmd.brake, 0)
            self.assertEqual(cmd.throttle, 0)


class CaptureTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "停车区 测试"
        self.api = FakeApi([])

    def save(self, frames, **kwargs):
        self.api.frames = frames
        return record(self.api, output=self.root, duration=1, interval=0.5, **kwargs)

    def test_full_recording_and_replay(self):
        times = [0, 0.05, 0.15, 0.2, 0.49, 0.5, 0.51, 1, 1.5]
        msgs = [message(t, speed=-0.04 if t == 0.05 else 0) for t in times]
        frames = images(msgs[0])
        (folder,) = self.save((msg, frames) for msg in msgs)
        self.assertEqual(len(self.api.commands), len(times))
        self.assertEqual(latest_recording(self.root), folder)
        meta = read_json(folder / "static.json")
        self.assertEqual(meta["vla_extension"]["regions"],
                         self.api.static.vla_extension.model_dump(mode="json")["regions"])
        data = list(read_samples(folder))
        self.assertEqual([s["scene_status"]["used_time"] for s in data], [0, 0.5, 1])
        self.assertEqual(data[0]["scene_status"]["time_limit"], 240)
        self.assertNotIn("obstacles", data[0])
        self.assertNotIn("v2x_cams", data[0]["sensor"])
        self.assertEqual(len(data[0]["sensor"]["ego_rgb_cams"][0]["intrinsic_matrix"]), 9)
        by_id = {f.id: f.frame for f in frames}
        for im in data[0]["images"]:
            self.assertEqual(Path(im["file"]).parent, Path("frames"))
            png = np.frombuffer((folder / im["file"]).read_bytes(), np.uint8)
            np.testing.assert_array_equal(cv2.imdecode(png, 1), by_id[im["id"]])
        with (folder / "controls.csv").open(encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([float(r["t_s"]) for r in rows], times[:-1])
        self.assertTrue(all(float(r["throttle_cmd"]) == float(r["steering_cmd"]) == 0 for r in rows))
        self.assertEqual(float(rows[1]["speed_mps"]), -0.04)
        summary = build_report(folder)
        self.assertEqual(summary["recording"]["received"], len(rows))
        self.assertEqual(summary["recording"]["park_request_s"], 0.15)
        self.assertEqual(summary["recording"]["park_echo_s"], 0.2)
        self.assertEqual(summary["warnings"], [])
        self.assertAlmostEqual(summary["max_speed_mps"], 0.04)
        self.assertEqual((summary["samples"], summary["images"], summary["regions"]), (3, 12, 2))
        self.assertEqual(summary["cameras"], {key: 3 for key in by_id})
        self.assertEqual(sorted(summary["region_types"].values()), [1, 1])
        self.assertEqual(read_json(folder / "summary.json"), summary)
        self.assertNotIn("/*DATA*/", (folder / "index.html").read_text(encoding="utf8"))
        svg = ElementTree.parse(folder / "map.svg")
        text = "".join(svg.getroot().itertext())
        for label in ["主车", "P-01", "禁停<&>"]:
            self.assertIn(label, text)
        transforms = [g.get("transform", "") for g in svg.iter()]
        for yaw in (90, 45, -14):
            self.assertTrue(any(f"rotate({yaw}" in tr for tr in transforms))

    def test_switch_and_restart_reinitialize_static_and_hold(self):
        def steps():
            for t in (10, 10.15, 10.15, 0):
                yield message(t, gear=1), []
            self.api.static = scene([region("P-02", 0, 7, 135)])
            yield message(0, gear=1, name="第二停车区"), []

        with patch("capture.datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 18, 16, 0)
            folders = self.save(steps())
        self.assertEqual(len(set(folders)), 3)
        self.assertEqual([c.gear.value for c in self.api.commands], [1, 3, 3, 1, 1])
        self.assertEqual([len(list(read_samples(f))) for f in folders], [1, 1, 1])
        meta = read_json(folders[-1] / "static.json")
        self.assertEqual(meta["scene"], "第二停车区")
        self.assertEqual(meta["vla_extension"]["regions"][0]["id"], "P-02")

    def test_exit_after_window_and_missing_feed(self):
        msg = message(10)
        bad = images(msg)[0]
        bad.frame = None
        (folder,) = self.save([(msg, [bad]), (message(11), []), (message(12), [])], exit_after=True)
        self.assertEqual(len(self.api.commands), 2)
        summary = build_report(folder)
        self.assertEqual(summary["images"], 0)
        self.assertTrue(any("缺图" in w for w in summary["warnings"]))
        self.assertTrue((folder / "index.html").is_file())

    def test_missing_corrupted_or_resized_png_and_parent_path(self):
        msg = message(0.4)
        (folder,) = self.save([(msg, images(msg))])
        path = folder / "samples" / "00000.json"
        data = read_json(path)
        a, b, c, d = (folder / im["file"] for im in data["images"])
        a.write_bytes(b"bad image")
        b.unlink()
        c.write_bytes(cv2.imencode(".png", np.ones((3, 3, 3), np.uint8))[1].tobytes())
        (folder / "outside.png").write_bytes(d.read_bytes())
        data["images"][3]["file"] = "frames/../outside.png"
        path.write_text(json.dumps(data), encoding="utf8")
        original = path.read_bytes()
        summary = build_report(folder)
        self.assertEqual(summary["images"], 0)
        self.assertGreaterEqual(len(summary["warnings"]), 4)
        self.assertEqual(path.read_bytes(), original)

    def test_absent_regions_and_control_log(self):
        self.api.static = scene([])
        msg = message(0.4)
        (folder,) = self.save([(msg, images(msg))])
        (folder / "controls.csv").unlink()
        summary = build_report(folder)
        self.assertEqual(summary["regions"], 0)
        self.assertEqual(summary["images"], 4)
        self.assertGreaterEqual(len(summary["warnings"]), 2)

    def test_empty_connection_and_invalid_timestamp(self):
        with self.assertRaises(RuntimeError):
            self.save([])
        with self.assertLogs("capture", level="WARNING"):
            (folder,) = self.save([(message(math.nan), []), (message(0), [])])
        self.assertEqual(len(self.api.commands), 2)
        self.assertEqual(len(list(read_samples(folder))), 1)

    def test_reject_non_vla_without_command(self):
        self.api.static.vla_extension = None
        with self.assertRaises(ValueError):
            self.save([(message(0), [])])
        self.assertEqual(self.api.commands, [])


if __name__ == "__main__":
    unittest.main()
