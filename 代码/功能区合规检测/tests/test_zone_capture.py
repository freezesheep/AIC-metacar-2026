"""用真实 SDK 消息和合成画面验证静止采集。全程离线，产物只写入临时目录。"""

import csv
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import cv2
import metacar
import numpy as np

from zone_capture import Standstill, record
from zone_replay import build_report, latest_recording, sampling_warnings


def scene(zone_id: str | None = "功能区-A"):
    def region(key, kind, x):
        return dict(id=key, type=kind, pos_x=x, pos_y=3, pos_z=0, ori_x=0, ori_y=0,
                    ori_z=30, length=8, width=4)

    regions = [region("普通区", 0, -12)]
    if zone_id is not None:
        regions.append(region(zone_id, 2, 12))
    return metacar.SceneStaticData.model_validate(
        dict(roads=[], route=[], sub_scenes=[], vla_extension=dict(buildings=[], regions=regions)),
        by_name=True,
    )


def message(t, *, name="模拟功能区", speed=0, x=0, gear=1):
    cams = [
        dict(id=key, position=dict(x=1, y=0, z=1.8), orientation=dict(ori_x=0, ori_y=0, ori_z=yaw),
             fov=90, image_width=64, image_height=48, intrinsic_matrix=[32, 0, 32, 0, 32, 24, 0, 0, 1])
        for key, yaw in [("前视 / 0", 0), ("右视:1", 90), ("左视", -90), ("后视", 180)]
    ]
    return metacar.SimCarMsg.model_validate(
        dict(trajectory=[], obstacles=[], traffic_light_groups=[],
             scene_status=dict(sub_scene_name=name, used_time=t, time_limit=120, end_point=None),
             main_vehicle=dict(id=1, speed=speed, gear=gear, throttle=0, brake=0, steering=0,
                               length=4.8, width=2, height=1.6, left_blinker_on=False,
                               right_blinker_on=False, hazard_lights_on=False, brake_lights_on=False,
                               headlights_on=False),
             pose_gnss=dict(pos_x=x, pos_y=0, pos_z=0, ori_x=0, ori_y=0, ori_z=15,
                            vel_x=speed, vel_y=0, vel_z=0),
             sensor=dict(ego_rgb_cams=cams, v2x_cams=[])),
        by_name=True,
    )


def images(msg):
    # 故意将相机顺序反转，用通道值和梯度检查图像方向、颜色与 ID 对应关系。
    frames = []
    for i, cam in enumerate(msg.sensor.ego_rgb_cams):
        pixels = np.full((48, 64, 3), (41, 55 * i, 0), np.uint8)
        pixels[:, :, 2] = np.arange(64)
        frames.append(metacar.CameraFrame(id=cam.id, frame=pixels))
    return frames[::-1]


class FakeApi:
    def __init__(self):
        self.static = scene()
        self.frames = ()
        self.commands = []

    def get_scene_static_data(self):
        return self.static

    def main_loop(self):
        yield from self.frames

    def set_vehicle_control(self, command, vla_extension=None):
        if vla_extension is not None or command.throttle or command.steering:
            raise AssertionError("静止采集时不得提交答案、给油或转向")
        self.commands.append(command)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class CaptureTests(unittest.TestCase):
    def test_queue_retries_are_distinct_from_missing_samples(self):
        times = [1., 1.25, 1.89]
        busy, = sampling_warnings(dict(queued=3, busy_frames=9), times)
        self.assertIn("0.640", busy)
        self.assertIn("9 个控制帧", busy)
        missing, = sampling_warnings(dict(queued=4, busy_frames=0), times)
        self.assertIn("实际读取 3 组", missing)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "功能区 采样"
        self.api = FakeApi()

    def save(self, frames, **kwargs):
        self.api.frames = frames
        return record(self.api, output=self.root, duration=1, interval=0.5, **kwargs)

    def test_stationary_capture_and_replay(self):
        times = [0, 0.06, 0.12, 0.2, 0.49, 0.5, 0.5, 1, 1.3]
        cameras = images(message(0))
        (folder,) = self.save((message(t, gear=1 if t < 0.2 else 3), cameras) for t in times)
        self.assertEqual(len(self.api.commands), len(times))
        self.assertEqual(latest_recording(self.root), folder)
        extension = self.api.static.vla_extension
        assert extension is not None
        self.assertEqual(read(folder / "static.json")["vla_extension"], extension.model_dump(mode="json"))
        samples = [read(path) for path in sorted((folder / "samples").glob("*.json"))]
        self.assertEqual([s["scene_status"]["used_time"] for s in samples], [0, 0.5, 1])
        first = samples[0]
        self.assertEqual(first["obstacles"], [])
        self.assertNotIn("v2x_cams", first["sensor"])
        self.assertEqual(first["pose_gnss"]["ori_z"], 15)
        self.assertEqual(first["sensor"]["ego_rgb_cams"][0]["image_width"], 64)
        expected = {cam.id: cam.frame for cam in cameras}
        for item in first["images"]:
            self.assertEqual(Path(item["file"]).parent, Path("frames"))
            data = np.frombuffer((folder / item["file"]).read_bytes(), np.uint8)
            np.testing.assert_array_equal(cv2.imdecode(data, cv2.IMREAD_COLOR), expected[item["id"]])
        with (folder / "controls.csv").open(encoding="utf-8-sig", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), len(times) - 1)
        summary = build_report(folder)
        self.assertEqual(summary, read(folder / "summary.json"))
        self.assertEqual(summary["warnings"], [])
        self.assertEqual((summary["samples"], summary["images"], summary["regions"]), (3, 12, 2))
        self.assertEqual(summary["zone_ids"], ["功能区-A"])
        self.assertEqual(summary["cameras"], dict.fromkeys(expected, 3))
        ElementTree.parse(folder / "map.svg")
        self.assertGreater((folder / "index.html").stat().st_size, 0)

    def test_standstill_checks_speed_motion_and_time(self):
        hold = Standstill()
        sequence = [(0, 0), (0.06, -0.08), (0.12, 0.12), (0.18, -0.04)]
        commands = [hold.update(message(t, speed=v)) for t, v in sequence]
        self.assertEqual([c.gear.value for c in commands], [1, 1, 1, 3])
        self.assertTrue(all(0 < c.brake <= 0.1 for c in commands[:2]))
        for t, x, speed in [(0.3, 1, 0), (0.45, 1, -0.4), (0.6, 1, math.nan),
                            (math.inf, 1, 0), (0.7, math.nan, 0)]:
            cmd = hold.update(message(t, x=x, speed=speed, gear=2))
            self.assertEqual(cmd.gear, metacar.GearMode.REVERSE)
            self.assertGreater(cmd.brake, 0)
        parked = hold.update(message(1, gear=3))
        self.assertEqual((parked.gear.value, parked.throttle, parked.brake), (3, 0, 0))

    def test_restart_and_scene_change_get_separate_records(self):
        def steps():
            for t in (10, 10.15, 0):
                yield message(t), []
            self.api.static = scene("功能区-B")
            yield message(0, name="新场景"), []

        folders = self.save(steps())
        self.assertEqual(len(set(folders)), 3)
        self.assertEqual([c.gear.value for c in self.api.commands], [1, 3, 1, 1])
        self.assertEqual([build_report(f)["zone_ids"] for f in folders],
                         [["功能区-A"], ["功能区-A"], ["功能区-B"]])

    def test_missing_and_changed_png_are_not_counted(self):
        msg = message(0)
        (folder,) = self.save([(msg, images(msg))])
        sample = folder / "samples/00000.json"
        original = sample.read_bytes()
        a, b, c, d = (folder / item["file"] for item in read(sample)["images"])
        a.unlink()
        b.write_bytes(c.read_bytes())  # 尺寸、格式仍然正确，仅内容不同。
        d.write_bytes(b"broken")
        summary = build_report(folder)
        self.assertEqual(summary["images"], 1)
        self.assertTrue(summary["warnings"])
        self.assertEqual(sample.read_bytes(), original)

    def test_missing_zone_and_frame_still_produce_diagnostics(self):
        self.api.static = scene(None)
        msg = message(0, gear=3)
        cams = images(msg)
        (folder,) = self.save([(msg, cams), (message(1, gear=3), cams), (message(2), [])],
                              exit_after=True)
        self.assertEqual(len(self.api.commands), 2)
        summary = build_report(folder)
        self.assertEqual(summary["zone_ids"], [])
        self.assertEqual(summary["images"], 8)
        self.assertTrue(summary["warnings"])
        self.api.static = scene()
        cams[0].frame = None
        (folder,) = self.save([(msg, cams[:-1]), (message(1, gear=3), [])])
        summary = build_report(folder)
        self.assertEqual(summary["images"], 2)
        self.assertTrue(summary["warnings"])

    def test_reject_invalid_session_and_skip_invalid_time(self):
        for duration, interval in [(0, 1), (1, -1), (math.inf, 1), (1, math.nan)]:
            with self.assertRaises(ValueError):
                record(self.api, output=self.root, duration=duration, interval=interval)
        with self.assertRaises(RuntimeError):
            self.save([])
        (folder,) = self.save([(message(math.nan), []), (message(0), [])])
        self.assertEqual(len(self.api.commands), 2)
        self.assertEqual(build_report(folder)["samples"], 1)
        self.api.static.vla_extension = None
        with self.assertRaises(ValueError):
            self.save([(message(0), [])])

    def test_foreign_recording_is_never_overwritten(self):
        msg = message(0, gear=3)
        (own,) = self.save([(msg, images(msg)), (message(1, gear=3), images(msg))])
        other = self.root / "z-other"
        (other / "samples").mkdir(parents=True)
        (other / "samples/00000.json").write_text("{}", encoding="utf-8")
        meta = other / "static.json"
        meta.write_text('{"project":"other-task","format":1}', encoding="utf-8")
        page = other / "index.html"
        page.write_bytes(b"original")
        self.assertEqual(latest_recording(self.root), own)
        with self.assertRaises(ValueError):
            build_report(other)
        self.assertEqual(page.read_bytes(), b"original")
        self.assertFalse((other / "summary.json").exists())

    def test_partial_recording_and_embedded_text(self):
        closed = []

        def interrupt():
            try:
                msg = message(0, name="</script><script>bad()</script>")
                yield msg, images(msg)
                raise KeyboardInterrupt
            finally:
                closed.append(True)

        with self.assertRaises(KeyboardInterrupt):
            self.save(interrupt())
        self.assertEqual(closed, [True])
        folder = latest_recording(self.root)
        self.assertEqual(read(folder / "summary.json")["images"], 4)
        page = (folder / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("<script>bad()", page)
        self.assertIn(r"\u003c/script>", page)

    def test_invalid_image_path_and_camera_calibration(self):
        msg = message(0, gear=3)
        msg.sensor.ego_rgb_cams[0].image_width = 640
        (folder,) = self.save([(msg, images(msg)), (message(1, gear=3), images(msg))])
        path = folder / "samples/00000.json"
        sample = read(path)
        self.assertTrue(sample["images"][-1]["warning"])
        item = sample["images"][0]
        (folder / "other.png").write_bytes((folder / item["file"]).read_bytes())
        item["file"] = "frames/../other.png"
        path.write_text(json.dumps(sample), encoding="utf-8")
        report = build_report(folder)
        self.assertEqual(report["images"], 7)
        self.assertGreaterEqual(len(report["warnings"]), 2)
        self.assertNotIn("../other.png", (folder / "index.html").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
