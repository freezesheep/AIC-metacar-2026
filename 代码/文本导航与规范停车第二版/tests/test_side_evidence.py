"""侧视留档使用模拟相机或本地检测框，不连接训练端。"""

import json
import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import metacar
import numpy as np

from perception.vehicle_stream import VehicleStream
from perception.yolo import VehicleBox
from tests import test_live_avoidance as live
from tests.drive_model import Inline
from tests.test_guardrail_vision import render
from tests.test_obstacle_map import hit
from tests.test_obstacle_vision import _blank, _camera


class SideEvidenceTests(unittest.TestCase):
    def setUp(self):
        scene = self.scene = live.LiveAvoidanceTests()
        self.addCleanup(scene.doCleanups)
        scene.setUp()
        self.writer = scene.nav.side_evidence
        self.side = SimpleNamespace(camera_id="左 / 02", stamp=6., pose=(22., 10., 1.57),
                                    image=_blank(), detections=[hit(6)], tracks=[])
        self.world = SimpleNamespace(sides={-1: self.side}, tracks=[], vehicles=None)

    def events(self):
        self.writer.close()
        rows = (self.scene.folder / "events.jsonl").read_text(encoding="utf-8").splitlines()
        return [json.loads(r) for r in rows if "侧视障碍观测" in r]

    def read(self, name):
        return cv2.imdecode(np.fromfile(self.scene.folder / name, np.uint8), cv2.IMREAD_COLOR)

    def test_response_saves_right_camera_and_original_sdk_image_is_not_mutated(self):
        scene = self.scene
        cameras = scene.msg.sensor.ego_rgb_cams
        data = dict(_camera(), id=cameras[1].id)
        data["position"].update(x=0., y=-1.09)
        data["orientation"]["ori_z"] = 90.
        camera = cameras[1] = type(cameras[1]).model_validate(data, by_name=True)
        virtual = dict(_camera(), position=dict(x=1.09, y=0., z=1.91))
        pixels = render(virtual, (9., .4))
        expected = pixels.copy()
        scene.frames.append(metacar.CameraFrame(id=camera.id, frame=pixels))
        scene.nav.respond(scene.api, scene.msg, scene.frames)
        np.testing.assert_array_equal(expected, pixels)
        scene.frames[1].frame[:] = 0  # SDK 下一帧覆盖原来的缓冲区
        event, = self.events()
        self.assertEqual(event["camera_id"], str(camera.id))
        self.assertEqual((event["view"], event["capture_s"]), (1, 6.))
        np.testing.assert_allclose(event["view_pose_xy_yaw_rad"], (22., 61.5, -np.pi / 2))
        self.assertEqual(event["track_ids"], [scene.nav.world.tracks[0].id])
        self.assertEqual(event["boxes"][0]["kind"], "guardrail")
        np.testing.assert_array_equal(self.read(event["image"]), expected)
        self.assertFalse(np.array_equal(self.read(event["annotated"]), expected))

    def test_first_frame_confirmation_throttle_and_recheck(self):
        for t in (6., 6., 6.15, 6.30, 6.45, 6.60, 6.75):
            self.side.stamp = t
            self.side.tracks = [SimpleNamespace(id=2000012, last_seen=t)]
            self.world.tracks = [SimpleNamespace(id=108, source_ids=(3, 2000012), confirmed=t >= 6.3)]
            if t >= 6.6:
                self.side.detections = []
                self.side.tracks = []
            self.writer.capture(t, self.world, {108} if t == 6.30 else set())
        first, confirmation, empty = self.events()
        self.assertEqual((first["view"], first["camera_id"]), (-1, "左 / 02"))
        self.assertEqual(first["reason"], "发现")
        self.assertEqual(confirmation["reason"], "确认")
        self.assertEqual(confirmation["source_ids"], [2000012])
        self.assertEqual(confirmation["confirmed"], [108])
        self.assertEqual((empty["reason"], empty["boxes"], empty["track_ids"]), ("空检复查", [], []))

    def test_both_views_are_independent_and_old_or_repeated_data_is_ignored(self):
        right = SimpleNamespace(**{**vars(self.side), "camera_id": "01", "image": _blank() + 30})
        self.world.sides[1] = right
        self.writer.capture(6., self.world, set())
        self.writer.capture(6.1, self.world, set())
        self.writer.capture(6., self.world, set())
        self.side.stamp = 7.2
        self.writer.capture(7.2, self.world, set())
        events = self.events()
        self.assertEqual([(e["view"], e["capture_s"]) for e in events], [(-1, 6.), (1, 6.), (-1, 7.2)])
        self.assertEqual(events[-1]["reason"], "持续观测")
        self.assertEqual(len({e["image"] for e in events}), 3)
        np.testing.assert_array_equal(self.read(events[1]["image"]), right.image)

    def test_yolo_uses_capture_frame_keeps_filtered_box_and_discards_stale_result(self):
        old_pose = (19., 11., 1.57)
        frame = _blank()
        cam = dict(_camera(), id="左 / 02", frame_shape=list(frame.shape))
        detector = Mock(return_value=[VehicleBox(290, 235, 60, 40, .83),
                                      VehicleBox(421, 0, 219, 272, .93)])
        stream = self.world.vehicles = VehicleStream(detector, Inline(), [])
        self.addCleanup(stream.close)
        stream.offer(-1, 5., old_pose, cam, frame)
        stream.poll(5., old_pose)
        self.world.tracks = stream.poll(5.1, self.side.pose)
        self.side.image[:] = 15
        self.writer.capture(5.1, self.world, set())
        stream.offer(-1, 7., old_pose, cam, frame)
        stream.poll(7., old_pose)
        stream.poll(7.9, self.side.pose)
        self.writer.capture(7.9, self.world, set())
        event, = self.events()
        self.assertEqual(event["source"], "yolo")
        self.assertEqual((event["time_s"], event["capture_s"]), (5.1, 5.))
        self.assertEqual(event["view_pose_xy_yaw_rad"], list(old_pose))
        self.assertEqual([d["accepted"] for d in event["boxes"]], [True, False])
        np.testing.assert_array_equal(self.read(event["image"]), frame)
        self.assertFalse(np.array_equal(self.read(event["annotated"]), frame))

    def test_busy_writer_drops_images_without_waiting_for_encoding(self):
        started, unblock = Event(), Event()

        def slow(*args):
            started.set()
            unblock.wait(3.)

        with patch("side_evidence.save_image", side_effect=slow):
            try:
                self.writer.capture(6., self.world, set())
                self.assertTrue(started.wait(1.))
                for tick in range(7, 14):
                    self.side.stamp = tick
                    self.writer.capture(tick, self.world, set())
                self.assertEqual(self.writer.saved, 0)
                self.assertEqual(self.writer.dropped, 4)
            finally:
                unblock.set()
                self.writer.close()
        self.assertEqual(self.writer.saved, 4)

    def test_encoding_error_only_affects_evidence(self):
        with self.assertLogs("side_evidence", level="WARNING"), patch(
            "side_evidence.save_image", side_effect=OSError("写盘失败")
        ):
            self.writer.capture(6., self.world, set())
            self.writer.close()
        self.assertEqual(self.writer.stats(), dict(saved=0, dropped=0, failed=1))
