"""独立于历史图片的合成帧，覆盖文本、导航与子场景的边界。"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import metacar
import numpy as np

from control.avoidance import Surroundings
from control.speed import DriveLimits
from controller import navigate
from perception.instruction import parse_instruction
from perception.ocr import Reading
from tests.drive_model import Inline
from tests.example import message, static_data

KNOWN = "在100秒内到达示例园区A栋一单元门口停车，并且全程不得超过30km/h"
UNKNOWN = "最迟在100秒内抵达云栖雅庭2号楼二单元门口停车，途中最高车速须小于等于30km/h"


class BoardSubmissionTests(unittest.TestCase):
    def setUp(self):
        output = TemporaryDirectory()
        self.addCleanup(output.cleanup)
        self.output = Path(output.name)
        self.api = Mock()
        self.static = static_data()
        self.api.get_scene_static_data.return_value = self.static
        self.image = np.full((540, 960, 3), (120, 145, 160), np.uint8)
        self.board = UNKNOWN
        self.invalid_camera = False
        self.sent = []
        self.commands = []

        def send(command, vla_extension=None):
            self.commands.append(command)
            if vla_extension:
                self.sent.append((self.t, vla_extension.text_info))

        self.api.set_vehicle_control.side_effect = send

    def read(self, image, buildings):
        if self.board is None:
            return Reading("synthetic", [], None, "限速从句不完整")
        return Reading("synthetic", [], parse_instruction(self.board, buildings), "")

    def frame(self, t, *, speed=0, x=80):
        self.t = t
        msg = message(t, x=x, speed=speed, gear=metacar.GearMode.DRIVE)
        msg.obstacles = []
        msg.pose_gnss.ori_z = 0
        cam = msg.sensor.ego_rgb_cams[0]
        if self.invalid_camera:
            cam.intrinsic_matrix, cam.fov = [0.0] * 9, 0
        return msg, [metacar.CameraFrame(id=cam.id, frame=self.image)]

    def ticks(self):
        for i in range(9):
            yield self.frame(i * 0.2)

    def simulate(self, frames):
        self.api.main_loop.return_value = frames
        with (
            patch("control.board.board_present", return_value=True),
            patch("control.board.save_image", return_value="board.png"),
            patch("controller.save_image", return_value="stop.png"),
            patch("control.avoidance.detect_obstacles", return_value=[]),
            patch("controller._search", side_effect=ValueError("无可行路线")) as search,
        ):
            folders = navigate(self.api, self.output, DriveLimits(30, 5), self, executor=Inline())
        self.search, self.folders = search, folders
        self.assertTrue(all(cmd.throttle == 0 for cmd in self.commands))
        return [json.loads((f / "result.json").read_text(encoding="utf8")) for f in folders]

    def test_unresolved_destination_sends_all_fields_once_and_cannot_launch(self):
        result, = self.simulate(self.ticks())
        self.assertEqual(len(self.commands), 9)
        self.assertEqual(len(self.sent), 1)
        t, fields = self.sent[0]
        self.assertEqual(fields.ocr_text, UNKNOWN)
        self.assertEqual(fields.time_phrase, "最迟在100秒内")
        self.assertEqual(fields.location_phrase, "云栖雅庭2号楼二单元门口")
        self.assertEqual(fields.action_phrase, "抵达并停车，途中最高车速须小于等于30km/h")
        self.assertEqual(result["text_sent_at_s"], t)
        self.assertIn("楼栋", result["navigation_error"])
        self.assertIsNone(result["platform_score"])
        self.search.assert_not_called()

    def test_changed_text_must_pass_map_and_vote_again(self):
        def frames():
            for i in range(12):
                if i == 3:
                    self.board = UNKNOWN.replace("2号楼", "9号楼")
                if i == 6:
                    self.board = KNOWN
                yield self.frame(i * 0.2)

        result, = self.simulate(frames())
        self.assertEqual([item.ocr_text for _, item in self.sent], [UNKNOWN, KNOWN])
        self.assertEqual(result["text_send_count"], 2)
        self.assertEqual(result["reason"], "无可行路线")
        self.search.assert_called_once()
        snapshot = self.search.call_args.args[4]
        self.assertGreater(snapshot.scene_status.used_time, self.sent[-1][0])

    def test_layout_exception_on_confirmation_frame_still_sends(self):
        self.board = "100秒内找到空的停车位停车，限速30km/h"
        with patch("controller.parking_layout", side_effect=ValueError("布局异常")):
            result, = self.simulate(self.ticks())
        self.assertEqual(result["reason"], "布局异常")
        self.assertEqual([item.ocr_text for _, item in self.sent], [self.board])

    def test_text_does_not_require_ground_projection_or_buildings(self):
        self.invalid_camera = True
        self.static.vla_extension.buildings = []
        result, = self.simulate(self.ticks())
        self.assertTrue(result["text_sent"])
        self.assertEqual(result["phase"], "保护停车")
        self.search.assert_not_called()

    def test_missing_vla_extension_does_not_send(self):
        self.static.vla_extension = None
        result, = self.simulate(self.ticks())
        self.assertFalse(result["text_sent"])
        self.assertEqual(self.sent, [])

    def test_missing_or_single_reading_cannot_submit(self):
        def frames():
            for i in range(8):
                self.board = KNOWN if i == 3 else None
                yield self.frame(i * 0.2)

        result, = self.simulate(frames())
        self.assertFalse(result["text_sent"])
        self.search.assert_not_called()

    def test_reset_discards_old_future_and_uses_new_instruction(self):
        def frames():
            yield self.frame(0)
            yield self.frame(0.2)
            yield self.frame(0.4)  # 第二票的后台结果尚未收取
            self.board = KNOWN
            yield from self.ticks()

        first, second = self.simulate(frames())
        self.assertEqual(first["end_reason"], "同场景计时回退")
        self.assertFalse(first["text_sent"])
        self.assertEqual([item.ocr_text for _, item in self.sent], [KNOWN])
        self.assertEqual(second["text_send_count"], 1)
        self.assertEqual(len(self.commands), 12)

    def test_rolling_restart_brakes_and_sends_before_reanchoring(self):
        self.board = KNOWN

        def frames():
            for i in range(22):
                t = i * 0.2
                v = max(0.0, 8.333 - t * 2.8)
                yield self.frame(t, speed=v, x=80 + (8.333**2 - v**2) / 5.6)

        result, = self.simulate(frames())
        self.assertTrue(result["moving_start"])
        self.assertEqual(len(self.sent), 1)
        self.assertLess(self.sent[0][0], 1)
        self.assertTrue(all(0 < cmd.brake < 0.10 for cmd in self.commands[:14]))
        self.search.assert_called_once()
        start = self.search.call_args.args[2]
        self.assertAlmostEqual(start["pose_gnss"]["pos_x"], 80 + 8.333**2 / 5.6)
        self.assertTrue((self.folders[0] / "settled.json").exists())
        self.assertEqual(result["reason"], "无可行路线")

    def test_rolling_brake_distinguishes_clear_moderate_and_urgent_gaps(self):
        msg, _ = self.frame(0, speed=8)
        world, limits = Surroundings(), DriveLimits(30, 5)
        normal, urgent = world.opening_brake(msg, [], limits)
        self.assertFalse(urgent)
        obstacle = message(0).obstacles[-1]
        obstacle.type = metacar.ObstacleType.ROAD_OBSTACLE
        obstacle.pos_y = msg.pose_gnss.pos_y
        obstacle.length = obstacle.width = 0.5
        obstacle.pos_x = 96.5
        msg.obstacles = [obstacle]
        stronger, urgent = world.opening_brake(msg, [], limits)
        self.assertGreater(stronger, normal)
        self.assertFalse(urgent)
        obstacle.pos_x = 88
        self.assertTrue(world.opening_brake(msg, [], limits)[1])
