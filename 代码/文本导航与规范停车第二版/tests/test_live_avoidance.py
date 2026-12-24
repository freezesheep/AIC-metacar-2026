"""从模拟的楼前直道开始，检查感知、重规划、控制和日志之间的连接。"""

import csv
import json
import math
import unittest
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from xml.etree import ElementTree

import cv2
import metacar
import numpy as np
from shapely import Point

import config
from control.avoidance import Surroundings
from control.safety import MotionMonitor, obstacles
from control.speed import DriveLimits, Longitudinal
from control.steering import Tracker
from controller import Navigator
from navigation.mission import Course
from navigation.obstacle_map import Track
from navigation.planner import Path as Route
from navigation.planner import sample_segments
from perception.instruction import parse_instruction
from perception.yolo import VehicleBox
from platform_api import observation
from replay import read_json
from run_log import RunLog
from tests.drive_model import Inline
from tests.example import message
from tests.test_obstacle_map import hit
from tests.test_obstacle_vision import _blank, _camera
from tests.test_planning import synthetic


class LiveAvoidanceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.msg = message(6.0, speed=4.0, gear=metacar.GearMode.DRIVE, x=22.0)
        self.msg.obstacles = []
        self.msg.pose_gnss.pos_y = 61.5
        self.msg.pose_gnss.ori_z = 0
        self.msg.main_vehicle.brake = 0
        cam = self.msg.sensor.ego_rgb_cams[0]
        self.frames = [
            metacar.CameraFrame(id=cam.id, frame=np.full((540, 960, 3), (120, 145, 160), np.uint8))
        ]
        site = synthetic()
        ext = {"buildings": [b.info for b in site.blocks], "regions": []}
        limits = DriveLimits(30, 5)
        record = RunLog(Path(temp.name), ext, limits, scene="测试")
        self.folder = record.folder
        self.nav = nav = Navigator(ext, limits, None, Inline(), record)
        self.addCleanup(nav.close)
        nav.start = observation(self.msg)
        nav.task = parse_instruction("在100秒内抵达H栋二单元门口", ext["buildings"])
        nav.course = Course(site, 98, 61.5)
        rows = sample_segments((22, 61.5, 0.0), [(76.0, 0.0)])
        nav.tracker = Tracker(Route(rows, 1.8, 0))
        nav.goal_s = nav.tracker.end
        nav.submitted = nav.driving = True
        nav.phase = "行驶"
        nav.searches = nav.active_plan = 1
        nav.motor.release = nav.motor.launch = nav.motor.motion = 1.0
        self.api = Mock()
        images = patch("controller.save_image", return_value="frame.png")
        self.saved = images.start()
        self.addCleanup(images.stop)

    def tick(self, t, x, detections=(), speed=4.0, *, redraw=True):
        self.msg.scene_status.used_time = t
        self.msg.pose_gnss.pos_x = x
        self.msg.main_vehicle.speed = speed
        if redraw:
            # 模拟平台在原缓冲区交付新画面。关闭 redraw 可单独推进控制时间。
            self.frames[0].frame[0, 0, 0] = round(t * 100) % 256
        with patch("control.avoidance.detect_obstacles", return_value=list(detections)):
            self.nav.respond(self.api, self.msg, self.frames)
        return self.api.set_vehicle_control.call_args.args[0]

    def test_stationary_launch_gap_waits_then_restarts_brake_release(self):
        # 复现 20261222_124300_965247 起步时的间隔，D 挡已经回显但还在松刹。
        self.nav.motor = Longitudinal(self.nav.limits)
        self.tick(1.25068033, 22, speed=-0.007)
        self.tick(1.317349, 22, speed=0.006)
        for t in (2.1600697, 2.22791123, 2.29457855):
            command = self.tick(t, 22, speed=0.016)
            self.assertEqual(self.nav.display_phase, "起步等帧")
            self.assertEqual(command.throttle, 0)
            self.assertGreater(command.brake, 0)
        release = self.tick(2.36124539, 22, speed=0)
        self.assertEqual(self.nav.display_phase, "行驶")
        self.assertEqual((release.throttle, release.brake), (0, 0))
        self.assertEqual(self.tick(2.46, 22, speed=0).throttle, 0)
        self.assertGreater(self.tick(2.54, 22, speed=0).throttle, 0)
        self.assertEqual(self.nav.active_plan, 1)
        self.assertEqual(self.nav.replans, 0)

    def test_normal_frames_still_wait_for_post_gap_vehicle_result(self):
        self.nav.motor = Longitudinal(self.nav.limits)
        self.nav.world = Surroundings(self.nav.ext["buildings"], detector=Mock(return_value=[]),
                                      vehicle_pool=Inline())
        self.tick(1.25, 22, speed=0)
        self.tick(1.32, 22, speed=0, redraw=False)
        stream = self.nav.world.vehicles
        self.assertTrue(stream.ready)
        delayed = Future()
        stream.pool = Mock()
        stream.pool.submit.return_value = delayed
        for t in (2.16, 2.23, 2.30, 2.37):
            cmd = self.tick(t, 22, speed=0, redraw=False)
            self.assertEqual(self.nav.display_phase, "起步等帧")
            self.assertGreater(cmd.brake, 0)
            self.assertEqual(cmd.throttle, 0)
        stream.pool.submit.assert_called_once()
        delayed.set_result(([], [], 0, 0, 70.))  # 框、落地点、过滤数、车头过滤数、耗时
        cmd = self.tick(2.44, 22, speed=0, redraw=False)
        self.assertEqual(self.nav.display_phase, "行驶")
        self.assertEqual((cmd.throttle, cmd.brake), (0, 0))

    def test_launch_wait_restarts_count_and_never_skips_obstacle_check(self):
        self.nav.motor = Longitudinal(self.nav.limits)
        self.tick(0.0, 22, speed=0)
        for t in (0.8, 0.9, 1.0, 1.0, 1.1, 1.9, 2.0, 2.1):
            self.assertGreater(self.tick(t, 22, speed=0).brake, 0)
        command = self.tick(2.2, 22, [hit(3.41, -0.96)], speed=0)
        self.assertEqual(self.nav.phase, "避障制动")
        self.assertEqual(self.nav.display_phase, "停车复核")
        self.assertTrue(math.isfinite(self.nav.conflict.pending))
        self.assertGreater(command.brake, 0)
        self.assertEqual(command.throttle, 0)

    def test_motion_while_waiting_prevents_automatic_restart(self):
        self.nav.motor = Longitudinal(self.nav.limits)
        self.tick(0.0, 22, speed=0)
        self.tick(0.9, 22, speed=0)
        command = self.tick(1.0, 22.06, speed=0.04)
        self.assertEqual(self.nav.display_phase, "保护停车")
        self.assertGreater(command.brake, 0)

    def test_driving_gap_still_latches_braking(self):
        self.tick(6., 22)
        command = self.tick(6.85, 25.4)
        self.assertEqual(self.nav.display_phase, "保护停车")
        self.assertIn("帧间隔", self.nav.reason)
        self.assertGreater(command.brake, 0)
        self.assertEqual(self.tick(6.92, 25.6).throttle, 0)

    def test_sdk_vehicles_and_roadblocks_enter_driving_map_but_not_ego(self):
        site = self.nav.course.site
        item = message(0).obstacles[-1]
        self.msg.obstacles = [item]
        kinds = {metacar.ObstacleType.ROAD_OBSTACLE, metacar.ObstacleType.CAR,
                 metacar.ObstacleType.PEDESTRIAN, metacar.ObstacleType.MOTORCYCLE, metacar.ObstacleType.RIDER,
                 metacar.ObstacleType.TRUCK, metacar.ObstacleType.BUS, metacar.ObstacleType.SPECIAL_VEHICLE}
        for kind in metacar.ObstacleType:
            with self.subTest(kind=kind):
                item.type = kind
                shapes = obstacles(site, self.msg, include_slots=False)
                self.assertEqual(len(shapes), int(kind in kinds))
        item.id, item.type = self.msg.main_vehicle.id, metacar.ObstacleType.CAR
        self.assertEqual(obstacles(site, self.msg, include_slots=False), [])

    def test_visual_crossing_brakes_then_checks_release_without_detouring(self):
        # 已经跨过多帧确认门槛的视觉轨迹，不由 SDK 重复上报。
        actor = Track(101, "motorcycle", 31., 55., .45, .16, 6, True, 6., 0., 3., .08, 0., 0.)
        with patch.object(self.nav.world.fusion, "update", return_value=[actor]):
            cmd = self.tick(6., 22.)
        self.assertTrue(self.nav.conflict.yielding)
        self.assertEqual(self.nav.conflict.motion.track_ids, {actor.id})
        self.assertGreater(cmd.brake, 0)
        self.assertEqual(cmd.throttle, 0)
        self.assertEqual(self.nav.replans, 0)
        self.assertEqual(self.nav.display_phase, "动态让行")
        self.tick(6.1, 22.39, speed=3.8)
        self.assertEqual(self.nav.phase, "避障制动")  # 单帧丢失不立即加速
        for i in range(2, 5):
            self.tick(6 + .1 * i, 22 + .36 * i, speed=4. - .2 * i)
        self.assertEqual(self.nav.phase, "行驶")
        self.assertEqual(self.nav.active_plan, 1)

    def test_stale_motion_does_not_hide_an_obstacle(self):
        old = Track(102, "pedestrian", 28., 61.5, .35, .15, 6, True, 4., 0., 3., .08, 0., 2.)
        with patch.object(self.nav.world.fusion, "update", return_value=[old]):
            cmd = self.tick(6., 22.)
        self.assertTrue(self.nav.conflict.blocked)
        self.assertFalse(self.nav.conflict.motion.track_ids)
        self.assertGreater(cmd.brake, 0.)

    def test_parked_car_edges_trigger_gap_and_replan(self):
        self.tick(6, 22, [hit(14, kind="parked_car")])
        self.assertLess(self.nav.conflict.pending, 14)
        self.assertEqual(self.nav.replans, 0)
        self.tick(6.1, 22.4, [hit(13.6, kind="parked_car")])
        self.assertLess(self.nav.conflict.confirmed, 14)
        self.assertEqual(self.nav.replans, 1)
        self.assertEqual(self.nav.job_kind, "detour")

    def test_async_yolo_vehicle_triggers_replan_after_two_different_frames(self):
        # 在 960×540 相机中，框底边约对应 15 m 外的横停车。第三个时刻才收到第二次推理。
        detector = Mock(return_value=[VehicleBox(427, 270, 106, 52, 0.85)])
        self.nav.world = Surroundings(self.nav.ext["buildings"], detector=detector, vehicle_pool=Inline())
        self.tick(6.0, 22)
        self.tick(6.1, 22.4)
        self.assertTrue(math.isfinite(self.nav.conflict.pending))
        self.assertEqual(self.nav.replans, 0)
        self.tick(6.2, 22.8)
        self.assertTrue(math.isfinite(self.nav.conflict.confirmed))
        self.assertEqual(self.nav.replans, 1)
        self.assertEqual(self.nav.job_kind, "detour")
        rows = (self.folder / "obstacles.jsonl").read_text(encoding="utf8").splitlines()
        record, = json.loads(rows[-1])["yolo"]
        self.assertAlmostEqual(record["capture_s"], 6.1)
        self.assertEqual(record["accepted"][0]["kind"], "parked_car")

    def _check_road_user_detour(self, box):
        detector = Mock(return_value=[box])
        self.nav.world = Surroundings(self.nav.ext["buildings"], detector=detector, vehicle_pool=Inline())
        self.tick(6., 22.)
        self.tick(6.1, 22.4)
        self.assertTrue(math.isfinite(self.nav.conflict.pending))
        self.assertFalse(self.nav.replans)
        self.tick(6.2, 22.8)
        self.assertTrue(math.isfinite(self.nav.conflict.confirmed))
        self.assertEqual(self.nav.replans, 1)
        self.assertEqual(self.nav.job_kind, "detour")

    def test_motorcyclist_enters_planning_after_two_frames(self):
        self._check_road_user_detour(VehicleBox(461, 270, 38, 52, .83, "motorcycle", rider=True))

    def test_pedestrian_conflict_is_not_ignored(self):
        self._check_road_user_detour(VehicleBox(470, 270, 20, 52, .83, "pedestrian"))

    def test_door_hood_vote_does_not_trigger_braking_or_mask_an_actual_cone(self):
        # 复现 50.45 秒的前视框和制动回显，路线用另一栋楼前的最后 5 m。
        cam = self.msg.sensor.ego_rgb_cams[0]
        self.msg.sensor.ego_rgb_cams[0] = type(cam).model_validate(dict(_camera(), id=cam.id), by_name=True)
        self.frames = [metacar.CameraFrame(id=cam.id, frame=_blank())]
        detector = Mock(return_value=[VehicleBox(192, 427, 261, 51, .383)])
        nav = self.nav
        nav.world = Surroundings(nav.ext["buildings"], detector=detector, vehicle_pool=Inline())
        nav.tracker.s = nav.goal_s - 5.02
        nav.tracker.index = int(np.argmin(abs(nav.tracker.points[:, 3] - nav.tracker.s)))
        self.msg.main_vehicle.brake = .021
        self.tick(50.4497, 92.98, speed=1.93)
        self.msg.main_vehicle.brake = .022
        cmd = self.tick(50.5164, 93.11, speed=1.855)
        self.assertEqual(nav.phase, "行驶", nav.reason)
        self.assertEqual(nav.world.vehicles.hood_rejected, 1)
        self.assertTrue(math.isinf(nav.conflict.gap))
        self.assertEqual(nav.replans, 0)
        self.assertEqual(cmd.throttle, 0.)
        self.assertTrue(0. < cmd.brake < .04)
        self.tick(50.5831, 93.23, speed=1.77)
        urgent = self.tick(50.6497, 93.34, [hit(3.1)], speed=1.68)
        self.assertEqual(nav.phase, "避障制动", nav.reason)
        self.assertTrue(nav.conflict.emergency)
        self.assertGreater(urgent.brake, cmd.brake)

    def test_right_camera_uses_separate_world_pose_and_never_votes_twice(self):
        view = self.nav.world.sides[1]
        cam = self.msg.sensor.ego_rgb_cams[1]
        image = self.frames[0].frame
        with patch("control.avoidance.detect_obstacles", return_value=[hit(6, 1, kind="parked_car")]):
            view.update(1.0, (22, 10, 0), cam, image)
            view.update(1.3, (23, 10, 0), cam, image)
            item, = view.tracks
            self.assertAlmostEqual(item.x, 21)
            self.assertAlmostEqual(item.y, 4)
            self.assertFalse(item.confirmed)
            self.assertEqual(view.stamp, 1.0)
            image[0, 0] = 0
            view.update(1.6, (22, 10, 0), cam, image)
            self.assertTrue(view.tracks[0].confirmed)

    def test_old_generic_detection_cannot_brake_or_trigger_planning(self):
        for i in range(3):
            self.tick(6 + 0.07 * i, 22 + 0.1 * i, [hit(3.41, -0.96, kind="object")], 1.4)
            self.assertEqual(self.nav.phase, "行驶", self.nav.reason)
            self.assertEqual(self.nav.world.tracks, [])
            self.assertTrue(math.isinf(self.nav.conflict.gap))
        self.assertEqual(self.nav.searches, 1)

    def test_first_close_cone_still_brakes(self):
        command = self.tick(6, 22, [hit(3.41, -0.96)], 1.4)
        self.assertEqual(self.nav.phase, "避障制动", self.nav.reason)
        self.assertFalse(self.nav.world.tracks[0].confirmed)
        self.assertEqual(command.throttle, 0)
        self.assertGreater(command.brake, 0)

    @staticmethod
    def wall_box():
        return replace(hit(3.003, -2.435, .122, kind="parked_car", confidence=.574),
                       radius=.36, half_edge=(0., .668), wall_suspect=True)

    def test_side_facade_soft_brake_never_masks_real_cone(self):
        suspect = self.wall_box()
        soft = self.tick(6., 22., [suspect], 4.159)
        self.assertTrue(self.nav.conflict.tentative)
        self.assertEqual(soft.throttle, 0)
        self.assertTrue(0 < soft.brake < .10)
        hard = self.tick(6.1, 22.41, [hit(3.4, .1)], 4.1)
        self.assertFalse(self.nav.conflict.tentative)
        self.assertTrue(self.nav.conflict.emergency)
        self.assertEqual(self.nav.phase, "避障制动")
        self.assertGreater(hard.brake, soft.brake)

    def test_wall_flag_cannot_soften_a_direct_body_conflict(self):
        cmd = self.tick(6., 22., [replace(self.wall_box(), right=-.6)], 4.)
        self.assertFalse(self.nav.conflict.tentative)
        self.assertGreater(cmd.brake, .2)

    def test_pending_close_vehicle_waits_past_old_timeout_then_restarts(self):
        nav = self.nav
        self.tick(6., 22., [self.wall_box()], 0.)
        candidate, = nav.world.tracks
        for i in range(1, 21):
            hold = self.tick(6. + i / 5, 22., [], 0.)
            self.assertEqual(hold.throttle, 0.)
            self.assertGreater(hold.brake, 0.)
        self.assertEqual(nav.display_phase, "停车复核", nav.reason)
        # 复核删除操作本身另由真实楼角坐标和左右相机投影用例验证。
        self.assertTrue(nav.world.map.clear_candidate(candidate))
        self.assertGreater(self.tick(10.1, 22., [], 0.).brake, 0.)
        self.assertEqual(nav.phase, "行驶", nav.reason)
        self.assertEqual(self.tick(10.2, 22., [], 0.).throttle, 0.)
        self.assertGreater(self.tick(10.4, 22., [], 0.).throttle, 0.)
        self.assertEqual(nav.active_plan, 1)
        self.assertEqual(nav.replans, 0)

    def test_confirmed_vehicle_at_stop_enters_planner(self):
        for t, x, v in ((6., 22., 4.), (6.25, 22.8, 2.6), (6.5, 23.3, 1.6),
                        (6.75, 23.6, .7), (7., 23.7, 0.), (7.25, 23.7, 0.), (7.5, 23.7, 0.)):
            self.tick(t, x, [hit(30.3 - x, .8, kind="parked_car")], v)
        self.assertTrue(self.nav.conflict.blocked)
        self.assertEqual(self.nav.phase, "规划", self.nav.reason)
        self.assertEqual(self.nav.job_kind, "path")
        self.assertEqual(self.nav.replans, 1)

    def test_brake_for_first_hit_and_plan_on_second_while_still_moving(self):
        # 复现楼前右偏约 0.9 m 的锥桶。首帧已处在常规制动距离，仍能边减速边规划。
        first = self.tick(6., 22., [hit(11.27, .86, .55)], 4.17)
        self.assertTrue(self.nav.conflict.stopping)
        self.assertFalse(self.nav.conflict.emergency)
        self.assertEqual(self.nav.replans, 0)
        self.assertEqual(first.throttle, 0)
        self.assertGreater(first.brake, .04)
        second = self.tick(6.23, 22.94, [hit(10.33, .88, .45)], 3.97)
        self.assertEqual(self.nav.job_kind, "detour")
        self.assertGreater(second.brake, 0)
        self.assertEqual(second.throttle, 0)
        self.tick(6.30, 23.21, [hit(10.06, .89, .40)], 3.85)
        self.assertEqual(self.nav.active_plan, 2, self.nav.reason)
        self.assertEqual(self.nav.phase, "行驶")
        self.assertFalse(self.nav.conflict.blocked)

    def test_adjacent_vehicle_does_not_toggle_cruise_at_old_radius(self):
        nav = self.nav
        pose = (22., 61.5, 0.)

        def cap(distance):
            nav.world.confirmed = (Point(22., 61.5 - distance).buffer(.4),)
            risk = nav.world.assess(nav.course, nav.tracker, pose, self.msg, nav.limits)
            self.assertFalse(risk.blocked)
            return risk.speed_cap

        edge = nav.course.site.radius + 4 + .4
        self.assertEqual(cap(edge - .1), cap(edge + .1))
        self.assertLess(cap(2.4), cap(3.5))
        self.assertLess(cap(3.5), cap(5.7))

    def test_reused_pixels_do_not_move_confirm_or_clear_cone(self):
        world = self.nav.world
        first = hit(12, right=4)
        self.tick(6.0, 22, [first])
        for i in (1, 2):
            self.tick(6 + i / 10, 22 + 0.4 * i, [first], redraw=False)
            self.assertEqual(world.stamp, 6.0)
            self.assertEqual(world.tracks[0].hits, 1)
            self.assertFalse(world.tracks[0].confirmed)
            self.assertAlmostEqual(world.tracks[0].x, 34)
        self.tick(6.3, 23.2, [hit(10.8, right=4)])
        self.assertTrue(world.tracks[0].confirmed)
        self.tick(6.4, 23.6)
        for i in range(1, 11):
            self.tick(6.4 + i / 10, 23.6 + 0.4 * i, redraw=False)
        self.assertEqual(world.stamp, 6.4)
        self.assertEqual(world.tracks[0].hits, 2)

    def test_slow_then_switch_to_verified_detour_while_moving(self):
        self.tick(6.0, 22.0)
        command = self.tick(6.1, 22.4, [hit(17.6, sigma=0.6)])
        self.assertEqual(command.throttle, 0)
        self.assertGreater(command.brake, 0)
        self.assertEqual(self.nav.searches, 1)
        self.tick(6.2, 22.8, [hit(17.2, sigma=0.5)])
        self.assertEqual(self.nav.job_kind, "detour")
        self.assertEqual(self.nav.active_plan, 1)
        self.tick(6.3, 23.2, [hit(16.8, sigma=0.4)])
        self.assertEqual(self.nav.phase, "行驶", self.nav.reason)
        self.assertEqual(self.nav.active_plan, 2)
        self.assertGreater(self.nav.tracker.s, 0.25)
        self.assertLess(self.nav.tracker.points[:, 1].min(), 59.5)
        self.assertFalse(self.nav.conflict.blocked)
        self.assertTrue(all(not call.kwargs for call in self.api.set_vehicle_control.call_args_list))
        rows = (self.folder / "obstacles.jsonl").read_text(encoding="utf8").splitlines()
        track = json.loads(rows[-1])["tracks"][0]
        self.assertAlmostEqual(track["x"], 40)
        self.assertAlmostEqual(track["y"], 61.5)
        self.assertEqual(track["hits"], 3)
        self.assertTrue(track["confirmed"])
        ElementTree.parse(self.folder / "obstacle_map.svg")
        self.assertTrue((self.folder / "map_02.svg").is_file())

    def test_cancel_detour_if_vehicle_has_cleared_the_original_route(self):
        self.tick(6, 22, [hit(18, kind="parked_car")])
        self.tick(6.1, 22.4, [hit(17.6, kind="parked_car")])
        self.assertEqual(self.nav.job_kind, "detour")
        # 模拟下一次位置修正已将车辆移出原路线，规划线程此时返回。
        self.nav.world.map.reset()
        self.tick(6.2, 22.8, [hit(17.2, right=5, kind="parked_car")])
        self.assertEqual(self.nav.phase, "行驶")
        self.assertEqual(self.nav.active_plan, 1)
        self.assertTrue(math.isinf(self.nav.conflict.gap))

    def test_confirmed_cone_disappears_while_braking_after_failed_detour(self):
        nav = self.nav
        original = nav.tracker
        self.tick(6., 22., [hit(18.)])
        with patch("controller._search", side_effect=ValueError("门前净空不足")):
            self.tick(6.1, 22.4, [hit(17.6)])
            self.tick(6.2, 22.8, [hit(17.2)])
        self.assertTrue(nav.conflict.blocked)
        self.assertEqual(nav.phase, "避障制动")
        self.tick(6.3, 23.2, [hit(16.8)], 3.9)
        self.assertEqual(nav.phase, "避障制动")
        nav.world.map.reset()  # 模拟持续有效空检已撤回目标
        self.tick(6.4, 23.58, [], 3.7)
        self.assertEqual(nav.phase, "行驶", nav.reason)
        self.assertIs(nav.tracker, original)
        self.assertEqual(nav.active_plan, 1)
        self.assertGreater(nav.tracker.s, 1.5)
        self.assertIsNone(nav.job)

    def test_restore_when_detour_begins_but_routes_are_still_aligned(self):
        original = self.nav.tracker
        for i in range(3):
            self.tick(6 + i / 10, 22 + .4 * i, [hit(18 - .4 * i)])
        self.assertEqual(self.nav.active_plan, 2)
        self.nav.world.map.reset()
        self.tick(6.3, 23.2)
        self.assertIs(self.nav.tracker, original)
        self.assertEqual(self.nav.active_plan, 1)
        self.assertIsNone(self.nav.prior_route)

    def test_recorded_door_bend_stays_on_original_after_confirmed_block_clears(self):
        folder = config.RUNS / "20261222_142314_007141"
        if not all((folder / name).is_file() for name in
                   ("static.json", "opening.json", "result.json", "path_01.csv", "telemetry.csv", "stop_0.png")):
            self.skipTest("缺少门前弯道停车记录")
        nav = self.nav
        ext = read_json(folder / "static.json")
        nav.task = parse_instruction(read_json(folder / "result.json")["task"]["ocr_text"], ext["buildings"])
        opening = read_json(folder / "opening.json")
        nav.course = Course.build(ext, opening, nav.task)
        cams = self.msg.sensor.ego_rgb_cams
        cams[0] = type(cams[0]).model_validate(opening["sensor"]["ego_rgb_cams"][0], by_name=True)
        image = cv2.imdecode(np.fromfile(folder / "stop_0.png", np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            self.fail("无法解码门前停车实采图 stop_0.png")
        self.frames = [metacar.CameraFrame(id=cams[0].id, frame=np.asarray(image))]
        rows = np.loadtxt(folder / "path_01.csv", delimiter=",", skiprows=1)
        tracker = nav.tracker = Tracker(Route(rows, 1., 0))
        nav.goal_s = tracker.end
        with (folder / "telemetry.csv").open(encoding="utf-8-sig") as src:
            at_rest = next(row for row in csv.DictReader(src) if float(row["t_s"]) >= 50.11)
        tracker.s = float(at_rest["path_s_m"])
        tracker.index = int(np.argmin(abs(rows[:, 3] - tracker.s)))
        self.msg.pose_gnss.pos_y = float(at_rest["y_m"])
        self.msg.pose_gnss.ori_z = float(at_rest["yaw_deg"])
        x = float(at_rest["x_m"])
        nav._brake_for_plan(48.19, "运动中未找到安全路线")
        for t in (50.11, 50.31, 50.61):
            self.tick(t, x, speed=0.)
        self.assertEqual(nav.phase, "行驶", nav.reason)
        self.assertIs(nav.tracker, tracker)
        self.assertAlmostEqual(nav.remaining, 8.42, delta=.1)
        self.assertEqual(nav.searches, 1)
        self.assertGreater(abs(math.degrees(tracker.angle)), 10)

    def test_new_near_object_invalidates_queued_route(self):
        self.tick(6, 22, [hit(18)])
        self.tick(6.1, 22.4, [hit(17.6)])
        command = self.tick(6.2, 22.8, [hit(17.2), hit(4.5)])
        self.assertEqual(self.nav.active_plan, 1)
        self.assertEqual(self.nav.phase, "避障制动")
        self.assertGreater(command.brake, 0)
        self.assertEqual(command.throttle, 0)

    def test_roadside_object_and_one_frame_false_positive(self):
        for i in range(10):
            readings = [hit(16 - i * 0.4, right=5)]
            if i == 1:
                readings.append(hit(15))
            self.tick(6 + i / 10, 22 + i * 0.4, readings)
        self.assertEqual(self.nav.active_plan, 1)
        self.assertEqual(self.nav.replans, 0)
        self.assertTrue(math.isinf(self.nav.conflict.gap))

    def test_impact_latches_even_when_a_new_route_is_ready(self):
        self.tick(6.0, 22, [hit(18)], 4.07)
        self.tick(6.1, 22.4, [hit(17.6)], 4.07)
        for t, speed in ((6.16667, 0.335), (6.24, 0.0), (6.30, 0.0)):
            command = self.tick(t, 22.59, speed=speed)
            self.assertEqual(command.throttle, 0)
            self.assertGreater(command.brake, 0)
            self.assertEqual(self.nav.phase, "保护停车")
        self.assertLess(self.nav.impact["accel_mps2"], -55)
        self.assertEqual(self.nav.active_plan, 1)
        self.assertTrue(any(c.args[1].startswith("before_") for c in self.saved.call_args_list))

    def test_recorded_drop_and_normal_braking(self):
        monitor = MotionMonitor()
        monitor.read(self.msg)
        self.msg.scene_status.used_time += 0.1
        self.msg.main_vehicle.speed -= 1.0
        monitor.read(self.msg)
        self.assertFalse(monitor.impact(self.msg.main_vehicle, 0.23))
        path = config.RUNS / "20261218_120209_080042" / "telemetry.csv"
        if not path.is_file():
            self.skipTest("缺少历史场景四原始遥测")
        monitor = MotionMonitor()
        first = None
        brake = 0.0
        with path.open(encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                t = float(row["t_s"])
                if t < 42:
                    continue
                self.msg.scene_status.used_time = t
                self.msg.main_vehicle.speed = float(row["speed_mps"])
                self.msg.pose_gnss.pos_x = float(row["x_m"])
                self.msg.pose_gnss.pos_y = float(row["y_m"])
                monitor.read(self.msg)
                if monitor.impact(self.msg.main_vehicle, brake):
                    first = t
                    break
                brake = float(row["brake"])
        self.assertEqual(first, 45.348484)

    def _blocked_at_rest(self):
        nav = self.nav
        nav.phase, nav.driving, nav.remaining = "规划", False, 76.0
        nav.nearby_attempts = config.REPLAN_MAX_TRIES
        nav.replan_origin = (22, 61.5)
        item = message(0).obstacles[-1]
        item.type = metacar.ObstacleType.ROAD_OBSTACLE
        item.pos_x, item.pos_y = 28.5, 61.5
        item.length = item.width = 0.6
        self.msg.obstacles = [item]
        for i in range(11):
            self.msg.pose_gnss.pos_x = 20 + 0.2 * i
            self.msg.scene_status.used_time = 5 + 0.1 * i
            self.msg.main_vehicle.speed = 2.0 if i < 10 else 0.0
            nav.retreat_guard.record(self.msg)
        cam = self.msg.sensor.ego_rgb_cams[1]
        cam.orientation.ori_z = 180
        cam.position.x, cam.position.z = -2.17, 1.91
        cam.image_width, cam.image_height = 640, 480
        cam.intrinsic_matrix = [123.168, 0, 320, 0, 123.168, 240, 0, 0, 1]
        rear = np.full((480, 640, 3), (130, 150, 163), np.uint8)
        rear[:240] = (203, 186, 160)
        self.frames.append(metacar.CameraFrame(id=cam.id, frame=rear))
        self.tick(6, 22, speed=0)
        self.assertEqual(nav.phase, "短退试算")

    def test_recoverable_block_never_unlatches_stop_or_retries_unchanged_geometry(self):
        self.nav.review_stop = True
        self._blocked_at_rest()
        with patch("controller._search", side_effect=ValueError("封闭通道")) as search:
            for i in range(1, 35):
                cmd = self.tick(6 + .1 * i, 22., speed=0.)
                self.assertEqual(cmd.gear, metacar.GearMode.DRIVE)
                self.assertEqual(cmd.throttle, 0)
            search.assert_called_once()
        self.assertEqual(self.nav.phase, "等待通行")
        self.msg.obstacles = []
        self.tick(9.5, 22., speed=0.)
        self.assertEqual(self.nav.phase, "等待通行")
        (self.folder / "STOP").touch()
        for t in (9.6, 9.8, 10.0, 10.2):
            self.assertGreater(self.tick(t, 22., speed=0.).brake, 0)
        self.assertEqual(self.nav.phase, "保护停车")
        self.assertEqual(self.nav.reason, "人工停止")

    def test_no_reverse_when_preview_fails(self):
        self._blocked_at_rest()
        with patch("controller._search", side_effect=ValueError("通道仍封闭")) as search:
            self.tick(6.1, 22, speed=0)
            self.tick(6.2, 22, speed=0)
        search.assert_called_once()
        self.assertEqual(self.nav.phase, "保护停车")
        self.assertIn("通道仍封闭", self.nav.reason)
        self.assertTrue(all(
            call.args[0].gear == metacar.GearMode.DRIVE and call.args[0].throttle == 0
            for call in self.api.set_vehicle_control.call_args_list
        ))

    def test_clear_before_preview_returns_ignores_stale_failure(self):
        self.nav.review_stop = True
        self._blocked_at_rest()
        original = self.nav.tracker
        with patch("controller._search", side_effect=ValueError("过期试算结果")):
            self.tick(6.1, 22., speed=0.)
        self.assertEqual(self.nav.job_kind, "preview")
        self.msg.obstacles.clear()
        cmd = self.tick(6.2, 22., speed=0.)
        self.assertEqual(cmd.gear, metacar.GearMode.DRIVE)
        self.assertEqual(self.nav.phase, "行驶", self.nav.reason)
        self.assertIs(self.nav.tracker, original)
        self.assertEqual(self.nav.retreat_count, 0)
        self.assertIsNone(self.nav.job)

    def test_recheck_single_detection_instead_of_acting_on_stale_preview(self):
        self.nav.review_stop = True
        self._blocked_at_rest()
        with patch("controller._search", side_effect=ValueError("过期试算结果")):
            self.tick(6.1, 22., speed=0.)
        self.msg.obstacles.clear()
        cmd = self.tick(6.2, 22., [hit(6.)], speed=0.)
        self.assertEqual(self.nav.phase, "避障制动", self.nav.reason)
        self.assertIsNone(self.nav.job)
        self.assertEqual(cmd.gear, metacar.GearMode.DRIVE)
        self.assertEqual(cmd.throttle, 0.)
        self.assertGreater(cmd.brake, 0.)
        self.nav.world.map.reset()
        for t in (6.3, 6.5, 6.7, 6.8):
            self.tick(t, 22., speed=0.)
        self.assertEqual(self.nav.phase, "行驶", self.nav.reason)
        self.assertEqual(self.nav.active_plan, 1)
        self.assertEqual(self.nav.retreat_count, 0)

    def test_no_return_to_old_route_when_not_aligned(self):
        self.nav.review_stop = True
        self._blocked_at_rest()
        self.msg.obstacles.clear()
        self.msg.pose_gnss.ori_z = 22.
        cmd = self.tick(6.1, 22., speed=0.)
        self.assertNotEqual(self.nav.phase, "行驶")
        self.assertGreater(cmd.brake, 0.)
        self.assertEqual(cmd.throttle, 0.)

    def test_lost_rear_during_retreat_latches_braking(self):
        self._blocked_at_rest()
        with patch("controller._search", return_value=76.0):
            for t in (6.1, 6.2, 6.5):
                cmd = self.tick(t, 22, speed=0)
        self.assertEqual(cmd.gear, metacar.GearMode.REVERSE)
        self.msg.main_vehicle.gear = cmd.gear
        self.frames.pop()
        cmd = self.tick(6.6, 22, speed=0)
        self.assertEqual(self.nav.phase, "保护停车")
        self.assertIn("缺帧", self.nav.reason)
        self.assertEqual(cmd.throttle, 0)
        self.assertGreater(cmd.brake, 0)

    def test_reverse_once_then_replan_from_measured_position(self):
        self._blocked_at_rest()
        reverse, drive = metacar.GearMode.REVERSE, metacar.GearMode.DRIVE
        with patch("controller._search", return_value=76.0) as search:
            self.tick(6.1, 22, speed=0)
            self.assertAlmostEqual(search.call_args.args[4].pose_gnss.pos_x, 20.5)
            self.assertAlmostEqual(self.msg.pose_gnss.pos_x, 22)
            self.assertIsNone(search.call_args.args[6])
            self.assertEqual(self.tick(6.2, 22, speed=0).gear, drive)
            cmd = self.tick(6.5, 22, speed=0)
            self.assertEqual(cmd.gear, reverse)
            self.assertGreater(cmd.brake, 0)
            self.assertEqual(self.tick(6.6, 22, speed=0).throttle, 0)
            self.msg.main_vehicle.gear = reverse
            self.assertEqual(self.tick(6.7, 22, speed=0).throttle, 0)
            self.assertGreater(self.tick(6.9, 22, speed=0).throttle, 0)
            for n in range(1, 35):
                self.frames[-1].frame[0, 0, 0] = n
                cmd = self.tick(6.9 + n * 0.1, 22 - 0.04 * n, speed=-0.4)
                self.assertEqual(cmd.gear, reverse, self.nav.reason)
                self.assertEqual(cmd.throttle * cmd.brake, 0)
            self.assertGreater(cmd.brake, 0)
            self.assertEqual(self.tick(10.4, 20.62, speed=-0.2).gear, reverse)
            self.assertEqual(self.tick(10.5, 20.61, speed=0).gear, reverse)
            self.assertEqual(self.tick(10.8, 20.61, speed=0).gear, drive)
            self.msg.main_vehicle.gear = drive
            for t in (10.9, 11.2, 11.3):
                self.tick(t, 20.61, speed=0)
            self.assertEqual(search.call_count, 2, self.nav.reason)
            self.assertAlmostEqual(search.call_args.args[4].pose_gnss.pos_x, 20.61)
            self.assertIsNone(search.call_args.args[-1])
            self.assertEqual(self.nav.retreat_count, 1)
            self.assertFalse(self.nav._can_preview_retreat(12.0))
            self.assertTrue(all(not c.kwargs for c in self.api.set_vehicle_control.call_args_list))
