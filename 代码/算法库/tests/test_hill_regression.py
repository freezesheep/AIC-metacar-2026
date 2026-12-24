"""坡后动力回归。踏板增益和滞后是仿真假设，不能据此判定平台评分。"""

import itertools
import math
import unittest
from collections import deque
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import main

from aic_algo import ContinuousDispatcher, build_adapter, get_spec
from aic_algo.core.hill_transition import HillTransition
from aic_algo.core.model import Command
from aic_algo.tasks.junction.drive import PedalTracker
from aic_algo.tasks.junction.controller import ObservedVehicle
from aic_algo.tasks.slope_parking.longitudinal import Gear, HillStartSettings, Sample, SlopeDrive
from .test_library import _context, _message, _point, _state


class HillDepartureTimingTest(unittest.TestCase):
    @staticmethod
    def dispatcher(next_name="丁字路口通行", gap=80):
        route = [_point(x, 0., 5. + min(10, x - 20) * .18) for x in range(301)]
        scenes = [SimpleNamespace(name=name, start_point=route[a], end_point=route[b])
                  for name, a, b in (("上下坡驻车", 0, 20), (next_name, 20 + gap, 200),
                                     ("十字路口通行", 201, 300))]
        static = SimpleNamespace(roads=(SimpleNamespace(lanes=()),), route=route, sub_scenes=scenes)
        return ContinuousDispatcher(static, SimpleNamespace(length=4.81, width=2.18),
                                    cruise_speed_kmh=55., hill_start=main.HILL_START)

    def park(self, dispatcher):
        state = replace(_state(19.87), z=4.98)
        msg = _message("上下坡驻车", 0.)
        msg.obstacles = ()
        for i in range(7):
            if i == 3:
                msg.main_vehicle.gear, msg.main_vehicle.brake = "PARKING", 1.
            cmd = dispatcher.update(state, msg, i*.05)
        self.assertEqual(cmd.gear, "P")
        msg.scene_status.sub_scene_name = dispatcher.static_data.sub_scenes[1].name
        msg.main_vehicle.throttle = 0.
        return state, msg

    def test_ready_plan_avoids_all_three_builds_on_switch(self):
        for gap in (80, 0):
            with self.subTest(gap=gap):
                d = self.dispatcher(gap=gap)
                d.prepare_hill_departures()
                self.assertIsNone(d.session)
                planned, = d._hill_departures.values()
                self.assertNotIn(("junction", (20. + gap, 0.), (200., 0.)), d.prepared_curves)
                state, msg = self.park(d)
                with (patch("aic_algo.core.hill_transition.build_connection", side_effect=AssertionError),
                      patch("aic_algo.core.adapters._prepare_task_road_curve", side_effect=AssertionError),
                      patch("aic_algo.core.adapters._approach_road_id", side_effect=AssertionError),
                      patch.object(d, "_exit_speed", side_effect=AssertionError),
                      patch("aic_algo.core.dispatcher.perf_counter", side_effect=[10., 10.014, 10.048])):
                    d.prepare_hill_departures()
                    request = d.update(state, msg, 0.)
                    self.assertEqual((request.gear, request.throttle), ("D", 0.))
                    self.assertTrue(d.session.hill_transition.preplanned)
                    self.assertIs(d.session.adapter.controller.curve_plan, planned.approach)
                    self.assertIs(d.session.hill_transition.plan, planned.connection)
                    msg.main_vehicle.gear, msg.main_vehicle.brake = "DRIVE", .08
                    first = d.update(state, msg, .034)
                    self.assertEqual(first.throttle, main.HILL_START.launch_throttle)

    def test_unexpected_pose_or_heading_rejects_cached_approach(self):
        d = self.dispatcher()
        d.prepare_hill_departures()
        planned, = d._hill_departures.values()
        state, msg = self.park(d)
        self.assertIsNone(planned.locate(replace(state, yaw_rad=.30), (100., 0.)))
        d.update(replace(state, x=19.), msg, 0.)
        self.assertFalse(d.session.hill_transition.preplanned)
        self.assertIsNot(d.session.adapter.controller.curve_plan, planned.approach)
        self.assertIs(d.session.hill_transition.plan, d.session.adapter.controller.curve_plan)

    def test_other_successor_uses_connection_only(self):
        d = self.dispatcher("车辆直行")
        d.prepare_hill_departures()
        planned, = d._hill_departures.values()
        self.assertIsNone(planned.approach)
        state, msg = self.park(d)
        with patch("aic_algo.core.hill_transition.build_connection", side_effect=AssertionError):
            d.update(state, msg, 0.)
        self.assertIs(d.session.hill_transition.plan, planned.connection)

    def test_cached_path_still_uses_live_vehicle_and_gear(self):
        from metacar.models import ObstacleType

        d = self.dispatcher()
        d.prepare_hill_departures()
        state, msg = self.park(d)
        msg.obstacles = (SimpleNamespace(id=2, type=ObstacleType.CAR, pos_y=0., ori_z=0.,
                                         pos_x=state.x + 3.5 + (4.6 + state.length_m)/2,
                                         vel_x=0., vel_y=0., length=4.6, width=1.8),)
        for i in range(4):
            cmd = d.update(state, msg, i/30.)
            self.assertEqual((cmd.gear, cmd.throttle, cmd.brake, cmd.target_speed_mps), ("P", 0., 0., 0.))
            self.assertIsNone(d.session.hill_transition.drive.last)
        self.assertTrue(d.session.hill_transition.preplanned)
        msg.obstacles = ()
        cmd = d.update(state, msg, 4/30.)
        self.assertEqual((cmd.gear, cmd.throttle, cmd.brake), ("D", 0., 0.))
        msg.main_vehicle.gear, msg.main_vehicle.brake = "DRIVE", 0.
        cmd = d.update(state, msg, 5/30.)
        self.assertEqual((cmd.throttle, cmd.brake), (main.HILL_START.launch_throttle, 0.))

    def test_following_lead_can_release_from_park_without_waiting_for_target_loss(self):
        from metacar.models import ObstacleType

        # 12/24 10:19:12，切换后首帧车距 3.36 m，前车以约 10 m/s 驶离。
        d = self.dispatcher()
        d.prepare_hill_departures()
        state, msg = self.park(d)
        lead = SimpleNamespace(id=2, type=ObstacleType.CAR, pos_y=0., ori_z=0.,
                               vel_x=10., vel_y=0., length=4.6, width=1.8)
        msg.obstacles = (lead,)
        for i in range(10):
            lead.pos_x = state.x + (state.length_m + lead.length)/2 + 3.36 + i/3.
            cmd = d.update(state, msg, i/30.)
            if i < 7:
                self.assertEqual((cmd.gear, cmd.throttle, cmd.brake), ("P", 0., 0.))
            else:
                self.assertEqual((cmd.gear, cmd.throttle, cmd.brake), ("D", 0., 0.))
        msg.main_vehicle.gear, msg.main_vehicle.brake = "DRIVE", 0.
        cmd = d.update(state, msg, 10/30.)
        self.assertEqual(cmd.throttle, main.HILL_START.launch_throttle)
        self.assertEqual(d.session.hill_transition.drive.rollback_retries, 0)

    def test_drive_echo_with_late_parking_brake_or_actual_stop(self):
        for emergency in (False, True):
            ctx = _context("车辆直行")
            ctx.extra["hill_start"] = main.HILL_START
            tr = HillTransition(ctx, _state(), math.atan(.181))
            tr.limit = 4.3
            tracker = PedalTracker()
            ego = SimpleNamespace(throttle=0., brake=1.)
            req = Command(brake=0., target_speed_mps=4.3)
            wait = tr.apply(req, _state(), 0., "P", ego, tracker)
            self.assertEqual((wait.gear, wait.throttle, wait.brake), ("D", 0., 0.))
            tracker.emergency_braking = emergency
            first = tr.apply(req, _state(), 1/30, "D", ego, tracker)
            if emergency:
                self.assertEqual(first.throttle, 0.)
                self.assertGreater(first.brake, 0.)
            else:
                self.assertEqual((first.throttle, first.brake), (main.HILL_START.launch_throttle, 0.))
                # 无驱动回显时，不能在后台不断加油。
                ego.brake = 0.
                for i in range(2, 16):
                    cmd = tr.apply(req, _state(), i/30, "D", ego, tracker)
                    self.assertEqual((cmd.throttle, cmd.brake), (first.throttle, 0.))

    def test_brake_or_emergency_delays_drive_without_gear_chatter(self):
        ctx = _context("车辆直行")
        ctx.extra["hill_start"] = main.HILL_START
        tr = HillTransition(ctx, _state(), math.atan(.181))
        tr.limit = 4.3
        tracker = PedalTracker()
        ego = SimpleNamespace(throttle=0., brake=1.)
        req = Command(brake=0., target_speed_mps=4.3)
        for i, (brake, emergency) in enumerate(((.08, False), (0., True), (0., False), (.08, True))):
            tracker.emergency_braking = emergency
            cmd = tr.apply(replace(req, brake=brake), _state(), i/30., "P", ego, tracker)
            self.assertEqual((cmd.gear, cmd.throttle), ("P" if i < 2 else "D", 0.))
            if i < 3:
                self.assertEqual(cmd.brake, 0.)
            else:
                self.assertGreaterEqual(cmd.brake, .08)
        ego.brake = .08
        cmd = tr.apply(replace(req, target_speed_mps=0.), _state(), 4/30., "D", ego, tracker)
        self.assertEqual((cmd.gear, cmd.throttle), ("D", 0.))
        self.assertGreaterEqual(cmd.brake, .08)

    def test_slow_switch_drains_parked_frames_without_delaying_drive(self):
        # 12/20 日志 11547–11565。首帧阻塞 2.096 s，后续 17 帧仅用 220 ms。
        d = self.dispatcher()
        state, msg = self.park(d)
        times = [0., 2.096] + [2.096 + i*.013 for i in range(1, 18)] + [2.332]
        with patch("aic_algo.core.dispatcher.perf_counter", side_effect=times):
            for i in range(18):
                cmd = d.update(state, msg, i/30.)
                self.assertEqual((cmd.gear, cmd.throttle, cmd.brake), ("P", 0., 0.))
                self.assertFalse(d.session.hill_transition.drive.hill_direct)
            msg.main_vehicle.gear, msg.main_vehicle.brake = "DRIVE", .08
            first = d.update(state, msg, 2.10)
        self.assertEqual((first.gear, first.throttle), ("D", main.HILL_START.launch_throttle))

    def test_slow_switch_ends_hold_when_stream_resumes_or_catches_up(self):
        for sim, wall in (([.034, .067], [2.13, 2.16]), ([2.10, 2.37], [2.332, 2.347])):
            with self.subTest(sim=sim):
                d = self.dispatcher()
                state, msg = self.park(d)
                with patch("aic_algo.core.dispatcher.perf_counter", side_effect=[0., 2.096, *wall]):
                    self.assertEqual(d.update(state, msg, 0.).gear, "P")
                    self.assertEqual(d.update(state, msg, sim[0]).gear, "P")
                    cmd = d.update(state, msg, sim[1])
                    self.assertEqual((cmd.gear, cmd.throttle), ("D", 0.))


class HillRegressionTest(unittest.TestCase):
    def test_hill_settings_reach_continuous_start_and_rearm(self):
        cfg = HillStartSettings(initial_throttle_max=.013, reserve_brake=.014, release_per_s=.10)
        with (patch.object(main, "HILL_START", cfg), patch.object(main, "_configure_stdio"),
              patch("logging.basicConfig"), patch("aic_algo.run_metacar", return_value=0) as run):
            self.assertEqual(main.main(["metacar", "--continuous"]), 0)
        a, b, c = _point(0., 0.), _point(20., 0., 5.), _point(80., 0., 6.8)
        scenes = (SimpleNamespace(name="上下坡驻车", start_point=a, end_point=b),
                  SimpleNamespace(name="丁字路口通行", start_point=b, end_point=c))
        route = [a, b, _point(25., 0., 5.9), _point(30., 0., 6.8), c]
        dispatcher = ContinuousDispatcher(SimpleNamespace(roads=(), route=route, sub_scenes=scenes),
                                          SimpleNamespace(length=4.81, width=2.18),
                                          hill_start=run.call_args.kwargs["hill_start"])
        state = replace(_state(20.), z=5.)
        for i in range(6):
            cmd = dispatcher.update(state, _message("上下坡驻车", i*.05), i*.05)
        self.assertEqual(cmd.gear, "P")
        msg = _message("丁字路口通行", 0.)
        msg.obstacles = ()
        ego = msg.main_vehicle
        ego.gear, ego.throttle, ego.brake = "DRIVE", 0., .08
        first = dispatcher.update(state, msg, 0.)
        self.assertAlmostEqual(first.throttle, .013)
        ego.throttle = first.throttle
        second = dispatcher.update(state, msg, .05)
        self.assertAlmostEqual(first.brake - second.brake, .005)
        tr = dispatcher.session.hill_transition
        old = tr.drive
        ego.gear = "PARKING"
        dispatcher.update(state, msg, .10)
        self.assertIsNot(tr.drive, old)
        self.assertIs(tr.drive.hill_start, cfg)
        self.assertEqual(SlopeDrive((.18, 0.)).hill_start, HillStartSettings())

    def test_invalid_hill_settings(self):
        for kwargs in (dict(hold_ratio=1.2), dict(release_per_s=0.), dict(trim_per_s=math.nan),
                       dict(launch_throttle=0.), dict(launch_throttle=.03), dict(launch_accel_mps2=0.), dict(launch_rise_per_s=0.),
                       dict(launch_accel_mps2=4.), dict(launch_rise_per_s=.05),
                       dict(recovery_throttle=.012), dict(recovery_hold=0.), dict(recovery_throttle=.06),
                       dict(direct_after_shift=1), dict(direct_accel_mps2=0.),
                       dict(restart_quiet_s=.01), dict(retry_throttle_step=.1), dict(traction_delay_s=.4),
                       dict(gear_settle_s=0.), dict(preload_per_s=-.01),
                       dict(stable_s=math.inf), dict(feedback_speed_mps=1.), dict(reserve_brake=.1)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                HillStartSettings(**kwargs)

    def test_dynamic_start_replays_dec17_shift_and_rollback(self):
        # 12/17 20:45 日志 11546~11581 的带方向纵速和距最前位置。仅回放输入。
        v = [-26, -26, 196, -216, 96, -98, 44, -35, -91, -148, -190, -231,
             -270, -278, -267, -220, -165, -99, 1, -82, 0, -74, 17, -72, 32,
             -80, 13, -66, 26, -62, 24, -86, 23, -69, 23, -62]
        back = [0, 1, 0, 4, 3, 6, 6, 7, 10, 15, 21, 29, 37, 46, 55, 62, 68, 71,
                72, 72, 73, 74, 75, 76, 77, 78, 79, 80, 80, 82, 82, 84, 84, 85, 85, 87]
        ctx = _context("车辆直行")
        ctx.extra["hill_start"] = main.HILL_START
        tr = HillTransition(ctx, _state(), math.atan(.181))
        tr.limit = 4.3
        tracker = PedalTracker()
        tracker.stop_or_yield = True  # 前车已驶离，仍在跟车模式
        req = Command(brake=0., target_speed_mps=4.3)
        ego = SimpleNamespace(throttle=0., brake=1.)
        blocked = tr.apply(replace(req, target_speed_mps=0.), _state(), 0., "P", ego, tracker)
        self.assertEqual((blocked.gear, blocked.throttle, blocked.brake), ("P", 0., 0.))
        wait = tr.apply(req, _state(), .57, "P", ego, tracker)
        self.assertEqual((wait.gear, wait.throttle, wait.brake), ("D", 0., 0.))
        self.assertFalse(tr.drive.hill_direct)
        previous = main.HILL_START.launch_throttle
        for i, (mm, mmps) in enumerate(zip(back, v)):
            x, speed = -mm / 1000, mmps / 1000
            state = replace(_state(x, speed=abs(speed)), longitudinal_speed_mps=speed, z=.181*x)
            ego.throttle, ego.brake = (.0, .08) if i < 6 else (.017, .0)
            cmd = tr.apply(req, state, 2.01 + i/30, "D", ego, tracker)
            self.assertEqual((cmd.gear, cmd.brake), ("D", 0.))
            if i < 8 or i >= 14:
                # 回显尚未生效或后溜已减缓时，不能继续追加在途油门。
                self.assertAlmostEqual(cmd.throttle, previous)
            if i == 8:
                # 已收到两帧回显，位置和纵速均在后退，应提前小步补偿。
                self.assertGreater(cmd.throttle, previous)
            if i < 11:
                self.assertLessEqual(cmd.throttle, main.HILL_START.initial_throttle_max)
            self.assertGreaterEqual(cmd.throttle, previous)
            self.assertLessEqual(cmd.throttle - previous, tr.drive.HILL_DRIFT_RISE_PER_S/30 + 1e-9)
            previous = cmd.throttle
        self.assertGreater(previous, main.HILL_START.launch_throttle)
        self.assertTrue(tr.drive.hill_direct)
        self.assertGreater(tr.drive.max_rollback_m, .08)

    def test_adaptive_start_increases_before_two_seconds_without_braking(self):
        for slope, moving in ((.181, True), (.08, True), (.181, False)):
            with self.subTest(slope=slope, moving=moving):
                cfg = main.HILL_START
                drive = SlopeDrive((slope, 0.), hill_start=cfg, resume_uphill=True)
                oil = 0.
                for i in range(21):
                    t = i * .05
                    speed = .7 * t if moving else 0.
                    x = .5 * speed * t
                    frame = Sample(t, x, 0., slope*x, 0., speed, speed, Gear.D, round(oil, 3), 0.)
                    cmd = drive.update(frame, 4.3, Gear.D, assist_uphill=True)
                    self.assertEqual(cmd.brake, 0.)
                    if i == 0:
                        start = cmd.throttle
                        self.assertGreater(start, 0.)
                        self.assertLessEqual(start, cfg.launch_throttle)
                    else:
                        self.assertGreaterEqual(cmd.throttle, oil)
                        self.assertLessEqual(cmd.throttle - oil, .05 * cfg.launch_rise_per_s + 1e-9)
                    oil = cmd.throttle
                self.assertGreater(oil, start + .002)
                if moving:
                    self.assertEqual(cmd.phase, "坡道动态提速")

    def test_dynamic_launch_braking_priorities_and_restart(self):
        ctx = _context("车辆直行")
        ctx.extra["hill_start"] = main.HILL_START
        tr = HillTransition(ctx, _state(), math.atan(.181))
        tr.limit = 4.3
        ego = SimpleNamespace(throttle=0., brake=0.)
        tracker = PedalTracker()
        req = Command(brake=0., target_speed_mps=4.3)
        self.assertGreater(tr.apply(req, _state(), 0., "D", ego, tracker).throttle, 0.)
        tracker.emergency_braking = True
        for i in range(1, 10):
            cmd = tr.apply(replace(req, brake=.15), _state(), .05*i, "D", ego, tracker)
            self.assertEqual(cmd.throttle, 0.)
            self.assertGreaterEqual(cmd.brake, .15)
            self.assertFalse(tr.drive.hill_direct)
        tracker.emergency_braking = False
        cmd = tr.apply(req, _state(), .5, "D", ego, tracker)
        self.assertEqual((cmd.gear, cmd.throttle, cmd.brake), ("D", main.HILL_START.launch_throttle, 0.))
        self.assertTrue(tr.drive.hill_direct)
        for i in range(1, 8):
            x = -.0025*i*i
            state = replace(_state(x, speed=.1*i), longitudinal_speed_mps=-.1*i, z=.181*x)
            cmd = tr.apply(req, state, .5 + .05*i, "D", ego, tracker)
            self.assertEqual(cmd.gear, "D")
        self.assertEqual(cmd.throttle, 0.)
        self.assertGreater(cmd.brake, 0.)
        self.assertFalse(tr.drive.hill_direct)

    def test_dec17_repeated_rollback_with_brake_creep(self):
        # 22:15 日志 L11676 起制动下仍会缓退，旧版连续 559 帧不再给油。
        # 采用模拟动力闭环，保留微溜直到牵引足以抵消制动和坡阻。
        for gain, creep in itertools.product((85, 95, 120, 150, 240, 300, 380), (.020, .025, .035)):
            with self.subTest(gain=gain, creep=creep):
                drive = SlopeDrive((.181, 0.), hill_start=main.HILL_START, resume_uphill=True)
                drive.hill_recovering = drive.recovering_rollback = True
                drive.rollback_retries = 2
                drive.episode_rollback_m, drive.rollback_m = .013, .316
                gas, brakes, torque = deque([0.] * 2), deque([.10] * 2), deque([0.] * 5)
                x, v, peak, first = 0., -creep, 0., None
                for i in range(240):
                    oil, brake = gas.popleft(), brakes.popleft()
                    torque.append(oil)
                    echo = v + (.043 if i % 2 else -.043) if -.04 <= v < 0. else v
                    frame = Sample(i/30, x, 0., .181*x, 0., echo, abs(echo), Gear.D, oil, brake)
                    cmd = drive.update(frame, 4.3, Gear.D, assist_uphill=True)
                    self.assertEqual(cmd.gear, Gear.D)
                    if first is None and cmd.throttle > 0.:
                        first = i/30
                        self.assertGreaterEqual(cmd.brake, .08)
                    gas.append(cmd.throttle)
                    brakes.append(cmd.brake)
                    force = gain*torque.popleft() - 9.81*math.sin(math.atan(.181))
                    drag = brake*40. + .15 + .065*abs(v)
                    free = v + force/30
                    new_v = math.copysign(max(0., abs(free) - drag/30), free)
                    if v <= 0. and force <= drag:
                        new_v = min(new_v, -creep)
                    peak = max(peak, abs(new_v - v)*30)
                    v = new_v
                    x += v/30
                    if x >= 3.:
                        break
                self.assertIsNotNone(first)
                self.assertGreaterEqual(first, .5)
                self.assertLess(first, 1.)
                self.assertGreaterEqual(x, 3.)
                self.assertLess(peak, 5.)
                self.assertIsNone(drive.fault)

    def test_dynamic_retry_requires_permission_and_controlled_motion(self):
        for reason in ("stop", "fast", "unloaded", "residual", "emergency"):
            with self.subTest(reason=reason):
                drive = SlopeDrive((.181, 0.), hill_start=main.HILL_START, resume_uphill=True)
                drive.hill_recovering = drive.recovering_rollback = True
                drive.rollback_retries = 3
                drive.episode_rollback_m, drive.rollback_m = .02, .4
                v = -.07 if reason == "fast" else -.023
                brake = {"unloaded": .0, "emergency": .20}.get(reason, .10)
                for i in range(50):
                    x = v*i/30
                    frame = Sample(i/30, x, 0., .181*x, 0., v, abs(v), Gear.D,
                                   .015 if reason == "residual" else 0., brake)
                    cmd = drive.update(frame, 0. if reason == "stop" else 4.3, Gear.D, assist_uphill=True)
                    self.assertEqual((cmd.gear, cmd.throttle), (Gear.D, 0.))
                    self.assertTrue(drive.hill_recovering)

    def test_rollback_pressure_does_not_amplify_own_echo(self):
        ctx = _context("车辆直行")
        ctx.extra["hill_start"] = main.HILL_START
        tr = HillTransition(ctx, _state(), math.atan(.181))
        tr.limit = 4.3
        tr.drive.hill_recovering = tr.drive.recovering_rollback = True
        tr.drive.episode_rollback_m = tr.drive.rollback_m = .24
        ego = SimpleNamespace(throttle=0., brake=.08)
        req = Command(brake=0., target_speed_mps=4.3)
        for i in range(15):
            x = -.7*i/30
            state = replace(_state(x, speed=.7), z=.181*x, longitudinal_speed_mps=-.7)
            cmd = tr.apply(req, state, i/30, "D", ego, None)
            ego.brake = .114
            self.assertEqual(cmd.throttle, 0.)
            self.assertLessEqual(cmd.brake, .115)
        self.assertGreaterEqual(cmd.brake, .1)
        emergency = tr.apply(replace(req, brake=.25, target_speed_mps=0.), state, .5, "D", ego, None)
        self.assertGreaterEqual(emergency.brake, .25)
        self.assertEqual(emergency.throttle, 0.)

    def test_d_echo_jitter_following_then_real_stop_and_resume(self):
        # 采用 14:21 日志的换挡纵速和松刹时的掉速。日志没有逐帧前车位姿，另设前车驶离和切入。
        ctx = _context("丁字路口通行", end=(160., 0.))
        controller = build_adapter(get_spec(ctx.element.name), ctx).controller
        tracker = controller.tracker
        transition = HillTransition(ctx, _state(), math.atan(.181))
        ego = SimpleNamespace(throttle=0., brake=1.)
        lead = ObservedVehicle(2, 8., 0., 0., 0., 0., 4.6, 1.9)
        pending = deque([(0., .08)] * 3)
        cmd = Command()

        def frame(t, v, other, gear="D"):
            nonlocal cmd
            state = replace(_state(speed=abs(v)), longitudinal_speed_mps=v)
            if gear == "D":
                ego.throttle, ego.brake = pending.popleft()
            tracker.speed_ceiling_mps = math.inf
            tracker.brake_echo = ego.brake
            transition.prepare(state, t, 1/30, tracker, cmd, (other,))
            out = controller.update(state, t, 1/30, (other,), gear_echo=gear,
                                    brake_echo=ego.brake, throttle_echo=ego.throttle)
            request = Command(throttle=out.throttle, brake=out.brake,
                              target_speed_mps=out.target_speed_mps, phase=out.phase)
            cmd = transition.apply(request, state, t, gear, ego, tracker)
            if gear == "D":
                pending.append((cmd.throttle, cmd.brake))
            return cmd

        self.assertEqual(frame(.57, 0., lead, "P").throttle, 0.)
        jitter = (-.003, -.014, -.028, .075, -.214, .100, -.159, .044,
                  -.101, -.004, -.086, -.010, -.024, -.003, -.040, -.026)
        for i in range(36):
            v = jitter[i] if i < len(jitter) else {30: .104, 31: .016}.get(i, 0.)
            previous = cmd
            frame(2.14 + i/30, v, replace(lead, x=12.+5.*i/30, vx_mps=5.))
            if i in (4, 5):
                self.assertAlmostEqual(transition.drive.speed_rate, {4: -8.67, 5: 9.42}[i])
            self.assertGreater(cmd.throttle, 0.)
            self.assertEqual(cmd.brake, 0.)
            if i < 3:
                self.assertAlmostEqual(cmd.throttle, .01655, delta=.00001)
            else:
                self.assertLessEqual(cmd.throttle - previous.throttle, transition.drive.HILL_PROBE_PER_S/30 + 1e-9)
            if i == 31:
                self.assertGreater(cmd.target_speed_mps, previous.target_speed_mps)
                self.assertGreater(cmd.throttle, .01)
                self.assertLessEqual(cmd.brake, previous.brake)
        self.assertTrue(transition.drive.hill_active)
        frame(2.14 + 36/30, 0., lead)
        self.assertEqual((cmd.target_speed_mps, cmd.throttle), (0., 0.))
        self.assertGreater(cmd.brake, 0.)
        self.assertFalse(transition.drive.hill_active)
        for i in range(37, 67):
            frame(2.14 + i/30, 0., replace(lead, x=16.+5.*i/30, vx_mps=5.))
        self.assertFalse(tracker.emergency_braking)
        self.assertGreater(cmd.throttle, .01)

    def test_dec16_rollback_and_relaunch(self):
        # 12/16 日志 11554~11585。以记录的后溜量还原毫米级位移，位姿日志只到厘米。
        # 2.27 s 后仍强制输入旧轨迹，验证即使第一轮未能建立动力也能重新放行。
        ctx = _context("丁字路口通行", end=(160., 0.))
        tr = HillTransition(ctx, _state(), math.atan(.181))
        tr.limit = 4.3
        req = Command(brake=0., target_speed_mps=2.4)
        ego = SimpleNamespace(throttle=0., brake=1.)
        tr.apply(req, _state(), .57, "P", ego, None)
        speeds = (-.014, -.028, .075, -.215, .098, -.159, .044, -.035, -.076,
                  -.133, -.173, -.196, -.193, -.165, -.118, -.031, -.012, -.044,
                  -.036, -.025, 0., -.011, -.023, -.023, -.059, -.014, -.021,
                  .001, -.059, -.021, -.075, -.006)
        retreat_mm = (0, 0, 0, 3, 2, 5, 5, 6, 8, 12, 18, 25, 32, 37, 41, 42,
                      43, 44, 44, 46, 46, 47, 48, 48, 49, 50, 50, 52, 52, 53, 54, 55)
        braking = False
        restart = None
        for i, (v, mm) in enumerate(zip(speeds, retreat_mm, strict=True)):
            ego.throttle = .015 if 6 <= i <= 8 else 0.
            ego.brake = .08 if i < 6 else 0. if i <= 8 else .10
            state = replace(_state(-mm/1000, speed=abs(v)), longitudinal_speed_mps=v)
            cmd = tr.apply(req, state, 2.+i/30, "D", ego, None)
            self.assertEqual(cmd.gear, "D")
            self.assertIsNone(tr.drive.fault)
            if not i:
                first = cmd.throttle
            if i <= 8:
                self.assertGreaterEqual(cmd.throttle, first)
                self.assertEqual(cmd.brake, 0.)
            if i == 8:
                self.assertGreater(cmd.throttle, first)
            if 12 <= i <= 17:
                self.assertEqual((cmd.throttle, cmd.target_speed_mps), (0., 0.))
                self.assertGreaterEqual(cmd.brake, .08)
                braking = True
            if braking and cmd.throttle > 0. and restart is None:
                restart = i
                self.assertEqual(cmd.brake, 0.)
                self.assertGreater(cmd.throttle, first)
        self.assertIsNotNone(restart)
        self.assertAlmostEqual(tr.drive.max_rollback_m, .055)
        self.assertFalse(tr.drive.park_latched)

    def test_hill_emergency_stop_then_clear_in_drive(self):
        tr = HillTransition(_context("车辆直行"), _state(), math.atan(.181))
        tr.limit = 4.3
        ego = SimpleNamespace(throttle=0., brake=1.)
        tracker = PedalTracker()
        req = Command(brake=0., target_speed_mps=3.)
        tr.apply(req, _state(), 0., "P", ego, tracker)
        x = 0.
        def step(i, v, brake=0.):
            nonlocal x
            x += v*.05
            state = replace(_state(x, speed=abs(v)), z=.181*x, longitudinal_speed_mps=v)
            cmd = tr.apply(replace(req, brake=brake), state, i*.05, "D", ego, tracker)
            ego.throttle, ego.brake = cmd.throttle, cmd.brake
            self.assertEqual(cmd.gear, "D")
            return cmd

        ego.brake = .08
        for i in range(1, 22):
            step(i, (i-1)*.05)
        self.assertTrue(tr.drive.motion_established)
        tracker.emergency_braking = True
        for i in range(22, 53):
            cmd = step(i, max(0., 1.-.1*(i-21)), .12)
            self.assertEqual(cmd.throttle, 0.)
            self.assertGreaterEqual(cmd.brake, .12)
        tracker.emergency_braking = False
        for i in range(53, 59):
            cmd = step(i, 0., .09)
            self.assertEqual(cmd.throttle, 0.)
        ego.brake = .20
        self.assertEqual(step(59, 0.).throttle, 0.)
        cmd = step(60, 0.)
        self.assertGreater(cmd.throttle, .01)
        self.assertEqual(cmd.brake, 0.)
        self.assertFalse(tr.drive.motion_established)
        for i in range(61, 82):
            cmd = step(i, (i-60)*.05)
            self.assertGreater(cmd.throttle, 0.)
            self.assertEqual(cmd.brake, 0.)
        self.assertTrue(tr.drive.motion_established)

    def test_continuous_rollback_waits_for_stop_and_clear_after_frame_gap(self):
        tr = HillTransition(_context("车辆直行"), _state(), math.atan(.181))
        tr.limit = 4.3
        req = Command(brake=0., target_speed_mps=3.)
        ego = SimpleNamespace(throttle=0., brake=1.)
        tr.apply(req, _state(), 0., "P", ego, None)
        ego.brake = .08
        for i in range(1, 15):
            # 平台速度可能报正，但定位沿坡后退。
            state = replace(_state(-.005*i, speed=.15), longitudinal_speed_mps=.15)
            cmd = tr.apply(req, state, i/30, "D", ego, None)
            self.assertEqual((cmd.gear, cmd.throttle), ("D", 0.))
            self.assertGreater(cmd.brake, 0.)
        self.assertTrue(tr.drive.hill_recovering)
        state = _state(-.07)
        for i in range(24):
            tr.limit = 0. if i < 12 else 4.3
            ego.throttle = 0. if i < 12 else .01
            cmd = tr.apply(req, state, 1.2+i/30, "D", ego, None)
            self.assertEqual((cmd.gear, cmd.throttle), ("D", 0.))
            self.assertGreater(cmd.brake, 0.)
        self.assertAlmostEqual(tr.drive.max_rollback_m, .065)
        ego.throttle = 0.
        for i in range(30):
            cmd = tr.apply(req, state, 2.+i/30, "D", ego, None)
            self.assertEqual(cmd.gear, "D")
            if cmd.throttle > 0.:
                break
        self.assertGreater(cmd.throttle, 0.)
        self.assertGreaterEqual(i, 6)

    def test_repeated_rollback_stays_in_drive_until_stationary(self):
        drive = SlopeDrive((.181, 0.), resume_uphill=True)
        drive.hill_engaging = True
        t = x = 0.

        def step(v):
            nonlocal t, x
            t += .05
            x += .05*v
            state = Sample(t, x, 0., .181*x, 0., v, abs(v), Gear.D, 0.)
            cmd = drive.update(state, 3., Gear.D, assist_uphill=True)
            self.assertEqual(cmd.gear, Gear.D)
            return cmd

        self.assertGreater(step(0.).throttle, 0.)
        for attempt in range(3):
            for _ in range(6):
                cmd = step(-.16)
            self.assertEqual(cmd.throttle, 0.)
            self.assertGreater(cmd.brake, 0.)
            if attempt == 2:
                for _ in range(30):
                    cmd = step(-.02)
                    self.assertEqual(cmd.throttle, 0.)
                    self.assertGreaterEqual(cmd.brake, .08)
            for _ in range(40):
                cmd = step(0.)
                if cmd.throttle > 0.:
                    break
            self.assertGreater(cmd.throttle, 0.)
            self.assertGreaterEqual(cmd.brake, .08)
        self.assertGreater(drive.max_rollback_m, .10)
        self.assertFalse(drive.park_latched)

    def test_approach_grade_flattens_during_stop(self):
        for grade in (.05, .18):
            drive = SlopeDrive((grade, 0.), resume_uphill=True)
            drive.hill_engaging = True
            for i in range(45):
                if i == 6:
                    drive.grade.gx = 0.
                cmd = drive.update(Sample(i/30, 0., 0., 0., 0., 0., 0., Gear.D, 0.),
                                   0. if i < 10 else 3., Gear.D, assist_uphill=True)
                if i < 10:
                    self.assertEqual(cmd.throttle, 0.)
            self.assertFalse(drive.hill_recovering)
            self.assertGreater(cmd.throttle, 0.)

    def test_rollback_rebase_requires_rest_and_retains_total_limit(self):
        drive = SlopeDrive((.181, 0.))
        t = 0.

        def held(x, target, frames):
            nonlocal t
            for _ in range(frames):
                cmd = drive.update(Sample(t, x, 0., .181*x, 0., 0., 0., Gear.D, 0.),
                                   target, Gear.D, assist_uphill=True)
                t += .05
            return cmd

        held(0., 4.3, 3)
        held(-.018, 0., 3)
        self.assertAlmostEqual(drive.episode_rollback_m, .018)
        held(-.018, 0., 19)
        self.assertAlmostEqual(drive.episode_rollback_m, 0.)
        self.assertAlmostEqual(drive.rollback_m, .018)
        self.assertGreater(held(-.036, 4.3, 22).throttle, 0.)
        self.assertIsNone(drive.fault)
        self.assertEqual(held(-.054, 4.3, 1).throttle, 0.)
        self.assertIn("溜车", drive.fault)
        self.assertAlmostEqual(drive.max_rollback_m, .054)

    def test_direct_shift_keeps_traction_through_first_speed_dip(self):
        # 14:52 的起步速度和定位片段。只检查新指令，不以旧速度推断新算法的加速度。
        drive = SlopeDrive((.181, 0.))
        drive.hill_engaging = True
        samples = ((0., -.003), (0., .076), (0., .153), (.01, .265), (.02, .402),
                   (.04, .465), (.05, .487), (.07, .435), (.08, .355), (.09, .263),
                   (.10, .145), (.10, .063), (.10, -.002))
        for i, (x, v) in enumerate(samples):
            sample = Sample(i/30, x, 0., .181*x, 0., v, abs(v), Gear.D, 0. if i < 3 else .015)
            cmd = drive.update(sample, 4.3, Gear.D, assist_uphill=True)
            self.assertEqual(cmd.brake, 0.)
            if not i:
                first = cmd.throttle
                self.assertAlmostEqual(first, .01655, delta=.00001)
            self.assertGreaterEqual(cmd.throttle, first - 1e-9)
        self.assertTrue(drive.motion_established)
        self.assertIsNotNone(drive.hill_roll_origin)

    def test_direct_shift_reversal_does_not_trigger_extra_throttle(self):
        drive = SlopeDrive((.181, 0.))
        drive.hill_engaging = True
        # 换挡回显从 +.196 跳到 -.216，定位也短暂回撤 4 mm，不能凭这帧猛补油。
        for i, (x, v) in enumerate(((0., -.003), (0., -.026), (0., -.027),
                                    (.004, .196), (0., -.216), (0., .098))):
            sample = Sample(i/30, x, 0., .181*x, 0., v, abs(v), Gear.D, .015 if i else 0.)
            cmd = drive.update(sample, 4.3, Gear.D, assist_uphill=True)
            self.assertAlmostEqual(cmd.throttle, .01655, delta=.00001)
            self.assertEqual(cmd.brake, 0.)
            if i == 4:
                self.assertAlmostEqual(drive.speed_rate, -12.36)

    def test_direct_shift_with_independent_pedal_delays(self):
        # 松刹可能早于动力。低增益和长延迟下允许有实际后退佐证的重新制动。
        grades = (.08, .14, .181, .23)
        gains = (95, 120, 160, 240, 300, 340, 380)
        base = itertools.product(grades, gains, (1, 2, 4), (1, 2, 4), (.03, 1/30, .04),
                                 (False, True), (0,), (False, True))
        # 踏板回显后再等 1~4 帧才产生轮端驱动力，覆盖本次日志 6 帧的回显延迟。
        delayed = itertools.product(grades, gains, (1, 4, 6), (1, 4, 6), (1/30,), (True,),
                                    (1, 2, 3, 4), (True,))
        # 动态坡起走实际入口配置。初始制动已清零时也要覆盖回显先于轮端动力的情形。
        # 同时测试完整精度和千分位量化，避免小幅调油在回归中被舍入抹掉。
        adaptive = itertools.product(grades, gains, (6,), (1, 2, 6), (1/30,), (False, True),
                                  (1, 2, 3, 4), (True,))
        cases = itertools.chain(((row, None, .08) for row in itertools.chain(base, delayed)),
                                ((row, main.HILL_START, 0.) for row in adaptive))
        for (grade, gain, gas_lag, brake_lag, dt, rounded, lag, resume), cfg, initial_brake in cases:
            with self.subTest(grade=grade, gain=gain, gas=gas_lag, brake=brake_lag, dt=dt,
                              rounded=rounded, lag=lag, resume=resume, initial_brake=initial_brake):
                drive = SlopeDrive((0., grade), resume_uphill=resume, hill_start=cfg)
                drive.hill_engaging = True
                gas, brakes = deque([0.]*gas_lag), deque([initial_brake]*brake_lag)
                torque = deque([0.]*lag)
                gravity = 9.81*math.sin(math.atan(grade))
                y = v = peak = 0.
                for i in range(round(12/dt)):
                    oil, brake = gas.popleft(), brakes.popleft()
                    if rounded:
                        oil, brake = round(oil, 3), round(brake, 3)
                    sample = Sample(i*dt, 0., y, grade*y, math.pi/2, v, abs(v), Gear.D, oil, brake)
                    cmd = drive.update(sample, 4.3, Gear.D, assist_uphill=True)
                    self.assertEqual(cmd.gear, Gear.D)
                    if i == 0:
                        self.assertGreater(cmd.throttle, 0.)
                        self.assertLessEqual(cmd.throttle, drive.hill_start.initial_throttle_max)
                        self.assertEqual(cmd.brake, 0.)
                    if cmd.brake and not drive.max_rollback_m:
                        self.fail("无后溜时直接起步被制动打断")
                    gas.append(cmd.throttle)
                    brakes.append(cmd.brake)
                    torque.append(oil)
                    force = gain*torque.popleft() - gravity
                    drag = 40.*brake + .15 + .065*abs(v)
                    free = v + force*dt
                    new_v = math.copysign(max(0., abs(free) - drag*dt), free)
                    if abs(v) < .001 and 0. < force < drag + .45:
                        new_v = 0.
                    peak = max(peak, abs(new_v - v)/dt)
                    v = new_v
                    y += v*dt
                    if drive.fault or y >= 3.:
                        break
                self.assertIsNone(drive.fault)
                self.assertGreaterEqual(y, 3.)
                self.assertLess(peak, 5.)
                if not lag:
                    self.assertLess(drive.max_rollback_m, drive.ROLLBACK_LIMIT_M)

    def test_rolling_back_during_gear_settle_cannot_reset_protection(self):
        drive = SlopeDrive((.181, 0.))
        drive.hill_engaging = True
        for i in range(12):
            x = -.0035 * i
            cmd = drive.update(Sample(i/30, x, 0., .181*x, 0., -.105, .105, Gear.D, 0.),
                               4.3 if i%2 else 0., Gear.D, assist_uphill=True)
            self.assertEqual(cmd.throttle, 0.)
            self.assertGreaterEqual(cmd.brake, .08)
        self.assertIn("溜车", drive.fault)

    def test_preload_before_first_throttle_echo_keeps_brake_under_slow_drift(self):
        drive = SlopeDrive((.181, 0.), hill_start=HillStartSettings(direct_after_shift=False))
        drive.hill_engaging = True
        seen = False
        for i in range(20):
            t = i/30
            x = -.029*t
            sample = Sample(t, x, 0., .181*x, 0., -.029, .029, Gear.D, 0.)
            previous = drive.command
            cmd = drive.update(sample, 4.3, Gear.D, assist_uphill=True)
            self.assertGreaterEqual(cmd.brake, .08)
            if cmd.phase == "坡道起步防溜补压":
                seen = True
                self.assertGreater(cmd.brake, previous.brake)
                self.assertEqual(cmd.throttle, previous.throttle)
                self.assertGreater(cmd.throttle, 0.)
        self.assertTrue(seen)
        self.assertGreater(cmd.throttle, .015)

    def test_reverse_feedback_uses_gear_direction_after_signed_difference(self):
        drive = SlopeDrive((.0, .0))
        sample = Sample(0., 0., 0., 0., 0., -.20, .20, Gear.R, 0.)
        drive.update(sample, .50, Gear.R)
        drive.update(replace(sample, t=.05, x=-.006, signed_speed=.04, speed=.04), .50, Gear.R)
        self.assertAlmostEqual(drive.speed_rate, 4.8)
        self.assertAlmostEqual(drive.raw_accel, -4.8)
        drive.update(replace(sample, t=.35, x=-.006), .50, Gear.R)
        self.assertEqual(drive.speed_rate, 0.)

    def test_release_hold_ramp_and_stable_handover(self):
        # 整段使用相同速度采样轨迹。两种帧率下相同仿真时间应产生相同的踏板变化量。
        for dt in (.025, .05):
            cfg = HillStartSettings(hold_ratio=.64, ramp_per_s=.001, ramp_speed_mps=.65,
                                    feedback_speed_mps=1., stable_s=.20, stall_window_s=2.)
            drive = SlopeDrive((.18, 0.), hill_start=cfg)
            t, x, oil = 0., 0., 0.

            def step(v, target=4.3):
                nonlocal t, x, oil
                x += v * dt
                sample = Sample(t, x, 0., .18*x, 0., v, v, Gear.D, oil)
                cmd = drive.update(sample, target, Gear.D, assist_uphill=True)
                oil = cmd.throttle
                t += dt
                return cmd

            first = step(0.)
            while t < .52:
                held = step(0.)
            self.assertAlmostEqual(held.brake, cfg.reserve_brake)
            # 车身开始移动后保持匀速，零加速度也必须主动收油。
            for _ in range(20):
                previous, before = oil, held.brake
                held = step(.30)
                if held.brake < before:
                    self.assertAlmostEqual(previous - oil, cfg.trim_per_s * dt)
                    break
            else:
                self.fail("未同步收油和松刹")
            for _ in range(round(.50 / dt)):
                held = step(.30)
            self.assertEqual(held.brake, 0.)
            self.assertAlmostEqual(oil, first.throttle * cfg.hold_ratio)
            self.assertEqual(held.phase, "坡道定油门维持")
            for i in range(round(.50 / dt)):
                held = step(min(.80, .30 + (i+1)*dt*1.5))
            self.assertEqual(held.phase, "坡道匀增油门")
            before = oil
            for _ in range(round(.20 / dt)):
                step(.80)
            self.assertAlmostEqual(oil - before, .20*cfg.ramp_per_s)
            for _ in range(round(.15 / dt)):
                step(1.05)
            step(.98)
            self.assertIsNotNone(drive.hill_roll_origin)
            for _ in range(round(.60 / dt)):
                previous = oil
                cmd = step(1.10)
                if cmd.phase == "坡道反馈接管":
                    self.assertEqual(cmd.throttle, previous)
                    self.assertLessEqual(abs(step(1.10).throttle - previous), .014*dt + 1e-9)
                    break
            else:
                self.fail("稳定前进后未交还速度环")

    def test_release_with_slow_motion_then_rebound_and_stop(self):
        # 13:14 松刹时速度为 0.361 m/s。先小幅后退，速率已快速恢复但位移方向尚未更新。
        drive = SlopeDrive((.181, 0.))
        drive.requested_gear = Gear.D
        drive.started = drive.motion_established = True
        drive.stopping = False
        drive.launch_origin = (0., 0.)
        drive.mode = 1
        drive.hill_throttle = .0179
        drive._begin_hill_roll(0., .361, .0111)
        for i, (x, v) in enumerate(((.08, .361), (.086, .18), (.088, .04), (.088, .01),
                                    (.087, -.02), (.086, -.03), (.085, -.04), (.083, -.04),
                                    (.082, -.03), (.081, -.02), (.081, .016), (.084, .131))):
            sample = Sample(i/30, x, 0., .181*x, 0., v, abs(v), Gear.D, drive.pedal)
            cmd = drive.update(sample, 4.3, Gear.D, assist_uphill=True)
        self.assertGreater(drive.speed_rate, 3.)
        self.assertAlmostEqual(cmd.throttle, .0111)
        cmd = drive.update(replace(sample, t=.40, x=.094, speed=.32, signed_speed=.32),
                           4.3, Gear.D, assist_uphill=True)
        self.assertEqual(cmd.phase, "坡道加速保护")
        self.assertLess(cmd.throttle, .0111)
        cmd = drive.update(replace(sample, t=.44, x=.10), 0., Gear.D, assist_uphill=True)
        self.assertEqual(cmd.throttle, 0.)
        self.assertIsNone(drive.hill_roll_origin)

    def test_intermittent_traction_after_brake_release(self):
        # 重现松刹后仍有油门回显、速度先降后冲高的形状。三轮间歇牵引后回到常规动力。
        pulse = (0., 0., 0., 0., 0., 0., 0., .16, .30, .65,
                 .80, .93, 1., .65, .55, .54, .35, .27, .11, 0.)
        for lag, initial, grade in itertools.product((1, 2, 4), (.016, .0172, .019), (.14, .181)):
            with self.subTest(lag=lag, initial=initial, grade=grade):
                drive = SlopeDrive((grade, 0.))
                x, v, dt = .08, .56, 1 / 30
                # 从 D 挡带速且松刹刚结束的状态开始，单独隔离再提速段。
                drive.requested_gear = Gear.D
                drive.stopping = False
                drive.started = drive.motion_established = True
                drive.launch_origin = (0., 0.)
                drive.mode = 1
                drive.hill_throttle = initial
                base = drive._hill_base(9.81 * math.sin(math.atan(grade)))
                drive._begin_hill_roll(0., v, drive._hill_hold(base, v))
                pending = deque([initial] * lag)
                for i in range(250):
                    throttle = pending.popleft()
                    sample = Sample(i * dt, x, 0., grade * x, 0., v, abs(v), Gear.D, throttle)
                    cmd = drive.update(sample, 4.3, Gear.D, assist_uphill=True)
                    pending.append(cmd.throttle)
                    self.assertIsNone(drive.fault)
                    self.assertGreater(cmd.throttle, 0.)
                    self.assertEqual(cmd.brake, 0.)
                    gain = 500. * pulse[i % len(pulse)] if i < 3 * len(pulse) else 160.
                    accel = gain * throttle - 9.81 * math.sin(math.atan(grade)) - .15 - .065 * v
                    self.assertLess(abs(accel), 5.)
                    v += accel * dt
                    self.assertGreater(v, 0.)
                    x += v * dt
                    if x >= 3.:
                        break
                self.assertGreaterEqual(x, 3.)

    def test_descent_requires_aligned_continuous_elevations(self):
        ctx = _context("丁字路口通行", start=(0., -10.))
        ctx.extra["cruise_speed_kmh"] = 55.
        ctx.static_data.route = [_point(0., -s, 20. - .18 * max(0., s - 8)) for s in range(100)]
        state = _state(0., -10., -math.pi / 2, 14.)
        tr = HillTransition(ctx, state, 0.)
        self.assertLess(tr._descent_speed(state), tr.cruise)
        self.assertTrue(math.isinf(tr._descent_speed(replace(state, yaw_rad=math.pi / 2))))
        self.assertTrue(math.isinf(tr._descent_speed(replace(state, x=8.))))
        for bad in (None, math.nan, 100.):
            tr.route[12].z = bad
            self.assertTrue(math.isinf(tr._descent_speed(state)))

    def test_descent_does_not_override_emergency_or_steering(self):
        ctx = _context("丁字路口通行")
        state = _state(speed=14.)
        tr = HillTransition(ctx, state, 0.)
        tr.descent_only = True
        tr.released_at, tr.limit = 1., 13.
        tracker = PedalTracker()
        tracker.emergency_braking = True
        emergency = Command(brake=.22, steering=.35, target_speed_mps=0.)
        self.assertEqual(tr.apply(emergency, state, 5., "D", None, tracker), emergency)

    def test_crest_then_descent_beyond_next_element_start(self):
        # 上坡在 x=30 m 结束，下个起点 x=165 m，下坡从 x=200 m 开始。
        cases = ((.193, 55., 12., 45., 2), (.10, 40., 9., 32., 4),
                 (.14, 50., 15., 55., 5), (.24, 55., 18., 48., 4))
        for grade, cruise, gain, brake_gain, lag in cases:
            with self.subTest(grade=grade, cruise=cruise, lag=lag):
                def z(x):
                    return 5. + .18 * min(x - 20., 10.) - grade * min(max(x - 200., 0.), 75.)

                a, b = _point(0., 0.), _point(20., 0., 5.)
                c, d = _point(165., 0., z(165.)), _point(820., 0., z(820.))
                scenes = (SimpleNamespace(name="上下坡驻车", start_point=a, end_point=b),
                          SimpleNamespace(name="丁字路口通行", start_point=c, end_point=d))
                route = [a] + [_point(x, 0., z(x)) for x in range(20, 821)]
                dispatcher = ContinuousDispatcher(SimpleNamespace(roads=(), route=route, sub_scenes=scenes),
                                                  SimpleNamespace(length=4.81, width=2.18), cruise_speed_kmh=cruise)
                state = replace(_state(20.), z=5.)
                for i in range(6):
                    cmd = dispatcher.update(state, _message("上下坡驻车", i*.05), i*.05)
                self.assertEqual(cmd.gear, "P")
                msg = _message("丁字路口通行", 0.)
                msg.obstacles = ()
                ego = msg.main_vehicle
                ego.gear, ego.brake, ego.throttle = "PARKING", 1., 0.
                for i in range(8):
                    dispatcher.update(state, msg, i*.05)
                tr = dispatcher.session.hill_transition
                ego.gear = "DRIVE"
                x, v, dt = 20., 0., 1 / 30
                pending = deque([(0., .08)] * lag)
                for i in range(2000):
                    ego.speed = v
                    ego.throttle, ego.brake = pending.popleft()
                    cmd = dispatcher.update(replace(_state(x, speed=v), z=z(x)), msg, 1. + i*dt)
                    pending.append((round(cmd.throttle, 3), round(cmd.brake, 3)))
                    slope = .18 if x < 30. else -grade if 200. <= x < 275. else 0.
                    # 由低速大增益连续过渡到高速小增益，坡顶交接不改变动力模型。
                    power = 160. + (gain - 160.) * min(1., max(0., (v - 4.3) / 2.))
                    a = power * ego.throttle - brake_gain * ego.brake - .30 - 9.81 * math.sin(math.atan(slope))
                    new_speed = max(0., v + dt * a)
                    self.assertLess(abs(new_speed - v) / dt, 5.)
                    self.assertLess(new_speed * 3.6, min(60., cruise + 4.))
                    if 190. < x < 260.:
                        self.assertTrue(tr.descent_only)
                        self.assertLess(cmd.target_speed_mps * 3.6, cruise)
                    v = new_speed
                    x += v * dt
                    if x > 330.:
                        break
                self.assertGreater(x, 330.)
                self.assertIsNone(dispatcher.session.hill_transition)
                self.assertGreater(v * 3.6, cruise - 4.)
