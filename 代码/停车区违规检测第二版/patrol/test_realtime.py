"""真实线程交接和确定性模拟时钟下的许可回归，不创建 SDK 或套接字。"""
from threading import Event
from time import perf_counter, sleep
from types import SimpleNamespace
import unittest
from io import StringIO
import json

import numpy as np

from patrol.plant import Plant
from patrol.realtime import Follower, RealtimePatrol, Solution, Source, Timing
from patrol.test_control import path
from test_live_patrol import FakeAPI, message, metacar


def sample(t, speed=1., gear=1):
    car = Plant(speed=speed, gear=gear)
    car.t = t
    return car.sample()


def prepared(park=False):
    plan = path(0., 0., status="hold", park=True) if park else path(1.)
    for p in plan["path"]:
        p.update(xy_m=[0. if park else p["t_s"], 0.], yaw_rad=0.)
    return dict(plan=plan, route=dict(complete=park), inspection=dict(final=park, safe_to_send=False),
                report=dict(ready=park))


def wait(predicate):
    end = perf_counter()+3
    while not predicate():
        if perf_counter() > end:
            raise AssertionError("工作线程未发布结果")
        sleep(.002)


class Vision:
    def __init__(self):
        self.calls = []
        self.fusion = SimpleNamespace(grid=np.zeros((2, 2)))
        self.gate = Event()
        self.gate.set()

    def process(self, s, frames):
        self.calls.append(frames)
        if not self.gate.wait(3):
            raise TimeoutError()
        self.fusion.grid.fill(frames)
        return dict(tracks=[], fresh_cameras=list("0123"), warnings=[])


class Planner:
    def __init__(self):
        self.mission = None
        self.calls, self.grids = [], []
        self.gate = Event()
        self.gate.set()
        self.local = SimpleNamespace(clear_since=None, fresh={})

    def prepare(self, s, obs, grid, *, frames):
        self.calls.append(frames)
        if not self.gate.wait(3):
            raise TimeoutError()
        self.grids.append(grid[0, 0])
        return prepared()

    def close(self):
        pass


class RestartTests(unittest.TestCase):
    """延迟期间只允许基于新观测和已核验的低速轨迹起步。"""
    def setUp(self):
        self.timing = Timing()
        self.control = Follower(self.timing, lambda: self.now)

    def cycle(self, t, *, age=.38, speed=0., latest_age=.12, wall=None,
              tracks=(), debug=None, changes=None, cameras="0123", brake=0.):
        self.now = t
        current = sample(t, speed)
        current["main_vehicle"]["brake"] = brake
        past = Source(1, 0, t-(age if wall is None else wall), sample(t-age, speed))
        data = prepared()
        plan = data["plan"] = path(speed)
        for p in plan["path"]:
            dt = p["t_s"]
            p.update(xy_m=[speed*(dt-age)+.725*dt*dt, 0.], yaw_rad=0.)
        # 零号直行候选可能碰到远端障碍，但不能据此否定已选转弯路径。
        checks = dict(following_route=True, static_clearance_m=1.2, reduced_margin=False,
                      stop_exposed=False, must_leave=False, uncertain_at_rest=False,
                      turn_conflict=False, soft_overlap=0., nominal_conflict=True)
        checks.update(debug or {})
        plan.update(debug=checks, hazards=[], brake_delay_s=self.timing.brake_delay(speed),
                    speed_limit_mps=3.1)
        plan.update(changes or {})
        sol = Solution(past, data, dict.fromkeys("0123", t-age))
        newer = Source(2, 0, t-latest_age, sample(t-latest_age, speed))
        obs = dict(tracks=tracks, camera_time_s=dict.fromkeys(cameras, newer.t))
        metrics = {}
        result = self.control.follow(Source(3, 0, t, current), sol, (newer, obs), metrics)
        self.assertFalse(result["inspection"]["safe_to_send"])
        self.assertEqual(plan["speed_limit_mps"], 3.1)
        return dict(result, **metrics)

    def test_restart_keeps_release_and_hard_timeout(self):
        self.assertEqual(self.cycle(1., age=.51)["phase"], "stale_plan")
        self.assertEqual(self.cycle(1.07, brake=.02)["phase"], "release")
        self.assertEqual(self.cycle(1.17)["phase"], "release")
        r = self.cycle(1.27, tracks=[dict(label="vehicle", motion="unknown", xy_m=[18., 8.]),
                                    dict(label="vehicle", motion="stationary", xy_m=[-1.3, -6.3])])
        self.assertEqual(r["guard"], "slow_restart")
        self.assertGreater(r["command"]["throttle"], 0.)
        self.assertLessEqual(r["target_mps"], self.timing.restart_mps)
        self.assertGreater(self.cycle(1.34, wall=.51)["command"]["brake"], 0.)
        self.assertEqual(self.cycle(1.41)["phase"], "release")

    def test_old_or_risky_observation_cannot_authorize_restart(self):
        cases = [dict(latest_age=.34), dict(cameras="012"), dict(speed=1.),
                 dict(changes=dict(status="yield")), dict(changes=dict(brake_delay_s=.45)),
                 dict(changes=dict(hazards=[{"id":3}])), dict(debug=dict(reduced_margin=True)),
                 dict(debug=dict(static_clearance_m=.45)), dict(debug=dict(stop_exposed=True)),
                 dict(debug=dict(soft_overlap=.01)), dict(debug=dict(must_leave=True))]
        for obj in (dict(label="vehicle", motion="moving", xy_m=[6., -6.], vxy_mps=[0., 3.]),
                    dict(label="vehicle", motion="unknown", xy_m=[9., 0.]),
                    dict(label="vehicle", motion="stationary", xy_m=[8., 0.], missed_s=.4),
                    dict(label="cone", xy_m=[3.6, 0.]), dict(label="barrier", xy_m=[4., 1.])):
            cases.append(dict(tracks=[obj]))
        for i, case in enumerate(cases):
            with self.subTest(case=case):
                out = self.cycle(1.+i*.1, **{"speed": .3, **case})
                self.assertNotEqual(out["guard"], "slow_restart")
                self.assertEqual(out["command"]["throttle"], 0.)

    def test_vehicle_moves_after_latency_spike_with_delayed_pedals(self):
        for gain, delay in ((.8, .08), (1., .15), (1.3, .22)):
            car = Plant(gear=1, delay_s=delay, gain=gain)
            self.control = Follower(self.timing, lambda: self.now)
            for i in range(100):
                # 先连续硬超时，再持续 4 秒收不到 300 ms 内的轨迹。
                r = self.cycle(1.+car.t, speed=car.speed, brake=car.brake,
                               age=.58 if i<20 else .35+.05*(i%3))
                self.assertFalse(r["command"]["throttle"] and r["command"]["brake"])
                car.step(r["command"], .05)
                if i < 20:
                    self.assertEqual(car.speed, 0.)
            self.assertGreater(car.x, 1.5)
            self.assertLess(car.peak_accel, 5.)


class RealtimeTests(unittest.TestCase):
    def setUp(self):
        self.vision, self.planner = Vision(), Planner()
        self.now = 0.
        self.rt = RealtimePatrol([], "cpu", vision=self.vision, planner=self.planner, clock=lambda: self.now)

    def tearDown(self):
        self.vision.gate.set()
        self.planner.gate.set()
        self.rt.close()
        self.assertFalse(any(t.is_alive() for t in self.rt.workers))

    def test_vision_and_planning_can_block_independently(self):
        self.vision.gate.clear()
        self.planner.gate.clear()
        first = self.rt.step(sample(0.), 1)
        self.assertEqual(first["phase"], "waiting_plan")
        wait(lambda: self.vision.calls == [1])
        for i in range(2, 6):
            result = self.rt.step(sample(i*.01), i)
            self.assertEqual(result["command"]["throttle"], 0.)
        self.assertEqual(result["vision_drops"], 3)
        self.vision.gate.set()
        wait(lambda: self.rt.latest and self.rt.latest[0].seq == 5)
        self.assertEqual(self.vision.calls, [1, 5])
        wait(lambda: self.planner.calls)
        for i in (6, 7, 8):
            self.rt.step(sample(i*.01), i)
            wait(lambda: self.rt.latest[0].seq == i)
        self.assertGreaterEqual(self.rt.drops[1], 2)
        self.planner.gate.set()
        wait(lambda: self.rt.solution and self.rt.solution.src.seq == 8)
        self.assertEqual(self.planner.grids, self.planner.calls)
        self.assertEqual(self.planner.calls[-1], 8)
        self.assertGreater(self.rt.step(sample(.12), 9)["command"]["throttle"], 0.)

    def test_gap_discards_inflight_plan(self):
        self.planner.gate.clear()
        self.rt.step(sample(0.), 1)
        wait(lambda: self.planner.calls)
        self.rt.invalidate()
        self.planner.gate.set()
        wait(lambda: self.planner.grids)
        self.assertEqual(self.rt.step(sample(.1), 2)["phase"], "waiting_plan")
        wait(lambda: self.rt.solution)
        self.assertEqual(self.rt.solution.src.seq, 2)

    def test_fault_is_latched(self):
        def bad(*args):
            raise ValueError("camera")
        self.vision.process = bad
        self.rt.step(sample(0.), 1)
        wait(lambda: self.rt.fault)
        for t in (.1, .2):
            with self.assertRaisesRegex(RuntimeError, "camera"):
                self.rt.step(sample(t), 2)

    def test_planner_exception_revokes_drive(self):
        self.rt.step(sample(0.), 1)
        wait(lambda: self.rt.solution)

        def bad(*args, **kwargs):
            raise ValueError("planning failed")
        self.planner.prepare = bad
        self.rt.step(sample(.1), 2)
        wait(lambda: self.rt.fault)
        with self.assertRaisesRegex(RuntimeError, "planning failed"):
            self.rt.step(sample(.2), 3)

    def follow(self, t, *, source=0., seq=1, park=False, gear=1, original=1,
               latest=None, x=None, yaw=0., camera=None):
        ready = prepared(park)
        speed = 0. if park else 1.
        current = sample(t, speed, gear)
        current["pose_gnss"].update(ori_z=yaw, pos_x=x if x is not None else (0. if park else t-source))
        src = Source(seq, 0, source, sample(source, speed, original))
        solution = Solution(src, ready, camera or dict.fromkeys("0123", source))
        self.now = max(self.now, t)
        metrics = {}
        out = self.rt.follower.follow(Source(10, 0, self.now, current), solution, latest, metrics)
        self.assertFalse(ready["inspection"]["safe_to_send"])
        return out

    def test_both_clocks_and_pose_gate(self):
        self.assertGreater(self.follow(.1, yaw=360.)["command"]["throttle"], 0.)
        self.assertEqual(self.follow(.2, yaw=15.)["phase"], "off_path")
        self.assertEqual(self.follow(.25, x=1.)["phase"], "off_path")
        self.assertEqual(self.follow(.35)["command"]["throttle"], 0.)
        self.assertEqual(self.follow(.51)["phase"], "stale_plan")
        self.now = 1.2
        self.assertEqual(self.follow(.58, source=.55)["phase"], "stale_plan")
        self.assertEqual(self.follow(1.25, source=1.2, camera={"0": .1})["phase"], "stale_camera")

    def test_alert_blocks_reuse_until_new_plan(self):
        obj = dict(label="vehicle", motion="moving", xy_m=[4., 0.], vxy_mps=[-1., 0.])
        danger = Source(3, 0, .05, sample(.05)), dict(tracks=[obj])
        clear = Source(4, 0, .1, sample(.1)), dict(tracks=[])
        self.assertEqual(self.follow(.1, latest=danger)["phase"], "new_hazard")
        self.assertEqual(self.follow(.15, latest=clear)["phase"], "await_replan")
        self.assertGreater(self.follow(.2, source=.1, seq=4)["command"]["throttle"], 0.)

    def test_new_crossing_revokes_old_acceleration(self):
        ready = prepared()
        ready["plan"]["debug"] = dict(stop_exposed=False)
        src = Source(1, 0, 0., sample(0., 2.))
        sol = Solution(src, ready, dict.fromkeys("0123", 0.))
        obj = dict(label="vehicle", motion="unknown", xy_m=[6., 13.],
                   tentative_vxy_mps=[0., -3.])
        vision = Source(2, 0, .1, sample(.1, 2.)), dict(tracks=[obj])
        self.now = .15
        current = Source(3, 0, self.now, sample(.15, 2.))
        out = self.rt.follower.follow(current, sol, vision, {})
        self.assertEqual(out["phase"], "crossing_alert")
        self.assertGreater(out["command"]["brake"], 0.)
        self.assertEqual(out["command"]["throttle"], 0.)
        self.assertEqual(self.rt.follower.follow(current, sol, None, {})["phase"], "await_replan")

    def test_park_needs_observation_after_echo_and_no_rear_approach(self):
        self.follow(.01, park=True)
        d = self.follow(.22, park=True, gear=3)
        self.assertTrue(d["parked"])
        self.assertFalse(d["inspection"]["safe_to_send"])
        p = self.follow(.26, park=True, source=.23, gear=3, original=3, seq=2)
        self.assertTrue(p["inspection"]["safe_to_send"])
        rear = dict(label="vehicle", motion="moving", xy_m=[-8., 0.], vxy_mps=[2., 0.])
        latest = Source(3, 0, .28, sample(.28)), dict(tracks=[rear])
        out = self.follow(.29, park=True, source=.23, gear=3, original=3, seq=2, latest=latest)
        self.assertFalse(out["inspection"]["safe_to_send"])
        self.assertFalse(out["plan"]["park_allowed"])
        self.assertEqual(out["command"]["gear"], 3)
        p = self.follow(.4, park=True, source=.35, gear=3, original=3, seq=4)
        self.assertEqual(p["command"]["gear"], 3)
        self.assertFalse(p["parked"])

    def test_new_tentative_rear_approach_vetoes_parked_submission(self):
        self.follow(.01, park=True)
        self.follow(.22, park=True, gear=3)
        rear = dict(label="vehicle", motion="unknown", confirmed=True, full_hits=3,
                    xy_m=[-8., 0.], tentative_vxy_mps=[2., 0.])
        latest = Source(3, 0, .25, sample(.25)), dict(tracks=[rear])
        out = self.follow(.26, park=True, source=.23, gear=3, original=3, seq=2, latest=latest)
        self.assertEqual(out["phase"], "new_hazard")
        self.assertFalse(out["inspection"]["safe_to_send"])

    def test_early_finish_checks_new_stationary_only_until_reviewed(self):
        known = dict(id=4, label="vehicle", motion="stationary", confirmed=True, full_hits=12,
                     sigma_m=.3, xy_m=[-8., 5.], partial=False, missed_s=0.)
        outside = dict(known, id=8, xy_m=[12., 7.])
        ready = prepared(park=True)
        ready["route"]["reason"] = "identified"
        ready["inspection"]["cars"] = [dict(mark="V1", center=known["xy_m"])]
        self.vision.process = lambda *_: dict(tracks=[known, outside], fresh_cameras=list("0123"))
        self.planner.prepare = lambda *a, **k: ready
        self.rt.step(sample(0., 0., 3), 1)
        wait(lambda: self.rt.solution is not None)
        sol = self.rt.solution
        self.assertEqual(sol.unassigned_xy, ((12., 7.),))

        def follow(t, tracks):
            self.now = t
            current = Source(4, 0, t, sample(t, 0., 3))
            latest = Source(3, 0, t-.01, sample(t-.01, 0., 3)), dict(tracks=tracks)
            return self.rt.follower.follow(current, sol, latest, {})

        follow(.02, [known])
        switched = dict(outside, id=11, xy_m=[11.8, 7.3])
        self.assertTrue(follow(.24, [known, switched])["inspection"]["safe_to_send"])
        new = dict(known, id=12, xy_m=[10., -5.])
        vetoed = follow(.25, [known, switched, new])
        self.assertEqual(vetoed["phase"], "report_recheck")
        self.assertFalse(vetoed["inspection"]["safe_to_send"])
        self.assertEqual(follow(.26, [known])["phase"], "await_replan")

    @unittest.skipIf(metacar is None, "需要 SDK 消息定义")
    def test_live_loop_only_sends_once_after_post_park_observation(self):
        from live_patrol import run
        from violations.report import build_report

        answers = []
        rt = self.rt

        def prepare(s, obs, grid, *, frames):
            out = prepared(park=True)
            for p in out["plan"]["path"]:
                p["xy_m"] = [1., 2.]
            out["report"] = build_report([dict(mark="v", center=[1., 2.], violation=True, report_id="B-03")])
            return out

        class Offline(FakeAPI):
            def main_loop(self):
                for i in range(11):
                    yield message(i*.06, scene="sub-vla_IllegalParkingDetection_03-1",
                                  gear=3 if i >= 6 else 1, speed=0.)
                    wait(lambda: rt.solution and rt.solution.src.seq == i+1)

            def set_vehicle_control(self, cmd, *, vla_extension=None):
                if vla_extension is not None:
                    answers.append((len(self.sent), vla_extension.parking_result.violating_sticker_ids))
                self.sent.append(cmd)

        self.planner.prepare = prepare
        self.vision.process = lambda *_: dict(tracks=[], fresh_cameras=list("0123"))
        log, api = StringIO(), Offline()
        run(api, lambda *a, **k: rt, log, submit=True)
        self.assertEqual(answers, [(7, ["B-03"])])
        rows = list(map(json.loads, log.getvalue().splitlines()))
        self.assertEqual(rows[6]["gear"], 3)
        self.assertFalse(rows[6]["inspection"]["safe_to_send"])
        self.assertTrue(rows[7]["inspection"]["safe_to_send"])
        self.assertEqual(len(api.sent), 11)

    def test_missing_rear_or_aging_park_never_sends(self):
        for t, camera in [(.15, {"0": 0.}), (.31, None)]:
            out = self.follow(t, park=True, gear=3, original=3, camera=camera)
            self.assertFalse(out["inspection"]["safe_to_send"])
            self.assertEqual(out["phase"], "park_recheck")
            self.assertEqual(out["command"]["gear"], 3)
