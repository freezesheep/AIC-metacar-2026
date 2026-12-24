"""仅回放合成观测、GNSS 和轮速，不连接仿真器。"""
import math
from types import SimpleNamespace
import unittest

import numpy as np

from .control import Controller, DRIVE, PARKING
from .near_guard import NearGuard, with_front_surface
from .plant import Plant
from .realtime import Follower, Source, Solution, Timing
from .test_control import path


def state(t, x=0., speed=0., gear=DRIVE, yaw=0.):
    car = Plant(x*math.cos(yaw), x*math.sin(yaw), yaw, speed=speed, gear=gear)
    car.t = t
    return car.sample()


def front(*tracks, clear=1.):
    return dict(tracks=list(tracks), fresh_cameras=["0"], front_ground_ratio=clear)


CAR = dict(label="vehicle", id=1, confirmed=True, motion="moving", xy_m=[5.4, .6])


class TestNearGuard(unittest.TestCase):
    def test_only_fresh_clear_surface_can_release(self):
        guard = NearGuard()
        self.assertFalse(guard.update(state(0.), front(CAR)))
        self.assertEqual(guard.update(state(.1), front(clear=.08)), "vehicle_lost")
        for i in range(2, 21):
            self.assertTrue(guard.update(state(i/10), front(clear=.08)))
        self.assertTrue(guard.update(state(2.1), front()))
        duplicate = dict(front(), fresh_cameras=["2"], camera_time_s={"0": 2.1})
        self.assertTrue(guard.update(state(2.5), duplicate))
        self.assertTrue(guard.update(state(2.6), dict(front(), warnings=["invalid"])))
        self.assertTrue(guard.update(state(2.7), front(dict(CAR, id=3, partial=True))))
        self.assertTrue(guard.update(state(2.9), front()))
        self.assertFalse(guard.update(state(3.3), front()))

    def test_surface_is_optional_but_invalid_camera_does_not_clear(self):
        for h, w in [(480, 640), (240, 320)]:
            for label, expected in [(0, 0.), (1, 1.), (2, 1.), (3, 1.), (8, 0.)]:
                vision = SimpleNamespace(surfaces={"0": np.full((h,w), label, np.uint8)})
                obs = dict(tracks=[], fresh_cameras=["0"])
                self.assertEqual(with_front_surface(vision, obs)["front_ground_ratio"], expected)
                self.assertNotIn("front_ground_ratio", obs)
                self.assertNotIn("front_ground_ratio", with_front_surface(vision, dict(obs, fresh_cameras=[])))
                self.assertNotIn("front_ground_ratio", with_front_surface(vision, dict(obs, warnings=["bad"])))
        for image in (None, np.zeros((3,4,3), np.uint8), np.zeros((0,0), np.uint8)):
            enriched = with_front_surface(SimpleNamespace(surfaces={"0": image}), obs)
            self.assertEqual(enriched["front_ground_ratio"], 0.)

    def test_gnss_push_survives_missing_car_and_different_headings(self):
        for yaw in (0., .67, -math.pi/2, math.pi):
            guard = NearGuard()
            guard.update(state(0., yaw=yaw),
                         front(dict(CAR, xy_m=[5.4*math.cos(yaw), 5.4*math.sin(yaw)])))
            for i in range(1, 32):
                reason = guard.update(state(i/10, -.25*i, -.02, yaw=yaw), front())
                self.assertEqual(reason, "pushed")
                self.assertAlmostEqual(guard.forward, -2.5)
            # 新场景不能继承旧场景的保护。
            reset = state(3.2, -.25*31, yaw=yaw)
            reset["scene_status"]["sub_scene_name"] = "another"
            self.assertFalse(guard.update(reset, front()))

    def test_skipped_front_can_arm_but_cannot_clear(self):
        guard = NearGuard()
        prior = dict(CAR, missed_s=.067, cameras=["0"])
        obs = dict(tracks=[prior], fresh_cameras=["1"], camera_time_s={"0": .1})
        self.assertFalse(guard.update(state(.167), obs))
        self.assertEqual(guard.update(state(.25, -.2), front()), "pushed")
        self.assertTrue(guard.update(state(.35, -.2), front()))
        repeated = dict(tracks=[], fresh_cameras=["2"], camera_time_s={"0": .7})
        self.assertTrue(guard.update(state(.75, -.2), repeated))
        self.assertFalse(guard.update(state(.85, -.2), front()))

    def test_passing_side_or_still_driving_does_not_force_stop(self):
        for obj in (dict(CAR, xy_m=[3., 3.]), dict(CAR, xy_m=[-4., 0.]),
                    dict(CAR, confirmed=False), dict(CAR, missed_s=.4)):
            guard = NearGuard()
            guard.update(state(0.), front(obj))
            self.assertFalse(guard.update(state(.1), front()))
        guard = NearGuard()
        guard.update(state(0.), front(CAR))
        self.assertFalse(guard.update(state(.1, .2, 2.), front()))
        self.assertFalse(guard.update(state(.2, .35), front(dict(CAR, xy_m=[3., 3.]))))
        self.assertFalse(guard.update(state(.3, .35), front()))

    def test_sync_no_throttle_until_recheck(self):
        ctl = Controller()
        ctl.update(state(0.), path(0.), observation=front(CAR))
        for i in range(1, 24):
            out = ctl.update(state(.1*i, -.23*i), path(0.), observation=front())
            self.assertEqual(out["phase"], "near_guard")
            self.assertEqual(out["command"]["throttle"], 0.)
            self.assertGreater(out["command"]["brake"], 0.)
            self.assertFalse(out["parked"])
        for i in range(24, 36):
            out = ctl.update(state(.1*i, -.23*23), path(0.), observation=front())
        self.assertGreater(out["command"]["throttle"], 0.)

    def test_async_exit_requires_updated_plan_and_revokes_parking(self):
        now = 0.
        ctl = Follower(Timing(), lambda: now)

        def tick(i, seen, *, age=0., park=False):
            nonlocal now
            now = i/10.
            gear = PARKING if park else DRIVE
            cur = Source(i, 0, now, state(now, gear=gear))
            src = Source(i-round(age*10), 0, now-age, state(now-age, gear=gear))
            plan = path(0., 0., status="hold", park=True) if park else path(0.)
            for p in plan["path"]:
                p.update(xy_m=[0.,0.], yaw_rad=0.)
            prepared = dict(plan=plan, route=dict(complete=park), inspection=dict(final=park),
                            report=dict(ready=park))
            sol = Solution(src, prepared, dict.fromkeys("0123", src.t))
            return ctl.follow(cur, sol, (cur, seen), {})

        tick(0, front(CAR))
        out = tick(1, front(clear=.1), park=True)
        self.assertEqual(out["phase"], "near_guard")
        self.assertEqual(out["command"]["gear"], PARKING)
        self.assertFalse(out["inspection"]["safe_to_send"])
        self.assertFalse(out["plan"]["park_allowed"])
        self.assertEqual(tick(2, front(clear=.1), age=.6)["phase"], "stale_plan")
        self.assertEqual(tick(3, front(), age=.1)["phase"], "near_guard")
        self.assertEqual(tick(7, front(), age=.1)["phase"], "await_replan")
        self.assertEqual(tick(8, front())["phase"], "release")
        self.assertGreater(tick(10, front())["command"]["throttle"], 0.)
