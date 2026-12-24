"""巡检路线几何和独立自行车模型。全程离线，不调用平台。"""
import math
import unittest

import numpy as np

from zone_route import CORNER, CRUISE, RouteTracker, plan_route


# 取自入口读牌的地图与驻车位姿。三个车心为画面投影估计，仅用于路线回归。
REGION = dict(type=2, pos_x=0., pos_y=0., ori_z=0., length=50., width=50.)
START = (30.655, -4.05, 180.)
HINTS = [(17., 1.1), (17., 11.6), (6., -17.9)]


class RouteTests(unittest.TestCase):
    def test_entry_and_turn_direction(self):
        for first_left in (True, False):
            points = plan_route(REGION, START, first_left=first_left)
            self.assertLess(math.dist(points[0], START[:2]), 1e-6)
            self.assertTrue(all(abs(y-START[1]) < 1e-6 for x, y in points[:25]))
            self.assertLessEqual(max(map(math.dist, points, points[1:])), .401)
            self.assertTrue(all(abs(x) < 21.41 and abs(y) < 21.41 for x, y in points[25:]))
            ys = [q[1] for q in points]
            self.assertGreater(max(ys), 10.)
            self.assertLess(min(ys), -10.)
            first = next(y for y in ys if abs(y-START[1]) > .5)
            self.assertEqual(first < START[1], first_left)

    def test_world_rotation_and_transverse_entry(self):
        before = plan_route(REGION, START, obstacles=HINTS)
        for angle in (-128., 37., 90.):
            a = -math.radians(angle)

            def transform(x, y):
                return 15 + math.cos(a)*x - math.sin(a)*y, 4 + math.sin(a)*x + math.cos(a)*y

            # 区域转 90 度后调换纵横边，与原正方形边界一致。
            region = dict(REGION, pos_x=15., pos_y=4., ori_z=angle+90.)
            origin = (*transform(*START[:2]), START[2]+angle)
            points = plan_route(region, origin, obstacles=[transform(*p) for p in HINTS])
            np.testing.assert_allclose(points, [transform(*p) for p in before], atol=1e-7)
        # 非方形区域，由短边方向进入。
        points = plan_route(dict(REGION, length=44., width=58.), (1., -36., -90.))
        self.assertTrue(all(abs(x) <= 18.41 and abs(y) <= 25.41 for x, y in points[27:]))
        self.assertGreater(max(y for _, y in points), 23.)

    def test_hints_and_budget(self):
        direct = plan_route(REGION, START)
        planned = plan_route(REGION, START, obstacles=HINTS)
        self.assertLess(min(math.dist(p, q) for p in direct for q in HINTS), 4.)
        self.assertGreater(min(math.dist(p, q) for p in planned for q in HINTS), 4.2)
        limited = RouteTracker(plan_route(REGION, START, obstacles=HINTS, budget_m=170.))
        self.assertLessEqual(limited.length_m, 170.)
        self.assertLess(limited.points[-1, 0], -19.)
        self.assertLess(limited.points[-1, 1], -10.)
        self.assertGreater(np.max(limited.points[:, 1]), 12.)
        short = RouteTracker(plan_route(REGION, START, budget_m=12.))
        self.assertAlmostEqual(short.length_m, 12., places=5)

    def test_replan_for_shifted_entry_targets(self):
        # 另一组入口投影下，贴着近端区界横穿会离第一辆车过近，应在区内提前掉头。
        hints = [(17.998, .735), (16.961, 12.241), (5.071, -18.418)]
        old = RouteTracker(plan_route(REGION, START, obstacles=HINTS))
        route = plan_route(REGION, START, obstacles=hints)
        updated = RouteTracker(route, start_m=21.)
        for d in (21., 23., 25.):
            self.assertLess(math.dist(old.point_at(d), updated.point_at(d)), .05)
        self.assertGreater(min(math.dist(p, q) for p in route for q in hints), 4.5)
        self.assertGreater(min(math.dist(p, q) for p in route for q in hints[1:]), 5.4)

    def test_shared_traffic_keeps_entry_and_both_turns_inside(self):
        base = RouteTracker(plan_route(REGION, START, obstacles=HINTS))
        route = RouteTracker(plan_route(REGION, START, obstacles=HINTS, shared=True))
        for d in (0., 22., 26., 30.):
            self.assertLess(math.dist(base.point_at(d), route.point_at(d)), .05)
        inner = route.points[route.arc >= 26.]
        self.assertGreater(inner[:, 0].min(), -9.)
        self.assertLess(inner[:, 0].max(), 6.)
        self.assertLess(inner[-1, 0], -8.)
        self.assertGreater(inner[:, 1].max(), 10.)
        self.assertLess(inner[:, 1].min(), -10.)
        # 遮挡造成停车参考点缺失时，也不能把后两条直道规划到横向车流中。
        for blockers in ([], [(0., -12.), (-3., 13.)]):
            sparse = RouteTracker(plan_route(REGION, START, obstacles=blockers, shared=True))
            self.assertLessEqual(abs(sparse.points[:, 1]).max(), 13.5)
        # 改线与入口轴对齐，旋转、平移后的场地不依赖原世界坐标。
        area = dict(REGION, pos_x=3., pos_y=10., ori_z=90.)
        rotated = plan_route(area, (3.+START[1], 10.-START[0], START[2]+90.),
                             obstacles=[(3.+y, 10.-x) for x, y in HINTS], shared=True)
        np.testing.assert_allclose(rotated, [(3.+y, 10.-x) for x, y in route.points], atol=1e-7)

    def test_narrow_zone_and_slanted_entry(self):
        straight = plan_route(dict(REGION, width=18.), (31., 0., 180.))
        self.assertTrue(all(abs(y) < 1e-6 for _, y in straight))
        single = plan_route(dict(REGION, width=30.), START)
        self.assertGreater(single[-1][0], 20.)
        self.assertGreater(single[-1][1], 7.)
        slanted = plan_route(REGION, (31., -1., 190.))
        self.assertAlmostEqual(RouteTracker(slanted).track((31., -1., 190.), 0., 0.)["steering"], 0.)
        self.assertTrue(all(abs(y) < 21.41 for _, y in slanted))

    def test_bad_inputs(self):
        for region, start, options in [
                (dict(REGION, type=0), START, {}),
                (dict(REGION, length=5.), START, {}),
                (dict(REGION, width=math.inf), START, {}),
                (REGION, (31., -1., 0.), {}),
                (REGION, (31., 25., 180.), {}),
                (REGION, (31., math.nan, 180.), {}),
                (REGION, START, dict(obstacles=[(1., math.inf)])),
                (REGION, START, dict(budget_m=-1.))]:
            with self.assertRaises(ValueError):
                plan_route(region, start, **options)
        with self.assertRaises(ValueError):
            RouteTracker([(0., 0.), (0., 0.)])
        with self.assertRaises(ValueError):
            RouteTracker([(0., 0.), (1., 0.)], start_m=2.)

    def test_steering_sign_and_restart(self):
        points = [(0., 0.), (1., 0.), (2., 0.), (3., 0.)]
        left = RouteTracker(points).track((0., .25, 0.), 1., .06)
        self.assertGreater(left["steering"], 0.)  # 偏向左侧，向右修正
        self.assertAlmostEqual(left["cross_m"], .25)
        tracker = RouteTracker(points, start_m=2.4)
        right = tracker.track((2.3, -.25, 0.), 1., .06)
        self.assertLess(right["steering"], 0.)
        self.assertAlmostEqual(right["remaining_m"], .6)
        self.assertEqual(tracker.point_at(3.2), (3.2, 0.))
        with self.assertRaises(ValueError):
            tracker.track(START, 1., -.1)

    def test_simulated_tracking(self):
        # 两套有限延迟和轮角增益，仅模拟跟踪及车心距离，不模拟停车制动和读号。
        points = plan_route(REGION, START, obstacles=HINTS)
        for lag, rear, wheelbase, gain in [(1, 1.1, 2.70, .70), (3, 1.35, 2.80, .65)]:
            with self.subTest(delay=lag):
                tracker = RouteTracker(points)
                x, y, yaw = START
                a = -math.radians(yaw)
                t = v = last = 0.
                queue = [0.] * lag
                for i in range(1800):
                    dt = .0667 if i % 4 else .0333
                    cmd = tracker.track((x, y, -math.degrees(a)), v, dt)
                    self.assertTrue(0 <= cmd["progress_m"] - last < .35)
                    self.assertLess(abs(cmd["cross_m"]), .35)
                    self.assertLess(abs(cmd["yaw_error_deg"]), 20.)
                    self.assertLess(abs(cmd["steering"]), .85)
                    self.assertGreater(min(math.dist((x, y), p) for p in HINTS), 4.2)
                    if cmd["remaining_m"] < .15:
                        break
                    last = cmd["progress_m"]
                    goal = CORNER if cmd["turn"] else CRUISE
                    v = max(v-dt, min(v+dt, goal))
                    queue.append(cmd["steering"])
                    delta = -v * math.tan(queue.pop(0)*gain) / wheelbase * dt
                    x += v*dt*math.cos(a+delta/2) + rear*(math.cos(a+delta)-math.cos(a))
                    y += v*dt*math.sin(a+delta/2) + rear*(math.sin(a+delta)-math.sin(a))
                    a += delta
                    t += dt
                else:
                    self.fail("未完成路线跟踪")
                self.assertLess(t, 90.)
                self.assertLess(math.dist((x, y), points[-1]), .4)


if __name__ == "__main__":
    unittest.main()
