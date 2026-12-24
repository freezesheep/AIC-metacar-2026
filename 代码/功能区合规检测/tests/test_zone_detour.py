"""离线验证固定障碍的局部改线、巡检回线及停车保护。"""
import math
import unittest
from types import SimpleNamespace

import numpy as np

from .test_zone_route import REGION, START
from zone_detour import detour, DetourUnavailable, MIN_RADIUS, RADIUS
from zone_route import CORNER, plan_route, RouteTracker

CAR = SimpleNamespace(length=4.814, width=2.18)
LINE = [(-20.+i*.4, 0.) for i in range(101)]


def obstacle(x, y, kind="水马"):
    return dict(kind=kind, xy=[x, y])


class DetourTests(unittest.TestCase):
    def test_side_objects_and_past_do_not_change_route(self):
        # 场景三常见的侧方水马和锥桶，与第一条巡检直道保持足够的横向距离。
        points = plan_route(REGION, START)[:100]
        fixed = [obstacle(20.08, -6.62), obstacle(3.15, 0., "锥桶")]
        self.assertIs(detour(points, 0., fixed, REGION, [], CAR), points)
        self.assertIs(detour(LINE, 15., [obstacle(-15., 0.)], REGION, [], CAR), LINE)

    def test_two_obstacles_and_preserved_prefix(self):
        fixed = [obstacle(0., 0.), obstacle(3., 1., "锥桶")]
        out = detour(LINE, 4., fixed, REGION, [], CAR)
        self.assertEqual(out[:13], LINE[:13])
        self.assertEqual(out[-4:], LINE[-4:])
        self.assertLess(min(y for x, y in out), -2.5)
        self.assertIs(detour(out, 4., fixed, REGION, [], CAR), out)
        self.assertTrue(all(p[1] == 0. for p in LINE))

    def test_sides_constrained_by_building_parked_car_and_region(self):
        building = dict(pos_x=0., pos_y=-4., length=3., width=1., ori_z=33.)
        fixed = [obstacle(0., 0.)]
        bypass = detour(LINE, 0., fixed, REGION, [building], CAR)
        self.assertGreater(max(y for x, y in bypass), 2.5)
        with self.assertRaises(ValueError):
            detour(LINE, 0., fixed, REGION, [building], CAR, [(0., 4.)])
        edge = [(x, -20.) for x, _ in LINE]
        inside = detour(edge, 0., [obstacle(0., -20.)], REGION, [], CAR)
        self.assertGreater(max(y for x, y in inside), -17.5)
        self.assertGreaterEqual(min(y for x, y in inside), -20.)

    def test_refined_search_respects_parked_vehicle_and_curvature(self):
        fixed, parked = [obstacle(0., 0.)], [(3., 0.)]
        with self.assertRaises(DetourUnavailable):
            detour(LINE, 0., fixed, REGION, [], CAR, parked)
        points = detour(LINE, 0., fixed, REGION, [], CAR, parked, refine=True)
        track = RouteTracker(points)
        curvature = np.linalg.norm(np.diff(track.direction, axis=0), axis=1)
        self.assertLessEqual(max(curvature/track.ds[1:]), 1/MIN_RADIUS)
        self.assertGreater(min(math.dist(p, parked[0]) for p in points), CAR.width/2+2.95)
        self.assertEqual((points[0], points[-1]), (LINE[0], LINE[-1]))

    def test_sparse_polyline_late_detection_and_bad_inputs(self):
        fixed = [obstacle(0., 0.)]
        sparse = [LINE[0], LINE[-1]]
        self.assertGreater(len(detour(sparse, 0., fixed, REGION, [], CAR)), 2)
        for progress, x in ((17., 0.), (13., 0.), (0., 19.), (0., math.nan)):
            with self.assertRaises(ValueError):
                detour(LINE, progress, [obstacle(x, 0.)], REGION, [], CAR)

    def test_closed_loop_on_straight_and_turn(self):
        # 同一巡检线分别在直道和掉头段中间放置合成障碍。
        base = plan_route(REGION, START)
        for station, kind in ((32., "锥桶"), (55., "水马")):
            with self.subTest(station=station):
                xy = RouteTracker(base).point_at(station)
                route = detour(base, 0., [obstacle(*xy, kind)], REGION, [], CAR)
                track = RouteTracker(route)
                self.assertEqual(route[-1], base[-1])
                curvature = np.linalg.norm(np.diff(track.direction, axis=0), axis=1)
                self.assertLessEqual(float(np.max(2*curvature/(track.ds[1:]+track.ds[:-1]))), .20)
                x, y, yaw = START
                angle = -math.radians(yaw)
                pending = [0.] * 3
                dt, v = .067, 0.
                for _ in range(2000):
                    c, s = math.cos(angle), math.sin(angle)
                    dx, dy = xy[0]-x, xy[1]-y
                    gap = math.hypot(max(0., abs(c*dx+s*dy)-CAR.length/2),
                                     max(0., abs(c*dy-s*dx)-CAR.width/2))
                    self.assertGreater(gap, RADIUS[kind])
                    command = track.track((x, y, -math.degrees(angle)), v, dt)
                    self.assertLess(abs(command["cross_m"]), .35)
                    if command["remaining_m"] < .12:
                        break
                    pending.append(command["steering"])
                    v = min(CORNER, v+dt)
                    delta = -v*math.tan(.65*pending.pop(0))*dt/2.80
                    x += v*dt*math.cos(angle+delta/2)+1.35*(math.cos(angle+delta)-c)
                    y += v*dt*math.sin(angle+delta/2)+1.35*(math.sin(angle+delta)-s)
                    angle += delta
                self.assertLess(math.dist((x, y), base[-1]), .4)
