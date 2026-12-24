"""连续与单项超车的方向、选道、重规划和防碰撞回归，无平台依赖。"""

import math
import unittest
from dataclasses import replace
from types import SimpleNamespace

from aic_algo.tasks.complex_overtake.controller import (
    ComplexOvertakeController, ComplexOvertakeSettings, ObservedVehicle, PolylinePath, VehicleState,
)
from aic_algo.tasks.complex_overtake.lanes import plan_lanes


def car(s, d, speed=0., index=1):
    return ObservedVehicle(index, s, d, 0., speed, 0., 4.5, 1.8)


def make_driver(*, left=3.5, home=0., finish=0., cruise=55., roads=()):
    settings = ComplexOvertakeSettings(
        cruise_speed_kmh=cruise, finish_speed_mps=cruise / 3.6 - .05, finish_zone_m=180.,
        lane_change_length_m=20., curve_lateral_accel_mps2=3.5, target_rise_rate_mps2=2.,
    )
    return ComplexOvertakeController(PolylinePath([(0., 0.), (400., 0.)]), settings,
                                     left, finish, home, roads=roads)


class ComplexTrafficTest(unittest.TestCase):
    def test_stationary_jitter_is_not_creep_or_restart(self):
        driver = make_driver()
        for i in range(9):
            t = .25 * i
            parked, slow = driver._observe_traffic((
                car(64. + (-1)**i * .12, 3.5), car(40. + t * .13, 0., index=2)), t)
        self.assertIn(parked.track_key, driver._stationary_traffic_ids)
        self.assertEqual(parked.vx_mps, 0.)
        self.assertNotIn(slow.track_key, driver._stationary_traffic_ids)
        self.assertAlmostEqual(slow.vx_mps, .13)
        moving, = driver._observe_traffic((car(66.12, 3.5),), t + .25)
        self.assertEqual(moving.track_key, parked.track_key)
        self.assertNotIn(moving.track_key, driver._stationary_traffic_ids)
        self.assertAlmostEqual(moving.vx_mps, 8.)

    def test_missing_links_when_both_lane_centres_are_right_of_reference(self):
        path = PolylinePath([(0., 0.), (400., 0.)])
        roads = [SimpleNamespace(lanes=[
            SimpleNamespace(id="a", width=3.5, path_points=[(0., -.5), (400., -.5)]),
            SimpleNamespace(id="b", width=3.5, path_points=[(0., -4.), (400., -4.)]),
        ])]
        lanes = plan_lanes(roads, (0., -4.), (400., -4.), path)
        self.assertEqual(lanes.left_lane_count, 1)
        self.assertEqual(lanes.high_speed_offset_m, -.5)

    def test_velocity_uses_world_motion_for_same_id_on_rotated_roads(self):
        for angle in (-math.pi / 2, math.pi * .72, math.pi / 4):
            with self.subTest(angle=angle):
                cs, sn = math.cos(angle), math.sin(angle)
                driver = make_driver()
                driver.path = PolylinePath([(0., 0.), (400 * cs, 400 * sn)])
                for frame in range(16):
                    t = frame * .05
                    vehicles = []
                    for s, d, vx, vy in ((50 + 8*t, 0., 8., 0.),
                                         (75 + 4*t, 3.5, math.nan, 0.),
                                         (35 + 3*t, -4 + 2*t, 0., 0.)):
                        vehicles.append(ObservedVehicle(7, cs*s-sn*d, sn*s+cs*d,
                                                        angle, vx, vy, 4.5, 1.8))
                    if frame % 2:
                        vehicles.reverse()
                    observed = driver._observe_traffic(vehicles, t)
                traffic = sorted(driver._traffic_at(0., observed), key=lambda o: o.along)
                self.assertEqual(len(set(o.key for o in traffic)), 3)
                for item, speed, lateral in zip(traffic, (3., 8., 4.), (2., 0., 0.)):
                    self.assertAlmostEqual(item.speed, speed)
                    self.assertAlmostEqual(item.side_speed, lateral)
                # 观测中断后不沿用旧运动估计。
                self.assertEqual(driver._observe_traffic((car(90., 0., index=7),), t+1.)[0].vx_mps, 0.)

    def test_observe_neighbour_even_when_own_lane_empty(self):
        driver = make_driver()
        for i in range(10):
            t = i * .05
            cmd = driver.update(VehicleState(12*t, 0., 0., 12.), t, .05,
                                (car(48. + 5*t, -3.4, 5.),))
        self.assertEqual(cmd.stage, "变道")
        self.assertTrue(cmd.left_blinker)

    def test_early_shift_for_queue_but_not_into_a_worse_lane(self):
        for high in (None, car(57., 3.5, 0., 2), car(-25., 3.5, 27., 2)):
            with self.subTest(high=high):
                driver = make_driver()
                for i in range(10):
                    t = i * .05
                    traffic = (car(91., 0.),)
                    if high:
                        traffic += (replace(high, x=high.x + high.vx_mps*t),)
                    cmd = driver.update(VehicleState(15*t, 0., 0., 15.), t, .05, traffic)
                self.assertEqual(cmd.left_blinker, high is None)
                if high is None:
                    self.assertGreater(driver.lead.center_gap_m, driver.settings.trigger_center_gap_m)

    def test_prohibit_solid_line_and_intermediate_cut_in(self):
        for marking, allowed in (("DASH_LINE", True), ("SOLID_LINE", False), ("MIDDLE_LINE", False)):
            border = SimpleNamespace(type=SimpleNamespace(name=marking), path_points=[(0., 1.75), (100., 1.75)])
            roads = [SimpleNamespace(lanes=[SimpleNamespace(left_border=border)])]
            driver = make_driver(roads=roads)
            driver.last_speed = 12.
            self.assertEqual(driver._shift_corridor_clear(0., (), 0., 3.5, 32.), allowed)
        driver = make_driver(left=7.)
        driver.last_speed = 10.
        approaching = car(-15., 3.5, 20.)
        self.assertFalse(driver._shift_corridor_clear(0., (approaching,), 0., 7., 32.))
        self.assertTrue(driver._shift_corridor_clear(0., (replace(approaching, vx_mps=5.),), 0., 7., 32.))

    def test_second_pass_starts_from_actual_return_lane(self):
        driver = make_driver(home=-.6, finish=-.2)
        driver._start_pass(0., 0.)
        driver._start_return(60., 340.)
        driver.update(VehicleState(90., -.2, 0., 10.), 9., .05)
        for i in range(10):
            t = i * .05
            cmd = driver.update(VehicleState(130+10*t, -.2, 0., 10.), 13.+t, .05,
                                (car(175.+4*t, -.2, 4.),))
        self.assertEqual(cmd.stage, "变道")
        self.assertAlmostEqual(driver._offset_at(driver.shift_out_start), -.2)

    def test_start_in_leftmost_lane_still_returns_to_exit(self):
        path = PolylinePath([(0., 0.), (400., 0.)])
        roads = [SimpleNamespace(lanes=[
            SimpleNamespace(id="a", width=3.5, path_points=[(0., -.5), (400., -.5)]),
            SimpleNamespace(id="b", width=3.5, path_points=[(0., -4.), (400., -4.)], left_lane_id="a"),
        ])]
        lanes = plan_lanes(roads, (0., -.5), (400., -4.), path)
        self.assertEqual(lanes.left_lane_count, 0)
        self.assertEqual(lanes.high_speed_offset_m, -.5)
        driver = make_driver(left=lanes.high_speed_offset_m, home=lanes.start_offset_m,
                             finish=lanes.return_offset_m)
        cmd = driver.update(VehicleState(310., -.5, 0., 9.), 0., .05)
        self.assertTrue(cmd.right_blinker)
        self.assertAlmostEqual(driver._offset_at(400.), -4.)

    def test_clear_lane_does_not_follow_adjacent_platoon_or_override_low_cruise(self):
        for cruise in (30., 55.):
            driver = make_driver(cruise=cruise)
            driver._start_pass(0., 0.)
            driver.stage = "超车"
            speed = cruise / 3.6
            for i in range(9):
                t = i * .05
                cars = tuple(car(110. + x + 5*t, 0., 5., 7) for x in (0., 25., 50.))
                cmd = driver.update(VehicleState(90.+speed*t, 3.5, 0., speed), t, .05, cars)
                self.assertGreaterEqual(cmd.target_speed_mps, speed - .01)
                self.assertLessEqual(cmd.target_speed_mps, (57.5 if cruise == 55. else cruise) / 3.6)
                self.assertEqual(cmd.brake, 0.)
            # 突然出现的真实障碍优先于车队超越计划。
            cmd = driver.update(VehicleState(90.+speed*.45, 3.5, 0., speed), .45, .05,
                                cars + (car(96.+speed*.45, 3.5, index=8),))
            self.assertEqual(cmd.throttle, 0.)
            self.assertGreater(cmd.brake, 0.)
            self.assertEqual(cmd.target_speed_mps, 0.)
