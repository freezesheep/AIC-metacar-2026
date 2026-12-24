"""离线模型：给定相机追踪结果，检查改线、停车、松刹和重新起步。"""
from collections import deque
import math
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import shapely
from metacar import GearMode

import config
from control.loop_drive import LoopDrive
from navigation import settings as cfg
from navigation.connector import sample_segments
from navigation.feedback import Feedback
from navigation.site import path_gap, region_shape
from patrol import begin_loop
from perception.hazards import Hazard
from perimeter_fixture import begin_perimeter, begin_reference_sweep
from test_survey_drive import synthetic_scene


class RouteSafety(TestCase):
    def setUp(self):
        self.static, self.msg, self.frames = synthetic_scene()
        self.wall = dict(type=1, pos_x=22., pos_y=12., length=42., width=17., ori_z=0.)
        path = sample_segments((-.15, 0., 0.), [(45., 0.)])[:, :3]
        self.drive = LoopDrive(self.msg, path, [self.wall])
        regions = self.static.vla_extension.model_dump(mode="json")["regions"]
        self.f = Feedback(regions, [list(region_shape(self.wall).exterior.coords)])
        self.drive.enable_feedback(self.f, self.msg)
        self.tr = self.f.traffic

    def _simulate(self, visible, *, early_stop=False):
        d, car, pose = self.drive, self.msg.main_vehicle, self.msg.pose_gnss
        self.tr.tracker.observe = lambda *args: self.tr.tracker.snapshot
        delay = deque([(0., 0., 0.)]*2)
        x, y, yaw = pose.pos_x-1.1, pose.pos_y, 0.
        history = []
        for k in range(15*self.msg.scene_status.time_limit):
            t = self.msg.scene_status.used_time = k/15
            self.tr.tracker.snapshot = visible(t, pose.pos_x)
            cmd = d.update(self.msg, self.frames)
            self.assertEqual(cmd.throttle*cmd.brake, 0.)
            if self.tr.holding:
                self.assertEqual(cmd.gear, GearMode.DRIVE)
                self.assertEqual(cmd.throttle, 0.)
                self.assertIsNone(d.reason)
            history.append((t, pose.pos_x, pose.pos_y, yaw, car.speed))
            if d.parked:
                break
            car.gear = cmd.gear
            delay.append((cmd.throttle, cmd.brake, cmd.steering))
            car.throttle, car.brake, car.steering = delay.popleft()
            v = car.speed
            car.speed = max(0., v+(180*car.throttle-48*car.brake-.18)/15)
            ds = (v+car.speed)/30
            turn = -math.tan(.7*car.steering)*ds/2.7
            x += ds*math.cos(yaw+turn/2)
            y += ds*math.sin(yaw+turn/2)
            yaw += turn
            pose.pos_x, pose.pos_y = x+1.1*math.cos(yaw), y+1.1*math.sin(yaw)
            pose.ori_z = -math.degrees(yaw) % 360
        if early_stop:
            self.assertTrue(d.parked and not d.result()["completed"], (d.result(), self.tr.events))
            self.assertEqual(d.reason, "临近巡检时限")
        else:
            self.assertTrue(d.result()["completed"], (d.result(), self.tr.events))
        self.assertLess(d.peak_accel, 5.)
        self.assertLess(d.peak_cross, .5)
        return np.array(history)

    def test_cone_and_wall(self):
        def cones(t, x):
            return ((Hazard(19., 0., .35, 0., 0., "barrier", t, confirmed=True, track_id=1),
                     Hazard(20., .9, .4, 0., 0., "barrier", t, confirmed=True, track_id=2))
                    if 8. <= x <= 23. else ())
        history = self._simulate(cones)
        self.assertEqual([e["action"] for e in self.tr.events], ["绕行"])
        self.assertLess(history[:, 2].min(), -2.)
        self.assertAlmostEqual(self.drive.limit, self.f.arc[-1])
        self.assertGreater(self.drive.limit, self.f.original_m)
        blocked = self.f.forbidden.union(shapely.Point(19., 0.).buffer(.35))
        self.assertEqual(path_gap(history[:, 1:4], self.drive.size, blocked), len(history))
        self.assertEqual(len(self.f.points), len(self.f.arc))
        self.assertTrue(np.all(np.diff(self.f.arc) > 0))

    def test_camera_to_detour_without_tracker_stub(self):
        from test_hazards import cone
        for i in range(3):
            self.msg.scene_status.used_time = i*.15
            self.frames[0].frame = cone(320, 260+i%2)
            self.drive.update(self.msg, self.frames)
        self.assertEqual([e["action"] for e in self.tr.events], ["绕行"])
        self.assertLess(self.drive.points[:, 1].min(), -2.)
        self.assertIsNone(self.drive.reason)
        self.assertFalse(self.f.positions.vehicles())

    def test_staggered_cones_seen_during_the_return_curve(self):
        cones = [(17, 0.), (24, -3.), (29, 0.)]
        def visible(t, x):
            return tuple(Hazard(u, v, .35, 0., 0., "barrier", t, confirmed=True, track_id=u)
                         for u, v in cones if u-13. <= x < u+3.)
        history = self._simulate(visible)
        self.assertGreaterEqual(sum(e["action"] == "绕行" for e in self.tr.events), 2)
        blocked = self.f.forbidden.union(shapely.MultiPoint(cones).buffer(.35))
        self.assertEqual(path_gap(history[:, 1:4], self.drive.size, blocked), len(history))

    def test_wide_site_rejoin_while_observing_and_then_yield(self):
        self._wide_site(120)
        self.assertIsNone(self.f.extension)

    def test_wide_site_revisit_after_yield_with_spare_time(self):
        self._wide_site(124)
        self.assertIsNotNone(self.f.extension)
        self.assertEqual(self.f.extension["target"], (26.77, 10.15))

    def _wide_site(self, time_limit):
        # 使用大场地的尺寸和估计车心，注入假想路障及短暂停留的移动车。
        self.msg.scene_status.time_limit = time_limit
        zone = self.static.vla_extension.regions[1]
        zone.pos_y, zone.length, zone.width = 26.1, 40., 40.
        self.drive, _ = begin_perimeter(self.static, self.msg, self.frames)
        self.f = self.drive.feedback
        self.tr = self.f.traffic
        targets = ((9.91,25.42), (12.2,.16), (24.99,21.74), (24.99,31.67), (26.77,10.15), (39.9,-.04))
        self.f.positions.guidance = lambda: targets
        arrival = None

        def visible(t, x):
            nonlocal arrival
            y = self.msg.pose_gnss.pos_y
            if self.drive.station > 22. and self.drive.reason is None:
                self.f.publish({"survey": self.drive.telemetry()})
                self.f.set_pending((targets[4], targets[0]) if self.drive.station < 175. else (targets[4],))
            if 0. < y < 21. and x > 45.:
                return (Hazard(49., 13., .35, 0., 0., "barrier", t, confirmed=True, track_id=1),)
            if y > 46. and x < 36. and arrival is None:
                arrival = t
            if arrival is not None and t-arrival < 6.:
                return (Hazard(25., 48.5, 2.5, 0., 0., "vehicle", t, True, True, 2),)
            return ()

        history = self._simulate(visible)
        self.assertEqual([e["action"] for e in self.tr.events], ["绕行", "让行", "恢复"])
        self.assertLess(history[-1, 0], time_limit-config.RESERVE_S)
        self.assertTrue(any(v["far"] for v in self.f.observations))
        blocked = self.f.forbidden.union(shapely.Point(49., 13.).buffer(.35))
        self.assertEqual(path_gap(history[:, 1:4], self.drive.size, blocked), len(history))

    def test_automatic_sweep_with_cone_parked_cars_and_moving_traffic(self):
        self._check_sweep(begin_loop)

    def test_reference_sweep_still_yields_at_old_conflict(self):
        self._check_sweep(begin_reference_sweep)

    def _check_sweep(self, start):
        zone = self.static.vla_extension.regions[1]
        zone.pos_y, zone.length, zone.width = 26.1, 40., 40.
        targets = ((9.91,25.42), (12.2,.16), (24.99,21.74), (24.99,31.67), (26.77,10.15), (39.9,-.04))
        # 首帧只看见两处候选。之后模拟从多视角逐渐确认全部车心。
        opening = [dict(center=xy, coarse=False) for xy in ((12.22,.52), (9.17,11.18))]
        with patch("patrol.locate", return_value=opening):
            self.drive, _ = start(self.static, self.msg, self.frames)
        self.f = self.drive.feedback
        self.assertEqual(self.f.plan["kind"], "sweep")
        self.tr = self.f.traffic
        self.f.positions.guidance = lambda: targets
        self.f.positions.reviewable = set(targets)
        arrival = None

        def visible(t, x):
            nonlocal arrival
            y = self.msg.pose_gnss.pos_y
            if self.drive.station > 22. and self.drive.reason is None:
                self.f.publish({"survey": self.drive.telemetry()})
                self.f.set_pending((targets[4], targets[0]) if self.drive.station < 175. else (targets[4],))
            if 15. < x < 42. and y < 0.:
                return (Hazard(34., -6., .35, 0., 0., "barrier", t, confirmed=True, track_id=1),)
            if y > 14. and x < 40. and arrival is None:
                arrival = t
            if arrival is not None and t-arrival < 6.:
                return (Hazard(28., 16.55, 2.5, 0., 0., "vehicle", t, True, True, 2),)
            return ()

        history = self._simulate(visible)
        self.assertIsNotNone(arrival)
        if start is begin_reference_sweep:
            self.assertEqual([e["action"] for e in self.tr.events], ["绕行", "让行", "恢复"])
        else:
            # 新通道和原冲突点相距较远，仍需检查来车存在的全过程。
            occupied = history[(history[:, 0] >= arrival) & (history[:, 0] < arrival+6.)]
            silver = shapely.Point(28., 16.55).buffer(2.5)
            self.assertEqual(path_gap(occupied[:, 1:4], self.f.size, silver), len(occupied))
            self.assertNotIn("让行", [e["action"] for e in self.tr.events])
        self.assertTrue(shapely.contains_xy(self.f.restricted, history[:, 1], history[:, 2]).any())
        self.assertLess(history[-1, 0], self.msg.scene_status.time_limit-config.RESERVE_S)
        body = shapely.polygons(self.f.size.corners(history[:, 1:4]))
        obstacles = shapely.MultiPoint(targets).buffer(cfg.PARKED_RADIUS_M).union(shapely.Point(34., -6.).buffer(.35))
        self.assertGreater(shapely.distance(body, obstacles).min(), cfg.BODY_MARGIN_M)

    def test_newly_visible_parked_vehicle(self):
        def visible(t, x):
            if 6. <= x <= 27.:
                return (Hazard(21., 0., cfg.PARKED_RADIUS_M, 0., 0., "parked", t,
                               confirmed=True, track_id=10),)
            return ()
        history = self._simulate(visible)
        self.assertEqual([e["action"] for e in self.tr.events], ["绕行"])
        obstacle = shapely.Point(21., 0.).buffer(cfg.PARKED_RADIUS_M)
        self.assertEqual(path_gap(history[:, 1:4], self.drive.size, obstacle), len(history))

    def test_crossing_stops_then_clears(self):
        def crossing(t, x):
            if t < 4. or t >= 16.:
                return ()
            y = max(0., 6.-2.*(t-4.))
            return (Hazard(16., y, 2.5, 0., -2. if y else 0., "vehicle", t, True, True, 3),)
        history = self._simulate(crossing)
        self.assertEqual([e["action"] for e in self.tr.events], ["让行", "恢复"])
        self.assertGreaterEqual(self.tr.events[1]["time_s"], 16.+cfg.CLEAR_HOLD_S-.001)
        halted = history[(history[:, 0] >= 10.) & (history[:, 0] < 16.)]
        self.assertLess(halted[:, 4].max(), .05)
        self.assertLess(halted[:, 1].max(), 16.-2.5-self.drive.size.length/2)

    def test_slow_down_while_classifying_stationary_vehicle(self):
        def silver(t, x):
            return ((Hazard(21., 0., 2.5, 0., 0., "vehicle", t, confirmed=True, track_id=10),)
                    if 8. <= x <= 27. else ())
        history = self._simulate(silver)
        self.assertEqual(sum(e["action"] == "绕行" for e in self.tr.events), 1)
        self.assertLess(history[:, 2].min(), -4.)
        self.assertGreater(np.hypot(history[:, 1]-21., history[:, 2]).min(), 4.)
        self.assertAlmostEqual(self.drive.arc[-1], self.f.arc[-1])

    def test_predicted_crossing_but_not_departing(self):
        self.tr.xy_yaw = (0., 0., 0.)
        self.tr.t, self.tr.speed = 1., 2.
        self.tr.items = (Hazard(6., 7., 2.5, 0., 2., "vehicle", 1., True, True),)
        self.assertFalse(self.tr._conflicts(self.f, 0.))
        self.tr.items += (Hazard(6., 7., 2.5, 0., -2., "vehicle", 1., True, True),)
        self.assertTrue(self.tr._conflicts(self.f, 0.))
        self.assertEqual(self.tr._conflicts(self.f, 0.)[0][1].vy, -2.)

    def test_crossing_does_not_release_on_stopping_or_one_missing_observation(self):
        tr = self.tr
        tr.xy_yaw = (-.15, 0., 0.)

        def command(t, x=None, y=None, vy=-2.):
            tr.t = t
            tr.items = () if x is None else (Hazard(x, y, 2.5, 0., vy, "vehicle", t, True, True, 7),)
            return tr.protect(self.f, 0., 90., 2.)

        self.assertEqual(command(0., 4.8, 6.), 0.)
        # 短时丢车后重新观测，横穿点估得更远。按瞬时冲突间距会在途中松刹。
        self.assertEqual(command(.2), 0.)
        self.assertEqual(command(.9), 0.)
        for t in (1., 1.7, 2.5):
            self.assertEqual(command(t, 7.5, 6.-2.*t), 0.)
            self.assertGreater(tr.gap, cfg.YIELD_BUFFER_M+1.)
        self.assertEqual(command(3., 7.5, 0., 0.), 0.)
        self.assertEqual(command(4., 7.5, 0., 0.), 0.)
        self.assertEqual(command(5.8, 7.5, -3.6), 0.)
        self.assertEqual(command(6.5, 7.5, -5.), 0.)
        self.assertGreater(command(7.2, 7.5, -6.4), 0.)
        self.assertEqual([e["action"] for e in tr.events], ["让行", "恢复"])
        # 已恢复后同一辆车掉头靠近，没有按编号忽略危险的冷却期。
        self.assertEqual(command(7.3, 4.8, -6., 2.), 0.)
        self.assertTrue(tr.holding)

    def test_dec22_crossing_uses_direction_after_the_bend(self):
        # 12 月 22 日满分场次的 #13。用首停点切向模拟弯道后接直线，复核日志中的稀疏观测。
        tr = self.tr
        tr.xy_yaw = (46.494, 19.406, math.radians(140.573))
        radius = cfg.TURN_RADIUS_M
        path = sample_segments(tr.xy_yaw, [((math.pi-tr.xy_yaw[2])*radius, 1./radius), (16., 0.)])
        self.f.points, self.f.arc = path[:, :3], path[:, 3]
        for t, x, y, vx, vy in ((47.332, 34.82, 33.76, 1.6, -3.16),
                               (48.348, 36.80, 30.43, 1.81, -3.41),
                               (51.030, 37.36, 22.66, .83, -3.22),
                               (52.749, 37.17, 18.93, .79, -.8)):
            tr.t = t
            h = Hazard(x, y, 2.5, vx, vy, "vehicle", t, True, True, 13)
            tr.items = (h,)
            self.assertTrue(tr._crossing_pending(self.f, 0., [(1.21, h)] if t == 47.332 else []), t)
        tr.t = 54.
        tr.items = (Hazard(37.2, 15., 2.5, 0., -3., "vehicle", tr.t, True, True, 13),)
        self.assertFalse(tr._crossing_pending(self.f, 0., []))

    def test_clear_by_arrival_but_near_occupancy_still_brakes(self):
        self.tr.xy_yaw = (-.15, 0., 0.)
        self.tr.t, self.tr.speed = 1., 2.
        def risks(x, vy):
            self.tr.items = (Hazard(x, 0., 2.5, 0., vy, "vehicle", 1., True, True, 1),)
            return self.tr._conflicts(self.f, 0.)
        self.assertFalse(risks(11., 4.))
        self.assertTrue(risks(11., 0.))
        self.assertTrue(risks(5., 4.))

    def test_yield_outside_silver_lane_only_when_arrival_times_overlap(self):
        from navigation.site import Size
        for crossing_time in (11., 15.):
            with self.subTest(crossing_time=crossing_time):
                self.setUp()
                def visible(t, x):
                    y = 2.85*(crossing_time-t)
                    if abs(y) <= 18.:
                        return (Hazard(19., y, 2.5, 0., -2.85, "vehicle", t, True, True, 7),)
                    return ()
                history = self._simulate(visible)
                cars = np.zeros((len(history), 3))
                cars[:, 0], cars[:, 1], cars[:, 2] = 19., 2.85*(crossing_time-history[:, 0]), -math.pi/2
                other = shapely.polygons(Size(4.8, 2.1).corners(cars))
                body = shapely.polygons(self.drive.size.corners(history[:, 1:4]))
                self.assertGreater(shapely.distance(body, other).min(), cfg.BODY_MARGIN_M)
                actions = [e["action"] for e in self.tr.events]
                self.assertEqual(actions, ["让行", "恢复"] if crossing_time == 11. else [])

    def test_side_obstruction_replan_after_stopping(self):
        # 车头右侧的占用挡住原有直段，可以从静止处向左绕出后再接回。
        def visible(t, x):
            return (Hazard(3.5, -4.32, 2.5, 0., 0., "vehicle", t, False, True, 3),)
        history = self._simulate(visible)
        self.assertEqual([e["action"] for e in self.tr.events], ["让行", "绕行", "恢复"])
        self.assertTrue(self.tr.events[1]["wide"])
        self.assertGreaterEqual(self.tr.events[2]["waited_s"], cfg.WAIT_REPLAN_S+cfg.CLEAR_HOLD_S)
        obstacle = shapely.Point(3.5, -4.32).buffer(2.5)
        self.assertEqual(path_gap(history[:, 1:4], self.drive.size, obstacle), len(history))

    def test_oncoming_pass_uses_free_side_and_checks_both_bodies(self):
        from navigation.site import Size
        for v in (1., 2., 3., 4.):
            with self.subTest(speed=v):
                self.setUp()
                def visible(t, x):
                    u = 31.-v*(t-3.)
                    if t >= 3. and -9. < u-x <= 21.:
                        return (Hazard(u, 0., 2.5, -v, 0., "vehicle", t, True, True, 7),)
                    return ()
                history = self._simulate(visible)
                self.assertTrue(self.tr.events[0]["oncoming"])
                self.assertLess(history[:, 2].min(), -4.)
                cars = np.zeros((len(history), 3))
                cars[:, 0] = 31.-v*np.maximum(0., history[:, 0]-3.)
                other = shapely.polygons(Size(4.8, 2.1).corners(cars))
                body = shapely.polygons(self.drive.size.corners(history[:, 1:4]))
                self.assertGreater(shapely.distance(body, other).min(), cfg.BODY_MARGIN_M)
                self.assertEqual(path_gap(history[:, 1:4], self.drive.size, self.f.forbidden), len(history))

    def test_clear_crossing_and_rear_approach_with_feedback_delay(self):
        from navigation.site import Size
        # x、y 相对首次观测的主车位置，之后银车只按世界坐标运动。
        for dx, dy, vx, vy, action in (
                (0., 10., 0., -2.8, "沿线驶离"),
                (3., 10., 0., -2.8, "右转避让"),
                (3., -10., 0., 2.8, "左转避让"),
                (-12., 0., 4., 0., "右转避让")):
            with self.subTest(approach=action, dx=dx):
                self.setUp()
                if dy < 0:
                    self.f.forbidden = self.drive.forbidden = shapely.box(1., -21., 43., -3.5)
                start = None

                def visible(t, x):
                    nonlocal start
                    if not 5. <= t < 13.:
                        return ()
                    if start is None:
                        start = x+dx
                    return (Hazard(start+vx*(t-5.), dy+vy*(t-5.), 2.5, vx, vy, "vehicle",
                                   t, True, True, 7),)

                history = self._simulate(visible)
                active = history[(history[:, 0] >= 5.) & (history[:, 0] < 13.)]
                dt = active[:, 0]-5.
                cars = np.column_stack((start+vx*dt, dy+vy*dt, np.full_like(dt, math.atan2(vy, vx))))
                other = shapely.polygons(Size(4.8, 2.1).corners(cars))
                bodies = shapely.polygons(self.drive.size.corners(active[:, 1:4]))
                self.assertGreater(shapely.distance(bodies, other).min(), cfg.BODY_MARGIN_M)
                self.assertGreater(active[:, 4].min(), 1.)
                self.assertEqual(self.tr.events[0]["action"], action)
                self.assertGreater(self.tr.events[0]["stop_risk_s"], 0.)
                self.assertEqual(path_gap(history[:, 1:4], self.drive.size, self.f.forbidden), len(history))

    def test_recheck_unsafe_hold_and_pull_away_before_crossing(self):
        def visible(t, x):
            if 1. <= t < 10.:
                if t == 1.:
                    self.tr.holding, self.tr.hold_since = True, .7
                return (Hazard(0., 12.-2.*(t-1.), 2.5, 0., -2., "vehicle", t, True, True, 7),)
            return ()
        history = self._simulate(visible)
        self.assertEqual([e["action"] for e in self.tr.events], ["沿线驶离", "恢复"])
        self.assertGreater(history[history[:, 0] == 6., 1][0], 4.)

    def test_turning_vehicle_predicts_merge_before_straight_ray(self):
        self.tr.xy_yaw, self.tr.speed = (-.15, 0., 0.), 2.
        for i in range(3):
            t = self.tr.t = i*.2
            yaw = -.22-.10*i
            self.tr.items = (Hazard(4.+3*(t-.4), 8.-1.2*(t-.4), 2.5, 3*math.cos(yaw),
                                    3*math.sin(yaw), "vehicle", t, True, True, 9),)
            self.tr.avoidance.predict(self.tr)
        self.assertFalse(self.tr._conflicts(self.f, 0.))
        self.tr.protect(self.f, 0., 90., 2.)
        self.assertGreater(self.tr.gap, 3.)
        self.assertLess(self.tr.gap, 7.)
        self.assertFalse(self.tr.holding)
        self.assertEqual(len(self.tr.avoidance.history[9]), 3)

    def test_diagonal_approach_may_still_cross_straight_ahead(self):
        # 斜视估速一度很低，不能据此从银车前方抢行。
        self.tr.xy_yaw, self.tr.speed = (-.15, 0., 0.), 2.1
        for t, x, y, vx, vy in ((0., 10., 13., -1.71, -2.06), (.25, 9.5, 12.6, -.87, -1.49)):
            self.tr.t = t
            self.tr.items = (Hazard(x, y, 2.5, vx, vy, "vehicle", t, True, True, 7),)
            self.assertEqual(self.tr.protect(self.f, 0., 65., 2.58), 0.)
            self.assertTrue(self.tr.holding)

    def test_rear_pressure_never_overrides_a_front_obstruction(self):
        for obstacle in ("路面异常", "barrier", "vehicle"):
            with self.subTest(obstacle=obstacle):
                self.setUp()
                self.tr.xy_yaw = (-.15, 0., 0.)
                self.tr.t = 5.
                self.tr.holding, self.tr.hold_since = True, 4.
                self.tr.items = (Hazard(-13., 0., 2.5, 2.3, 0., "vehicle", 5., True, True, 7),)
                if obstacle != "路面异常":
                    self.tr.items += (Hazard(3.2, 0., .4, 0., 0., obstacle, 5., confirmed=True,
                                             track_id=8),)
                command = self.tr.protect(self.f, 0., 90., 2., road_blocked=obstacle == "路面异常")
                self.assertEqual(command, 0.)
                self.assertTrue(self.tr.holding)
                self.assertIsNone(self.tr.avoidance.active)

    def test_blocked_wait_never_releases_on_time_alone(self):
        self.tr.xy_yaw = (-.15, 0., 0.)
        for t in (0., 1., 2., 12., 38.):
            self.msg.scene_status.used_time = t
            self.tr.tracker.snapshot = (Hazard(4., 0., 2.5, 0., 0., "vehicle", t, True, True, 2),)
            self.tr.scanned = t
            self.tr.observe(self.msg, {}, None)
            self.assertEqual(self.tr.protect(self.f, 0., 100.-t, 2.), 0.)
            self.assertTrue(self.tr.holding)
        self.assertNotIn("恢复", [e["action"] for e in self.tr.events])
        self.assertEqual(self.tr.events[0]["replan_blocked"], "无可行曲线")

    def test_move_finish_when_rear_car_approaches_before_park_request(self):
        from navigation.site import Size
        for during_braking in (False, True):
            with self.subTest(during_braking=during_braking):
                self.setUp()
                start = None
                def visible(t, x):
                    nonlocal start
                    if start is None and (self.drive.reason if during_braking else x > 37.):
                        start = (t, x-13.)
                    if start is None:
                        return ()
                    return (Hazard(start[1]+3.*(t-start[0]), 0., 2.5, 3., 0., "vehicle", t,
                                   True, True, 10),)
                history = self._simulate(visible)
                self.assertIsNotNone(start)
                self.assertEqual(self.tr.events[0]["action"], "更换停车点")
                self.assertLess(history[-1, 2], -3.5)
                # 到站后继续推演后车通过，不能只检查到换挡为止。
                tail = np.tile(history[-1], (90, 1))
                tail[:, 0] += np.arange(1, 91)/15
                section = np.vstack((history[history[:, 0] >= start[0]], tail))
                cars = np.zeros((len(section), 3))
                cars[:, 0] = start[1]+3.*(section[:, 0]-start[0])
                body = shapely.polygons(self.drive.size.corners(section[:, 1:4]))
                other = shapely.polygons(Size(4.8, 2.1).corners(cars))
                self.assertGreater(shapely.distance(body, other).min(), cfg.BODY_MARGIN_M)

    def test_ground_dip_brakes_immediately_and_waits_for_consistent_clear_frames(self):
        self.tr.tracker.observe = lambda *args: ()
        self.msg.main_vehicle.gear = GearMode.DRIVE
        for k in range(26):
            self.msg.scene_status.used_time = t = 1.+k/15
            score = .729 if k in (0, 1, 4) else 1.
            with patch("control.loop_drive.ground_score", return_value=score), \
                    patch("control.loop_drive.inspection_ground", return_value=score):
                cmd = self.drive.update(self.msg, self.frames)
            self.assertIsNone(self.drive.reason)
            self.assertEqual(cmd.gear, GearMode.DRIVE)
            if k <= 14:
                self.assertTrue(self.tr.holding)
                self.assertEqual(cmd.throttle, 0.)
                self.assertGreater(cmd.brake, 0.)
        self.assertGreater(cmd.throttle, 0.)
        self.assertEqual([e["action"] for e in self.tr.events], ["让行", "恢复"])

    def test_timeout_and_fault_override_wait(self):
        self.tr.tracker.observe = lambda *args: self.tr.tracker.snapshot
        self.tr.tracker.snapshot = (Hazard(3.2, 0., .4, 0., 0., "barrier", 0., confirmed=True),)
        self.drive.update(self.msg, self.frames)
        self.assertTrue(self.tr.holding)
        self.msg.scene_status.time_limit = 5.
        self.drive.update(self.msg, self.frames)
        self.assertEqual(self.drive.reason, "临近巡检时限")
        self.tr.tracker.snapshot = ()
        self.msg.scene_status.time_limit = 120.
        self.assertEqual(self.drive.update(self.msg, self.frames).throttle, 0.)

    def test_stop_request_in_grid_keeps_driving_until_tail_is_clear(self):
        # 禁停区末端在 x=24。一次将请求放在区内，一次放在车头出区、车尾仍压线时。
        for request_x in (19., 25.):
            with self.subTest(request_x=request_x):
                self.setUp()
                self.f.restricted = shapely.box(6., -5., 24., 5.)
                def visible(t, x):
                    if x > request_x:
                        self.tr.avoidance.stop_requested = True
                    return ()
                history = self._simulate(visible, early_stop=True)
                body = shapely.Polygon(self.drive.size.corners(history[-1:, 1:4])[0])
                self.assertGreater(body.distance(self.f.restricted), cfg.BODY_MARGIN_M)
                self.assertLess(history[-1, 1], 31.)
                self.assertGreater(history[(history[:, 1] > 18.) & (history[:, 1] < 26.), 4].min(), .4)
                self.assertEqual([e["action"] for e in self.tr.events], ["沿线选取停车点"])

    def test_grid_request_with_blocked_exit_does_not_lock_p(self):
        self.f.restricted = shapely.box(-6., -4., 8., 4.)
        self.msg.main_vehicle.gear = GearMode.DRIVE
        self.tr.tracker.observe = lambda *args: self.tr.tracker.snapshot
        for i in range(18):
            t = self.msg.scene_status.used_time = 115.+i/15
            self.tr.tracker.snapshot = (Hazard(3.2, 0., .4, 0., 0., "barrier", t, confirmed=True),)
            cmd = self.drive.update(self.msg, self.frames)
            self.assertEqual(cmd.gear, GearMode.DRIVE)
            self.assertGreater(cmd.brake, 0.)
            self.assertEqual(cmd.throttle, 0.)
            self.assertFalse(self.drive.settle.requested)
            self.assertIsNone(self.drive.reason)
        self.assertTrue(self.tr.avoidance.stop_requested)
        self.drive.halt("停止采集")
        self.assertEqual(self.drive.update(self.msg, self.frames).throttle, 0.)
        self.assertEqual(self.drive.reason, "停止采集")

    def test_static_unsafe_finish_is_replaced_without_any_moving_vehicle(self):
        self.f.restricted = shapely.box(40., -5., 46., 5.)
        history = self._simulate(lambda t, x: ())
        self.assertEqual(self.tr.events[0]["action"], "更换停车点")
        body = shapely.Polygon(self.drive.size.corners(history[-1:, 1:4])[0])
        self.assertGreater(body.distance(self.f.restricted), cfg.BODY_MARGIN_M)
        self.assertIsNone(self.tr.events[0]["clearance_m"])

    def test_last_check_uses_actual_body_and_not_just_the_route(self):
        # 计划终点无占用，实车横偏后左侧车身过近，仍须另选位置。
        self.f.restricted = shapely.box(42., 2.1, 47., 7.)
        self.assertTrue(path_gap(self.f.points[-1:], self.f.size, self.f.restricted, planning=True))
        self.drive.station = self.drive.limit
        self.msg.pose_gnss.pos_x = self.drive.points[-1, 0]
        self.msg.pose_gnss.pos_y = .62
        self.msg.main_vehicle.gear = GearMode.DRIVE
        self.msg.scene_status.used_time = 1.
        cmd = self.drive.update(self.msg, self.frames)
        self.assertEqual(cmd.gear, GearMode.DRIVE)
        self.assertIsNone(self.drive.reason)
        self.assertTrue(self.tr.avoidance.relocated)
        self.assertFalse(self.f.outcome()["parking"]["clear_at_last_check"])

    def test_wall_across_exit_preserves_last_reachable_stop(self):
        self.f.forbidden = self.drive.forbidden = shapely.box(44., -11., 48., 11.)
        # 在狭窄通道末端才看到封闭出口，前方不足一辆车长的余量不能用来变道。
        self.drive.station = self.drive.limit-6.
        self.tr.xy_yaw, self.tr.speed, self.tr.t = (38.85, 0., 0.), .4, 18.
        self.tr.protect(self.f, self.drive.station, 0., 1.)
        self.assertTrue(self.tr.avoidance.relocated)
        self.assertGreater(self.drive.limit, self.drive.station)
        self.assertLess(self.drive.limit, self.f.original_m)
        self.assertTrue(path_gap(self.drive.points[-1:], self.f.size, self.f.forbidden, planning=True))

    def test_late_rear_car_during_early_stop_cancels_park_request(self):
        self.msg.main_vehicle.gear = GearMode.DRIVE
        self.tr.tracker.observe = lambda *args: self.tr.tracker.snapshot
        for i in range(5):
            self.msg.scene_status.used_time = 115.+i/15
            cmd = self.drive.update(self.msg, self.frames)
            self.assertEqual(cmd.gear, GearMode.DRIVE)
            self.assertFalse(self.drive.settle.requested)
        self.assertTrue(self.tr.avoidance.park_here)
        for i in range(5, 13):
            t = self.msg.scene_status.used_time = 115.+i/15
            # 第一帧还不知道车速，之后确认是一台接近的后车。
            known = i >= 10
            self.tr.tracker.snapshot = (Hazard(-16.+2.*(t-115.), 0., 2.5, 2. if known else 0., 0.,
                                               "vehicle", t, known, known, 4),)
            cmd = self.drive.update(self.msg, self.frames)
            self.assertEqual(cmd.gear, GearMode.DRIVE)
            self.assertFalse(self.drive.settle.requested)
        self.assertFalse(self.tr.avoidance.park_here)
        self.assertTrue(any(e["action"] == "更换停车点" for e in self.tr.events))
        self.assertLess(self.drive.points[-1, 1], -3.)

    def test_extra_observation_only_with_spare_time(self):
        drive, _ = begin_perimeter(self.static, self.msg, self.frames)
        f = drive.feedback
        f.set_pending(((26., 10.),))
        f.sightings = (drive.limit-8., f.pending)
        f.speed(drive.limit-8., 10.)
        self.assertIsNone(f.extension)
        f.speed(drive.limit-7., 35.)
        self.assertIsNotNone(f.extension)
        self.assertGreater(drive.limit, f.original_m)
        self.assertLessEqual(f.extension["extra_m"], cfg.REVISIT_MAX_S*f.read_mps)
        self.assertLess(np.linalg.norm(np.diff(f.points[:, :2], axis=0), axis=1).max(), .5)

    def test_all_identified_can_end_on_a_straight(self):
        self.f.solved = True
        self.f.speed(12., 80.)
        self.assertTrue(self.f.early_end)
        self.assertAlmostEqual(self.drive.limit, 18., delta=.2)
        self.assertEqual(len(self.drive.arc), len(self.f.limits))
