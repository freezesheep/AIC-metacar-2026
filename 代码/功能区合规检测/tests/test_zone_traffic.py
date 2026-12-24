"""合成交通回归，检查临时让行、恢复、停车保护与动态观测归属。"""
import math
import unittest
from types import SimpleNamespace

from metacar import GearMode, VehicleControl

from .test_zone_approach import AREA
from .test_zone_patrol import Sim
from .test_zone_tracking import car
from zone_drive import REPLAN_LIMIT, PatrolDrive
from zone_route import RouteTracker
from zone_traffic import CAUTION_MPS, HISTORY_MPS, EntryCrossing, Traffic, conflict, MAX_WAIT_S
from zone_tracking import ObstacleTracker


def moving(x, y, vx, vy, key="S1"):
    return dict(id=key, state="moving", xy=[x, y], velocity=[vx, vy], predicted=False)


class TrafficTests(unittest.TestCase):
    def setUp(self):
        self.car = SimpleNamespace(speed=2., length=4.8, width=2.18)
        self.planner = RouteTracker([(0., 0.), (30., 0.)])
        self.pose = (0., 0., 0.)
        self.traffic = Traffic()

    def step(self, t, *objects, changed=None, clipped=(), frames=()):
        v = SimpleNamespace(moving=objects, clipped=clipped, fresh_s=t, visible_frames=frames,
                            changed_s=t if changed is None else changed)
        self.traffic.update(t, self.pose, self.planner, self.car, v)
        return self.traffic.waiting

    def test_both_directions_and_rear(self):
        for sign in (-1, 1):
            self.assertIsNotNone(conflict(moving(6., sign*12., 0., -sign*6.),
                                          self.pose, self.planner, self.car))
            for obj in (moving(-6., sign*12., 0., -sign*6.), moving(3., sign*8., 0., sign*5.),
                        moving(3., sign*9., 6., 0.)):
                self.assertIsNone(conflict(obj, self.pose, self.planner, self.car))

    def test_overtaking_car_clears_but_cut_in_still_yields(self):
        for sign in (-1, 1):
            # 第二个掉头段旁的快车已经同向超越，只有正在往主车切入才需让行。
            self.assertIsNone(conflict(moving(2., sign*4.73, 5.68, 0.),
                                       self.pose, self.planner, self.car))
            self.assertIsNotNone(conflict(moving(2., sign*4.73, 5.68, -sign*3.),
                                          self.pose, self.planner, self.car))
        self.assertIsNotNone(conflict(moving(2., 1.5, 5.68, 0.), self.pose, self.planner, self.car))

    def test_approach_history_does_not_hold_car_inside_turn(self):
        self.planner = RouteTracker([(0., 0.), (10., 0.), (10., 10.), (0., 10.)])
        self.step(1., moving(-6., 17., 5., 0.))
        self.assertTrue(self.traffic.cautious)
        self.planner.progress_m = 9.
        self.pose = (9., 0., 0.)
        self.step(6.)
        self.assertFalse(self.traffic.cautious)
        self.planner.progress_m = 12.
        self.pose = (10., 2., -90.)
        self.assertFalse(self.step(8., moving(10., -7., 0., 6.)))
        self.assertFalse(self.traffic.cautious)
        self.assertTrue(self.step(8.2, moving(10., -6., 0., 6.), moving(22., 8., -6., 0., "S2")))

    def test_no_early_resume_on_gap_or_second_vehicle(self):
        self.assertTrue(self.step(0., moving(6., -14., 0., 5.)))
        self.assertTrue(self.step(1.5))
        self.assertTrue(self.step(2.8, moving(6., 8., 0., -5., "S2")))
        self.assertTrue(self.step(4.4, clipped=(90,)))
        self.assertTrue(self.step(4.9))
        self.assertTrue(self.step(5.5, changed=4.4))
        self.assertFalse(self.step(5.7))
        self.assertEqual([e["action"] for e in self.traffic.events], ["让行", "恢复"])

    def test_history_only_recovery_requires_clear_fresh_views(self):
        self.planner = RouteTracker([(0., 0.), (10., 0.), (10., 10.)])
        self.step(1., moving(-6., 17., 5., 0.))
        self.assertEqual(self.traffic.caution_mps, CAUTION_MPS)
        self.step(6.)
        self.assertTrue(self.traffic.cautious)
        self.assertEqual(self.traffic.caution_mps, HISTORY_MPS)
        self.step(6.2, changed=5.5)
        self.assertEqual(self.traffic.caution_mps, CAUTION_MPS)
        self.step(6.4, clipped=(90,))
        self.assertEqual(self.traffic.caution_mps, CAUTION_MPS)
        self.assertTrue(self.step(6.6, moving(6., -8., 0., 5.)))
        self.assertEqual(self.traffic.caution_mps, CAUTION_MPS)

    def test_timeout_does_not_force_release(self):
        self.assertTrue(self.step(0., clipped=(0,)))
        with self.assertRaises(ValueError):
            self.step(MAX_WAIT_S, clipped=(0,))
        self.assertTrue(self.traffic.waiting)

    def test_frozen_side_view_is_not_cleared_by_front_camera(self):
        car_at_side = dict(moving(5., 8., 0., -6.), frames=["side"])
        self.assertTrue(self.step(0., car_at_side, frames=["side", "front"]))
        self.assertTrue(self.step(5., frames=["side", "new-front"]))
        self.assertFalse(self.step(5.5, frames=["new-side", "new-front"]))

    def test_distant_vehicle_waits_before_bend(self):
        self.planner = RouteTracker([(0., 0.), (9., 0.), (13., 4.)])
        obj = dict(moving(-6., 19., 6., 0.), distant=True)
        self.assertFalse(self.step(0., dict(obj, xy=[-6., -19.])))
        self.assertTrue(self.step(0., obj))
        self.assertTrue(self.step(2.2))
        self.assertTrue(self.step(3., moving(8., 14., 0., -6., "S2")))
        self.assertTrue(self.step(5.4, moving(8., -.4, 0., -6., "S2")))
        self.assertFalse(self.step(6.6))

    def test_entry_wait_survives_braking_lost_frames_and_camera_handoff(self):
        marker = dict(kind="水马", xy=[10.6, 2.6], votes=4)
        self.traffic.entry = EntryCrossing.locate(self.planner, [marker])
        self.planner.progress_m = 11.
        self.pose = (11., 0., 0.)
        self.assertTrue(self.step(0.))
        self.car.speed = 0.
        self.pose = (11.4, 0., 0.)
        self.assertTrue(self.step(2.))  # 速度降为零也不能松刹
        self.assertTrue(self.step(3., moving(18.6, -8., 0., 6.)))
        self.assertTrue(self.step(5.1, dict(moving(18.6, 5., 0., 6.), predicted=True)))
        self.assertTrue(self.step(5.2, moving(28., 6., 0., 6.)))  # 其他通道
        self.assertFalse(self.traffic.entry.passed)
        self.assertTrue(self.step(5.4, moving(18.6, 6., 0., 6., "S2")))
        self.assertTrue(self.traffic.entry.passed)
        self.assertTrue(self.step(6.5, changed=5.2))
        self.assertFalse(self.step(6.6))
        self.assertEqual([e["action"] for e in self.traffic.events], ["让行", "恢复"])

    def test_entry_gate_uses_road_axis_and_confirmed_side_marker(self):
        path = RouteTracker([(3., 20.), (3., -15.)])
        marker = dict(kind="水马", xy=[5.6, 9.4], votes=3)
        for change in (dict(kind="锥桶"), dict(xy=(3., 9.4)), dict(votes=2), dict(xy=(5.6, -2.))):
            self.assertIsNone(EntryCrossing.locate(path, [dict(marker, **change)]))
        gate = EntryCrossing.locate(path, [marker])
        self.assertIsNotNone(gate)
        self.assertFalse(gate.hold(0., (3., 15., 90.), self.car, []))
        pose = (3., 8.2, 90.)
        self.assertTrue(gate.hold(3., pose, self.car, [moving(10., 1.4, -6., 0.)]))
        self.assertFalse(gate.hold(5., pose, self.car, [moving(-2., 1.4, -6., 0.)]))
        path.progress_m = 15.
        self.assertIsNone(EntryCrossing.locate(path, [marker]))

    def test_full_control_wait_and_release(self):
        for halt in (False, True):
            sim = Sim()
            drive = PatrolDrive(AREA, [], sim.state())
            wait, stopped, resumed = False, False, False
            for i in range(250):
                t = (i-60)/15
                visible = 0 <= t <= 4.2
                v = drive.vision
                v.moving = [moving(16., -16.+6.*t, 0., 6.)] if visible else []
                v.changed_s = v.fresh_s = sim.t
                v.update = lambda *_: None
                cmd = drive.update(sim.state(), sim.frames, halt=halt and stopped)
                if drive.failed:
                    self.assertTrue(halt and stopped, drive.reason)
                    self.assertEqual(cmd.throttle, 0.)
                    self.assertTrue(cmd.brake)
                    break
                if drive.traffic.waiting:
                    self.assertEqual(cmd.gear, GearMode.DRIVE)
                    self.assertFalse(cmd.throttle)
                    self.assertGreater(cmd.brake, 0.)
                    self.assertFalse(drive.done)
                    self.assertIsNone(drive.reason)
                    wait = True
                    stopped |= sim.v < .1
                elif wait and sim.v > 1.:
                    self.assertGreater(t, 2.)
                    resumed = True
                    break
                sim.advance(cmd)
            self.assertTrue(wait and stopped)
            self.assertEqual(resumed, not halt)

    def test_fixed_detour_and_insufficient_room(self):
        for distance in (5., 30.):
            sim = Sim()
            drive = PatrolDrive(AREA, [], sim.state())
            point = [sim.x-distance, sim.y]
            drive.vision.fixed = [dict(id="F1", kind="水马", xy=point)]
            first = drive.update(sim.state(), sim.frames)
            if distance < 8:
                self.assertTrue(drive.failed)
                self.assertEqual(first.throttle, 0.)
                self.assertEqual(first.gear, GearMode.PARKING)
            else:
                self.assertFalse(drive.failed, drive.reason)
                self.assertTrue(drive.detours)
                self.assertGreater(min(math.dist(p, point) for p in drive.points), 2.4)

    def test_detour_brakes_then_uses_new_views_and_current_parking_positions(self):
        for mode in ("通畅", "让行后通畅", "仍被阻挡", "冻结", "停止请求"):
            with self.subTest(mode=mode):
                sim = Sim((20., 0., 180.))
                sim.gear, sim.v = GearMode.DRIVE.value, 1.2
                sim.queue = [VehicleControl(gear=GearMode.DRIVE)]
                sim.frozen = mode == "冻结"
                drive = PatrolDrive(AREA, [], sim.state())
                drive.points = [(20.-i*.4, 0.) for i in range(101)]
                drive.planner = RouteTracker(drive.points)
                drive.first_straight = False
                drive.vision.fixed = [dict(id="F1", kind="水马", xy=(0., 0.))]
                targets = [((0., y), None) for y in (-3., 3.)]
                stopped = False
                for i in range(120):
                    if mode == "让行后通畅":
                        drive.vision.update = lambda *_: None
                        drive.vision.fresh_s = drive.vision.changed_s = sim.t
                        drive.vision.clipped = {0} if i < 75 else set()
                    if i == 12 and mode in ("通畅", "让行后通畅", "冻结"):
                        targets = []
                    cmd = drive.update(sim.state(), sim.frames, targets, halt=i == 6 and mode == "停止请求")
                    if drive.phase == "绕行复核" or drive.traffic.waiting:
                        stopped |= sim.v <= .1
                        self.assertEqual(cmd.gear, GearMode.DRIVE)
                        self.assertGreater(cmd.brake, 0.)
                        self.assertEqual((cmd.throttle, drive.target), (0., 0.))
                        self.assertTrue(drive.dense)
                    if drive.done or (stopped and sim.v > .8):
                        break
                    sim.advance(cmd)
                self.assertTrue(stopped)
                if mode in ("通畅", "让行后通畅"):
                    self.assertFalse(drive.failed)
                    self.assertIsNone(drive.replan_start)
                    self.assertGreater(sim.v, .8)
                    self.assertEqual(len(drive.detours), 1)
                    self.assertEqual(drive.traffic.events[-1]["action"], "绕行复核通过")
                else:
                    self.assertTrue(drive.failed and drive.done)
                    self.assertEqual(sim.gear, GearMode.PARKING.value)
                    self.assertEqual(drive.replan_attempts, REPLAN_LIMIT if mode == "仍被阻挡" else 0)

    def test_confirmed_traffic_replans_before_next_rescan(self):
        sim = Sim()
        drive = PatrolDrive(AREA, [], sim.state())
        msg = sim.state()
        drive.vision.tracker.tracks = [dict(state="uncertain", points=[])]
        drive._plan(msg, {}, [])
        self.assertFalse(drive.shared)
        original = drive.planner.length_m
        drive.vision.tracker.tracks[0]["state"] = "moving"
        drive._plan(msg, {}, [])
        self.assertTrue(drive.shared)
        self.assertLess(drive.planner.length_m, original)
        drive.vision.tracker.tracks.clear()
        drive.track["progress_m"] = 1.
        drive._plan(msg, {}, [((17., 1.), None)])
        self.assertTrue(drive.revisions[-1]["shared"])
        self.assertLess(drive.planner.length_m, original)

    def test_only_exclude_consistent_early_sightings(self):
        tr = ObstacleTracker()
        for i in range(3):
            tr.update(1.+.3*i, [car(1.+.3*i, 1.5*i)])
        rows = [dict(time_s=t, xy=(5*(t-1), 0.), camera_id="1", vehicle_type="小轿车")
                for t in (.4, .7)]
        self.assertTrue(tr.leading_fragment(rows))
        for extra in (dict(camera_id="2"), dict(sticker_id="C-03"), dict(tags=[[1, 2, 3, 4]]),
                      dict(vehicle_type="三轮车"), dict(xy=(-3., 0.)), dict(xy=(-6., 0.))):
            self.assertFalse(tr.leading_fragment([rows[0], dict(rows[1], **extra)]))
