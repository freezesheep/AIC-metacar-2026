import math
import unittest
from types import SimpleNamespace

from controller import Car, Gear, IntersectionController, Settings, Signal, Traffic
from demo import simulate
from geometry import PolylinePath
from metacar_runner import _junction_for, _run_scene, _signal_for, _traffic


class IntersectionTests(unittest.TestCase):
    def setUp(self):
        self.path = PolylinePath(((0.0, 0.0), (100.0, 0.0)))
        self.controller = IntersectionController(self.path, 28.0, 46.0, Settings())
        self.car = Car(24.1, 0.0, 0.0, 0.0, 4.8, 1.95)

    def tick(self, traffic=(), signal="green"):
        return self.controller.update(self.car, traffic, Signal(signal), 10.0, 0.2)

    def test_green_waits_for_entire_vehicle_and_buffer(self):
        # 只有 6.4 m，主车长 4.8 m，还需 2 m 余量。
        queue = (Traffic(5, 54.4, 0.0, 0.0, 0.0, 0.0, 4.0, 1.8),)
        for _ in range(20):
            command = self.tick(queue)
            self.assertAlmostEqual(command.exit_gap_m, 6.4)
            self.assertEqual(command.phase, "出口阻塞")
            self.assertEqual(command.throttle, 0.0)
            self.assertGreater(command.brake, 0.0)
            self.assertFalse(command.entered)

    def test_rechecks_exit_when_traffic_changes_and_ignores_adjacent_lane(self):
        adjacent = Traffic(5, 50.0, 3.5, 0.0, 0.0, 0.0, 4.6, 1.85)
        self.tick((adjacent,))
        self.tick((adjacent,))
        straddling = Traffic(6, 45.0, 0.0, 0.0, 0.0, 0.0, 4.6, 1.85)
        self.assertEqual(self.tick((adjacent, straddling)).exit_gap_m, 0.0)
        self.assertEqual(self.tick((adjacent,)).target_mps, 0.0)
        self.assertEqual(self.tick((adjacent,)).target_mps, 0.0)
        self.assertGreater(self.tick((adjacent,)).target_mps, 0.0)

    def test_red_yellow_and_missing_signal_hold(self):
        for signal in ("red", "yellow", "unknown"):
            with self.subTest(signal=signal):
                for _ in range(5):
                    command = self.tick(signal=signal)
                self.assertEqual(command.target_mps, 0.0)
                self.assertGreater(command.brake, 0.0)

    def test_waits_for_cross_traffic_even_with_clear_exit(self):
        crossing = Traffic(9, 36.0, -10.0, math.pi / 2, 0.0, 2.0, 4.5, 1.9)
        command = self.tick((crossing,))
        self.assertEqual(command.conflict_id, 9)
        self.assertEqual(command.phase, "等待横向车流")

    def test_green_time_is_measured_to_the_stop_line(self):
        # 闯红灯判定只看车头是否在绿灯期间越过停止线；不能要求绿灯覆盖
        # 停止线后整个路口，否则 10 s 绿灯会被 9 s 以上的估计一直卡住。
        controller = IntersectionController(self.path, 28.0, 68.0, Settings())
        for index in range(8):
            command = controller.update(self.car, (), Signal("green", 1.0, "0"), index * 0.1, 0.1)
        self.assertEqual(command.phase, "绿灯剩余时间不足")
        self.assertEqual(command.throttle, 0.0)
        self.assertLess(command.signal_crossing_time_s, 4.0)
        command = controller.update(self.car, (), Signal("green", 4.0, "0"), 0.8, 0.1)
        self.assertGreater(command.target_mps, 0.0)

    def test_preparing_drive_during_red_keeps_fixed_brake_and_zero_throttle(self):
        brake = self.controller.settings.final_stop_brake
        t = 0.0
        for _ in range(10):
            t += 0.05
            car = Car(24.1, 0.0, 0.0, 0.0, 4.8, 1.95, Gear.DRIVE, brake)
            command = self.controller.update(car, (), Signal("red", 3.0, "0"), t, 0.05)
        self.assertEqual(command.gear, Gear.PARK)
        for gear in (Gear.PARK, Gear.DRIVE, Gear.DRIVE, Gear.DRIVE, Gear.DRIVE, Gear.DRIVE):
            t += 0.05
            car = Car(24.1, 0.0, 0.0, 0.0, 4.8, 1.95, gear, brake)
            command = self.controller.update(car, (), Signal("red", 0.6, "0"), t, 0.05)
            self.assertEqual(command.gear, Gear.DRIVE)
            self.assertEqual(command.throttle, 0.0)
            self.assertEqual(command.brake, brake)

    def test_after_entry_finishes_crossing_on_red(self):
        for _ in range(3):
            self.tick()
        self.car = Car(26.0, 0.0, 0.0, 1.0, 4.8, 1.95)
        self.assertTrue(self.tick().entered)
        after = self.tick(signal="red")
        self.assertEqual(after.phase, "通过路口")
        self.assertGreater(after.target_mps, 0.0)
        self.assertFalse(after.signal_violation)

    def test_after_entry_brakes_for_imminent_cross_traffic(self):
        self.car = Car(31.0, 0.0, 0.0, 2.0, 4.8, 1.95)
        crossing = Traffic(8, 35.5, -4.8, math.pi / 2, 0.0, 2.5, 4.5, 1.9)
        command = self.tick((crossing,))
        self.assertTrue(command.entered)
        self.assertEqual(command.phase, "路口紧急制动")
        self.assertEqual(command.target_mps, 0.0)

    def test_permanent_queue_keeps_car_out_of_intersection(self):
        result = simulate(Settings(time_limit_s=35.0), 0.0, math.inf)
        self.assertIsNotNone(result.green_wait_front_m)
        self.assertIsNone(result.entry_s)
        self.assertFalse(result.collision)
        self.assertTrue(result.parked)

    def test_waiting_brake_does_not_drop_with_noisy_speed_feedback(self):
        commands = []
        for index in range(60):
            speed = (0.137, 0.019, 0.108)[index % 3]
            car = Car(24.06, 0.0, 0.0, speed, 4.8, 1.95)
            commands.append(self.controller.update(car, (), Signal(), index / 30, 1 / 30))
        for command in commands[20:]:
            self.assertTrue(command.holding)
            self.assertEqual(command.position_speed_mps, 0.0)
            self.assertEqual(command.throttle, 0.0)
        self.assertTrue(all(command.fixed_stop and command.brake == self.controller.settings.final_stop_brake
                            for command in commands))

    def test_final_stop_approach_does_not_reapply_throttle(self):
        self.controller.drive.pedal = 0.006
        self.controller.drive.last_speed = 0.4
        self.controller.drive.accel_filtered = -4.0
        car = Car(24.01, 0.0, 0.0, 0.238, 4.8, 1.95)
        command = self.controller.update(car, (), Signal(), 9.529, 1 / 30)
        self.assertFalse(command.holding)
        self.assertEqual(command.throttle, 0.0)
        self.assertTrue(command.fixed_stop)
        self.assertEqual(command.brake, self.controller.settings.final_stop_brake)
        # 越过入口速度阈值的一次车速回显跳动，也不能解除已经锁定的制动。
        noisy = Car(24.02, 0.0, 0.0, 0.43, 4.8, 1.95)
        next_command = self.controller.update(noisy, (), Signal(), 9.529 + 1 / 30, 1 / 30)
        self.assertEqual(next_command.brake, command.brake)

    def test_position_must_be_quiet_even_if_speed_echo_reads_zero(self):
        for i in range(30):
            t = i * 0.05
            car = Car(23.95 + 0.06 * t, 0.0, 0.0, 0.0, 4.8, 1.95, Gear.DRIVE, 0.22)
            command = self.controller.update(car, (), Signal("red"), t, 0.05)
            self.assertEqual(command.gear, Gear.DRIVE)

    def test_park_and_release_wait_for_gear_and_brake_feedback(self):
        t = 0.0
        fixed_brake = self.controller.settings.final_stop_brake

        def frame(signal, gear, brake, speed=0.018):
            nonlocal t
            t += 0.05
            car = Car(24.1, 0.0, 0.0, speed, 4.8, 1.95, gear, brake)
            return self.controller.update(car, (), Signal(signal), t, 0.05)

        for _ in range(12):
            command = frame("red", Gear.DRIVE, fixed_brake, speed=0.13)
            self.assertEqual(command.gear, Gear.DRIVE)
            self.assertEqual(command.brake, fixed_brake)
        switched = frame("red", Gear.DRIVE, fixed_brake)
        self.assertEqual(switched.gear, Gear.PARK)
        self.assertEqual(switched.brake, fixed_brake)
        for _ in range(15):
            command = frame("green", Gear.DRIVE, fixed_brake)
            self.assertEqual(command.gear, Gear.PARK)
            self.assertEqual(command.throttle, 0.0)
            self.assertEqual(command.brake, fixed_brake)
        for _ in range(5):
            command = frame("green", Gear.PARK, 1.0)
            self.assertEqual(command.gear, Gear.DRIVE)
            self.assertEqual(command.brake, fixed_brake)
            self.assertEqual(command.throttle, 0.0)
        for _ in range(3):
            command = frame("green", Gear.DRIVE, fixed_brake)
            self.assertEqual(command.brake, fixed_brake)
        for _ in range(12):
            command = frame("green", Gear.DRIVE, 0.05)
            self.assertEqual(command.throttle, 0.0)
        self.assertEqual(command.brake, 0.0)
        self.assertEqual(frame("green", Gear.DRIVE, 0.0).throttle, 0.0)
        self.assertGreater(frame("green", Gear.DRIVE, 0.0).throttle, 0.0)


def point(x, y):
    return SimpleNamespace(x=x, y=y)


def road(road_id, start, end, stop=()):
    lane = SimpleNamespace(path_points=(point(*start), point(*end)))
    return SimpleNamespace(id=road_id, lanes=(lane,), stop_line=stop)


def light(road_id, x, y, state):
    return SimpleNamespace(id=road_id, road_id=road_id, position=point(x, y),
                           straight_state=state, straight_remaining_time=20.0)


class MetaCarGeometryTests(unittest.TestCase):
    def setUp(self):
        self.path = PolylinePath(((0.0, 0.0), (100.0, 0.0)))
        self.roads = (
            road("entry", (0, 0), (28, 0), (point(28, -4), point(28, 4))),
            road("cross", (33, -10), (33, 10), (point(30, -4), point(36, -4))),
            road("exit", (46, 0), (100, 0)),
        )
        group = SimpleNamespace(traffic_lights=(light("cross", 28, 1, "green"),
                                                light("entry", 32, 2, "red")))
        self.message = SimpleNamespace(traffic_light_groups=(group,))

    def test_locates_stop_exit_and_the_correct_traffic_light(self):
        junction = _junction_for(self.path, self.roads, self.message, 22.0)
        self.assertEqual((junction.stop_line, junction.exit_line), (28.0, 46.0))
        signal = _signal_for(self.message, self.path, junction)
        self.assertEqual((signal.light_id, signal.color), ("entry", "red"))

    def test_exit_mounted_light_over_30_m_from_stop_line_follows_route(self):
        approach = road("0", (0, 0), (19, 0), (point(19, -5), point(19, 5)))
        approach.successor_ids = ["1", "3"]
        roads = (
            approach,
            road("1", (59, 0), (100, 0)),
            road("3", (30, -8), (30, -100)),
            road("4", (19, 5), (-100, 5)),
        )
        own = light("1", 59, 4, "green")
        group = SimpleNamespace(traffic_lights=(light("3", 30, 5, "red"),
                                                light("4", 19, 5, "red"), own))
        message = SimpleNamespace(traffic_light_groups=(group,))
        junction = _junction_for(self.path, roads, message, 22.0)
        self.assertEqual((junction.stop_line, junction.exit_line, junction.exit_road_id), (19.0, 59.0, "1"))
        self.assertEqual(_signal_for(message, self.path, junction).color, "green")
        own.straight_state = "red"
        group.traffic_lights[0].straight_state = "green"
        self.assertEqual(_signal_for(message, self.path, junction).color, "red")
        group.traffic_lights = group.traffic_lights[:2]
        self.assertEqual(_signal_for(message, self.path, junction).color, "unknown")

    def test_missing_exit_falls_back_and_missing_junction_fails_closed(self):
        junction = _junction_for(self.path, self.roads[:2], self.message, 22.0)
        self.assertEqual(junction.exit_line, 50.0)
        with self.assertRaises(ValueError):
            _junction_for(self.path, (), self.message, 22.0)

    def test_signal_arm_does_not_count_as_ground_traffic_but_car_does(self):
        try:
            from metacar.models import ObstacleType
        except ImportError:
            self.skipTest("此测试使用 MetaCar SDK 障碍物类型。")

        def obstacle(obj_id, kind, x, y, length, width, height):
            return SimpleNamespace(id=obj_id, type=kind, pos_x=x, pos_y=y, ori_z=0.0,
                                   vel_x=0.0, vel_y=0.0, length=length, width=width, height=height)

        lamp = light("exit", 46.22, -4.08, "green")
        arm = obstacle(1, ObstacleType.STATIC, 46.22, -4.08, 0.42, 10.62, 10.62)
        cone = obstacle(2, ObstacleType.STATIC, 51.12, 2.75, 0.64, 0.64, 0.83)
        queue = obstacle(3, ObstacleType.CAR, 52.0, 0.0, 4.0, 1.69, 1.49)
        message = SimpleNamespace(main_vehicle=SimpleNamespace(id=0), obstacles=(arm, cone, queue),
                                  traffic_light_groups=(SimpleNamespace(traffic_lights=(lamp,)),))
        traffic = _traffic(message)
        self.assertEqual([obj.width for obj in traffic], [0.42, 0.64, 1.69])
        controller = IntersectionController(self.path, 28.0, 46.0, Settings())
        command = controller.update(Car(24.1, 0.0, 0.0, 0.0, 4.814, 2.18), traffic,
                                    Signal("green"), 0.0, 0.03)
        self.assertEqual(command.exit_gap_m, 4.0)
        self.assertEqual(command.exit_blocker.id, 3)
        self.assertEqual(command.phase, "出口阻塞")

    def test_runner_parks_then_releases_and_sends_control_for_duplicate_frames(self):
        try:
            from metacar import GearMode, VehicleControl
            from metacar.models import ObstacleType
        except ImportError:
            self.skipTest("此测试使用 MetaCar SDK 控制消息。")
        group = SimpleNamespace(traffic_lights=(light("entry", 32, 2, "green"),))
        static = SimpleNamespace(
            route=(point(0, 0), point(100, 0)), roads=self.roads,
            sub_scenes=(SimpleNamespace(name="绿灯禁行", start_point=point(0, 0), end_point=point(100, 0)),),
        )
        scene = SimpleNamespace(sub_scene_name="绿灯禁行", used_time=0.0, end_point=None)
        pose = SimpleNamespace(pos_x=24.1, pos_y=0.0, ori_z=0.0)
        ego = SimpleNamespace(id=1, gear=GearMode.DRIVE, speed=0.0,
                              length=4.8, width=1.95, throttle=0.0, brake=0.0)
        other = SimpleNamespace(id=2, type=ObstacleType.CAR, pos_x=50.0, pos_y=0.0,
                                ori_z=0.0, vel_x=0.0, vel_y=0.0, length=4.6, width=1.85)
        message = SimpleNamespace(scene_status=scene, pose_gnss=pose, main_vehicle=ego,
                                  trajectory=(), obstacles=(other,), traffic_light_groups=(group,))
        sent = []

        def frames():
            timestamps = (0.0, 0.1, 0.1, *(i / 10 for i in range(2, 31)))
            for timestamp in timestamps:
                scene.used_time = timestamp
                if sent:
                    previous = sent[-1]
                    ego.gear = previous.gear
                    ego.brake = 1.0 if ego.gear is GearMode.PARKING else previous.brake
                if timestamp >= 1.4:
                    message.obstacles = ()
                yield message, None

        api = SimpleNamespace(connect=lambda: None, get_scene_static_data=lambda: static,
                              main_loop=frames, set_vehicle_control=sent.append)
        code = _run_scene(api, GearMode, VehicleControl, Settings(), 22.0, 0.5)
        self.assertEqual(code, 1)
        self.assertEqual(len(sent), 32)
        self.assertEqual(sent[1].brake, sent[2].brake)
        first_park = next(i for i, item in enumerate(sent) if item.gear is GearMode.PARKING)
        first_drive = next(i for i in range(first_park + 1, len(sent)) if sent[i].gear is GearMode.DRIVE)
        self.assertTrue(all(item.throttle == 0.0 and item.brake > 0.0 for item in sent[:first_drive + 1]))
        self.assertTrue(any(item.throttle > 0.0 for item in sent[first_drive + 1:]))


if __name__ == "__main__":
    unittest.main()
