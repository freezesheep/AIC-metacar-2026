import math
import unittest
from dataclasses import replace

from controller import ParkingController, Settings
from demo import scene, simulate
from geometry import PolylinePath
from longitudinal import Gear, Sample
from planner import Box, Car, Lane, Pose, build_reverse, clear, fits, local, make_plan, parked_pose
from simulation import Plant


def training_layout():
    start = Pose(-6.35, 35.0, -math.pi / 2)
    slot = Box(-1, -10.09, -2.84, start.yaw, 5.5, 2.5, 3.5)
    obstacles = (Box(1, -9.78, -8.97, start.yaw, 4.0, 1.69),
                 Box(2, -9.78, 3.79, start.yaw, 4.0, 1.81))
    borders = tuple((kind, ((x, 60.0), (x, -60.0))) for kind, x in
                    (("MIDDLE_LINE", -4.32), ("DASH_LINE", -8.22), ("SIDE_LINE", -11.99)))
    lane = Lane(PolylinePath(((-6.27, 60.0), (-6.27, -60.0))), borders, (), (0.0, 0.0))
    return Car(4.81, 2.18, 2.70, 0.70, rear_axle_offset=1.35), lane, slot, obstacles, start


class ParkingTest(unittest.TestCase):
    def test_complete_closed_loop_both_sides_and_grades(self):
        for grade in (-15, 15):
            for side in (-1, 1):
                with self.subTest(grade=grade, side=side):
                    result = simulate(Settings(), grade, side)
                    self.assertTrue(result.passed, result)
                    self.assertEqual(result.gears, (Gear.D, Gear.R, Gear.P))
                    self.assertEqual(result.slot_id, 2)
                    self.assertLess(result.t, 60.0)

    def test_no_stop_line_and_longer_steering_delay(self):
        for stop_line, lag, dt in ((False, 0.32, 0.04), (True, 0.52, 0.04), (True, 0.42, 0.05)):
            with self.subTest(stop_line=stop_line, lag=lag, dt=dt):
                result = simulate(Settings(), -15, 1, stop_line=stop_line, steer_lag=lag, dt=dt)
                self.assertTrue(result.passed, result)

    def test_single_reverse_with_short_steering_delay(self):
        result = simulate(Settings(), 15, 1, steer_lag=0.20)
        self.assertTrue(result.passed, result)
        self.assertEqual(result.gears, (Gear.D, Gear.R, Gear.P))

    def test_stop_line_target_sweep_and_terminal_orientation(self):
        car, lane, slots, parked = scene(15, 1)
        plan = make_plan(Pose(-18.0, 0.07, 0.012), car, (lane,), slots, parked, slots[0].xy)
        self.assertEqual(plan.slot.id, 2)
        self.assertEqual(plan.stop_source, "道路停止线")
        self.assertAlmostEqual(plan.line_station - plan.stop_station, car.length / 2 + 0.25)
        track = plan.reverse_preview
        self.assertTrue(all(clear(p.pose(True), car, parked, plan.borders) for p in track.points))
        last = track.points[-1].pose(True)
        self.assertTrue(fits(last, car, plan.slot))
        self.assertAlmostEqual(math.remainder(last.yaw - plan.slot.yaw, math.tau), 0.0)
        self.assertLess(max(abs(p.curvature) for p in track.points), car.curvature_limit)

    def test_blocked_slots_and_early_stop_line(self):
        car, lane, slots, parked = scene(15, 1)
        start = Pose(-18.0, 0.0, 0.0)
        full = (*parked, Box(66, *slots[1].xy, slots[1].yaw, 4.30, 1.90))
        with self.assertRaisesRegex(ValueError, "安全驶入"):
            make_plan(start, car, (lane,), slots, full)
        early = replace(lane, stop_lines=(((1.0, -2.0), (1.0, 2.0)),))
        with self.assertRaisesRegex(ValueError, "安全驶入"):
            make_plan(start, car, (early,), slots, parked)

    def test_training_map_narrow_slot_can_complete_with_one_reverse(self):
        # 训练端回放的车道和障碍尺寸，静态数据没有给停止线。
        car, lane, slot, obstacles, start = training_layout()
        plan = make_plan(start, car, (lane,), (slot,), obstacles, slot.xy)
        track = plan.reverse_preview
        reverse_end = track.body_pose(track.points[-1], car, True)
        self.assertTrue(fits(reverse_end, car, slot))
        self.assertTrue(all(clear(track.body_pose(point, car, True), car, obstacles, plan.borders)
                            for point in track.points))
        # 实跑失败的位置从原车道中心起倒，车头外摆会扫到中线。
        old_stage = Pose(-6.270, -9.300, start.yaw)
        with self.assertRaises(ValueError):
            build_reverse(old_stage, slot, car, obstacles, plan.borders)
        # 同一帧的实测位姿应触发标线保护。
        self.assertFalse(clear(Pose(-6.030, -7.561, math.radians(-73.94)), car, obstacles, plan.borders))
        controller = ParkingController(plan, car, Settings(time_limit_s=60.0))
        plant = Plant(lane.gradient, *start.xy, start.yaw, steering_lag_s=0.32, noise_mps=0.019,
                      wheelbase_m=car.wheelbase, max_wheel_angle_rad=car.wheel_angle,
                      breakaway_effort_mps2=1.40, rear_axle_offset_m=car.rear_axle_offset)
        dt = 0.04
        peak_accel, reverse_seen = 0.0, False
        for index in range(round(60.0 / dt)):
            plant.gradient = (0.0, -0.163 if plant.y < 20.2 else 0.0)
            z = max(0.0, 20.2 - plant.y) * 0.163 - 0.041
            command = controller.update(replace(plant.report(index * dt), z=z), obstacles)
            reverse_seen = reverse_seen or command.pedals.gear is Gear.R
            if reverse_seen:
                self.assertIn(command.pedals.gear, (Gear.R, Gear.P))
            self.assertTrue(command.pedals.throttle * command.pedals.brake == 0.0
                            or command.pedals.phase == "坡道起步叠加")
            self.assertIsNone(controller.fault)
            if controller.completed:
                break
            plant.step(command.pedals, dt, command.steering)
            peak_accel = max(peak_accel, abs(plant.accel))
            self.assertTrue(clear(Pose(plant.x, plant.y, plant.yaw), car, obstacles, plan.borders))
        self.assertTrue(controller.completed)
        self.assertTrue(reverse_seen)
        self.assertLessEqual(peak_accel, 5.0)
        self.assertGreaterEqual(command.pedals.held_s, 5.0)
        self.assertEqual(plant.gear, Gear.P)
        self.assertTrue(fits(Pose(plant.x, plant.y, plant.yaw), car, slot))

    def test_slowing_on_uphill_can_stop_short_and_reverse(self):
        car, lane, slot, obstacles, start = training_layout()
        grade = (0, -math.tan(math.radians(10.32)))
        lane = replace(lane, gradient=grade)
        plan = make_plan(start, car, (lane,), (slot,), obstacles, slot.xy)
        controller = ParkingController(plan, car, Settings(time_limit_s=60.0))
        # 保留实跑的末段低速和剩余距离，从为车头外摆留出空间的停位点附近复现。
        stage = plan.approach.points[-1]
        plant = Plant(grade, stage.x, stage.y + 0.52, -math.pi / 2, speed=0.043, pedal_lag_s=0.15,
                      brake=0.0, throttle=0.0138, wheelbase_m=car.wheelbase,
                      max_wheel_angle_rad=car.wheel_angle, breakaway_effort_mps2=1.40,
                      rear_axle_offset_m=car.rear_axle_offset)
        commands = []
        dt = 0.04
        for index in range(round((60.0 - 19.16) / dt)):
            command = controller.update(plant.report(19.16 + index * dt), obstacles)
            commands.append(command)
            self.assertIsNone(controller.fault)
            if command.pedals.gear is not plant.gear:
                self.assertLess(abs(plant.speed), controller.drive.SHIFT_SPEED_MPS)
            if controller.completed:
                break
            plant.step(command.pedals, dt, command.steering)
        first_braking = next(i for i, cmd in enumerate(commands) if (
            cmd.phase == "驶向停位点" and cmd.target_mps == 0.0 and cmd.remaining_m > 0.45))
        first_reverse = next(i for i, cmd in enumerate(commands) if (
            cmd.phase == "倒车入位" and cmd.pedals.gear is Gear.R))
        self.assertLess((first_reverse - first_braking) * dt, 1.50)
        self.assertTrue(controller.completed)
        self.assertTrue(fits(Pose(plant.x, plant.y, plant.yaw), car, slot))

        # 有明确停止线时，仍沿原停车规则到线。
        marked_plan = replace(plan, line_station=plan.stop_station + car.length / 2 + 0.25)
        controller = ParkingController(marked_plan, car, Settings())
        state = Sample(19.16, stage.x, stage.y + 0.52, 4.0, start.yaw, 0.043, 0.043, Gear.D)
        controller.update(state, obstacles)
        command = controller.update(replace(state, t=19.20), obstacles)
        self.assertEqual(command.phase, "驶向停位点")
        self.assertEqual(command.pedals.gear, Gear.D)

    def test_outside_stop_from_real_log_poses_holds_without_forward_gear(self):
        car, lane, slot, obstacles, start = training_layout()
        grade = (0.0, -math.tan(math.radians(10.23)))
        plan = make_plan(start, car, (replace(lane, gradient=grade),), (slot,), obstacles, slot.xy)
        # 历史实跑的两个越界位姿需要前进修正。现流程结束倒车后保持制动并报告越界。
        cases = ((43.48, -9.889, -2.596, -81.49, -0.476, 0.0154),
                 (46.82, -10.023, -1.720, -82.29, -0.024, 0.0547))
        for t0, x, y, yaw, speed, brake in cases:
            with self.subTest(t0=t0):
                controller = ParkingController(plan, car, Settings(time_limit_s=60.0, brake_gain=99.0))
                controller.phase = "入位停稳"
                plant = Plant(grade, x, y, math.radians(yaw), speed=speed, gear=Gear.R,
                              waiting_gear=Gear.R, brake=brake, brake_gain=48.0,
                              pedal_lag_s=0.12, steering_lag_s=0.28, wheelbase_m=car.wheelbase,
                              max_wheel_angle_rad=car.wheel_angle, rear_axle_offset_m=car.rear_axle_offset,
                              breakaway_effort_mps2=1.40)
                park_seen = False
                for index in range(math.ceil((60.0 - t0) / 0.04)):
                    t = t0 + index * 0.04
                    command = controller.update(plant.report(t), obstacles)
                    pose = Pose(plant.x, plant.y, plant.yaw)
                    self.assertTrue(clear(pose, car, obstacles, plan.borders))
                    self.assertIn(command.pedals.gear, (Gear.R, Gear.P))
                    self.assertEqual(command.pedals.throttle, 0.0)
                    park_seen = park_seen or command.pedals.gear is Gear.P
                    if park_seen:
                        break
                    plant.step(command.pedals, 0.04, command.steering)
                    self.assertLessEqual(abs(plant.accel), 5.0)
                self.assertTrue(park_seen)
                self.assertFalse(controller.completed)
                self.assertIn("未完全入位", controller.fault)

    def test_heading_must_be_aligned_even_when_all_corners_are_inside(self):
        car, _, slot, _, _ = training_layout()
        crooked = Pose(slot.x, slot.y, slot.yaw + math.radians(2.8))
        self.assertTrue(fits(crooked, car, slot))
        self.assertFalse(parked_pose(crooked, car, slot))

    def test_vehicle_inside_slot_with_small_heading_error_parks_without_forward_correction(self):
        car, lane, slot, obstacles, start = training_layout()
        grade = (0.0, -math.tan(math.radians(10.30)))
        plan = make_plan(start, car, (replace(lane, gradient=grade),), (slot,), obstacles, slot.xy)
        controller = ParkingController(plan, car, Settings())
        controller.phase = "入位停稳"
        plant = Plant(grade, slot.x, slot.y, slot.yaw + math.radians(2.0), brake=0.15,
                      gear=Gear.R, waiting_gear=Gear.R)
        for index in range(170):
            command = controller.update(plant.report(index * 0.04), obstacles)
            self.assertIn(command.pedals.gear, (Gear.R, Gear.P))
            self.assertEqual(command.pedals.throttle, 0.0)
            self.assertIsNone(controller.fault)
            if controller.completed:
                break
            plant.step(command.pedals, 0.04)
        self.assertTrue(controller.completed)

    def test_crooked_pose_inside_slot_does_not_complete(self):
        car, lane, slot, obstacles, start = training_layout()
        plan = make_plan(start, car, (lane,), (slot,), obstacles, slot.xy)
        controller = ParkingController(plan, car, Settings())
        controller.phase = "驻车保持"
        plant = Plant(lane.gradient, slot.x, slot.y, slot.yaw + math.radians(2.89),
                      gear=Gear.P, waiting_gear=Gear.P)
        for i in range(140):
            controller.update(plant.report(i * 0.04), obstacles)
        self.assertFalse(controller.completed)
        self.assertIn("航向超差", controller.fault)

    def test_reverse_from_latest_slope_stop_enters_and_parks_in_one_maneuver(self):
        car, lane, slot, obstacles, start = training_layout()
        grade = (0.0, -math.tan(math.radians(10.32)))
        plan = make_plan(start, car, (replace(lane, gradient=grade),), (slot,), obstacles, slot.xy)
        stage = Pose(-7.048, -9.358, math.radians(-91.83))
        reverse_track = build_reverse(stage, slot, car, obstacles, plan.borders)
        for steering_lag in (0.22, 0.40):
            with self.subTest(steering_lag=steering_lag):
                controller = ParkingController(plan, car, Settings(time_limit_s=60, brake_gain=90))
                controller._change_track(reverse_track, "倒车入位")
                plant = Plant(grade, stage.x, stage.y, stage.yaw, brake_gain=48.0,
                              throttle_gain=180.0, pedal_lag_s=0.14, steering_lag_s=steering_lag,
                              wheelbase_m=car.wheelbase, max_wheel_angle_rad=car.wheel_angle,
                              rear_axle_offset_m=car.rear_axle_offset)
                reverse_seen = False
                for index in range(900):
                    command = controller.update(plant.report(23 + index * 0.04), obstacles)
                    self.assertIsNone(controller.fault)
                    reverse_seen = reverse_seen or command.pedals.gear is Gear.R
                    if reverse_seen:
                        self.assertIn(command.pedals.gear, (Gear.R, Gear.P))
                    if controller.completed:
                        break
                    plant.step(command.pedals, 0.04, command.steering)
                    self.assertLessEqual(abs(plant.accel), 5.0)
                self.assertTrue(controller.completed)
                self.assertTrue(fits(Pose(plant.x, plant.y, plant.yaw), car, slot))

    def test_outside_uphill_hold_never_issues_throttle_or_drive_gear(self):
        car, lane, slot, obstacles, start = training_layout()
        slope = (0.0, -math.tan(math.radians(10.23)))
        plan = make_plan(start, car, (replace(lane, gradient=slope),), (slot,), obstacles, slot.xy)
        for throttle_gain, lag, static_effort in ((145.0, 0.20, 1.36), (150.0, 0.26, 1.57)):
            with self.subTest(throttle_gain=throttle_gain, throttle_lag=lag):
                controller = ParkingController(plan, car, Settings(time_limit_s=60.0, brake_gain=98.0))
                controller.drive.throttle_gain = 213.0
                controller.phase = "入位停稳"
                # 实跑 44.17 s 的停稳位姿。驱动建立慢于刹车释放，且坡道起步有静摩擦。
                plant = Plant(slope, -9.926, -2.428, math.radians(-82.10), speed=-0.009,
                              gear=Gear.R, waiting_gear=Gear.R, brake=0.0542, brake_gain=48.0,
                              pedal_lag_s=0.075, throttle_gain=throttle_gain, throttle_lag_s=lag,
                              steering_lag_s=0.26, wheelbase_m=car.wheelbase,
                              max_wheel_angle_rad=car.wheel_angle, rear_axle_offset_m=car.rear_axle_offset,
                              breakaway_effort_mps2=static_effort)
                for index in range(160):
                    command = controller.update(plant.report(44.17 + index * 0.04), obstacles)
                    self.assertEqual(command.pedals.throttle, 0.0)
                    self.assertIn(command.pedals.gear, (Gear.R, Gear.P))
                    if plant.gear is Gear.P:
                        break
                    plant.step(command.pedals, 0.04, command.steering)
                    self.assertLessEqual(abs(plant.accel), 5.0)
                self.assertIs(plant.gear, Gear.P)
                self.assertFalse(controller.completed)
                self.assertIn("未完全入位", controller.fault)

    def test_new_obstacle_latches_stop_before_switching_gear(self):
        car, lane, slots, parked = scene(15, 1)
        start = Pose(-18.0, 0.0, 0.0)
        plan = make_plan(start, car, (lane,), slots, parked)
        controller = ParkingController(plan, car, Settings())
        state = Sample(0.0, start.x, start.y, lane.gradient[0] * start.x, 0.0, 1.1, 1.1, Gear.D)
        controller.update(state, parked)
        blocked = (*parked, Box(31, -14.55, 0.0, 0.0, 0.65, 0.65))
        output = controller.update(replace(state, t=0.05, x=-17.95), blocked)
        self.assertIn("阻挡", controller.fault)
        self.assertEqual(output.pedals.throttle, 0.0)
        self.assertIs(output.pedals.gear, Gear.D)
        self.assertFalse(controller.completed)


if __name__ == "__main__":
    unittest.main()
