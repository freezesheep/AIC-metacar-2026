"""垂直泊车离线回归。路线取自连续场景 5 末段，邻车和临时障碍为合成数据。"""

import math
import unittest
from collections import deque
from types import SimpleNamespace

from aic_algo.tasks.perpendicular_parking import planner, scene
from aic_algo.tasks.perpendicular_parking.controller import ParkingController, ParkingSettings, VehicleState
from aic_algo.tasks.perpendicular_parking.slots import ObservedObject, ParkingSlot, orient_slots


START = (2438.02, -1004.64)
YAW = math.radians(-17.4)
GOAL = (2464.5, -1004.0)
ROUTE = (
    (2435.18, -1003.81), (2436.09, -1004.11),
    (2437.03, -1004.41), (2438.01, -1004.74), (2439.18, -1004.83),
    (2439.95, -1004.31), (2440.72, -1003.78), (2441.49, -1003.26),
    (2442.28, -1002.72), (2443.04, -1002.21), (2444.14, -1002.10),
    (2445.14, -1002.08), (2446.16, -1002.06), (2447.19, -1002.04),
    (2448.17, -1002.01), (2449.17, -1001.99), (2450.14, -1001.97),
    (2451.14, -1001.95), (2452.10, -1001.93), (2453.09, -1001.91),
    (2454.09, -1001.88), (2455.08, -1001.86), (2456.15, -1001.78),
    (2457.14, -1001.63), (2458.19, -1001.48), (2459.16, -1001.34),
    (2460.15, -1001.20), (2461.10, -1001.06), (2462.08, -1000.91),
    (2463.04, -1000.77), (2464.00, -1000.63), (2465.11, -1000.47),
    (2465.53, -1000.95), (2465.24, -1001.87), (2464.97, -1002.76),
    (2464.70, -1003.60), (2464.26, -1005.01), (2464.05, -1005.66),
)
NEIGHBORS = tuple(
    ObservedObject(i, GOAL[0] + i * 2.5, GOAL[1], math.pi / 2, 0., 0., 4.6, 1.8)
    for i in (-1, 1)
)
WALL = ObservedObject(26, GOAL[0], -999., math.pi / 2, 0., 0., 11., 1., "static")


def loaded_forward_accel(pedal, speed, steering, gain):
    """合成的前进牵引和转向阻力，常规滚阻与刹车由调用方另计。"""
    effort = max(0., pedal - (0.0055 if speed < 0.02 else 0.005))
    return gain * effort - 0.12 - 0.65 * speed * steering**2


def _controller(objects=(), start=START, yaw=YAW):
    data = SimpleNamespace(route=[SimpleNamespace(x=x, y=y) for x, y in ROUTE])
    bay = ObservedObject(4, *GOAL, math.radians(-270), 0., 0., 5.5, 2.5, "slot")
    lane, _ = scene._build_lane_path(data, start, yaw, GOAL, prefer_route=True, target_slot=bay)
    settings = ParkingSettings(cruise_speed_kmh=55., rear_axle_offset_m=1.45,
                               ego_length_m=4.814, ego_width_m=2.18)
    target, _ = scene._select_target(settings, [bay], lane, (2464.4, -1004.6), start)
    return ParkingController(lane, target, settings, objects=objects)


class BayRecoveryTest(unittest.TestCase):
    def _drive(self, controller, observations, start=START, yaw=YAW, speed=3.0, *,
               delay=1, steer_lag=0.14, loaded_approach=False):
        """简化自行车模型，可额外模拟前进转向阻力、静摩擦和千分位回显。"""
        settings = controller.settings
        offset = settings.rear_axle_offset_m
        x, y = planner.rear_position(*start, yaw, offset)
        dt = 1 / 30
        gear, steering = "D", controller.steering
        rolling_entry = speed > 0.
        pending = deque([(0., 0.)] * delay)
        stages = set()
        approach_peak = reverse_peak = 0.
        for frame in range(1800):
            cx, cy = planner.rear_position(x, y, yaw, -offset)
            state = VehicleState(cx, cy, yaw, speed, settings.ego_length_m, settings.ego_width_m)
            visible, physical = observations(cx, frame * dt)
            self.assertTrue(planner.pose_clear(cx, cy, yaw, physical, state.length_m,
                                               state.width_m, buffer_m=0.))
            pedal, brake = pending.popleft()
            if loaded_approach and gear == "D":
                pedal = round(pedal, 3)
            cmd = controller.update(state, frame * dt, dt, objects=visible, gear_echo=gear,
                                    throttle_echo=pedal, brake_echo=brake)
            if loaded_approach and rolling_entry and cmd.stage == "approach" and cmd.remaining_m > 8.:
                self.assertGreater(speed, 0.18, "带速入弯时提前滑停")
            stages.add(cmd.stage)
            if cmd.done:
                self.assertIn("maneuver", stages)
                # 用地图车位坐标直接检查四个车角，避免用被测算法自己的轴线验收。
                for a in (-0.5 * state.length_m, 0.5 * state.length_m):
                    for b in (-0.5 * state.width_m, 0.5 * state.width_m):
                        self.assertLess(abs(cx + a * math.cos(yaw) - b * math.sin(yaw) - GOAL[0]), 1.25)
                        self.assertLess(abs(cy + a * math.sin(yaw) + b * math.cos(yaw) - GOAL[1]), 2.75)
                error = math.dist((cx, cy), GOAL)
                self.assertLess(error, 0.12)
                return stages, error, approach_peak, reverse_peak
            if cmd.stage == "blocked":
                self.assertEqual(cmd.throttle, 0.)
                self.assertTrue(controller.approach_waiting)
            gear = {"drive": "D", "reverse": "R", "parking": "P"}[cmd.gear]
            drive_accel = 175. * pedal
            resistance = 0.15 + 0.01 * abs(speed) + 38. * brake
            if gear == "R":
                threshold = (0.009 + 0.006 * abs(steering) if abs(speed) < 0.02
                             else 0.005 + 0.004 * abs(steering))
                drive_accel = 175. * max(0., pedal - threshold)
            elif gear == "D" and loaded_approach:
                # 合成负载。0.006 无法抵消滚阻，静止时 0.007 仍不足以起步。
                drive_accel = loaded_forward_accel(pedal, abs(speed), steering, 90.)
            pending.append((cmd.throttle, cmd.brake))
            before = abs(speed)
            if gear == "P":
                self.assertLessEqual(abs(speed), 0.05)
                speed = 0.
            else:
                speed = (-1 if gear == "R" else 1) * max(0., before + (drive_accel - resistance) * dt)
                steering += dt / steer_lag * (cmd.steering - steering)
            # 以速度绝对值的下降量统计制动，倒车时对应有符号加速度的正峰值。
            decel = (before - abs(speed)) / dt
            if loaded_approach:
                self.assertLess(abs(decel), 5.)
            if "maneuver" in stages:
                reverse_peak = max(reverse_peak, decel)
            else:
                approach_peak = max(approach_peak, decel)
            yaw += speed * math.tan(-0.70 * steering) / 2.7 * dt
            x += speed * math.cos(yaw) * dt
            y += speed * math.sin(yaw) * dt
        self.fail(f"未能在 60 s 内完成泊车，末阶段 {cmd.phase}")

    def test_loaded_bend_and_restart_with_rounded_feedback(self):
        # 12 月 18 日场景 5 实跑的接管位姿与滑停位姿，分别验证防滑停与停后恢复。
        entry, heading = (2437.62, -1004.50), math.radians(-17.6)
        for stopped in (False, True):
            for delay in (1, 4):
                with self.subTest(stopped=stopped, delay=delay):
                    controller = _controller(start=entry, yaw=heading)
                    start, yaw, speed = entry, heading, 3.093
                    controller.road_tracker.prepare_handoff(speed, 0.)
                    if stopped:
                        start, yaw, speed = (2442.46, -1002.80), math.radians(33.1), 0.
                        # 从最后半秒的低速滑行开始，随后由闭环模型接手。
                        for i in range(16, 0, -1):
                            t = i / 30
                            distance = 0.5 * 0.25 * t**2
                            state = VehicleState(start[0] - distance * math.cos(yaw),
                                                 start[1] - distance * math.sin(yaw),
                                                 yaw, 0.25 * t, 4.814, 2.18)
                            controller.update(state, -t, 1 / 30, gear_echo="D",
                                              throttle_echo=0.006, brake_echo=0.)
                    stages, *_ = self._drive(
                        controller, lambda x, t: (NEIGHBORS if x > 2451 else (), NEIGHBORS),
                        start, yaw, speed, delay=delay, steer_lag=0.18, loaded_approach=True,
                    )
                    self.assertNotIn("blocked", stages)

    def test_restart_waits_for_applied_throttle_and_respects_stop(self):
        tracker = _controller().road_tracker
        dt = 1 / 30
        pose = (2442.46, -1002.80, math.radians(33.1))

        def drive(i, echo, speed=0., gear="D", brake=0., target=3.78):
            state = VehicleState(*pose, speed, 4.814, 2.18)
            return tracker.drive(target, state, i * dt, dt, gear, brake, echo)[0]

        pedal = drive(0, 0., speed=3.093)
        for frame in range(1, 75):
            pedal = drive(frame, min(0.005, round(pedal, 3)))
        self.assertAlmostEqual(pedal, 0.0056)  # 旧一级回显不能误认成已经加油
        for frame in range(75, 195):
            pedal = drive(frame, round(pedal, 3), speed=0.003 * (-1)**frame)
            self.assertLessEqual(pedal, tracker.RESTART_PROBE_MAX)
        self.assertGreater(pedal, tracker.MAX_START_THROTTLE)
        self.assertEqual(drive(195, round(pedal, 3), brake=0.04), 0.)
        self.assertEqual(drive(196, 0., gear="P"), 0.)
        self.assertEqual(drive(197, 0.), tracker.START_THROTTLE)
        self.assertEqual(drive(198, 0.005, target=0.), 0.)

    def test_cross_sloped_approach_uses_true_bay_axes_and_handles_late_neighbors(self):
        controller = _controller()
        self.assertAlmostEqual(controller.plan.final_nose_rad, math.pi / 2)
        old_lead = controller.staging.lead_m
        stages, *_ = self._drive(controller, lambda x, t: (NEIGHBORS if x > 2451 else (), NEIGHBORS))
        self.assertNotIn("blocked", stages)
        self.assertNotEqual(controller.staging.lead_m, old_lead)

    def test_waits_for_physical_barrier_then_replans(self):
        def observations(x, t):
            objects = (WALL,) if x > 2453 and t < 9. else ()
            return objects, objects

        controller = _controller()
        with self.assertLogs("aic_algo.tasks.perpendicular_parking.controller", level="WARNING") as log:
            stages, *_ = self._drive(controller, observations)
        self.assertIn("blocked", stages)
        self.assertEqual(len(log.output), 1)
        self.assertIn("static #26", log.output[0])
        self.assertIn("11.00×1.00", log.output[0])
        self.assertFalse(controller.approach_waiting)
        self.assertEqual(controller.block_brake, 0.)

    def test_handoff_braking_with_delayed_actuators(self):
        # 上游限速后闭环交接位姿。障碍从 x=2451 才可见，实体从起点即参与碰撞检查。
        start, yaw = (2438.06, -1004.64), math.radians(-16.91)
        for delay, lag in enumerate((0.14, 0.18, 0.21, 0.24), start=1):
            for cars in ((), NEIGHBORS):
                with self.subTest(delay=delay, neighbors=len(cars)):
                    controller = _controller(start=start, yaw=yaw)
                    stages, error, approach, reverse = self._drive(
                        controller, lambda x, t: (cars if x > 2451. else (), cars),
                        start=start, yaw=yaw, speed=3.0, delay=delay, steer_lag=lag,
                    )
                    self.assertNotIn("blocked", stages)
                    self.assertLess(max(approach, reverse), 5.0)
                    if __name__ == "__main__":
                        print(f"延迟 {delay} 帧，邻车 {len(cars)} 辆，进场/倒车制动峰值 "
                              f"{approach:.2f}/{reverse:.2f} m/s²，中心误差 {error:.3f} m")

    def test_stopped_pose_with_persistent_block_then_clear(self):
        controller = _controller()
        # 日志中被锁住的实测停车位姿，阻挡物为另行添加的占位矩形。
        pose = (2459.87, -1000.26, math.radians(25.9))
        state = VehicleState(*pose, 0., 4.814, 2.18)
        for frame in range(24):
            cmd = controller.update(state, frame * 0.05, 0.05, objects=(WALL,), gear_echo="D")
            self.assertEqual((cmd.stage, cmd.gear, cmd.throttle), ("blocked", "drive", 0.))
            self.assertGreater(cmd.brake, 0.)
        self._drive(controller, lambda x, t: (NEIGHBORS, NEIGHBORS), pose[:2], pose[2], 0.)

    def test_new_obstacle_before_gear_change_keeps_park_until_clear(self):
        controller = _controller()
        state = VehicleState(*controller.stage_point, controller.stage_heading, 0., 4.814, 2.18)
        cmd = controller.update(state, 0., 0.05, objects=(), gear_echo="D")
        self.assertEqual(cmd.stage, "prep")
        for frame in range(1, 10):
            cmd = controller.update(state, 0.05 * frame, 0.05, objects=(WALL,), gear_echo="P")
            self.assertEqual((cmd.stage, cmd.gear, cmd.throttle), ("prep", "parking", 0.))
        cmd = controller.update(state, 0.5, 0.05, objects=(), gear_echo="P")
        self.assertEqual((cmd.stage, cmd.gear), ("maneuver", "reverse"))

    def test_aisle_can_be_mirrored_or_slot_dimensions_swapped(self):
        for side in (-1., 1.):
            lane = planner.PolylinePath([(-20., side * 0.8), (10., -side * 0.4)])
            slot = ParkingSlot(2, 0., side * 3.1, 0., 2.5, 5.5)
            target = orient_slots((slot,), (), lane)[0]
            self.assertAlmostEqual(target.inward[1], side)
            self.assertAlmostEqual(target.along[0], 1.)
            stage = planner.plan_staging(lane, target, ParkingSettings(rear_axle_offset_m=1.45), ())
            self.assertIsNotNone(stage)
            self.assertAlmostEqual(stage.heading_rad, 0.)


if __name__ == "__main__":
    unittest.main()
