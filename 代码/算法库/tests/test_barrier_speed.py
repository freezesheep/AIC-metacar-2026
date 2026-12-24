"""路障绕行至垂直泊车的跨元素限速回归，不依赖平台地图和运行日志。"""

import math
import unittest
from collections import deque
from types import SimpleNamespace

from aic_algo.core.dispatcher import ContinuousDispatcher
from aic_algo.core.geometry import STEERING_SPEED_LOSS
from aic_algo.core.model import VehicleState


def _scene(name, start, end):
    return SimpleNamespace(name=name, start_point=SimpleNamespace(x=start[0], y=start[1]),
                           end_point=SimpleNamespace(x=end[0], y=end[1]))


def _dispatcher(scenes, route, lateral=3.5):
    driver = ContinuousDispatcher(
        SimpleNamespace(sub_scenes=scenes, roads=()), SimpleNamespace(length=4.814, width=2.18),
        route=route, cruise_speed_kmh=55.0, curve_lateral_accel_mps2=lateral,
    )
    driver.speed_cap_run.sent = True
    return driver


def _update(driver, name, x, y, yaw, speed, time=0.0, throttle=0.0, brake=0.0):
    state = VehicleState(x, y, yaw, speed, speed, 0.0, 4.814, 2.18)
    ego = SimpleNamespace(id=1, gear="DRIVE", speed=speed, throttle=throttle, brake=brake)
    message = SimpleNamespace(scene_status=SimpleNamespace(sub_scene_name=name), main_vehicle=ego,
                              obstacles=())
    return driver.update(state, message, time)


class BarrierSpeedTest(unittest.TestCase):
    def test_tighter_turns_lower_speed_before_the_checkpoint(self):
        def entry(radius, reverse=False, lateral=3.5):
            # 检查点后 6 m 才到名义起点，弯道已经从检查点开始。
            route = [(-120., 0.), (0., 0.)] + [
                (radius * math.sin(s / radius), radius * (1 - math.cos(s / radius)))
                for s in range(1, 10)
            ]
            route.append((route[-1][0] + 20 * math.cos(9 / radius),
                          route[-1][1] + 20 * math.sin(9 / radius)))
            scenes = (_scene("车辆直行", route[0], route[1]), _scene("垂直泊车", route[7], route[-1]))
            driver = _dispatcher(scenes, route[::-1] if reverse else route, lateral)
            cmd = _update(driver, "车辆直行", -90., 0., 0., 15.)
            self.assertLess(cmd.target_speed_mps, 15.)
            return driver.session.exit_speed.entry_speed_mps

        tight, medium, gentle = (entry(radius) for radius in (6., 10., 30.))
        self.assertLess(tight, medium)
        self.assertLess(medium, gentle)
        self.assertAlmostEqual(gentle, 18. / 3.6)
        self.assertAlmostEqual(tight, entry(6., reverse=True))
        self.assertLess(entry(6., lateral=1.2), tight)
        self.assertAlmostEqual(entry(6., lateral=0.), tight)

    def test_unrelated_nearby_road_is_not_a_connection(self):
        a, b, c, d = (-120., 0.), (0., 0.), (0., 6.), (-120., 6.)
        scenes = (_scene("车辆直行", a, b), _scene("垂直泊车", c, d))
        for route in ((), (a, b, (40., 0.), (40., 6.), c, d)):
            with self.subTest(route=route):
                driver = _dispatcher(scenes, route)
                _update(driver, "车辆直行", -40., 0., 0., 12.)
                self.assertIsNone(driver.session.exit_speed)

    def test_cut_out_does_not_accelerate_between_opposite_bends(self):
        # 20261217_204543 的末段几何，原点平移到交接点。用镜像路线和不同回显延迟复测。
        for side, delay in ((1, 2), (-1, 4)):
            with self.subTest(side=side, delay=delay):
                route = [(x, side * y) for x, y in (
                    (-140., 7.), (-20., 7.), (-11., 3.7), (-.5, .26), (.7, .17),
                    (4.5, 2.8), (5.6, 2.9), (32., 3.4),
                )]
                scenes = (_scene("车辆切出", route[0], (0., 0.)),
                          _scene("垂直车道泊车", (4.7, side * 2.6), route[-1]))
                driver = _dispatcher(scenes, route)
                x, y, yaw, speed = -138., side * 7., 0., 15.1
                dt = 1. / 30.
                throttle, brake = .0188, 0.
                queue = deque([(throttle, brake, 0.)] * delay)
                targets = []
                for frame in range(750):
                    cmd = _update(driver, "车辆切出", x, y, yaw, speed, frame * dt, throttle, brake)
                    if cmd.remaining_m < 20.:
                        targets.append(cmd.target_speed_mps)
                    queue.append((cmd.throttle, cmd.brake, cmd.steering))
                    throttle, brake, steering = queue.popleft()
                    # 延迟踏板和自行车运动模型，只检查离线规划、跟踪和交接。
                    rate = speed * math.tan(-.70 * steering) / (2.7 * (1 + STEERING_SPEED_LOSS * speed**2))
                    yaw += rate * dt
                    x += speed * dt * math.cos(yaw)
                    y += speed * dt * math.sin(yaw)
                    accel = 10. * throttle - 22. * brake - .15
                    speed += dt * accel
                    self.assertLess(abs(accel), 3.)
                    self.assertLess(abs(cmd.lateral_m), .30)
                    if x >= -.5:
                        break
                self.assertGreaterEqual(x, -.5)
                self.assertGreater(len(targets), 60)
                self.assertLess(max(b - a for a, b in zip(targets, targets[1:])), .01)
                self.assertTrue(2.7 < speed < 3.5)
                self.assertTrue(-.36 < side * yaw < -.15)


if __name__ == "__main__":
    unittest.main()
