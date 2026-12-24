"""使用 MetaCar 的真实消息类型回放接口，车辆动力学仍来自离线模型。"""

import math
import unittest

from controller import Settings
from demo import scene
from longitudinal import Gear, Pedals
from metacar_runner import _lane_candidates, drive_scene
from planner import Pose
from simulation import Plant

try:
    from metacar import GearMode, VehicleControl
    from metacar.geometry import Vector2, Vector3
    from metacar.models import (BorderInfo, DrivingType, LaneInfo, LineType, MainVehicleInfo,
                                ObstacleInfo, ObstacleType, PoseGnss, RoadInfo, SceneStaticData,
                                SceneStatus, SimCarMsg, SubSceneInfo, TrafficSignType)
except ImportError:
    GearMode = None


class Replay:
    def __init__(self, frames=1350, invalid_at=None, invert_velocity=False):
        self.car, lane, slots, parked = scene(15, 1)
        gradient = lane.gradient[0]
        begin, end = Vector3(-30.0, 0.0, -30.0 * gradient), Vector3(21.0, 0.0, 21.0 * gradient)
        borders = [BorderInfo(borderType=LineType[name], pathPoint=[Vector2(*p) for p in points])
                   for name, points in lane.borders[:2]]
        lane_info = LaneInfo(id="1", LeftBorder=borders[1], RightBorder=borders[0],
                             leftLane="", rightLane="", width=3.5,
                             pathPoint=[Vector2(*point) for point in lane.path.points])
        road = RoadInfo(id="坡道", beginPos=begin, endPos=end,
                        drivingType=DrivingType.MOTOR_VEHICLE_ALLOWED,
                        trafficSign=TrafficSignType.NO_SIGN, predecessor=[], successor=[],
                        stopLine=[Vector2(*point) for point in lane.stop_lines[0]], laneData=[lane_info])
        self.start = (-18.0, 0.07, 0.012)
        self.target = Vector3(*slots[1].xy, slots[1].z)
        subscene = SubSceneInfo(SubSceneName="斜坡泊车", StartPoint=Vector3(*self.start[:2], -18 * gradient),
                               EndPoint=self.target)
        self.static = SceneStaticData(route=[begin, end], roads=[road], sub_scenes=[subscene], vla_extension=None)
        self.objects = [self._obstacle(box, ObstacleType.PARKING_SLOT) for box in slots]
        self.objects.extend(self._obstacle(box, ObstacleType.CAR) for box in parked)
        self.plant = Plant(lane.gradient, *self.start, steering_lag_s=0.32, noise_mps=0.019,
                           wheelbase_m=self.car.wheelbase, max_wheel_angle_rad=self.car.wheel_angle,
                           rear_axle_offset_m=self.car.wheelbase / 2)
        self.gears = {Gear.D: GearMode.DRIVE, Gear.R: GearMode.REVERSE,
                      Gear.N: GearMode.NEUTRAL, Gear.P: GearMode.PARKING}
        self.commands = []
        self.frames = frames
        self.invalid_at = invalid_at
        self.invert_velocity = invert_velocity

    @staticmethod
    def _obstacle(box, kind):
        return ObstacleInfo(id=box.id, type=kind, posX=box.x, posY=box.y, posZ=box.z,
                            velX=0.0, velY=0.0, velZ=0.0, oriX=0.0, oriY=0.0, oriZ=-math.degrees(box.yaw),
                            length=box.length, width=box.width, height=1.6, RedundantValue=None)

    def get_scene_static_data(self):
        return self.static

    def set_vehicle_control(self, command):
        self.commands.append(command)

    def main_loop(self):
        dt = 0.04
        sdk_to_plant = {sdk: gear for gear, sdk in self.gears.items()}
        for index in range(self.frames):
            sample = self.plant.report(index * dt)
            gx, gy = self.plant.gradient
            grade = gx * math.cos(sample.yaw) + gy * math.sin(sample.yaw)
            speed_xy = sample.signed_speed / math.hypot(1.0, grade)
            if self.invert_velocity:
                speed_xy = -speed_xy
            pose = PoseGnss(posX=sample.x if index != self.invalid_at else math.nan, posY=sample.y, posZ=sample.z,
                            velX=speed_xy * math.cos(sample.yaw), velY=speed_xy * math.sin(sample.yaw),
                            velZ=grade * speed_xy, oriX=0.0, oriY=0.0, oriZ=-math.degrees(sample.yaw))
            # 回放构造器携带适配层读取的实际字段，灯光回显由控制消息单独验证。
            ego = MainVehicleInfo.model_construct(id=999, speed=sample.speed, gear=self.gears[sample.gear],
                                                  length=self.car.length, width=self.car.width,
                                                  steering=-self.plant.steering, brake=self.plant.brake)
            status = SceneStatus(SubSceneName="斜坡泊车", UsedTime=index * dt, TimeLimit=60.0, EndPoint=self.target)
            before = len(self.commands)
            yield SimCarMsg.model_construct(pose_gnss=pose, main_vehicle=ego, scene_status=status,
                                            obstacles=self.objects), []
            if len(self.commands) != before + 1:
                raise AssertionError("每个仿真帧应回复一条控制指令")
            output = self.commands[-1]
            self.plant.step(Pedals(sdk_to_plant[output.gear], output.throttle, output.brake),
                            dt, -output.steering)


@unittest.skipIf(GearMode is None, "MetaCar 回放需要安装 requirements.txt")
class MetaCarTest(unittest.TestCase):
    def test_local_flat_entry_overrides_scene_average_grade(self):
        api = Replay()
        api.static.route = [Vector3(-18, 0, 0), Vector3(-17, 0, 0), Vector3(-16, 0, 0),
                            Vector3(-8, 0, 0), Vector3(-7, 0, 0.15)]
        api.static.roads[0].end_pos = Vector3(21, 0, api.static.roads[0].begin_pos.z)
        lane, = _lane_candidates(api.static, Pose(-18, 0, 0), scene_grade=(0.093, 0.0))
        self.assertEqual(lane.gradient, (0.0, 0.0))
        self.assertEqual(lane.grade_source, "接近段路线高程")

    def test_sdk_replay_parks_and_keeps_sending_hold(self):
        api = Replay(invert_velocity=True)
        with self.assertLogs("metacar_runner", level="INFO") as logs:
            result = drive_scene(api, Settings(), 2.70, 0.70)
        self.assertEqual(result, 0, logs.output[-5:])
        self.assertTrue(all(isinstance(cmd, VehicleControl) and (
            cmd.throttle * cmd.brake == 0
            or (cmd.brake <= 0.25 and cmd.throttle <= 0.06)) for cmd in api.commands))
        self.assertTrue(any(cmd.gear is GearMode.REVERSE for cmd in api.commands))
        self.assertTrue(any("换 R 逐帧" in row for row in logs.output))
        self.assertTrue(any("换 P 逐帧" in row and "有符号加速度" in row for row in logs.output))
        self.assertTrue(any("峰值帧" in row for row in logs.output))
        self.assertTrue(any(cmd.left_blinker_on for cmd in api.commands))
        self.assertEqual(api.commands[-1].gear, GearMode.PARKING)
        self.assertEqual(api.commands[-1].brake, 0.0)
        self.assertEqual(len(api.commands), 1350)

    def test_diagnostic_steers_and_accelerates_zero(self):
        api = Replay(frames=6)
        with self.assertLogs("metacar_runner", level="INFO") as logs:
            result = drive_scene(api, Settings(), 2.70, 0.70, diagnostic=True)
        self.assertEqual(result, 0)
        self.assertIn("当前坡角 +15.00°", "\n".join(logs.output))
        self.assertEqual(len(api.commands), 1)
        command = api.commands[0]
        self.assertEqual((command.throttle, command.steering, command.brake), (0.0, 0.0, 0.10))

    def test_invalid_frame_brakes_and_latches(self):
        api = Replay(frames=35, invalid_at=20)
        with self.assertLogs("metacar_runner", level="INFO") as logs:
            result = drive_scene(api, Settings(), 2.70, 0.70)
        self.assertEqual(result, 1)
        self.assertIn("定位", "\n".join(logs.output))
        self.assertTrue(all(cmd.throttle == 0.0 and 0.0 <= cmd.brake <= 0.10 for cmd in api.commands[20:]))


if __name__ == "__main__":
    unittest.main()
