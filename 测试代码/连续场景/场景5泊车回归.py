"""连续场景 5 末段闭环测试。读取本机地图，用简化模型从车辆切出跑到垂直入库。

起始位姿、速度和踏板取自 20261217_204543 的第 21028 行。车位和路线来自场景 5，
两侧邻车为合成输入，转向、动力增益和迟滞为测试假设。本脚本不连接平台。
"""
import json
import logging
import math
import os
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

from metacar.models import ObstacleType, RoadInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "代码" / "算法库"))
from aic_algo import ContinuousDispatcher, VehicleState
from aic_algo.core.geometry import STEERING_SPEED_LOSS
from aic_algo.tasks.perpendicular_parking.planner import pose_clear
from main import CRUISE_SPEED_KMH, CURVE_LATERAL_ACCEL_MPS2
from tests.test_bay_recovery import GOAL, NEIGHBORS, loaded_forward_accel


def load_scene():
    folder = (Path(os.environ["APPDATA"]) / "com.i-mylab.metapower-desktop" / "car"
              / "scenes" / "lianxu5" / "SmartCar_Data" / "StreamingAssets" / "mapfile")

    def read(name):
        return json.loads((folder / name).read_bytes())

    points = [SimpleNamespace(**item) for item in read("tpoint")]
    scenes = [SimpleNamespace(name=name, start_point=points[k], end_point=points[k + 1])
              for k, name in ((24, "车辆切出"), (26, "垂直车道泊车"))]
    if math.dist((points[25].x, points[25].y), (2438.51, -1005.)) > .1:
        raise ValueError("本机地图已变化，请重新核对交接点")
    return SimpleNamespace(sub_scenes=scenes, route=[SimpleNamespace(**p) for p in read("route")],
                           roads=[RoadInfo.model_validate(road) for road in read("mapd")])


def run(static, delay, lag, neighbors, gain=1., brake_gain=38., loaded=False):
    car = SimpleNamespace(length=4.814, width=2.18)
    driver = ContinuousDispatcher(static, car, cruise_speed_kmh=CRUISE_SPEED_KMH,
                                  curve_lateral_accel_mps2=CURVE_LATERAL_ACCEL_MPS2)
    driver.speed_cap_run.sent = True  # 从中段接续，已经完成起步
    bay = SimpleNamespace(id=14, type=ObstacleType.PARKING_SLOT, pos_x=GOAL[0], pos_y=GOAL[1],
                          ori_z=-270., vel_x=0., vel_y=0., length=5.5, width=2.5)
    others = tuple(SimpleNamespace(id=10 + o.id, type=ObstacleType.CAR, pos_x=o.x, pos_y=o.y,
                                   ori_z=-math.degrees(o.yaw_rad), vel_x=0., vel_y=0.,
                                   length=o.length_m, width=o.width_m) for o in neighbors)
    x, y, yaw, speed, steering = 2186.56, -997.99, 0., 15.15, .012
    gears = {"P": "PARKING", "D": "DRIVE", "R": "REVERSE"}
    gear, dt, offset = "D", 1 / 30, 1.45
    pending = deque([(.048, 0.)] * delay)
    crossing = None
    reversed_once = False
    peak = 0.
    for frame in range(3300):
        if crossing is None and x >= 2438.:
            crossing = speed * 3.6
        parking = crossing is not None
        oil, brake = pending.popleft()
        if loaded and parking and gear == "D":
            oil = round(oil, 3)
            if x < 2451. and speed < 0.18:
                raise AssertionError(f"泊车入口弯中滑停，位置 ({x:.2f}, {y:.2f})")
        state = VehicleState(x, y, yaw, abs(speed), speed, 0., car.length, car.width,
                             longitudinal_speed_mps=speed)
        ego = SimpleNamespace(id=1, gear=gears[gear], speed=speed, brake=brake, throttle=oil,
                              steering=steering)
        status = SimpleNamespace(sub_scene_name=static.sub_scenes[int(parking)].name)
        # 邻车始终参与碰撞验算，只在接近车位时加入感知。
        seen = (bay,) + (others if x > 2448. else ()) if parking else ()
        message = SimpleNamespace(main_vehicle=ego, scene_status=status, obstacles=seen,
                                  traffic_light_groups=(), pose_gnss=SimpleNamespace())
        cmd = driver.update(state, message, frame * dt)
        if not pose_clear(x, y, yaw, neighbors, car.length, car.width, buffer_m=0.):
            raise AssertionError("车身接触模拟邻车")
        if parking and cmd.done:
            error = math.dist((x, y), GOAL)
            if not reversed_once or cmd.gear != "P" or error > .15 or crossing > 13. or peak >= 5.:
                raise AssertionError(f"{reversed_once=} {cmd.gear=} {error=} {crossing=} {peak=}")
            return crossing, error, peak

        pending.append((cmd.throttle, cmd.brake))
        gear = cmd.gear
        if gear == "R":
            reversed_once = True
            oil = max(0., oil - (.009 + .006 * abs(steering) if abs(speed) < .02
                                 else .005 + .004 * abs(steering)))
        before = abs(speed)
        resistance = .15 + .01 * before + brake_gain * brake
        # 低速牵引增益较高。按行驶方向积分，制动不令车反向。
        motor = 175. if gear == "R" else 10. + 165. * max(0., 1. - before / 5.)**2
        drive_accel = gain * motor * oil
        if loaded and parking and gear == "D":
            drive_accel = loaded_forward_accel(oil, before, steering, gain * motor)
        magnitude = max(0., before + (drive_accel - resistance) * dt)
        new_speed = 0. if gear == "P" else (-magnitude if gear == "R" else magnitude)
        peak = max(peak, abs(new_speed - speed) / dt)
        speed = new_speed
        steering += dt / lag * (cmd.steering - steering)
        old_yaw = yaw
        yaw += speed * math.tan(-.70 * steering) / (2.7 * (1 + STEERING_SPEED_LOSS * speed**2)) * dt
        x += speed * math.cos(yaw) * dt + offset * (math.cos(yaw) - math.cos(old_yaw))
        y += speed * math.sin(yaw) * dt + offset * (math.sin(yaw) - math.sin(old_yaw))
    raise AssertionError(f"未完成入库，最后阶段 {cmd.phase}，位置 ({x:.2f}, {y:.2f})")


if __name__ == "__main__":
    logging.basicConfig(level=logging.ERROR)
    scene = load_scene()
    cases = [(delay, lag, cars, 1., 38., False) for delay, lag in enumerate((.14, .18, .20, .24), 1)
             for cars in ((), NEIGHBORS)]
    cases.extend((delay, .20, NEIGHBORS, gain, brake, False) for gain, brake in ((1.2, 45.), (.85, 35.), (1., 55.))
                 for delay in (1, 4))
    cases.extend((delay, lag, NEIGHBORS, 1., 38., True) for delay, lag in ((1, .14), (4, .24)))
    for delay, lag, cars, gain, brake, loaded in cases:
        speed_kmh, center_error, peak_accel = run(scene, delay, lag, cars, gain, brake, loaded)
        load = "转向负载与量化回显" if loaded else "常规"
        print(f"{load}，延迟 {delay} 帧，邻车 {len(cars)} 辆，动力倍率 {gain:.2f}，制动增益 {brake:.0f}，"
              f"交接 {speed_kmh:.2f} km/h，泊车误差 {center_error:.3f} m，|a| 峰值 {peak_accel:.2f} m/s²")
