"""用本地场景 5 地图离线跑环岛、短变道、环形弯。无需连接仿真平台。

初始位姿、速度来自 algorithm_20261213_161333_443041.log 环岛首帧。
以下单轨模型近似转向、踏板延迟和弯中阻力，不能用于认定平台得分。
"""

import json
import math
import os
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

from metacar.models import RoadInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "代码" / "算法库"))
from aic_algo import ContinuousDispatcher, VehicleState
from aic_algo.core.curve_planning import LaneEdges
from aic_algo.core.geometry import STEERING_SPEED_LOSS


def load_scene():
    folder = (Path(os.environ["APPDATA"]) / "com.i-mylab.metapower-desktop" / "car" / "scenes"
              / "lianxu5" / "SmartCar_Data" / "StreamingAssets" / "mapfile")
    def read(name):
        return json.loads((folder / name).read_bytes())

    roads = [RoadInfo.model_validate(road) for road in read("mapd")]
    checkpoints = [SimpleNamespace(**item) for item in read("tpoint")]
    route = [(item["x"], item["y"]) for item in read("route")]
    scenes = [SimpleNamespace(name=name, start_point=checkpoints[i], end_point=checkpoints[i + 1])
              for i, name in ((4, "环岛驶入、驶出"), (6, "车辆变道"), (8, "环形转弯"))]
    first = scenes[0].start_point
    if math.hypot(first.x - 811., first.y + 6.) > 2.:
        raise ValueError("本机地图检查点已变化，不能沿用旧日志的初始位姿")
    return SimpleNamespace(roads=roads, sub_scenes=scenes), route


def run(static, route, lag_s):
    car = SimpleNamespace(width=2.18, length=4.814)
    dispatcher = ContinuousDispatcher(static, car, route, cruise_speed_kmh=55., curve_lateral_accel_mps2=3.5)
    dispatcher.prepare_opening_bend(static.sub_scenes[0])
    dispatcher.prepare_downstream_bends(static.sub_scenes[0].name)
    borders = LaneEdges(static.roads, longitudinal_only=True)
    solid = LaneEdges(static.roads, longitudinal_only=True, allow_dashed_crossing=True)
    x, y, yaw, speed = 809.43, -6., 0., 43.9 / 3.6
    rear_x, rear_y = x - 1.5, y
    steer, dt = 0., 1 / 30
    pedals = deque([(.036, 0.)] * 3)
    frame = 0
    print(f"转向响应时间 {lag_s:.2f} s")
    for scene in static.sub_scenes:
        edges = solid if scene.name == "车辆变道" else borders
        status = SimpleNamespace(sub_scene_name=scene.name)
        samples = []
        for _ in range(7200):
            state = VehicleState(x, y, yaw, speed, speed, 0., car.length, car.width)
            ego = SimpleNamespace(id=1, gear="DRIVE", throttle=round(pedals[0][0], 3),
                                  brake=pedals[0][1], steering=steer, speed=speed)
            message = SimpleNamespace(scene_status=status, main_vehicle=ego, obstacles=(), traffic_light_groups=())
            cmd = dispatcher.update(state, message, frame * dt)
            frame += 1
            if cmd.throttle * cmd.brake:
                raise AssertionError("油门和制动同时输出")
            pedals.append((cmd.throttle, cmd.brake))
            throttle, brake = pedals.popleft()
            drag = .28 + 3.1 * steer**2 * min(1., speed / 2.2) + .006 * speed**2
            accel = 48 * throttle - 38 * brake - drag
            speed = max(0., speed + accel * dt)
            steer += (cmd.steering - steer) * dt / lag_s
            delta = speed * math.tan(-.70 * steer) * dt / (2.7 * (1 + STEERING_SPEED_LOSS * speed**2))
            rear_x += speed * math.cos(yaw + delta / 2) * dt
            rear_y += speed * math.sin(yaw + delta / 2) * dt
            yaw += delta
            x, y = rear_x + 1.5 * math.cos(yaw), rear_y + 1.5 * math.sin(yaw)
            station = dispatcher.session.adapter.path.length_m - cmd.remaining_m
            gap = edges.body_clearance(x, y, yaw, car.length / 2, car.width / 2)
            samples.append((station, speed * 3.6, gap, abs(accel), cmd.steering))
            if math.hypot(x - scene.end_point.x, y - scene.end_point.y) < 1.:
                break
        else:
            raise AssertionError(f"{scene.name} 未到达检查点，最后里程 {station:.1f} m")
        print(f"  {scene.name} 最低速度 {min(s[1] for s in samples):.2f} km/h，"
              f"最小车身净距 {min(s[2] for s in samples):.3f} m，"
              f"纵向加速度绝对峰值 {max(s[3] for s in samples):.2f} m/s²")
        if min(s[2] for s in samples) <= 0. or min(s[1] for s in samples) <= 0.1:
            raise AssertionError(f"{scene.name} 出现车身触线或滑停")
        windows = {"环岛驶入、驶出": [(140, 220), (280, 330), (425, 448)], "环形转弯": [(275, 310)]}
        for lo, hi in windows.get(scene.name, ()):
            rows = [s for s in samples if lo <= s[0] <= hi]
            print(f"    {lo}–{hi} m 速度 {min(s[1] for s in rows):.2f}–{max(s[1] for s in rows):.2f} km/h，"
                  f"最小净距 {min(s[2] for s in rows):.3f} m，"
                  f"转向范围 {min(s[4] for s in rows):+.3f} 至 {max(s[4] for s in rows):+.3f}")


if __name__ == "__main__":
    static_data, route_points = load_scene()
    for delay in (.10, .15, .20):
        run(static_data, route_points, delay)
