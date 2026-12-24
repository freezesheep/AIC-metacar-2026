"""在本机连续场景 5 的地图上，离线验证复杂路况超车。无平台连接。

默认运行单组。--trace 打印过程，--matrix 比较速度回显、转向响应和车流变化。
--pedals 改用 test_library.py 中任务 15 的简化滚动踏板响应，适合带速敏感性试验。
例如 --pedals --traffic-speed 8.1 --lag 4。模型不含平台真实起步、换挡和轮胎特性。
根据 algorithm_20261214_120024_786578.log 近似重建交通，输入为合成的传感器观测。
地图路线 x=2995，向南行驶。t≈13.5 s、自车里程约198 m时，六辆同编号交通车
由静止开始前进，行驶约110 m 后停住。静止车在高速道里程358.8 m。
交通车尺寸、激活条件、传感半径及车辆响应均为假设。纵向用带响应延迟的目标
速度跟踪器，横向用带转向损耗的单轨模型。以中心齐平时自车中心在高速车道内
作为超越移动车的判据，静止车另计。停车连续 5 s 视作本测试停滞，提前结束。
入口仅复用实跑的初始速度和位姿，未重放十字路口过程。结果不能用于判定平台得分。
"""

import argparse
import json
import math
import os
import random
import sys
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

from metacar.models import ObstacleType, RoadInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "代码" / "算法库"))
from aic_algo import ContinuousDispatcher, VehicleState
from aic_algo.core.adapters import RouteFallbackAdapter
from aic_algo.core.curve_planning import LaneEdges
from aic_algo.core.geometry import STEERING_SPEED_LOSS

TASK = "复杂路况超车"
LENGTH, WIDTH = 4.814, 2.18
CAR_LENGTH, CAR_WIDTH = 4.5, 1.8
DT = 1 / 30
FLEET = ((229., 0.), (239., -7.5), (249., -4.), (259., 0.),
         (259., -7.5), (269., -4.), (358.8, 3.))


@dataclass(frozen=True)
class Case:
    lag: int = 3
    loss: float = STEERING_SPEED_LOSS
    start_s: float = 198.
    start_time: float | None = None
    traffic_speed: float = 8.
    visibility: float = 100.
    echo: str = "local"
    cruise: float = 55.
    pedals: bool = False
    noise: float = 0.


def load_map():
    folder = (Path(os.environ["APPDATA"]) / "com.i-mylab.metapower-desktop" / "car" / "scenes"
              / "lianxu5" / "SmartCar_Data" / "StreamingAssets" / "mapfile")

    def read(name):
        return json.loads((folder / name).read_bytes())

    points = [SimpleNamespace(**item) for item in read("tpoint")]
    if (points[18].x, points[18].y, points[19].x, points[19].y) != (2994., -551., 2994.5, -950.):
        raise ValueError("地图的起终点已变化，不能使用本次记录的交通车位置")
    scenes = [SimpleNamespace(name=name, start_point=points[i], end_point=points[i+1])
              for i, name in ((18, TASK), (20, "匝道行驶"))]
    roads = [RoadInfo.model_validate(road) for road in read("mapd")]
    route = [SimpleNamespace(**p) for p in read("route")]
    edges = LaneEdges(roads, longitudinal_only=True, allow_dashed_crossing=True)
    return SimpleNamespace(sub_scenes=scenes, roads=roads, route=route), edges


def fleet(case, elapsed):
    travel = min(110., max(0., elapsed * case.traffic_speed))
    for i, (s, lateral) in enumerate(FLEET):
        parked = i == len(FLEET) - 1
        speed = case.traffic_speed if not parked and elapsed >= 0. and travel < 110. else 0.
        # 实跑同时出现了 4796.72 m/s 异常值与错误的横向速度。为覆盖两个分支，
        # local 假设静止时均返回该异常值，启动后把车身前向速度写在地图 x 分量。
        vx, vy = {"local": (speed or 4796.72, 0.), "world": (0., -speed), "zero": (0., 0.)}[case.echo]
        yield SimpleNamespace(id=-4419784, type=ObstacleType.DYNAMIC,
                              pos_x=2995. + lateral, pos_y=-551. - s - (0. if parked else travel),
                              vel_x=vx, vel_y=vy, ori_z=90., length=CAR_LENGTH, width=CAR_WIDTH)


def separation(x, y, yaw, other):
    """车身矩形四根分离轴上空隙的最大值，正值是欧氏净距下界，非正表示接触。"""
    dx, dy = other.pos_x - x, other.pos_y - y
    c, s = math.cos(yaw), math.sin(yaw)
    a, b = LENGTH / 2, WIDTH / 2
    u, v = other.width / 2, other.length / 2
    return max(abs(dx) - abs(c) * a - abs(s) * b - u,
               abs(dy) - abs(s) * a - abs(c) * b - v,
               abs(c * dx + s * dy) - a - abs(c) * u - abs(s) * v,
               abs(c * dy - s * dx) - b - abs(s) * u - abs(c) * v)


def run(data, case, trace=False):
    static, edges = data
    rng = random.Random(42)
    dispatcher = ContinuousDispatcher(static, SimpleNamespace(length=LENGTH, width=WIDTH),
                                      cruise_speed_kmh=case.cruise, curve_lateral_accel_mps2=3.5)
    x, y, yaw, speed = 2995., -549.59, math.radians(-90.1), 45.4 / 3.6
    old_x, old_y = x, y
    ego = SimpleNamespace(id=1, gear="DRIVE", speed=speed, steering=0., throttle=.15, brake=0.)
    message = SimpleNamespace(main_vehicle=ego, scene_status=SimpleNamespace(sub_scene_name=TASK),
                              traffic_light_groups=())
    steering = deque([0.] * case.lag)
    longitudinal = deque([(speed, .15, 0.)] * 3)
    brakes = deque([0.] * 4)
    start = case.start_time
    previous_phase = None
    passes, illegal, parked = [], [], []
    previous = [0.] * len(FLEET)
    min_edge = min_gap = min_speed = math.inf
    peak_speed = peak_accel = peak_lateral = max_drop = 0.
    moving_peak = 0.
    stopped = 0.
    for frame in range(200 * 30 + 1):
        t = frame * DT
        station = -551. - y
        if start is None and station >= case.start_s:
            start = t
        elapsed = -1. if start is None else t - start
        traffic = list(fleet(case, elapsed))
        message.obstacles = [car for car in traffic
                             if math.hypot(x - car.pos_x, y - car.pos_y) <= case.visibility]
        if case.noise:
            # 保持世界真值和观测分离。只扰动控制器输入，超越时刻与净距仍按真值计算。
            observations = []
            for car in message.obstacles:
                noisy = SimpleNamespace(**vars(car))
                noisy.pos_y += rng.uniform(-case.noise, case.noise)
                noisy.pos_x += rng.uniform(-case.noise, case.noise) * .2
                if 0. < noisy.vel_x < 30.:
                    noisy.vel_x += rng.uniform(-.2, 2.)
                observations.append(noisy)
            rng.shuffle(observations)
            message.obstacles = observations
        ego.speed = speed
        state = VehicleState(x, y, yaw, speed, speed, 0., LENGTH, WIDTH)
        cmd = dispatcher.update(state, message, t)
        if cmd.target_speed_mps is None or isinstance(dispatcher.session.adapter, RouteFallbackAdapter):
            raise AssertionError("未使用专用控制器")
        if cmd.throttle * cmd.brake:
            raise AssertionError("踏板同时输出")

        edge = edges.body_clearance(x, y, yaw, LENGTH / 2, WIDTH / 2)
        gap = min(separation(x, y, yaw, car) for car in traffic)
        min_edge, min_gap = min(edge, min_edge), min(gap, min_gap)
        peak_speed = max(peak_speed, 3.6 * speed)
        if start is not None and t >= start:
            min_speed = min(min_speed, 3.6 * speed)
            moving_peak = max(moving_peak, 3.6 * speed)
            max_drop = max(max_drop, moving_peak - 3.6 * speed)
        for i, car in enumerate(traffic):
            delta = y - car.pos_y
            if previous[i] > 0. >= delta:
                # 在前后两帧中插值，避免把车辆已经齐平后开始的横移误算在超越时刻。
                fraction = previous[i] / (previous[i] - delta)
                pass_x = old_x + fraction * (x - old_x)
                pass_y = old_y + fraction * (y - old_y)
                pass_t = t - (1 - fraction) * DT
                if trace:
                    print(f"  与车辆 {i} 齐平，t={pass_t:.2f} s={-551.-pass_y:.2f} d={pass_x-2995.:+.2f} "
                          f"v={3.6*speed:.1f} km/h")
                if (i == len(FLEET) - 1 or start is None
                        or not 0. <= (pass_t - start) * case.traffic_speed < 110.):
                    parked.append(i)
                else:
                    passes.append(i)
                    # 车头方向向南。地图在 -750 m 后拓宽，最左同向车道边界相应变化。
                    if not (2996.5 if pass_y <= -750. else 2996.25) < pass_x < 3000.:
                        illegal.append(i)
            previous[i] = delta

        phase = (cmd.phase, cmd.left_blinker, cmd.right_blinker)
        if trace and (phase != previous_phase or frame % 15 == 0):
            print(f"t={t:5.2f} s={station:6.1f} d={x-2995.:+5.2f} v={speed*3.6:5.1f} "
                  f"目标={cmd.target_speed_mps*3.6:5.1f} 净距={gap:5.2f} "
                  f"转向={cmd.steering:+.3f} {cmd.phase} "
                  f"{'左' if cmd.left_blinker else '右' if cmd.right_blinker else ''}")
        previous_phase = phase
        stopped = stopped + DT if speed < .05 else 0.
        if station >= 399. or stopped >= 5. or gap <= 0. or edge <= 0. or t >= 200.:
            break

        if case.pedals:
            # 与 test_complex_duplicate_traffic_returns_between_cars_at_speed 的模型一致。
            # 以最新指令作下一帧回显，制动力建立延迟四帧。
            ego.throttle, ego.brake = cmd.throttle, cmd.brake
            brakes.append(cmd.brake)
            brake = brakes.popleft()
            accel = (-55 * brake - .14 if brake or cmd.brake
                     else min(1.9, 13 * cmd.throttle - .15))
        else:
            # 目标速度延迟三帧、一阶响应 0.22 s。常规减速 1.7 m/s²，紧急制动按刹车量加深。
            longitudinal.append((cmd.target_speed_mps, cmd.throttle, cmd.brake))
            goal, ego.throttle, ego.brake = longitudinal.popleft()
            decel = max(1.7, ego.brake * 55.)
            accel = max(-decel, min(1.9, (goal - speed) / .22))
        peak_accel = max(peak_accel, abs(accel))
        speed = max(0., speed + accel * DT)
        steering.append(cmd.steering)
        ego.steering = steering.popleft()
        angle = -.70 * ego.steering
        delta_yaw = speed * math.tan(angle) * DT / (2.7 * (1. + case.loss * speed**2))
        peak_lateral = max(peak_lateral, abs(speed * delta_yaw / DT))
        old_x, old_y = x, y
        x += speed * math.cos(yaw + delta_yaw / 2) * DT
        y += speed * math.sin(yaw + delta_yaw / 2) * DT
        yaw += delta_yaw

    # 176 车道中心 x=2994.75，宽 3.5 m；整个车体横向投影需在其内。
    error = x - 2994.75
    extent = (LENGTH * abs(math.cos(yaw)) + WIDTH * abs(math.sin(yaw))) / 2
    finished = station >= 399. and abs(error) + extent < 1.75
    ok = (finished and min_edge > 0. and min_gap > 0. and passes and not illegal
          and peak_speed <= 60. and peak_accel <= 5. and peak_lateral <= 5.)
    minimum = f"{min_speed:.1f}km/h" if math.isfinite(min_speed) else "无样本"
    print(f"{'通过' if ok else '未通过'} 用时 {t:.2f}s，剩余 {399.-station:.2f}m，"
          f"终点车道偏差 {error:+.2f}m，实线净距 {min_edge:.3f}m，车间净距下界 {min_gap:.3f}m，"
          f"超越移动车 {passes}，其中未在高速道 {illegal}，经过静止车 {parked}，"
          f"车流启动后最低 {minimum}，最大降速 {max_drop:.1f}km/h，峰速 {peak_speed:.1f}km/h，"
          f"纵向峰值 {peak_accel:.2f}m/s²，横向估计峰值 {peak_lateral:.2f}m/s²")
    return bool(ok)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", action="store_true", help="打印状态切换和半秒采样")
    parser.add_argument("--matrix", action="store_true", help="追加参数变化对照")
    parser.add_argument("--pedals", action="store_true", help="按油门和制动指令计算纵向响应")
    parser.add_argument("--lag", type=int, default=3, help="转向延迟帧数，30 Hz")
    parser.add_argument("--loss", type=float, default=STEERING_SPEED_LOSS, help="转向损耗系数")
    parser.add_argument("--start-s", type=float, default=198., help="车流启动所需自车里程，m")
    parser.add_argument("--start-time", type=float, help="按仿真时间启动，覆盖 --start-s，s")
    parser.add_argument("--traffic-speed", type=float, default=8., help="车流纵向速度，m/s")
    parser.add_argument("--visibility", type=float, default=100., help="可见半径，m")
    parser.add_argument("--echo", choices=("local", "world", "zero"), default="local")
    parser.add_argument("--cruise", type=float, default=55., help="调度入口巡航值，km/h")
    args = parser.parse_args()
    numbers = (args.loss, args.start_s, args.start_time, args.traffic_speed, args.visibility, args.cruise)
    if any(v is not None and not math.isfinite(v) for v in numbers):
        parser.error("输入参数必须是有限数值")
    if args.lag < 0 or args.loss < 0 or args.visibility <= 0 or args.traffic_speed <= 0:
        parser.error("延迟和转向损耗须非负，视距和车流速度须为正")
    if not 6. <= args.cruise <= 60.:
        parser.error("巡航值应在 6–60 km/h 范围内")
    case = Case(args.lag, args.loss, args.start_s, args.start_time,
                args.traffic_speed, args.visibility, args.echo, args.cruise, args.pedals)
    cases = [case]
    if args.matrix:
        cases.extend([replace(case, lag=0), replace(case, lag=4),
                      replace(case, loss=case.loss*1.10), replace(case, echo="world"),
                      replace(case, echo="zero"), replace(case, start_time=13.5),
                      replace(case, traffic_speed=7.5), replace(case, traffic_speed=8.1),
                      replace(case, traffic_speed=8.3), replace(case, start_s=196., start_time=None),
                      replace(case, visibility=80.), replace(case, noise=.05), replace(case, noise=.12)])
    data = load_map()
    results = []
    for current in cases:
        print(current)
        results.append(run(data, current, args.trace))
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
