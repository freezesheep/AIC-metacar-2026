"""单项平行泊车从静止起步后的第二次补油，离线验证。

先用 fixtures 中的真实位姿、纵速与踏板回显重放超限片段，只比较控制器输出。
闭环从首次明显前移后的第一帧掉速接手，之后不再输入原轨迹。低速牵引力、
阻力和响应延迟均为压力测试假设。另加 --parking 时使用本机单项地图和
已有的泊车动力模型，独立验证从静止到入位驻车的完整过程。
默认检查 18 组，传入 --stress 扩展至 270 组（含默认工况）。
"""

import argparse
import csv
import math
import sys
from collections import deque
from copy import deepcopy
from itertools import product
from pathlib import Path
from types import SimpleNamespace

LIBRARY = Path(__file__).resolve().parents[2] / "代码" / "算法库"
sys.path.insert(0, str(LIBRARY))
from aic_algo.tasks.parallel_parking.drive import ParallelApproachTracker


LAUNCH_SAMPLE = Path(__file__).resolve().parent / "fixtures" / "parallel_launch.csv"
DT = 1 / 30


def replay():
    tracker = ParallelApproachTracker()
    history, commands = [], []
    elapsed = previous = 0.
    start = None
    # 12/20 17:46 单项起步至超限的 104 帧均在 D 挡，无制动，目标恒为 15 km/h。
    target = 15. / 3.6
    for row in csv.DictReader(LAUNCH_SAMPLE.read_text(encoding="utf-8").splitlines()):
        dt, speed = float(row["dt"]), float(row["speed_mps"])
        recorded = float(row["throttle"])
        if history:
            elapsed += dt
        state = SimpleNamespace(x=float(row["x"]), y=float(row["y"]),
                                yaw_rad=float(row["heading"]), speed_mps=speed)
        echo = float(row["throttle_echo"]), 0.
        oil, brake = tracker.drive(target, state, elapsed, dt, "D", echo[1], echo[0])
        # 起步历史能作为闭环的初值，前提是控制器在此前仍给出原车的指令。
        if start is None and (abs(oil - recorded) > .000051 or brake):
            raise AssertionError(f"{elapsed:.3f} s 首轮起步指令已变化，需重新核对闭环初值")
        history.append(echo)
        commands.append((round(oil, 3), round(brake, 3)))
        accel = (speed - previous) / dt
        previous = speed
        if start is None and speed > .2 and accel < 0.:
            start = (deepcopy(tracker), state, target, elapsed, history.copy(), commands.copy())
            recorded_max = replay_max = 0.
        if start is not None:
            recorded_max = max(recorded_max, recorded)
            replay_max = max(replay_max, oil)
        if accel > 5. and start is not None:
            print(f"历史峰值 {accel:+.2f} m/s²，第二次补油最大指令记录 {recorded_max:.5f}，"
                  f"回放 {replay_max:.5f}。闭环从 {start[3]:.2f} s、{start[1].speed_mps:.3f} m/s 开始")
            return start
    raise ValueError("回归样本中没有找到起步后先掉速再加速超限的片段")


def run(start, echo_delay, wheel_delay, gain, deadband=.0068, drag=.27):
    tracker, state, target, elapsed, history, commands = deepcopy(start)
    pending = deque(commands[-echo_delay:])
    wheels = deque(history[-wheel_delay:])
    speed = minimum = state.speed_mps
    distance = peak = drive_accel = 0.
    for _ in range(round(8. / DT)):
        echo = pending.popleft()
        wheels.append(echo)
        oil, brake = wheels.popleft()
        # 日志中滑行约 -0.27 m/s²，回显约 0.008 开始恢复车速。用低速死区和
        # 一阶惯性模拟轮端响应，增益随车速上升而减小。保留全部纵向加速度。
        threshold = deadband + .001 * min(1., speed / .45)
        traction = gain * max(0., oil - threshold) / max(1., (speed / .8) ** 1.8)
        drive_accel += .4 * (traction - drive_accel)
        next_speed = speed + (drive_accel - drag - 42. * brake) * DT
        peak = max(peak, (next_speed - speed) / DT, key=abs)
        speed = next_speed
        minimum = min(minimum, speed)
        distance += speed * DT
        if speed < .03 or speed >= 2.5:
            break
        elapsed += DT
        state.x += speed * DT * math.cos(state.yaw_rad)
        state.y += speed * DT * math.sin(state.yaw_rad)
        state.speed_mps = speed
        oil, brake = tracker.drive(target, state, elapsed, DT, "D", echo[1], echo[0])
        if not (0. <= oil <= 1. and 0. <= brake <= 1.) or oil * brake:
            raise AssertionError("输出的油门和制动指令无效或同时非零")
        pending.append((round(oil, 3), round(brake, 3)))
    return peak, minimum, speed, distance


def check_parking():
    """单项直接使用 ParkingAdapter，复用连续场景测试的车辆模型及车身净空检查。"""
    import json
    import os
    from metacar.models import RoadInfo
    from aic_algo import AdapterContext, Element, build_adapter, get_spec
    from 场景2平行泊车回归 import drive, obstacle

    folder = (Path(os.environ["APPDATA"]) / "com.i-mylab.metapower-desktop" / "car" / "scenes"
              / "pingxingchedaoboche" / "SmartCar_Data" / "StreamingAssets" / "mapfile")
    route = tuple(SimpleNamespace(**point) for point in json.loads((folder / "route").read_bytes()))
    static = SimpleNamespace(route=route, sub_scenes=(object(),), roads=[
        RoadInfo.model_validate(road) for road in json.loads((folder / "mapd").read_bytes())])
    element = Element("平行车道泊车", (-6.35, 30.), (-9.78, -2.84), tuple((p.x, p.y) for p in route))
    if math.dist(element.start, element.route[0]) > .1:
        raise ValueError("单项地图起点已变化，请核对日志中的车位及邻车位置")
    yaw = -math.pi / 2
    car = SimpleNamespace(length=4.814, width=2.18)
    objects = (obstacle(-1, *element.end, True), obstacle(2, -9.78, -8.97), obstacle(3, -9.78, 3.79))
    objects[1].width = 1.69
    for obj in objects:
        obj.ori_z = 90.
    results = []
    configs = ((1, .14, 90, 32), (3, .18, 175, 40), (4, .24, 205, 50), (6, .30, 240, 55))
    for config, load in product(configs, (.003, .006)):
        message = SimpleNamespace(main_vehicle=SimpleNamespace(id=1, steering=0.), obstacles=objects)
        ctx = AdapterContext(element, static, car, element.route, message, dict(
            heading_rad=yaw, ego_id=1, start_xy=element.start, cruise_speed_kmh=15.))
        adapter = build_adapter(get_spec(element.name), ctx)
        # 单项从第一帧就接管，没有连续场景的提前规划阶段。
        entry = SimpleNamespace(native=adapter, parallel_preview=None, ctx=ctx, update=adapter.update)
        _, peak, elapsed, _ = drive(entry, (*element.start, yaw, 0., 0.), "单项",
                                    *config, load, slot_yaw=yaw)
        if elapsed > 60.:
            raise AssertionError(f"单项泊车超过 60 s 时限，用时 {elapsed:.2f} s")
        results.append((peak, elapsed))
    peaks, durations = zip(*results)
    print(f"单项完整泊车 {len(results)} 组，峰值 {max(peaks):.3f} m/s²，"
          f"用时 {min(durations):.2f}～{max(durations):.2f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress", action="store_true", help="额外扫描油门死区和滑行减速度")
    parser.add_argument("--parking", action="store_true", help="另用单项地图检查入位与驻车")
    args = parser.parse_args()
    stress = args.stress
    start = replay()
    bands = (.005, .0058, .0063, .0068, .0073) if stress else (.0068,)
    drags = (.22, .27, .32) if stress else (.27,)
    results, failed = [], []
    conditions = product((1, 2), (3, 4, 5), (2800, 3400, 3700), bands, drags)
    for delay, lag, gain, deadband, drag in conditions:
        peak, minimum, speed, distance = run(start, delay, lag, gain, deadband, drag)
        summary = (f"回显 {delay} 帧，轮端另滞后 {lag} 帧，增益 {gain}，死区基值 {deadband:.4f}，"
                   f"滑行减速度 {drag:.2f} m/s²，峰值 {peak:+.3f} m/s²，"
                   f"最低速度 {minimum:.3f} m/s，末速 {speed:.2f} m/s，前进 {distance:.2f} m")
        if not stress:
            print(summary)
        results.append((abs(peak), minimum, speed, distance))
        # 提前达到 2.5 m/s 即结束。跑满 8 秒时还需核验前进距离，防止只靠惯性滑行。
        moving = speed >= 2.5 or (speed >= 1. and distance >= 3.)
        if not (abs(peak) < 5. and minimum >= .03 and moving):
            failed.append(summary)
    peaks, minima, ends, distances = zip(*results)
    print(f"闭环 {len(peaks)} 组，失败 {len(failed)} 组，最大绝对纵向加速度 {max(peaks):.3f} m/s²，"
          f"最低速度 {min(minima):.3f} m/s，最低末速 {min(ends):.3f} m/s，最短距离 {min(distances):.2f} m")
    if failed:
        raise AssertionError(f"首个失败工况为 {failed[0]}")
    if args.parking:
        check_parking()
