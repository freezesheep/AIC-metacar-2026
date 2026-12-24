"""本机连续场景 5 十字路口的纵向闭环测试，不连接平台。

使用平台地图、任务适配器和 30 Hz 的简化踏板模型。初始条件取自
algorithm_20261214_131446_698156.log 的 33.25、36.80、37.31、39.42 和 45.38 s。
从前车让开后起算，不模拟前车、横向交通和前一元素。每组重新初始化控制器。
参照 test_library.py 的制动响应和静摩擦模型。实际车辆低速牵引、制动增益、
换挡与灯色倒计时精度未知，结果只用于比较算法，不能等同平台复跑或得分。

直接运行测试一组绿末接近，--matrix 增加变速、无倒计时、制动延迟和恢复场景。
--stress 单独组合三档延迟和三档制动增益，--trace 显示状态变化及每半秒采样。
车头在线前为正，越线为负。起步时间取绿灯恢复至达到 0.3 m/s 的间隔。
车头通过停止线 6 m 后结束，不表示主车已驶过整个路口。
"""

import argparse
import json
import math
import os
import sys
from collections import deque
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS

from metacar.models import RoadInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "代码" / "算法库"))
from aic_algo import AdapterContext, Element, VehicleState, build_adapter, get_spec
from aic_algo.core.adapters import TaskControllerAdapter


NAME = "十字路口通行"
DT = 1. / 30
LENGTH, WIDTH = 4.814, 2.18


@dataclass(frozen=True)
class Case:
    name: str = "绿末接近"
    gap: float = 10.85             # 车头距停止线，m
    speed: float = 5.177           # GNSS 纵向速度，m/s
    throttle: float = 0.
    brake: float = .025
    accel: float = -.48
    green_left: float = 2.62       # 初始绿灯剩余时间，s
    red: float = 15.03
    countdown: bool = True
    lag: int = 3                   # 指令至轮端力开始建立的帧数
    brake_gain: float = 48.
    stuck: bool = False            # 第一次绿灯起步强制失效，直到再次确认 P→D
    breakaway: float = .007        # 轮端起步阈值，正无穷模拟动力完全失效
    recovery: bool = False         # 起始已越线或制动距离不足，单独检查是否止损
    through: bool | None = False   # True 直接通过，False 停车再起步，None 按过线时的灯色判定


def timing_cases():
    """含绿灯途中放行和绿末临界时刻。以车头首次过线的信号判定是否闯红灯。"""
    for lag, gain in ((2, 32.), (4, 46.), (6, 55.)):
        for gap, speed in ((8., 3.33), (12., 5.), (22., 7.), (38., 10.), (72., 14.5), (90., 55/3.6)):
            for left in (*range(13), 14, 16):
                yield Case(f"时序 距线{gap:.0f}m 余绿{left}s", gap, speed, 0., 0., 0., left, red=6.,
                           lag=lag, brake_gain=gain, through=None)
        for i in range(17):
            left = 3. + .1 * i
            yield Case(f"临界 余绿{left:.1f}s", green_left=left, lag=lag, brake_gain=min(gain, 54.), through=None)


def cases(stress=False):
    approaches = (Case("较远", 28.77, 5.091, .002, 0., -.30, 6.17),
                  Case("近线", 8.37, 4.422, 0., .026, -1.50, 2.11),
                  Case("无倒计时", green_left=.40, countdown=False),
                  Case("绿末无倒计时", countdown=False),
                  Case("已亮红灯", speed=4.2, green_left=0., countdown=False))
    crossings = (Case("绿灯直行", green_left=12., through=True),
                 Case("无倒计时直行", green_left=12., countdown=False, through=True))
    if stress:
        for sample, lag, gain in product((Case(), *approaches, *crossings), (2, 4, 6), (36., 48., 54.)):
            yield replace(sample, lag=lag, brake_gain=gain)
        return
    yield Case()
    for sample in approaches:
        for lag, gain in ((2, 36.), (4, 48.), (6, 54.)):
            yield replace(sample, lag=lag, brake_gain=gain)
    yield Case("强制重试", stuck=True)
    yield from crossings
    # 截至变红时剩余 1.10 m，11.4 km/h 下已不能兼顾常规减速和线前停车。
    # 不把这种工况记为正常停车通过。只统计越线距离与停车后的行为。
    yield Case("突变红灯", 1.10, 3.16, .011, 0., -.21, 0., countdown=False, recovery=True)
    stalled = Case("越线静止", -3.81, 0., .005, 0., 0., 0., red=9.07, breakaway=.008, recovery=True)
    yield stalled
    yield replace(stalled, name="动力完全失效", breakaway=math.inf)


def load_map():
    folder = (Path(os.environ["APPDATA"]) / "com.i-mylab.metapower-desktop" / "car"
              / "scenes" / "lianxu5" / "SmartCar_Data" / "StreamingAssets" / "mapfile")

    def read(name):
        return json.loads((folder / name).read_bytes())

    points = [(p["x"], p["y"]) for p in read("tpoint")]
    route = tuple((p["x"], p["y"]) for p in read("route"))
    roads = [RoadInfo.model_validate(p) for p in read("mapd")]
    stop = next(road.stop_line for road in roads if str(road.id) == "0")
    if (points[16:18] != [(2994., -33.), (2994., -550.)]
            or len(stop) != 2 or any(p.y != -480. for p in stop)):
        raise ValueError("本机地图与测试初始条件不匹配")
    element = Element(NAME, points[16], points[17], route, index=8)
    ctx = AdapterContext(element, NS(roads=roads, sub_scenes=()), NS(length=LENGTH, width=WIDTH),
                         route, extra=dict(heading_rad=-math.pi/2, ego_id=1, cruise_speed_kmh=55.,
                                           curve_lateral_accel_mps2=3.5))
    # 复用静态地图规划，所有动态状态由每个用例自己的适配器维护。
    driver = build_adapter(get_spec(NAME), ctx)
    if not isinstance(driver, TaskControllerAdapter):
        raise AssertionError("未使用专用十字路口控制器")
    plan = driver.controller.curve_plan
    ctx.extra["prepared_curve_plan"] = plan
    x, y, _ = plan.path.point_at(driver.controller.stop_line_station)
    if math.dist((x, y), (2995., stop[0].y)) > .01:
        raise AssertionError("停止线投影与日志不匹配")
    return ctx, x, y


def run(data, case, trace=False):
    context, x, stop_y = data
    signal = NS(road_id="1", id="4", position=NS(x=x, y=stop_y - 40.5))
    ego = NS(id=1, gear="DRIVE", throttle=case.throttle, brake=case.brake, steering=0.)
    message = NS(main_vehicle=ego, obstacles=(), traffic_light_groups=[NS(traffic_lights=[signal])])
    adapter = build_adapter(get_spec(NAME), replace(context, message=message))
    if not isinstance(adapter, TaskControllerAdapter):
        raise AssertionError("任务适配失败")
    release = case.green_left + case.red
    gap, v, a = case.gap, case.speed, case.accel
    pending = deque([(ego.throttle, ego.brake)] * (case.lag - 1))
    worst, red_gas, parked, stalled = 0., 0., None, case.stuck
    launching = retry = stopped_on_green = False
    permanent = math.isinf(case.breakaway)
    max_probe, last_probe = 0., None
    previous, crossed, restart, red_gap = None, None, None, None
    entered_early = False
    for frame in range(math.ceil((release + 15.) / DT)):
        t = frame * DT
        red = case.green_left <= t < release
        signal.straight_state = "red" if red else "green"
        end = case.green_left if t < case.green_left else (release if red else release + 15.)
        signal.straight_remaining_time = end - t if case.countdown else None
        state = VehicleState(x, stop_y + gap + LENGTH/2, -math.pi/2, v, v, 0., LENGTH, WIDTH)
        cmd = adapter.update(state, t, DT, message)
        if adapter.controller.signal.state != signal.straight_state or cmd.throttle * cmd.brake:
            raise AssertionError("灯色绑定错误或踏板同时生效")
        if case.recovery and gap < 0. and cmd.gear == "P":
            raise AssertionError("越线后不得驻车换挡")
        if (case.through or entered_early) and v < .01:
            stopped_on_green = True
        if t >= release and cmd.throttle > 0. and v < .01:
            max_probe = max(max_probe, cmd.throttle)
            last_probe = t - release
        if red:
            red_gap = gap if red_gap is None else min(red_gap, gap)
            # 线前以低速调整停车点时允许轻微给油，停车之后和过线后不能重新加速。
            if gap <= 0. or v < .01 or parked is not None:
                red_gas = max(red_gas, cmd.throttle)
            if v < .01:
                parked = gap
        if t >= release and restart is None and v >= .3:
            restart = t - release
        current = signal.straight_state, cmd.phase, cmd.gear
        if trace and (current != previous or frame % 15 == 0):
            print(f"  {t:5.2f}s {signal.straight_state:5} 线前 {gap:+6.2f}m {v*3.6:5.1f}km/h "
                  f"目标 {cmd.target_speed_mps*3.6:4.1f} 油 {cmd.throttle:.4f} 刹 {cmd.brake:.3f} "
                  f"{cmd.gear} {cmd.phase}")
        previous = current
        # 踏板和挡位下一帧回显，轮端力有额外延迟。只有绿灯期间完成驻车重试才解除强制停滞。
        if t >= release and ego.gear == "DRIVE" and cmd.gear == "P":
            retry = True
        if retry and ego.gear == "PARKING" and cmd.gear == "D":
            stalled = False
        ego.gear = "PARKING" if cmd.gear == "P" else "DRIVE"
        ego.throttle = round(cmd.throttle, 3)
        ego.brake = 1. if cmd.gear == "P" else round(cmd.brake, 3)
        pending.append((ego.throttle, round(cmd.brake, 3)))
        gas, brake = pending.popleft()
        # 低速滑行时日志中 0.0054 油门仍会掉速。只有突破静摩擦后，才施加起步大增益。
        if cmd.gear == "P" or (v < .01 and (stalled or gas < case.breakaway)):
            a = 0.
            new_v = 0.
            launching = False
        else:
            launching = v < .01 or (launching and v < 2.)
            gain = 12. + (475. - 12.) * (1. - v / 2.) if launching else 12.
            a += (gain * gas - case.brake_gain * brake - .26 - a) * DT / .095
            new_v = max(0., v + a * DT)
        worst = max(worst, abs(new_v - v) / DT)
        v = new_v
        gap -= v * DT
        if red:
            red_gap = min(red_gap, gap)
        if gap < 0 and crossed is None and not case.recovery:
            crossed = "红" if red else "绿"
            entered_early = t < case.green_left
        if gap < -6. and (case.through is not False or t >= release):
            break
    moved = gap < -6. and (case.through is not False or restart is not None)
    if permanent:
        good = (not moved and red_gas == 0. and .007 <= max_probe <= .008
                and last_probe is not None and last_probe < 10. and cmd.throttle == 0.)
    elif case.through or (case.through is None and entered_early):
        good = moved and entered_early and crossed == "绿" and not stopped_on_green
    elif case.through is None:
        # 红灯短于停车过程时，只需在线前等到转绿再过线。实际停车时仍检查 0~3 m。
        good = (moved and crossed == "绿" and red_gap is not None and red_gap > 0.
                and (parked is None or 0. < parked <= 3.) and red_gas == 0.)
    elif case.recovery:
        good = moved and parked is not None and red_gas == 0.
    else:
        good = (moved and crossed == "绿" and parked is not None and 0. < parked <= 3.
                and red_gap > 0. and red_gas == 0.)
    good = good and worst <= 5.
    stop = "--" if parked is None else f"{parked:+.2f}"
    gap_text = "--" if red_gap is None else f"{red_gap:+.2f}"
    recovery = "直行" if entered_early else ("未起步" if restart is None else f"{restart:.2f}s")
    if permanent and last_probe is not None:
        recovery = f"最后探测 {last_probe:.2f}s，最大油门 {max_probe:.4f}"
    if stopped_on_green:
        recovery = "中途停滞"
    print(f"{'通过' if good else '未通过'} {case.name} 初速 {case.speed*3.6:.1f}km/h "
          f"延迟 {case.lag}帧 制动增益 {case.brake_gain:.0f} 红灯线前最小 {gap_text}m "
          f"停车 {stop}m 停后或越线红灯油门 {red_gas:.4f} 峰值 {worst:.2f}m/s² 绿灯后 {recovery} "
          f"通过线后6m {'是' if moved else '否'}")
    return good


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--matrix", action="store_true", help="执行 22 组变化与恢复测试")
    mode.add_argument("--stress", action="store_true", help="执行 72 组延迟及制动力交叉组合")
    mode.add_argument("--timing", action="store_true", help="执行 321 组车速、距离和信号时序组合")
    parser.add_argument("--trace", action="store_true", help="显示过程采样")
    args = parser.parse_args()
    data = load_map()
    suite = cases(args.stress) if args.matrix or args.stress else (Case(),)
    if args.timing:
        suite = timing_cases()
    results = [run(data, case, args.trace) for case in suite]
    print(f"通过 {sum(results)}/{len(results)} 组。")
    if args.matrix:
        print("越线处置单验停车与恢复，动力完全失效单验撤销油门。")
    raise SystemExit(0 if all(results) else 1)
