"""连续场景 2（二）平行泊车离线闭环。需要本机已安装 lianxu2_02 地图。

交接与滑停位姿参考 algorithm_20261219_193036_967810。邻车、动力死区、踏板和
转向迟滞为模拟条件。每帧按有方向的车速差检查加速度，包含换挡与最后驻车。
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
from aic_algo import AdapterContext, Element, VehicleState, build_adapter, get_spec
from aic_algo.tasks.slope_parking.planner import Pose, clear, fits
from tests.test_parallel_recovery import forward_effort


def load_scene(name="lianxu2_02", expected_end=(1585., -3.8)):
    folder = (Path(os.environ["APPDATA"]) / "com.i-mylab.metapower-desktop" / "car"
              / "scenes" / name / "SmartCar_Data" / "StreamingAssets" / "mapfile")

    def read(name):
        return json.loads((folder / name).read_bytes())

    points = [(p["x"], p["y"]) for p in read("tpoint")]
    if math.dist(points[-1], expected_end) > .1:
        raise ValueError("地图终点已变化，请核对车位和邻车位置")
    count = len(points) // 2
    static = SimpleNamespace(route=tuple(SimpleNamespace(**p) for p in read("route")),
                             sub_scenes=(object(),) * count,
                             roads=[RoadInfo.model_validate(road) for road in read("mapd")])
    return static, Element("平行车道泊车", *points[-2:], tuple(points[-2:]), index=count - 1)


def obstacle(key, x, y, slot=False):
    kind = ObstacleType.PARKING_SLOT if slot else ObstacleType.CAR
    return SimpleNamespace(id=key, type=kind, pos_x=x, pos_y=y, ori_z=0., vel_x=0., vel_y=0.,
                           length=5.5 if slot else 4., width=2.5 if slot else 1.81)


def run(static, element, entry, delay, lag, gain, brake_gain, load):
    cx, cy = element.end
    objects = (obstacle(-1, cx, cy, True), obstacle(2, cx - 6., cy), obstacle(3, cx + 6., cy))
    car = SimpleNamespace(length=4.814, width=2.18)
    message = SimpleNamespace(main_vehicle=SimpleNamespace(id=1, steering=0.), obstacles=objects)
    ctx = AdapterContext(element, static, car, element.route, message, dict(
        heading_rad=0., ego_id=1, start_xy=(1530.25, 0.), cruise_speed_kmh=55.))
    adapter = build_adapter(get_spec(element.name), ctx)
    x, y, yaw, speed = 1530.25, 0., 0., 4.109
    if entry in ("滚动交接", "滑停重启", "近点重启"):
        x, y, yaw, speed = ((1567.44, .76, math.radians(3.9), .628) if entry == "滚动交接"
                            else (1568.26, .77, math.radians(2.2), 0.))
        # 从旧日志的两个问题点单独接续，避免提前规划成功后覆盖不到低速恢复。
        pose = SimpleNamespace(x=x, y=y, yaw_rad=yaw)
        adapter.native = adapter._parking_adapter(pose, message, adapter.route, adapter.stage_station_m)
        controller = adapter.native.controller
        if entry == "近点重启":
            # 停车点前还有半米，超过可直接换挡的距离，但目标车速已降到 1 m/s 以下。
            x, y, yaw = controller.path.point_at(controller.stage_station_m - .55)
        controller.prepare_rolling_approach(speed, 0., 0.)

    return drive(adapter, (x, y, yaw, speed, 0.), entry, delay, lag, gain, brake_gain, load)


def drive(adapter, initial, entry, delay, lag, gain, brake_gain, load, *,
          slot_yaw=0., detect_m=20., require_pull_up=False, initial_gear="D"):
    """沿车位纵轴度量进场距离，按回显延迟推进车辆并检查整段车身轨迹。"""
    car, message = adapter.ctx.car, adapter.ctx.message
    objects = message.obstacles
    cx, cy = adapter.ctx.element.end
    x, y, yaw, speed, steering = initial
    dt = 1 / 30
    pedals = deque([(.007 if speed > 1. else 0., 0.)] * delay)
    gears = {"D": "DRIVE", "R": "REVERSE", "P": "PARKING"}
    gear = request = initial_gear
    changed_at = -1
    reversed_once = False
    pulled_up = False
    peak, handoff = 0., None
    history = []
    future = None
    for frame in range((200 if require_pull_up else 120) * 30):
        now = frame * dt
        oil, brake = pedals.popleft()
        message.main_vehicle = SimpleNamespace(id=1, gear=gears[gear], throttle=oil, brake=brake,
                                               steering=steering)
        distance = (cx - x) * math.cos(slot_yaw) + (cy - y) * math.sin(slot_yaw)
        message.obstacles = () if entry == "晚识别" and distance > detect_m else objects
        state = VehicleState(x, y, yaw, abs(speed), speed, 0., car.length, car.width,
                             longitudinal_speed_mps=speed)
        if adapter.parallel_preview is not None:
            if future is not adapter.parallel_preview:
                future, ready = adapter.parallel_preview, now + .55
            if now >= ready:
                # 离线循环比实时时钟快。仅测试端给后台规划器留出实际计算时间。
                future.result(timeout=10.)
        cmd = adapter.update(state, now, dt, message)
        history.append(Pose(x, y, yaw))
        if cmd.throttle and cmd.brake:
            raise AssertionError(f"{now:.2f} s 同时给油和制动")
        if adapter.native and handoff is None:
            handoff = speed * 3.6
            controller = adapter.native.controller
            if entry == "提前滑停" and math.hypot(x - initial[0], y - initial[1]) > .5:
                raise AssertionError("没有从实际滑停点附近接入泊车路线")
        if adapter.native and controller.phase == "blocked":
            raise AssertionError(f"{now:.2f} s 路径受阻，位姿 {history[-1]}，{controller.notes[-1:]}")
        if entry == "提前规划" and not reversed_once and abs(speed) < .05 and distance > 0.:
            raise AssertionError(f"进场途中滑停，距车位 {distance:.2f} m")
        if gear == "D" and reversed_once and speed > .02:
            pulled_up = True
        if cmd.done:
            if require_pull_up and not (controller.pull_up and pulled_up):
                raise AssertionError("紧凑车位未执行倒车后的前进对正")
            if not reversed_once or gear != "P" or abs(speed) > .01:
                raise AssertionError("没有完成倒车入位和驻车")
            if not fits(history[-1], controller.reverse_car, controller._rear_axle_slot(), .02):
                raise AssertionError("车身未完全进入车位")
            obstacles = controller._reverse_obstacles()
            for pose in history:
                if not clear(pose, controller.reverse_car, obstacles, ()):
                    raise AssertionError(f"车身触碰邻车或道路边界，位姿 {pose}")
            return handoff, peak, now, math.hypot(x - cx, y - cy)
        pedals.append((round(cmd.throttle, 3), round(cmd.brake, 3)))
        if request != cmd.gear:
            if (require_pull_up and reversed_once and cmd.gear in ("D", "P")
                    and (abs(speed) > .015 or abs(cmd.steering) > .02 or cmd.throttle)):
                raise AssertionError(f"{now:.2f} s 未停稳回正就请求 {cmd.gear} 挡")
            request, changed_at = cmd.gear, frame
        if gear != request and frame - changed_at >= 3:
            gear = request
        v = abs(speed)
        if gear == "R":
            reversed_once = True
            effort = 155. * max(0., oil - .003 - .003 * abs(steering))
        else:
            effort = forward_effort(v, oil, gain, load if distance < 29. else 0.)
        drag = .18 + .06 * v + .30 * steering**2 * v + brake_gain * brake
        new_v = max(0., v + dt * (effort - drag))
        new_speed = {"D": new_v, "R": -new_v, "P": 0.}[gear]
        accel = (new_speed - speed) / dt
        peak = max(peak, abs(accel))
        if peak >= 5.:
            raise AssertionError(f"{now:.2f} s {cmd.phase} 加速度 {accel:+.3f} m/s²")
        steering += (cmd.steering - steering) * min(1., dt / lag)
        old_yaw, speed = yaw, new_speed
        yaw += speed * math.tan(-.67 * steering) / 2.7 * dt
        x += speed * math.cos((old_yaw + yaw) / 2) * dt + 1.5 * (math.cos(yaw) - math.cos(old_yaw))
        y += speed * math.sin((old_yaw + yaw) / 2) * dt + 1.5 * (math.sin(yaw) - math.sin(old_yaw))
    raise AssertionError(f"超时，阶段 {cmd.phase}，剩余 {cmd.remaining_m:.2f} m")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    scene, parking = load_scene()
    peaks = []
    for mode in ("提前规划", "晚识别", "滚动交接", "滑停重启", "近点重启"):
        for config in ((1, .14, 90, 32), (3, .18, 175, 40), (4, .24, 205, 50), (6, .30, 240, 55)):
            for resistance in (0., .023):
                handoff, peak, duration, error = run(scene, parking, mode, *config, resistance)
                print(f"{mode} 延迟 {config[0]} 帧 阻力 {resistance:.3f} 交接 {handoff:.1f} km/h "
                      f"峰值 {peak:.3f} m/s² 用时 {duration:.1f} s 中心误差 {error:.3f} m", flush=True)
                peaks.append(peak)
    print(f"{len(peaks)} 组完成，最大绝对纵向加速度 {max(peaks):.3f} m/s²")
