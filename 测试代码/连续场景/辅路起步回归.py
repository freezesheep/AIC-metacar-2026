"""连续场景 4 辅路起步离线闭环。使用本机 lianxu4 地图，无需启动仿真平台。

停车位姿和 P 挡延迟取自 algorithm_20261220_121949_496760.log。动力、阻力、
踏板延迟和前车停留时间为离线假设。按放行至纵速达到 0.1 m/s 计起步时间，
检查 5 s 内起步、前进 2 m 内交给速度环及整个起步过程的纵向加速度（按带符号速度差分）。
"""

import json
import math
import os
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

from metacar.models import ObstacleType, RoadInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "代码" / "算法库"))
from aic_algo import ContinuousDispatcher, VehicleState


DT = 1 / 30
STOP = "车辆紧急停止"
SIDE = "辅路驶入、驶出"
CAR = SimpleNamespace(width=2.18, length=4.814)
X, STOP_Y = -1662., -1039.98
LEAD = SimpleNamespace(id=2, type=ObstacleType.CAR, pos_x=X, pos_y=-1045., ori_z=90.,
                       length=4., width=1.8, vel_x=0., vel_y=0.)


def load_scene():
    folder = (Path(os.environ["APPDATA"]) / "com.i-mylab.metapower-desktop" / "car" / "scenes"
              / "lianxu4" / "SmartCar_Data" / "StreamingAssets" / "mapfile")

    def read(name):
        return json.loads((folder / name).read_bytes())

    pts = [SimpleNamespace(**p) for p in read("tpoint")]
    scenes = [SimpleNamespace(name=name, start_point=pts[i], end_point=pts[i + 1])
              for i, name in ((14, STOP), (16, SIDE), (18, "车辆变道"))]
    if (math.hypot(pts[15].x - X, pts[15].y - STOP_Y) > .1
            or math.hypot(pts[16].x - X, pts[16].y - STOP_Y + 25.) > .1):
        raise ValueError("本机检查点已变化，请核对连续场景 4 的停车位置和辅路入口")
    roads = [RoadInfo.model_validate(rd) for rd in read("mapd")]
    route = [(p["x"], p["y"]) for p in read("route")]
    return SimpleNamespace(roads=roads, sub_scenes=scenes), route


def step(dispatcher, scene, t, y, speed, gear, oil, brake, obstacles=()):
    state = VehicleState(X, y, -math.pi/2, abs(speed), speed, 0., CAR.length, CAR.width,
                         longitudinal_speed_mps=speed)
    ego = SimpleNamespace(id=1, gear=gear, throttle=oil, brake=brake, speed=abs(speed), steering=0.)
    message = SimpleNamespace(scene_status=SimpleNamespace(sub_scene_name=scene),
                              main_vehicle=ego, obstacles=obstacles, traffic_light_groups=())
    return dispatcher.update(state, message, t)


def prepare_stop(dispatcher):
    gear = "DRIVE"
    for frame in range(180):
        cmd = step(dispatcher, STOP, frame * DT, STOP_Y, 0., gear, 0.,
                   1. if gear == "PARKING" else 0., (LEAD,))
        if cmd.gear == "P":
            gear = "PARKING"
    if cmd.gear != "P" or cmd.throttle:
        raise AssertionError("紧急停止末帧应驻车")


def run(static, route, delay, gain, breakaway, *, shift=18, release=0, lead_frames=0, speed=0., lag=0):
    dispatcher = ContinuousDispatcher(static, CAR, route, cruise_speed_kmh=55., curve_lateral_accel_mps2=3.5)
    y = static.sub_scenes[1].start_point.y
    if shift:
        prepare_stop(dispatcher)
        y = STOP_Y
    # 指令先量化回显，轮端力可再延迟 lag 帧建立。
    initial = (.004 if speed else 0., 0.)
    pending, wheels = deque([initial] * delay), deque([initial] * lag)
    distance = accel = peak = 0.
    first_move = handoff = None
    for frame in range(round(25 / DT)):
        oil, brake = pending.popleft()
        gear = "PARKING" if frame < shift else "DRIVE"
        if frame < shift:
            brake = 1.
        elif frame < shift + release:
            brake = .003  # D 挡已经回显，仍有微量残余制动。
        obstacles = (LEAD,) if frame < lead_frames else ()
        cmd = step(dispatcher, SIDE, frame * DT, y - distance, speed, gear, oil, brake, obstacles)
        if cmd.gear != "D" or cmd.throttle * cmd.brake:
            raise AssertionError("未持续请求 D 挡或油刹冲突")
        if cmd.throttle and (gear == "PARKING" or brake > 0. or obstacles):
            raise AssertionError("未解除驻车、制动或前方阻挡即给油")
        if first_move is None and speed >= .1:
            first_move = (frame - max(shift + release, lead_frames)) * DT
        if first_move is not None and speed < .02:
            raise AssertionError("起步后重新停下")
        tracker = dispatcher.session.adapter.controller.tracker
        if handoff is None and speed > .03 and tracker.standing_start is None:
            handoff = distance
        pending.append((round(cmd.throttle, 3), round(cmd.brake, 3)))
        wheels.append((oil, brake))
        oil, brake = wheels.popleft()

        # 假设起步增益随速度回落，轮端力按一阶惯性建立。直线路段只积分纵向速度。
        if gear == "PARKING" or (speed < .01 and oil < breakaway):
            # 轮端滞后组加入日志中曾观测到的微小负纵速，检验过零时的差分。
            accel = 0.
            new_speed = -.004 if lag and gear == "DRIVE" and not brake else 0.
        else:
            traction = 125. + (gain - 125.) * max(0., 1. - speed / .85)
            traction = 12. + (traction - 12.) * min(1., max(0., 5. - speed))
            accel += (traction * oil - 48. * brake - .26 - accel) * DT / .095
            new_speed = max(0., speed + accel * DT)
        signed = (new_speed - speed) / DT
        peak = max(peak, signed, key=abs)
        speed = new_speed
        distance += speed * DT
        # 提前接管需穿过起点进入辅路，入口直接接管至少向前行驶 6 m。
        if distance >= 6. and cmd.station_m >= 1.:
            break
    else:
        raise AssertionError(f"未能正常进入辅路，前进 {distance:.2f} m，末速度 {speed:.2f} m/s")
    if first_move is None or first_move > 5. or handoff is None or handoff > 2. or abs(peak) >= 5.:
        raise AssertionError(f"起步 {first_move} s，交接 {handoff} m，峰值 {peak:+.2f} m/s²")
    return first_move, handoff, peak


def main():
    data = load_scene()
    for delay, gain, threshold in ((1, 340., .004), (4, 475., .005), (7, 760., .006)):
        for name, kwargs in (
            ("提前接管", {}),
            ("前车延迟离开", dict(lead_frames=42)),
            ("松刹延迟", dict(shift=24, release=5)),
            ("轮端滞后及轻微后移", dict(lag=14)),
            ("入口静止", dict(shift=0)),
            ("带速进入", dict(shift=0, speed=1.2)),
        ):
            label = f"{name} 回显 {delay} 帧，起步阈值 {threshold:.3f}"
            try:
                start, handoff, peak = run(*data, delay, gain, threshold, **kwargs)
            except AssertionError as error:
                raise AssertionError(f"{label}，{error}") from error
            print(f"{label}，起步 {start:.2f} s，交接 {handoff:.2f} m，峰值 {peak:+.2f} m/s²")


if __name__ == "__main__":
    main()
