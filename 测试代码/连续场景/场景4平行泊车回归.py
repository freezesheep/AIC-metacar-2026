"""连续场景 4 的紧凑平行车位。使用安装地图和 210703、213550 日志位姿，动力与延迟为模拟值。"""

import logging
import math
from types import SimpleNamespace

from 场景2平行泊车回归 import drive, load_scene, obstacle
from aic_algo import AdapterContext, build_adapter, get_spec


def run(static, element, entry, delay, lag, gain, brake_gain, load):
    objects = (obstacle(-1, *element.end, True), obstacle(-711744, -2154., -1386.37),
               obstacle(-712754, -2154., -1375.20))
    for obj in objects:
        obj.ori_z = 270.
    objects[-1].width = 1.69
    start = (-2154.79, -1453.13, math.radians(87.), 4.132, -.051)
    car = SimpleNamespace(length=4.814, width=2.18)
    message = SimpleNamespace(main_vehicle=SimpleNamespace(id=1, steering=start[-1]), obstacles=objects)
    ctx = AdapterContext(element, static, car, element.route, message, dict(
        heading_rad=start[2], ego_id=1, start_xy=start[:2], cruise_speed_kmh=55.))
    adapter = build_adapter(get_spec(element.name), ctx)
    initial_gear = "D"
    if entry == "提前滑停":
        # 初次预览已失效，仍在原进场线上。由适配器自行从实车位姿重算。
        adapter.preview_station = adapter.path.length_m - 12.3
        start = (-2161.06, -1403.33, math.radians(89.5), 0., .051)
    elif entry == "换向偏角":
        # 21:44:17 已到换向点，车身相对车位长轴偏 1.6°，转向尚未回正。
        pose = SimpleNamespace(x=-2161.08, y=-1413., yaw_rad=math.radians(90.9))
        adapter.native = adapter._parking_adapter(pose, message, adapter.route, adapter.stage_station_m)
        start = (-2154.09, -1381.39, math.radians(91.6), 0., -.95)
        initial_gear = "R"
        control = adapter.native.controller
        control.phase, control.align_gear, control.steering = "align", "reverse", start[-1]
    result = drive(adapter, start, entry, delay, lag, gain, brake_gain, load,
                   slot_yaw=math.pi / 2, detect_m=22.81, require_pull_up=True, initial_gear=initial_gear)
    control = adapter.native.controller
    reach = (car.length * abs(math.sin(control.state_yaw)) + car.width * abs(math.cos(control.state_yaw))) / 2
    rear = control.state_y - reach - objects[1].pos_y - objects[1].length / 2
    front = objects[2].pos_y - objects[2].length / 2 - control.state_y - reach
    if min(rear, front) < .90:
        raise AssertionError(f"本车位最终纵向净距偏小，前 {front:.3f} m、后 {rear:.3f} m")
    return *result, rear, front


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    scene, parking = load_scene("lianxu4", (-2154., -1380.69))
    peaks = []
    for mode in ("提前规划", "晚识别", "提前滑停", "换向偏角"):
        for config in ((1, .14, 90, 32), (3, .18, 175, 40), (4, .24, 205, 50), (6, .30, 240, 55)):
            for resistance in (.003, .023):
                handoff, peak, duration, error, rear, front = run(scene, parking, mode, *config, resistance)
                print(f"{mode} 延迟 {config[0]} 帧 阻力 {resistance:.3f} 交接 {handoff:.1f} km/h "
                      f"峰值 {peak:.3f} m/s² 用时 {duration:.1f} s 中心误差 {error:.3f} m "
                      f"后距 {rear:.3f} m 前距 {front:.3f} m", flush=True)
                peaks.append(peak)
    print(f"{len(peaks)} 组完成，最大绝对纵向加速度 {max(peaks):.3f} m/s²")
