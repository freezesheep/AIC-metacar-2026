"""任务 23 离线复算：用车辆运动学 + 方向盘一阶滞后复现平台入库。

不是单元测试，而是调试工具。场景几何取自 2026-12-05 22:02 的静态诊断：

- 虚拟车道中心线 x=-3.71（两条南向车道中间），航向 -90°；
- 目标车位中心 (-8.48, -2.04)，长轴航向 158.7°（平台 yaw -21.3°）；
- 北侧车 (-8.48, 0.56)、南侧车 (-8.48, -4.61)，均 4.0×1.7、航向 -21.3°；
- 主车 4.81×2.18（规划按 1.85 宽）。

用法（在 23_异形车道泊车 目录下）::

    python tools/replay_angled.py                 # 默认复算
    python tools/replay_angled.py --tau 1.2       # 指定方向盘滞后
    python tools/replay_angled.py --start-approach  # 从平台起点完整复算
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from angled_parking.controller import (  # noqa: E402
    AngledParkingController, AngledParkingSettings, VehicleState,
)
from angled_parking.geometry import PolylinePath, obb_overlap, point_in_obb  # noqa: E402
from angled_parking.slots import ObservedObject, OrientedSlot, ParkingSlot  # noqa: E402

# ---------------------------------------------------------------- 场景常量
SLOT_CENTER = (-8.48, -2.04)
SLOT_YAW_DEG = -21.3
SLOT_LONG, SLOT_SHORT = 5.50, 2.50
LANE_X = -3.71
LANE_HEADING = -math.pi / 2.0
START = (-6.35, 30.0, -math.pi / 2.0)
EGO_LENGTH, EGO_WIDTH = 4.81, 2.18
PARKED = (
    (-8.48, 0.56, 4.00, 1.81),
    (-8.48, -4.61, 4.00, 1.69),
)
DOUBLE_YELLOW_X = 0.01


def build_scene(approach_path: bool = False):
    slot = ParkingSlot(id=-1, x=SLOT_CENTER[0], y=SLOT_CENTER[1],
                       yaw_rad=math.radians(SLOT_YAW_DEG),
                       length_m=SLOT_LONG, width_m=SLOT_SHORT)
    axis_heading = math.radians(SLOT_YAW_DEG)
    toward = (-1.0, 0.0)
    if math.cos(axis_heading) * toward[0] + math.sin(axis_heading) * toward[1] < 0.0:
        axis_heading += math.pi
    axis = (math.cos(axis_heading), math.sin(axis_heading))
    cross = (-axis[1], axis[0])

    lane_heading = LANE_HEADING
    # 车道点：车位中心到车道中心线 x=LANE_X 的垂足附近。
    lane_point = (LANE_X, SLOT_CENTER[1])
    lane_station_m = 50.0  # 任意；控制器只用到差值

    oriented = OrientedSlot(
        slot=slot, axis=axis, cross=cross,
        long_m=SLOT_LONG, short_m=SLOT_SHORT,
        lane_point=lane_point, lane_station_m=lane_station_m,
        lane_heading_rad=lane_heading,
        lateral_m=abs(SLOT_CENTER[0] - LANE_X),
        angle_rad=math.remainder(axis_heading - lane_heading, math.tau),
        occupied=False, angle_source="slot",
    )

    if approach_path:
        # 起点 -> 两条车道中间：一段 18 m 的平滑并线，再沿 x=-3.71 向南。
        points = [START[:2]]
        steps = 18
        for index in range(1, steps + 1):
            t = index / steps
            # 三次缓动，横向只走 2.64 m。
            sx = 3 * t * t - 2 * t * t * t
            points.append((START[0] + (LANE_X - START[0]) * sx,
                           START[1] - 18.0 * t))
        for index in range(1, 120):
            points.append((LANE_X, START[1] - 18.0 - 1.0 * index))
        path = PolylinePath(points, "复算车道")
        # lane_station 必须与该路径一致：车位中心投影到 x=-3.71 的弧长。
        projection = path.project(SLOT_CENTER[0], SLOT_CENTER[1])
        oriented = replace(oriented, lane_station_m=projection.station_m)
    else:
        # 直接从倒车起点开始：车道从 y=40 一直到 y=-70。
        points = [(LANE_X, 40.0 - 1.0 * index) for index in range(111)]
        path = PolylinePath(points, "复算车道")
        projection = path.project(SLOT_CENTER[0], SLOT_CENTER[1])
        oriented = replace(oriented, lane_station_m=projection.station_m)

    objects = tuple(
        ObservedObject(
            id=index, x=x, y=y, yaw_rad=math.radians(SLOT_YAW_DEG),
            vx_mps=0.0, vy_mps=0.0, length_m=length, width_m=width,
            kind="vehicle",
        )
        for index, (x, y, length, width) in enumerate(PARKED)
    )
    return path, oriented, objects


def inside_slot(x: float, y: float, yaw: float, oriented: OrientedSlot,
                length: float = EGO_LENGTH, width: float = EGO_WIDTH,
                margin: float = 0.0) -> bool:
    cosine, sine = math.cos(yaw), math.sin(yaw)
    for dx, dy in ((length / 2, width / 2), (length / 2, -width / 2),
                   (-length / 2, -width / 2), (-length / 2, width / 2)):
        px = x + cosine * dx - sine * dy
        py = y + sine * dx + cosine * dy
        if not point_in_obb(
            px, py, oriented.slot.x, oriented.slot.y,
            (oriented.axis, oriented.cross),
            (0.5 * oriented.long_m, 0.5 * oriented.short_m), margin,
        ):
            return False
    return True


def collides(x: float, y: float, yaw: float,
             width: float = EGO_WIDTH) -> bool:
    for px, py, length, other_width in PARKED:
        if obb_overlap(x, y, yaw, EGO_LENGTH, width,
                       px, py, math.radians(SLOT_YAW_DEG),
                       length, other_width):
            return True
    return False


def run(settings: AngledParkingSettings, tau: float, approach: bool,
        dt: float = 0.05, verbose: bool = True, delay: float = 0.0,
        steer_rate: float = 2.5, steer_ratio: float = 0.70):
    path, slot, objects = build_scene(approach)
    controller = AngledParkingController(path, slot, settings, objects=objects)
    if approach:
        x, y, yaw = START
    else:
        # 停在场内：正好在倒车起点附近，让控制器先 prep 再入库。
        x, y, yaw = LANE_X, -9.85, LANE_HEADING
    speed = 0.0
    steer_actual = 0.0
    steer_queue: list[float] = []
    delay_steps = max(0, int(round(delay / dt)))
    t = 0.0
    collision = False
    collision_body = False
    collision_at = None
    max_east = x
    log_every = 0.5
    next_log = 0.0
    last_phase = None
    while t < 90.0 and not controller.done:
        state = VehicleState(x=x, y=y, yaw_rad=yaw, speed_mps=speed,
                             length_m=EGO_LENGTH, width_m=EGO_WIDTH)
        control = controller.update(state, t, dt)
        # --- 执行器模型：方向盘纯延迟 + 一阶滞后，速度受油门/刹车限幅 ---
        steer_queue.append(control.steering)
        steered = (steer_queue.pop(0) if len(steer_queue) > delay_steps
                   else steer_queue[0])
        # 一阶滞后 + 平台方向盘速率限制（实跑约 0.5~0.6/s）。
        desired = steer_actual + (steered - steer_actual) * min(1.0, dt / tau)
        delta_steer = max(-steer_rate * dt,
                          min(steer_rate * dt, desired - steer_actual))
        steer_actual += delta_steer
        delta = -steer_actual * steer_ratio
        v = speed if control.gear != "reverse" else -speed
        # 目标速度与当前速度方向的对应关系。
        target = control.target_speed_mps
        if target > 0.02:
            signed_target = target if control.gear != "reverse" else -target
            accel = 0.9 if abs(signed_target) > abs(v) else 2.0
            v += max(-accel * dt, min(accel * dt, signed_target - v))
        else:
            v -= math.copysign(min(2.5 * dt, abs(v)), v)
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw += v / settings.wheelbase_m * math.tan(delta) * dt
        speed = abs(v)
        max_east = max(max_east, x)
        if not collision and collides(x, y, yaw):
            collision = True
            collision_at = t
        if not collision_body and collides(x, y, yaw, width=1.85):
            collision_body = True
        if verbose and t >= next_log:
            dist = math.hypot(x - slot.slot.x, y - slot.slot.y)
            herr = math.degrees(math.remainder(
                controller.final_nose_rad - yaw, math.tau))
            print(f"t={t:6.2f} {control.stage:9s} {control.phase:12s} "
                  f"v={speed * 3.6:4.1f}km/h gear={control.gear:7s} "
                  f"steer cmd={control.steering:+.2f} act={steer_actual:+.2f} "
                  f"pos=({x:6.2f},{y:6.2f}) slot={dist:5.2f} "
                  f"herr={herr:+6.1f}")
            next_log += log_every
        if last_phase != control.phase:
            last_phase = control.phase
        t += dt
    dist = math.hypot(x - slot.slot.x, y - slot.slot.y)
    herr = math.degrees(math.remainder(controller.final_nose_rad - yaw, math.tau))
    inside = inside_slot(x, y, yaw, slot, width=EGO_WIDTH)
    inside_body = inside_slot(x, y, yaw, slot, width=1.85)
    print("=" * 78)
    print(f"final t={t:.1f}s pos=({x:.2f},{y:.2f}) yaw={math.degrees(yaw):.1f} "
          f"slot_dist={dist:.2f} herr={herr:+.1f} inside={inside} "
          f"inside_body={inside_body} collision_mirror={collision} "
          f"collision_body={collision_body} at={collision_at} "
          f"max_x={max_east:.2f}")
    print("notes:", " | ".join(controller.notes))
    print("plan:", controller.plan_summary())
    return dict(t=t, x=x, y=y, slot_dist=dist, herr=herr, inside=inside,
                inside_body=inside_body, collision=collision,
                collision_body=collision_body, max_x=max_east)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tau", type=float, default=0.35,
                        help="方向盘一阶滞后时间常数（秒）")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="方向盘纯延迟（秒）")
    parser.add_argument("--steer-rate", type=float, default=2.5,
                        help="平台方向盘最大变化率（1/s）")
    parser.add_argument("--steer-ratio", type=float, default=0.70,
                        help="方向盘到前轮转角比例（实际值）")
    parser.add_argument("--approach", action="store_true",
                        help="从平台起点完整复算")
    parser.add_argument("--park-speed", type=float, default=None)
    parser.add_argument("--entry-mode", default=None)
    parser.add_argument("--radius", type=float, default=None)
    parser.add_argument("--preview", type=float, default=None,
                        help="方向盘预览时间（秒）")
    parser.add_argument("--creep-dist", type=float, default=None)
    parser.add_argument("--creep-speed", type=float, default=None)
    parser.add_argument("--heading-gain", type=float, default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    settings = AngledParkingSettings(
        ego_length_m=EGO_LENGTH,
        ego_width_m=min(EGO_WIDTH, 1.85),
    )
    overrides = {}
    if args.park_speed is not None:
        overrides["park_speed_kmh"] = args.park_speed
    if args.entry_mode is not None:
        overrides["entry_mode"] = args.entry_mode
    if args.radius is not None:
        overrides["arc_radius_m"] = args.radius
        overrides["arc_radius_candidates"] = (args.radius,)
    if args.preview is not None:
        overrides["steering_preview_s"] = args.preview
    if args.creep_dist is not None:
        overrides["finish_creep_distance_m"] = args.creep_dist
    if args.creep_speed is not None:
        overrides["finish_creep_speed_mps"] = args.creep_speed
    if args.heading_gain is not None:
        overrides["path_heading_gain"] = args.heading_gain
    if overrides:
        settings = replace(settings, **overrides)
    run(settings, args.tau, args.approach, verbose=args.verbose,
        delay=args.delay, steer_rate=args.steer_rate,
        steer_ratio=args.steer_ratio)
    return 0


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent.parent)
    raise SystemExit(main())
