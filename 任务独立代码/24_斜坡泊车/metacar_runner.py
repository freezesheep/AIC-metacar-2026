"""MetaCar 0.4 场景数据、坐标约定和逐帧指令接入。"""

import logging
import math
from collections import deque
from contextlib import closing
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from time import monotonic

from controller import ParkingController
from geometry import PolylinePath, point_xy
from longitudinal import Gear, Sample
from planner import Box, Car, Lane, Pose, local, make_plan

log = logging.getLogger(__name__)


def _platform_brake(brake, speed, parked=False):
    if parked:
        return 0.0
    return min(brake, 0.10) if not math.isfinite(speed) or abs(speed) <= 0.10 else brake


def _log_shift_frame(gear, frame):
    time_s, *values = frame
    log.info("%.3f s | 换 %s 逐帧 | Δt %.4f s | %s→%s | "
             "制动指令/回显 %.4f / %.4f | 车速回显 %.3f | 位移速度 %.3f m/s | "
             "速率差分回显/定位 %+.2f / %+.2f m/s² | "
             "车头轴有符号加速度 回显差分 %+.2f / 定位估计 %+.2f m/s²",
             time_s, gear, *values)


def _grade(a, b):
    dx, dy = b.x - a.x, b.y - a.y
    dz = b.z - a.z
    length2 = dx * dx + dy * dy
    if (not all(map(math.isfinite, (dx, dy, dz))) or length2 < 0.5**2
            or abs(dz) > math.sqrt(length2) * math.tan(math.radians(30))):
        return None
    return dz * dx / length2, dz * dy / length2


def _route_grade(route, start):
    for a, b in sorted(zip(route, route[1:]), key=lambda pair: math.dist(point_xy(pair[0]), start.xy)):
        if math.dist(point_xy(a), start.xy) > 6.0:
            break
        heading = math.atan2(b.y - a.y, b.x - a.x)
        if abs(math.remainder(heading - start.yaw, math.pi)) <= 0.40:
            grade = _grade(a, b)
            if grade is not None:
                return grade
    return None


def _lane_candidates(data, start, scene_grade=None):
    road_lanes = []
    route_grade = _route_grade(data.route, start)
    for road in data.roads:
        if road.driving_type.value != 1:
            continue
        grade = _grade(road.begin_pos, road.end_pos)
        source = "道路起终点高程"
        if route_grade is not None and (grade is None or math.hypot(*grade) < 0.01):
            grade, source = route_grade, "接近段路线高程"
        elif scene_grade is not None and (grade is None or math.hypot(*grade) < 0.01):
            grade, source = scene_grade, "本场景起终点高程"
        if grade is None:
            continue
        borders = tuple(dict.fromkeys(
            (border.type.name, tuple(map(point_xy, border.path_points)))
            for other in road.lanes for border in (other.left_border, other.right_border)
        ))
        for lane in road.lanes:
            try:
                path = PolylinePath(lane.path_points, f"道路 {road.id} 车道 {lane.id}")
            except ValueError:
                continue
            lines = [tuple(map(point_xy, road.stop_line))]
            lines.extend(points for kind, points in borders if kind == "STOP_LINE")
            item = Lane(path, borders, tuple(line for line in lines if line), grade, source)
            road_lanes.append((road, item))
    choices = []
    for road, item in road_lanes:
        projection = item.path.project(*start.xy)
        if projection.distance_m > 1.6:
            continue
        path = item.path
        if abs(math.remainder(start.yaw - projection.heading_rad, math.tau)) > math.pi / 2:
            path = PolylinePath(reversed(path.points), path.name)
        choices.append(_extend_lane(road, replace(item, path=path), road_lanes))
    return tuple(choices)


def _extend_lane(road, lane, road_lanes):
    """地图把相邻直坡拆成多个道路段时，沿同方向且端点相接的车道继续。"""
    points = list(lane.path.points)
    borders, lines = list(lane.borders), list(lane.stop_lines)
    used = {lane.path.name}
    for _ in range(len(road_lanes)):
        heading = math.atan2(points[-1][1] - points[-2][1], points[-1][0] - points[-2][0])
        candidates = []
        for other, item in road_lanes:
            if item.path.name in used:
                continue
            linked = other.id in (*road.predecessor_ids, *road.successor_ids)
            for following in (item.path.points, item.path.points[::-1]):
                distance = math.dist(points[-1], following[0])
                tangent = math.atan2(following[1][1] - following[0][1], following[1][0] - following[0][0])
                if distance <= (0.75 if linked else 0.20) and abs(math.remainder(tangent - heading, math.tau)) < 0.30:
                    candidates.append((distance, other, item, following))
        if not candidates:
            break
        _, road, item, following = min(candidates, key=lambda candidate: candidate[0])
        used.add(item.path.name)
        points.extend(following[1:] if math.dist(points[-1], following[0]) < 1e-3 else following)
        borders.extend(item.borders)
        lines.extend(item.stop_lines)
    return replace(lane, path=PolylinePath(points, lane.path.name), borders=tuple(borders), stop_lines=tuple(lines))


def _objects(message):
    slots, obstacles = [], []
    ignored = {"ROAD_MARK", "TRAFFIC_SIGN", "TRAFFIC_LIGHT", "SPEED_LIMIT_SIGN"}
    people = {"PEDESTRIAN", "BICYCLE", "RIDER", "MOTORCYCLE"}
    for item in message.obstacles:
        kind = item.type.name
        if item.id == message.main_vehicle.id or kind in ignored:
            continue
        if not all(map(math.isfinite, (item.pos_x, item.pos_y, item.pos_z, item.ori_z, item.length, item.width))):
            raise ValueError(f"障碍物或车位 #{item.id} 的位置、方向或尺寸无效")
        yaw, length, width = -math.radians(item.ori_z), item.length, item.width
        if kind == "PARKING_SLOT":
            if min(length, width) <= 0.0:
                log.warning("车位 #%s 尺寸无效，跳过", item.id)
                continue
            if length < width:
                length, width, yaw = width, length, yaw + math.pi / 2
            slots.append(Box(item.id, item.pos_x, item.pos_y, yaw, length, width, item.pos_z))
        else:
            if min(length, width) <= 0.0:
                if kind not in people:
                    raise ValueError(f"障碍物 #{item.id} 缺少有效长宽")
                length = width = 0.70
            obstacles.append(Box(item.id, item.pos_x, item.pos_y, yaw, length, width, item.pos_z))
    return tuple(slots), tuple(obstacles)


def _sample(message, gear_map):
    p, ego = message.pose_gnss, message.main_vehicle
    values = (p.pos_x, p.pos_y, p.pos_z, p.ori_z, p.vel_x, p.vel_y, p.vel_z, ego.speed)
    if not all(map(math.isfinite, values)):
        raise ValueError("主车定位、航向或速度无效")
    yaw = -math.radians(p.ori_z)
    velocity = p.vel_x * math.cos(yaw) + p.vel_y * math.sin(yaw)
    # 平台 Gnss 速度回显不可靠，幅值以车辆速度为准；仅在其为 0 时用位姿速度兜底。
    speed = abs(ego.speed)
    if speed < 1e-6:
        speed = math.hypot(p.vel_x, p.vel_y, p.vel_z)
    gear = gear_map[ego.gear]
    sign = velocity if abs(velocity) > 1e-4 else -1 if gear is Gear.R else 1
    return Sample(message.scene_status.used_time, p.pos_x, p.pos_y, p.pos_z, yaw,
                  math.copysign(speed, sign), speed, gear)


def _diagnose(data, state, car, lanes, slots, obstacles, end):
    log.info("路线 %d 点 | 道路 %d 条 | 车道候选 %d | 起始位姿 %.2f, %.2f, z=%.2f, 航向 %.1f°",
             len(data.route), len(data.roads), len(lanes), state.x, state.y, state.z, math.degrees(state.yaw))
    log.info("主车 %.2f×%.2f m | 障碍物 %d | 场景目标 %s", car.length, car.width, len(obstacles), end)
    for lane in lanes:
        gx, gy = lane.gradient
        grade = math.degrees(math.atan(gx * math.cos(state.yaw) + gy * math.sin(state.yaw)))
        log.info("%s | 当前坡角 %+.2f°（%s）| 停止线 %d 条 | 边界 %d 条",
                 lane.path.name, grade, lane.grade_source, len(lane.stop_lines), len(lane.borders))
    for slot in slots:
        occupied = any(slot.overlaps(obstacle, -0.08) for obstacle in obstacles)
        log.info("车位 #%s | 中心 (%.2f, %.2f, z=%.2f) | %.2f×%.2f m | 航向 %.1f° | %s",
                 slot.id, slot.x, slot.y, slot.z, slot.length, slot.width, math.degrees(slot.yaw),
                 "占用" if occupied else "空闲")
    for obstacle in obstacles:
        log.info("障碍 #%s | 中心 (%.2f, %.2f, z=%.2f) | %.2f×%.2f m | 航向 %.1f°",
                 obstacle.id, obstacle.x, obstacle.y, obstacle.z, obstacle.length, obstacle.width,
                 math.degrees(obstacle.yaw))


def drive_scene(api, settings, wheelbase, wheel_angle, diagnostic=False, log_interval=0.5):
    from metacar import GearMode, VehicleControl

    gears = {Gear.D: GearMode.DRIVE, Gear.R: GearMode.REVERSE, Gear.P: GearMode.PARKING, Gear.N: GearMode.NEUTRAL}
    from_sdk = {sdk: gear for gear, sdk in gears.items()}
    data = api.get_scene_static_data()
    scenes = {item.name: item for item in data.sub_scenes}
    controller = scene_name = previous_t = previous_speed = previous_pose = None
    previous_echo_speed = previous_projected_speed = shift_trace_t = shift_trace_gear = None
    shift_history = deque(maxlen=8)
    position_speed = next_log = peak = 0.0
    last_phase = last_gear = last_pedal = None
    pedal_switches = 0
    peak_total = 0.0
    peak_at = None
    failed = False
    last_wall = monotonic()

    with closing(api.main_loop()) as frames:
        for message, _ in frames:
            status, ego = message.scene_status, message.main_vehicle
            t = status.used_time
            if scene_name is not None and scene_name != status.sub_scene_name:
                break
            reset = (previous_t is not None and math.isfinite(t) and 0.0 <= t < 0.4
                     and previous_t - t > 0.5)
            if reset:
                controller = previous_t = previous_speed = previous_pose = None
                previous_echo_speed = previous_projected_speed = shift_trace_t = shift_trace_gear = None
                shift_history.clear()
                last_phase = last_gear = last_pedal = None
                position_speed = 0.0
                failed, next_log, peak, pedal_switches, peak_total = False, 0.0, 0.0, 0, 0.0
                peak_at = None
            try:
                state = _sample(message, from_sdk)
                if not math.isfinite(t) or t < 0.0:
                    raise ValueError("仿真时间无效")
                if previous_t == t and monotonic() - last_wall > 0.8:
                    raise ValueError("仿真帧持续重复")
                if previous_t != t:
                    last_wall = monotonic()
                if failed:
                    api.set_vehicle_control(VehicleControl(
                        gear=ego.gear, brake=_platform_brake(1.0, ego.speed, ego.gear == GearMode.PARKING),
                    ))
                    continue
                slots, obstacles = _objects(message)
                if controller is None:
                    scene_name = status.sub_scene_name
                    scene = scenes.get(scene_name)
                    end_point = status.end_point or (scene and scene.end_point)
                    end = point_xy(end_point) if end_point is not None else None
                    start = Pose(state.x, state.y, state.yaw)
                    car = Car(ego.length, ego.width, wheelbase, wheel_angle, rear_axle_offset=wheelbase / 2)
                    scene_grade = None
                    if scene and scene.start_point and end_point:
                        candidate = _grade(scene.start_point, end_point)
                        if candidate is not None and math.hypot(*candidate) > 0.025:
                            scene_grade = candidate
                    lanes = _lane_candidates(data, start, scene_grade)
                    _diagnose(data, state, car, lanes, slots, obstacles, end)
                    if diagnostic:
                        api.set_vehicle_control(VehicleControl(
                            gear=ego.gear, brake=_platform_brake(1.0, ego.speed, ego.gear == GearMode.PARKING),
                        ))
                        return 0
                    if not lanes:
                        raise ValueError("没有包含高程与边界的可用接近车道")
                    plan = make_plan(start, car, lanes, slots, obstacles, end)
                    limit = status.time_limit
                    if not math.isfinite(limit) or limit <= 0.0:
                        raise ValueError("平台场景时限无效")
                    limit = min(settings.time_limit_s, limit)
                    controller = ParkingController(plan, car, replace(settings, time_limit_s=limit))
                    stage = plan.approach.points[-1]
                    log.info("场景 %s | 时限 %.1f s | 选定 %s 车位 #%s | 停位点 (%.2f, %.2f)（%s）| 倒车预检 %.2f m",
                             scene_name, limit, plan.lane.path.name, plan.slot.id,
                             stage.x, stage.y, plan.stop_source, plan.reverse_preview.length)

                command = controller.update(state, obstacles)
            except (ValueError, TypeError, AttributeError, KeyError) as exc:
                api.set_vehicle_control(VehicleControl(
                    gear=ego.gear, brake=_platform_brake(1.0, ego.speed, ego.gear == GearMode.PARKING),
                ))
                if not failed:
                    log.error("%s | 已锁定制动", exc)
                failed = True
                continue

            # 低速速度回显抖动大，加速度峰值改用定位位移的滤波速度。
            new_frame = t != previous_t
            pose_accel = echo_accel = projected_accel = elapsed = 0.0
            if previous_pose is not None and previous_t is not None and t > previous_t:
                elapsed = t - previous_t
                raw_speed = math.hypot(state.x - previous_pose[0],
                                       state.y - previous_pose[1]) / elapsed
                position_speed += -math.expm1(-elapsed / 0.25) * (raw_speed - position_speed)
                pose_accel = (position_speed - previous_speed) / elapsed
                echo_accel = (state.speed - previous_echo_speed) / elapsed
                projected_accel = (state.signed_speed - previous_projected_speed) / elapsed
                peak = max(peak, abs(pose_accel))
                if abs(pose_accel) > peak_total:
                    peak_total = abs(pose_accel)
                    peak_at = t, pose_accel, state.gear.value, command.phase, elapsed
            previous_pose = (state.x, state.y)
            if new_frame:
                previous_t, previous_speed = t, position_speed
                previous_echo_speed = state.speed
                previous_projected_speed = state.signed_speed
            pedals = command.pedals
            if new_frame:
                frame = (t, elapsed, state.gear.value, pedals.gear.value, pedals.brake, ego.brake,
                         state.speed, position_speed, echo_accel, pose_accel, projected_accel,
                         controller.drive.position_accel)
                if (last_gear in (Gear.D, Gear.R) and pedals.gear is not last_gear
                        and pedals.gear in (Gear.R, Gear.P)):
                    shift_trace_t, shift_trace_gear = t, pedals.gear.value
                    for history in shift_history:
                        _log_shift_frame(shift_trace_gear, history)
                if shift_trace_t is not None and t - shift_trace_t <= 1.30:
                    _log_shift_frame(shift_trace_gear, frame)
                shift_history.append(frame)
            polarity = 1 if pedals.throttle > 1e-7 else -1 if pedals.brake > 1e-7 else 0
            if polarity and polarity != last_pedal:
                pedal_switches += last_pedal is not None
                last_pedal = polarity
            plan = controller.plan
            stage = plan.approach.points[-1]
            side = local(plan.slot.xy, (stage.x, stage.y), stage.heading)[1]
            blink = command.phase == "倒车入位" or (command.phase == "驶向停位点" and command.remaining_m < 16.0)
            api.set_vehicle_control(VehicleControl(
                gear=gears[pedals.gear], throttle=pedals.throttle,
                brake=_platform_brake(pedals.brake, ego.speed,
                                      gears[pedals.gear] == ego.gear == GearMode.PARKING),
                steering=-command.steering, left_blinker_on=blink and side > 0.0,
                right_blinker_on=blink and side < 0.0,
            ))
            phase = command.phase, pedals.phase
            if (t >= next_log or phase != last_phase or pedals.gear is not last_gear):
                heading_error = math.degrees(math.remainder(state.yaw - plan.slot.yaw, math.pi))
                log.info("%.2f s | %s / %s | 位姿 (%.3f, %.3f, %+.2f°) | 方向盘 %+.3f / 回显 %+.3f | "
                         "坡角 %+.2f° | %s→%s | v %.3f / 目标 %.3f m/s | "
                         "车体有符号速度 定位 %+.3f / 接口投影 %+.3f m/s | "
                         "油门 %.4f 刹车 %.4f | 切换 %d | 最大溜车 %.3f m | 区间 |a| %.2f m/s² | "
                         "剩余 %.2f m | 车位航向误差 %+.2f° | 驻车 %.2f s",
                         t, command.phase, pedals.phase, state.x, state.y, math.degrees(state.yaw),
                         -command.steering, ego.steering, math.degrees(controller.drive.grade_rad),
                         state.gear.value, pedals.gear.value, state.speed, command.target_mps,
                         controller.drive.body_speed, state.signed_speed,
                         pedals.throttle, pedals.brake, pedal_switches, controller.drive.max_rollback_m,
                         peak, command.remaining_m, heading_error, pedals.held_s)
                last_phase, last_gear, next_log, peak = phase, pedals.gear, t + log_interval, 0.0
    if controller is not None:
        log.info("全程定位车速差分峰值 |a| %.2f m/s² | 油门刹车切换 %d | 最大反向位移 %.3f m",
                 peak_total, pedal_switches, controller.drive.max_rollback_m)
        if peak_at is not None:
            log.info("峰值帧 %.3f s | 定位速率差分 %+.2f m/s² | %s 挡 / %s | Δt %.4f s", *peak_at)
        if controller.completed and not failed:
            log.info("已观测到整车入位、连续静止 5 秒；得分以平台记录为准")
            return 0
    log.warning("场景结束，未确认完整驻车")
    return 1


def run_metacar(settings, wheelbase, wheel_angle, diagnostic=False, log_interval=0.5):
    from metacar import SceneAPI

    folder = Path(__file__).resolve().parent / "logs"
    folder.mkdir(exist_ok=True)
    prefix = "diag" if diagnostic else "park"
    path = folder / f"slope_{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    handler = logging.FileHandler(path, mode="x", encoding="utf-8")
    logging.getLogger().addHandler(handler)
    try:
        log.info("等待 MetaCar 单项「斜坡泊车」连接 | 日志 %s", path)
        api = SceneAPI()
        api.connect()
        return drive_scene(api, settings, wheelbase, wheel_angle, diagnostic, log_interval)
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
