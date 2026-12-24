"""MetaCar 0.4 的场景数据解析与逐帧控制。"""

import logging
import math
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from controller import Car, Gear, IntersectionController, Settings, Signal, Traffic
from geometry import PolylinePath

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Junction:
    stop_line: float
    exit_line: float
    road_id: str
    stop_source: str
    exit_source: str
    exit_road_id: str = ""


def _path_for(static, message, sub_scene) -> tuple[PolylinePath, str]:
    finish = message.scene_status.end_point or (sub_scene and sub_scene.end_point)
    start = sub_scene and sub_scene.start_point
    if finish is None:
        raise ValueError("平台未提供终点坐标。")
    pose = message.pose_gnss
    start_xy = (pose.pos_x, pose.pos_y) if start is None else (start.x, start.y)
    issues = []
    for points, name in ((static.route, "平台路线"), (message.trajectory, "推荐轨迹")):
        try:
            return PolylinePath.from_route(points, start_xy, (finish.x, finish.y)), name
        except ValueError as exc:
            issues.append(f"{name}（{exc}）")
    raise ValueError("无法建立参考路径。" + " ".join(issues))


def _lanes(roads):
    for road in roads:
        for lane in road.lanes:
            try:
                path = PolylinePath(lane.path_points)
            except ValueError:
                continue
            yield str(road.id), path


def _lights(message):
    return (light for group in message.traffic_light_groups for light in group.traffic_lights
            if light.position is not None
            and math.isfinite(light.position.x) and math.isfinite(light.position.y))


def _junction_for(path: PolylinePath, roads, message, fallback_span_m: float) -> Junction:
    """以进口道停止线和与路线重合的出路口车道起点建立路口范围。"""
    lanes = tuple(_lanes(roads))
    approach = min(lanes, key=lambda item: item[1].project(*path.points[0]).distance_m, default=None)
    road_id = "" if approach is None else approach[0]
    candidates = []
    for road in roads:
        for a, b in zip(road.stop_line, road.stop_line[1:]):
            if not all(map(math.isfinite, (a.x, a.y, b.x, b.y))):
                continue
            pa, pb = path.project(a.x, a.y), path.project(b.x, b.y)
            angle = math.atan2(b.y - a.y, b.x - a.x)
            if (math.hypot(b.x - a.x, b.y - a.y) < 0.05
                    or abs(math.cos(angle - pa.heading_rad)) > 0.55):
                continue
            if pa.lateral_m * pb.lateral_m <= 0.0:
                total = abs(pa.lateral_m) + abs(pb.lateral_m)
                fraction = abs(pa.lateral_m) / total if total > 1e-6 else 0.5
            elif min(abs(pa.lateral_m), abs(pb.lateral_m)) <= 1.4:
                fraction = float(abs(pb.lateral_m) < abs(pa.lateral_m))
            else:
                continue
            station = pa.station_m + fraction * (pb.station_m - pa.station_m)
            if 1.0 < station < path.length_m - 2.0:
                candidates.append((str(road.id) != road_id, station, str(road.id)))
    stop_source = "地图停止线"
    if candidates:
        _, stop, road_id = min(candidates)
    else:
        stop_source = "进口车道末端"
        if approach is None:
            raise ValueError("缺少停止线和可识别的进口车道，无法安全通过。")
        approach_end = path.project(*approach[1].points[-1])
        stop = approach_end.station_m
        if (approach_end.distance_m > 1.5 or not 1.0 < stop < path.length_m - 2.0
                or not any(str(light.road_id) == road_id for light in _lights(message))):
            raise ValueError("缺少停止线，且信号灯与进口车道末端无法相互校验。")

    incoming = next((road for road in roads if str(road.id) == road_id), None)
    successors = {str(value) for value in getattr(incoming, "successor_ids", ())}
    outgoing = []
    for lane_road_id, lane in lanes:
        if (lane_road_id == road_id or lane.length_m < 10.0
                or (successors and lane_road_id not in successors)):
            continue
        start = path.project(*lane.points[0])
        x, y, _ = lane.point_at(8.0)
        downstream = path.project(x, y)
        if (6.0 <= start.station_m - stop <= 65.0 and start.distance_m <= 1.25
                and downstream.distance_m <= 1.25 and downstream.station_m - start.station_m >= 6.5):
            outgoing.append((start.station_m, start.distance_m, lane_road_id))
    if outgoing:
        end, _, exit_road_id = min(outgoing)
        exit_source = "地图出口车道"
    else:
        end, exit_source, exit_road_id = stop + fallback_span_m, "按配置估算", ""
    if not 0.0 < stop < end < path.length_m - 0.5:
        raise ValueError("无法在线路终点之前确定路口出口，请核对地图和出口距离。")
    return Junction(stop, end, road_id, stop_source, exit_source, exit_road_id)


def _signal_for(message, path: PolylinePath, junction: Junction) -> Signal:
    stop_x, stop_y, _ = path.point_at(junction.stop_line)
    exit_x, exit_y, _ = path.point_at(junction.exit_line)
    incoming, outgoing, unspecified = [], [], []
    for light in _lights(message):
        stop_distance = math.hypot(light.position.x - stop_x, light.position.y - stop_y)
        exit_distance = math.hypot(light.position.x - exit_x, light.position.y - exit_y)
        road_id = str(light.road_id or "")
        if junction.road_id and road_id == junction.road_id and stop_distance <= 30.0:
            incoming.append((stop_distance, light))
        elif junction.exit_road_id and road_id == junction.exit_road_id and exit_distance <= 15.0:
            # 绿灯禁行的直行灯挂在对侧出口道路上，距进口停止线约 40 m。
            outgoing.append((exit_distance, light))
        elif not road_id and min(stop_distance, exit_distance) <= 8.0:
            unspecified.append((min(stop_distance, exit_distance), light))
    candidates = incoming or outgoing or unspecified
    if not candidates:
        return Signal()
    before = path.point_at(junction.stop_line - 3.0)[2]
    after = path.point_at(junction.exit_line + 2.0)[2]
    turn = math.remainder(after - before, math.tau)
    direction = "straight" if abs(turn) < math.radians(25.0) else "left" if turn > 0 else "right"
    state_field = direction + "_state"
    if not (incoming or outgoing) and len({getattr(light, state_field, None)
                                          for _, light in unspecified}) > 1:
        return Signal()
    _, light = min(candidates, key=lambda item: item[0])
    state = getattr(light, state_field, None)
    remaining = getattr(light, direction + "_remaining_time", None)
    color = str(getattr(state, "name", state)).lower()
    if color not in ("red", "yellow", "green"):
        return Signal()
    return Signal(color=color,
                  remaining_s=remaining if remaining is not None and math.isfinite(remaining) else None,
                  light_id=str(light.id), road_id=str(light.road_id or ""))


def _traffic(message) -> tuple[Traffic, ...]:
    from metacar.models import ObstacleType

    types = {
        ObstacleType.CAR, ObstacleType.TRUCK, ObstacleType.BUS, ObstacleType.SPECIAL_VEHICLE,
        ObstacleType.PEDESTRIAN, ObstacleType.BICYCLE, ObstacleType.RIDER, ObstacleType.MOTORCYCLE,
        ObstacleType.DYNAMIC, ObstacleType.STATIC, ObstacleType.ROAD_OBSTACLE,
        ObstacleType.BICYCLE_STATIC,
    }
    light_positions = tuple((light.position.x, light.position.y) for light in _lights(message))
    traffic = []
    for obj in message.obstacles:
        if obj.id == message.main_vehicle.id or obj.type not in types:
            continue
        values = obj.pos_x, obj.pos_y, obj.ori_z, obj.vel_x, obj.vel_y, obj.length, obj.width
        if not all(map(math.isfinite, values)) or min(obj.length, obj.width) <= 0.0:
            raise ValueError(f"障碍物 {obj.id} 的位姿、速度或尺寸无效。")
        length, width = obj.length, obj.width
        if (obj.type is ObstacleType.STATIC and obj.height >= 4.0
                and max(length, width) >= 4.0 and min(length, width) <= 1.0
                and any(math.hypot(x - obj.pos_x, y - obj.pos_y) <= 0.25 for x, y in light_positions)):
            # 信号灯设施的包围盒含空中横臂，地面占用按杆身的短边计算。
            length = width = min(length, width)
        traffic.append(Traffic(obj.id, obj.pos_x, obj.pos_y, -math.radians(obj.ori_z),
                               obj.vel_x, obj.vel_y, length, width))
    return tuple(traffic)


def run_metacar(settings: Settings, fallback_span_m: float, log_interval_s: float) -> int:
    from metacar import GearMode, SceneAPI, VehicleControl

    if not 8.0 <= fallback_span_m <= 40.0 or not 0.1 <= log_interval_s <= 5.0:
        raise ValueError("请检查路口估算长度和日志间隔。")
    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"green_blocked_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    with closing(logging.FileHandler(log_file, mode="x", encoding="utf-8")) as handler:
        handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
        logger.addHandler(handler)
        try:
            logger.info("等待 MetaCar 单项「绿灯禁行」连接 | 日志 %s", log_file)
            return _run_scene(SceneAPI(), GearMode, VehicleControl, settings,
                              fallback_span_m, log_interval_s)
        finally:
            logger.removeHandler(handler)


def _run_scene(api, gears, vehicle_control, settings, fallback_span_m, log_interval_s) -> int:
    to_sdk = {Gear.DRIVE: gears.DRIVE, Gear.PARK: gears.PARKING}
    from_sdk = {value: key for key, value in to_sdk.items()}
    api.connect()
    static = api.get_scene_static_data()
    scenes = {scene.name: scene for scene in static.sub_scenes}
    scene_name = controller = last_time = command = None
    last_log = -math.inf
    last_phase = None
    last_echo_speed = 0.0
    echo_peak = 0.0
    with closing(api.main_loop()) as frames:
        for message, _ in frames:
            status, pose, ego = message.scene_status, message.pose_gnss, message.main_vehicle
            elapsed = status.used_time
            try:
                if not math.isfinite(elapsed) or elapsed < 0.0:
                    raise ValueError("无效的场景计时。")
                if scene_name is not None and status.sub_scene_name != scene_name:
                    break
                if controller is None or elapsed < last_time:
                    scene_name = status.sub_scene_name
                    path, source = _path_for(static, message, scenes.get(scene_name))
                    junction = _junction_for(path, static.roads, message, fallback_span_m)
                    controller = IntersectionController(path, junction.stop_line, junction.exit_line, settings)
                    last_time, last_phase = None, None
                    last_log = -math.inf
                    echo_peak = 0.0
                    logger.info("场景 %s | %s %.2f m | 停止线 %.2f m（%s） | 出口 %.2f m（%s） | 道路 %s→%s",
                                scene_name, source, path.length_m, junction.stop_line, junction.stop_source,
                                junction.exit_line, junction.exit_source, junction.road_id or "未知",
                                junction.exit_road_id or "未知")
                    logger.info("SDK 信号灯组 %d | 灯号/道路/坐标 %s", len(message.traffic_light_groups),
                                ", ".join(f"{light.id}/{light.road_id}/({light.position.x:.2f},{light.position.y:.2f})"
                                          for light in _lights(message)) or "无")
                if elapsed != last_time:
                    dt = 1 / 30 if last_time is None else elapsed - last_time
                    signal = _signal_for(message, controller.path, junction)
                    car = Car(pose.pos_x, pose.pos_y, -math.radians(pose.ori_z),
                              abs(ego.speed), ego.length, ego.width,
                              from_sdk.get(ego.gear, Gear.OTHER), ego.brake)
                    command = controller.update(car, _traffic(message), signal, elapsed, dt)
                    if last_time is not None:
                        echo_peak = max(echo_peak, abs(car.speed - last_echo_speed) / dt)
                    last_echo_speed = car.speed
                    last_time = elapsed
                    phase = (command.phase, command.holding, command.gear, car.gear, command.fixed_stop,
                             signal.color, signal.light_id)
                    if elapsed - last_log >= log_interval_s or phase != last_phase:
                        exit_gap = "空闲" if command.exit_gap_m is None else f"{command.exit_gap_m:.2f} m"
                        blocker = command.exit_blocker
                        blocker_label = "—" if blocker is None else f"{blocker.id}@({blocker.x:.2f},{blocker.y:.2f})"
                        logger.info(
                            "仿真 %.3f s | %s%s | 信号 %s（灯 %s，道路 %s） | 车头距线 %+.2f m | "
                            "当前灯剩余 %s s | 预计到停止线 %.2f s | 出口净空 %s | 出口目标 %s | 冲突 %s | "
                            "挡位指令/回显 %s/%s | 车速/目标 %.3f/%.3f m/s | 定位速率 %.3f m/s | 油门/刹车 %.4f/%.4f | "
                            "回显 %.4f/%.4f | 车速回显差分峰值 %.2f m/s²",
                            elapsed, command.phase, " / 固定制动" if command.fixed_stop else
                            " / 保持制动" if command.holding else "",
                            signal.color, signal.light_id or "未知", signal.road_id or "未知",
                            command.front_distance_m, signal.remaining_s, command.signal_crossing_time_s,
                            exit_gap, blocker_label, command.conflict_id,
                            command.gear.value, car.gear.value, car.speed, command.target_mps, command.position_speed_mps,
                            command.throttle, command.brake, ego.throttle, ego.brake, echo_peak,
                        )
                        last_log, last_phase, echo_peak = elapsed, phase, 0.0
                api.set_vehicle_control(vehicle_control(
                    gear=to_sdk[command.gear], throttle=command.throttle,
                    brake=command.brake, steering=command.steering))
            except ValueError:
                api.set_vehicle_control(vehicle_control(gear=ego.gear, brake=0.40))
                raise
    logger.info("本地完成 %s | 堵塞时越线 %s | 非绿灯越线 %s",
                bool(command and command.finished), bool(command and command.blocked_entry),
                bool(command and command.signal_violation))
    return 0 if command and command.finished and not (command.blocked_entry or command.signal_violation) else 1
