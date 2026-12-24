"""使用公开的 MetaCar SDK 读取信号灯、停止线和交通参与者并下发路口控制。"""

import logging
import math
from contextlib import closing
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .controller import (
    CrossroadController,
    CrossroadSettings,
    ObservedVehicle,
    PolylinePath,
    SignalState,
    VehicleState,
)

logger = logging.getLogger(__name__)


def run_metacar(settings: CrossroadSettings, log_interval_s: float) -> None:
    if not math.isfinite(log_interval_s) or log_interval_s < 0.0:
        raise ValueError("LOG_INTERVAL_S 应为大于或等于 0 的有限秒数。")

    log_dir = Path(__file__).resolve().parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"crossroad_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    with closing(logging.FileHandler(log_path, mode="x", encoding="utf-8")) as handler:
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        try:
            logger.info("状态日志 %s", log_path)
            logger.info(
                "巡航 %.1f km/h | 路口限速 %.1f km/h | 红灯车头目标 %.1f m | "
                "检测区 %.1f m | 时限 %.1f s",
                settings.cruise_speed_kmh, settings.intersection_speed_kmh,
                settings.red_stop_front_m, settings.red_detection_zone_m,
                settings.time_limit_s,
            )
            _run_scene(settings, log_interval_s)
        finally:
            logger.removeHandler(handler)


def _build_path(route_points, trajectory_points,
                start: tuple[float, float], end: tuple[float, float]
                ) -> tuple[PolylinePath, str]:
    failures: list[str] = []
    if route_points:
        try:
            return PolylinePath.from_route(route_points, start, end), "平台路线"
        except ValueError as exc:
            failures.append(f"平台路线不可用（{exc}）")
    if trajectory_points:
        try:
            return PolylinePath.from_route(trajectory_points, start, end), "推荐轨迹"
        except ValueError as exc:
            failures.append(f"推荐轨迹不可用（{exc}）")
    detail = "；".join(failures) if failures else "平台未提供路线或推荐轨迹"
    raise ValueError(f"无法建立参考路径：{detail}")


def _lane_path(lane) -> PolylinePath | None:
    points = [
        (point.x, point.y) for point in getattr(lane, "path_points", None) or ()
    ]
    if len(points) < 2:
        return None
    try:
        return PolylinePath(points, "车道中心线")
    except ValueError:
        return None


def _nearest_lane_road(roads, start: tuple[float, float]
                       ) -> tuple[str | None, float | None]:
    """返回起点所在车道所属道路 ID 和车道宽度。"""
    best: tuple[float, str, float] | None = None
    for road in roads or ():
        road_id = str(getattr(road, "id", "") or "")
        for lane in getattr(road, "lanes", None) or ():
            lane_path = _lane_path(lane)
            if lane_path is None:
                continue
            distance = lane_path.project(*start).distance_m
            width = float(getattr(lane, "width", 0.0) or 0.0)
            if best is None or distance < best[0]:
                best = (distance, road_id, width)
    if best is None or best[0] > 4.0:
        return None, None
    width = best[2] if 2.5 <= best[2] <= 4.5 else None
    return best[1], width


def _stop_line_station(roads, path: PolylinePath,
                      approach_road_id: str | None = None) -> float | None:
    """从道路 stopLine 点集找主车前方最近的停止线弧长。"""
    candidates: list[tuple[float, int, str]] = []
    for road in roads or ():
        points = list(getattr(road, "stop_line", None) or ())
        if len(points) < 2:
            continue
        xs = [point.x for point in points]
        ys = [point.y for point in points]
        projection = path.project(sum(xs) / len(xs), sum(ys) / len(ys))
        if projection.distance_m > 8.0 or projection.station_m < 1.0:
            continue
        # 主车方向的停止线横跨车道，与路径切向接近垂直；横向道路的
        # 停止线往往与路径平行，不能误用。
        line_angle = math.atan2(ys[-1] - ys[0], xs[-1] - xs[0])
        heading = path.point_at(projection.station_m)[2]
        if abs(math.cos(line_angle - heading)) > 0.5:
            continue
        road_id = str(getattr(road, "id", "") or "")
        priority = 0 if approach_road_id and road_id == approach_road_id else 1
        candidates.append((projection.station_m, priority, road_id))
    if not candidates:
        return None
    preferred = [item for item in candidates if item[1] == 0] or candidates
    return min(preferred, key=lambda item: item[0])[0]


def _stop_line_from_lights(message, path: PolylinePath) -> float | None:
    """道路没有 stopLine 时，用最近的信号灯位置投影推断停止线。"""
    best: tuple[float, float] | None = None
    for group in getattr(message, "traffic_light_groups", None) or ():
        for light in getattr(group, "traffic_lights", None) or ():
            position = getattr(light, "position", None)
            if position is None:
                continue
            projection = path.project(position.x, position.y)
            if projection.distance_m > 8.0 or projection.station_m < 1.0:
                continue
            if best is None or projection.station_m < best[0]:
                best = (projection.station_m, projection.distance_m)
    return None if best is None else best[0]


def _state_name(state) -> str:
    name = getattr(state, "name", None)
    if name is not None:
        return str(name).lower()
    return str(state).lower()


def _signal_for(message, path: PolylinePath, stop_line_station: float | None,
                approach_road_id: str | None) -> SignalState:
    """选择主车方向对应的信号灯，并读取直行/左转/右转状态。"""
    if stop_line_station is None:
        return SignalState()
    stop_x, stop_y, _ = path.point_at(stop_line_station)
    before = path.point_at(max(0.0, stop_line_station - 10.0))[2]
    after = path.point_at(
        min(path.length_m, stop_line_station + 10.0)
    )[2]
    heading_change = math.remainder(after - before, math.tau)
    if abs(heading_change) < math.radians(20.0):
        state_attr, time_attr = "straight_state", "straight_remaining_time"
    elif heading_change > 0.0:
        state_attr, time_attr = "left_state", "left_remaining_time"
    else:
        state_attr, time_attr = "right_state", "right_remaining_time"

    best: tuple[float, object] | None = None
    for group in getattr(message, "traffic_light_groups", None) or ():
        for light in getattr(group, "traffic_lights", None) or ():
            position = getattr(light, "position", None)
            if position is None:
                continue
            distance = math.hypot(position.x - stop_x, position.y - stop_y)
            if distance > 30.0:
                continue
            road_id = str(getattr(light, "road_id", "") or "")
            score = distance + (0.0 if approach_road_id
                                and road_id == approach_road_id else 8.0)
            if best is None or score < best[0]:
                best = (score, light)
    if best is None:
        return SignalState()
    light = best[1]
    state = getattr(light, state_attr, None)
    remaining = getattr(light, time_attr, None)
    if state is None:
        return SignalState()
    return SignalState(
        state=_state_name(state),
        remaining_s=float(remaining) if remaining is not None else None,
        light_id=str(getattr(light, "id", "") or ""),
    )


def _obstacles(message, ego_id: int) -> tuple[ObservedVehicle, ...]:
    try:
        from metacar.models import ObstacleType
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先按 README 安装依赖。") from exc

    participant_types = {
        ObstacleType.CAR, ObstacleType.TRUCK, ObstacleType.BUS,
        ObstacleType.SPECIAL_VEHICLE, ObstacleType.MOTORCYCLE,
        ObstacleType.DYNAMIC, ObstacleType.PEDESTRIAN,
        ObstacleType.BICYCLE, ObstacleType.RIDER,
    }
    result: list[ObservedVehicle] = []
    for item in message.obstacles or ():
        if item.id == ego_id or item.type not in participant_types:
            continue
        if not all(math.isfinite(v) for v in (
            item.pos_x, item.pos_y, item.ori_z,
            item.vel_x, item.vel_y, item.length, item.width,
        )) or min(item.length, item.width) <= 0.0:
            continue
        result.append(ObservedVehicle(
            id=item.id,
            x=item.pos_x,
            y=item.pos_y,
            yaw_rad=-math.radians(item.ori_z),
            vx_mps=item.vel_x,
            vy_mps=item.vel_y,
            length_m=item.length,
            width_m=item.width,
        ))
    return tuple(result)


def _run_scene(settings: CrossroadSettings, log_interval_s: float) -> None:
    try:
        from metacar import GearMode, SceneAPI, VehicleControl
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先按 README 安装依赖。") from exc

    logger.info("等待本机仿真端连接，请启动单项「十字路口通行」的算法控制场景。")
    api = SceneAPI()
    api.connect()
    static_data = api.get_scene_static_data()
    route_points = [(point.x, point.y) for point in static_data.route or ()]
    scenes = {scene.name: scene for scene in static_data.sub_scenes}

    controller: CrossroadController | None = None
    stop_line_station: float | None = None
    approach_road_id: str | None = None
    scene_name: str | None = None
    previous_time: float | None = None
    next_log = 0.0
    last_frame_time: float | None = None
    last_frame_speed = 0.0
    interval_peak_accel = 0.0
    last_signal_state: str | None = None
    last_red_violation = False

    with closing(api.main_loop()) as frames:
        for message, _ in frames:
            status = message.scene_status
            pose = message.pose_gnss
            ego = message.main_vehicle
            elapsed = status.used_time
            if not math.isfinite(elapsed) or elapsed < 0.0:
                api.set_vehicle_control(VehicleControl(gear=GearMode.DRIVE, brake=0.45))
                raise ValueError("仿真端返回了无效的场景计时。")

            if scene_name is None:
                scene_name = status.sub_scene_name
                logger.info("当前场景 %s，时限 %.1f s", scene_name, status.time_limit)
            elif status.sub_scene_name != scene_name:
                logger.info("已切换到其他子场景，结束单项十字路口通行程序。")
                break

            if controller is None or (previous_time is not None and elapsed < previous_time):
                sub_scene = scenes.get(scene_name)
                end = status.end_point
                if end is None and sub_scene is not None:
                    end = sub_scene.end_point
                if end is None:
                    api.set_vehicle_control(VehicleControl(gear=GearMode.DRIVE, brake=0.45))
                    raise ValueError("本场景没有公开终点坐标，请核对关卡和字段权限。")
                start = (pose.pos_x, pose.pos_y)
                if sub_scene is not None and sub_scene.start_point is not None:
                    start = (sub_scene.start_point.x, sub_scene.start_point.y)
                time_limit = settings.time_limit_s
                if 0.0 < status.time_limit < time_limit:
                    logger.info(
                        "平台显示时限 %.1f s，低于规则 %.1f s；按规则时限执行。",
                        status.time_limit, time_limit,
                    )

                trajectory_points = [
                    (point.x, point.y) for point in getattr(message, "trajectory", None) or ()
                ]
                try:
                    path, source = _build_path(
                        route_points, trajectory_points, start, (end.x, end.y)
                    )
                except ValueError:
                    api.set_vehicle_control(VehicleControl(gear=GearMode.DRIVE, brake=0.45))
                    raise

                roads = getattr(static_data, "roads", None)
                approach_road_id, lane_width = _nearest_lane_road(roads, start)
                stop_line_station = _stop_line_station(
                    roads, path, approach_road_id
                )
                stop_line_source = "道路 stopLine"
                if stop_line_station is None:
                    stop_line_station = _stop_line_from_lights(message, path)
                    stop_line_source = "信号灯位置推断"
                if stop_line_station is None:
                    logger.warning(
                        "未找到停止线，红灯停车逻辑不可用；请检查 roads.stopLine "
                        "或信号灯位置字段。"
                    )

                scene_settings = settings
                if lane_width is not None:
                    scene_settings = replace(settings, lane_width_m=lane_width)
                scene_settings = replace(scene_settings, time_limit_s=time_limit)

                controller = CrossroadController(
                    path, scene_settings, stop_line_station=stop_line_station
                )
                previous_time = None
                next_log = elapsed
                interval_peak_accel = 0.0
                last_frame_time = None
                last_frame_speed = 0.0
                last_signal_state = None
                last_red_violation = False
                logger.info(
                    "参考路径来源 %s，长度 %.2f m，起点 (%.2f, %.2f)，终点 (%.2f, %.2f)，"
                    "车道宽 %s，时限 %.1f s",
                    source, path.length_m, start[0], start[1], end.x, end.y,
                    "未知" if lane_width is None else f"{lane_width:.2f} m",
                    time_limit,
                )
                if stop_line_station is None:
                    logger.info("停止线：未识别")
                else:
                    logger.info(
                        "停止线：%.2f m（来源 %s），起点车道道路 %s",
                        stop_line_station, stop_line_source,
                        approach_road_id or "未知",
                    )

            signal = _signal_for(
                message, controller.path, stop_line_station, approach_road_id
            )
            if signal.state != last_signal_state:
                remaining = "—" if signal.remaining_s is None \
                    else f"{signal.remaining_s:.1f}"
                logger.info(
                    "t=%.2f s 信号灯 %s -> %s，剩余 %s s，灯 %s",
                    elapsed, last_signal_state or "初始", signal.state,
                    remaining, signal.light_id or "未知",
                )
                last_signal_state = signal.state

            state = VehicleState(
                pose.pos_x, pose.pos_y, -math.radians(pose.ori_z),
                abs(ego.speed), ego.length, ego.width,
            )
            step = 0.05 if previous_time is None or elapsed <= previous_time \
                else elapsed - previous_time
            try:
                command = controller.update(
                    state, elapsed, step, _obstacles(message, ego.id), signal
                )
            except ValueError:
                api.set_vehicle_control(VehicleControl(gear=GearMode.DRIVE, brake=0.45))
                raise

            api.set_vehicle_control(VehicleControl(
                gear=GearMode.DRIVE,
                throttle=command.throttle,
                brake=command.brake,
                steering=command.steering,
                left_blinker_on=command.left_blinker,
                right_blinker_on=command.right_blinker,
            ))

            if command.red_violation and not last_red_violation:
                logger.warning("t=%.2f s 检测到红灯越线，平台可能按信号违规扣分。",
                               elapsed)
                last_red_violation = True

            if last_frame_time is not None and elapsed > last_frame_time:
                frame_accel = (abs(ego.speed) - last_frame_speed) / (elapsed - last_frame_time)
                interval_peak_accel = max(interval_peak_accel, abs(frame_accel))
            last_frame_time, last_frame_speed = elapsed, abs(ego.speed)

            if elapsed >= next_log:
                front = "—" if command.stop_line_distance_m is None \
                    else f"{command.stop_line_distance_m:5.2f}"
                lead_gap = "—" if command.lead_gap_m is None \
                    else f"{command.lead_gap_m:5.2f}"
                conflict = "—" if command.conflict_id is None \
                    else f"{command.conflict_id}({command.conflict_time_s:.1f}s)"
                stopped = "—" if command.stopped_front_m is None \
                    else f"{command.stopped_front_m:.2f}"
                logger.info(
                    "t=%6.2f s | %-4s | %-6s | %5.1f km/h | 剩余 %6.1f m | "
                    "横偏 %+5.2f m | 停止线前 %s m | 信号 %s | 红灯停车 %s | "
                    "停稳车头 %s m | 让行 %s | 冲突 %s | 前车净距 %s m | "
                    "目标 %5.1f km/h | 油门 %.3f | 刹车 %.3f | 转向 %+.3f | "
                    "区间|a|峰值 %.2f m/s² | 平台回显 油门 %.3f 刹车 %.3f",
                    elapsed, command.stage, command.phase,
                    abs(ego.speed) * 3.6, command.remaining_m,
                    command.lateral_m, front, command.signal_state,
                    "是" if command.red_stop else "否", stopped,
                    "是" if command.yielding else "否", conflict, lead_gap,
                    command.target_speed_mps * 3.6,
                    command.throttle, command.brake, command.steering,
                    interval_peak_accel, ego.throttle, ego.brake,
                )
                next_log = elapsed + max(log_interval_s, 0.1)
                interval_peak_accel = 0.0

            previous_time = elapsed

    logger.info("控制循环已结束，信号灯、压线与碰撞得分以平台记录为准。")
