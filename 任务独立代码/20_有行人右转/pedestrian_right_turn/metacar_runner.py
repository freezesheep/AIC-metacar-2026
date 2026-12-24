"""使用公开的 MetaCar SDK 读取信号灯、行人并下发有行人右转控制。"""

import logging
import math
from contextlib import closing
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .controller import (
    ObservedVehicle,
    PolylinePath,
    RightTurnController,
    RightTurnSettings,
    SignalState,
    VehicleState,
)

logger = logging.getLogger(__name__)


def run_metacar(settings: RightTurnSettings, log_interval_s: float) -> None:
    if not math.isfinite(log_interval_s) or log_interval_s < 0.0:
        raise ValueError("LOG_INTERVAL_S 应为大于或等于 0 的有限秒数。")

    log_dir = Path(__file__).resolve().parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"right_turn_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    with closing(logging.FileHandler(log_path, mode="x", encoding="utf-8")) as handler:
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        try:
            logger.info("状态日志 %s", log_path)
            logger.info(
                "巡航 %.1f km/h | 路口限速 %.1f km/h | 右转限速 %.1f km/h | "
                "红灯车头目标 %.1f m | 检测区 %.1f m | 停车制动力 %.2f | "
                "行人搜索 %.1f m / 停车净距 %.1f m / 预测 %.1f s | 时限 %.1f s",
                settings.cruise_speed_kmh, settings.intersection_speed_kmh,
                settings.turn_speed_kmh, settings.red_stop_front_m,
                settings.red_detection_zone_m, settings.hold_brake,
                settings.pedestrian_search_m, settings.pedestrian_stop_gap_m,
                settings.pedestrian_horizon_s, settings.time_limit_s,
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


def _phase_state(light, state_attr: str) -> str:
    state = getattr(light, state_attr, None)
    return "unknown" if state is None else _state_name(state)


def _phase_priority(state: str) -> int:
    """绿灯优先、其次黄灯、红灯，最后才是未知。"""
    return {"green": 0, "yellow": 1, "red": 2}.get(state, 3)


def _signal_for(message, path: PolylinePath, stop_line_station: float | None,
                approach_road_id: str | None) -> SignalState:
    """选择主车方向对应的信号灯，并读取右转/直行/左转状态。

    有行人右转以右转相位为主：右转箭头或直行圆盘只要有一个放行就
    按放行处理，避免平台的右转字段长期缺失或为红导致绿灯不起步。
    两个相位都不放行时按红灯停车。
    """
    if stop_line_station is None:
        return SignalState()
    stop_x, stop_y, _ = path.point_at(stop_line_station)
    before = path.point_at(max(0.0, stop_line_station - 10.0))[2]
    after = path.point_at(
        min(path.length_m, stop_line_station + 25.0)
    )[2]
    heading_change = math.remainder(after - before, math.tau)
    if abs(heading_change) < math.radians(20.0):
        phase_attrs = (
            ("straight_state", "straight_remaining_time"),
            ("right_state", "right_remaining_time"),
            ("left_state", "left_remaining_time"),
        )
    elif heading_change > 0.0:
        phase_attrs = (
            ("straight_state", "straight_remaining_time"),
            ("left_state", "left_remaining_time"),
        )
    else:
        phase_attrs = (
            ("right_state", "right_remaining_time"),
            ("straight_state", "straight_remaining_time"),
        )

    approach_heading = path.point_at(max(0.0, stop_line_station - 10.0))[2]
    ux, uy = math.cos(approach_heading), math.sin(approach_heading)
    best: tuple[tuple[int, int, float], object] | None = None
    for group in getattr(message, "traffic_light_groups", None) or ():
        for light in getattr(group, "traffic_lights", None) or ():
            position = getattr(light, "position", None)
            if position is None:
                continue
            dx, dy = position.x - stop_x, position.y - stop_y
            distance = math.hypot(dx, dy)
            if distance > 80.0:
                continue
            road_id = str(getattr(light, "road_id", "") or "")
            road_match = 0 if approach_road_id \
                and road_id == approach_road_id else 1
            along = dx * ux + dy * uy
            lateral = -uy * dx + ux * dy
            ahead = 0 if along >= -2.0 else 1
            lateral_bucket = int(abs(lateral) // 5.0)
            key = (road_match, ahead, lateral_bucket, distance)
            if best is None or key < best[0]:
                best = (key, light)
    if best is None:
        return SignalState()
    light = best[1]

    chosen: tuple[int, int, str, float | None] | None = None
    for order, (state_attr, time_attr) in enumerate(phase_attrs):
        state = _phase_state(light, state_attr)
        remaining = getattr(light, time_attr, None)
        priority = _phase_priority(state)
        if chosen is None or (priority, order) < (chosen[0], chosen[1]):
            chosen = (priority, order, state, remaining)
    if chosen is None:
        return SignalState()
    _, _, state, remaining = chosen
    return SignalState(
        state=state,
        remaining_s=float(remaining) if remaining is not None else None,
        light_id=str(getattr(light, "id", "") or ""),
        straight_state=_phase_state(light, "straight_state"),
        left_state=_phase_state(light, "left_state"),
        right_state=_phase_state(light, "right_state"),
    )


def _log_candidate_lights(message, path: PolylinePath,
                          stop_line_station: float) -> None:
    """启动时列出所有信号灯及其相对停止线的位置，便于核对选灯。"""
    stop_x, stop_y, heading = path.point_at(stop_line_station)
    ux, uy = math.cos(heading), math.sin(heading)
    for group in getattr(message, "traffic_light_groups", None) or ():
        group_id = str(getattr(group, "id", "") or "—")
        for light in getattr(group, "traffic_lights", None) or ():
            position = getattr(light, "position", None)
            if position is None:
                continue
            dx, dy = position.x - stop_x, position.y - stop_y
            distance = math.hypot(dx, dy)
            along = dx * ux + dy * uy
            lateral = -uy * dx + ux * dy
            logger.info(
                "候选灯 %s（组 %s，road %s，距停止线 %.1f m，"
                "沿路 %+.1f m / 横向 %+.1f m）"
                "直行 %s / 左转 %s / 右转 %s",
                getattr(light, "id", "—"), group_id,
                getattr(light, "road_id", "—"), distance, along, lateral,
                _phase_state(light, "straight_state"),
                _phase_state(light, "left_state"),
                _phase_state(light, "right_state"),
            )


def _obstacles(message, ego_id: int) -> tuple[ObservedVehicle, ...]:
    try:
        from metacar.models import ObstacleType
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先按 README 安装依赖。") from exc

    kinds = {
        ObstacleType.PEDESTRIAN: "pedestrian",
        ObstacleType.BICYCLE: "bicycle",
        ObstacleType.RIDER: "bicycle",
    }
    # 规则文档给出的数值：PEDESTRIAN=4、BICYCLE=8、RIDER=17。
    # 如果 SDK 返回的是整数值而不是枚举，也能正确识别弱势参与者。
    numeric_kinds = {4: "pedestrian", 8: "bicycle", 17: "bicycle"}
    participant_types = {
        ObstacleType.CAR, ObstacleType.TRUCK, ObstacleType.BUS,
        ObstacleType.SPECIAL_VEHICLE, ObstacleType.MOTORCYCLE,
        ObstacleType.DYNAMIC, ObstacleType.PEDESTRIAN,
        ObstacleType.BICYCLE, ObstacleType.RIDER,
    }
    result: list[ObservedVehicle] = []
    for item in message.obstacles or ():
        if item.id == ego_id:
            continue
        kind = kinds.get(item.type)
        if kind is None:
            raw_type = getattr(item.type, "value", item.type)
            kind = numeric_kinds.get(raw_type)
        if kind is None:
            if item.type not in participant_types:
                continue
            kind = "vehicle"
        if not all(math.isfinite(v) for v in (
            item.pos_x, item.pos_y, item.ori_z,
            item.vel_x, item.vel_y, item.length, item.width,
        )):
            continue
        length, width = item.length, item.width
        if kind in ("pedestrian", "bicycle") and min(length, width) <= 0.0:
            # 有的平台不给行人/骑行者尺寸；按 0.5 m 的保守包围盒处理，
            # 否则这些目标会被过滤掉，行人让行逻辑完全失效。
            length = width = 0.5
        if min(length, width) <= 0.0:
            continue
        result.append(ObservedVehicle(
            id=item.id,
            x=item.pos_x,
            y=item.pos_y,
            yaw_rad=-math.radians(item.ori_z),
            vx_mps=item.vel_x,
            vy_mps=item.vel_y,
            length_m=length,
            width_m=width,
            kind=kind,
        ))
    return tuple(result)


def _run_scene(settings: RightTurnSettings, log_interval_s: float) -> None:
    try:
        from metacar import GearMode, SceneAPI, VehicleControl
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先按 README 安装依赖。") from exc

    logger.info("等待本机仿真端连接，请启动单项「有行人右转」的算法控制场景。")
    api = SceneAPI()
    api.connect()
    static_data = api.get_scene_static_data()
    route_points = [(point.x, point.y) for point in static_data.route or ()]
    scenes = {scene.name: scene for scene in static_data.sub_scenes}

    controller: RightTurnController | None = None
    stop_line_station: float | None = None
    approach_road_id: str | None = None
    scene_name: str | None = None
    previous_time: float | None = None
    next_log = 0.0
    last_frame_time: float | None = None
    last_frame_speed = 0.0
    interval_peak_accel = 0.0
    last_signal_state: str | None = None
    last_signal_detail: tuple[str, str, str, str] | None = None
    signal_red_since: float | None = None
    signal_red_initial_remaining: float | None = None
    signal_remaining_changed_at = 0.0
    last_signal_remaining: float | None = None
    signal_stale = False
    last_red_violation = False
    last_pedestrian_id: int | None = None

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
                logger.info("已切换到其他子场景，结束单项有行人右转程序。")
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

                controller = RightTurnController(
                    path, scene_settings, stop_line_station=stop_line_station
                )
                previous_time = None
                next_log = elapsed
                interval_peak_accel = 0.0
                last_frame_time = None
                last_frame_speed = 0.0
                last_signal_state = None
                last_signal_detail = None
                signal_red_since = None
                signal_red_initial_remaining = None
                signal_remaining_changed_at = elapsed
                last_signal_remaining = None
                signal_stale = False
                last_red_violation = False
                last_pedestrian_id = None
                logger.info(
                    "参考路径来源 %s，长度 %.2f m，起点 (%.2f, %.2f)，终点 (%.2f, %.2f)，"
                    "车道宽 %s，时限 %.1f s",
                    source, path.length_m, start[0], start[1], end.x, end.y,
                    "未知" if lane_width is None else f"{lane_width:.2f} m",
                    time_limit,
                )
                tail = path.points[-4:]
                logger.info(
                    "路径末端点：%s",
                    " -> ".join(f"({x:.2f}, {y:.2f})" for x, y in tail),
                )
                logger.info(
                    "终点前 %.1f m 保持航向 %.1f°（取自终点区前 5 m）",
                    controller.settings.final_approach_m,
                    math.degrees(controller.final_heading_rad),
                )
                if stop_line_station is None:
                    logger.info("停止线：未识别")
                else:
                    logger.info(
                        "停止线：%.2f m（来源 %s），起点车道道路 %s",
                        stop_line_station, stop_line_source,
                        approach_road_id or "未知",
                    )
                direction_text = {
                    "left": "左转", "right": "右转（有行人）", "none": "未识别转向",
                }[controller.turn_direction]
                logger.info(
                    "转向判定：%s，右转限速 %.1f km/h，行人搜索 %.1f m，"
                    "停车净距 %.1f m，预测时间窗 %.1f s",
                    direction_text, scene_settings.turn_speed_kmh,
                    scene_settings.pedestrian_search_m,
                    scene_settings.pedestrian_stop_gap_m,
                    scene_settings.pedestrian_horizon_s,
                )
                if stop_line_station is not None:
                    _log_candidate_lights(message, path, stop_line_station)

            signal = _signal_for(
                message, controller.path, stop_line_station, approach_road_id
            )
            signal_detail = (
                signal.state, signal.straight_state,
                signal.left_state, signal.right_state,
            )
            if signal_detail != last_signal_detail:
                remaining = "—" if signal.remaining_s is None \
                    else f"{signal.remaining_s:.1f}"
                logger.info(
                    "t=%.2f s 信号灯 %s -> %s（直行 %s / 左转 %s / 右转 %s），"
                    "剩余 %s s，灯 %s",
                    elapsed, last_signal_state or "初始", signal.state,
                    signal.straight_state, signal.left_state,
                    signal.right_state, remaining, signal.light_id or "未知",
                )
                last_signal_state = signal.state
                last_signal_detail = signal_detail

            # 与任务 19 相同：平台可能只返回相邻道路的灯，主车方向视觉
            # 上已经绿灯但数据长期为红。红灯剩余时间冻结且超过初始倒计时
            # 3 s 时，按「信号未知」放行并记录警告。
            if signal.state in ("red", "yellow"):
                if signal_red_since is None:
                    signal_red_since = elapsed
                    signal_red_initial_remaining = signal.remaining_s
                    signal_remaining_changed_at = elapsed
                    last_signal_remaining = signal.remaining_s
                else:
                    remaining_now = signal.remaining_s
                    if remaining_now is not None \
                            and last_signal_remaining is not None \
                            and abs(remaining_now - last_signal_remaining) > 1e-3:
                        signal_remaining_changed_at = elapsed
                    last_signal_remaining = remaining_now
                frozen = elapsed - signal_remaining_changed_at >= 3.0
                initial_remaining = signal_red_initial_remaining \
                    if signal_red_initial_remaining is not None else 20.0
                if frozen and elapsed - signal_red_since >= initial_remaining + 3.0:
                    if not signal_stale:
                        logger.warning(
                            "信号灯数据红灯已超时（初始剩余 %.1f s，剩余值已 %.1f s "
                            "未变化），按未知信号放行；若平台画面仍是红灯请立即停止。",
                            initial_remaining,
                            elapsed - signal_remaining_changed_at,
                        )
                    signal_stale = True
            else:
                if signal_stale:
                    logger.info("信号灯数据恢复变化：当前 %s", signal.state)
                signal_stale = False
                signal_red_since = None
                signal_red_initial_remaining = None
                last_signal_remaining = None

            control_signal = signal
            if signal_stale:
                control_signal = SignalState(
                    state="unknown",
                    remaining_s=signal.remaining_s,
                    light_id=signal.light_id,
                    straight_state=signal.straight_state,
                    left_state=signal.left_state,
                    right_state=signal.right_state,
                )

            state = VehicleState(
                pose.pos_x, pose.pos_y, -math.radians(pose.ori_z),
                abs(ego.speed), ego.length, ego.width,
            )
            step = 0.05 if previous_time is None or elapsed <= previous_time \
                else elapsed - previous_time
            try:
                command = controller.update(
                    state, elapsed, step, _obstacles(message, ego.id),
                    control_signal,
                )
            except ValueError:
                api.set_vehicle_control(VehicleControl(gear=GearMode.DRIVE, brake=0.45))
                raise

            api.set_vehicle_control(VehicleControl(
                gear=GearMode.PARKING if command.park else GearMode.DRIVE,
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
            if command.pedestrian_id is not None \
                    and command.pedestrian_id != last_pedestrian_id:
                logger.info(
                    "t=%.2f s 检测到行人 %s 在右转轨迹前方 %.1f m，进入行人让行。",
                    elapsed, command.pedestrian_id,
                    command.pedestrian_gap_m or 0.0,
                )
            if command.pedestrian_id is None and last_pedestrian_id is not None:
                logger.info("t=%.2f s 行人已离开右转轨迹，恢复通行。", elapsed)
            last_pedestrian_id = command.pedestrian_id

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
                pedestrian = "—" if command.pedestrian_id is None \
                    else f"{command.pedestrian_id}({command.pedestrian_gap_m:.1f} m)"
                blinkers = "左" if command.left_blinker else (
                    "右" if command.right_blinker else "—"
                )
                signal_remaining = "—" if command.signal_remaining_s is None \
                    else f"{command.signal_remaining_s:.1f}"
                logger.info(
                    "t=%6.2f s | %-4s | %-6s | %5.1f km/h | 剩余 %6.1f m | "
                    "横偏 %+5.2f m | 停止线前 %s m | 信号 %s(%s s) | 红灯停车 %s | "
                    "驻车 %s | 停稳车头 %s m | 转向灯 %s | 行人 %s | "
                    "行人让行 %s(%.1f s) | 冲突 %s | 前车净距 %s m | "
                    "目标 %5.1f km/h | 油门 %.3f | 刹车 %.3f | "
                    "转向 %+.3f | 区间|a|峰值 %.2f m/s² | 平台回显 油门 %.3f 刹车 %.3f",
                    elapsed, command.stage, command.phase,
                    abs(ego.speed) * 3.6, command.remaining_m,
                    command.lateral_m, front, command.signal_state,
                    signal_remaining,
                    "是" if command.red_stop else "否",
                    "是" if command.park else "否", stopped,
                    blinkers, pedestrian,
                    "是" if command.pedestrian_yield else "否",
                    command.pedestrian_wait_s,
                    conflict, lead_gap,
                    command.target_speed_mps * 3.6,
                    command.throttle, command.brake, command.steering,
                    interval_peak_accel, ego.throttle, ego.brake,
                )
                next_log = elapsed + max(log_interval_s, 0.1)
                interval_peak_accel = 0.0

            previous_time = elapsed

    logger.info("控制循环已结束，信号灯、压线与碰撞得分以平台记录为准。")
