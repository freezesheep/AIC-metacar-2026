"""使用公开的 MetaCar SDK 读取平行车位、车辆并下发控制。"""

import logging
import math
from contextlib import closing
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .controller import (
    ParallelParkingController,
    ParallelParkingSettings,
    VehicleState,
)
from .geometry import PolylinePath, point_in_obb
from .slots import (
    ObservedObject,
    orient_slots,
    select_target_slot,
    slot_objects,
    synthetic_slot,
)

logger = logging.getLogger(__name__)


def run_metacar(settings: ParallelParkingSettings,
                log_interval_s: float) -> int:
    if not math.isfinite(log_interval_s) or log_interval_s < 0.0:
        raise ValueError("LOG_INTERVAL_S 应为大于或等于 0 的有限秒数。")
    log_dir = Path(__file__).resolve().parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"parallel_park_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    with closing(logging.FileHandler(log_path, mode="x", encoding="utf-8")) as handler:
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        try:
            logger.info("状态日志 %s", log_path)
            logger.info(
                "巡航 %.1f km/h | 倒车速度 %.1f km/h | 圆弧半径 %.2f m | "
                "直线对正 %.2f m | 保持 %.1f s | 时限 %.1f s",
                settings.cruise_speed_kmh, settings.park_speed_kmh,
                settings.arc_radius_m, settings.straight_tail_m,
                settings.hold_time_s, settings.time_limit_s,
            )
            return _run_scene(settings, log_interval_s)
        finally:
            logger.removeHandler(handler)


def _objects(message, ego_id: int) -> tuple[ObservedObject, ...]:
    try:
        from metacar.models import ObstacleType
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先按 README 安装依赖。") from exc

    kinds = {
        ObstacleType.PARKING_SLOT: "slot",
        ObstacleType.CAR: "vehicle",
        ObstacleType.TRUCK: "vehicle",
        ObstacleType.BUS: "vehicle",
        ObstacleType.SPECIAL_VEHICLE: "vehicle",
        ObstacleType.MOTORCYCLE: "vehicle",
        ObstacleType.DYNAMIC: "vehicle",
        ObstacleType.STATIC: "static",
        ObstacleType.ROAD_OBSTACLE: "static",
        ObstacleType.BICYCLE_STATIC: "static",
        ObstacleType.PEDESTRIAN: "pedestrian",
        ObstacleType.BICYCLE: "bicycle",
        ObstacleType.RIDER: "bicycle",
    }
    numeric_kinds = {
        30: "slot", 6: "vehicle", 18: "vehicle", 19: "vehicle",
        20: "vehicle", 21: "vehicle", 22: "vehicle",
        7: "static", 29: "static", 27: "static",
        4: "pedestrian", 8: "bicycle", 17: "bicycle",
    }
    result: list[ObservedObject] = []
    for item in message.obstacles or ():
        if item.id == ego_id:
            continue
        kind = kinds.get(item.type)
        if kind is None:
            raw_type = getattr(item.type, "value", item.type)
            kind = numeric_kinds.get(raw_type)
        if kind is None:
            continue
        if not all(math.isfinite(v) for v in (
            item.pos_x, item.pos_y, item.ori_z,
            item.vel_x, item.vel_y, item.length, item.width,
        )):
            continue
        length, width = item.length, item.width
        if kind in ("pedestrian", "bicycle") and min(length, width) <= 0.0:
            length = width = 0.5
        if min(length, width) <= 0.0:
            continue
        result.append(ObservedObject(
            id=item.id, x=item.pos_x, y=item.pos_y,
            yaw_rad=-math.radians(item.ori_z),
            vx_mps=item.vel_x, vy_mps=item.vel_y,
            length_m=length, width_m=width, kind=kind,
        ))
    return tuple(result)


def _road_lane_paths(roads) -> list[PolylinePath]:
    paths: list[PolylinePath] = []
    for road in roads or ():
        for lane in getattr(road, "lanes", None) or ():
            points = [
                (point.x, point.y)
                for point in getattr(lane, "path_points", None) or ()
            ]
            if len(points) < 2:
                continue
            try:
                paths.append(PolylinePath(points, "车道中心线"))
            except ValueError:
                continue
    return paths


def _orient_and_trim(path: PolylinePath, start: tuple[float, float],
                     ego_heading: float) -> tuple[PolylinePath, float]:
    projection = path.project(*start)
    tangent = path.point_at(projection.station_m)[2]
    if math.cos(tangent - ego_heading) < 0.0:
        path = PolylinePath(list(reversed(path.points)), f"{path.name}（反向）")
        projection = path.project(*start)
    if projection.station_m > 3.0:
        path = path.slice_stations_raw(projection.station_m, path.length_m)
        projection = path.project(*start)
    return path, projection.distance_m


def _straight_lane_path(start: tuple[float, float], ego_heading: float,
                        target_xy: tuple[float, float],
                        max_lateral_m: float) -> PolylinePath | None:
    ux, uy = math.cos(ego_heading), math.sin(ego_heading)
    dx, dy = target_xy[0] - start[0], target_xy[1] - start[1]
    along = dx * ux + dy * uy
    lateral = -uy * dx + ux * dy
    if along < -1.0 or abs(lateral) > max_lateral_m:
        return None
    length = max(20.0, along + 80.0)
    end = (start[0] + ux * length, start[1] + uy * length)
    return PolylinePath([start, end], "起点航向直线")


def _best_road_lane(static_data, start: tuple[float, float],
                    ego_heading: float, target_xy: tuple[float, float],
                    min_lateral_m: float, max_lateral_m: float
                    ) -> PolylinePath | None:
    best: tuple[float, PolylinePath] | None = None
    for lane_path in _road_lane_paths(getattr(static_data, "roads", None)):
        try:
            path, start_distance = _orient_and_trim(
                lane_path, start, ego_heading
            )
        except ValueError:
            continue
        if start_distance > 4.0:
            continue
        projection = path.project(*start)
        heading = path.point_at(projection.station_m)[2]
        if abs(math.remainder(heading - ego_heading, math.tau)) \
                > math.radians(30.0):
            continue
        target_distance = path.project(*target_xy).distance_m
        if not min_lateral_m <= target_distance <= max_lateral_m:
            continue
        score = start_distance
        if best is None or score < best[0]:
            best = (score, path)
    return None if best is None else best[1]


def _build_lane_path(static_data, start: tuple[float, float],
                     ego_heading: float, target_xy: tuple[float, float],
                     max_lateral_m: float = 6.0,
                     min_lateral_m: float = 1.2
                     ) -> tuple[PolylinePath, str]:
    """优先平台路线；路线驶入车位时改用起点航向直线；再退道路中心线。"""
    failures: list[str] = []
    route_points = getattr(static_data, "route", None) or ()
    if len(route_points) >= 2:
        try:
            points = [(point.x, point.y) for point in route_points]
            path = PolylinePath(points, "平台路线")
            path, start_distance = _orient_and_trim(path, start, ego_heading)
            target_distance = path.project(*target_xy).distance_m
            if start_distance <= 8.0 and target_distance <= max_lateral_m:
                if target_distance < 1.0:
                    # 平台路线是泊车轨迹，末段斜插进车位；平行泊车需要
                    # 沿车道行驶，因此改用起点航向直线作接近车道。
                    aisle = _straight_lane_path(
                        start, ego_heading, target_xy, max_lateral_m
                    )
                    if aisle is not None:
                        logger.info(
                            "平台路线末端驶入车位（路线是泊车轨迹），"
                            "改用起点航向直线作为接近车道。"
                        )
                        return aisle, "起点航向直线（忽略路线入库段）"
                    failures.append("平台路线驶入车位，且起点航向直线不可用")
                else:
                    return path, "平台路线"
            else:
                failures.append(
                    f"平台路线偏离（起点 {start_distance:.1f} m，"
                    f"车位 {target_distance:.1f} m）"
                )
        except ValueError as exc:
            failures.append(f"平台路线不可用（{exc}）")

    lane_path = _best_road_lane(
        static_data, start, ego_heading, target_xy,
        min_lateral_m, max_lateral_m,
    )
    if lane_path is not None:
        return lane_path, "道路车道中心线"

    fallback = _straight_lane_path(
        start, ego_heading, target_xy, max_lateral_m
    )
    if fallback is not None:
        logger.warning(
            "平台未提供可用的路线或车道，按起点航向直线兜底；"
            "请核对 SceneStaticData.route 是否为空。"
        )
        return fallback, "起点航向直线兜底"
    detail = "；".join(failures) if failures else "平台未提供可用路线或车道"
    raise ValueError(f"无法建立接近车道的参考路径：{detail}")


def _select_target(settings: ParallelParkingSettings, objects, lane_path,
                   end_point: tuple[float, float] | None,
                   ego_xy: tuple[float, float]):
    ego_station = lane_path.project(*ego_xy).station_m
    for obj in objects:
        if obj.kind not in ("vehicle", "static"):
            continue
        logger.info(
            "车辆障碍 #%s 位置 (%.2f, %.2f)，航向 %.1f°，尺寸 %.2f×%.2f m",
            obj.id, obj.x, obj.y, math.degrees(obj.yaw_rad),
            obj.length_m, obj.width_m,
        )
    for obj in objects:
        if obj.kind != "slot":
            continue
        projection = lane_path.project(obj.x, obj.y)
        logger.info(
            "原始车位 #%s 位置 (%.2f, %.2f)，航向 %.1f°，尺寸 %.2f×%.2f m，"
            "距车道 %.2f m，车道弧长 %.2f m",
            obj.id, obj.x, obj.y, math.degrees(obj.yaw_rad),
            obj.length_m, obj.width_m, projection.distance_m,
            projection.station_m,
        )
    oriented = orient_slots(
        slot_objects(objects), objects, lane_path,
        default_long_m=settings.slot_long_m,
        default_short_m=settings.slot_short_m,
        max_lateral_m=settings.max_lateral_m,
        min_lateral_m=settings.min_lateral_m,
    )
    end_x, end_y = lane_path.points[-1]
    for slot in oriented:
        end_inside = point_in_obb(
            end_x, end_y, slot.slot.x, slot.slot.y,
            (slot.along, slot.inward),
            (0.5 * slot.long_m, 0.5 * slot.short_m), 0.8,
        )
        slot_along_diff = abs(math.remainder(
            slot.slot.yaw_rad - slot.along_heading_rad, math.tau
        ))
        angle = min(math.degrees(slot_along_diff),
                    180.0 - math.degrees(slot_along_diff))
        logger.info(
            "候选车位 #%s 中心 (%.2f, %.2f)，距车道 %.2f m，"
            "长×短 %.2f×%.2f m，%s，路线终点在车位内 %s，"
            "车位朝向与车道夹角 %.1f°",
            slot.slot.id, slot.slot.x, slot.slot.y, slot.lateral_m,
            slot.long_m, slot.short_m,
            "已占用" if slot.occupied else "可用",
            "是" if end_inside else "否", angle,
        )
        if angle > 20.0:
            logger.warning(
                "车位朝向与车道夹角 %.1f° 偏大，请确认该车位是否为平行车位。",
                angle,
            )
    target = select_target_slot(
        oriented, end_point, ego_xy, ego_station_m=ego_station
    )
    if target is not None:
        return target, "车位障碍物"
    if end_point is not None:
        target = synthetic_slot(
            end_point, lane_path, settings.slot_long_m, settings.slot_short_m
        )
        if target is not None:
            logger.warning(
                "未找到可用车位障碍物，按平台终点构造车位；请核对 "
                "PARKING_SLOT 字段和终点含义。"
            )
            return target, "平台终点兜底"
    raise ValueError("范围内没有可用车位，无法开始泊车。")


def _run_scene(settings: ParallelParkingSettings,
               log_interval_s: float) -> int:
    try:
        from metacar import GearMode, SceneAPI, VehicleControl
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先按 README 安装依赖。") from exc

    logger.info("等待本机仿真端连接，请启动单项「平行车道泊车」的算法控制场景。")
    api = SceneAPI()
    api.connect()
    static_data = api.get_scene_static_data()
    scenes = {scene.name: scene for scene in static_data.sub_scenes}

    controller: ParallelParkingController | None = None
    scene_name: str | None = None
    previous_time: float | None = None
    next_log = 0.0
    last_frame_time: float | None = None
    last_frame_speed = 0.0
    interval_peak_accel = 0.0
    done_logged = False
    returned = 1
    gear_map = {
        "drive": GearMode.DRIVE,
        "reverse": GearMode.REVERSE,
        "parking": GearMode.PARKING,
    }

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
                logger.info("当前场景 %s，平台时限 %.1f s",
                            scene_name, status.time_limit)
            elif status.sub_scene_name != scene_name:
                logger.info("已切换到其他子场景，结束单项平行泊车程序。")
                break

            if controller is None or (
                previous_time is not None and elapsed < previous_time
            ):
                sub_scene = scenes.get(scene_name)
                end = status.end_point
                if end is None and sub_scene is not None:
                    end = sub_scene.end_point
                end_xy = None if end is None else (end.x, end.y)
                start = (pose.pos_x, pose.pos_y)
                if sub_scene is not None and sub_scene.start_point is not None:
                    start = (sub_scene.start_point.x, sub_scene.start_point.y)
                ego_heading = -math.radians(pose.ori_z)

                objects = _objects(message, ego.id)
                slot_count = sum(1 for obj in objects if obj.kind == "slot")
                logger.info(
                    "静态数据：路线 %d 点，道路 %d 条；障碍物 %d 个"
                    "（车位 %d）；起点 (%.2f, %.2f)，航向 %.1f°，终点 %s，"
                    "主车尺寸 %.2f×%.2f m",
                    len(getattr(static_data, "route", None) or ()),
                    len(getattr(static_data, "roads", None) or ()),
                    len(objects), slot_count, start[0], start[1],
                    math.degrees(ego_heading),
                    "未知" if end_xy is None
                    else f"({end_xy[0]:.2f}, {end_xy[1]:.2f})",
                    ego.length, ego.width,
                )
                slot_centers = [
                    (obj.x, obj.y) for obj in objects if obj.kind == "slot"
                ]
                if slot_centers:
                    reference = end_xy if end_xy is not None else start
                    target_hint = min(
                        slot_centers,
                        key=lambda point: math.hypot(
                            point[0] - reference[0], point[1] - reference[1]
                        ),
                    )
                else:
                    target_hint = end_xy if end_xy is not None else start
                try:
                    lane_path, source = _build_lane_path(
                        static_data, start, ego_heading, target_hint,
                        settings.max_lateral_m, settings.min_lateral_m,
                    )
                    target, target_source = _select_target(
                        settings, objects, lane_path, end_xy, start
                    )
                    scene_settings = replace(
                        settings,
                        ego_length_m=ego.length,
                        ego_width_m=ego.width,
                    )
                    vehicles = tuple(
                        obj for obj in objects
                        if obj.kind in ("vehicle", "static")
                    )
                    controller = ParallelParkingController(
                        lane_path, target, scene_settings, objects=vehicles
                    )
                except (ValueError, ArithmeticError, AttributeError) as exc:
                    logger.exception("建立泊车控制器失败：%s", exc)
                    api.set_vehicle_control(
                        VehicleControl(gear=GearMode.DRIVE, brake=1.0)
                    )
                    raise

                if 0.0 < status.time_limit < settings.time_limit_s:
                    logger.info(
                        "平台显示时限 %.1f s，低于规则 %.1f s；按规则时限执行。",
                        status.time_limit, settings.time_limit_s,
                    )
                logger.info(
                    "参考路径来源 %s，长度 %.2f m | 车位来源 %s",
                    source, lane_path.length_m, target_source,
                )
                logger.info("泊车计划：%s", controller.plan_summary())
                previous_time = None
                next_log = elapsed
                last_frame_time = None
                last_frame_speed = 0.0
                interval_peak_accel = 0.0
                done_logged = False

            state = VehicleState(
                pose.pos_x, pose.pos_y, -math.radians(pose.ori_z),
                ego.speed, ego.length, ego.width,
            )
            step = 0.05 if previous_time is None or elapsed <= previous_time \
                else elapsed - previous_time
            try:
                command = controller.update(state, elapsed, step)
            except ValueError:
                api.set_vehicle_control(VehicleControl(gear=GearMode.DRIVE, brake=0.45))
                raise

            api.set_vehicle_control(VehicleControl(
                gear=gear_map[command.gear],
                throttle=command.throttle,
                brake=command.brake,
                steering=command.steering,
                left_blinker_on=command.left_blinker,
                right_blinker_on=command.right_blinker,
            ))

            if last_frame_time is not None and elapsed > last_frame_time:
                frame_accel = (abs(ego.speed) - last_frame_speed) \
                    / (elapsed - last_frame_time)
                interval_peak_accel = max(interval_peak_accel, abs(frame_accel))
            last_frame_time, last_frame_speed = elapsed, abs(ego.speed)

            if command.done and not done_logged:
                logger.info(
                    "t=%.2f s 完成 5 s 驻车：车位中心距离 %.2f m，"
                    "航向误差 %+.1f°，峰值 |a| %.2f m/s²",
                    elapsed, command.slot_distance_m,
                    command.slot_heading_error_deg, interval_peak_accel,
                )
                done_logged = True
                returned = 0

            if elapsed >= next_log:
                blinkers = "左" if command.left_blinker else (
                    "右" if command.right_blinker else "—"
                )
                logger.info(
                    "t=%6.2f s | %-10s | %-10s | %5.1f km/h | 挡位 %s | "
                    "剩余 %6.2f m | 车位距 %5.2f m | 航向差 %+6.1f° | "
                    "目标 %5.1f km/h | 转向 %+.3f | 油门 %.3f | 刹车 %.3f | "
                    "转向灯 %s | 驻车 %.2f s | 区间|a|峰值 %.2f m/s²",
                    elapsed, command.stage, command.phase,
                    abs(ego.speed) * 3.6,
                    {"drive": "D", "reverse": "R", "parking": "P"}[command.gear],
                    command.remaining_m, command.slot_distance_m,
                    command.slot_heading_error_deg,
                    command.target_speed_mps * 3.6, command.steering,
                    command.throttle, command.brake, blinkers,
                    command.hold_elapsed_s, interval_peak_accel,
                )
                next_log = elapsed + max(log_interval_s, 0.1)
                interval_peak_accel = 0.0

            previous_time = elapsed

    logger.info("控制循环已结束，泊车位置、压线与碰撞得分以平台记录为准。")
    return returned
