"""泊车场景解析、接近车道与车位选择（由原 metacar_runner 抽出的算法部分）。

集中存放与平台数据格式相关的纯算法逻辑，供统一适配器和单项运行共用；
不再包含 SceneAPI 主循环。
"""

import logging
import math

from .controller import (
    ParkingController,
    ParkingSettings,
    VehicleState,
)
from .geometry import PolylinePath, point_in_obb, point_xy
from .slots import (
    ObservedObject,
    orient_slots,
    select_target_slot,
    slot_objects,
    synthetic_slot,
)

logger = logging.getLogger(__name__)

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
    # 规则文档给出的数值；SDK 返回整数而不是枚举时也能识别。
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


def _opposite_road_edges(static_data, slot) -> tuple[ObservedObject, ...]:
    """将车位对侧附近的道路外边线纳入摆车空间检查。"""
    ux, uy = slot.along
    nx, ny = slot.inward
    cx, cy = slot.slot.x, slot.slot.y
    edges = set()
    for road in getattr(static_data, "roads", ()) or ():
        for lane in getattr(road, "lanes", ()) or ():
            for edge in (getattr(lane, "left_border", None), getattr(lane, "right_border", None)):
                kind = getattr(edge, "type", None)
                if getattr(kind, "name", kind) not in ("SIDE_LINE", 2):
                    continue
                points = [point_xy(p) for p in (getattr(edge, "path_points", ()) or ())]
                for p0, p1 in zip(points, points[1:]):
                    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                    length = math.hypot(dx, dy)
                    if length <= 0.1 or abs(dx * ux + dy * uy) < 0.75 * length:
                        continue
                    stations = [(x - cx) * ux + (y - cy) * uy for x, y in (p0, p1)]
                    if max(stations) < -16.0 or min(stations) > 9.0:
                        continue
                    sides = [(x - cx) * nx + (y - cy) * ny for x, y in (p0, p1)]
                    if max(sides) > -slot.lateral_m - 0.1 or min(sides) < -slot.lateral_m - 6.0:
                        continue
                    edges.add(tuple(sorted((p0, p1))))
    return tuple(
        ObservedObject(-1000 - i, 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]),
                       math.atan2(b[1] - a[1], b[0] - a[0]), 0.0, 0.0,
                       math.dist(a, b), 0.08, "static")
        for i, (a, b) in enumerate(sorted(edges))
    )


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
    """让路径方向与主车航向一致，并裁掉主车身后的部分。"""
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
    """没有路线/车道数据时，用起点航向构造一条直线车道。

    车位必须落在这条直线两侧 ``max_lateral_m`` 内，且不能明显位于起点
    后方；否则说明起点航向不是停车场的行车道方向，不能再兜底。
    """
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
    """选主车起点所在、且目标车位位于侧方的道路车道中心线。"""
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
        heading_error = abs(math.remainder(heading - ego_heading, math.tau))
        if heading_error > math.radians(30.0):
            continue
        target_distance = path.project(*target_xy).distance_m
        if not min_lateral_m <= target_distance <= max_lateral_m:
            continue
        score = start_distance + 0.5 * heading_error
        if best is None or score < best[0]:
            best = (score, path)
    return None if best is None else best[1]


def _route_approach_path(path: PolylinePath, target_xy: tuple[float, float],
                         min_lateral_m: float, max_lateral_m: float,
                         target_slot: ObservedObject | None) -> PolylinePath | None:
    """保留进场路线，在驶入车位前沿最后一段可用车道向前延伸。"""
    goal_station = path.project(*target_xy).station_m
    if target_slot is None:
        depth_heading = path.point_at(max(0.0, goal_station - 0.5))[2]
        min_clearance = min_lateral_m
    else:
        depth_heading = target_slot.yaw_rad
        if target_slot.width_m > target_slot.length_m:
            depth_heading += 0.5 * math.pi
        min_clearance = max(min_lateral_m, 0.5 * max(
            target_slot.length_m, target_slot.width_m,
        ) + 0.2)

    # 只在车位附近找一段方向稳定、与车位长轴近似垂直的路线。
    # 沿站距采样，兼容稀疏折线和密集推荐轨迹。
    probe_m = 3.0
    sample_m = 0.5
    search_m = 2.0 * max_lateral_m
    candidates = []
    for i in range(1, math.ceil(search_m / sample_m) + 1):
        station = goal_station - i * sample_m
        if station < probe_m:
            break
        x, y, heading = path.point_at(station)
        before_x, before_y, before_heading = path.point_at(station - probe_m)
        lane_heading = math.atan2(y - before_y, x - before_x)
        if max(abs(math.remainder(angle - lane_heading, math.tau))
               for angle in (heading, before_heading)) > math.radians(5.0):
            continue
        along_x, along_y = math.cos(lane_heading), math.sin(lane_heading)
        dx, dy = target_xy[0] - x, target_xy[1] - y
        along = dx * along_x + dy * along_y
        lateral = abs(dx * along_y - dy * along_x)
        if along < -0.5 or not min_clearance <= lateral <= max_lateral_m:
            continue
        misalignment = abs(math.cos(depth_heading - lane_heading))
        if misalignment > math.sin(math.radians(12.0)):
            continue
        # 越过车位中心和倒车起点，为停车对正留出余量。
        extension = along + lateral + 5.0
        end = (x + extension * along_x, y + extension * along_y)
        candidates.append((misalignment, -station, end))

    for _, negative_station, end in sorted(candidates):
        station = -negative_station
        prefix = path.slice_stations_raw(0.0, station)
        approach = PolylinePath([*prefix.points, end], "平台进场路线及车位旁车道")
        projection = approach.project(*target_xy)
        if projection.station_m >= station - 0.5 \
                and min_clearance <= projection.distance_m <= max_lateral_m:
            return approach
    return None


def _build_lane_path(static_data, start: tuple[float, float],
                     ego_heading: float, target_xy: tuple[float, float],
                     max_lateral_m: float = 15.0,
                     min_lateral_m: float = 2.0,
                     target_slot: ObservedObject | None = None,
                     prefer_route: bool = False,
                     ) -> tuple[PolylinePath, str]:
    """从平台路线或车道中心线建立接近路径，单项还可沿起点航向兜底。

    只有当候选路径同时靠近主车起点和目标车位时才采用，避免平台路线
    只是远端地图路线（起点或车位偏离过大）时把泊车几何带偏。
    """
    failures: list[str] = []
    route_points = getattr(static_data, "route", None) or ()
    if len(route_points) >= 2:
        try:
            points = [point_xy(point) for point in route_points]
            path = PolylinePath(points, "平台路线")
            path, start_distance = _orient_and_trim(path, start, ego_heading)
            target_distance = path.project(*target_xy).distance_m
            if start_distance <= 8.0 and target_distance <= max_lateral_m:
                if target_distance < min_lateral_m:
                    if not prefer_route:
                        aisle = _straight_lane_path(
                            start, ego_heading, target_xy, max_lateral_m,
                        )
                        if (aisle is not None
                                and aisle.project(*target_xy).distance_m >= min_lateral_m):
                            return aisle, "起点航向直线（忽略路线入库段）"
                    approach = _route_approach_path(
                        path, target_xy, min_lateral_m, max_lateral_m, target_slot,
                    )
                    if approach is not None:
                        return approach, approach.name
                    lane_path = _best_road_lane(
                        static_data, start, ego_heading, target_xy,
                        min_lateral_m, max_lateral_m,
                    )
                    if lane_path is not None:
                        lane_path = lane_path.extend_straight(80.0)
                        logger.info(
                            "起点航向直线不可用，改用主车所在车道中心线"
                            "作为接近车道，按倒车入库执行。"
                        )
                        return lane_path, "道路车道中心线（忽略路线入库段）"
                    failures.append("平台路线驶入车位，且无可用接近车道")
                else:
                    return path, "平台路线"
            else:
                failures.append(
                    f"平台路线偏离（起点 {start_distance:.1f} m，"
                    f"车位 {target_distance:.1f} m）"
                )
        except ValueError as exc:
            failures.append(f"平台路线不可用（{exc}）")

    best: tuple[float, PolylinePath] | None = None
    for lane_path in _road_lane_paths(getattr(static_data, "roads", None)):
        try:
            path, start_distance = _orient_and_trim(
                lane_path, start, ego_heading
            )
        except ValueError as exc:
            failures.append(f"车道中心线不可用（{exc}）")
            continue
        target_distance = path.project(*target_xy).distance_m
        if start_distance > 10.0 or target_distance > max_lateral_m:
            continue
        if prefer_route and target_distance < min_lateral_m:
            continue
        score = target_distance + 0.5 * start_distance
        if best is None or score < best[0]:
            best = (score, path)
    if best is not None:
        logger.info("使用道路车道中心线作为接近路径。")
        return best[1], "道路车道中心线"

    fallback = None if prefer_route else _straight_lane_path(
        start, ego_heading, target_xy, max_lateral_m,
    )
    if fallback is not None:
        logger.warning(
            "平台未提供可用的路线或车道，按起点航向直线兜底；"
            "请核对 SceneStaticData.route 是否为空。"
        )
        return fallback, "起点航向直线兜底"

    detail = "；".join(failures) if failures else "平台未提供可用路线或车道"
    raise ValueError(f"无法建立接近车道的参考路径：{detail}")


def _select_target(settings: ParkingSettings, objects, lane_path,
                   end_point: tuple[float, float] | None,
                   ego_xy: tuple[float, float]):
    ego_station = lane_path.project(*ego_xy).station_m
    # 原始车位信息先完整记录，便于核对平台字段（即使随后被过滤）。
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
        default_depth_m=settings.slot_depth_m,
        default_cross_m=settings.slot_width_m,
        max_lateral_m=settings.max_lateral_m,
    )
    end_x, end_y = lane_path.points[-1]
    for slot in oriented:
        end_inside = point_in_obb(
            end_x, end_y, slot.slot.x, slot.slot.y,
            (slot.inward, slot.along),
            (0.5 * slot.depth_m, 0.5 * slot.cross_m), 0.8,
        )
        cosine, sine = math.cos(slot.slot.yaw_rad), math.sin(slot.slot.yaw_rad)
        long_axis = ((cosine, sine) if slot.slot.length_m >= slot.slot.width_m
                     else (-sine, cosine))
        alignment = abs(long_axis[0] * slot.inward[0]
                        + long_axis[1] * slot.inward[1])
        alignment_deg = math.degrees(math.acos(min(1.0, max(0.0, alignment))))
        logger.info(
            "候选车位 #%s 中心 (%.2f, %.2f)，距车道 %.2f m，"
            "尺寸 %.2f×%.2f m，%s%s，路线终点在车位内 %s，"
            "车位长轴与车道法向夹角 %.1f°",
            slot.slot.id, slot.slot.x, slot.slot.y, slot.lateral_m,
            slot.depth_m, slot.cross_m,
            "已占用" if slot.occupied else "可用",
            "（车位在路线上）" if slot.on_path else "",
            "是" if end_inside else "否", alignment_deg,
        )
        if alignment_deg > 15.0:
            logger.warning(
                "车位长轴与所选车道法向相差 %.1f°，倒车终态会斜停；"
                "请检查接近车道选择。", alignment_deg,
            )
    target = select_target_slot(
        oriented, end_point, ego_xy, ego_station_m=ego_station
    )
    if target is not None:
        return target, "车位障碍物"
    if end_point is not None:
        target = synthetic_slot(
            end_point, lane_path, settings.slot_depth_m, settings.slot_width_m
        )
        if target is not None:
            logger.warning(
                "未找到可用车位障碍物，按平台终点构造车位；请核对 "
                "PARKING_SLOT 字段和终点含义。"
            )
            return target, "平台终点兜底"
    raise ValueError("范围内没有可用车位，无法开始泊车。")

