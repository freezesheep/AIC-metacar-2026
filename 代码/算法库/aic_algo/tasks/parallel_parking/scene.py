"""泊车场景解析、接近车道与车位选择（由原 metacar_runner 抽出的算法部分）。

集中存放与平台数据格式相关的纯算法逻辑，供统一适配器和单项运行共用；
不再包含 SceneAPI 主循环。
"""

import logging
import math
from dataclasses import replace

from ...core.lane_reference import _bezier_bridge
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


def _parking_edges(static_data, center, along, outward, length, width):
    """提取泊车区域的道路边沿，车位口内的侧线留出可通行开口。"""
    cx, cy = center
    ux, uy = along
    nx, ny = outward

    def local(point):
        dx, dy = point.x - cx, point.y - cy
        return dx * ux + dy * uy, dx * nx + dy * ny

    segments = set()
    for road in getattr(static_data, "roads", ()) or ():
        for lane in getattr(road, "lanes", ()) or ():
            for edge in (getattr(lane, "left_border", None), getattr(lane, "right_border", None)):
                kind = getattr(edge, "type", None)
                if getattr(kind, "name", kind) not in ("SIDE_LINE", 2):
                    continue
                points = tuple(local(p) for p in getattr(edge, "path_points", ()) or ())
                for a, b in zip(points, points[1:]):
                    if (max(a[0], b[0]) < -35.0 or min(a[0], b[0]) > 16.0
                            or max(a[1], b[1]) < -6.0 or min(a[1], b[1]) > 10.0):
                        continue
                    segments.add(tuple(sorted((a, b))))
    edges = []
    for a, b in sorted(segments):
        dx, dy = b[0] - a[0], b[1] - a[1]
        distance = math.hypot(dx, dy)
        if distance < 1e-4:
            continue
        cuts = [0.0, 1.0]
        mouth = (abs(dx) >= 0.94 * distance
                 and max(abs(a[1] - width / 2), abs(b[1] - width / 2)) <= 0.35)
        if mouth:
            cuts.extend(t for side in (-length / 2, length / 2)
                        if 0.0 < (t := (side - a[0]) / dx) < 1.0)
            cuts.sort()
        for lo, hi in zip(cuts, cuts[1:]):
            u, v = a[0] + (lo + hi) * dx / 2, a[1] + (lo + hi) * dy / 2
            if mouth and abs(u) < length / 2:
                continue
            edges.append(ObservedObject(
                -1000 - len(edges), cx + u * ux + v * nx, cy + u * uy + v * ny,
                math.atan2(dx * uy + dy * ny, dx * ux + dy * nx), 0.0, 0.0,
                (hi - lo) * distance, 0.08, "static",
            ))
    return tuple(edges)


def _plan_parking(static_data, start, heading, end, settings, objects, *, preview=False):
    """在车位坐标系中搜索贴近车位的摆车位置，预检前进和倒车的车身扫掠。"""
    slots = slot_objects(objects)
    hint = min(slots, key=lambda slot: math.dist((slot.x, slot.y), end), default=None)
    cx, cy = (hint.x, hint.y) if hint is not None else end
    yaw = hint.yaw_rad if hint is not None else heading
    if hint is not None and hint.width_m > hint.length_m:
        yaw += math.pi / 2.0
    yaw = heading + math.remainder(yaw - heading, math.pi)
    ux, uy = math.cos(yaw), math.sin(yaw)
    nx, ny = -uy, ux
    dx, dy = start[0] - cx, start[1] - cy
    start_u = dx * ux + dy * uy
    start_v = dx * nx + dy * ny
    side = math.copysign(1.0, start_v)
    nx, ny, start_v = side * nx, side * ny, abs(start_v)
    length = max(hint.length_m, hint.width_m) if hint is not None else settings.slot_long_m
    width = min(hint.length_m, hint.width_m) if hint is not None else settings.slot_short_m
    edges = _parking_edges(static_data, (cx, cy), (ux, uy), (nx, ny), length, width)
    logger.info("平行泊车车身 %.2f×%.2f m，道路边沿（中心 x、y、航向°、长度 m）%s",
                settings.ego_length_m, settings.ego_width_m,
                [(round(o.x, 3), round(o.y, 3), round(math.degrees(o.yaw_rad), 2),
                  round(o.length_m, 3)) for o in edges])
    if start_u > -4.0 or math.cos(heading - yaw) < 0.85:
        raise ValueError("平行泊车进场余量或车头方向不适合摆车")

    def world(u, v):
        return cx + u * ux + v * nx, cy + u * uy + v * ny

    transition_end = min(-2.0, start_u + max(6.0, min(13.0, -start_u - 2.0)))
    advance = transition_end - start_u
    width_gap = (width + settings.ego_width_m) / 2.0
    failures = []
    plans = []
    approaches = []
    checked = replace(settings, max_turn_deg=min(58.0, settings.max_turn_deg),
                      maneuver_margin_m=0.025, maneuver_finish_m=0.065)
    for offset in (0.55, 0.25, 0.10, 0.40, 0.75, 1.05):
        separation = width_gap + offset
        if not settings.min_lateral_m <= separation <= settings.max_lateral_m:
            continue
        # 用起点航向和终点平行航向构造横移段，之后沿车位方向直行。
        if start_u < -18.0 and abs(start_v - separation) > 2.0:
            # 大横移从上游直道开始，起止曲率为零，在邻车前留出回正距离。
            join_u = min(-5.5, start_u + 28.0)
            points = _bezier_bridge((*start, heading, 0.0), (*world(join_u, separation), yaw, 0.0), 1.0)
        else:
            initial_slope = math.tan(heading - yaw) * side
            count = max(12, math.ceil(advance / 0.20))
            points = []
            for i in range(count + 1):
                t = i / count
                v = (start_v + (separation - start_v) * t * t * (3.0 - 2.0 * t)
                     + initial_slope * advance * t * (1.0 - t) ** 2)
                points.append(world(start_u + t * advance, v))
        path = PolylinePath((*points, world(14.0, separation)), "车位平行进场线")
        target, _ = _select_target(settings, objects, path, end, start)
        if math.dist((target.slot.x, target.slot.y), (cx, cy)) > 0.30:
            raise ValueError("平行泊车车位在规划期间发生变化")
        approaches.append((path, target))
        # 先比较平行起倒与小角度摆头。末段约 4 m 渐变到目标航向，保持车位坐标系不变。
        for stage, degrees in ((7.5, 0.0), (7.15, 3.0), (8.0, -3.0)):
            approach = path
            if degrees:
                slope = math.tan(math.radians(degrees))
                turn = [world(stage - 4.0 + i / 5, separation + slope * (i / 5)**2 / 8)
                        for i in range(21)]
                approach = PolylinePath((*points, *turn, world(stage + 2, separation + 4 * slope)),
                                        "平行泊车摆头进场线")
            try:
                controller = ParallelParkingController(
                    approach, target, replace(checked, stage_distance_m=stage), objects,
                    road_edges=edges, check_swept_path=True, search_only=True)
            except ValueError as exc:
                failures.append(str(exc))
                continue
            cost = controller.reverse_cost + 0.02 * abs(degrees) + 0.04 * abs(stage - 7.5)
            plans.append((cost, controller, target))
        if len(approaches) >= 2 and plans:
            break
    if plans:
        _, controller, target = min(plans, key=lambda item: item[0])
        logger.info("平行泊车比较 %d 组可行摆车位姿，%s，起倒航向 %.1f°，扫掠净空 %.3f m",
                    len(plans), controller.plan_summary(), math.degrees(controller.lane_heading),
                    controller.reverse_clearance_m)
        return controller, target
    # 进场预览和实时控制共用解释器。仅在停稳后的完整规划中展开多项式和双弧搜索。
    if preview:
        raise ValueError("预览未找到通过扫掠复核的摆车方案")
    for path, target in approaches:
        for stage in (7.5, 8.2, 9.0, 7.0, 9.8):
            try:
                return ParallelParkingController(
                    path, target, replace(checked, stage_distance_m=stage), objects,
                    road_edges=edges, check_swept_path=True), target
            except ValueError as exc:
                failures.append(str(exc))
    raise ValueError("平行泊车找不到安全的摆车与倒车路线：" + "；".join(dict.fromkeys(failures)))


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

