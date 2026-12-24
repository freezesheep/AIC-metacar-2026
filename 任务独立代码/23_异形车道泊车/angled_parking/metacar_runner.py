"""使用公开的 MetaCar SDK 读取异形（斜列式）车位、车辆并下发控制。"""

import logging
import math
from contextlib import closing
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .controller import (
    AngledParkingController,
    PLATFORM_REAR_AXLE_OFFSET_M,
    limit_stop_brake,
    AngledParkingSettings,
    VehicleState,
)
from .geometry import PolylinePath, point_in_obb
from .route_controller import RouteParkingController
from .slots import (
    ObservedObject,
    protected_road_edges,
    orient_slots,
    select_target_slot,
    slot_objects,
    synthetic_slot,
)

logger = logging.getLogger(__name__)


def run_metacar(settings: AngledParkingSettings,
                log_interval_s: float, diagnostic: bool = False) -> int:
    if not math.isfinite(log_interval_s) or log_interval_s < 0.0:
        raise ValueError("LOG_INTERVAL_S 应为大于或等于 0 的有限秒数。")
    log_dir = Path(__file__).resolve().parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"angled_park_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    with closing(logging.FileHandler(log_path, mode="x", encoding="utf-8")) as handler:
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        try:
            logger.info("状态日志 %s", log_path)
            logger.info(
                "入位方式 %s | 巡航 %.1f km/h | 入库速度 %.1f km/h | "
                "首选圆弧 %.2f m | 转弯起点容差 %.2f m | 保持 %.1f s | "
                "时限 %.1f s",
                settings.entry_mode, settings.cruise_speed_kmh,
                settings.park_speed_kmh, settings.arc_radius_m,
                settings.stage_tolerance_m, settings.hold_time_s,
                settings.time_limit_s,
            )
            if diagnostic:
                logger.info("静态诊断模式：只打印道路/边界/车位数据，不移动车辆。")
            return _run_scene(settings, log_interval_s, diagnostic)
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


def _with_start_merge(path: PolylinePath, start: tuple[float, float],
                      ego_heading: float) -> PolylinePath:
    """在道路中心线前接一段平滑合流，让自车从起点航向并入目标车道。

    本次实跑自车起点在直行车道上，车位所在车道在其东侧约 2 m。如果直接
    把道路中心线从起点投影处开始，低速起步时方向盘会立刻接近满舵，平台
    静摩擦下容易只抖不走。这里用一段三次贝塞尔从自车位置/航向过渡到
    目标车道上 10~18 m 处的点，再沿目标车道行驶。
    """
    x0, y0 = start
    lane_x, lane_y, _ = path.point_at(0.0)
    if math.hypot(lane_x - x0, lane_y - y0) < 0.6:
        return path
    merge_m = max(10.0, min(18.0, 3.0 * math.hypot(lane_x - x0,
                                                   lane_y - y0)))
    end_station = min(path.length_m, merge_m)
    ex, ey, end_heading = path.point_at(end_station)
    chord = math.hypot(ex - x0, ey - y0)
    control = max(2.0, 0.45 * chord)
    p1 = (x0 + math.cos(ego_heading) * control,
          y0 + math.sin(ego_heading) * control)
    p2 = (ex - math.cos(end_heading) * control,
          ey - math.sin(end_heading) * control)
    points: list[tuple[float, float]] = []
    steps = max(16, int(math.ceil(chord / 0.2)))
    for index in range(steps):
        t = index / steps
        s = 1.0 - t
        points.append((
            s ** 3 * x0 + 3 * s * s * t * p1[0]
            + 3 * s * t * t * p2[0] + t ** 3 * ex,
            s ** 3 * y0 + 3 * s * s * t * p1[1]
            + 3 * s * t * t * p2[1] + t ** 3 * ey,
        ))
    station = end_station
    while station < path.length_m:
        x, y, _ = path.point_at(station)
        points.append((x, y))
        station += 0.2
    x, y, _ = path.point_at(path.length_m)
    points.append((x, y))
    logger.info(
        "起点合流：自车 (%.2f, %.2f) 航向 %.1f° → 车道 (%.2f, %.2f)，"
        "合流长度 %.1f m",
        x0, y0, math.degrees(ego_heading), ex, ey, end_station,
    )
    return PolylinePath(points, f"{path.name}（含起点合流）")


def _expected_lane_distance(lane_heading: float, target_slot,
                            lane_width_m: float) -> float | None:
    """按车位尺寸和朝向估计车位中心到该车道中心线的合理距离。

    斜列车位的入口在车道边线上，车位中心沿长轴向车位深处偏移；把长轴
    和短轴在车道法向的投影相加，再加车道半宽，得到中心距离的估计。用它
    可以排除「起点所在直行车道」：那条车道虽然离自车最近，但车位中心
    距离明显小于斜列车位应有的深度。
    """
    if target_slot is None:
        return None
    long_m = max(target_slot.length_m, target_slot.width_m)
    short_m = min(target_slot.length_m, target_slot.width_m)
    if long_m <= 0.0 or short_m <= 0.0:
        return None
    base_heading = target_slot.yaw_rad \
        if target_slot.length_m >= target_slot.width_m \
        else target_slot.yaw_rad + 0.5 * math.pi
    beta = math.remainder(base_heading - lane_heading, math.tau)
    extent = 0.5 * long_m * abs(math.sin(beta)) \
        + 0.5 * short_m * abs(math.cos(beta))
    return 0.5 * lane_width_m + extent


def _lane_candidate_score(path: PolylinePath, start_distance: float,
                          target_xy: tuple[float, float], target_slot,
                          lane_width_m: float
                          ) -> tuple[float, float, float | None]:
    projection = path.project(*target_xy)
    target_distance = projection.distance_m
    heading = path.point_at(projection.station_m)[2]
    expected = _expected_lane_distance(heading, target_slot, lane_width_m)
    error = abs(target_distance - expected) if expected is not None else 0.0
    return error + 0.3 * start_distance, target_distance, expected


def _lane_expected_error(path: PolylinePath, target_xy: tuple[float, float],
                         target_slot, lane_width_m: float) -> float:
    projection = path.project(*target_xy)
    heading = path.point_at(projection.station_m)[2]
    expected = _expected_lane_distance(heading, target_slot, lane_width_m)
    if expected is None:
        return 0.0
    return abs(projection.distance_m - expected)


def _virtual_aisle_path(start: tuple[float, float], ego_heading: float,
                        target_xy: tuple[float, float], target_slot,
                        lane_width_m: float, max_lateral_m: float
                        ) -> PolylinePath | None:
    """没有合适的道路中心线时，按车位斜列几何构造一条平行车道。

    以自车起点航向为车道方向，把车道中心线放在「距车位中心为期望距离」
    的位置（与自车同侧）。本次实跑平台没有给出车位所在车道的中心线，
    自车起点直行车道距车位只有 2.13 m，按斜列几何应为 4.8 m 左右；构造
    的车道让规划器能建立可行圆弧，再由起点合流段并入。
    """
    expected = _expected_lane_distance(ego_heading, target_slot, lane_width_m)
    if expected is None or not 1.0 <= expected <= max_lateral_m:
        return None
    dir_x, dir_y = math.cos(ego_heading), math.sin(ego_heading)
    left_x, left_y = -dir_y, dir_x
    dx, dy = target_xy[0] - start[0], target_xy[1] - start[1]
    lateral = dx * left_x + dy * left_y
    if abs(lateral) < 0.5:
        lateral = expected
    lane_lateral = lateral - math.copysign(expected, lateral)
    base = (start[0] + left_x * lane_lateral,
            start[1] + left_y * lane_lateral)
    end = (base[0] + dir_x * 100.0, base[1] + dir_y * 100.0)
    logger.warning(
        "按车位斜列几何构造平行车道：自车横向偏移 %.2f m，车道距车位 "
        "%.2f m（期望 %.2f m），起点 (%.2f, %.2f)",
        lateral, abs(lateral - lane_lateral), expected, base[0], base[1],
    )
    return PolylinePath([base, end], "按车位几何构造的平行车道")


def _road_or_virtual(static_data, start: tuple[float, float],
                     ego_heading: float, target_xy: tuple[float, float],
                     min_lateral_m: float, max_lateral_m: float,
                     target_slot, lane_width_m: float
                     ) -> tuple[PolylinePath, str] | None:
    road = _best_road_lane(
        static_data, start, ego_heading, target_xy,
        min_lateral_m, max_lateral_m,
        target_slot=target_slot, lane_width_m=lane_width_m,
    )
    if road is not None:
        error = _lane_expected_error(
            road, target_xy, target_slot, lane_width_m
        )
        if error <= 1.5:
            return _with_start_merge(road, start, ego_heading), \
                "道路车道中心线"
        logger.warning(
            "道路车道距车位与斜列几何期望相差 %.2f m，改用按车位几何"
            "构造的平行车道。",
            error,
        )
    virtual = _virtual_aisle_path(
        start, ego_heading, target_xy, target_slot,
        lane_width_m, max_lateral_m,
    )
    if virtual is not None:
        return _with_start_merge(virtual, start, ego_heading), \
            "按车位几何构造的平行车道（兜底）"
    if road is not None:
        return _with_start_merge(road, start, ego_heading), \
            "道路车道中心线（与斜列几何偏差较大）"
    return None


def _best_road_lane(static_data, start: tuple[float, float],
                    ego_heading: float, target_xy: tuple[float, float],
                    min_lateral_m: float, max_lateral_m: float,
                    target_slot=None, lane_width_m: float = 3.5
                    ) -> PolylinePath | None:
    best: tuple[float, PolylinePath] | None = None
    for lane_path in _road_lane_paths(getattr(static_data, "roads", None)):
        try:
            path, start_distance = _orient_and_trim(
                lane_path, start, ego_heading
            )
        except ValueError:
            continue
        # 起点附近的同向车道；允许自车在相邻车道，通过 2~5 m 的横向
        # 位置差并入车位所在车道。
        if start_distance > 6.0:
            continue
        projection = path.project(*start)
        heading = path.point_at(projection.station_m)[2]
        if abs(math.remainder(heading - ego_heading, math.tau)) \
                > math.radians(30.0):
            continue
        score, target_distance, expected = _lane_candidate_score(
            path, start_distance, target_xy, target_slot, lane_width_m
        )
        if not min_lateral_m <= target_distance <= max_lateral_m:
            continue
        logger.info(
            "道路候选：起点投影 %.2f m，距车位 %.2f m，期望 %s，评分 %.2f",
            start_distance, target_distance,
            "未知" if expected is None else f"{expected:.2f} m", score,
        )
        if best is None or score < best[0]:
            best = (score, path)
    if best is not None:
        logger.info("选用道路车道，评分 %.2f", best[0])
    return None if best is None else best[1]


def _build_lane_path(static_data, start: tuple[float, float],
                     ego_heading: float, target_xy: tuple[float, float],
                     max_lateral_m: float = 12.0,
                     min_lateral_m: float = 1.0,
                     target_slot=None,
                     lane_width_m: float = 3.5
                     ) -> tuple[PolylinePath, str]:
    """优先平台路线；路线是泊车轨迹/不是车位所在车道时改用道路中心线。"""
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
                    # 平台路线是泊车轨迹，末段已经拐进车位；直接把它当
                    # 车道会让车位中心距车道过小（本次实跑为 2.13 m），
                    # 斜列车位几何无解。优先改用道路中心线（真正的车位
                    # 所在车道），找不到时再退回起点航向直线。
                    chosen = _road_or_virtual(
                        static_data, start, ego_heading, target_xy,
                        min_lateral_m, max_lateral_m,
                        target_slot, lane_width_m,
                    )
                    if chosen is not None:
                        lane_path, lane_source = chosen
                        logger.info(
                            "平台路线末端驶入车位（路线是泊车轨迹），"
                            "改用%s作为接近车道。", lane_source,
                        )
                        return lane_path,                             f"{lane_source}（平台路线为泊车轨迹）"
                    aisle = _straight_lane_path(
                        start, ego_heading, target_xy, max_lateral_m
                    )
                    if aisle is not None:
                        logger.warning(
                            "平台路线末端驶入车位，且没有找到合适的道路"
                            "中心线；退回起点航向直线，请核对场景道路数据。"
                        )
                        return aisle, "起点航向直线（忽略路线入库段）"
                    failures.append("平台路线驶入车位，且起点航向直线不可用")
                else:
                    projection = path.project(*target_xy)
                    heading = path.point_at(projection.station_m)[2]
                    expected = _expected_lane_distance(
                        heading, target_slot, lane_width_m
                    )
                    plausible = expected is None \
                        or abs(target_distance - expected) <= 2.5
                    if plausible:
                        logger.info(
                            "平台路线作为接近车道：距车位 %.2f m，期望 %s",
                            target_distance,
                            "未知" if expected is None
                            else f"{expected:.2f} m",
                        )
                        return path, "平台路线"
                    failures.append(
                        f"平台路线不是车位所在车道（距车位 "
                        f"{target_distance:.1f} m，期望 {expected:.1f} m）"
                    )
            else:
                failures.append(
                    f"平台路线偏离（起点 {start_distance:.1f} m，"
                    f"车位 {target_distance:.1f} m）"
                )
        except ValueError as exc:
            failures.append(f"平台路线不可用（{exc}）")

    chosen = _road_or_virtual(
        static_data, start, ego_heading, target_xy,
        min_lateral_m, max_lateral_m,
        target_slot, lane_width_m,
    )
    if chosen is not None:
        return chosen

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


def _platform_parking_route(static_data, start: tuple[float, float],
                            ego_heading: float, target
                            ) -> PolylinePath | None:
    """取平台从起点到车位的参考路线；终点须落在目标车位附近。

    泊车题的 route 不是普通车道中心线，而是包含泊车动作的参考轨迹。它
    可能是一段正向轨迹，也可能含换向点（先向前开过车位，再沿路线倒车）。
    只要终点落在目标车位附近，就交给 RouteParkingController 执行；不再
    丢弃它去拟合单段圆弧。
    """
    route_points = getattr(static_data, "route", None) or ()
    if len(route_points) < 3:
        return None
    try:
        path = PolylinePath(
            [(point.x, point.y) for point in route_points], "平台泊车路线"
        )
        path, start_distance = _orient_and_trim(path, start, ego_heading)
    except ValueError as exc:
        logger.warning("平台参考路线不可用：%s", exc)
        return None
    end_x, end_y, end_heading = path.point_at(path.length_m)
    end_distance = math.hypot(end_x - target.slot.x, end_y - target.slot.y)
    if start_distance > 3.0 or end_distance > 1.2:
        logger.info(
            "平台路线不作为泊车参考（起点偏离 %.2f m，终点距车位 %.2f m）",
            start_distance, end_distance,
        )
        return None
    end_delta = abs(math.remainder(
        end_heading - target.axis_heading_rad, math.tau
    ))
    end_delta = min(end_delta, abs(math.pi - end_delta))
    if end_delta > math.radians(25.0):
        logger.warning(
            "平台路线终点航向 %.1f° 与车位长轴（直线 %.1f°）相差 %.1f°，"
            "不是泊车轨迹，不能直接沿它行驶；改用解析规划。",
            math.degrees(end_heading),
            math.degrees(target.axis_heading_rad),
            math.degrees(end_delta),
        )
        return None
    logger.info(
        "平台参考路线：长度 %.2f m，终点 (%.2f, %.2f) 航向 %.1f°，"
        "距车位中心 %.2f m，终点航向与车位长轴相差 %.1f°",
        path.length_m, end_x, end_y, math.degrees(end_heading),
        end_distance, math.degrees(end_delta),
    )
    return path


def _forward_align_route(lane_path: PolylinePath, target,
                         settings: AngledParkingSettings, objects=(), road_edges=()
                         ) -> PolylinePath | None:
    """自规划「前进对正 + 倒车直线」路线。

    斜列倒车的难点是「在车位口内一边转一边进」。更稳的做法是先在车位
    外的空地把车头转到车位长轴方向（前进行驶），再沿车位长轴直线倒进
    车位：倒车段方向盘为 0，平台转向滞后不影响入位，车位两侧的横向
    余量只由换向点对正误差决定（换向前还有一次低速对正）。

    几何：车道中心线与车位长轴交于 E；选半径 R，前轮转角不超上限；
    前进圆弧起点 S=E−t·R·tan(|θ|/2)，终点 P=E−d·R·tan(|θ|/2)，
    θ 为车道方向到「车头朝外」方向的转角；路线 = 车道到 S + 前进圆弧
    + 从 P 沿车位长轴倒车到车位中心。
    """
    slot = target
    C = (slot.slot.x, slot.slot.y)
    t = (math.cos(slot.lane_heading_rad), math.sin(slot.lane_heading_rad))
    d = slot.axis
    hd = (-d[0], -d[1])
    theta = math.remainder(
        math.atan2(hd[1], hd[0]) - math.atan2(t[1], t[0]), math.tau
    )
    if not math.radians(10.0) <= abs(theta) <= math.radians(100.0):
        return None
    p0 = slot.lane_point
    det = t[0] * (-d[1]) - t[1] * (-d[0])
    if abs(det) < 1e-6:
        return None
    a = ((C[0] - p0[0]) * (-d[1])
         - (C[1] - p0[1]) * (-d[0])) / det
    E = (p0[0] + t[0] * a, p0[1] + t[1] * a)
    sign = 1.0 if theta > 0.0 else -1.0

    for radius in (6.0, 5.5, 5.0, 4.5, 4.0, 3.8):
        steer = math.atan(settings.wheelbase_m / radius)             / settings.wheel_angle_per_steer_rad
        if steer > settings.max_steering * 0.90:
            continue
        tangent_len = radius * math.tan(abs(theta) / 2.0)
        S = (E[0] - t[0] * tangent_len, E[1] - t[1] * tangent_len)
        Pa = (E[0] - d[0] * tangent_len, E[1] - d[1] * tangent_len)
        left = (-t[1] * sign, t[0] * sign)
        O = (S[0] + left[0] * radius, S[1] + left[1] * radius)
        phi0 = math.atan2(S[1] - O[1], S[0] - O[0])
        arc = [S]
        for index in range(1, 81):
            phi = phi0 + theta * index / 80
            arc.append((O[0] + radius * math.cos(phi),
                        O[1] + radius * math.sin(phi)))
        if math.hypot(arc[-1][0] - Pa[0], arc[-1][1] - Pa[1]) > 0.05:
            continue
        s_station = lane_path.project(*S).station_m
        if s_station < 3.0 or s_station > lane_path.length_m - 1.0:
            continue
        prefix = list(lane_path.slice_stations_raw(
            0.0, s_station
        ).points)
        reverse = [Pa]
        distance = math.hypot(C[0] - Pa[0], C[1] - Pa[1])
        steps = max(2, int(math.ceil(distance / 0.1)))
        for index in range(1, steps + 1):
            ratio = index / steps
            reverse.append((Pa[0] + (C[0] - Pa[0]) * ratio,
                            Pa[1] + (C[1] - Pa[1]) * ratio))
        try:
            route = PolylinePath(
                prefix + arc[1:] + reverse[1:], "前进对正+倒车直线"
            )
            RouteParkingController(
                route, target, settings, objects=objects, road_edges=road_edges
            )
        except (ValueError, ArithmeticError):
            continue
        logger.info(
            "自规划前进对正路线：R=%.1f m，前进圆弧起点 (%.2f, %.2f)，"
            "换向点 (%.2f, %.2f)，倒车直线 %.2f m",
            radius, S[0], S[1], Pa[0], Pa[1], distance,
        )
        return route
    return None


def _select_target(settings: AngledParkingSettings, objects, lane_path,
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
            (slot.axis, slot.cross),
            (0.5 * slot.long_m, 0.5 * slot.short_m), 0.8,
        )
        logger.info(
            "候选车位 #%s 中心 (%.2f, %.2f)，距车道 %.2f m，"
            "长×短 %.2f×%.2f m，%s，路线终点在车位内 %s，"
            "车位长轴与车道夹角 %+.1f°（来源 %s），入口 "
            "(%.2f, %.2f)",
            slot.slot.id, slot.slot.x, slot.slot.y, slot.lateral_m,
            slot.long_m, slot.short_m,
            "已占用" if slot.occupied else "可用",
            "是" if end_inside else "否", slot.angle_deg,
            slot.angle_source, slot.entry_point[0], slot.entry_point[1],
        )
        angle = abs(slot.angle_deg)
        if angle < 15.0:
            logger.warning(
                "车位长轴与车道仅 %.1f°，接近平行车位；任务 2.23 应下发"
                "斜列车位，请核对 PARKING_SLOT 的朝向字段。",
                angle,
            )
        elif angle > 85.0:
            logger.warning(
                "车位长轴与车道 %.1f°，接近垂直车位；请核对场景是否为"
                "异形斜列车位。",
                angle,
            )
        if slot.angle_source != "slot":
            logger.warning(
                "车位 #%s 自身朝向与车道接近平行，已改用附近停放车辆"
                "朝向 %.1f° 作为车位长轴。",
                slot.slot.id, slot.angle_deg,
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


def _log_static_diagnostics(static_data, objects, start, ego,
                            target_hint) -> None:
    """诊断模式：打印道路车道、左右边界（含双黄线）和障碍物真实范围。"""
    logger.info("===== 静态诊断开始 =====")
    logger.info(
        "主车 长 %.2f m × 宽 %.2f m（平台上报，可能含后视镜）；"
        "起点 (%.2f, %.2f)；目标 (%.2f, %.2f)",
        ego.length, ego.width, start[0], start[1],
        target_hint[0], target_hint[1],
    )
    try:
        from metacar.models import LineType
        type_names = {item.value: item.name for item in LineType}
    except ImportError:
        type_names = {}

    def type_text(border) -> str:
        raw = getattr(border.type, "value", border.type)
        name = type_names.get(raw, getattr(border.type, "name", str(raw)))
        return f"{name}({raw})"

    def points_of(path_points):
        return [(float(p.x), float(p.y)) for p in path_points or ()]

    def distance_to(point, xy):
        return math.hypot(point[0] - xy[0], point[1] - xy[1])

    def near(points, limit=35.0):
        return any(distance_to(p, start) <= limit
                   or distance_to(p, target_hint) <= limit for p in points)

    best_lane = None
    for road in getattr(static_data, "roads", None) or ():
        for lane in getattr(road, "lanes", None) or ():
            pts = points_of(getattr(lane, "path_points", None))
            if len(pts) < 2 or not near(pts):
                continue
            logger.info(
                "道路 %s 车道 %s 宽 %.2f m，中心线 %d 点，起点 "
                "(%.2f, %.2f)，终点 (%.2f, %.2f)",
                road.id, lane.id, lane.width, len(pts),
                pts[0][0], pts[0][1], pts[-1][0], pts[-1][1],
            )
            for side, border in (("左", lane.left_border),
                                 ("右", lane.right_border)):
                bpts = points_of(getattr(border, "path_points", None))
                if not bpts or not near(bpts):
                    continue
                logger.info(
                    "  道路 %s 车道 %s %s边界 类型 %s，%d 点：%s",
                    road.id, lane.id, side, type_text(border), len(bpts),
                    " ".join(f"({x:.2f},{y:.2f})" for x, y in bpts),
                )
            # 离起点最近的车道
            d = min(distance_to(p, start) for p in pts)
            if best_lane is None or d < best_lane[0]:
                best_lane = (d, road.id, lane, pts)

    if best_lane is not None:
        d, road_id, lane, pts = best_lane
        logger.info(
            "自车所在车道：道路 %s 车道 %s（中心线距起点 %.2f m），"
            "左边界 %s，右边界 %s",
            road_id, lane.id, d, type_text(lane.left_border),
            type_text(lane.right_border),
        )
        # 自车相对该车道的横向偏移（用最近线段估算）
        heading = math.atan2(pts[-1][1] - pts[0][1],
                             pts[-1][0] - pts[0][0])
        left = (-math.sin(heading), math.cos(heading))
        lateral = ((start[0] - pts[0][0]) * left[0]
                   + (start[1] - pts[0][1]) * left[1])
        logger.info("自车相对该车道中心线横向偏移 %.2f m（左正）", lateral)

    logger.info("障碍物真实范围（中心 / 航向 / 长×宽 / 角点范围）：")
    for obj in objects:
        yaw = obj.yaw_rad
        axis = (math.cos(yaw), math.sin(yaw))
        cross = (-axis[1], axis[0])
        corners = []
        for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            dx = sx * 0.5 * obj.length_m
            dy = sy * 0.5 * obj.width_m
            corners.append((obj.x + axis[0] * dx + cross[0] * dy,
                            obj.y + axis[1] * dx + cross[1] * dy))
        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]
        logger.info(
            "  #%s %s 中心 (%.2f, %.2f) 航向 %.1f° 长×宽 %.2f×%.2f，"
            "角点 x[%.2f, %.2f] y[%.2f, %.2f]",
            obj.id, obj.kind, obj.x, obj.y, math.degrees(yaw),
            obj.length_m, obj.width_m, min(xs), max(xs), min(ys), max(ys),
        )

    logger.info("双黄线/中间线（LineType.MIDDLE_LINE=1）：")
    found_middle = False
    for road in getattr(static_data, "roads", None) or ():
        for lane in getattr(road, "lanes", None) or ():
            for side, border in (("左", lane.left_border),
                                 ("右", lane.right_border)):
                raw = getattr(border.type, "value", border.type)
                if raw != 1:
                    continue
                bpts = points_of(getattr(border, "path_points", None))
                if not bpts:
                    continue
                found_middle = True
                logger.info(
                    "  道路 %s 车道 %s %s边界 %s 点：%s",
                    road.id, lane.id, side, type_text(border),
                    " ".join(f"({x:.2f},{y:.2f})" for x, y in bpts),
                )
    if not found_middle:
        logger.info("  平台未把任何边界标记为 MIDDLE_LINE(1)。")
    logger.info("===== 静态诊断结束 =====")


def _run_scene(settings: AngledParkingSettings,
               log_interval_s: float, diagnostic: bool = False) -> int:
    try:
        from metacar import GearMode, SceneAPI, VehicleControl
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先按 README 安装依赖。") from exc

    logger.info("等待本机仿真端连接，请启动单项「异形车道泊车」的算法控制场景。")
    api = SceneAPI()
    api.connect()
    static_data = api.get_scene_static_data()
    scenes = {scene.name: scene for scene in static_data.sub_scenes}

    controller = None
    scene_name: str | None = None
    previous_time: float | None = None
    next_log = 0.0
    last_frame_time: float | None = None
    last_frame_speed = 0.0
    interval_peak_accel = 0.0
    done_logged = False
    diagnostic_ready = False
    returned = 1
    gear_map = {
        "drive": GearMode.DRIVE,
        "reverse": GearMode.REVERSE,
        "parking": GearMode.PARKING,
        "neutral": GearMode.NEUTRAL,
    }
    echo_name = {value: key for key, value in gear_map.items()}

    def stop_vehicle(ego, brake, park=False):
        gear = ego.gear
        if park and math.isfinite(ego.speed) and abs(ego.speed) <= 0.07:
            gear = GearMode.PARKING
        brake = limit_stop_brake(brake, ego.speed, gear == ego.gear == GearMode.PARKING)
        api.set_vehicle_control(VehicleControl(gear=gear, brake=brake))

    with closing(api.main_loop()) as frames:
        for message, _ in frames:
            status = message.scene_status
            pose = message.pose_gnss
            ego = message.main_vehicle
            elapsed = status.used_time
            if not math.isfinite(elapsed) or elapsed < 0.0:
                stop_vehicle(ego, 0.45)
                raise ValueError("仿真端返回了无效的场景计时。")

            if scene_name is None:
                scene_name = status.sub_scene_name
                logger.info("当前场景 %s，平台时限 %.1f s",
                            scene_name, status.time_limit)
            elif status.sub_scene_name != scene_name:
                logger.info("已切换到其他子场景，结束单项异形泊车程序。")
                break

            if diagnostic_ready:
                stop_vehicle(ego, 0.45, park=True)
                if elapsed >= next_log:
                    logger.info("诊断模式：车辆保持驻车，t=%.1f s", elapsed)
                    next_log = elapsed + 2.0
                continue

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
                slot_objects_list = [
                    obj for obj in objects if obj.kind == "slot"
                ]
                slot_centers = [(obj.x, obj.y) for obj in slot_objects_list]
                target_slot_obj = None
                if slot_centers:
                    reference = end_xy if end_xy is not None else start
                    target_hint = min(
                        slot_centers,
                        key=lambda point: math.hypot(
                            point[0] - reference[0], point[1] - reference[1]
                        ),
                    )
                    target_slot_obj = min(
                        slot_objects_list,
                        key=lambda obj: math.hypot(
                            obj.x - target_hint[0], obj.y - target_hint[1]
                        ),
                    )
                else:
                    target_hint = end_xy if end_xy is not None else start
                if diagnostic:
                    _log_static_diagnostics(
                        static_data, objects, start, ego, target_hint
                    )
                    stop_vehicle(ego, 0.45, park=True)
                    logger.info(
                        "静态诊断模式：车辆保持驻车；数据已打印，"
                        "请结束场景。"
                    )
                    diagnostic_ready = True
                    returned = 0
                    continue
                try:
                    lane_path, source = _build_lane_path(
                        static_data, start, ego_heading, target_hint,
                        settings.max_lateral_m, settings.min_lateral_m,
                        target_slot=target_slot_obj,
                        lane_width_m=settings.lane_width_m,
                    )
                    target, target_source = _select_target(
                        settings, objects, lane_path, end_xy, start
                    )
                    scene_settings = replace(
                        settings,
                        ego_length_m=ego.length,
                        ego_width_m=ego.width,
                        rear_axle_offset_m=min(settings.rear_axle_offset_m or PLATFORM_REAR_AXLE_OFFSET_M,
                                               0.45 * ego.length),
                    )
                    vehicles = tuple(
                        obj for obj in objects
                        if obj.kind in ("vehicle", "static")
                    )
                    route_path = _platform_parking_route(
                        static_data, start, ego_heading, target
                    )
                    route_source = "平台参考路线"
                    edges = protected_road_edges(static_data, target)
                    controller = None
                    if route_path is not None:
                        try:
                            controller = RouteParkingController(
                                route_path, target, scene_settings,
                                objects=vehicles, road_edges=edges,
                            )
                            logger.info(
                                "使用%s执行泊车（含换向点则停车对正/"
                                "换挡）。", route_source,
                            )
                        except (ValueError, ArithmeticError) as exc:
                            logger.warning(
                                "%s不能执行（%s），改用解析圆弧规划。",
                                route_source, exc,
                            )
                            controller = None
                    if controller is None:
                        try:
                            controller = AngledParkingController(
                                lane_path, target, scene_settings, objects=vehicles, road_edges=edges,
                            )
                        except ValueError:
                            route_path = _forward_align_route(lane_path, target, scene_settings,
                                                              objects=vehicles, road_edges=edges)
                            if route_path is None:
                                raise
                            controller = RouteParkingController(
                                route_path, target, scene_settings, objects=vehicles, road_edges=edges,
                            )
                except (ValueError, ArithmeticError, AttributeError) as exc:
                    logger.exception("建立泊车控制器失败：%s", exc)
                    stop_vehicle(ego, 1.0)
                    raise

                if 0.0 < status.time_limit < settings.time_limit_s:
                    logger.info(
                        "平台显示时限 %.1f s，低于规则 %.1f s；程序按规则时限执行，但平台可能在显示时限处结束场景。",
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
                command = controller.update(state, elapsed, step,
                                            objects=_objects(message, ego.id),
                                            gear_echo=echo_name.get(ego.gear),
                                            steering_echo=getattr(ego, "steering", None))
            except ValueError:
                stop_vehicle(ego, 0.45)
                raise

            api.set_vehicle_control(VehicleControl(
                gear=gear_map[command.gear],
                throttle=command.throttle,
                brake=limit_stop_brake(command.brake, ego.speed,
                                       gear_map[command.gear] == ego.gear == GearMode.PARKING),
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
