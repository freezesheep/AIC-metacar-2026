"""使用公开的 MetaCar SDK 逐帧读取状态并下发车辆切出控制。"""

import logging
import math
from contextlib import closing
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .controller import (
    PolylinePath,
    CutOutController,
    CutOutSettings,
    VehicleState,
)

logger = logging.getLogger(__name__)


def run_metacar(settings: CutOutSettings, log_interval_s: float) -> None:
    if not math.isfinite(log_interval_s) or log_interval_s < 0.0:
        raise ValueError("LOG_INTERVAL_S 应为大于或等于 0 的有限秒数。")

    log_dir = Path(__file__).resolve().parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"cutout_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    with closing(logging.FileHandler(log_path, mode="x", encoding="utf-8")) as handler:
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        try:
            logger.info("状态日志 %s", log_path)
            logger.info("巡航 %.1f km/h | 时限 %.1f s",
                        settings.cruise_speed_kmh, settings.time_limit_s)
            _run_scene(settings, log_interval_s)
        finally:
            logger.removeHandler(handler)


def _point_segment_distance(point, a, b) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    if length2 <= 1e-12:
        return math.hypot(point[0] - a[0], point[1] - a[1])
    ratio = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / length2
    ratio = min(1.0, max(0.0, ratio))
    return math.hypot(point[0] - (a[0] + ratio * dx),
                      point[1] - (a[1] + ratio * dy))


def _nearest_road(static_data, point: tuple[float, float]) -> tuple[object | None, object | None]:
    """找离给定点最近的可行驶道路和车道，用于核对起终点道路是否切换。"""
    best_distance = math.inf
    best_road = best_lane = None
    for road in getattr(static_data, "roads", ()) or ():
        if getattr(getattr(road, "driving_type", None), "value", None) != 1:
            continue
        for lane in getattr(road, "lanes", ()) or ():
            lane_points = [(float(p.x), float(p.y))
                           for p in getattr(lane, "path_points", ()) or ()]
            if len(lane_points) < 2:
                continue
            distance = min(_point_segment_distance(point, a, b)
                           for a, b in zip(lane_points, lane_points[1:]))
            if distance < best_distance:
                best_distance, best_road, best_lane = distance, road, lane
    return best_road, best_lane


def _build_path(route_points, trajectory_points,
                start: tuple[float, float], end: tuple[float, float]
                ) -> tuple[PolylinePath, str]:
    """按平台路线、推荐轨迹的顺序选择参考路径。

    车辆起点和终点不在同一条道路上，无法只凭起终点还原切出段的道路走向
    走向，因此不生成几何兜底路径；两种公开输入都不可用时明确报错并制动。
    """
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


def _run_scene(settings: CutOutSettings, log_interval_s: float) -> None:
    try:
        from metacar import GearMode, SceneAPI, VehicleControl
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先按 README 安装依赖。") from exc

    logger.info("等待本机仿真端连接，请启动单项「车辆切出」的算法控制场景。")
    api = SceneAPI()
    api.connect()
    static_data = api.get_scene_static_data()
    route_points = [(point.x, point.y) for point in static_data.route or ()]
    scenes = {scene.name: scene for scene in static_data.sub_scenes}

    controller: CutOutController | None = None
    scene_name: str | None = None
    previous_time: float | None = None
    next_log = 0.0
    last_frame_time: float | None = None
    last_frame_speed = 0.0
    interval_peak_accel = 0.0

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
                logger.info("已切换到其他子场景，结束单项车辆切出程序。")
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
                # 规则 2.27 的时限是 200 s；训练端常把所有单项显示成 60 s，
                # 但实测场景在 60 s 后仍继续运行。若这里采用 60 s，可能在
                # 距终点很近时触发“超时”并急刹。因此保留规则时限，平台若
                # 真的在更短时限强制结束，以平台判定为准。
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
                        route_points, trajectory_points,
                        start, (end.x, end.y),
                    )
                except ValueError:
                    api.set_vehicle_control(VehicleControl(gear=GearMode.DRIVE, brake=0.45))
                    raise
                controller = CutOutController(
                    path, replace(settings, time_limit_s=time_limit)
                )
                previous_time = None
                next_log = elapsed
                interval_peak_accel = 0.0
                last_frame_time = None
                last_frame_speed = 0.0
                logger.info(
                    "参考路径来源 %s，长度 %.2f m，起点 (%.2f, %.2f)，终点 (%.2f, %.2f)，"
                    "时限 %.1f s",
                    source, path.length_m, start[0], start[1], end.x, end.y,
                    time_limit,
                )
                start_road, start_lane = _nearest_road(static_data, start)
                end_road, end_lane = _nearest_road(static_data, (end.x, end.y))
                start_name = (getattr(start_road, "id", "?"),
                              getattr(start_lane, "id", "?"))
                end_name = (getattr(end_road, "id", "?"), getattr(end_lane, "id", "?"))
                changed = (start_road is not None and end_road is not None
                           and getattr(start_road, "id", None)
                           != getattr(end_road, "id", None))
                logger.info(
                    "起点道路 %s/车道 %s → 终点道路 %s/车道 %s（%s）",
                    start_name[0], start_name[1], end_name[0], end_name[1],
                    "道路已切换" if changed else "道路未切换",
                )
                if not changed:
                    logger.warning(
                        "规则 2.27：到达同一车道终点不视为完成。"
                        "请核对 scene_status.end_point 和平台路线是否落在目标道路。"
                    )

            state = VehicleState(
                pose.pos_x, pose.pos_y, -math.radians(pose.ori_z), abs(ego.speed),
            )
            step = 0.05 if previous_time is None or elapsed <= previous_time \
                else elapsed - previous_time
            try:
                command = controller.update(state, elapsed, step)
            except ValueError:
                api.set_vehicle_control(VehicleControl(gear=GearMode.DRIVE, brake=0.45))
                raise

            api.set_vehicle_control(VehicleControl(
                gear=GearMode.DRIVE,
                throttle=command.throttle,
                brake=command.brake,
                steering=command.steering,
            ))

            if last_frame_time is not None and elapsed > last_frame_time:
                frame_accel = (abs(ego.speed) - last_frame_speed) / (elapsed - last_frame_time)
                interval_peak_accel = max(interval_peak_accel, abs(frame_accel))
            last_frame_time, last_frame_speed = elapsed, abs(ego.speed)

            if elapsed >= next_log:
                logger.info(
                    "t=%6.2f s | %-10s | %5.1f km/h | 剩余 %6.2f m | 横偏 %+5.2f m | "
                    "曲率 %6.3f 1/m | 目标 %5.1f km/h | 油门 %.3f | 刹车 %.3f | "
                    "转向 %+.3f | 区间|a|峰值 %.2f m/s² | 平台回显 油门 %.3f 刹车 %.3f",
                    elapsed, command.phase, abs(ego.speed) * 3.6,
                    command.remaining_m, command.lateral_m,
                    command.curvature_1pm, command.target_speed_mps * 3.6,
                    command.throttle, command.brake, command.steering,
                    interval_peak_accel, ego.throttle, ego.brake,
                )
                next_log = elapsed + max(log_interval_s, 0.1)
                interval_peak_accel = 0.0

            previous_time = elapsed

    logger.info("控制循环已结束，压线与加减速得分以平台记录为准。")
