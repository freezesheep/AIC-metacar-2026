"""使用公开的 MetaCar SDK 逐帧读取主车与交通参与者并下发路口控制。"""

import logging
import math
from contextlib import closing
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .controller import (
    JunctionController,
    JunctionSettings,
    ObservedVehicle,
    PolylinePath,
    VehicleState,
)

logger = logging.getLogger(__name__)


def run_metacar(settings: JunctionSettings, log_interval_s: float) -> None:
    if not math.isfinite(log_interval_s) or log_interval_s < 0.0:
        raise ValueError("LOG_INTERVAL_S 应为大于或等于 0 的有限秒数。")

    log_dir = Path(__file__).resolve().parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"junction_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    with closing(logging.FileHandler(log_path, mode="x", encoding="utf-8")) as handler:
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        try:
            logger.info("状态日志 %s", log_path)
            logger.info(
                "巡航 %.1f km/h | 路口限速 %.1f km/h | 让行线前移 %.1f m | "
                "冲突预测 %.1f s | 时限 %.1f s",
                settings.cruise_speed_kmh, settings.junction_speed_kmh,
                settings.yield_offset_m, settings.yield_horizon_s,
                settings.time_limit_s,
            )
            _run_scene(settings, log_interval_s)
        finally:
            logger.removeHandler(handler)


def _build_path(route_points, trajectory_points,
                start: tuple[float, float], end: tuple[float, float]
                ) -> tuple[PolylinePath, str]:
    """按平台路线、推荐轨迹的顺序选择参考路径。

    支路到主路的转弯无法只凭起终点还原，因此不生成直线兜底；两种公开
    输入都不可用时明确报错并制动。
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


def _lane_width_from_roads(roads, start: tuple[float, float]) -> float | None:
    """从道路车道信息中读取起点所在车道的宽度。"""
    best: tuple[float, float] | None = None
    for road in roads or ():
        for lane in getattr(road, "lanes", None) or ():
            points = [
                (point.x, point.y) for point in getattr(lane, "path_points", None) or ()
            ]
            if len(points) < 2:
                continue
            try:
                lane_path = PolylinePath(points, "车道中心线")
                distance = lane_path.project(*start).distance_m
            except ValueError:
                continue
            width = float(getattr(lane, "width", 0.0) or 0.0)
            if best is None or distance < best[0]:
                best = (distance, width)
    if best is not None and best[0] <= 5.0 and 2.5 <= best[1] <= 4.5:
        return best[1]
    return None


def _obstacles(message, ego_id: int) -> tuple[ObservedVehicle, ...]:
    try:
        from metacar.models import ObstacleType
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先按 README 安装依赖。") from exc

    # 路口场景的“其他交通参与者”可能包含行人、自行车和动态车辆；
    # 这些对象都参与让行判断，避免只对汽车生效。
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


def _run_scene(settings: JunctionSettings, log_interval_s: float) -> None:
    try:
        from metacar import GearMode, SceneAPI, VehicleControl
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先按 README 安装依赖。") from exc

    logger.info("等待本机仿真端连接，请启动单项「丁字路口通行」的算法控制场景。")
    api = SceneAPI()
    api.connect()
    static_data = api.get_scene_static_data()
    route_points = [(point.x, point.y) for point in static_data.route or ()]
    scenes = {scene.name: scene for scene in static_data.sub_scenes}

    controller: JunctionController | None = None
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
                logger.info("已切换到其他子场景，结束单项丁字路口通行程序。")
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
                # 规则 2.17 的时限是 200 s；平台显示更短时仅记录，不提前
                # 触发超时制动，避免在路口让行时被误判。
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

                lane_width = _lane_width_from_roads(
                    getattr(static_data, "roads", None), start
                )
                scene_settings = settings
                if lane_width is not None:
                    scene_settings = replace(settings, lane_width_m=lane_width)
                scene_settings = replace(scene_settings, time_limit_s=time_limit)

                controller = JunctionController(path, scene_settings)
                previous_time = None
                next_log = elapsed
                interval_peak_accel = 0.0
                last_frame_time = None
                last_frame_speed = 0.0
                logger.info(
                    "参考路径来源 %s，长度 %.2f m，起点 (%.2f, %.2f)，终点 (%.2f, %.2f)，"
                    "车道宽 %.2f m，时限 %.1f s",
                    source, path.length_m, start[0], start[1], end.x, end.y,
                    scene_settings.lane_width_m, time_limit,
                )
                if controller.junction_station is None:
                    logger.info("路线中未检测到明显转弯，按普通路径跟踪执行。")
                else:
                    logger.info(
                        "路口识别：转弯中心 %.2f m，转弯起点 %.2f m，让行线 %.2f m，%s",
                        controller.junction_station,
                        controller.turn_entry_station or 0.0,
                        controller.yield_station or 0.0,
                        "右转" if controller.turn_right else "左转",
                    )

            state = VehicleState(
                pose.pos_x, pose.pos_y, -math.radians(pose.ori_z),
                abs(ego.speed), ego.length, ego.width,
            )
            step = 0.05 if previous_time is None or elapsed <= previous_time \
                else elapsed - previous_time
            try:
                command = controller.update(
                    state, elapsed, step, _obstacles(message, ego.id)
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

            if last_frame_time is not None and elapsed > last_frame_time:
                frame_accel = (abs(ego.speed) - last_frame_speed) / (elapsed - last_frame_time)
                interval_peak_accel = max(interval_peak_accel, abs(frame_accel))
            last_frame_time, last_frame_speed = elapsed, abs(ego.speed)

            if elapsed >= next_log:
                junction = "—" if command.junction_remaining_m is None \
                    else f"{command.junction_remaining_m:6.1f}"
                lead_gap = "—" if command.lead_gap_m is None \
                    else f"{command.lead_gap_m:5.2f}"
                conflict = "—" if command.conflict_id is None \
                    else f"{command.conflict_id}({command.conflict_time_s:.1f}s)"
                logger.info(
                    "t=%6.2f s | %-4s | %-6s | %5.1f km/h | 剩余 %6.1f m | "
                    "横偏 %+5.2f m | 路口 %s m | 让行 %s | 冲突 %s | 前车净距 %s m | "
                    "目标 %5.1f km/h | 油门 %.3f | 刹车 %.3f | 转向 %+.3f | "
                    "区间|a|峰值 %.2f m/s² | 平台回显 油门 %.3f 刹车 %.3f",
                    elapsed, command.stage, command.phase,
                    abs(ego.speed) * 3.6, command.remaining_m,
                    command.lateral_m, junction,
                    "是" if command.yielding else "否", conflict, lead_gap,
                    command.target_speed_mps * 3.6,
                    command.throttle, command.brake, command.steering,
                    interval_peak_accel, ego.throttle, ego.brake,
                )
                next_log = elapsed + max(log_interval_s, 0.1)
                interval_peak_accel = 0.0

            previous_time = elapsed

    logger.info("控制循环已结束，路口让行、压线与碰撞得分以平台记录为准。")
