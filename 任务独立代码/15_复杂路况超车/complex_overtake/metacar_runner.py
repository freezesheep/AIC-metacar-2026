"""使用公开的 MetaCar SDK 逐帧读取主车与障碍车辆并下发复杂超车控制。"""

import logging
import math
from contextlib import closing
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .controller import (
    ComplexOvertakeController,
    ComplexOvertakeSettings,
    ObservedVehicle,
    PolylinePath,
    VehicleState,
    route_has_lane_change,
)
from .lanes import LanePlan, plan_lanes

logger = logging.getLogger(__name__)


def run_metacar(settings: ComplexOvertakeSettings,
                log_interval_s: float) -> None:
    if not math.isfinite(log_interval_s) or log_interval_s < 0.0:
        raise ValueError("LOG_INTERVAL_S 应为大于或等于 0 的有限秒数。")

    log_dir = Path(__file__).resolve().parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"complex_overtake_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    with closing(logging.FileHandler(log_path, mode="x", encoding="utf-8")) as handler:
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        try:
            logger.info("状态日志 %s", log_path)
            logger.info(
                "巡航 %.1f km/h | 默认车道宽 %.2f m | 默认横移长度 %.1f m | "
                "最多左移 %d 条 | 时限 %.1f s",
                settings.cruise_speed_kmh, settings.lane_width_m,
                settings.lane_change_length_m, settings.max_left_lanes,
                settings.time_limit_s,
            )
            _run_scene(settings, log_interval_s)
        finally:
            logger.removeHandler(handler)


def _build_path(route_points, trajectory_points,
                start: tuple[float, float], end: tuple[float, float]
                ) -> tuple[PolylinePath, str]:
    """按平台路线、推荐轨迹、起终点连线的顺序选择参考路径。"""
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
    if math.hypot(end[0] - start[0], end[1] - start[1]) >= 1.0:
        return PolylinePath([start, end], "起终点连线"), "起终点连线（兜底）"
    detail = "；".join(failures) if failures else "平台未提供路线或推荐轨迹"
    raise ValueError(f"无法建立参考路径：{detail}")


def _obstacles(message, ego_id: int) -> tuple[ObservedVehicle, ...]:
    try:
        from metacar.models import ObstacleType
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先按 README 安装依赖。") from exc

    vehicle_types = {
        ObstacleType.CAR, ObstacleType.TRUCK, ObstacleType.BUS,
        ObstacleType.SPECIAL_VEHICLE, ObstacleType.MOTORCYCLE,
        # 部分场景把脚本驱动的交通车标成 DYNAMIC；它同样需要按车辆避让。
        ObstacleType.DYNAMIC,
    }
    result: list[ObservedVehicle] = []
    for item in message.obstacles or ():
        if item.id == ego_id or item.type not in vehicle_types:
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


def _shift_length_for(lane_count: int) -> float:
    """每条车道约 16 m 横移距离，跨两条车道取 32 m。"""
    return max(20.0, min(55.0, 16.0 * max(1, lane_count)))


def _run_scene(settings: ComplexOvertakeSettings, log_interval_s: float) -> None:
    try:
        from metacar import GearMode, SceneAPI, VehicleControl
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先按 README 安装依赖。") from exc

    logger.info("等待本机仿真端连接，请启动单项「复杂路况超车」的算法控制场景。")
    api = SceneAPI()
    api.connect()
    static_data = api.get_scene_static_data()
    route_points = [(point.x, point.y) for point in static_data.route or ()]
    scenes = {scene.name: scene for scene in static_data.sub_scenes}

    controller: ComplexOvertakeController | None = None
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
                logger.info("已切换到其他子场景，结束单项复杂路况超车程序。")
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
                # 规则 2.15 的时限是 200 s；训练端常把单项显示成 30/60 s，
                # 但实测场景在显示时限后仍继续运行。平台若真的提前结束，
                # 以平台判定为准。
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

                try:
                    lane_plan = plan_lanes(
                        getattr(static_data, "roads", None), start,
                        (end.x, end.y), path, settings.lane_width_m,
                        settings.max_left_lanes,
                    )
                except ValueError as exc:
                    logger.warning("车道规划失败（%s），按默认单车道横移。", exc)
                    lane_plan = LanePlan(
                        left_lane_count=1,
                        lane_width_m=settings.lane_width_m,
                        start_offset_m=0.0,
                        high_speed_offset_m=settings.lane_width_m,
                        return_offset_m=0.0,
                        start_lane_id="",
                        high_speed_lane_id=None,
                        end_lane_id="",
                        source="车道规划失败，默认左移 1 条",
                    )

                shift_length = _shift_length_for(lane_plan.left_lane_count)
                scene_settings = replace(
                    settings,
                    lane_width_m=lane_plan.lane_width_m,
                    lane_change_length_m=shift_length,
                    time_limit_s=time_limit,
                )
                route_offset = route_has_lane_change(path)
                auto_offset = (not route_offset) \
                    and lane_plan.high_speed_offset_m >= 1.0
                controller = ComplexOvertakeController(
                    path, scene_settings,
                    pass_offset_m=lane_plan.high_speed_offset_m,
                    return_offset_m=lane_plan.return_offset_m,
                    start_offset_m=lane_plan.start_offset_m,
                    auto_lane_offset=auto_offset,
                )
                previous_time = None
                next_log = elapsed
                interval_peak_accel = 0.0
                last_frame_time = None
                last_frame_speed = 0.0
                logger.info(
                    "参考路径来源 %s，长度 %.2f m，起点 (%.2f, %.2f)，终点 (%.2f, %.2f)",
                    source, path.length_m, start[0], start[1], end.x, end.y,
                )
                logger.info(
                    "车道规划 %s | 左移 %d 条 | 起点偏移 %+.2f m | "
                    "高速车道偏移 %+.2f m | 终点车道偏移 %+.2f m | "
                    "横移长度 %.1f m | %s",
                    lane_plan.source, lane_plan.left_lane_count,
                    lane_plan.start_offset_m, lane_plan.high_speed_offset_m,
                    lane_plan.return_offset_m, shift_length,
                    "路线已含变道，直接跟踪" if not auto_offset
                    else "在原车道上叠加跨车道横移",
                )
                logger.info(
                    "起点车道 %s | 高速车道 %s | 终点车道 %s | 时限 %.1f s",
                    lane_plan.start_lane_id or "未知",
                    lane_plan.high_speed_lane_id or "未知",
                    lane_plan.end_lane_id or "未知",
                    time_limit,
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
                gap = "—" if command.lead_gap_m is None \
                    else f"{command.lead_gap_m:5.2f}"
                lead_speed = "—" if command.lead_speed_mps is None \
                    else f"{command.lead_speed_mps * 3.6:5.1f}"
                high_gap = "—" if command.high_speed_lead_gap_m is None \
                    else f"{command.high_speed_lead_gap_m:5.2f}"
                logger.info(
                    "t=%6.2f s | %-4s | %5.1f km/h | 剩余 %6.1f m | 横偏 %+5.2f m | "
                    "目标偏移 %+4.2f m | 前车净距 %s m | 高速道前车净距 %s m | "
                    "前车 %s km/h | 目标 %5.1f km/h | 油门 %.3f | 刹车 %.3f | "
                    "转向 %+.3f | 区间|a|峰值 %.2f m/s² | 平台回显 油门 %.3f 刹车 %.3f",
                    elapsed, command.stage, abs(ego.speed) * 3.6,
                    command.remaining_m, command.lateral_m, command.offset_m,
                    gap, high_gap, lead_speed,
                    command.target_speed_mps * 3.6,
                    command.throttle, command.brake, command.steering,
                    interval_peak_accel, ego.throttle, ego.brake,
                )
                next_log = elapsed + max(log_interval_s, 0.1)
                interval_peak_accel = 0.0

            previous_time = elapsed

    logger.info("控制循环已结束，超车合规性、压线与加减速得分以平台记录为准。")
