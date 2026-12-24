"""使用公开的 MetaCar SDK 逐帧读取状态并下发直角转弯控制。"""

import logging
import math
from contextlib import closing
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .controller import (
    PolylinePath,
    RightTurnController,
    TurnSettings,
    VehicleState,
)

logger = logging.getLogger(__name__)


def run_metacar(settings: TurnSettings, turn_radius_m: float,
                log_interval_s: float) -> None:
    if not math.isfinite(turn_radius_m) or turn_radius_m <= 0.0:
        raise ValueError("TURN_RADIUS_M 应为大于 0 的有限米数。")
    if not math.isfinite(log_interval_s) or log_interval_s < 0.0:
        raise ValueError("LOG_INTERVAL_S 应为大于或等于 0 的有限秒数。")

    log_dir = Path(__file__).resolve().parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"turn_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    with closing(logging.FileHandler(log_path, mode="x", encoding="utf-8")) as handler:
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        try:
            logger.info("状态日志 %s", log_path)
            logger.info("巡航 %.1f km/h | 兜底转弯半径 %.2f m | 时限 %.1f s",
                        settings.cruise_speed_kmh, turn_radius_m,
                        settings.time_limit_s)
            _run_scene(settings, turn_radius_m, log_interval_s)
        finally:
            logger.removeHandler(handler)


def _build_path(route_points, trajectory_points,
                start: tuple[float, float], end: tuple[float, float],
                heading_rad: float, turn_radius_m: float
                ) -> tuple[PolylinePath, str]:
    """按平台路线、推荐轨迹、几何兜底的顺序选择参考路径。"""
    failures: list[str] = []
    if route_points:
        try:
            return PolylinePath.from_route(
                route_points, start, end, turn_radius_m
            ), "平台路线"
        except ValueError as exc:
            failures.append(f"平台路线不可用（{exc}）")
    if trajectory_points:
        try:
            return PolylinePath.from_route(
                trajectory_points, start, end, turn_radius_m
            ), "推荐轨迹"
        except ValueError as exc:
            failures.append(f"推荐轨迹不可用（{exc}）")
    try:
        return PolylinePath.right_angle_fallback(
            start, end, heading_rad, turn_radius_m
        ), "几何兜底"
    except ValueError as exc:
        detail = "；".join(failures + [str(exc)])
        raise ValueError(f"无法建立直角转弯参考路径：{detail}") from exc


def _run_scene(settings: TurnSettings, turn_radius_m: float,
               log_interval_s: float) -> None:
    try:
        from metacar import GearMode, SceneAPI, VehicleControl
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先按 README 安装依赖。") from exc

    logger.info("等待本机仿真端连接，请启动单项「直角转弯」的算法控制场景。")
    api = SceneAPI()
    api.connect()
    static_data = api.get_scene_static_data()
    route_points = [(point.x, point.y) for point in static_data.route or ()]
    scenes = {scene.name: scene for scene in static_data.sub_scenes}

    controller: RightTurnController | None = None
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
                logger.info("已切换到其他子场景，结束单项直角转弯程序。")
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
                    time_limit = status.time_limit

                heading = -math.radians(pose.ori_z)
                trajectory_points = [
                    (point.x, point.y) for point in getattr(message, "trajectory", None) or ()
                ]
                try:
                    path, source = _build_path(
                        route_points, trajectory_points,
                        start, (end.x, end.y), heading, turn_radius_m,
                    )
                except ValueError:
                    api.set_vehicle_control(VehicleControl(gear=GearMode.DRIVE, brake=0.45))
                    raise
                controller = RightTurnController(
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
