"""使用公开的 MetaCar SDK 逐帧读取状态并下发车辆变道控制。"""

import logging
import math
from contextlib import closing
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .controller import (
    PolylinePath,
    LaneChangeController,
    LaneChangeSettings,
    VehicleState,
)

logger = logging.getLogger(__name__)


def run_metacar(settings: LaneChangeSettings, log_interval_s: float) -> None:
    if not math.isfinite(log_interval_s) or log_interval_s < 0.0:
        raise ValueError("LOG_INTERVAL_S 应为大于或等于 0 的有限秒数。")

    log_dir = Path(__file__).resolve().parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"lane_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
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


def _build_path(route_points, trajectory_points,
                start: tuple[float, float], end: tuple[float, float],
                transition_length_m: float = 40.0,
                max_lane_offset_m: float = 8.0
                ) -> tuple[PolylinePath, str]:
    """按平台路线、推荐轨迹、起终点连线的顺序选择参考路径。

    路线已进入目标车道时直接使用；只沿原车道时在末段叠加平滑横移。
    两种公开输入都不可用时，变道场景的道路走向就是起点到终点的方向，
    用起终点连线兜底，保证任务仍能完成；连线也会被记录到日志。
    """
    failures: list[str] = []
    if route_points:
        try:
            return PolylinePath.from_lane_change(
                route_points, start, end,
                transition_length_m, max_lane_offset_m,
            ), "平台路线"
        except ValueError as exc:
            failures.append(f"平台路线不可用（{exc}）")
    if trajectory_points:
        try:
            return PolylinePath.from_lane_change(
                trajectory_points, start, end,
                transition_length_m, max_lane_offset_m,
            ), "推荐轨迹"
        except ValueError as exc:
            failures.append(f"推荐轨迹不可用（{exc}）")
    if math.hypot(end[0] - start[0], end[1] - start[1]) >= 1.0:
        return PolylinePath([start, end], "起终点连线"), "起终点连线（兜底）"
    detail = "；".join(failures) if failures else "平台未提供路线或推荐轨迹"
    raise ValueError(f"无法建立参考路径：{detail}")


def _run_scene(settings: LaneChangeSettings, log_interval_s: float) -> None:
    try:
        from metacar import GearMode, SceneAPI, VehicleControl
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先按 README 安装依赖。") from exc

    logger.info("等待本机仿真端连接，请启动单项「车辆变道」的算法控制场景。")
    api = SceneAPI()
    api.connect()
    static_data = api.get_scene_static_data()
    route_points = [(point.x, point.y) for point in static_data.route or ()]
    scenes = {scene.name: scene for scene in static_data.sub_scenes}

    controller: LaneChangeController | None = None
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
                logger.info("已切换到其他子场景，结束单项车辆变道程序。")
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
                # 规则 2.11 的时限是 200 s；训练端常把所有单项显示成 60 s，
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
                        settings.lane_change_length_m,
                        settings.max_lane_offset_m,
                    )
                except ValueError:
                    api.set_vehicle_control(VehicleControl(gear=GearMode.DRIVE, brake=0.45))
                    raise
                controller = LaneChangeController(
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
