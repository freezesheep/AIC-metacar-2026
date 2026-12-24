"""使用公开的 MetaCar SDK 逐帧读取状态并下发控制。"""

import logging
import math
from contextlib import closing
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .controller import StopController, StopSettings, VehicleState

logger = logging.getLogger(__name__)


def run_metacar(settings: StopSettings, log_interval_s: float) -> None:
    if not math.isfinite(log_interval_s) or log_interval_s < 0.0:
        raise ValueError("LOG_INTERVAL_S 应为大于或等于 0 的有限秒数。")

    log_dir = Path(__file__).resolve().parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"stop_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    with closing(logging.FileHandler(log_path, mode="x", encoding="utf-8")) as handler:
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        try:
            logger.info("状态日志 %s", log_path)
            logger.info("巡航 %.1f km/h | 规划加速度 %.2f m/s² | 规划减速度 %.2f m/s² | 保持 %.1f s",
                        settings.cruise_speed_kmh, settings.accel_mps2,
                        settings.decel_mps2, settings.hold_time_s)
            _run_scene(settings, log_interval_s)
        finally:
            logger.removeHandler(handler)


def _run_scene(settings: StopSettings, log_interval_s: float) -> None:
    try:
        from metacar import GearMode, SceneAPI, VehicleControl
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先按 README 安装依赖。") from exc

    logger.info("等待本机仿真端连接，请启动单项「车辆停止」的算法控制场景。")
    api = SceneAPI()
    api.connect()
    scenes = {scene.name: scene for scene in api.get_scene_static_data().sub_scenes}

    controller: StopController | None = None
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
            vehicle = message.main_vehicle
            elapsed = status.used_time
            if not math.isfinite(elapsed) or elapsed < 0.0:
                api.set_vehicle_control(VehicleControl(gear=GearMode.DRIVE, brake=0.45))
                raise ValueError("仿真端返回了无效的场景计时。")

            if scene_name is None:
                scene_name = status.sub_scene_name
                logger.info("当前场景 %s，时限 %.1f s", scene_name, status.time_limit)
            elif status.sub_scene_name != scene_name:
                logger.info("已切换到其他子场景，结束单项停车程序。")
                break

            # 首次进入或场景计时回退（重开）时重建控制器。
            if controller is None or (previous_time is not None and elapsed < previous_time):
                sub_scene = scenes.get(scene_name)
                end = status.end_point
                if end is None and sub_scene is not None:
                    end = sub_scene.end_point
                if end is None:
                    api.set_vehicle_control(VehicleControl(gear=GearMode.DRIVE, brake=0.45))
                    raise ValueError("本场景没有公开停止线坐标，请核对关卡和字段权限。")

                start = (pose.pos_x, pose.pos_y)
                if sub_scene is not None and sub_scene.start_point is not None:
                    start = (sub_scene.start_point.x, sub_scene.start_point.y)
                time_limit = settings.time_limit_s
                if 0.0 < status.time_limit < time_limit:
                    time_limit = status.time_limit
                controller = StopController(
                    start, (end.x, end.y), replace(settings, time_limit_s=time_limit)
                )
                previous_time = None
                next_log = elapsed
                interval_peak_accel = 0.0
                last_frame_time = None
                last_frame_speed = 0.0
                logger.info("起终点距离 %.2f m，停车目标余量 %.2f m，时限 %.1f s",
                            controller.length, settings.stop_margin_m, time_limit)

            # SDK 示例把原始 ori_z 转成逆时针数学航向角；速度单位为 m/s。
            state = VehicleState(
                pose.pos_x, pose.pos_y, -math.radians(pose.ori_z), vehicle.speed
            )
            step = 0.05 if previous_time is None or elapsed <= previous_time \
                else elapsed - previous_time
            try:
                command = controller.update(state, elapsed, step)
            except ValueError:
                api.set_vehicle_control(VehicleControl(gear=GearMode.DRIVE, brake=0.45))
                raise

            # 停稳后切 PARKING 挡锁住车身，抑制近零速蠕行造成的加速度抖动。
            gear = GearMode.PARKING if command.parking_gear else GearMode.DRIVE
            api.set_vehicle_control(VehicleControl(
                gear=gear,
                throttle=command.throttle,
                brake=command.brake,
                steering=command.steering,
            ))

            # 逐帧加速度取采样区间最大值，避免状态日志抽样漏掉尖峰。
            if last_frame_time is not None and elapsed > last_frame_time:
                frame_accel = (abs(vehicle.speed) - last_frame_speed) / (elapsed - last_frame_time)
                interval_peak_accel = max(interval_peak_accel, abs(frame_accel))
            last_frame_time, last_frame_speed = elapsed, abs(vehicle.speed)

            if elapsed >= next_log:
                error = "—" if command.stop_error_m is None else f"{command.stop_error_m:.3f} m"
                logger.info(
                    "t=%6.2f s | %-4s | %-7s | %5.1f km/h | 距停止线 %6.3f m | 停车误差 %s | "
                    "保持 %4.2f s | 油门 %.3f | 刹车 %.3f | 转向 %+.3f | 目标 %5.1f km/h | "
                    "区间|a|峰值 %.2f m/s² | 平台回显 油门 %.3f 刹车 %.3f",
                    elapsed, command.phase, gear.name, abs(vehicle.speed) * 3.6,
                    command.remaining_m, error, command.hold_elapsed_s,
                    command.throttle, command.brake, command.steering,
                    command.target_speed_mps * 3.6, interval_peak_accel,
                    vehicle.throttle, vehicle.brake,
                )
                next_log = elapsed + max(log_interval_s, 0.1)
                interval_peak_accel = 0.0

            previous_time = elapsed

    logger.info("控制循环已结束，停车位置、压线与加减速得分以平台记录为准。")
