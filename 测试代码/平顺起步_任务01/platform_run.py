"""连接 MetaCar，并逐帧记录任务 1 的操作与车辆响应。"""

from contextlib import closing
import csv
from datetime import datetime
import logging
import math
from pathlib import Path

from launch import LaunchSettings, SmoothLaunch
from task01 import RunMetrics, StraightDrive

logger = logging.getLogger(__name__)


def run_platform(cruise_mps: float, settings: LaunchSettings) -> int:
    from metacar import GearMode, SceneAPI, VehicleControl

    logger.info("等待本机训练端连接，请启动单项「车辆直行」的算法控制场景。")
    api = SceneAPI()
    api.connect()
    static_data = api.get_scene_static_data()

    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"launch_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
    logger.info("逐帧日志 %s", log_path)
    logger.info("巡航 %.1f km/h | 规划加速度 %.2f m/s² | 加加速度 %.2f m/s³ | "
                "探测起点 %.5f / 等待 %.2f s | 探测步长 %.5f | 探测上限 %.5f | "
                "低速油门斜坡 %.5f/s 至 %.5f",
                cruise_mps * 3.6, settings.acceleration_mps2, settings.jerk_mps3,
                settings.probe_start, settings.probe_first_dwell_s, settings.probe_step,
                settings.probe_limit, settings.rolling_rise_per_s, settings.rolling_throttle)

    previous_s = None
    previous_along = None
    run = 0
    next_status_s = 0.0
    metrics = RunMetrics()
    command = None
    with log_path.open("x", newline="", encoding="utf-8-sig") as stream:
        rows = csv.writer(stream)
        rows.writerow([
            "run", "time_s", "dt_s", "phase", "gear_echo", "speed_mps", "pos_speed_mps",
            "target_speed_mps", "frame_accel_mps2", "filtered_accel_mps2", "target_accel_mps2",
            "filtered_jerk_mps3", "throttle_cmd", "throttle_echo", "brake_cmd", "brake_echo",
            "steering_cmd", "cross_m", "along_m", "remaining_m", "motion_confirmed",
        ])
        try:
            with closing(api.main_loop()) as frames:
                for message, _ in frames:
                    status, pose, ego = message.scene_status, message.pose_gnss, message.main_vehicle
                    if "车辆直行" not in status.sub_scene_name:
                        raise ValueError(f"当前场景为「{status.sub_scene_name}」，请选择单项「车辆直行」。")
                    elapsed = status.used_time
                    try:
                        if not math.isfinite(elapsed) or elapsed < 0.0:
                            raise ValueError("训练端返回了无效的场景计时。")
                        if previous_s is None or elapsed < previous_s:
                            if run:
                                logger.info("第 %d 轮 | %s", run, metrics.summary())
                            run += 1
                            metrics = RunMetrics()
                            sub_scene = next((scene for scene in static_data.sub_scenes
                                              if scene.name == status.sub_scene_name), None)
                            end = status.end_point
                            start = (pose.pos_x, pose.pos_y)
                            if sub_scene is not None:
                                end = end if end is not None else sub_scene.end_point
                                if sub_scene.start_point is not None:
                                    start = (sub_scene.start_point.x, sub_scene.start_point.y)
                            if end is None:
                                raise ValueError("训练端没有提供任务 1 的终点坐标。")
                            drive = StraightDrive(start, (end.x, end.y), cruise_mps, settings)
                            time_limit_s = (min(100.0, status.time_limit)
                                            if 0.0 < status.time_limit else 100.0)
                            previous_s = previous_along = None
                            next_status_s = elapsed
                            logger.info("第 %d 轮 | 直道 %.1f m | 时限 %.1f s",
                                        run, drive.length_m, time_limit_s)

                        dt = 0.0 if previous_s is None else elapsed - previous_s
                        if elapsed >= time_limit_s:
                            raise ValueError(f"已到场景时限 {time_limit_s:g} s。")
                        if previous_s is not None and dt == 0.0:
                            api.set_vehicle_control(command)
                            continue
                        control_dt = dt
                        if dt > SmoothLaunch.MAX_STEP_S:
                            logger.warning("仿真帧间隔 %.3f s，本帧跳过加速度估算和踏板斜率更新。", dt)
                            control_dt = 0.0

                        speed = abs(ego.speed)
                        control = drive.update(
                            pose.pos_x, pose.pos_y, -math.radians(pose.ori_z), speed, control_dt,
                            in_drive=ego.gear == GearMode.DRIVE,
                            brake_released=0.0 <= ego.brake <= 0.01,
                        )
                    except ValueError:
                        api.set_vehicle_control(VehicleControl(gear=GearMode.DRIVE, brake=0.09))
                        raise

                    pedals = control.pedals
                    command = VehicleControl(gear=GearMode.DRIVE, throttle=pedals.throttle,
                                             brake=pedals.brake, steering=control.steering)
                    api.set_vehicle_control(command)
                    pos_speed = (control.along_m - previous_along) / dt if dt > 0.0 else None
                    previous_s, previous_along = elapsed, control.along_m
                    metrics.update(elapsed, speed, control)
                    rows.writerow([
                        run, elapsed, dt, pedals.phase, ego.gear.name, speed, pos_speed,
                        control.target_speed_mps, pedals.frame_accel, pedals.filtered_accel,
                        pedals.target_accel, pedals.filtered_jerk, pedals.throttle, ego.throttle,
                        pedals.brake, ego.brake, control.steering, control.cross_m, control.along_m,
                        control.remaining_m, int(pedals.motion_confirmed),
                    ])
                    if elapsed >= next_status_s:
                        logger.info("%5.2f s | %s | %5.2f km/h | 油门 %.5f / 回显 %.5f | "
                                    "刹车 %.4f | 滤波加速度 %+.2f m/s² | 剩余 %.2f m",
                                    elapsed, pedals.phase, speed * 3.6, pedals.throttle,
                                    ego.throttle, pedals.brake, pedals.filtered_accel,
                                    control.remaining_m)
                        stream.flush()
                        next_status_s = elapsed + 0.30
        finally:
            if run:
                logger.info("第 %d 轮 | %s", run, metrics.summary())
    if command is None:
        raise RuntimeError("没有收到可用的车辆控制帧。")
    logger.info("控制循环已结束，过线及得分请查看训练端。")
    return 0
