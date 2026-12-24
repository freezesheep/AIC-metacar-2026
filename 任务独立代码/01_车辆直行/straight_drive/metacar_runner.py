"""使用公开的 MetaCar SDK 逐帧读取状态并下发控制。"""

import logging
import math
from contextlib import closing
from dataclasses import replace

from .controller import DriveSettings, StraightController, VehicleState

logger = logging.getLogger(__name__)


def run_metacar(settings: DriveSettings, log_interval_s: float) -> None:
    try:
        from metacar import GearMode, SceneAPI, VehicleControl
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先按 README 安装依赖。") from exc

    logger.info("等待本机仿真端连接，请启动单项「车辆直行」的算法控制场景。")
    api = SceneAPI()
    api.connect()
    static_data = api.get_scene_static_data()
    name = None
    controller = None
    previous_time = None
    next_log = 0.0

    with closing(api.main_loop()) as frames:
        for message, _ in frames:
            status = message.scene_status
            pose = message.pose_gnss
            vehicle = message.main_vehicle
            elapsed = status.used_time
            if not math.isfinite(elapsed) or elapsed < 0:
                api.set_vehicle_control(VehicleControl(gear=GearMode.DRIVE, brake=0.45))
                raise ValueError("仿真端返回了无效的场景计时。")

            if name is not None and status.sub_scene_name != name:
                logger.info("已切换到其他子场景，结束单项直行程序。")
                break
            if controller is None or (previous_time is not None and elapsed < previous_time):
                name = status.sub_scene_name
                sub_scene = next((scene for scene in static_data.sub_scenes if scene.name == name), None)
                end = status.end_point
                if sub_scene is not None and end is None:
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
                try:
                    controller = StraightController(
                        start, (end.x, end.y), replace(settings, time_limit_s=time_limit)
                    )
                except ValueError:
                    api.set_vehicle_control(VehicleControl(gear=GearMode.DRIVE, brake=0.45))
                    raise
                previous_time = None
                next_log = elapsed
                logger.info("场景 %s，距离 %.1f m，时限 %.1f s", name, controller.length, time_limit)

            # SDK 示例把原始 ori_z 转成逆时针数学航向角。
            state = VehicleState(pose.pos_x, pose.pos_y, -math.radians(pose.ori_z), vehicle.speed)
            step = 0.05 if previous_time is None else elapsed - previous_time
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
            previous_time = elapsed

            if elapsed >= next_log:
                logger.info(
                    "t=%5.1f s | %4.1f km/h | 剩余 %6.2f m | 横偏 %+5.2f m | %s",
                    elapsed, state.speed_mps * 3.6,
                    command.remaining_m, command.cross_track_m, command.mode,
                )
                next_log = elapsed + log_interval_s

    logger.info("控制循环已结束，完成状态及压线扣分以平台结果为准。")
