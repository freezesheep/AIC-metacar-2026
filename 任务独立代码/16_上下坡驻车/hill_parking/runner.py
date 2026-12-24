"""MetaCar 单项场景接入。SDK 逐帧交互，每个有效帧回复一条指令。"""

import logging
import math
from contextlib import closing
from datetime import datetime
from pathlib import Path

from metacar import GearMode, SceneAPI, VehicleControl

from .controller import HillParking

log = logging.getLogger(__name__)


def drive_scene(api, cruise_kmh):
    scenes = {s.name: s for s in api.get_scene_static_data().sub_scenes}
    controller = None
    scene_name = None
    last_phase = None
    next_log = 0
    previous_sdk_speed = None
    min_accel = None
    below_limit = False
    with closing(api.main_loop()) as frames:
        for message, _ in frames:
            status, pose = message.scene_status, message.pose_gnss
            name, t = status.sub_scene_name, status.used_time
            if scene_name is not None and scene_name != name:
                break
            scene_name = name
            try:
                if controller is None or t < controller.previous_time:
                    scene = scenes.get(name)
                    end = status.end_point or (scene and scene.end_point)
                    if end is None:
                        raise ValueError("当前子场景缺少停车目标坐标")
                    start = (pose.pos_x, pose.pos_y, pose.pos_z)
                    if scene and scene.start_point:
                        start = tuple(scene.start_point)
                    controller = HillParking(start, tuple(end), cruise_kmh)
                    last_phase, next_log = None, t
                    previous_sdk_speed, min_accel, below_limit = None, None, False
                    log.info("%s | 起点 %s | 停车目标 %s | 平均坡角 %.2f° | 巡航 %.1f km/h",
                             name, start, tuple(end), math.degrees(controller.grade), cruise_kmh)
                yaw = -math.radians(pose.ori_z)
                velocity = (pose.vel_x, pose.vel_y, pose.vel_z)
                if not all(map(math.isfinite, (*velocity, message.main_vehicle.speed))):
                    raise ValueError("仿真端速度无效")
                speed = max(abs(message.main_vehicle.speed), math.hypot(*velocity))
                forward = pose.vel_x * controller.ux + pose.vel_y * controller.uy
                signed_speed = math.copysign(speed, forward) if forward else message.main_vehicle.speed
                prior_t, prior_cmd = controller.previous_time, controller.command
                cmd = controller.update(t, pose.pos_x, pose.pos_y, yaw, signed_speed, speed,
                                        z=pose.pos_z)
            except ValueError:
                api.set_vehicle_control(VehicleControl(brake=1.0))
                log.exception("当前帧无效，已制动")
                raise
            api.set_vehicle_control(VehicleControl(
                gear=GearMode.PARKING if cmd.park else GearMode.DRIVE,
                throttle=cmd.throttle, brake=cmd.brake, steering=cmd.steering,
            ))
            # 用 SDK 主车速逐帧差分，保留半秒日志之间的制动尖峰。处理重复帧和重开。
            sdk_speed = abs(message.main_vehicle.speed)
            if previous_sdk_speed is not None and t > prior_t:
                a = (sdk_speed - previous_sdk_speed) / (t - prior_t)
                min_accel = a if min_accel is None else min(min_accel, a)
                if a < -5.0 and not below_limit:
                    log.warning("%.3f s | 车速差分 %.2f m/s² | 上一帧 %s 刹车 %.3f 挡位 %s",
                                t, a, prior_cmd.phase, prior_cmd.brake, "P" if prior_cmd.park else "D")
                below_limit = a < -5.0
            if prior_t != t:
                previous_sdk_speed = sdk_speed
            if cmd.phase != last_phase or t >= next_log:
                log.info("%.2f s | %s | 车速 %.3f m/s | 位置误差 %.3f m | 连续静止 %.2f s"
                         " | 油门 %.3f | 刹车 %.3f | 转向 %+.3f | 挡位 %s | 区间最低加速度 %s m/s²",
                         t, cmd.phase, speed, controller.error_m, cmd.held_s,
                         cmd.throttle, cmd.brake, cmd.steering, "P" if cmd.park else "D",
                         "—" if min_accel is None else f"{min_accel:.2f}")
                min_accel = None
                last_phase, next_log = cmd.phase, t + 0.5
    if controller and controller.finished:
        log.info("已观测到连续驻车 5 秒，得分以平台记录为准")
        return 0
    log.warning("场景结束或连接中断，未观测到完整的 5 秒驻车")
    return 1


def run_metacar(cruise_kmh):
    folder = Path(__file__).resolve().parent.parent / "logs"
    folder.mkdir(exist_ok=True)
    path = folder / f"hill_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    with closing(logging.FileHandler(path, mode="x", encoding="utf-8")) as handler:
        log.addHandler(handler)
        try:
            log.info("等待本机「上下坡驻车」算法控制场景，日志 %s", path)
            api = SceneAPI()
            api.connect()
            return drive_scene(api, cruise_kmh)
        finally:
            log.removeHandler(handler)
