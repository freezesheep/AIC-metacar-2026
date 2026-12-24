"""通过 MetaCar SDK 读取任务 26 的场景状态并发送控制指令。"""

import logging
import math
from contextlib import closing
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from controller import Car, MergeController, Obstacle, Settings
from planning import build_plan, touches_border

logger = logging.getLogger(__name__)
SCENE_NAME = "车辆汇入"
NON_BLOCKING_TYPES = {12, 13, 15, 26, 30}


def _obstacles(message) -> tuple[Obstacle, ...]:
    return tuple(Obstacle(obj.id, obj.pos_x, obj.pos_y, -math.radians(obj.ori_z),
                          obj.vel_x, obj.vel_y, obj.length, obj.width)
                 for obj in message.obstacles
                 if obj.type.value not in NON_BLOCKING_TYPES and obj.id != message.main_vehicle.id
                 and min(obj.length, obj.width) > 0.0)


def run_metacar(settings: Settings, log_interval: float) -> int:
    from metacar import GearMode, SceneAPI, VehicleControl

    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"merge_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    with closing(logging.FileHandler(log_path, mode="x", encoding="utf-8")) as handler:
        handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
        logger.addHandler(handler)
        try:
            logger.info("等待 MetaCar 单项「%s」连接 | 日志 %s", SCENE_NAME, log_path)
            return _run_scene(SceneAPI(), GearMode, VehicleControl, settings, log_interval)
        finally:
            logger.removeHandler(handler)


def _run_scene(api, gears, sdk_control, settings: Settings, log_interval: float) -> int:
    api.connect()
    static = api.get_scene_static_data()
    scenes = {scene.name: scene for scene in static.sub_scenes}
    controller = command = last_time = last_phase = None
    last_log = -math.inf
    last_speed = peak = max_peak = 0.0
    touched = False
    with closing(api.main_loop()) as frames:
        for message, _ in frames:
            status, pose, ego = message.scene_status, message.pose_gnss, message.main_vehicle
            now = status.used_time
            try:
                if status.sub_scene_name != SCENE_NAME:
                    raise ValueError(f"连接到「{status.sub_scene_name}」，请启动「{SCENE_NAME}」。")
                if not math.isfinite(now) or now < 0.0:
                    raise ValueError("仿真计时无效。")
                if controller is None or now < last_time:
                    sub_scene = scenes.get(status.sub_scene_name)
                    start = sub_scene.start_point if sub_scene else None
                    end = status.end_point or (sub_scene.end_point if sub_scene else None)
                    if end is None:
                        raise ValueError("平台未提供终点坐标。")
                    origin = (start.x, start.y) if start else (pose.pos_x, pose.pos_y)
                    plan = build_plan(static.roads, static.route, message.trajectory, origin,
                                      (end.x, end.y), ego.length, ego.width)
                    time_limit = settings.time_limit_s
                    if 0.0 < status.time_limit < time_limit:
                        time_limit = status.time_limit
                    controller = MergeController(plan, replace(settings, time_limit_s=time_limit))
                    last_time, last_phase, last_log = None, None, -math.inf
                    touched = False
                    peak = max_peak = 0.0
                    logger.info(
                        "参考路径 %s | 车道 %s→%s | 长度 %.2f m | 汇入区 %.2f–%.2f m | "
                        "终点 (%.2f, %.2f) | 跟踪线末端 (%.2f, %.2f) | 平台时限 %.1f s",
                        plan.source, plan.start_lane, plan.end_lane, plan.path.length_m,
                        plan.merge_start_m, plan.merge_end_m, end.x, end.y,
                        *plan.path.points[-1], time_limit,
                    )
                if now != last_time:
                    step = 1 / 30 if last_time is None else now - last_time
                    car = Car(pose.pos_x, pose.pos_y, -math.radians(pose.ori_z),
                              abs(ego.speed), ego.length, ego.width, ego.gear == gears.DRIVE)
                    command = controller.update(car, _obstacles(message), now, step)
                    at_border = touches_border(car.x, car.y, car.yaw, car.length, car.width, plan.borders)
                    first_contact = at_border and not touched
                    touched |= at_border
                    if last_time is not None:
                        peak = max(peak, abs(car.speed - last_speed) / step)
                        max_peak = max(max_peak, peak)
                    last_time, last_speed = now, car.speed
                    phase = (command.phase, command.blocker, command.blinker)
                    if first_contact or phase != last_phase or now - last_log >= log_interval:
                        logger.info(
                            "t=%6.2f s | %s | 位置 (%.2f, %.2f) | 航向 %.1f° | 剩余 %.2f m | "
                            "横偏 %+.2f m | 车速/目标 %.2f/%.2f km/h | 油门/刹车 %.4f/%.4f | "
                            "转向 %+.3f | 区间 |a| 峰值 %.2f m/s² | 阻挡 %s | 车身触线 %s",
                            now, command.phase, car.x, car.y, math.degrees(car.yaw),
                            plan.path.length_m - command.station_m, command.lateral_m,
                            car.speed * 3.6, command.target_mps * 3.6,
                            command.throttle, command.brake, command.steering, peak,
                            command.blocker, at_border,
                        )
                        last_phase, last_log, peak = phase, now, 0.0
                api.set_vehicle_control(sdk_control(
                    gear=gears.DRIVE, throttle=command.throttle, brake=command.brake,
                    steering=command.steering, left_blinker_on=command.blinker == "left",
                    right_blinker_on=command.blinker == "right",
                ))
            except ValueError:
                api.set_vehicle_control(sdk_control(gear=ego.gear, brake=settings.finish_brake))
                raise
    if controller is None:
        logger.error("平台连接结束时尚未接收到车辆状态。")
        return 1
    logger.info("控制循环结束 | 已过本地终点判定 %s | 最后一帧距终点 %.2f m | "
                "公开地图触线 %s | SDK 车速差分峰值 %.2f m/s²",
                controller.finished, controller.path.length_m - controller.station, touched, max_peak)
    # 平台可在车头进入终点区时先结束。服务端评分由训练窗口给出。
    return 0 if controller.finished or command.phase == "通过终点" else 1
