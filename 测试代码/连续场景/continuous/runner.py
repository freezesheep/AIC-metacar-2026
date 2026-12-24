"""连续场景平台接入：一个主循环内按子场景切换各任务算法。"""

from __future__ import annotations

import logging
import math
from contextlib import closing
from datetime import datetime
from pathlib import Path

from .dispatcher import ContinuousDispatcher
from .model import Command, VehicleState
from .tasks import TaskLibrary

log = logging.getLogger(__name__)

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"


class _Car:
    def __init__(self, length: float, width: float) -> None:
        self.length = length
        self.width = width


def _state(message) -> VehicleState:
    pose = message.pose_gnss
    ego = message.main_vehicle
    values = (pose.pos_x, pose.pos_y, pose.pos_z, pose.ori_z,
              pose.vel_x, pose.vel_y, pose.vel_z, ego.speed)
    if not all(map(math.isfinite, values)):
        raise ValueError("主车定位、航向或速度无效")
    yaw = -math.radians(pose.ori_z)
    velocity = pose.vel_x * math.cos(yaw) + pose.vel_y * math.sin(yaw)
    speed = max(math.hypot(pose.vel_x, pose.vel_y, pose.vel_z), abs(ego.speed))
    signed = velocity if abs(velocity) > 1e-4 else (
        -speed if str(getattr(ego.gear, "name", "")).upper() == "REVERSE" else speed
    )
    return VehicleState(pose.pos_x, pose.pos_y, yaw, speed, signed,
                        pose.pos_z, float(ego.length), float(ego.width))


def _gear(command: Command, gear_mode):
    mode = str(command.gear).upper()
    return {
        "D": gear_mode.DRIVE,
        "R": gear_mode.REVERSE,
        "N": gear_mode.NEUTRAL,
        "P": gear_mode.PARKING,
    }.get(mode, gear_mode.DRIVE)


def run_metacar(settings=None, log_interval_s: float = 0.5,
                cruise_speed_kmh: float | None = None) -> int:
    """连接平台；``cruise_speed_kmh`` 为 None 时沿用各任务默认巡航速度。"""
    try:
        from metacar import GearMode, SceneAPI, VehicleControl
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先安装 requirements.txt。") from exc

    if not math.isfinite(log_interval_s) or log_interval_s < 0.0:
        raise ValueError("LOG_INTERVAL_S 应为非负有限秒数")

    LOG_DIR.mkdir(exist_ok=True)
    log_path = LOG_DIR / f"continuous_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    with closing(logging.FileHandler(log_path, mode="x", encoding="utf-8")) as handler:
        handler.setFormatter(logging.Formatter("%(message)s"))
        # 调度器和各任务适配器的日志也写进同一个文件，便于核对元素切换、
        # 路径来源、平台时限和泊车规划。
        root = logging.getLogger()
        logging.getLogger("continuous").setLevel(logging.INFO)
        root.addHandler(handler)
        try:
            log.info("状态日志 %s", log_path)
            log.info("等待本机连续场景连接……")
            api = SceneAPI()
            api.connect()
            static_data = api.get_scene_static_data()
            route = tuple((p.x, p.y) for p in static_data.route or ())
            for scene in getattr(static_data, "sub_scenes", ()) or ():
                start = getattr(scene, "start_point", None)
                end = getattr(scene, "end_point", None)
                log.info(
                    "平台元素 %s | 起点 %s | 终点 %s",
                    getattr(scene, "name", "?"),
                    "未知" if start is None else f"({start.x:.2f}, {start.y:.2f})",
                    "未知" if end is None else f"({end.x:.2f}, {end.y:.2f})",
                )
            dispatcher = None
            next_log = 0.0
            interval_peak = 0.0
            peak_total = 0.0
            previous_t = previous_speed = None

            with closing(api.main_loop()) as frames:
                for message, _ in frames:
                    status = message.scene_status
                    ego = message.main_vehicle
                    elapsed = status.used_time
                    if not math.isfinite(elapsed) or elapsed < 0.0:
                        api.set_vehicle_control(VehicleControl(gear=ego.gear, brake=1.0))
                        log.error("场景计时无效，已制动")
                        continue
                    try:
                        state = _state(message)
                        if dispatcher is None:
                            car = _Car(float(ego.length), float(ego.width))
                            dispatcher = ContinuousDispatcher(
                                static_data, car, route, TaskLibrary(),
                                cruise_speed_kmh=cruise_speed_kmh,
                            )
                            log.info(
                                "连续场景静态数据：路线 %d 点，道路 %d 条，场景元素 %d 个",
                                len(route), len(static_data.roads or ()),
                                len(static_data.sub_scenes or ()),
                            )
                        command = dispatcher.update(state, message, elapsed)
                    except (ValueError, TypeError, AttributeError, KeyError) as exc:
                        api.set_vehicle_control(VehicleControl(gear=ego.gear, brake=1.0))
                        log.exception("连续场景帧处理失败，已制动：%s", exc)
                        continue

                    api.set_vehicle_control(VehicleControl(
                        gear=_gear(command, GearMode),
                        throttle=max(0.0, min(1.0, command.throttle)),
                        brake=max(0.0, min(1.0, command.brake)),
                        steering=max(-1.0, min(1.0, command.steering)),
                        left_blinker_on=command.left_blinker,
                        right_blinker_on=command.right_blinker,
                    ))

                    if previous_t is not None and elapsed > previous_t:
                        interval_peak = max(
                            interval_peak,
                            abs((abs(ego.speed) - previous_speed) / (elapsed - previous_t)),
                        )
                        peak_total = max(peak_total, interval_peak)
                    previous_t, previous_speed = elapsed, abs(ego.speed)

                    if elapsed >= next_log:
                        element = dispatcher.session.element if dispatcher.session else None
                        target_text = ("—" if command.target_speed_mps is None
                                       else f"{command.target_speed_mps * 3.6:4.1f} km/h")
                        log.info(
                            "t=%6.2f s | 元素 %-12s | %-22s | %5.1f km/h | "
                            "剩余 %7.2f m | 横偏 %+5.2f m | 目标 %s | 档位 %s | "
                            "油门 %.3f | 刹车 %.3f | 转向 %+.3f | "
                            "位姿 (%7.2f, %7.2f, %+5.1f°) | 区间|a| %.2f m/s²",
                            elapsed,
                            element.name if element else "—",
                            command.phase or type(dispatcher.session.adapter).__name__,
                            abs(ego.speed) * 3.6, command.remaining_m,
                            command.lateral_m, target_text, command.gear,
                            command.throttle, command.brake, command.steering,
                            state.x, state.y, math.degrees(state.yaw_rad),
                            interval_peak,
                        )
                        next_log = elapsed + max(log_interval_s, 0.1)
                        interval_peak = 0.0

            if dispatcher is not None:
                log.info(
                    "连续场景结束 | 共进入 %d 个元素 %s | 重启 %d 次 | "
                    "全程 |a| 峰值 %.2f m/s²",
                    len(dispatcher.elements_started),
                    " → ".join(dispatcher.elements_started),
                    dispatcher.restarts, peak_total,
                )
            return 0
        finally:
            root.removeHandler(handler)
