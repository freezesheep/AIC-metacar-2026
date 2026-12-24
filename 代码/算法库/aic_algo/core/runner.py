"""平台接入：一个 SceneAPI 主循环内按子场景切换各任务算法。

既能跑连续场景（平台按 ``sub_scene_name`` 自动切换元素），也能跑单个
场景元素；两种模式共用同一套调度器和适配器。
"""

from __future__ import annotations

import logging
import math
from contextlib import closing
from datetime import datetime
from pathlib import Path
from time import perf_counter

from .dispatcher import ContinuousDispatcher
from .longitudinal import limit_stop_brake, longitudinal_acceleration
from .model import Command, VehicleState
from .registry import get_spec

log = logging.getLogger(__name__)

LOG_DIR = Path(__file__).resolve().parent.parent.parent / "logs"


class _Car:
    def __init__(self, length: float, width: float) -> None:
        self.length = length
        self.width = width


def _reverse_gear(gear) -> bool:
    """判断平台挡位回显是否为倒挡（不同版本可能给名称或数值）。"""
    name = str(getattr(gear, "name", gear)).upper()
    value = str(getattr(gear, "value", "")).upper()
    text = f"{name} {value}"
    # MetaCar GearMode.REVERSE 的数值是 2。
    return ("REVERSE" in text or name in ("R", "REV", "2")
            or value in ("R", "REVERSE", "2"))


def _state(message) -> VehicleState:
    pose = message.pose_gnss
    ego = message.main_vehicle
    # 历史换挡实测中主车原始速度与 GNSS 车体系 vel_x 一致。零也是有效测量，
    # 只有缺少主车字段时才回退，不能用挡位或地图航向改写纵速方向。
    longitudinal = getattr(ego, "speed", None)
    if longitudinal is None:
        longitudinal = pose.vel_x
    values = (pose.pos_x, pose.pos_y, pose.pos_z, pose.ori_z,
              pose.vel_x, pose.vel_y, pose.vel_z, longitudinal)
    if not all(map(math.isfinite, values)):
        raise ValueError("主车定位、航向或速度无效")
    yaw = -math.radians(pose.ori_z)
    velocity = pose.vel_x * math.cos(yaw) + pose.vel_y * math.sin(yaw)
    # 平台 GNSS 位姿速度可能只更新方向或带有较大噪声，幅值以主车速度为准；
    # 只有主车速度回显为 0 时才用位姿速度兜底。此前直接把位姿速度的投影
    # 当作车速，倒车时控制器可能收到接近 0 的“车速”，在仍以 6 km/h 倒车
    # 时判定已停稳并挂 D 挡，产生 12~20 m/s² 的加速度尖峰。
    speed = abs(float(longitudinal))
    if speed < 1e-6:
        speed = math.hypot(pose.vel_x, pose.vel_y, pose.vel_z)
    if abs(velocity) > 1e-4:
        signed = math.copysign(speed, velocity)
    else:
        signed = -speed if _reverse_gear(ego.gear) else speed
    return VehicleState(pose.pos_x, pose.pos_y, yaw, speed, signed,
                        pose.pos_z, float(ego.length), float(ego.width),
                        longitudinal_speed_mps=float(longitudinal))


def _gear(command: Command, gear_mode):
    mode = str(command.gear).upper()
    return {
        "D": gear_mode.DRIVE,
        "R": gear_mode.REVERSE,
        "N": gear_mode.NEUTRAL,
        "P": gear_mode.PARKING,
    }.get(mode, gear_mode.DRIVE)


def run_metacar(settings=None, log_interval_s: float = 0.5,
                cruise_speed_kmh: float | None = None,
                task_name: str | None = None, *,
                curve_lateral_accel_mps2: float | None = None, hill_start=None) -> int:
    """连接平台；``cruise_speed_kmh`` 为 None 时沿用各任务默认巡航速度。

    ``task_name`` 仅用于单元素运行时的提示与校验；实际算法仍按平台返回的
    ``scene_status.sub_scene_name`` 从注册表选择。连续场景无需传入。
    """
    try:
        from metacar import GearMode, SceneAPI, VehicleControl
    except ImportError as exc:
        raise RuntimeError("MetaCar SDK 导入失败，请先安装 requirements.txt。") from exc
    if task_name is not None and get_spec(task_name) is None:
        raise ValueError(f"未注册的任务：{task_name}")

    if not math.isfinite(log_interval_s) or log_interval_s < 0.0:
        raise ValueError("LOG_INTERVAL_S 应为非负有限秒数")

    if hill_start is None:
        from ..tasks.slope_parking.longitudinal import HillStartSettings
        hill_start = HillStartSettings()
    # 开场预规划与首帧按实测车型重建使用同一份参数。
    dispatch_options = dict(cruise_speed_kmh=cruise_speed_kmh,
                            curve_lateral_accel_mps2=curve_lateral_accel_mps2,
                            hill_start=hill_start)
    LOG_DIR.mkdir(exist_ok=True)
    log_path = LOG_DIR / f"algorithm_{datetime.now():%Y%m%d_%H%M%S_%f}.log"
    with closing(logging.FileHandler(log_path, mode="x", encoding="utf-8")) as handler:
        handler.setFormatter(logging.Formatter("%(message)s"))
        # 调度器和各任务适配器的日志也写进同一个文件，便于核对元素切换、
        # 路径来源、平台时限和泊车规划。
        root = logging.getLogger()
        # 库内日志统一挂在 aic_algo 下；设为 INFO 后即使调用方没有
        # basicConfig，元素切换/路径来源/泊车规划也会写进日志文件。
        logging.getLogger("aic_algo").setLevel(logging.INFO)
        root.addHandler(handler)
        try:
            log.info("状态日志 %s", log_path)
            log.info("坡道起步参数 %s", hill_start)
            log.info("日志中的速率变化为纵向加速度，按主车原始速度（车头为正，缺失时用 GNSS vel_x）"
                     "与元素仿真时间差分，区间和全程 |a| 取其绝对值峰值")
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
            # SDK 首次迭代 main_loop 时发送就绪信号。长弯建路放在此之前，
            # 避免平台已经开始计时，首帧控制却在等待几百米的车身净距检查。
            scenes = getattr(static_data, "sub_scenes", ()) or ()
            prepared = None
            if (len(scenes) > 1 and any(
                    getattr(get_spec(getattr(item, "name", "")), "package", None)
                    in ("continuous_turn", "ramp_drive", "roundabout", "ring_turn", "hill_parking")
                    for item in scenes)
                    and route and getattr(static_data, "roads", None)):
                started = perf_counter()
                try:
                    # 静态包没有主车尺寸，先按平台常用车型规划，首帧必须核对。
                    prepared = ContinuousDispatcher(static_data, _Car(4.814, 2.18), route, **dispatch_options)
                    prepared.prepare_opening_bend(scenes[0])
                    prepared.prepare_downstream_bends(scenes[0].name)
                    prepared.prepare_hill_departures()
                    log.info("开场预规划完成，耗时 %.3f s，缓存 %d 条参考线",
                             perf_counter() - started, len(prepared.prepared_curves))
                except (ValueError, TypeError, AttributeError, KeyError) as exc:
                    prepared = None
                    log.warning("开场预规划失败，首帧按实际数据建路：%s", exc)
            dispatcher = None
            next_log = 0.0
            interval_peak = 0.0
            peak_total = 0.0
            previous_session = previous_t = previous_vx = None

            with closing(api.main_loop()) as frames:
                for message, _ in frames:
                    status = message.scene_status
                    ego = message.main_vehicle
                    elapsed = status.used_time
                    if not math.isfinite(elapsed) or elapsed < 0.0:
                        previous_t = None
                        brake = limit_stop_brake(1.0, getattr(ego, "speed", None) or 0.0,
                                                 parked=ego.gear == GearMode.PARKING)
                        api.set_vehicle_control(VehicleControl(gear=ego.gear, brake=brake))
                        log.error("场景计时无效，已制动")
                        continue
                    try:
                        state = _state(message)
                        if dispatcher is None:
                            car = _Car(float(ego.length), float(ego.width))
                            if (prepared is not None and status.sub_scene_name == scenes[0].name
                                    and math.isclose(car.length, prepared.car.length, abs_tol=1e-5)
                                    and math.isclose(car.width, prepared.car.width, abs_tol=1e-5)):
                                dispatcher = prepared
                                dispatcher.car = car
                            else:
                                if prepared is not None:
                                    log.info("首元素或车型不匹配，按实测尺寸 %.4f × %.4f m 重新建路",
                                             car.length, car.width)
                                dispatcher = ContinuousDispatcher(static_data, car, route, **dispatch_options)
                            prepared = None
                            if abs(state.speed_mps) < 0.03:
                                dispatcher.prepare_downstream_bends(status.sub_scene_name)
                            log.info(
                                "连续场景静态数据：路线 %d 点，道路 %d 条，场景元素 %d 个",
                                len(route), len(static_data.roads or ()),
                                len(static_data.sub_scenes or ()),
                            )
                        control_started = perf_counter()
                        command = dispatcher.update(state, message, elapsed)
                    except (ValueError, TypeError, AttributeError, KeyError) as exc:
                        previous_t = None
                        brake = limit_stop_brake(1.0, getattr(ego, "speed", None) or 0.0,
                                                 parked=ego.gear == GearMode.PARKING)
                        api.set_vehicle_control(VehicleControl(gear=ego.gear, brake=brake))
                        log.exception("连续场景帧处理失败，已制动：%s", exc)
                        continue

                    # 仅在坡起日志中区分本机计算和 SDK 调用耗时。接口返回不代表踏板已生效。
                    hill = getattr(dispatcher.session, "hill_transition", None)
                    hill_launch = hill is not None and hill.released_at is None
                    if hill_launch:
                        control_ready = perf_counter()
                    api.set_vehicle_control(VehicleControl(
                        gear=_gear(command, GearMode),
                        throttle=max(0.0, min(1.0, command.throttle)),
                        brake=max(0.0, min(1.0, command.brake)),
                        steering=max(-1.0, min(1.0, command.steering)),
                        left_blinker_on=command.left_blinker,
                        right_blinker_on=command.right_blinker,
                    ))
                    if hill_launch:
                        control_sent = perf_counter()

                    vx = state.longitudinal_speed
                    dt = None if previous_t is None else elapsed - previous_t
                    first_frame = dispatcher.session is not previous_session
                    if first_frame or dt is None or dt < 0.0:
                        # used_time 是元素内仿真时间。换元素、重开或坏帧后重建基准，
                        # 同时恢复首帧日志，避免旧元素的 next_log 遮住新元素起步。
                        dt = None
                        next_log = interval_peak = 0.0
                    longitudinal_accel = longitudinal_acceleration(vx, previous_vx, dt)
                    if longitudinal_accel is not None:
                        interval_peak = max(interval_peak, abs(longitudinal_accel))
                        peak_total = max(peak_total, interval_peak)
                    # 重复帧不覆盖上一有效样本。长间断后的首帧只作为新基准。
                    if dt is None or dt > 0.0:
                        previous_session, previous_t, previous_vx = dispatcher.session, elapsed, vx

                    log_frame = log_interval_s <= 0.0 or elapsed >= next_log
                    if log_frame:
                        element = dispatcher.session.element if dispatcher.session else None
                        target_text = ("—" if command.target_speed_mps is None
                                       else f"{command.target_speed_mps * 3.6:4.1f} km/h")
                        gear_echo = getattr(ego.gear, "name", str(ego.gear))
                        rate_text = "—" if longitudinal_accel is None else f"{longitudinal_accel:+.2f}"
                        dt_text = "—" if dt is None else f"{dt:.6f}"
                        note = "" if longitudinal_accel is not None else ("（首帧）" if first_frame else "（中断）")
                        brake_echo = getattr(ego, "brake", None)
                        brake_echo_text = "—" if brake_echo is None else f"{brake_echo:.3f}"
                        throttle_echo = getattr(ego, "throttle", None)
                        throttle_echo_text = "—" if throttle_echo is None else f"{throttle_echo:.4f}"
                        steering_echo = getattr(ego, "steering", None)
                        steering_echo_text = "—" if steering_echo is None else f"{steering_echo:+.3f}"
                        pose = message.pose_gnss
                        wall = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                        controller = getattr(dispatcher.session.adapter, "controller", None)
                        signal = getattr(controller, "signal", None)
                        front = getattr(controller, "previous_front_distance", None)
                        intersection = ""
                        if signal is not None and front is not None:
                            intersection = f" | 灯色 {signal.state} | 车头距停止线 {front:+.2f} m"
                        hill_info = ""
                        if hill_launch:
                            hill_info = (f" | 本次后溜 {hill.drive.episode_rollback_m:.4f} m"
                                         f" | 距最前位置 {hill.drive.rollback_m:.4f} m"
                                         f" | 坡起定位纵速 {hill.drive.position_speed:+.4f} m/s"
                                         f" | 防溜重试 {hill.drive.rollback_retries} 次")
                            if hill.drive.hill_recovering and hill.drive.command is not None:
                                hill_info += f" | 坡起恢复状态 {hill.drive.command.phase}"
                            blocker = getattr(controller, "path_blocker", None)
                            if blocker is not None and hasattr(blocker, "forward_speed_mps"):
                                hill_info += (f" | 坡后前车 {blocker.vehicle.id}"
                                              f" | 净距 {blocker.bumper_gap_m:.2f} m"
                                              f" | 前车纵速 {blocker.forward_speed_mps:.2f} m/s")
                            hill_info += (f" | 坡后控制计算 {(control_ready - control_started) * 1000:.3f} ms"
                                          f" | 指令提交 {(control_sent - control_ready) * 1000:.3f} ms")
                        log.info(
                            "[%s] t=%6.2f s | 元素 %-12s | %-22s | %5.1f km/h | "
                            "剩余 %7.2f m | 横偏 %+5.2f m | 目标 %s | 档位 %s | "
                            "油门 %.4f | 刹车 %.3f | 转向 %+.3f | "
                            "位姿 (%7.2f, %7.2f, %+5.1f°) | 区间|a| %.2f m/s² | "
                            "回显挡位 %s | 回显刹车 %s | 速率变化 %s m/s² | "
                            "GNSS速度 (%+.3f,%+.3f,%+.3f) m/s | 回显转向 %s | 回显油门 %s%s%s | "
                            "纵向速度 %+.4f m/s | 差分间隔 %s s%s%s",
                            wall, elapsed,
                            element.name if element else "—",
                            command.phase or type(dispatcher.session.adapter).__name__,
                            abs(vx) * 3.6, command.remaining_m,
                            command.lateral_m, target_text, command.gear,
                            command.throttle, command.brake, command.steering,
                            state.x, state.y, math.degrees(state.yaw_rad),
                            interval_peak, gear_echo, brake_echo_text, rate_text,
                            pose.vel_x, pose.vel_y, pose.vel_z, steering_echo_text, throttle_echo_text,
                            "" if command.bumper_gap_m is None else f" | 前车净距 {command.bumper_gap_m:.2f} m",
                            intersection, vx, dt_text, note, hill_info,
                        )
                        if log_interval_s > 0.0:
                            next_log = elapsed + log_interval_s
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
