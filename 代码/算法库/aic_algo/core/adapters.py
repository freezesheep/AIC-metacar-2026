"""把各任务算法适配成统一的「帧 → 控制」接口。

一个连续场景或单项场景只需要一个 ``SceneAPI.main_loop``：调度器按
``scene_status.sub_scene_name`` 选择适配器，适配器负责：

1. 从全局路线/推荐轨迹为路径任务裁剪参考线；
2. 为泊车任务选择接近车道、车位和倒车规划；
3. 为斜坡泊车、绿灯禁行、车辆汇入准备各自的场景输入；
4. 把各控制器不同的返回值归一化为 :class:`Command`。

所有任务代码都位于 ``aic_algo.tasks``，不再依赖外部目录或 ``sys.path``。
"""

from __future__ import annotations

import inspect
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

from . import geometry
from .curve_planning import CurvePlan, SteeringResponse, smooth_reference
from .lane_reference import (
    parking_transition, prepare_road_reference, smooth_ramp_entries, smooth_roundabout_corners,
    straight_to_bend,
)
from .longitudinal import ROAD_ROLLING_ACCEL_MPS2, ParkHold, PedalTracker
from .model import AdapterContext, Command, ElementAdapter, VehicleState
from .registry import TaskSpec, get_spec, load_module
from .speed_cap import SpeedCapBreaker, SpeedCapSettings

log = logging.getLogger(__name__)


#: 这些任务的终点是连续场景的蓝色检查点，通过即可，不需要减速停车。
#: 02/04/16/21–24 的终点本身是停车点，不能套用该策略。
_CHECKPOINT_ONLY = frozenset({
    "车辆直行", "车辆跟随",
    "直角转弯", "U型弯", "连续转弯", "环形转弯",
    "限速行驶", "匝道行驶", "车辆变道", "辅路驶入驶出", "环岛驶入驶出",
    "左侧车道超车", "复杂路况超车",
    "丁字路口通行", "十字路口通行", "无保护左转", "有行人右转",
    "绿灯禁行", "车辆汇入", "车辆切出",
})


def _cruise_speed_mps(settings, cruise_speed_kmh: float | None) -> float | None:
    """取任务当前的有效巡航速度（m/s），用于设置检查点通过速度。"""
    if cruise_speed_kmh is not None:
        return float(cruise_speed_kmh) / 3.6
    for name in ("cruise_speed_kmh", "target_speed_kmh", "cruise_kmh"):
        value = getattr(settings, name, None)
        if isinstance(value, (int, float)) and value > 0.0:
            return float(value) / 3.6
    return None


def _apply_curve_lateral_accel(settings, spec: TaskSpec | None, limit_mps2: float | None):
    """把统一道路横向限值应用到采用曲率规划的任务。"""
    if limit_mps2 is None or settings is None or spec is None:
        return settings
    limit = math.inf if limit_mps2 == 0.0 else limit_mps2
    fields = getattr(settings, "__dataclass_fields__", {})
    for name in ("curve_lateral_accel_mps2", "lateral_accel_mps2"):
        if name in fields:
            return replace(settings, **{name: limit})
    return settings


def _apply_endpoint_policy(settings, spec, cruise_speed_kmh: float | None):
    """连续场景检查点：把终点保底速度提高到巡航速度，去掉末端减速。

    单项场景的 ``finish_speed_mps`` 是为了平稳停在终点线前；连续场景的
    元素终点是蓝色检查点，车辆只需通过并由平台切换下一元素。事件性制动
    （红灯、让行、前车、行人、弯道限速）不受影响。
    """
    if settings is None or spec is None:
        return settings
    if spec.names[0] not in _CHECKPOINT_ONLY:
        return settings
    if "finish_speed_mps" not in getattr(settings, "__dataclass_fields__", {}):
        return settings
    cruise = _cruise_speed_mps(settings, cruise_speed_kmh)
    if cruise is None:
        return settings
    # 比巡航低 0.05 m/s，满足各任务“finish_speed < cruise”的校验，
    # 同时避免目标速度在终点前出现可见下降。
    target = max(0.0, cruise - 0.05)
    try:
        return replace(settings, finish_speed_mps=target)
    except (TypeError, ValueError) as exc:
        log.warning("任务 %s 不接受检查点通过速度 %.2f m/s：%s",
                    spec.names[0], target, exc)
        return settings


def _apply_speed(settings, cruise_speed_kmh: float | None,
                 spec: TaskSpec | None = None):
    """把连续场景的统一巡航目标写入任务 Settings。

    连续场景的元素比单项场景长得多，单项默认的 12~20 km/h 往往无法在元素
    时限内跑完，因此允许把巡航字段上调或下调；同时按任务自己的规划减速度
    扩大 ``finish_zone_m``，保证终点降速包络连续。路口/泊车/倒车/初始速度
    等安全字段只做上限，不抬高。

    连续场景按巡航速度扩大 ``finish_zone_m``，保证终点降速包络连续。
    超车任务会把降速区同时当作「必须开始回移」的距离，控制器内部再按
    路径长度封顶，避免 80 m 元素一开始变道就触发回移。
    """
    if settings is None or cruise_speed_kmh is None:
        return settings
    try:
        speed = float(cruise_speed_kmh)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"场景巡航速度无效：{cruise_speed_kmh!r}") from exc
    if not (math.isfinite(speed) and speed >= 6.0):
        raise ValueError("场景巡航速度应为至少 6 km/h 的有限数值")
    fields = getattr(settings, "__dataclass_fields__", {})
    changes = {}
    for name in fields:
        if name in ("cruise_speed_kmh", "target_speed_kmh", "cruise_kmh"):
            changes[name] = speed
        elif name.endswith("_speed_kmh") or name == "intersection_kmh":
            current = getattr(settings, name, None)
            if isinstance(current, (int, float)) and current > speed:
                changes[name] = speed
    if "finish_zone_m" in fields:
        decel = getattr(settings, "finish_decel_mps2", None)
        margin = getattr(settings, "stop_margin_m", 0.0)
        if isinstance(decel, (int, float)) and decel > 0.0:
            needed = (speed / 3.6) ** 2 / (2.0 * decel) + float(margin)
            if needed > float(getattr(settings, "finish_zone_m", 0.0)):
                changes["finish_zone_m"] = round(needed + 0.5, 3)
    if not changes:
        return settings
    try:
        return replace(settings, **changes)
    except (TypeError, ValueError) as exc:
        log.warning("任务设置不接受 %.1f km/h 的巡航速度，沿用默认值：%s",
                    speed, exc)
        return settings


def _parking_cruise(settings, configured_speed_kmh: float | None) -> float | None:
    default_speed = _cruise_speed_mps(settings, None)
    if default_speed is None:
        return configured_speed_kmh
    return min(default_speed * 3.6, configured_speed_kmh or math.inf)


# --------------------------------------------------------------------------- 路径
def _route(ctx: AdapterContext) -> tuple[tuple[float, float], ...]:
    if ctx.route:
        return ctx.route
    if ctx.element.route:
        return ctx.element.route
    return (ctx.element.start, ctx.element.end)


def _trajectory(ctx: AdapterContext) -> tuple[tuple[float, float], ...]:
    """平台逐帧推荐轨迹；全局路线不覆盖支路时作为备选。"""
    points = getattr(ctx.message, "trajectory", None) if ctx.message is not None else None
    result = []
    for point in points or ():
        try:
            result.append((float(point.x), float(point.y)))
        except (AttributeError, TypeError, ValueError):
            try:
                result.append((float(point[0]), float(point[1])))
            except (TypeError, IndexError, ValueError):
                return ()
    return tuple(result)


def _build_path(module, ctx: AdapterContext):
    """优先全局路线，失败时改用本元素的推荐轨迹。"""
    path_cls = getattr(module, "PolylinePath", None)
    if path_cls is None:
        raise ValueError("任务模块没有 PolylinePath")
    candidates = [("平台路线", _route(ctx))]
    trajectory = _trajectory(ctx)
    if trajectory:
        candidates.append(("推荐轨迹", trajectory))
    errors = []
    for source, points in candidates:
        if not points or len(points) < 2:
            errors.append(f"{source}：点不足")
            continue
        end = ctx.element.end
        try:
            if hasattr(path_cls, "from_lane_change"):
                path = path_cls.from_lane_change(
                    points, ctx.element.start, end,
                    entry_heading_rad=ctx.extra.get("heading_rad"),
                    exit_heading_rad=ctx.extra.get("next_straight_heading_rad"),
                )
            elif hasattr(path_cls, "from_route"):
                # 元素终点可能是停车场入口/检查点，略偏离全局路线。不把原始
                # 终点直接追加到折线末端，否则最后一段会斜穿进车位；改为
                # 投影到路线上的终点。
                try:
                    raw = path_cls(points)
                    projection = raw.project(*end)
                    if projection.distance_m <= 8.0:
                        x, y, yaw = raw.point_at(projection.station_m)
                        # 超车短路线末采样点可能少一米，保留末段正前方的实际检查点。
                        along = (end[0] - x) * math.cos(yaw) + (end[1] - y) * math.sin(yaw)
                        if not (hasattr(module, "prepare_mapped_pass")
                                and projection.station_m >= raw.length_m - 0.01
                                and 0 < along <= 2.0 and abs(projection.lateral_m) < 0.15):
                            end = (x, y)
                except (ValueError, TypeError, AttributeError):
                    end = ctx.element.end
                start = ctx.element.start
                if source == "平台路线":
                    start = ctx.extra.get("hill_approach_start", start)
                path = path_cls.from_route(points, start, end)
            else:
                path = path_cls(points)
        except (ValueError, TypeError, AttributeError) as exc:
            errors.append(f"{source}：{exc}")
            continue
        log.info("元素 %s 参考路径来源 %s（%d 点，终点 %.2f, %.2f）",
                 ctx.element.name, source, len(points), end[0], end[1])
        return path
    raise ValueError("无法建立参考路径：" + "；".join(errors))


def _point_segment_distance(point, a, b) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    if length2 <= 1e-12:
        return math.hypot(point[0] - a[0], point[1] - a[1])
    ratio = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / length2
    ratio = min(1.0, max(0.0, ratio))
    return math.hypot(point[0] - (a[0] + ratio * dx),
                      point[1] - (a[1] + ratio * dy))


def _stop_line_station(path, static_data) -> float | None:
    stations: list[float] = []
    for road in getattr(static_data, "roads", ()) or ():
        for point in getattr(road, "stop_line", ()) or ():
            projection = path.project(float(point.x), float(point.y))
            if projection.distance_m <= 1.5:
                stations.append(projection.station_m)
    return min(stations) if stations else None


def _approach_road_id(static_data, start: tuple[float, float]) -> str | None:
    best: tuple[float, str] | None = None
    for road in getattr(static_data, "roads", ()) or ():
        for lane in getattr(road, "lanes", ()) or ():
            points = [(float(p.x), float(p.y))
                      for p in getattr(lane, "path_points", ()) or ()]
            for a, b in zip(points, points[1:]):
                distance = _point_segment_distance(start, a, b)
                if best is None or distance < best[0]:
                    best = (distance, str(getattr(road, "id", "")))
    return None if best is None else best[1]


# ----------------------------------------------------------------------- 障碍物/信号
_VEHICLE_TYPES = None


def _vehicle_types():
    """平台车辆类型集合；离线/未安装 SDK 时返回 None。"""
    global _VEHICLE_TYPES
    if _VEHICLE_TYPES is None:
        try:
            from metacar.models import ObstacleType
        except ImportError:
            _VEHICLE_TYPES = False
        else:
            _VEHICLE_TYPES = {
                ObstacleType.CAR, ObstacleType.TRUCK, ObstacleType.BUS,
                ObstacleType.SPECIAL_VEHICLE, ObstacleType.MOTORCYCLE,
            }
    return _VEHICLE_TYPES or None


def _generic_obstacles(cls, message, ego_id: int):
    """任务没有场景辅助函数时，按 ObservedVehicle 字段通用转换。"""
    result = []
    for item in getattr(message, "obstacles", ()) or ():
        if int(getattr(item, "id", -1) or -1) == ego_id:
            continue
        kinds = _vehicle_types()
        kind = getattr(item, "type", None)
        if kinds is not None and kind is not None and kind not in kinds:
            continue
        values = (getattr(item, "pos_x", math.nan), getattr(item, "pos_y", math.nan),
                  getattr(item, "ori_z", math.nan), getattr(item, "vel_x", math.nan),
                  getattr(item, "vel_y", math.nan), getattr(item, "length", math.nan),
                  getattr(item, "width", math.nan))
        if not all(map(math.isfinite, values)):
            continue
        length, width = float(values[5]), float(values[6])
        if min(length, width) <= 0.0:
            continue
        try:
            result.append(cls(
                id=int(item.id), x=float(item.pos_x), y=float(item.pos_y),
                yaw_rad=-math.radians(float(item.ori_z)),
                vx_mps=float(item.vel_x), vy_mps=float(item.vel_y),
                length_m=length, width_m=width,
            ))
        except (TypeError, AttributeError, ValueError):
            return ()
    return tuple(result)


def _scene_module(spec: TaskSpec):
    try:
        return load_module(spec, "scene")
    except (ImportError, ModuleNotFoundError):
        return None


def _obstacles(spec: TaskSpec, message, ego_id: int, module=None):
    if message is None:
        return ()
    scene = _scene_module(spec)
    helper = getattr(scene, "_obstacles", None) if scene is not None else None
    if helper is not None:
        try:
            parameters = inspect.signature(helper).parameters
            kwargs = {}
            if "message" in parameters:
                kwargs["message"] = message
            if "ego_id" in parameters:
                kwargs["ego_id"] = ego_id
            if len(kwargs) == len(parameters):
                return helper(**kwargs)
        except (TypeError, ValueError, RuntimeError):
            pass
        try:
            return helper(message, ego_id)
        except (TypeError, ValueError, AttributeError, RuntimeError):
            # 离线环境没有 metacar（场景辅助函数会拒绝导入）时，退回按
            # ObservedVehicle 字段的通用转换；平台上仍优先使用任务自己的
            # 类型过滤规则。
            pass
    cls = getattr(module, "ObservedVehicle", None) if module is not None else None
    if cls is None:
        return ()
    return _generic_obstacles(cls, message, ego_id)


def _signal(spec: TaskSpec, message, path, stop_line, approach_road, exit_road=None):
    scene = _scene_module(spec)
    helper = getattr(scene, "_signal_for", None) if scene is not None else None
    if helper is None or message is None or path is None:
        return None
    try:
        parameters = inspect.signature(helper).parameters
        values = {
            "message": message,
            "path": path,
            "stop_line_station": stop_line,
            "approach_road_id": approach_road,
            "exit_road_id": exit_road,
        }
        if all(name in values for name in parameters):
            return helper(**{name: values[name] for name in parameters})
    except (TypeError, ValueError):
        pass
    try:
        return helper(message, path, stop_line, approach_road)
    except (TypeError, ValueError, AttributeError):
        return None


def _ego_id(message) -> int:
    if message is None:
        return 0
    ego = getattr(message, "main_vehicle", None)
    return int(getattr(ego, "id", 0) or 0)


# --------------------------------------------------------------------- 控制归一化
def _green_gear(module, message):
    """把平台挡位回显映射为任务 25 自己的 ``Gear`` 枚举。

    25 的等待逻辑依赖 ``car.gear is Gear.PARK`` 才能在执行绿灯放行时
    从 P 切回 D；若适配器固定返回 DRIVE，控制器会一直认为挡位不对而
    保持制动，出现“绿灯亮了也不走”的现象。
    """
    ego = getattr(message, "main_vehicle", None) if message is not None else None
    raw = getattr(ego, "gear", None)
    name = str(getattr(raw, "name", raw)).upper()
    if "PARK" in name or name in ("P", "PARKING"):
        return module.Gear.PARK
    if "DRIVE" in name or name in ("D", "DRIVE"):
        return module.Gear.DRIVE
    return module.Gear.OTHER


def _gear_text(value) -> str:
    name = getattr(value, "name", None)
    text = str(name if name is not None else value).lower()
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return {
        "drive": "D", "d": "D", "reverse": "R", "r": "R",
        "parking": "P", "park": "P", "p": "P",
        "neutral": "N", "n": "N",
    }.get(text, "D")


def _speed_cap_for(controller, tracker, spec: TaskSpec, ctx: AdapterContext) -> SpeedCapBreaker | None:
    if not spec.speed_cap_break:
        return None
    native = getattr(controller, "breaker", None)
    settings = getattr(controller, "speed_cap_settings", None)
    if settings is None and spec.package in ("crossroad", "unprotected_left_turn", "pedestrian_right_turn"):
        settings = SpeedCapSettings(confirm_plateau=True, hold_s=0.20)
    if settings is None and spec.kind in ("hill", "green"):
        settings = SpeedCapSettings(confirm_plateau=True, hold_s=0.20,
                                    allow_falling_ceiling=True, target_margin_mps=1.5)
    breaker = native or SpeedCapBreaker(tracker, settings or SpeedCapSettings(), context=spec.label)
    run = ctx.extra.get("speed_cap_run")
    if run is not None:
        breaker.run = run
    # 原有控制器在速度规划后直接调用同一仲裁器，可传入未平滑的目标。
    return breaker if native is None else None


def road_pedal_tracker(adapter: ElementAdapter) -> PedalTracker | None:
    """取得当前负责 D 挡道路跟踪的公共踏板控制器。"""
    controller = getattr(adapter, "controller", None)
    if controller is None and getattr(adapter, "native", None) is None:
        controller = getattr(adapter, "driver", None)
    for name in ("road_tracker", "tracker", "pedals", "drive"):
        tracker = getattr(controller, name, None)
        if isinstance(tracker, PedalTracker):
            return tracker
    return None


def _apply_speed_cap(breaker: SpeedCapBreaker | None, command: Command, state: VehicleState,
                     elapsed_s: float, step_s: float, vehicle) -> Command:
    if breaker is None:
        return command
    gear = getattr(vehicle, "gear", None)
    in_drive = vehicle is None or str(getattr(gear, "name", gear)).upper() in ("D", "DRIVE")
    override = breaker.apply(
        target_speed_mps=command.target_speed_mps, speed=state.speed_mps,
        elapsed_s=elapsed_s, step_s=step_s, throttle=command.throttle,
        brake=command.brake, in_drive=in_drive and command.gear == "D" and not command.done,
        brake_echo=getattr(vehicle, "brake", None),
        throttle_echo=getattr(vehicle, "throttle", None),
    )
    if override is None:
        return command
    return replace(command, throttle=override.throttle, brake=override.brake, phase=override.phase)


def _normalize_control(control, module) -> Command:
    def attr(*names, default=None):
        for name in names:
            value = getattr(control, name, None)
            if value is not None:
                return value
        return default

    gear_raw = attr("gear")
    gear = "D" if gear_raw is None else _gear_text(gear_raw)
    target = attr("target_speed_mps", "target_mps")
    try:
        target = float(target) if target is not None else None
    except (TypeError, ValueError):
        target = None
    if target is not None and not math.isfinite(target):
        target = None
    blinker = str(attr("blinker", default="") or "").lower()
    done = bool(attr("done", "finished", "completed", default=False))
    try:
        remaining = float(attr("remaining_m", default=float("inf")))
    except (TypeError, ValueError):
        remaining = float("inf")
    return Command(
        throttle=float(attr("throttle", default=0.0)),
        brake=float(attr("brake", default=0.0)),
        steering=float(attr("steering", default=0.0)),
        gear=gear,
        phase=str(attr("phase", "stage", "mode", default="")),
        remaining_m=remaining,
        target_speed_mps=target,
        lateral_m=float(attr("lateral_m", "cross_track_m", default=0.0)),
        station_m=float(attr("station_m", default=0.0)),
        curvature_1pm=float(attr("curvature_1pm", default=0.0)),
        left_blinker=bool(attr("left_blinker", "left_blinker_on", default=False))
        or blinker == "left",
        right_blinker=bool(attr("right_blinker", "right_blinker_on", default=False))
        or blinker == "right",
        done=done,
        bumper_gap_m=attr("bumper_gap_m"),
    )


def _state_for(module, state: VehicleState):
    """把统一状态转成任务自己的 VehicleState。

    泊车控制器（21–23）的 ``speed_mps`` 带符号，倒车时必须传负值；其他任务
    的 ``VehicleState`` 字段更少或使用车速大小，直接传统一状态即可。
    """
    cls = getattr(module, "VehicleState", None) if module is not None else None
    if cls is None:
        return state
    signed = state.signed_speed_mps
    if abs(signed) < 1e-6 and state.speed_mps > 1e-6:
        # 缺省构造的 VehicleState 可能没有填写带符号速度；此时宁可传
        # 车速幅值，也不要让泊车控制器误判为静止。
        signed = state.speed_mps
    values = {
        "x": state.x, "y": state.y, "yaw_rad": state.yaw_rad,
        "speed_mps": signed,
        "length_m": state.length_m, "width_m": state.width_m,
    }
    try:
        parameters = inspect.signature(cls).parameters
    except (TypeError, ValueError):
        return state
    if not all(name in parameters for name in values):
        return state
    return cls(**values)


# ------------------------------------------------------------------------- 适配器
ROAD_CURVE_TASKS = frozenset({
    "right_turn", "u_turn", "continuous_turn", "ring_turn", "ramp_drive", "roundabout",
    "junction", "crossroad", "unprotected_left_turn", "pedestrian_right_turn", "speed_limit",
    "side_road", "cut_out",
})
_CROSSING_CURVE_TASKS = frozenset({"side_road", "cut_out"})


def _road_curve_settings(spec, settings, cruise_speed_kmh, lateral_accel):
    settings = _apply_speed(settings, cruise_speed_kmh, spec)
    settings = _apply_curve_lateral_accel(settings, spec, lateral_accel)
    settings = _apply_endpoint_policy(settings, spec, cruise_speed_kmh)
    if hasattr(settings, "target_rise_rate_mps2"):
        settings = replace(settings, target_rise_rate_mps2=max(
            settings.target_rise_rate_mps2, ROAD_ROLLING_ACCEL_MPS2,
        ))
    return settings


def _prepare_task_road_curve(spec, path, settings, roads, width, length, *, continuous_scene=False,
                             parking_heading=None, straight_exit=None):
    crossing = spec.package in _CROSSING_CURVE_TASKS
    continuous_roundabout = continuous_scene and spec.package == "roundabout"
    segmented_bend = spec.package in ("continuous_turn", "u_turn", "ramp_drive", "ring_turn", "roundabout")
    if continuous_roundabout:
        # 跨元素带速驶入长缓弯时，为执行延迟留出前视距离。急弯仍按曲率缩短。
        settings = replace(settings, lookahead_max_m=max(8.0, settings.lookahead_max_m))
    if crossing:
        path = smooth_reference(path, roads, width, vehicle_length_m=length, follow_lane_center=False,
                                smoothing_radius_m=getattr(settings, "smoothing_radius_m", None))
        if spec.package == "cut_out" and parking_heading is not None:
            path = parking_transition(path, roads, width, length,
                                      (*path.points[-1], parking_heading, 0.0), arriving=True)
    elif roads or spec.package != "ramp_drive":
        path = prepare_road_reference(
            path, roads, width, length, preferred_gap=getattr(settings, "preferred_lane_gap_m", 0.25),
            check_local_curvature=getattr(settings, "smooth_curve_control", False),
            check_turn_sweep=spec.package in ("roundabout", "junction"),
            signal_turn=spec.package in ("unprotected_left_turn", "pedestrian_right_turn"),
            prefer_single_lane=segmented_bend,
            smooth_lane_sections=segmented_bend,
        )
    if straight_exit is not None and (spec.package in ("continuous_turn", "junction")
                                       or spec.kind == "intersection"):
        path = straight_to_bend(path, roads, width, length, straight_exit, settings.cruise_speed_mps)
    steering = SteeringResponse(settings)
    if spec.package == "ramp_drive":
        path = smooth_ramp_entries(path, roads, width, length, steering=steering)
    elif spec.package == "roundabout":
        path = smooth_roundabout_corners(path, roads, width, length, steering)
    plan = CurvePlan(
        path, settings, steering=steering, roads=roads, vehicle_size=(length, width),
        include_finish=spec.package in ("right_turn", "continuous_turn"), allow_dashed_crossing=crossing,
    )
    if spec.package == "ramp_drive":
        slowest = min(range(len(plan.stations)), key=plan.speed_sq.__getitem__)
        log.info("匝道最终规划 | %s | 长度 %.2f m | 最低规划速度 %.1f km/h | 里程 %.2f m",
                 path.name, path.length_m, math.sqrt(plan.speed_sq[slowest]) * 3.6,
                 plan.stations[slowest])
    return path, plan


class TaskControllerAdapter(ElementAdapter):
    """path / start_end 类任务：直接调用任务自己的 controller/settings。"""

    def __init__(self, spec: TaskSpec, ctx: AdapterContext):
        self.spec = spec
        self.ctx = ctx
        self.name = ctx.element.name
        module = load_module(spec, "controller")
        self.module = module
        settings = getattr(module, spec.settings)() if spec.settings else None
        self.cruise_speed_kmh = ctx.extra.get("cruise_speed_kmh")
        settings = _road_curve_settings(
            spec, settings, self.cruise_speed_kmh, ctx.extra.get("curve_lateral_accel_mps2"),
        )
        controller_cls = getattr(module, spec.controller)
        parameters = inspect.signature(controller_cls).parameters
        kwargs = {}
        self.path = None
        prepared = ctx.extra.get("prepared_curve_plan")
        if prepared is not None and "curve_plan" in parameters:
            settings = prepared.settings
            kwargs["curve_plan"] = prepared
            log.info("元素 %s 沿用上一元素提前规划的参考线与速度", self.name)
        else:
            prepared = None
        if spec.kind == "start_end" or "start" in parameters:
            kwargs["start"] = ctx.element.start
            kwargs["end"] = ctx.element.end
        if "path" in parameters:
            self.path = prepared.path if prepared is not None else _build_path(module, ctx)
            kwargs["path"] = self.path
        roads = getattr(ctx.static_data, "roads", ()) or ()
        width = getattr(ctx.car, "width", None) or 2.18
        length = getattr(ctx.car, "length", None) or 4.81
        if (prepared is None and self.path is not None and spec.package in ROAD_CURVE_TASKS
                and (roads or spec.package in ("ramp_drive", "side_road")
                     or ctx.extra.get("parking_heading") is not None)):
            # 先定参考线，停止线和任务检查点再向同一条线投影。
            if "curve_plan" in parameters:
                self.path, kwargs["curve_plan"] = _prepare_task_road_curve(
                    spec, self.path, settings, roads, width, length,
                    parking_heading=ctx.extra.get("parking_heading"),
                    straight_exit=ctx.extra.get("straight_exit"),
                    continuous_scene=len(getattr(ctx.static_data, "sub_scenes", ()) or ()) > 1
                    or ctx.element.index > 0,
                )
                settings = kwargs["curve_plan"].settings
            elif "curve_roads" in parameters:
                # 限速任务按实时标志更新速度包络，先沿用拟合后的几何路径。
                self.path = prepare_road_reference(
                    self.path, roads, width, length, check_local_curvature=True,
                )
                kwargs["curve_roads"], kwargs["vehicle_size"] = roads, (length, width)
            kwargs["path"] = self.path
        lane_kwargs = {}
        if spec.package == "overtake" and self.path is not None:
            if prepared is None:
                self.path, planned_pass = module.prepare_mapped_pass(self.path, roads, width, length)
            else:
                planned_pass = True
            kwargs["path"] = self.path
            lane_kwargs["auto_lane_offset"] = not planned_pass
            lane_kwargs["roads"] = roads
            if planned_pass:
                log.info("元素 %s 使用平台左绕后回并的车道序列：%s", self.name, self.path.name)
            if not planned_pass or getattr(self.path, "mapped_lanes", None) is not None:
                settings = self._short_overtake_tuning(settings)
        if "pass_offset_m" in parameters and self.path is not None:
            settings, lane_kwargs = self._lane_offsets(settings, parameters)
        if "settings" in parameters:
            kwargs["settings"] = settings
        if spec.package == "speed_limit":
            kwargs["cruise_speed_kmh"] = self.cruise_speed_kmh
        if spec.package in ("right_turn", "continuous_turn"):
            kwargs["roads"] = roads
            kwargs["vehicle_width_m"] = width
            kwargs["vehicle_length_m"] = length
        if spec.package == "continuous_turn":
            scenes = getattr(ctx.static_data, "sub_scenes", ()) or ()
            kwargs["scene_start"] = len(scenes) > 1 and getattr(scenes[0], "name", "") == ctx.element.name
        kwargs.update(lane_kwargs)
        self._approach_road = (ctx.extra["hill_approach_road"] if "hill_approach_road" in ctx.extra
                               else _approach_road_id(ctx.static_data, ctx.element.start))
        self._exit_road = None
        if "stop_line_station" in parameters and self.path is not None:
            if spec.kind == "intersection":
                scene = _scene_module(spec)
                roads = getattr(ctx.static_data, "roads", ())
                if spec.package == "crossroad":
                    station, owner = scene._stop_line_station(
                        roads, self.path, self._approach_road, with_road=True,
                    )
                    self._approach_road = owner or self._approach_road
                    self._exit_road = scene._exit_road(roads, self.path, station, self._approach_road)
                else:
                    station = scene._stop_line_station(roads, self.path, self._approach_road)
                if station is None:
                    station = scene._stop_line_from_lights(ctx.message, self.path)
                if spec.package == "crossroad":
                    log.info("十字路口信号绑定 | 停止线里程 %s | 进口道 %s | 同向后继 %s",
                             station, self._approach_road, self._exit_road)
            else:
                station = _stop_line_station(self.path, ctx.static_data)
            kwargs["stop_line_station"] = station
        self.controller = controller_cls(**kwargs)
        if spec.package in ("right_turn", "continuous_turn"):
            self.path = self.controller.path
        self.speed_breaker = _speed_cap_for(
            self.controller, getattr(self.controller, "tracker", None), spec, ctx,
        )
        self.settings = settings
        self._park_hold: ParkHold | None = None
        self._waiting_for_drive = False

    def _short_overtake_tuning(self, settings):
        """短场景提前考虑超车，保留横移长度并由车距和回并空间决定是否变道。"""
        length = self.path.length_m
        fields = getattr(settings, "__dataclass_fields__", {})
        changes = {}
        if "min_overtake_remaining_m" in fields:
            allowed = max(35.0, length - 25.0)
            changes["min_overtake_remaining_m"] = min(
                float(settings.min_overtake_remaining_m), allowed)
        if "trigger_center_gap_m" in fields:
            # 连续场景的前车比单项远约 15 m（车身净距 38 m 对 22 m）。
            # 若仍用中心距 32 m 触发，等前车进入范围时剩余距离已经不够。
            changes["trigger_center_gap_m"] = max(
                float(settings.trigger_center_gap_m),
                min(50.0, 0.55 * length))
        if not changes:
            return settings
        try:
            tuned = replace(settings, **changes)
        except (TypeError, ValueError) as exc:
            log.warning("元素 %s 短场景超车参数不生效（%s），沿用默认值",
                        self.ctx.element.name, exc)
            return settings
        log.info("元素 %s 短场景超车参数 | 路径 %.1f m | 常规触发剩余 %.1f m "
                 "| 触发中心距 ≤%.1f m | 变道长度 %.1f m",
                 self.ctx.element.name, length,
                 tuned.min_overtake_remaining_m,
                 getattr(tuned, "trigger_center_gap_m", 0.0),
                 getattr(tuned, "lane_change_length_m", 0.0))
        return tuned

    def _lane_offsets(self, settings, parameters):
        """为需要跨车道横移的超车任务推导高速车道偏移。

        任务包提供 ``lanes.plan_lanes`` 时，用 ``SceneStaticData.roads`` 的
        ``LaneInfo`` 中心线/宽度/``leftLane`` 链计算起点车道到最左侧同向
        车道的横移量；缺少道路数据时退化为“左移一条车道”。平台路线本身
        已经包含变道时直接跟踪路线，不再叠加偏移。
        """
        try:
            plan_lanes = load_module(self.spec, "lanes").plan_lanes
        except (ImportError, AttributeError):
            return settings, {}
        if settings is None:
            return settings, {}
        lane_width = float(getattr(settings, "lane_width_m", 3.5))
        max_left = int(getattr(settings, "max_left_lanes", 3))
        start, end = self.ctx.element.start, self.ctx.element.end
        try:
            plan = plan_lanes(
                getattr(self.ctx.static_data, "roads", ()) or (),
                start, end, self.path, lane_width, max_left,
            )
            left_lanes = plan.left_lane_count
            lane_width, start_offset, pass_offset, return_offset = (
                plan.lane_width_m, plan.start_offset_m,
                plan.high_speed_offset_m, plan.return_offset_m,
            )
            lane_ids = (plan.start_lane_id, plan.high_speed_lane_id,
                        plan.end_lane_id)
            source = plan.source
        except (ValueError, TypeError, AttributeError) as exc:
            log.warning("元素 %s 车道规划失败（%s），默认左移一条车道",
                        self.ctx.element.name, exc)
            left_lanes = 1
            start_offset, pass_offset, return_offset = 0.0, lane_width, 0.0
            lane_ids = ("", None, None)
            source = "车道规划失败，默认左移 1 条"

        route_check = getattr(self.module, "route_has_lane_change", None)
        route_shifted = False
        if callable(route_check):
            try:
                route_shifted = bool(route_check(self.path))
            except (ValueError, TypeError, AttributeError):
                route_shifted = False

        # 每条车道约 16 m 横移距离；两条 32 m，与单项实现一致。
        shift_length = max(20.0, min(55.0, 16.0 * max(1, left_lanes)))
        changes = {}
        fields = getattr(settings, "__dataclass_fields__", {})
        if "lane_width_m" in fields and 2.5 <= lane_width <= 4.5:
            changes["lane_width_m"] = lane_width
        if "lane_change_length_m" in fields:
            changes["lane_change_length_m"] = shift_length
        if changes:
            try:
                settings = replace(settings, **changes)
            except (TypeError, ValueError) as exc:
                log.warning("元素 %s 不接受车道规划参数（%s），沿用默认值",
                            self.ctx.element.name, exc)
        log.info(
            "元素 %s 车道规划 %s | 左移 %d 条 | 起点偏移 %+.2f m | "
            "高速车道偏移 %+.2f m | 终点车道偏移 %+.2f m | 横移长度 %.1f m | %s",
            self.ctx.element.name, source, left_lanes, start_offset,
            pass_offset, return_offset, shift_length,
            "平台路线已含变道，直接跟踪" if route_shifted
            else "在原车道上叠加跨车道横移",
        )
        log.info("元素 %s 车道 ID | 起点 %s | 高速 %s | 终点 %s",
                 self.ctx.element.name, lane_ids[0] or "未知",
                 lane_ids[1] or "未知", lane_ids[2] or "未知")
        offsets = {
            "auto_lane_offset": not route_shifted,
            "roads": getattr(self.ctx.static_data, "roads", ()) or (),
            "start_offset_m": 0.0 if route_shifted else start_offset,
            "pass_offset_m": 0.0 if route_shifted else pass_offset,
            "return_offset_m": 0.0 if route_shifted else return_offset,
        }
        return settings, {
            name: value for name, value in offsets.items() if name in parameters
        }

    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               message=None) -> Command:
        parameters = inspect.signature(self.controller.update).parameters
        kwargs = {"state": state, "elapsed_s": elapsed_s, "step_s": step_s}
        vehicle = getattr(message, "main_vehicle", None)
        if self.spec.package == "speed_limit":
            self._update_speed_limit(message)
        if "gear_echo" in parameters:
            raw_gear = getattr(vehicle, "gear", None)
            gear_echo = None if raw_gear is None else _gear_text(raw_gear)
            if hasattr(self.controller, "breaker"):
                gear_name = str(getattr(raw_gear, "name", raw_gear)).upper()
                if vehicle is not None and gear_name not in ("D", "DRIVE"):
                    gear_echo = gear_echo if gear_echo not in (None, "D") else "?"
            kwargs["gear_echo"] = gear_echo
        if "brake_echo" in parameters:
            kwargs["brake_echo"] = getattr(vehicle, "brake", None)
        if "throttle_echo" in parameters:
            kwargs["throttle_echo"] = getattr(vehicle, "throttle", None)
        if "steering_echo" in parameters:
            kwargs["steering_echo"] = getattr(vehicle, "steering", None)
        if "obstacles" in parameters:
            kwargs["obstacles"] = _obstacles(
                self.spec, message, _ego_id(message), self.module
            )
        if "signal" in parameters:
            kwargs["signal"] = _signal(
                self.spec, message, self.path,
                getattr(self.controller, "stop_line_station", None),
                self._approach_road, self._exit_road,
            )
        try:
            control = self.controller.update(**kwargs)
        except TypeError:
            # 少数任务的 update 只接受 state/elapsed_s/step_s。
            control = self.controller.update(state, elapsed_s, step_s)
        command = _normalize_control(control, self.module)
        if self.spec.kind == "intersection":
            self._intersection_stop(control, command, state, elapsed_s, step_s, message)
        if (self.spec.package == "crossroad" and self.speed_breaker is not None
                and self.controller.in_signal_zone(control.stop_line_distance_m)):
            # 临近停止线及车尾尚未离开冲突区时，保留路口速度环的踏板和制动请求。
            self.speed_breaker.cancel()
        else:
            command = _apply_speed_cap(self.speed_breaker, command, state, elapsed_s, step_s, vehicle)
        self.remaining_m = command.remaining_m
        return command

    def _update_speed_limit(self, message) -> None:
        """逐帧从障碍物解析限速牌，更新限速行驶的规划目标上限。

        未观测到限速牌时使用任务的保守初速。识别到标志后，由控制器
        应用标志余量和场景巡航上限。
        """
        if message is None:
            return
        scene = _scene_module(self.spec)
        helper = getattr(scene, "_parse_speed_limit", None) if scene is not None else None
        if helper is None:
            return
        limit = helper(getattr(message, "obstacles", ()) or ())
        if limit is None:
            return
        try:
            self.controller.set_speed_limit(limit)
        except (TypeError, ValueError):
            pass

    def _intersection_stop(self, control, command: Command, state: VehicleState,
                           elapsed_s: float, step_s: float, message) -> None:
        raw_gear = getattr(getattr(message, "main_vehicle", None), "gear", None)
        gear_echo = _gear_text(raw_gear) if raw_gear is not None else None
        waiting = control.park or command.phase == "已越过终点"
        speed = abs(state.speed_mps)
        enter_speed = self.settings.hold_speed_mps
        if not waiting:
            had_park_request = self._park_hold is not None and self._park_hold.parking
            self._park_hold = None
            self._waiting_for_drive = gear_echo == "P" or (
                self._waiting_for_drive and gear_echo != "D"
            )
            if self._waiting_for_drive or had_park_request:
                command.throttle, command.brake = self.controller.tracker.hold(
                    0.0, speed, step_s, fixed=True,
                )
            return
        if speed > enter_speed and gear_echo != "P":
            # 车辆仍在移动时继续按速度闭环制动。
            self._park_hold = None
            return
        if self._park_hold is None:
            self._park_hold = ParkHold(enter_speed, 0.05, 0.5)
            self._park_hold.parking = gear_echo == "P"
        brake, _ = self._park_hold.update(
            position=(state.x, state.y), speed=speed,
            accel=self.controller.accel_filtered, elapsed_s=elapsed_s, step_s=step_s,
            gear_echo=gear_echo, in_target=True, previous_brake=command.brake,
        )
        if self._park_hold.parking:
            command.gear = "P"
            brake = 0.0 if gear_echo == "P" else ParkHold.SETTLE_BRAKE
        command.throttle, command.brake = self.controller.tracker.hold(
            brake, speed, step_s, fixed=True,
        )


class HillParkingAdapter(ElementAdapter):
    """任务 16 的 HillParking 接口与路径任务不同，单独适配。"""

    def __init__(self, spec: TaskSpec, ctx: AdapterContext):
        self.spec = spec
        self.name = ctx.element.name
        self.ctx = ctx
        module = load_module(spec, "controller")
        self.module = module
        controller_cls = getattr(module, spec.controller)
        start = (ctx.element.start[0], ctx.element.start[1],
                 ctx.element.start_z)
        end = (ctx.element.end[0], ctx.element.end[1], ctx.element.end_z)
        configured_speed = ctx.extra.get("cruise_speed_kmh")
        cruise = 14.0 if configured_speed is None else float(configured_speed)
        self.cruise_speed_kmh = cruise
        self.controller = controller_cls(start, end, cruise, hill_start=ctx.extra.get("hill_start"))
        self.speed_breaker = _speed_cap_for(self.controller, self.controller.road_tracker, spec, ctx)

    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               message=None) -> Command:
        control = self.controller.update(
            elapsed_s, state.x, state.y, state.yaw_rad,
            state.longitudinal_speed, state.speed_mps, state.z,
            throttle_echo=getattr(getattr(message, "main_vehicle", None), "throttle", None),
        )
        command = _normalize_control(control, self.module)
        command.gear = "P" if getattr(control, "park", False) else "D"
        gear_echo = getattr(getattr(message, "main_vehicle", None), "gear", None)
        if command.gear == "P" and _gear_text(gear_echo) == "P":
            # 换挡请求与回显之间仍需坡道防溜。P 挡确认后由平台驻车机构保持。
            command.brake = 0.0
        command.remaining_m = float(getattr(self.controller, "error_m", float("inf")))
        command.target_speed_mps = self.controller.target_mps
        self.remaining_m = command.remaining_m
        # 停车包络优先，绝不在最终接近、溜车或制动中尝试升档。
        if (self.controller.launch_done and not self.controller.stopping
                and not self.controller.climb_assist and self.controller.recovery is None
                and state.signed_speed_mps > 0.0 and command.remaining_m >= 40.0
                and command.throttle > 0.0):
            shifted = _apply_speed_cap(self.speed_breaker, command, state, elapsed_s, step_s,
                                       getattr(message, "main_vehicle", None))
            if shifted is not command:
                self.controller.speed_integral = 0.0
            return shifted
        if self.speed_breaker is not None:
            self.speed_breaker.cancel()
        return command


class ParkingAdapter(ElementAdapter):
    """21–23 泊车：复用任务包中的车位识别、车道路径和目标选择。"""

    def __init__(self, spec: TaskSpec, ctx: AdapterContext, *, observed=None):
        self.spec = spec
        self.name = ctx.element.name
        module = load_module(spec, "controller")
        scene = _scene_module(spec)
        if scene is None:
            raise ValueError("泊车任务缺少 scene 辅助模块")
        self.module = module
        self.scene = scene
        settings_cls = getattr(module, spec.settings)
        settings = settings_cls()
        configured_speed = ctx.extra.get("cruise_speed_kmh")
        if spec.package == "perpendicular_parking" and configured_speed is not None:
            self.cruise_speed_kmh = float(configured_speed)
        else:
            self.cruise_speed_kmh = _parking_cruise(settings, configured_speed)
        settings = _apply_speed(settings, self.cruise_speed_kmh)
        if spec.package == "perpendicular_parking":
            settings = _apply_curve_lateral_accel(settings, spec, ctx.extra.get("curve_lateral_accel_mps2"))
        # 与各泊车 runner 一致：用平台返回的主车实际尺寸替换默认车身。
        fields = getattr(settings, "__dataclass_fields__", {})
        if "ego_length_m" in fields and "ego_width_m" in fields:
            width = float(ctx.car.width)
            if "planning_width_m" in fields and spec.package != "angled_parking":
                width = min(width, float(settings.planning_width_m))
            settings = replace(settings, ego_length_m=float(ctx.car.length),
                               ego_width_m=width)
        if spec.package == "angled_parking" and getattr(ctx.message, "pose_gnss", None) is not None:
            # 由平台异形泊车日志中的横向位移和航向增量估算后轴距离。
            offset = settings.rear_axle_offset_m or module.PLATFORM_REAR_AXLE_OFFSET_M
            settings = replace(settings, rear_axle_offset_m=min(offset, 0.45 * settings.ego_length_m))
        if (spec.package == "perpendicular_parking"
                and getattr(ctx.message, "pose_gnss", None) is not None):
            # 单项倒车转弯日志测得定位点相对等效后轴约前置 1.45 m。
            settings = replace(settings, rear_axle_offset_m=min(1.45, 0.5 * settings.ego_length_m))
        objects = scene._objects(ctx.message, _ego_id(ctx.message)) if observed is None else observed
        end_xy = ctx.element.end
        objects_slots = [obj for obj in objects if getattr(obj, "kind", "") == "slot"]
        target_hint = end_xy
        target_slot_hint = None
        if objects_slots:
            target_slot_hint = min(
                objects_slots,
                key=lambda obj: math.hypot(obj.x - end_xy[0],
                                           obj.y - end_xy[1]),
            )
            target_hint = (target_slot_hint.x, target_slot_hint.y)
        heading = ctx.extra.get("heading_rad", 0.0)
        ego_xy = tuple(ctx.extra.get("start_xy", ctx.element.start))
        subscene_count = len(getattr(ctx.static_data, "sub_scenes", ()) or ())
        continuous = subscene_count > 1 or (subscene_count == 0 and ctx.element.index > 0)
        if spec.package == "parallel_parking":
            self.controller, _ = scene._plan_parking(
                ctx.static_data, ego_xy, heading, target_hint, settings, objects,
                preview=observed is not None,
            )
            self.settings = self.controller.settings
            self.path = self.controller.path
            return
        # 单项垂直泊车可沿起点车道规划。连续垂直泊车的交接点
        # 可能离车位很远，由任务先保留平台进场段，再沿车位旁的车道对正。
        #
        # 异形斜列车位不能这样做：车位斜向伸入车道，按自车航向拉出的直线
        # 可能从车位矩形内部穿过（实测车道距车位中心只有 2.13 m），圆弧
        # 规划会判定无解。任务 23 自己的 `_build_lane_path` 会按斜列几何把
        # 车道放到期望距离（约 4.77 m），再交给反解规划，单项验证一直用它。
        lane_path = None
        lane_source = "起点航向直线"
        straight = None
        use_platform_approach = spec.package == "perpendicular_parking" and continuous
        if spec.package != "angled_parking" and not use_platform_approach:
            straight = getattr(scene, "_straight_lane_path", None)
        if straight is not None:
            max_lateral = getattr(settings, "max_lateral_m", 15.0)
            try:
                lane_path = straight(ego_xy, heading, target_hint, max_lateral)
            except (TypeError, ValueError, AttributeError):
                lane_path = None
        if lane_path is not None:
            log.info("元素 %s 泊车从 (%.2f, %.2f) 航向 %.1f° 建直线车道，"
                     "按倒车入库规划", ctx.element.name, ego_xy[0], ego_xy[1],
                     math.degrees(heading))
        else:
            build = scene._build_lane_path
            params = inspect.signature(build).parameters
            build_kwargs = {
                "static_data": ctx.static_data,
                "start": ego_xy,
                "ego_heading": heading,
                "target_xy": target_hint,
                "prefer_route": use_platform_approach,
            }
            for name in ("max_lateral_m", "min_lateral_m"):
                if hasattr(settings, name):
                    build_kwargs[name] = getattr(settings, name)
            if "target_slot" in params:
                build_kwargs["target_slot"] = target_slot_hint
            if "lane_width_m" in params:
                build_kwargs["lane_width_m"] = getattr(
                    settings, "lane_width_m", 3.5)
            build_kwargs = {name: value for name, value in build_kwargs.items()
                            if name in params}
            lane_path, lane_source = build(**build_kwargs)
            log.info("元素 %s 按任务车道算法建泊车接近车道：%s",
                     ctx.element.name, lane_source)
        log.info("元素 %s 泊车车道 %.2f m，目标 (%.2f, %.2f)",
                 ctx.element.name, float(getattr(lane_path, "length_m", 0.0)),
                 target_hint[0], target_hint[1])
        select = scene._select_target
        select_params = inspect.signature(select).parameters
        select_kwargs = {
            "settings": settings, "objects": objects, "lane_path": lane_path,
            "end_point": end_xy, "end_xy": end_xy, "ego_xy": ego_xy,
        }
        select_kwargs = {name: value for name, value in select_kwargs.items()
                         if name in select_params}
        target, _ = select(**select_kwargs)
        vehicles = tuple(obj for obj in objects
                         if getattr(obj, "kind", "") in ("vehicle", "static"))
        if spec.package == "perpendicular_parking":
            vehicles = tuple(obj for obj in objects if obj.kind != "slot")
        controller_cls = getattr(module, spec.controller)
        self.controller = None
        # 异形泊车优先执行平台下发的「含换向点」泊车路线，这与任务 23
        # 单项 runner 的行为一致；路线终点必须落在车位内且航向对齐，否则
        # 退回解析规划。连续场景的全局地图路线通常不满足该条件。
        if spec.package == "angled_parking":
            from ..tasks.angled_parking.slots import protected_road_edges

            vehicles = tuple(obj for obj in objects if obj.kind != "slot")
            edges = protected_road_edges(ctx.static_data, target)
            route_fn = getattr(scene, "_platform_parking_route", None)
            route_cls = getattr(scene, "RouteParkingController", None)
            if route_fn is not None and route_cls is not None:
                try:
                    route_path = route_fn(ctx.static_data, ego_xy, heading, target)
                    if route_path is not None:
                        self.controller = route_cls(
                            route_path, target, settings, objects=vehicles, road_edges=edges
                        )
                        log.info("元素 %s 使用平台泊车路线（%.2f m）执行入库",
                                 ctx.element.name, route_path.length_m)
                except (ValueError, ArithmeticError, TypeError, AttributeError) as exc:
                    log.warning("元素 %s 平台泊车路线不可用：%s", ctx.element.name, exc)
                    self.controller = None
        if self.controller is None:
            if spec.package == "angled_parking":
                try:
                    self.controller = controller_cls(lane_path, target, settings, objects=vehicles, road_edges=edges)
                except ValueError as arc_error:
                    fallback = scene._forward_align_route(lane_path, target, settings, objects=vehicles, road_edges=edges)
                    if fallback is None:
                        raise arc_error
                    self.controller = route_cls(fallback, target, settings, objects=vehicles, road_edges=edges)
                    log.info("元素 %s 采用前进对正后直线倒车轨迹", ctx.element.name)
            elif spec.package == "perpendicular_parking":
                edges = scene._opposite_road_edges(ctx.static_data, target)
                self.controller = controller_cls(lane_path, target, settings,
                                                 objects=vehicles, road_edges=edges)
            elif "objects" in inspect.signature(controller_cls).parameters:
                self.controller = controller_cls(lane_path, target, settings,
                                                 objects=vehicles)
            else:
                self.controller = controller_cls(lane_path, target, settings)
        self.settings = settings
        self.path = getattr(self.controller, "path", getattr(self.controller, "route", lane_path))
        if spec.package == "angled_parking":
            log.info("元素 %s 泊车计划：%s", ctx.element.name, self.controller.plan_summary())
        slot = getattr(target, "slot", target)
        yaw = getattr(slot, "yaw_rad", None)
        yaw_text = "?" if yaw is None else f"{math.degrees(float(yaw)):.1f}"
        log.info("元素 %s 泊车目标 (%s, %s) 航向 %s°，entry=%s，notes=%s",
                 ctx.element.name, getattr(slot, "x", "?"),
                 getattr(slot, "y", "?"), yaw_text,
                 getattr(self.controller, "entry", "?"),
                 getattr(self.controller, "notes", "?"))
        if spec.package == "perpendicular_parking" and self.controller.staging is not None:
            stage_x, stage_y = self.controller.stage_point
            log.info("元素 %s 倒车起点 (%.2f, %.2f)，车头 %.1f°，直退 %.2f m",
                     ctx.element.name, stage_x, stage_y,
                     math.degrees(self.controller.stage_heading), self.controller.staging.lead_m)

    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               message=None) -> Command:
        vehicle = _state_for(self.module, state)
        gear_echo = None
        if self.spec.package == "perpendicular_parking" and message is not None:
            ego = getattr(message, "main_vehicle", None)
            raw_gear = getattr(ego, "gear", None)
            gear_echo = None if raw_gear is None else _gear_text(raw_gear)
            objects = (self.scene._objects(message, _ego_id(message))
                       if getattr(message, "obstacles", None) is not None else None)
            control = self.controller.update(vehicle, elapsed_s, step_s,
                                             objects=objects, gear_echo=gear_echo,
                                             brake_echo=getattr(ego, "brake", None),
                                             throttle_echo=getattr(ego, "throttle", None))
        elif self.spec.package == "angled_parking" and message is not None:
            ego = getattr(message, "main_vehicle", None)
            raw_gear = getattr(ego, "gear", None)
            gear_echo = ({"D": "drive", "R": "reverse", "N": "neutral", "P": "parking"}[_gear_text(raw_gear)]
                         if raw_gear is not None else None)
            objects = (self.scene._objects(message, _ego_id(message))
                       if getattr(message, "obstacles", None) is not None else None)
            control = self.controller.update(vehicle, elapsed_s, step_s, objects=objects, gear_echo=gear_echo,
                                             steering_echo=getattr(ego, "steering", None))
        elif self.spec.package == "parallel_parking" and message is not None:
            ego = getattr(message, "main_vehicle", None)
            raw_gear = getattr(ego, "gear", None)
            gear_echo = None if raw_gear is None else _gear_text(raw_gear)
            objects = (self.scene._objects(message, _ego_id(message))
                       if self.controller.check_swept_path and getattr(message, "obstacles", None) is not None else None)
            control = self.controller.update(vehicle, elapsed_s, step_s, objects=objects, gear_echo=gear_echo,
                                             brake_echo=getattr(ego, "brake", None),
                                             throttle_echo=getattr(ego, "throttle", None))
        else:
            control = self.controller.update(vehicle, elapsed_s, step_s)
        command = _normalize_control(control, self.module)
        if command.gear == "P" and gear_echo == "P":
            command.brake = 0.0
        self.remaining_m = command.remaining_m
        return command


class SlopeParkingAdapter(ElementAdapter):
    """24 斜坡泊车：构建坡道接近车道与车位后调用 ParkingController。"""

    WHEELBASE_M = 2.70
    MAX_WHEEL_ANGLE_RAD = 0.70
    #: 任务 24 控制器沿用「正=左」的内部约定，MetaCar 控制接口的正转向
    #: 实际是右转。连续场景实测：自车在车道中心线西侧时控制器输出正转向
    #: （内部想向左修正），平台却继续向西偏，5 s 内横向偏差从 0 增到
    #: 0.76 m 并触发“车辆横向偏离路线”。适配器统一取反后再下发。
    STEERING_SIGN = -1.0

    def __init__(self, spec: TaskSpec, ctx: AdapterContext):
        from types import SimpleNamespace

        self.spec = spec
        self.name = ctx.element.name
        module = load_module(spec, "controller")
        scene = load_module(spec, "scene")
        planner = load_module(spec, "planner")
        longitudinal = load_module(spec, "longitudinal")
        self.module, self.scene, self.planner = module, scene, planner
        self.longitudinal = longitudinal
        settings_cls = getattr(module, spec.settings)
        settings = settings_cls()
        self.cruise_speed_kmh = _parking_cruise(settings, ctx.extra.get("cruise_speed_kmh"))
        settings = _apply_speed(settings, self.cruise_speed_kmh)
        self.settings = settings
        start_xy = ctx.extra.get("start_xy", (state_xy(ctx)))
        heading = ctx.extra.get("heading_rad", 0.0)
        start = planner.Pose(start_xy[0], start_xy[1], heading)
        car = planner.Car(ctx.car.length, ctx.car.width,
                          self.WHEELBASE_M, self.MAX_WHEEL_ANGLE_RAD,
                          rear_axle_offset=self.WHEELBASE_M / 2)
        self.car = car
        start_point = SimpleNamespace(x=ctx.element.start[0], y=ctx.element.start[1],
                                      z=ctx.element.start_z)
        end_point = SimpleNamespace(x=ctx.element.end[0], y=ctx.element.end[1],
                                    z=ctx.element.end_z)
        scene_grade = scene._grade(start_point, end_point)
        slots, obstacles = scene._objects(ctx.message)
        lanes = scene._lane_candidates(ctx.static_data, start, scene_grade)
        if not lanes:
            raise ValueError("没有包含高程与边界的可用接近车道")
        plan = planner.make_plan(start, car, lanes, slots, obstacles,
                                 ctx.element.end)
        controller_cls = getattr(module, spec.controller)
        self.controller = controller_cls(plan, car, settings, hill_start=ctx.extra.get("hill_start"))
        self.path = plan.approach.path
        self.remaining_m = float(getattr(self.controller, "remaining", float("inf")))
        stop_point = plan.approach.points[-1]
        log.info("元素 %s 斜坡泊车：车道 %s，车位 #%s，停位点 (%.2f, %.2f)，"
                 "倒车预检 %.2f m，初始坡度梯度 (%+.4f, %+.4f)",
                 ctx.element.name, plan.lane.path.name,
                 plan.slot.id, stop_point.x, stop_point.y,
                 plan.reverse_preview.length, *plan.lane.gradient)

    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               message=None) -> Command:
        gear = self.module_gear(state, message)
        sample = self.longitudinal.Sample(
            elapsed_s, state.x, state.y, state.z, state.yaw_rad,
            state.longitudinal_speed, state.speed_mps, gear,
            throttle_echo=getattr(getattr(message, "main_vehicle", None), "throttle", None),
        )
        _, obstacles = self.scene._objects(message)
        if not obstacles:
            obstacles = ()
        control = self.controller.update(sample, obstacles)
        pedals = control.pedals
        drive_phase = getattr(pedals, "phase", "")
        if drive_phase != getattr(self, "_last_drive_phase", None):
            self._last_drive_phase = drive_phase
            drive = getattr(self.controller, "drive", None)
            if drive is not None:
                log.info("斜坡纵向阶段 %s | 估计坡角 %+.2f° | 反向位移 %.3f m",
                         drive_phase, math.degrees(drive.grade_rad), drive.rollback_m)
        command = Command(
            throttle=float(pedals.throttle),
            brake=float(pedals.brake),
            steering=self.STEERING_SIGN * float(control.steering),
            gear=_gear_text(pedals.gear),
            phase=f"{control.phase}/{getattr(pedals, 'phase', '')}",
            remaining_m=float(control.remaining_m),
            target_speed_mps=float(control.target_mps),
            done=bool(getattr(self.controller, "completed", False)),
        )
        self.remaining_m = command.remaining_m
        return command

    def module_gear(self, state: VehicleState, message=None):
        """优先使用平台挡位回显，缺失时才用带符号车速推断。

        连续场景的 GNSS 位姿速度投影会来回跳变；若用它的正负号推断挡位，
        前进中可能偶尔被判成 R，控制器随即报「行驶中挡位异常，锁定制动」。
        平台主车挡位回显才是换挡确认的正确依据。
        """
        raw = getattr(getattr(message, "main_vehicle", None), "gear", None)
        name = str(getattr(raw, "name", raw)).upper()
        value = str(getattr(raw, "value", "")).upper()
        text = f"{name} {value}"
        gears = self.longitudinal.Gear
        # MetaCar GearMode：0=N、1=D、2=R、3=P；也兼容名称/字符形式。
        if ("PARK" in text or name in ("P", "PARKING", "3")
                or value in ("P", "PARKING", "3")):
            return gears.P
        if ("REVERSE" in text or name in ("R", "REV", "2")
                or value in ("R", "REVERSE", "2")):
            return gears.R
        if ("NEUTRAL" in text or name in ("N", "NEUTRAL", "0")
                or value in ("N", "NEUTRAL", "0")):
            return gears.N
        if ("DRIVE" in text or name in ("D", "DRIVE", "1")
                or value in ("D", "DRIVE", "1")):
            return gears.D
        if state.signed_speed_mps < -1e-4:
            return gears.R
        return gears.D


class GreenNoEntryAdapter(ElementAdapter):
    """25 绿灯禁行：路口范围 + 信号灯 + 交通参与者。"""

    FALLBACK_INTERSECTION_M = 22.0

    def __init__(self, spec: TaskSpec, ctx: AdapterContext):
        self.spec = spec
        self.name = ctx.element.name
        module = load_module(spec, "controller")
        scene = load_module(spec, "scene")
        self.module, self.scene = module, scene
        settings_cls = getattr(module, spec.settings)
        settings = settings_cls()
        self.cruise_speed_kmh = ctx.extra.get("cruise_speed_kmh")
        settings = _apply_speed(settings, self.cruise_speed_kmh)
        settings = _apply_curve_lateral_accel(settings, spec, ctx.extra.get("curve_lateral_accel_mps2"))
        settings = _apply_endpoint_policy(settings, spec, self.cruise_speed_kmh)
        self.settings = settings
        self.path = _build_path(module, ctx)
        roads = getattr(ctx.static_data, "roads", ()) or ()
        if roads:
            self.path = prepare_road_reference(
                self.path, roads, getattr(ctx.car, "width", None) or 2.18,
                getattr(ctx.car, "length", None) or 4.81,
                check_local_curvature=True,
            )
        self.junction = scene._junction_for(
            self.path, roads, ctx.message,
            self.FALLBACK_INTERSECTION_M,
        )
        controller_cls = getattr(module, spec.controller)
        self.controller = controller_cls(
            self.path, self.junction.stop_line, self.junction.exit_line, settings
        )
        self.speed_breaker = _speed_cap_for(self.controller, self.controller.drive, spec, ctx)
        log.info("元素 %s 绿灯禁行：停止线 %.2f m（%s），出口 %.2f m（%s）",
                 ctx.element.name, self.junction.stop_line,
                 self.junction.stop_source, self.junction.exit_line,
                 self.junction.exit_source)

    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               message=None) -> Command:
        car = self.module.Car(
            state.x, state.y, state.yaw_rad, state.speed_mps,
            state.length_m, state.width_m,
            _green_gear(self.module, message), self._brake_feedback(message),
        )
        traffic = self.scene._traffic(message) if message is not None else ()
        signal = self.scene._signal_for(message, self.path, self.junction) \
            if message is not None else self.module.Signal()
        control = self.controller.update(car, traffic, signal, elapsed_s, step_s)
        command = _normalize_control(control, self.module)
        station = float(getattr(self.controller, "station", 0.0) or 0.0)
        command.remaining_m = max(0.0, self.path.length_m - station)
        command.target_speed_mps = float(control.target_mps)
        command.done = bool(control.finished)
        self.remaining_m = command.remaining_m
        # 车尾完全离开路口才允许恢复巡航。信号、等待、跟车制动均优先。
        if (control.entered and station - car.length / 2 >= self.junction.exit_line
                and not control.holding and control.conflict_id is None
                and control.phase == "驶向终点" and command.throttle > 0.0):
            return _apply_speed_cap(self.speed_breaker, command, state, elapsed_s, step_s,
                                    getattr(message, "main_vehicle", None))
        if self.speed_breaker is not None:
            self.speed_breaker.cancel()
        return command

    def _brake_feedback(self, message) -> float:
        ego = getattr(message, "main_vehicle", None) if message is not None else None
        try:
            return float(getattr(ego, "brake", 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0


class MergeAdapter(ElementAdapter):
    """26 车辆汇入：从地图/推荐轨迹构建汇入计划并跟踪。"""

    def __init__(self, spec: TaskSpec, ctx: AdapterContext):
        self.spec = spec
        self.name = ctx.element.name
        module = load_module(spec, "controller")
        scene = load_module(spec, "scene")
        planning = load_module(spec, "planning")
        self.module, self.scene, self.planning = module, scene, planning
        settings_cls = getattr(module, spec.settings)
        settings = settings_cls()
        self.cruise_speed_kmh = ctx.extra.get("cruise_speed_kmh")
        settings = _apply_speed(settings, self.cruise_speed_kmh)
        settings = _apply_curve_lateral_accel(settings, spec, ctx.extra.get("curve_lateral_accel_mps2"))
        settings = _apply_endpoint_policy(settings, spec, self.cruise_speed_kmh)
        self.settings = settings
        origin = ctx.extra.get("start_xy", ctx.element.start)
        plan = planning.build_plan(
            getattr(ctx.static_data, "roads", ()),
            getattr(ctx.static_data, "route", ()),
            getattr(ctx.message, "trajectory", ()) if ctx.message is not None else (),
            origin, ctx.element.end, ctx.car.length, ctx.car.width,
        )
        self.plan = plan
        self.controller = getattr(module, spec.controller)(plan, settings)
        self.speed_breaker = _speed_cap_for(self.controller, self.controller.pedals, spec, ctx)
        log.info("元素 %s 车辆汇入：路径 %s，车道 %s→%s，长度 %.2f m，"
                 "汇入区 %.2f–%.2f m", ctx.element.name, plan.source,
                 plan.start_lane, plan.end_lane, plan.path.length_m,
                 plan.merge_start_m, plan.merge_end_m)

    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               message=None) -> Command:
        ego = getattr(message, "main_vehicle", None)
        raw_gear = getattr(ego, "gear", None)
        drive_confirmed = (
            raw_gear is None or str(getattr(raw_gear, "name", raw_gear)).upper() in ("D", "DRIVE")
        )
        car = self.module.Car(
            state.x, state.y, state.yaw_rad, state.speed_mps,
            state.length_m, state.width_m, drive_confirmed=drive_confirmed,
            brake_feedback=float(getattr(ego, "brake", 0.0) or 0.0),
            throttle_feedback=getattr(ego, "throttle", None),
        )
        obstacles = self.scene._obstacles(message) if message is not None else ()
        control = self.controller.update(car, obstacles, elapsed_s, step_s)
        command = _normalize_control(control, self.module)
        station = getattr(self.controller, "station", None) or 0.0
        command.remaining_m = max(0.0, self.plan.path.length_m - float(station))
        command.done = bool(getattr(self.controller, "finished", False))
        command = _apply_speed_cap(
            self.speed_breaker, command, state, elapsed_s, step_s, ego,
        )
        self.remaining_m = command.remaining_m
        return command


class RouteFallbackAdapter(ElementAdapter):
    """未接入元素/加载失败时的通用路线跟随，复用任务 27 算法。"""

    def __init__(self, ctx: AdapterContext):
        spec = get_spec("车辆切出")
        if spec is None:
            raise ValueError("缺少通用路线跟随任务 27")
        self.name = f"{ctx.element.name}（通用路线跟随）"
        self.reason = ctx.extra.get("fallback_reason", "未接入适配器")
        module = load_module(spec, "controller")
        self.module = module
        path = _build_path(module, ctx)
        settings = getattr(module, spec.settings)()
        self.cruise_speed_kmh = ctx.extra.get("cruise_speed_kmh")
        settings = _apply_speed(settings, self.cruise_speed_kmh)
        settings = _apply_endpoint_policy(settings, spec, self.cruise_speed_kmh)
        self.controller = getattr(module, spec.controller)(path, settings)
        self.path = path

    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               message=None) -> Command:
        control = self.controller.update(state, elapsed_s, step_s)
        command = _normalize_control(control, self.module)
        self.remaining_m = command.remaining_m
        return command


class HoldAdapter(ElementAdapter):
    """最后的降级层：连通用路线跟随都无法建立时，原地制动等待平台处理。"""

    def __init__(self, ctx: AdapterContext, reason: str) -> None:
        self.name = f"{ctx.element.name}（制动保持）"
        self.reason = reason
        self.remaining_m = float("inf")
        self.hold = ParkHold(0.15, 0.05, 0.5)
        self.brake = 0.0

    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               message=None) -> Command:
        ego = getattr(message, "main_vehicle", None)
        gear = getattr(ego, "gear", None)
        echo = _gear_text(gear) if gear is not None else None
        speed = abs(state.speed_mps)
        if echo == "P":
            return Command(brake=0.0, gear="P", phase="制动保持/驻车")
        if speed > self.hold.enter_speed_mps:
            self.hold.update(position=(state.x, state.y), speed=speed, accel=0.0,
                             elapsed_s=elapsed_s, step_s=step_s, gear_echo=echo,
                             in_target=False, previous_brake=self.brake)
            self.brake = min(0.35, 0.45 * speed, self.brake + 0.80 * step_s)
            return Command(brake=self.brake, gear=echo or "D", phase="制动保持/减速")
        self.brake, phase = self.hold.update(
            position=(state.x, state.y), speed=speed, accel=0.0, elapsed_s=elapsed_s,
            step_s=step_s, gear_echo=echo, in_target=True, previous_brake=self.brake,
        )
        return Command(brake=self.brake, gear="P" if self.hold.parking else echo or "D",
                       phase=f"制动保持/{phase}")


class ParkingApproachAdapter(ElementAdapter):
    """连续场景中先沿平台路线到车位附近，再交给对应泊车控制器。"""

    def __init__(self, spec: TaskSpec, ctx: AdapterContext):
        self.spec, self.ctx = spec, ctx
        self.name = ctx.element.name
        self.scene = load_module(spec, "scene")
        self.cruise_speed_kmh = ctx.extra.get("cruise_speed_kmh")
        start = tuple(ctx.extra.get("start_xy", ctx.element.start))
        heading = ctx.extra.get("heading_rad", 0.0)
        self.route, self.stage_station_m, self.path = self._approach_paths(start, heading)

        ingress_spec = get_spec("车辆切出")
        self.module = load_module(ingress_spec, "controller")
        settings = getattr(self.module, ingress_spec.settings)()
        settings = _apply_speed(settings, self.cruise_speed_kmh)
        settings = replace(settings, finish_speed_mps=0.0)
        self.driver = getattr(self.module, ingress_spec.controller)(self.path, settings)
        if spec.package == "parallel_parking":
            self.driver.tracker = load_module(spec, "drive").ParallelIngressTracker()
            vehicle = getattr(ctx.message, "main_vehicle", None)
            self.driver.steering = float(getattr(vehicle, "steering", 0.0) or 0.0)
        self.native = None
        self.parallel_preview = None
        self.preview_station = None
        self.remaining_m = self.path.length_m
        self.still_since = None
        self.still_position = None
        self.handoff_attempts = 0
        self.next_handoff_attempt_s = 0.0
        self.failure = None
        self.brake = 0.0
        self.park_hold = ParkHold(0.15, 0.05, 0.5)
        stage_x, stage_y = self.path.points[-1]
        log.info("元素 %s 沿平台路线进场 %.1f m，交接停车点 (%.2f, %.2f)",
                 self.name, self.path.length_m, stage_x, stage_y)

    def _approach_paths(self, start, heading):
        ctx = self.ctx
        # 平行泊车完整倒车搜索曾阻塞带速切换约 1 s。进场只建接近路线，近车位再按实测位姿规划。
        preflight = self.spec.package != "parallel_parking"
        candidates = (("平台路线", getattr(ctx.static_data, "route", ()) or ctx.route),
                      ("推荐轨迹", _trajectory(ctx)))
        errors = []
        for source, points in candidates:
            if not points:
                continue
            try:
                route = geometry.PolylinePath(points, source)
                origin, goal = route.project(*start), route.project(*ctx.element.end)
                if goal.station_m < origin.station_m:
                    route = geometry.PolylinePath(reversed(route.points), source)
                    origin, goal = route.project(*start), route.project(*ctx.element.end)
                if (origin.distance_m > 4.0 or goal.distance_m > 8.0
                        or math.cos(origin.heading_rad - heading) < 0.5):
                    raise ValueError("与泊车元素起终点或交接航向不符")
                route = route.slice_stations_raw(origin.station_m, goal.station_m)
                for station in self._stage_candidates(route):
                    path = route.slice_stations_raw(0.0, station).simplify_collinear()
                    if path.max_abs_turn() >= math.radians(135.0):
                        continue
                    if preflight:
                        x, y, yaw = route.point_at(station)
                        expected = SimpleNamespace(x=x, y=y, yaw_rad=yaw)
                        try:
                            self._parking_adapter(expected, ctx.message, route, station)
                        except (ValueError, ArithmeticError) as exc:
                            log.info("元素 %s 交接点 (%.2f, %.2f) 泊车预检失败：%s",
                                     self.name, x, y, exc)
                            continue
                    path = path.fillet_corners(5.0)
                    if self.spec.package == "parallel_parking":
                        path = parking_transition(
                            path, getattr(ctx.static_data, "roads", ()) or (),
                            getattr(ctx.car, "width", None) or 2.18,
                            getattr(ctx.car, "length", None) or 4.81,
                            (*start, heading, 0.0), arriving=False,
                        )
                    return route, station, path
                raise ValueError("车位前没有通过路线与泊车预检的交接点")
            except (ValueError, TypeError, AttributeError) as exc:
                errors.append(f"{source}：{exc}")
        raise ValueError("；".join(errors) or "平台未提供泊车进场路线")

    def _stage_candidates(self, route):
        target_x, target_y = self.ctx.element.end
        lateral_limit = 12.0 if self.spec.package == "angled_parking" else 6.0
        planner = load_module(self.spec, "planner") if self.spec.kind == "slope" else None
        margins = (18.0, 14.0, 22.0, 10.0, 26.0, 8.0, 32.0, 40.0)
        if self.spec.package == "parallel_parking":
            # 平台路线可能斜穿接近车道，短直段落在两个默认采样点之间。
            margins += tuple(sorted((i / 2 for i in range(16, 81) if i / 2 not in margins),
                                    key=lambda m: abs(m - 18.0)))
        for margin in margins:
            station = route.length_m - margin
            if station < 6.0:
                continue
            x, y, heading = route.point_at(station)
            before = route.point_at(station - 2.0)[2]
            after = route.point_at(station + 2.0)[2]
            if abs(math.remainder(after - before, math.tau)) > 0.15:
                continue
            dx, dy = target_x - x, target_y - y
            along = dx * math.cos(heading) + dy * math.sin(heading)
            lateral = -dx * math.sin(heading) + dy * math.cos(heading)
            if along < 4.0 or not 1.0 <= abs(lateral) < lateral_limit:
                continue
            if planner is not None:
                lanes = self.scene._lane_candidates(self.ctx.static_data,
                                                   planner.Pose(x, y, heading))
                if not any(lane.path.project(target_x, target_y).distance_m < 6.0
                           and abs(math.remainder(
                               lane.path.project(x, y).heading_rad - heading, math.tau,
                           )) < 0.35 for lane in lanes):
                    continue
            yield station

    def _parking_adapter(self, state, message, route, station, *, observed=None) -> ElementAdapter:
        # 平行和异形泊车只看当前元素的局部路线。斜坡任务保留原始高程和道路边界。
        static = self.ctx.static_data
        if self.spec.kind != "slope":
            route = route.slice_stations_raw(station, route.length_m)
            static = SimpleNamespace(
                roads=getattr(static, "roads", ()),
                sub_scenes=getattr(static, "sub_scenes", ()),
                route=tuple(SimpleNamespace(x=x, y=y) for x, y in route.points),
            )
        local_ctx = replace(
            self.ctx, static_data=static, message=message,
            extra={**self.ctx.extra, "start_xy": (state.x, state.y), "heading_rad": state.yaw_rad},
        )
        if self.spec.kind == "slope":
            return SlopeParkingAdapter(self.spec, local_ctx)
        return ParkingAdapter(self.spec, local_ctx, observed=observed)

    def _start_parallel_preview(self, station, pose, objects):
        # 不在规划线程读取实时 SDK 帧。进场时只允许一个搜索任务。
        self.preview_station = station
        route_s = self.route.project(pose.x, pose.y, self.stage_station_m).station_m
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="parking")
        self.parallel_preview = pool.submit(self._parking_adapter, pose, None, self.route,
                                            route_s, observed=tuple(objects))
        pool.shutdown(wait=False)

    def _preview_parallel(self, state, message, projection):
        """车位可见后从前方车道预演摆车。实际交接时复核车姿、车位及障碍物。"""
        speed = abs(state.speed_mps)
        remaining = self.path.length_m - projection.station_m
        if self.parallel_preview is None and (self.preview_station is not None
                or not 0.65 < speed <= 4.6 or not 1.5 < remaining <= 18.0):
            return None
        objects = (tuple(self.scene._objects(message, _ego_id(message)))
                   if getattr(message, "obstacles", None) else ())
        slot = min((obj for obj in objects if obj.kind == "slot"),
                   key=lambda obj: math.dist((obj.x, obj.y), self.ctx.element.end), default=None)
        if slot is None or math.dist((slot.x, slot.y), self.ctx.element.end) > 2.0:
            # 目标消失时不能接入过期路线，也不能让已结束的搜索一直占着停稳交接入口。
            pending = self.parallel_preview
            if pending is not None and (pending.cancel() or pending.done()):
                self.parallel_preview = self.preview_station = None
            return None
        if self.parallel_preview is None:
            station = projection.station_m + min(1.6 * speed, remaining - 0.8)
            x, y, yaw = self.path.point_at(station)
            axis = slot.yaw_rad + (math.pi / 2 if slot.width_m > slot.length_m else 0.0)
            lateral = abs((x - slot.x) * math.sin(axis) - (y - slot.y) * math.cos(axis))
            if lateral < 5.0:
                # 普通车道不宜过早向路沿横移。保留约一个车长的进场线作为交接余量。
                station = max(station, self.path.length_m - max(state.length_m, 1.6 * speed))
                x, y, yaw = self.path.point_at(station)
            if abs(math.remainder(yaw - axis, math.pi)) > 0.14:
                return None
            pose = SimpleNamespace(x=x, y=y, yaw_rad=yaw)
            self._start_parallel_preview(station, pose, objects)
            return None
        if not self.parallel_preview.done():
            return None
        # 静止时定位有厘米级抖动，仍由下方的车姿与扫掠检查决定能否接入。
        tolerance = 0.10 if speed <= 0.05 else 1e-6
        if projection.station_m + tolerance < self.preview_station:
            if speed <= 0.05 and remaining <= 4.8:
                self.parallel_preview = None  # 未到预定交接点就停下，改用实际停车点
            return None
        future, self.parallel_preview = self.parallel_preview, None
        try:
            native = future.result()
        except Exception as exc:
            log.warning("平行泊车预规划未采用，继续沿进场线行驶：%s", exc)
            return None
        controller = native.controller
        ref = controller.path.project(state.x, state.y)
        planned = controller.slot.slot
        # 计算期间车辆、车位和障碍都可能变化，重新检查到摆车点的整段车身扫掠。
        if (math.dist(controller.center, (slot.x, slot.y)) > 0.15
                or planned.id != slot.id or abs(math.remainder(planned.yaw_rad - slot.yaw_rad, math.pi)) > 0.05
                or abs(planned.length_m - slot.length_m) > 0.10 or abs(planned.width_m - slot.width_m) > 0.10
                or ref.distance_m > 0.25
                or abs(math.remainder(ref.heading_rad - state.yaw_rad, math.tau)) > 0.08
                or not controller.approach_clear(state, ref.station_m, objects)):
            log.info("平行泊车预规划与实车位姿或环境不符，保留原进场线")
            return None
        controller.prepare_rolling_approach(speed, self.driver.tracker.pedal, self.driver.steering)
        log.info("平行泊车提前接入摆车路线，车速 %.1f km/h，距倒车点 %.1f m",
                 3.6 * speed, controller.stage_station_m - ref.station_m)
        return native

    def _path_blocked(self, station, state, message) -> bool:
        if not getattr(message, "obstacles", None):
            return False
        if self.spec.kind == "slope":
            _, objects = self.scene._objects(message)
            boxes = [(obj.x, obj.y, obj.yaw, obj.length, obj.width) for obj in objects]
        else:
            objects = self.scene._objects(message, _ego_id(message))
            boxes = [(obj.x, obj.y, obj.yaw_rad, obj.length_m, obj.width_m)
                     for obj in objects if obj.kind != "slot"]
        speed = abs(state.speed_mps)
        reach = min(self.path.length_m - station, 1.0 + 0.3 * speed + speed**2 / 3.0)
        samples = max(1, math.ceil(reach / 0.4))
        for i in range(samples + 1):
            x, y, yaw = self.path.point_at(station + reach * i / samples)
            if any(geometry.obb_overlap(x, y, yaw, state.length_m + 0.20,
                                        state.width_m + 0.20, *box) for box in boxes):
                return True
        return False

    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               message=None) -> Command:
        if message is None:
            message = self.ctx.message
        if self.native is not None:
            command = self.native.update(state, elapsed_s, step_s, message)
            self.remaining_m = command.remaining_m
            return command

        gear = getattr(getattr(message, "main_vehicle", None), "gear", None)
        gear_echo = _gear_text(gear) if gear is not None else None
        speed = abs(state.speed_mps)
        if self.failure is not None:
            if speed > self.park_hold.enter_speed_mps and not self.park_hold.parking:
                self.brake = min(0.18, self.brake + 0.55 * step_s)
                return Command(brake=self.brake, gear=gear_echo or "D", phase=self.failure)
            brake, _ = self.park_hold.update(
                position=(state.x, state.y), speed=speed, accel=0.0, elapsed_s=elapsed_s,
                step_s=step_s, gear_echo=gear_echo, in_target=True, previous_brake=self.brake,
            )
            return Command(brake=brake, gear="P" if self.park_hold.parking else "D", phase=self.failure)

        projection = self.path.project(state.x, state.y, self.driver.last_station)
        self.remaining_m = remaining = self.path.length_m - projection.station_m
        if gear_echo not in (None, "D"):
            requested_gear = gear_echo
            if gear_echo == "P":
                self.brake = 0.0
                if speed <= 0.05:
                    requested_gear = "D"
            elif speed > 0.05:
                self.brake = min(0.18, self.brake + 0.55 * step_s)
            else:
                self.brake = max(0.0, min(0.06, self.brake - step_s))
                if self.brake == 0.0:
                    requested_gear = "D"
            return Command(brake=self.brake, gear=requested_gear,
                           phase="泊车进场等待前进挡", remaining_m=remaining)

        end_x, end_y, heading = self.path.point_at(self.path.length_m)
        if self._path_blocked(projection.station_m, state, message):
            self.still_since = self.still_position = None
            self.brake = min(0.18 if speed > 0.05 else 0.05, self.brake + 0.55 * step_s)
            self.driver.tracker.hold(self.brake, speed, step_s, fixed=True)
            return Command(brake=self.brake, phase="泊车进场让行", remaining_m=remaining)
        if self.spec.package == "parallel_parking":
            self.native = self._preview_parallel(state, message, projection)
            if self.native is not None:
                return self.update(state, elapsed_s, step_s, message)
        # 车位很晚才出现或预规划未通过复核时，从真实位姿异步重算，继续按剩余距离调速。
        vehicle = getattr(message, "main_vehicle", None)
        # 滑停在交接区外也可从实车位姿重算。同一停车点只尝试一次，避免反复清掉起步探测。
        stopped_short = (speed <= 0.05 and remaining > 0.55
                         and (self.preview_station is None
                              or abs(projection.station_m - self.preview_station) > 0.25))
        if (self.spec.package == "parallel_parking" and self.parallel_preview is None
                and 0.15 * speed + speed**2 / 3.0 < remaining <= 4.8
                and (stopped_short or 0.2 <= speed <= 0.65) and projection.distance_m <= 0.45
                and elapsed_s >= self.next_handoff_attempt_s
                and abs(math.remainder(state.yaw_rad - projection.heading_rad, math.tau)) <= 0.14
                and any(obj.kind == "slot"
                        and math.dist((obj.x, obj.y), self.ctx.element.end) <= 2.0
                        for obj in self.scene._objects(message, _ego_id(message)))):
            pedals_active = (self.brake > 0.0 or self.driver.tracker.pedal != 0.0
                             or getattr(vehicle, "brake", None) or getattr(vehicle, "throttle", None))
            if not stopped_short and pedals_active:
                self.brake = 0.0
                self.driver.tracker.resync(0.0, speed)
                return Command(brake=0.0, steering=self.driver.steering, phase="泊车交接等待松踏板",
                               remaining_m=remaining, target_speed_mps=speed)
            self._start_parallel_preview(projection.station_m, state,
                                         self.scene._objects(message, _ego_id(message)))
            if stopped_short:
                log.info("平行泊车提前滑停，距原交接点 %.2f m，从实际停车点重算", remaining)
            self.next_handoff_attempt_s = elapsed_s + 0.6
        pose_tolerance = 0.75 if self.spec.package in ("angled_parking", "slope_parking") else 0.55
        if (math.hypot(state.x - end_x, state.y - end_y) <= pose_tolerance and speed <= 0.05
                and abs(math.remainder(state.yaw_rad - heading, math.tau)) <= 0.13):
            position = (state.x, state.y)
            if self.still_since is None or math.dist(position, self.still_position) > 0.03:
                self.still_since, self.still_position = elapsed_s, position
            if (elapsed_s - self.still_since >= 0.15 and elapsed_s >= self.next_handoff_attempt_s
                    and self.parallel_preview is None):
                try:
                    self.native = self._parking_adapter(state, message, self.route, self.stage_station_m)
                    log.info("元素 %s 到达泊车交接点，启用 %s",
                             self.name, type(self.native).__name__)
                except ValueError as exc:
                    self.handoff_attempts += 1
                    if self.spec.package != "parallel_parking" and self.handoff_attempts < 3:
                        self.next_handoff_attempt_s = elapsed_s + 0.75
                        log.info("元素 %s 停稳后再次尝试泊车规划：%s", self.name, exc)
                    else:
                        self.failure = "泊车交接失败，已制动"
                        log.warning("元素 %s 泊车交接失败：%s", self.name, exc)
                except (TypeError, AttributeError, RuntimeError) as exc:
                    self.failure = "泊车交接数据异常，已制动"
                    log.warning("元素 %s 泊车交接数据异常：%s", self.name, exc)
            self.brake = 0.06 if self.spec.kind == "slope" else 0.035
            phase = self.failure or ("泊车交接等待重试" if self.handoff_attempts and self.native is None
                                     else "泊车进场停稳")
            return Command(brake=self.brake, phase=phase, remaining_m=remaining)
        self.still_since = self.still_position = None

        overshoot = ((state.x - end_x) * math.cos(heading)
                     + (state.y - end_y) * math.sin(heading))
        if projection.distance_m > 2.5 or (remaining < 0.05 and overshoot > 0.6):
            self.failure = "偏离泊车进场路线，已制动"
            self.brake = min(0.18, self.brake + 0.55 * step_s)
            return Command(brake=self.brake, phase=self.failure, remaining_m=remaining)
        if self.spec.package == "parallel_parking":
            control = self.driver.update(
                state, elapsed_s, step_s, gear_echo=gear_echo,
                throttle_echo=getattr(vehicle, "throttle", None), brake_echo=getattr(vehicle, "brake", None),
            )
        else:
            control = self.driver.update(state, elapsed_s, step_s)
        command = _normalize_control(control, self.module)
        self.brake = command.brake
        command.phase = f"泊车进场/{command.phase}"
        return command


def build_adapter(spec: TaskSpec | None, ctx: AdapterContext) -> ElementAdapter:
    """构建元素适配器；失败时退回任务 27 的路线跟随。"""
    if spec is not None:
        try:
            count = len(getattr(ctx.static_data, "sub_scenes", ()) or ())
            continuous = count > 1 or (count == 0 and ctx.element.index > 0)
            if continuous and spec.package in ("parallel_parking", "angled_parking", "slope_parking"):
                start = ctx.extra.get("start_xy", ctx.element.start)
                native = SlopeParkingAdapter if spec.kind == "slope" else ParkingAdapter
                if math.dist(start, ctx.element.end) > 45.0:
                    try:
                        return ParkingApproachAdapter(spec, ctx)
                    except ValueError as approach_error:
                        if spec.package == "parallel_parking":
                            raise
                        try:
                            return native(spec, ctx)
                        except ValueError as native_error:
                            raise ValueError(f"泊车进场失败：{approach_error}；直接规划失败：{native_error}") from native_error
                try:
                    return native(spec, ctx)
                except ValueError as exc:
                    log.info("元素 %s 将先沿平台路线进场：%s", ctx.element.name, exc)
                    return ParkingApproachAdapter(spec, ctx)
            if spec.kind == "hill":
                return HillParkingAdapter(spec, ctx)
            if spec.kind == "parking":
                return ParkingAdapter(spec, ctx)
            if spec.kind == "slope":
                return SlopeParkingAdapter(spec, ctx)
            if spec.kind == "green":
                return GreenNoEntryAdapter(spec, ctx)
            if spec.kind == "merge":
                return MergeAdapter(spec, ctx)
            return TaskControllerAdapter(spec, ctx)
        except (ImportError, ValueError, TypeError, AttributeError,
                OSError, RuntimeError, ArithmeticError) as exc:
            ctx.extra["fallback_reason"] = f"{spec.names[0]} 适配失败：{exc}"
            if spec.kind in ("parking", "slope"):
                # 泊车/斜坡的通用路线通常直接穿过车位或旁边停放的车辆。
                # 适配失败时不能退回路线跟随，否则会把车开进车位撞车；
                # 原地制动等待平台处理，至少保住碰撞分。
                log.error("元素 %s 泊车适配失败，改为原地制动：%s",
                          ctx.element.name, exc)
                return HoldAdapter(ctx, ctx.extra["fallback_reason"])
    else:
        ctx.extra.setdefault("fallback_reason", "平台未提供该场景元素的任务适配器")
    try:
        return RouteFallbackAdapter(ctx)
    except (ImportError, ValueError, TypeError, AttributeError,
            OSError, RuntimeError) as exc:
        # 最后兜底：场景不能因为一个元素没有可用算法就退出主循环。
        log.exception("元素 %s 无法建立通用路线跟随，改为制动保持：%s",
                      ctx.element.name, exc)
        return HoldAdapter(ctx, f"通用路线跟随失败：{exc}")


def state_xy(ctx: AdapterContext) -> tuple[float, float]:
    """适配器构造阶段可用的主车位置；缺省退回元素起点。"""
    start = ctx.extra.get("start_xy")
    return tuple(start) if start is not None else ctx.element.start
