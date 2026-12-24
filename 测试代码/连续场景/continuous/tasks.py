"""连续场景中的任务注册表和现有任务算法适配器。

每个场景元素按 ``scene_status.sub_scene_name`` 查表，加载对应任务目录里
已经验证过的 controller/settings，并用当前元素起终点从共享路线裁剪出参考
路径。适配器只复用各任务的算法，不复制其 ``main``/``metacar_runner`` 的
主循环；连续场景只有一个 ``SceneAPI.main_loop``。

未接入或加载失败的元素会退回到任务 27 的通用路线跟随算法，保证连续场景
不会因为单个元素缺少适配器而失去控制。
"""

from __future__ import annotations

import importlib
import inspect
import logging
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from .model import AdapterContext, Command, ElementAdapter, VehicleState

log = logging.getLogger(__name__)

TASK_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class TaskSpec:
    names: tuple[str, ...]
    directory: str
    package: str
    controller: str
    settings: str | None
    kind: str = "path"          # path / start_end / hill / parking / fallback
    time_limit_s: float = 200.0


_TASKS: tuple[TaskSpec, ...] = (
    TaskSpec(("车辆直行",), "01_车辆直行", "straight_drive",
             "StraightController", "DriveSettings", "start_end", 100.0),
    TaskSpec(("车辆停止",), "02_车辆停止", "stop_control",
             "StopController", "StopSettings", "start_end", 100.0),
    TaskSpec(("车辆跟随",), "03_车辆跟随", "follow_control",
             "FollowController", "FollowSettings", "start_end", 100.0),
    TaskSpec(("车辆紧急停止",), "04_车辆紧急停止", "emergency_stop",
             "EmergencyStopController", "EmergencyStopSettings", "start_end", 100.0),
    TaskSpec(("直角转弯",), "05_直角转弯", "right_turn",
             "RightTurnController", "TurnSettings", "path", 100.0),
    TaskSpec(("U型弯", "U 型弯"), "06_U型弯", "u_turn",
             "UTurnController", "UTurnSettings", "path", 100.0),
    TaskSpec(("连续转弯",), "07_连续转弯", "continuous_turn",
             "ContinuousTurnController", "ContinuousTurnSettings", "path", 100.0),
    TaskSpec(("环形转弯",), "08_环形转弯", "ring_turn",
             "RingTurnController", "RingTurnSettings", "path", 100.0),
    TaskSpec(("限速行驶",), "09_限速行驶", "speed_limit",
             "SpeedLimitController", "SpeedLimitSettings", "path", 200.0),
    TaskSpec(("匝道行驶",), "10_匝道行驶", "ramp_drive",
             "RampController", "RampSettings", "path", 200.0),
    TaskSpec(("车辆变道",), "11_车辆变道", "lane_change",
             "LaneChangeController", "LaneChangeSettings", "path", 200.0),
    TaskSpec(("辅路驶入驶出", "辅路驶入、驶出"), "12_辅路驶入驶出", "side_road",
             "SideRoadController", "SideRoadSettings", "path", 200.0),
    TaskSpec(("环岛驶入驶出", "环岛驶入、驶出"), "13_环岛驶入驶出", "roundabout",
             "RoundaboutController", "RoundaboutSettings", "path", 200.0),
    TaskSpec(("左侧车道超车",), "14_左侧车道超车", "overtake",
             "OvertakeController", "OvertakeSettings", "path", 200.0),
    TaskSpec(("复杂路况超车",), "15_复杂路况超车", "complex_overtake",
             "ComplexOvertakeController", "ComplexOvertakeSettings", "path", 200.0),
    TaskSpec(("上下坡驻车",), "16_上下坡驻车", "hill_parking",
             "HillParking", None, "hill", 200.0),
    TaskSpec(("丁字路口通行",), "17_丁字路口通行", "junction",
             "JunctionController", "JunctionSettings", "path", 200.0),
    TaskSpec(("十字路口通行",), "18_十字路口通行", "crossroad",
             "CrossroadController", "CrossroadSettings", "path", 200.0),
    TaskSpec(("无保护左转",), "19_无保护左转", "unprotected_left_turn",
             "LeftTurnController", "LeftTurnSettings", "path", 200.0),
    TaskSpec(("有行人右转",), "20_有行人右转", "pedestrian_right_turn",
             "RightTurnController", "RightTurnSettings", "path", 200.0),
    TaskSpec(("垂直车道泊车", "垂直泊车"), "21_垂直车道泊车",
             "perpendicular_parking", "ParkingController", "ParkingSettings", "parking", 200.0),
    TaskSpec(("平行车道泊车", "平行泊车"), "22_平行车道泊车",
             "parallel_parking", "ParallelParkingController", "ParallelParkingSettings", "parking", 200.0),
    TaskSpec(("异形车道泊车", "异形泊车"), "23_异形车道泊车",
             "angled_parking", "AngledParkingController", "AngledParkingSettings", "parking", 200.0),
    TaskSpec(("斜坡泊车",), "24_斜坡泊车", "", "", None, "fallback", 200.0),
    TaskSpec(("绿灯禁行",), "25_绿灯禁行", "", "", None, "fallback", 200.0),
    TaskSpec(("车辆汇入",), "26_车辆汇入", "", "", None, "fallback", 200.0),
    TaskSpec(("车辆切出",), "27_车辆切出", "cut_out",
             "CutOutController", "CutOutSettings", "path", 200.0),
)


# 这些任务的 elapsed_s 只用于单项时限判断；连续场景的元素长度由平台计时，
# 不能让单项的 100/200 s 定时器在元素中途把车刹停。
_ELAPSED_TIMEOUT_ONLY = {
    "车辆直行", "直角转弯", "U型弯", "连续转弯", "环形转弯", "限速行驶",
    "匝道行驶", "车辆变道", "辅路驶入驶出", "环岛驶入驶出", "车辆切出",
}


def _normalize(name: str) -> str:
    return "".join(str(name).split()).replace("、", "").replace("，", "").replace(",", "")


def get_spec(name: str) -> TaskSpec | None:
    """按平台子场景名查找任务；允许“垂直停车/垂直车道泊车”这类别名。"""
    wanted = _normalize(name)
    for spec in _TASKS:
        if any(_normalize(alias) == wanted for alias in spec.names):
            return spec
    for spec in _TASKS:
        if any(_normalize(alias) in wanted or wanted in _normalize(alias)
               for alias in spec.names):
            return spec
    return None


class TaskLibrary:
    """按需导入各任务目录的 controller 和 metacar_runner。"""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str], object | None] = {}
        self._paths: set[str] = set()

    def _add_path(self, spec: TaskSpec) -> None:
        folder = str(TASK_ROOT / spec.directory)
        if folder not in self._paths:
            if not (TASK_ROOT / spec.directory).is_dir():
                raise FileNotFoundError(f"任务目录不存在：{spec.directory}")
            sys.path.insert(0, folder)
            self._paths.add(folder)

    def module(self, spec: TaskSpec, part: str, required: bool = True):
        if not spec.package:
            if required:
                raise ImportError(f"{spec.names[0]} 没有可加载的任务包")
            return None
        key = (spec.directory, part)
        if key in self._cache:
            return self._cache[key]
        self._add_path(spec)
        try:
            module = importlib.import_module(f"{spec.package}.{part}")
        except ImportError:
            if required:
                raise
            module = None
        self._cache[key] = module
        return module

    def controller_module(self, spec: TaskSpec):
        return self.module(spec, "controller")

    def runner_module(self, spec: TaskSpec):
        return self.module(spec, "metacar_runner", required=False)


def _accepts(func, name: str) -> bool:
    try:
        return name in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def _make_settings(cls, time_limit_s: float):
    if cls is None:
        return None
    if _accepts(cls, "time_limit_s"):
        try:
            return cls(time_limit_s=time_limit_s)
        except (TypeError, ValueError):
            pass
    return cls()


def _apply_speed(settings, cruise_speed_kmh: float | None):
    """把连续场景的统一巡航目标写入任务 Settings。

    连续场景的元素比单项场景长得多，单项默认的 12~20 km/h 往往无法在元素
    时限内跑完，因此这里允许把 ``cruise_speed_kmh`` / ``target_speed_kmh``
    上调或下调；同时按任务自己的规划减速度扩大 ``finish_zone_m``，保证终点
    降速包络连续。路口/泊车/初始速度等安全字段只做上限，不抬高。
    """
    if settings is None or cruise_speed_kmh is None:
        return settings
    try:
        speed = float(cruise_speed_kmh)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"连续场景巡航速度无效：{cruise_speed_kmh!r}") from exc
    if not 6.0 <= speed < 60.0:
        raise ValueError("连续场景巡航速度应在 [6, 60) km/h 内")
    fields = getattr(settings, "__dataclass_fields__", {})
    changes = {}
    for name in fields:
        if name in ("cruise_speed_kmh", "target_speed_kmh"):
            changes[name] = speed
        elif name.endswith("_speed_kmh"):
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


def _route(ctx: AdapterContext) -> tuple[tuple[float, float], ...]:
    if ctx.route:
        return ctx.route
    if ctx.element.route:
        return ctx.element.route
    return (ctx.element.start, ctx.element.end)


def _trajectory(ctx: AdapterContext) -> tuple[tuple[float, float], ...]:
    """平台逐帧推荐轨迹；连续场景的全局路线不覆盖支路时作为备选。"""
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
            if hasattr(path_cls, "from_route"):
                # 连续场景的元素终点可能是停车场入口/检查点，略偏离全局路线。
                # 不把原始终点直接追加到折线末端，否则最后一段会斜穿进车位，
                # 车辆在元素末尾突然转向；改为投影到路线上的终点。
                try:
                    raw = path_cls(points)
                    projection = raw.project(*end)
                    if projection.distance_m <= 8.0:
                        end = raw.point_at(projection.station_m)[:2]
                except (ValueError, TypeError, AttributeError):
                    end = ctx.element.end
                path = path_cls.from_route(points, ctx.element.start, end)
            else:
                path = path_cls(points)
        except (ValueError, TypeError, AttributeError) as exc:
            errors.append(f"{source}：{exc}")
            continue
        log.info("元素 %s 参考路径来源 %s（%d 点，终点 %.2f, %.2f）",
                 ctx.element.name, source, len(points), end[0], end[1])
        return path
    raise ValueError("无法建立参考路径：" + "；".join(errors))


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


def _point_segment_distance(point, a, b) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    if length2 <= 1e-12:
        return math.hypot(point[0] - a[0], point[1] - a[1])
    ratio = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / length2
    ratio = min(1.0, max(0.0, ratio))
    return math.hypot(point[0] - (a[0] + ratio * dx),
                      point[1] - (a[1] + ratio * dy))


_VEHICLE_TYPES = None


def _vehicle_types():
    """平台车辆类型集合；导入失败（离线演示/未安装 SDK）时返回 None。"""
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
    """任务 runner 没有提供 _obstacles 时，按 ObservedVehicle 字段通用转换。"""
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


def _obstacles(runner, message, ego_id: int, module=None):
    if message is None:
        return ()
    helper = None
    if runner is not None:
        helper = getattr(runner, "_obstacles", None) or getattr(runner, "_objects", None)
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
        except (TypeError, ValueError):
            pass
        try:
            return helper(message, ego_id)
        except (TypeError, ValueError, AttributeError, RuntimeError):
            pass
    cls = getattr(module, "ObservedVehicle", None) if module is not None else None
    if cls is None:
        return ()
    return _generic_obstacles(cls, message, ego_id)


def _signal(runner, message, path, stop_line, approach_road):
    if runner is None or message is None or path is None:
        return None
    helper = getattr(runner, "_signal_for", None)
    if helper is None:
        return None
    try:
        parameters = inspect.signature(helper).parameters
        values = {
            "message": message,
            "path": path,
            "stop_line_station": stop_line,
            "approach_road_id": approach_road,
        }
        if all(name in values for name in parameters):
            return helper(**{name: values[name] for name in parameters})
    except (TypeError, ValueError):
        pass
    try:
        return helper(message, path, stop_line, approach_road)
    except (TypeError, ValueError, AttributeError):
        return None


def _normalize_control(control, module) -> Command:
    def attr(*names, default=None):
        for name in names:
            value = getattr(control, name, None)
            if value is not None:
                return value
        return default

    gear_raw = attr("gear")
    gear = "D"
    if gear_raw is not None:
        text = str(gear_raw).lower()
        gear = {"drive": "D", "d": "D", "reverse": "R", "r": "R",
                "parking": "P", "p": "P", "neutral": "N", "n": "N"}.get(text, "D")
    target = attr("target_speed_mps")
    try:
        target = float(target) if target is not None else None
    except (TypeError, ValueError):
        target = None
    if target is not None and not math.isfinite(target):
        target = None
    return Command(
        throttle=float(attr("throttle", default=0.0)),
        brake=float(attr("brake", default=0.0)),
        steering=float(attr("steering", default=0.0)),
        gear=gear,
        phase=str(attr("phase", "stage", "mode", default="")),
        remaining_m=float(attr("remaining_m", default=float("inf"))),
        target_speed_mps=target,
        lateral_m=float(attr("lateral_m", default=0.0)),
        station_m=float(attr("station_m", default=0.0)),
        curvature_1pm=float(attr("curvature_1pm", default=0.0)),
        left_blinker=bool(attr("left_blinker", "left_blinker_on", default=False)),
        right_blinker=bool(attr("right_blinker", "right_blinker_on", default=False)),
        done=bool(attr("done", default=False)),
    )


class TaskControllerAdapter(ElementAdapter):
    """path / start_end 类任务：加载任务自己的 controller/settings。"""

    def __init__(self, spec: TaskSpec, ctx: AdapterContext, library: TaskLibrary):
        self.spec = spec
        self.ctx = ctx
        self.name = ctx.element.name
        module = library.controller_module(spec)
        self.module = module
        self.runner = library.runner_module(spec)
        settings = _make_settings(
            getattr(module, spec.settings) if spec.settings else None,
            ctx.element.time_limit_s,
        )
        self.cruise_speed_kmh = ctx.extra.get("cruise_speed_kmh")
        settings = _apply_speed(settings, self.cruise_speed_kmh)
        controller_cls = getattr(module, spec.controller)
        parameters = inspect.signature(controller_cls).parameters
        kwargs = {}
        self.path = None
        if spec.kind == "start_end" or "start" in parameters:
            kwargs["start"] = ctx.element.start
            kwargs["end"] = ctx.element.end
        if "path" in parameters:
            self.path = _build_path(module, ctx)
            kwargs["path"] = self.path
        if "settings" in parameters:
            kwargs["settings"] = settings
        if "stop_line_station" in parameters:
            kwargs["stop_line_station"] = (
                _stop_line_station(self.path, ctx.static_data)
                if self.path is not None else None
            )
        self.controller = controller_cls(**kwargs)
        if self.cruise_speed_kmh is not None:
            setter = getattr(self.controller, "set_speed_limit", None)
            if setter is not None:
                try:
                    setter(self.cruise_speed_kmh)
                except (TypeError, ValueError):
                    log.warning("元素 %s 不接受统一限速 %.1f km/h",
                                ctx.element.name, self.cruise_speed_kmh)
        self._approach_road = _approach_road_id(ctx.static_data, ctx.element.start)
        self.settings = settings
        self.time_limit_s = getattr(settings, "time_limit_s", None)
        self.clamp_timeout = spec.names[0] in _ELAPSED_TIMEOUT_ONLY

    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               message=None) -> Command:
        elapsed = elapsed_s
        if self.clamp_timeout and self.time_limit_s is not None:
            elapsed = min(elapsed_s, float(self.time_limit_s) - 1e-3)
        parameters = inspect.signature(self.controller.update).parameters
        kwargs = {"state": state, "elapsed_s": elapsed, "step_s": step_s}
        if "obstacles" in parameters:
            kwargs["obstacles"] = _obstacles(
                self.runner, message, _ego_id(message), self.module
            )
        if "signal" in parameters:
            kwargs["signal"] = _signal(
                self.runner, message, self.path,
                getattr(self.controller, "stop_line_station", None),
                self._approach_road,
            )
        try:
            control = self.controller.update(**kwargs)
        except TypeError:
            # 少数任务的 update 只接受 state/elapsed_s/step_s。
            control = self.controller.update(state, elapsed, step_s)
        command = _normalize_control(control, self.module)
        self.remaining_m = command.remaining_m
        return command


def _state_for(module, state: VehicleState):
    """把连续场景状态转成任务自己的 VehicleState。

    泊车控制器（21–23）的 ``speed_mps`` 带符号，倒车时必须传负值；其他任务的
    ``VehicleState`` 字段更少或使用车速大小，直接传通用状态即可。
    """
    cls = getattr(module, "VehicleState", None) if module is not None else None
    if cls is None:
        return state
    values = {
        "x": state.x, "y": state.y, "yaw_rad": state.yaw_rad,
        "speed_mps": state.signed_speed_mps,
        "length_m": state.length_m, "width_m": state.width_m,
    }
    try:
        parameters = inspect.signature(cls).parameters
    except (TypeError, ValueError):
        return state
    if not all(name in parameters for name in values):
        return state
    return cls(**values)


def _ego_id(message) -> int:
    if message is None:
        return 0
    ego = getattr(message, "main_vehicle", None)
    return int(getattr(ego, "id", 0) or 0)


class HillParkingAdapter(ElementAdapter):
    """任务 16 的 HillParking 接口与路径任务不同，单独适配。"""

    def __init__(self, spec: TaskSpec, ctx: AdapterContext, library: TaskLibrary):
        self.spec = spec
        self.name = ctx.element.name
        self.ctx = ctx
        module = library.controller_module(spec)
        self.module = module
        controller_cls = getattr(module, spec.controller)
        start = (ctx.element.start[0], ctx.element.start[1],
                 ctx.element.start_z)
        end = (ctx.element.end[0], ctx.element.end[1], ctx.element.end_z)
        limit = ctx.extra.get("cruise_speed_kmh")
        cruise = 14.0 if limit is None else min(14.0, float(limit))
        self.cruise_speed_kmh = cruise
        self.controller = controller_cls(start, end, cruise)

    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               message=None) -> Command:
        control = self.controller.update(
            elapsed_s, state.x, state.y, state.yaw_rad,
            state.signed_speed_mps, state.speed_mps, state.z,
        )
        command = _normalize_control(control, self.module)
        command.gear = "P" if getattr(control, "park", False) else "D"
        command.remaining_m = float(getattr(self.controller, "error_m", float("inf")))
        self.remaining_m = command.remaining_m
        return command


class ParkingAdapter(ElementAdapter):
    """21–23 泊车：复用各任务 runner 中的车位识别/车道路径/目标选择。"""

    def __init__(self, spec: TaskSpec, ctx: AdapterContext, library: TaskLibrary):
        self.spec = spec
        self.name = ctx.element.name
        module = library.controller_module(spec)
        runner = library.runner_module(spec)
        if runner is None:
            raise ValueError("泊车任务缺少 metacar_runner 辅助函数")
        self.module = module
        self.runner = runner
        settings_cls = getattr(module, spec.settings)
        settings = _make_settings(settings_cls, ctx.element.time_limit_s)
        self.cruise_speed_kmh = ctx.extra.get("cruise_speed_kmh")
        settings = _apply_speed(settings, self.cruise_speed_kmh)
        objects = _obstacles(runner, ctx.message, _ego_id(ctx.message))
        end_xy = ctx.element.end
        objects_slots = [obj for obj in objects if getattr(obj, "kind", "") == "slot"]
        target_hint = end_xy
        if objects_slots:
            target_hint = min(
                ((obj.x, obj.y) for obj in objects_slots),
                key=lambda p: math.hypot(p[0] - end_xy[0], p[1] - end_xy[1]),
            )
        heading = ctx.extra.get("heading_rad", 0.0)
        ego_xy = tuple(ctx.extra.get("start_xy", ctx.element.start))
        # 连续场景的全局 route/车道可能覆盖整张地图或直接穿进车位，直接使用
        # 会让泊车控制器判定“路线已含入库段”并改成车头直接开进车位。这里优先
        # 用主车进入泊车元素时的实际位姿和航向构造一条延长的行车道，强制生成
        # 标准的“先驶过车位、再倒车入位”规划；只有车位不在该航向侧方时才退回
        # 任务 runner 的路线/车道选择。
        lane_path = None
        straight = getattr(runner, "_straight_lane_path", None)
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
            build = runner._build_lane_path
            params = inspect.signature(build).parameters
            build_kwargs = {
                "static_data": ctx.static_data,
                "start": ego_xy,
                "ego_heading": heading,
                "target_xy": target_hint,
            }
            for name in ("max_lateral_m", "min_lateral_m"):
                if hasattr(settings, name):
                    build_kwargs[name] = getattr(settings, name)
            build_kwargs = {name: value for name, value in build_kwargs.items()
                            if name in params}
            lane_path, _ = build(**build_kwargs)
        log.info("元素 %s 泊车车道 %.2f m，目标 (%.2f, %.2f)",
                 ctx.element.name, float(getattr(lane_path, "length_m", 0.0)),
                 target_hint[0], target_hint[1])
        select = runner._select_target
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
        controller_cls = getattr(module, spec.controller)
        if "objects" in inspect.signature(controller_cls).parameters:
            self.controller = controller_cls(lane_path, target, settings,
                                             objects=vehicles)
        else:
            self.controller = controller_cls(lane_path, target, settings)
        self.settings = settings
        slot = getattr(target, "slot", target)
        yaw = getattr(slot, "yaw_rad", None)
        yaw_text = "?" if yaw is None else f"{math.degrees(float(yaw)):.1f}"
        log.info("元素 %s 泊车目标 (%s, %s) 航向 %s°，entry=%s，notes=%s",
                 ctx.element.name, getattr(slot, "x", "?"),
                 getattr(slot, "y", "?"), yaw_text,
                 getattr(self.controller, "entry", "?"),
                 getattr(self.controller, "notes", "?"))

    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               message=None) -> Command:
        control = self.controller.update(_state_for(self.module, state),
                                         elapsed_s, step_s)
        command = _normalize_control(control, self.module)
        self.remaining_m = command.remaining_m
        return command


class RouteFallbackAdapter(ElementAdapter):
    """未接入元素/加载失败时的通用路线跟随，复用任务 27 算法。"""

    def __init__(self, ctx: AdapterContext, library: TaskLibrary):
        spec = get_spec("车辆切出")
        if spec is None:
            raise ValueError("缺少通用路线跟随任务 27")
        self.name = f"{ctx.element.name}（通用路线跟随）"
        self.reason = ctx.extra.get("fallback_reason", "未接入适配器")
        module = library.controller_module(spec)
        self.module = module
        path = _build_path(module, ctx)
        settings = _make_settings(getattr(module, spec.settings),
                                  ctx.element.time_limit_s)
        self.cruise_speed_kmh = ctx.extra.get("cruise_speed_kmh")
        settings = _apply_speed(settings, self.cruise_speed_kmh)
        self.controller = getattr(module, spec.controller)(path, settings)
        self.path = path
        self.time_limit_s = getattr(settings, "time_limit_s", None)

    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               message=None) -> Command:
        elapsed = elapsed_s
        if self.time_limit_s is not None:
            elapsed = min(elapsed_s, float(self.time_limit_s) - 1e-3)
        control = self.controller.update(state, elapsed, step_s)
        command = _normalize_control(control, self.module)
        self.remaining_m = command.remaining_m
        return command


class HoldAdapter(ElementAdapter):
    """最后的降级层：连通用路线跟随都无法建立时，原地制动等待平台处理。"""

    def __init__(self, ctx: AdapterContext, reason: str) -> None:
        self.name = f"{ctx.element.name}（制动保持）"
        self.reason = reason
        self.remaining_m = float("inf")

    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               message=None) -> Command:
        return Command(
            throttle=0.0, brake=0.60, steering=0.0, gear="D",
            phase="制动保持", remaining_m=float("inf"),
        )


def build_adapter(spec: TaskSpec | None, ctx: AdapterContext,
                  library: TaskLibrary) -> ElementAdapter:
    """构建元素适配器；失败时退回任务 27 的路线跟随。"""
    if spec is not None and spec.kind != "fallback":
        try:
            if spec.kind == "hill":
                return HillParkingAdapter(spec, ctx, library)
            if spec.kind == "parking":
                return ParkingAdapter(spec, ctx, library)
            return TaskControllerAdapter(spec, ctx, library)
        except (ImportError, ValueError, TypeError, AttributeError,
                OSError, RuntimeError) as exc:
            ctx.extra["fallback_reason"] = f"{spec.names[0]} 适配失败：{exc}"
    if spec is None:
        ctx.extra.setdefault("fallback_reason", "平台未提供该场景元素的任务适配器")
    try:
        return RouteFallbackAdapter(ctx, library)
    except (ImportError, ValueError, TypeError, AttributeError,
            OSError, RuntimeError) as exc:
        # 最后兜底：连续场景不能因为一个元素没有可用算法就退出主循环。
        log.exception("元素 %s 无法建立通用路线跟随，改为制动保持：%s",
                      ctx.element.name, exc)
        return HoldAdapter(ctx, f"通用路线跟随失败：{exc}")
