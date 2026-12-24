"""连续场景调度器：按平台子场景名切换任务算法，并维护元素级计时。"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from time import perf_counter

from .adapters import (
    ROAD_CURVE_TASKS, RouteFallbackAdapter, _apply_curve_lateral_accel, _approach_road_id, _build_path,
    _cruise_speed_mps, _generic_obstacles, _prepare_task_road_curve, _road_curve_settings,
    build_adapter, road_pedal_tracker,
)
from .curve_planning import CurvePlan, CurveSpeedSettings, SteeringResponse
from .geometry import PolylinePath
from .hill_transition import HillDeparture, HillTransition, build_connection
from .longitudinal import ROAD_ROLLING_ACCEL_MPS2, PedalTracker, limit_stop_brake
from .model import AdapterContext, Command, Element, ElementAdapter, ObservedVehicle, VehicleState
from .registry import TaskSpec, get_spec, load_module, settings_class
from .speed_cap import SpeedCapRun

log = logging.getLogger(__name__)


@dataclass
class ElementSession:
    element: Element
    spec: TaskSpec | None
    adapter: ElementAdapter
    start_time_s: float
    exit_speed: ExitSpeed | None = None
    entry_speed_mps: float | None = None
    hill_transition: HillTransition | None = None


@dataclass(frozen=True)
class ExitSpeed:
    """相邻元素入口限速，以及用于估计检查点前剩余距离的路线。"""

    DECEL_MPS2 = 1.2

    checkpoint: tuple[float, float]
    entry_speed_mps: float
    path: PolylinePath | None = None
    checkpoint_station_m: float = 0.0
    cruise_speed_mps: float | None = None
    last_bend: tuple[float, float] | None = None  # 弯心至交接点的距离、弯心速度平方

    def with_last_bend(self, plan: CurvePlan, span_m: float) -> ExitSpeed:
        """绕障出口紧挨泊车入口时，保留前一个弯心的速度约束，防止短暂补油。"""
        samples = ((speed_sq, self.checkpoint_station_m - station)
                   for station, speed_sq in zip(plan.stations, plan.speed_sq)
                   if 0.0 <= self.checkpoint_station_m - station <= span_m)
        speed_sq, distance = min(samples, default=(math.inf, 0.0))
        if speed_sq >= self.entry_speed_mps**2 + 2.0 * self.DECEL_MPS2 * distance:
            return self
        return replace(self, last_bend=(distance, max(speed_sq, self.entry_speed_mps**2)))

    def at(self, state: VehicleState) -> float:
        distance = math.dist((state.x, state.y), self.checkpoint)
        if self.path is not None and distance <= max(80.0, self.checkpoint_station_m):
            projection = self.path.project(state.x, state.y)
            if projection.distance_m <= 3.0:
                distance = self.checkpoint_station_m - projection.station_m
        # 平台可能在中心距检查点约 1 m 时切换，另外预留踏板响应距离。
        distance = max(0.0, distance - 1.0 - 0.35 * abs(state.speed_mps))
        limit_sq = self.entry_speed_mps**2 + 2.0 * self.DECEL_MPS2 * distance
        if self.last_bend is not None:
            offset, speed_sq = self.last_bend
            limit_sq = min(limit_sq, speed_sq + 2.0 * self.DECEL_MPS2 * max(0.0, distance - offset))
        limit = math.sqrt(limit_sq)
        if self.cruise_speed_mps is not None:
            # 泊车前从巡航平滑过渡到减速曲线，分约 3 s 加入制动，始终不超过两条上限。
            width = min(1.5 * self.DECEL_MPS2, self.cruise_speed_mps - self.entry_speed_mps)
            if width > 0.0:
                overlap = max(0.0, width - abs(limit - self.cruise_speed_mps))
                limit = min(limit, self.cruise_speed_mps) - overlap**2 / (4.0 * width)
        return limit


def _xy(point) -> tuple[float, float]:
    if point is None:
        return 0.0, 0.0
    return float(point.x), float(point.y)


def _z(point) -> float:
    if point is None:
        return 0.0
    return float(getattr(point, "z", 0.0) or 0.0)


class ContinuousDispatcher:
    """一个主循环里按 ``sub_scene_name`` 调度各任务算法。"""

    MAX_FRAME_S = 0.5
    RESTART_JUMP_M = 3.0
    ENTRY_SPEED_MARGIN_MPS = 0.45
    ENTRY_ACCEL_MPS2 = ROAD_ROLLING_ACCEL_MPS2

    def __init__(self, static_data, car, route=None,
                 adapter_factory=None, cruise_speed_kmh: float | None = None, *,
                 curve_lateral_accel_mps2: float | None = None, hill_start=None) -> None:
        self.static_data = static_data
        self.car = car
        self.hill_start = hill_start
        if cruise_speed_kmh is None:
            self.cruise_speed_kmh = None
        else:
            self.cruise_speed_kmh = float(cruise_speed_kmh)
            if not (math.isfinite(self.cruise_speed_kmh) and self.cruise_speed_kmh >= 6.0):
                raise ValueError("连续场景巡航速度应为至少 6 km/h 的有限数值")
        self.curve_lateral_accel_mps2 = (
            None if curve_lateral_accel_mps2 is None else float(curve_lateral_accel_mps2)
        )
        if self.curve_lateral_accel_mps2 is not None and not (
                math.isfinite(self.curve_lateral_accel_mps2) and self.curve_lateral_accel_mps2 >= 0.0):
            raise ValueError("弯道横向加速度应为非负有限数值，0 表示停用固定限值。")
        self.route = tuple(route) if route else tuple(
            (p.x, p.y) for p in getattr(static_data, "route", ()) or ()
        )
        self.subscenes = {
            getattr(scene, "name", ""): scene
            for scene in getattr(static_data, "sub_scenes", ()) or ()
        }
        self.adapter_factory = adapter_factory or (
            lambda spec, ctx: build_adapter(spec, ctx)
        )
        self.session: ElementSession | None = None
        self.previous_time: float | None = None
        self.previous_step_s = 0.05
        self.previous_xy: tuple[float, float] | None = None
        self.previous_yaw: float | None = None
        self.travel_slip = 0.0
        self.prepared_curves: dict[tuple, CurvePlan] = {}
        self._hill_departures: dict[tuple, HillDeparture] = {}
        # 按实际采用的路径缓存，None 也代表已完成预览且无需限速。
        self._prepared_exits: dict[object, ExitSpeed | None] = {}
        self.last_command = Command()
        self.previous_drive_throttle = 0.0
        self.elements_started: list[str] = []
        self.restarts = 0
        self.speed_cap_run = SpeedCapRun()

    # ------------------------------------------------------------------ 元素切换
    def _subscene(self, name: str):
        if name in self.subscenes:
            return self.subscenes[name]
        wanted = "".join(name.split())
        for key, value in self.subscenes.items():
            if "".join(key.split()) == wanted:
                return value
        return None

    def _following_scenes(self, name: str) -> tuple:
        current = self._subscene(name)
        if current is None:
            return ()
        scenes = tuple(self.subscenes.values())
        return scenes[scenes.index(current) + 1:]

    def _straight_exit(self, element):
        current = self._subscene(element.name)
        if current is None:
            return None
        scenes = tuple(self.subscenes.values())
        index = scenes.index(current)
        if not index:
            return None
        previous = scenes[index - 1]
        spec = get_spec(previous.name)
        if (spec is None or spec.package != "straight_drive"
                or previous.start_point is None or previous.end_point is None):
            return None
        start, end = _xy(previous.start_point), _xy(previous.end_point)
        if math.dist(start, end) < 2.0 or math.dist(end, element.start) > 5.0:
            return None
        return (*end, math.atan2(end[1] - start[1], end[0] - start[0]))

    def _parking_heading(self, element):
        following = self._following_scenes(element.name)
        if not following:
            return None
        scene = following[0]
        spec = get_spec(scene.name)
        if (spec is None or spec.package != "parallel_parking"
                or scene.start_point is None or scene.end_point is None):
            return None
        start, end = _xy(scene.start_point), _xy(scene.end_point)
        if math.dist(start, end) <= 45 or math.dist(start, element.end) > 5:
            return None
        return math.atan2(end[1] - start[1], end[0] - start[0])

    def _next_straight_heading(self, element: Element) -> float | None:
        following = self._following_scenes(element.name)
        if not following:
            return None
        scene = following[0]
        name = getattr(scene, "name", "")
        spec = get_spec(name) if name else None
        start, end = getattr(scene, "start_point", None), getattr(scene, "end_point", None)
        if spec is None or start is None or end is None:
            return None
        # 左绕再回并的超车路线起终点在同一车道。取道路方向，避免把
        # 变道末段的斜线或超车第一段的左偏当作交接航向。
        if math.dist(element.end, _xy(start)) > 5.0 or math.dist(_xy(start), _xy(end)) < 2.0:
            return None
        if spec.kind != "start_end" and spec.package != "overtake":
            # 长弯也可能以直道开场。用入口局部走向，不能拿整个弯道的首尾连线当航向。
            if spec.package not in ROAD_CURVE_TASKS or len(self.route) < 2:
                return None
            try:
                route = PolylinePath(self.route)
            except ValueError:
                return None
            first = route.project(*_xy(start))
            last = route.project(*_xy(end))
            if first.distance_m > 1.0 or last.station_m - first.station_m < 14.0:
                return None
            samples = [route.point_at(first.station_m + d)[:2] for d in (2., 5., 8., 11., 14.)]
            ax, ay = samples[0]
            dx, dy = samples[-1][0] - ax, samples[-1][1] - ay
            if math.hypot(dx, dy) < 11.9 or any(
                    abs(dx * (y - ay) - dy * (x - ax)) > 0.15 * 12.0 for x, y in samples):
                return None
            return math.atan2(dy, dx)
        return math.atan2(end.y - start.y, end.x - start.x)

    def _element(self, name: str, state: VehicleState, message) -> Element:
        info = self._subscene(name)
        status = getattr(message, "scene_status", None)
        if info is not None:
            start_point = getattr(info, "start_point", None)
            end_point = getattr(info, "end_point", None)
            start = _xy(start_point) if start_point is not None else (state.x, state.y)
            end = (_xy(end_point) if end_point is not None
                   else _xy(getattr(status, "end_point", None)))
            start_z, end_z = _z(start_point), _z(end_point)
            route = self.route
        else:
            # 平台没有给出元素静态信息时，用当前位姿和元素终点兜底。
            start = (state.x, state.y)
            end = _xy(getattr(status, "end_point", None))
            start_z = end_z = state.z
            route = self.route or (start, end)
        return Element(name, start, end, route, start_z, end_z, index=len(self.elements_started))

    def _parking_exit_speed(self, element: Element, reference, spec: TaskSpec, start, end,
                            cruise: float) -> ExitSpeed | None:
        """泊车在上一检查点就接管。用跨过检查点的路线预瞄进场弯，避免漏掉反向急弯。"""
        gap = math.dist(element.end, start)
        settings = settings_class(spec)()
        limit = self._planned_entry_speed(spec, settings, cruise)
        # 超出常规元素间距时，只认可泊车制动距离内、在同一路线正向相连的入口。
        response = 0.35 * limit
        horizon = response + limit**2 / (2.0 * settings.approach_decel_mps2)
        if gap > max(5.0, horizon):
            return None
        try:
            route = PolylinePath.from_route(self.route, element.start, end)
            check = route.project(*element.end)
            entry = route.project(*start, check.station_m)
            arc = entry.station_m - check.station_m
            if check.distance_m > 1.0 or entry.distance_m > 1.0 or not -1.0 <= arc <= 1.5 * gap + 1.0:
                route = None
        except ValueError:
            route = None
        if route is not None:
            parking = load_module(spec, "controller")
            limit = parking.approach_curve_speed(
                route, check.station_m, route.length_m, limit_sq=limit**2,
                decel=settings.approach_decel_mps2, response=response,
                lateral_accel_mps2=self.curve_lateral_accel_mps2,
            )
        elif gap > 5.0:
            return None
        if limit >= cruise - 0.05:
            return None
        # 前段按实际跟踪的绕障线算剩余里程，交接速度不再借用名义起点前的距离。
        path, station = route, check.station_m if route is not None else 0.0
        if hasattr(reference, "project"):
            tracked = reference.project(*element.end)
            if getattr(tracked, "distance_m", math.inf) <= 3.0:
                path, station = reference, tracked.station_m
        return ExitSpeed(element.end, limit, path, station, cruise)

    def _exit_speed(self, element: Element, spec: TaskSpec | None,
                    reference=None) -> ExitSpeed | None:
        """从制动距离内的相邻元素反推当前检查点的可通过速度。"""
        following = self._following_scenes(element.name)
        if not following:
            return None
        current_class = settings_class(spec) if spec is not None else None
        current_settings = current_class() if current_class is not None else None
        cruise = _cruise_speed_mps(current_settings, self.cruise_speed_kmh)
        if cruise is None:
            return None
        decel = ExitSpeed.DECEL_MPS2
        horizon = cruise**2 / (2.0 * decel) + 0.35 * cruise + 1.0
        upstream_end = element.end
        distance = 0.0
        upcoming = []
        for scene in following:
            start = getattr(scene, "start_point", None)
            end = getattr(scene, "end_point", None)
            if start is None or end is None:
                break
            start, end = _xy(start), _xy(end)
            next_name = getattr(scene, "name", "")
            next_spec = get_spec(next_name) if next_name else None
            if not upcoming and next_spec is not None and next_spec.package == "perpendicular_parking":
                return self._parking_exit_speed(element, reference, next_spec, start, end, cruise)
            gap = math.dist(upstream_end, start)
            if gap > 5.0 or distance + gap > horizon:
                break
            distance += gap
            next_class = settings_class(next_spec) if next_spec is not None else None
            next_settings = next_class() if next_class is not None else None
            next_settings = _apply_curve_lateral_accel(
                next_settings, next_spec, self.curve_lateral_accel_mps2,
            )
            entry = self._planned_entry_speed(next_spec, next_settings, cruise)
            if next_spec is not None and next_spec.kind == "hill":
                # 接近段长度不同，按下一段真实的停车距离反推入口速度。
                hill = load_module(next_spec, "controller")
                entry = hill.approach_speed(math.dist(start, end), entry, entry)
            default_lateral = self.curve_lateral_accel_mps2
            if default_lateral is None:
                default_lateral = 1.2
            elif default_lateral == 0.0:
                default_lateral = math.inf
            lateral = getattr(next_settings, "curve_lateral_accel_mps2",
                              getattr(next_settings, "lateral_accel_mps2", default_lateral))
            upcoming.append((start, end, distance, entry, lateral, next_name, next_spec))
            distance += math.dist(start, end)
            upstream_end = end
        if not upcoming:
            return None

        route = None
        checkpoint = None
        if self.route:
            for _, end, *_ in reversed(upcoming):
                try:
                    candidate = PolylinePath.from_route(self.route, element.start, end)
                    projected = candidate.project(*element.end)
                    next_start = candidate.project(*upcoming[0][0], projected.station_m)
                    if (projected.distance_m <= 3.0 and next_start.distance_m <= 3.0
                            and next_start.station_m >= projected.station_m - 1.0):
                        route, checkpoint = candidate, projected
                        break
                except ValueError:
                    continue

        limit = cruise
        for start, _, distance, entry, *_ in upcoming:
            if route is not None:
                projection = route.project(*start)
                if projection.distance_m <= 3.0 and projection.station_m >= checkpoint.station_m - 1.0:
                    distance = max(0.0, projection.station_m - checkpoint.station_m)
            available = max(0.0, distance - 1.0 - 0.35 * entry)
            limit = min(limit, math.sqrt(entry**2 + 2.0 * decel * available))

        path = None
        station = 0.0
        if checkpoint is not None:
            window_start = max(0.0, checkpoint.station_m - 80.0)
            path = route.slice_stations_raw(
                window_start, min(route.length_m, checkpoint.station_m + horizon)
            )
            station = checkpoint.station_m - window_start
            curve_settings = CurveSpeedSettings(
                cruise_speed_mps=cruise,
                curve_lateral_accel_mps2=min(item[4] for item in upcoming),
                target_drop_rate_mps2=decel,
                target_rise_rate_mps2=self.ENTRY_ACCEL_MPS2,
                wheelbase_m=2.7, wheel_angle_per_steer_rad=0.70, max_steering=0.95,
            )
            for next_path, start_m, lateral, task_plan in self._preview_references(
                    path, station, upcoming, reference):
                settings = curve_settings if lateral is None else replace(
                    curve_settings, curve_lateral_accel_mps2=lateral,
                )
                preview = task_plan or CurvePlan(next_path, settings, include_finish=False)
                entry, _, _ = preview.speed_at(0.0, next_path.length_m, cruise)
                available = max(0.0, start_m - station - 1.0)
                limit = min(limit, math.sqrt(entry**2 + 2.0 * decel * available))
        if limit >= cruise - 0.05:
            return None
        return ExitSpeed(element.end, limit, path, station)

    def _preview_references(self, path, station, upcoming, reference):
        """检查点前使用下游会跟踪的路线及其速度计划。"""
        cursor = max(0.0, station - 1.0)
        for start, end, _, _, lateral, name, spec in upcoming:
            if spec is None or spec.package == "speed_limit":
                continue
            if spec.package not in ROAD_CURVE_TASKS and spec.package not in (
                    "lane_change", "overtake", "straight_drive", "follow_control"):
                continue
            first = path.project(*start, cursor)
            last = path.project(*end, first.station_m)
            if (first.distance_m > 3.0 or last.station_m - first.station_m <= 1.0
                    or first.station_m < cursor - 1.0):
                continue
            heading = (reference.point_at(reference.length_m)[2]
                       if reference is not None and abs(first.station_m - station) <= 5.0
                       else path.point_at(max(0.0, first.station_m - 2.0))[2])
            next_element = Element(name, start, end, self.route)
            module = load_module(spec, "controller")
            try:
                if spec.package in ("straight_drive", "follow_control"):
                    planned, task_plan = PolylinePath((start, end)), None
                elif spec.package == "lane_change":
                    if last.distance_m > 3.0:
                        continue
                    planned = module.PolylinePath.from_lane_change(
                        self.route, start, end, entry_heading_rad=heading,
                        exit_heading_rad=self._next_straight_heading(next_element),
                    )
                    settings = _road_curve_settings(
                        spec, settings_class(spec)(), self.cruise_speed_kmh, self.curve_lateral_accel_mps2,
                    )
                    task_plan = CurvePlan(planned, settings, steering=SteeringResponse(settings),
                                          include_finish=False)
                else:
                    task_plan = self._preview_task_curve(spec, module, next_element)
                    if task_plan is None:
                        continue
                    planned = task_plan.path
            except ValueError:
                continue
            if first.station_m - cursor >= 3.0:
                yield path.slice_stations_raw(cursor, first.station_m), cursor, None, None
            yield planned, first.station_m, lateral, task_plan
            cursor = last.station_m
        if path.length_m - cursor >= 0.5:
            yield path.slice_stations_raw(cursor, path.length_m), cursor, None, None

    def _preview_task_curve(self, spec, module, element):
        key = (spec.package, element.start, element.end)
        if key in self.prepared_curves:
            return self.prepared_curves[key]
        roads = getattr(self.static_data, "roads", ()) or ()
        if not roads:
            return None
        path = _build_path(module, AdapterContext(element, self.static_data, self.car, self.route))
        width = getattr(self.car, "width", None) or 2.18
        length = getattr(self.car, "length", None) or 4.81
        settings = _road_curve_settings(
            spec, settings_class(spec)(), self.cruise_speed_kmh, self.curve_lateral_accel_mps2,
        )
        if spec.package == "overtake":
            path, baked = module.prepare_mapped_pass(path, roads, width, length)
            if not baked:
                return None
            plan = CurvePlan(path, settings, steering=SteeringResponse(settings), include_finish=False)
        else:
            _, plan = _prepare_task_road_curve(
                spec, path, settings, roads, width, length, continuous_scene=True,
                parking_heading=self._parking_heading(element) if spec.package == "cut_out" else None,
                straight_exit=self._straight_exit(element) if spec.package == "continuous_turn" else None,
            )
        self.prepared_curves[key] = plan
        return plan

    def _prepare_bend(self, scene, spec) -> None:
        element = Element(scene.name, _xy(scene.start_point), _xy(scene.end_point), self.route)
        plan = self._preview_task_curve(spec, load_module(spec, "controller"), element)
        # 连续转弯出口可能紧接环岛。带速接管时才预览会阻塞一整段控制帧。
        if spec.package == "continuous_turn" and plan is not None and plan.path not in self._prepared_exits:
            self._prepared_exits[plan.path] = self._exit_speed(element, spec, plan.path)

    def prepare_opening_bend(self, scene) -> None:
        """在平台开始计时前，只建立静态参考线和出口速度，不启动控制器。"""
        spec = get_spec(scene.name)
        if (spec is None or spec.package not in ("continuous_turn", "roundabout", "ring_turn") or not self.route
                or scene.start_point is None or scene.end_point is None):
            return
        self._prepare_bend(scene, spec)

    def prepare_hill_departures(self) -> None:
        """SDK 发送就绪前，从坡道目标点起单独规划。交接时再校验实际位姿。"""
        scenes = tuple(self.subscenes.values())
        for hill, following in zip(scenes, scenes[1:]):
            if getattr(get_spec(hill.name), "kind", None) != "hill":
                continue
            spec = get_spec(following.name)
            if (not self.route or spec is None or getattr(hill, "end_point", None) is None
                    or getattr(following, "start_point", None) is None
                    or getattr(following, "end_point", None) is None):
                continue
            element = Element(following.name, _xy(following.start_point), _xy(following.end_point), self.route)
            key = (_xy(hill.end_point), element.name, element.start, element.end)
            if key in self._hill_departures:
                continue
            started = perf_counter()
            try:
                departure = self._plan_hill_departure(key[0], element, spec)
                self._hill_departures[key] = departure
                log.info("坡后预规划 %s，接续 %.1f m，耗时 %.1f ms",
                         element.name, departure.span, 1000.0 * (perf_counter() - started))
            except (ValueError, TypeError, AttributeError, KeyError) as exc:
                log.warning("坡后预规划未采用，切换时按实际位姿建路：%s", exc)

    def _plan_hill_departure(self, stop, element, spec):
        route = PolylinePath(self.route)
        here, there = route.project(*stop), route.project(*element.start)
        gap = math.dist(stop, element.start) > 3.0
        span = there.station_m - here.station_m if gap else 0.0
        if here.distance_m > 1.0 or there.distance_m > 4.0 or (gap and span <= 0.0):
            raise ValueError("坡后接续投影不可信")
        origin = (*stop, here.heading_rad)
        roads = getattr(self.static_data, "roads", ()) or ()
        length, width = self.car.length, self.car.width
        connection = approach = None
        if spec.package == "junction" or spec.kind == "intersection":
            # 坡后路口的路线多出一段接续，不能与普通入口的 prepared_curves 混用。
            ctx = AdapterContext(element, self.static_data, self.car, self.route)
            if gap:
                ctx.extra["hill_approach_start"] = stop
            path = _build_path(load_module(spec, "controller"), ctx)
            settings = _road_curve_settings(
                spec, settings_class(spec)(), self.cruise_speed_kmh, self.curve_lateral_accel_mps2,
            )
            _, approach = _prepare_task_road_curve(
                spec, path, settings, roads, width, length, continuous_scene=True,
                straight_exit=origin if gap else None,
            )
            if gap:
                connection = approach
                # 坡后接续和路口共用长路径。只在开场准备静态几何，不缓存车辆或路权。
                prepare_index = getattr(approach.path, "prepare_projection_index", None)
                if prepare_index is not None:
                    prepare_index()
            self._prepared_exits[approach.path] = self._exit_speed(element, spec, approach.path)
        elif gap:
            connection = build_connection(
                route, here, there, roads, origin, length, width,
                (self.cruise_speed_kmh or 18.0) / 3.6, self.curve_lateral_accel_mps2,
            )
        return HillDeparture(origin, connection, approach, span, _approach_road_id(self.static_data, element.start))

    def prepare_downstream_bends(self, first_name: str) -> None:
        """在车辆静止、尚未发出第一脚油门时建立下游长弯参考线。"""
        if not self.route or not getattr(self.static_data, "roads", None):
            return
        for scene in self._following_scenes(first_name):
            name = scene.name
            spec = get_spec(name)
            # 十字路口出口预瞄会触发整段匝道建路，必须在带速切换前完成。
            if spec is None or spec.package not in ("right_turn", "continuous_turn", "u_turn", "ring_turn",
                                                    "ramp_drive", "roundabout"):
                continue
            if scene.start_point is None or scene.end_point is None:
                continue
            try:
                self._prepare_bend(scene, spec)
            except ValueError as exc:
                log.warning("元素 %s 静态预规划失败，进入时按实时数据建路：%s", name, exc)

    def _planned_entry_speed(self, next_spec: TaskSpec | None, next_settings, cruise: float) -> float:
        entry = _cruise_speed_mps(next_settings, self.cruise_speed_kmh) or cruise
        if next_spec is not None:
            if next_spec.kind == "hill" and self.cruise_speed_kmh is None:
                entry = min(entry, 14.0 / 3.6)
            elif next_spec.kind in ("parking", "slope") or next_spec.package in ("stop_control", "emergency_stop"):
                entry = min(entry, _cruise_speed_mps(next_settings, None) or entry)
            elif next_spec.package == "speed_limit":
                entry = min(entry, next_settings.initial_speed_mps)
            approach_entry = getattr(next_settings, "approach_entry_speed_kmh", None)
            if approach_entry is not None:
                entry = min(entry, approach_entry / 3.6)
        return entry

    @staticmethod
    def _road_inputs(session: ElementSession, state: VehicleState, ego,
                     element_elapsed: float) -> tuple[PedalTracker | None, str]:
        tracker = road_pedal_tracker(session.adapter)
        if tracker is None:
            return None, ""
        tracker.brake_echo = float(getattr(ego, "brake", 0.0) or 0.0)
        exit_speed = session.exit_speed.at(state) if session.exit_speed else math.inf
        entry_speed = math.inf
        if session.entry_speed_mps is not None:
            entry_speed = session.entry_speed_mps + ContinuousDispatcher.ENTRY_ACCEL_MPS2 * element_elapsed
        tracker.speed_ceiling_mps = min(entry_speed, exit_speed)
        return tracker, "带速接管" if entry_speed < exit_speed else "下一元素限速"

    def _start_element(self, name: str, state: VehicleState, message,
                       elapsed_s: float) -> None:
        element = self._element(name, state, message)
        spec = get_spec(name)
        context = AdapterContext(
            element=element,
            static_data=self.static_data,
            car=self.car,
            route=element.route,
            message=message,
            extra={"heading_rad": state.yaw_rad,
                   "start_xy": (state.x, state.y),
                   "ego_id": int(getattr(getattr(message, "main_vehicle", None),
                                         "id", 0) or 0),
                   "speed_cap_run": self.speed_cap_run,
                   "cruise_speed_kmh": self.cruise_speed_kmh,
                   "curve_lateral_accel_mps2": self.curve_lateral_accel_mps2},
        )
        if spec is not None and spec.kind in ("hill", "slope"):
            context.extra["hill_start"] = self.hill_start
        if spec is not None and spec.package == "lane_change":
            context.extra["next_straight_heading_rad"] = self._next_straight_heading(element)
        if spec is not None and spec.package == "cut_out":
            context.extra["parking_heading"] = self._parking_heading(element)
        if spec is not None and spec.package == "continuous_turn":
            context.extra["straight_exit"] = self._straight_exit(element)
        if spec is not None:
            context.extra["prepared_curve_plan"] = self.prepared_curves.get(
                (spec.package, element.start, element.end)
            )
        previous = self.session
        ego = getattr(message, "main_vehicle", None)
        gear = getattr(ego, "gear", None)
        gear_name = str(getattr(gear, "name", gear)).upper()
        # 平台会在换元素时把 used_time 清零，连续性用相邻位置和挡位判定。
        continuous = (previous is not None and previous.element.name != name
                      and self.previous_time is not None
                      and elapsed_s - self.previous_time <= 0.20
                      and self.previous_xy is not None
                      and math.dist(self.previous_xy, (state.x, state.y)) <= self.RESTART_JUMP_M)
        transition = None
        if (continuous and previous.spec is not None and previous.spec.kind == "hill"
                and (self.last_command.gear == "P" or gear_name in ("P", "PARKING"))):
            controller = getattr(previous.adapter, "controller", None)
            context.extra["hill_start"] = self.hill_start
            key = (previous.element.end, name, element.start, element.end)
            departure = self._hill_departures.get(key)
            transition = HillTransition(context, state, getattr(controller, "local_grade", 0.0), departure)
            if transition.preplanned:
                context.extra["hill_approach_road"] = departure.approach_road
                if departure.approach is not None:
                    context.extra["prepared_curve_plan"] = departure.approach
            elif (transition.plan is not None and spec is not None
                  and (spec.package == "junction" or spec.kind == "intersection")):
                # 坡顶交还踏板时还没到路口任务的名义起点。路口计算前车距离、让行和
                # 再起步位移时也要包含接续路段，不能把整段自车位置钉在路径起点。
                context.extra["hill_approach_start"] = (state.x, state.y)
                context.extra["straight_exit"] = (state.x, state.y, state.yaw_rad)
                context.extra.pop("prepared_curve_plan", None)
        adapter = self.adapter_factory(spec, context)
        if transition is not None and "hill_approach_start" in context.extra:
            controller = getattr(adapter, "controller", None)
            transition.use_approach(getattr(controller, "curve_plan", None), state, element.start)
        entry_speed = None
        if continuous and gear_name in ("D", "DRIVE") and self.last_command.gear == "D":
            speed = abs(state.speed_mps)
            if speed >= 0.30:
                entry_speed = speed + self.ENTRY_SPEED_MARGIN_MPS
                if previous.exit_speed is not None:
                    entry_speed = min(entry_speed, previous.exit_speed.at(state))
            tracker = road_pedal_tracker(adapter)
            brake_echo = getattr(ego, "brake", None)
            throttle_echo = getattr(ego, "throttle", None)
            if tracker is not None and self.last_command.brake <= 0.001 \
                    and (brake_echo or 0.0) <= 0.02 and self.last_command.throttle < 0.5:
                # 平台回显通常落后一帧，以上一条常规指令和实际回显中较小者接管。
                throttle = self.last_command.throttle
                if throttle_echo is not None:
                    throttle = min(throttle, float(throttle_echo)) if throttle_echo < 0.5 else 0.0
                if (spec is not None and spec.package in ("overtake", "complex_overtake")
                        and speed >= 5.0 and 0.0 < throttle < self.previous_drive_throttle):
                    # 前一元素末帧短暂收油时，以相邻两帧的巡航踏板交接。
                    # 新任务仍按目标车速和制动需求决定是否采用。
                    throttle = 0.5 * (throttle + self.previous_drive_throttle)
                tracker.prepare_handoff(state.speed_mps, throttle)
        if previous is not None and previous.element.name != name:
            end_time = elapsed_s
            if self.previous_time is not None and elapsed_s <= self.previous_time:
                end_time = self.previous_time + self.previous_step_s
            log.info("元素 %s 用时 %.2f s（元素计时，满分/时限见评分规则）",
                     previous.element.name, max(0.0, end_time - previous.start_time_s))
        path = getattr(adapter, "path", None)
        cached_hill = transition is not None and transition.preplanned
        if spec is not None and (spec.package == "continuous_turn" or cached_hill) and path in self._prepared_exits:
            exit_speed = self._prepared_exits[path]
        else:
            exit_speed = self._exit_speed(element, spec, path)
        plan = getattr(getattr(adapter, "controller", None), "curve_plan", None)
        if (exit_speed is not None and exit_speed.cruise_speed_mps is not None
                and isinstance(plan, CurvePlan) and plan.path is exit_speed.path):
            exit_speed = exit_speed.with_last_bend(plan, 5.0 * (getattr(self.car, "length", None) or 4.81))
        self.session = ElementSession(element, spec, adapter, elapsed_s, exit_speed, entry_speed)
        self.session.hill_transition = transition
        self.elements_started.append(name)
        if not continuous:
            self.previous_time = None
            self.previous_step_s = 0.05
        self.previous_xy = None
        task = spec.names[0] if spec is not None else "通用路线跟随"
        configured = getattr(adapter, "cruise_speed_kmh", None)
        if not isinstance(configured, (int, float)):
            configured = self.cruise_speed_kmh
        cruise = "任务默认" if configured is None else f"{configured:.0f} km/h"
        platform = getattr(getattr(message, "scene_status", None), "time_limit", None)
        try:
            platform_text = "未知" if platform is None else f"{float(platform):.0f} s"
        except (TypeError, ValueError):
            platform_text = "未知"
        log.info(
            "进入场景元素 %s | 任务 %s | 适配器 %s | 起点 (%.2f, %.2f) → "
            "终点 (%.2f, %.2f) | 平台时限 %s | 巡航 %s | 路径 %.1f m",
            name, task, type(adapter).__name__,
            element.start[0], element.start[1], element.end[0], element.end[1],
            platform_text, cruise,
            float(getattr(path, "length_m", 0.0)),
        )
        if isinstance(adapter, RouteFallbackAdapter):
            log.warning("元素 %s 使用通用路线跟随：%s", name, adapter.reason)
        if exit_speed is not None:
            log.info("元素 %s 预留下一元素入口速度 %.1f km/h", name, exit_speed.entry_speed_mps * 3.6)
        if entry_speed is not None:
            log.info("元素 %s 带速进场 %.1f km/h，初始目标上限 %.1f km/h",
                     name, abs(state.speed_mps) * 3.6, entry_speed * 3.6)

    def _should_restart(self, name: str, state: VehicleState,
                        elapsed_s: float) -> bool:
        if self.session is None or self.session.element.name != name:
            return True
        if self.previous_xy is None:
            return False
        jump = math.dist(self.previous_xy, (state.x, state.y))
        near_start = math.dist((state.x, state.y), self.session.element.start)
        return jump >= self.RESTART_JUMP_M and near_start <= 2.0

    # ---------------------------------------------------------------------- 更新
    def _road_travel_heading(self, state: VehicleState, dt: float, gear: str) -> VehicleState:
        # 用地图系位移求运动方向，避免把随车身旋转的速度分量当成地图坐标。
        if (self.previous_xy is None or self.previous_yaw is None
                or gear not in ("D", "DRIVE") or not 0.0 < dt <= 0.20
                or state.speed_mps < 2.0):
            self.travel_slip = 0.0
            return state
        dx, dy = state.x - self.previous_xy[0], state.y - self.previous_xy[1]
        distance = math.hypot(dx, dy)
        if not 0.55 * state.speed_mps * dt <= distance <= 1.5 * state.speed_mps * dt:
            self.travel_slip = 0.0
            return state
        yaw_step = math.remainder(state.yaw_rad - self.previous_yaw, math.tau)
        sample = math.remainder(math.atan2(dy, dx) - state.yaw_rad + 0.5 * yaw_step, math.tau)
        if abs(sample) > 0.32:
            self.travel_slip = 0.0
            return state
        gain = min(1.0, dt / 0.10)
        self.travel_slip += gain * (sample - self.travel_slip)
        return replace(state, travel_yaw_rad=state.yaw_rad + self.travel_slip)

    def update(self, state: VehicleState, message, elapsed_s: float) -> Command:
        if not all(map(math.isfinite, (state.x, state.y, state.yaw_rad,
                                       state.speed_mps, elapsed_s))):
            raise ValueError("连续场景收到无效的车辆状态或时间")
        status = getattr(message, "scene_status", None)
        name = str(getattr(status, "sub_scene_name", "") or "")
        if not name and self.session is not None:
            # 部分平台帧会短暂缺少子场景名，沿用当前元素，避免误建兜底会话。
            name = self.session.element.name
        ego = getattr(message, "main_vehicle", None)
        raw_speed = getattr(ego, "speed", None)
        if raw_speed is None:
            raw_speed = state.speed_mps
        gear = getattr(ego, "gear", None)
        gear_name = str(getattr(gear, "name", gear)).upper()
        frame_delta = 0.0 if self.previous_time is None else elapsed_s - self.previous_time
        state = self._road_travel_heading(state, frame_delta, gear_name)
        self.speed_cap_run.observe((state.x, state.y), raw_speed, frame_delta,
                                   parked=gear_name in ("P", "PARKING"))
        hill_started = None
        if self._should_restart(name, state, elapsed_s):
            if self.session is not None and getattr(self.session.spec, "kind", None) == "hill":
                hill_started = perf_counter()
            if self.session is not None and self.session.element.name == name:
                self.restarts += 1
                self.speed_cap_run.reset("平台重开")
                log.warning("检测到场景元素 %s 重新开始或跳回起点", name)
            self._start_element(name, state, message, elapsed_s)

        session = self.session
        element_elapsed = max(0.0, elapsed_s - session.start_time_s)
        tracker, speed_limit_reason = self._road_inputs(session, state, ego, element_elapsed)
        if self.previous_time is None or elapsed_s <= self.previous_time:
            step_s = self.previous_step_s
        else:
            step_s = min(self.MAX_FRAME_S, elapsed_s - self.previous_time)

        transition = session.hill_transition
        if transition is not None:
            obstacles = _generic_obstacles(ObservedVehicle, message, int(getattr(ego, "id", 0) or 0))
            if transition.prepare(state, element_elapsed, step_s, tracker, self.last_command, obstacles):
                speed_limit_reason = "坡后接续"
            else:
                transition = session.hill_transition = None

        try:
            command = session.adapter.update(
                state, element_elapsed, step_s, message
            )
        except Exception as exc:  # 单个元素失败不应终止整个连续场景
            log.exception("元素 %s 控制失败：%s；改用通用路线跟随", name, exc)
            fallback = self.adapter_factory(
                TaskSpec(("__fallback__",), "", "", None, "fallback"),
                AdapterContext(
                    element=session.element, static_data=self.static_data,
                    car=self.car, route=session.element.route, message=message,
                    extra={"heading_rad": state.yaw_rad,
                           "start_xy": (state.x, state.y),
                           "cruise_speed_kmh": self.cruise_speed_kmh,
                           "fallback_reason": f"控制异常：{exc}"},
                ),
            )
            session.adapter = fallback
            tracker, speed_limit_reason = self._road_inputs(session, state, ego, element_elapsed)
            command = fallback.update(state, element_elapsed, step_s, message)

        if transition is not None:
            now = perf_counter()
            first_cost = 0.0 if hill_started is None else now - hill_started
            if hill_started is not None:
                log.info("坡后首帧规划及控制耗时 %.1f ms，回显挡位 %s", first_cost * 1000.0, gear_name)
            if transition.waiting_for_live_frame(gear_name, element_elapsed, now, first_cost):
                command = replace(command, gear="P", throttle=0.0, brake=0.0, done=False,
                                  target_speed_mps=0.0, phase="坡后保持P挡等待实时帧")
            else:
                command = transition.apply(command, state, element_elapsed, gear_name, ego, tracker)
            controller = getattr(session.adapter, "controller", None)
            if transition.plan is not None and hasattr(controller, "steering"):
                controller.steering = command.steering

        if tracker is not None and command.target_speed_mps is not None \
                and tracker.speed_ceiling_mps < command.target_speed_mps:
            command.target_speed_mps = tracker.speed_ceiling_mps
            command.phase = f"{command.phase}/{speed_limit_reason}"
        parked = command.gear == "P" and gear_name in ("P", "PARKING")
        actual_gear = {"D": "D", "DRIVE": "D", "R": "R", "REVERSE": "R",
                       "N": "N", "NEUTRAL": "N", "P": "P", "PARKING": "P"}.get(gear_name)
        if actual_gear is not None and command.gear != actual_gear and abs(raw_speed) > 0.35:
            # 跨元素时仍可能在另一挡位滚动，让车辆先沿当前挡位减速。
            command.gear = actual_gear
            command.throttle = 0.0
            command.brake = (0.0 if actual_gear == "P" else
                             max(command.brake, min(0.15, 0.04 + 0.02 * abs(raw_speed))))
            command.done = False
            command.phase = f"{command.phase}/等待当前挡减速"
        command.brake = limit_stop_brake(command.brake, raw_speed, parked=parked)
        self.previous_time = elapsed_s
        if step_s <= 0.20:
            self.previous_step_s = step_s
        self.previous_xy = (state.x, state.y)
        self.previous_yaw = state.yaw_rad
        last = self.last_command
        self.previous_drive_throttle = (
            last.throttle if last.gear == "D" and last.brake == 0.0 and last.throttle < 0.5 else 0.0
        )
        self.last_command = command
        return command
