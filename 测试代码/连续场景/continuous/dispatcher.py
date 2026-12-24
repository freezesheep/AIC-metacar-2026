"""连续场景调度器：按平台子场景名切换任务算法，并维护元素级计时。"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from .model import AdapterContext, Command, Element, ElementAdapter, VehicleState
from .tasks import TaskLibrary, TaskSpec, build_adapter, get_spec

log = logging.getLogger(__name__)


@dataclass
class ElementSession:
    element: Element
    spec: TaskSpec | None
    adapter: ElementAdapter
    start_time_s: float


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

    def __init__(self, static_data, car, route=None, library: TaskLibrary | None = None,
                 adapter_factory=None, cruise_speed_kmh: float | None = None) -> None:
        self.static_data = static_data
        self.car = car
        if cruise_speed_kmh is None:
            self.cruise_speed_kmh = None
        else:
            self.cruise_speed_kmh = float(cruise_speed_kmh)
            if not 6.0 <= self.cruise_speed_kmh < 60.0:
                raise ValueError("连续场景巡航速度应在 [6, 60) km/h 内")
        self.route = tuple(route) if route else tuple(
            (p.x, p.y) for p in getattr(static_data, "route", ()) or ()
        )
        self.subscenes = {
            getattr(scene, "name", ""): scene
            for scene in getattr(static_data, "sub_scenes", ()) or ()
        }
        self.library = library or TaskLibrary()
        self.adapter_factory = adapter_factory or (
            lambda spec, ctx: build_adapter(spec, ctx, self.library)
        )
        self.session: ElementSession | None = None
        self.previous_time: float | None = None
        self.previous_xy: tuple[float, float] | None = None
        self.last_command = Command()
        self.elements_started: list[str] = []
        self.restarts = 0

    # ------------------------------------------------------------------ 元素切换
    def _subscene(self, name: str):
        if name in self.subscenes:
            return self.subscenes[name]
        wanted = "".join(name.split())
        for key, value in self.subscenes.items():
            if "".join(key.split()) == wanted:
                return value
        return None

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
        spec = get_spec(name)
        time_limit = spec.time_limit_s if spec is not None else 200.0
        return Element(name, start, end, route, start_z, end_z, time_limit,
                       len(self.elements_started))

    def _start_element(self, name: str, state: VehicleState, message,
                       elapsed_s: float) -> None:
        element = self._element(name, state, message)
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
                   "cruise_speed_kmh": self.cruise_speed_kmh},
        )
        spec = get_spec(name)
        adapter = self.adapter_factory(spec, context)
        previous = self.session
        if previous is not None and previous.element.name != name:
            log.info("元素 %s 用时 %.2f s（元素计时，满分/时限见评分规则）",
                     previous.element.name, elapsed_s - previous.start_time_s)
        self.session = ElementSession(element, spec, adapter, elapsed_s)
        self.elements_started.append(name)
        self.previous_time = None
        self.previous_xy = None
        task = spec.names[0] if spec is not None else "通用路线跟随"
        cruise = ("任务默认" if self.cruise_speed_kmh is None
                  else f"{self.cruise_speed_kmh:.0f} km/h")
        platform = getattr(getattr(message, "scene_status", None), "time_limit", None)
        try:
            platform_text = "未知" if platform is None else f"{float(platform):.0f} s"
        except (TypeError, ValueError):
            platform_text = "未知"
        path = getattr(adapter, "path", None)
        log.info(
            "进入场景元素 %s | 任务 %s | 适配器 %s | 起点 (%.2f, %.2f) → "
            "终点 (%.2f, %.2f) | 时限 %.0f s | 平台时限 %s | 巡航 %s | 路径 %.1f m",
            name, task, type(adapter).__name__,
            element.start[0], element.start[1], element.end[0], element.end[1],
            element.time_limit_s, platform_text, cruise,
            float(getattr(path, "length_m", 0.0)),
        )
        if getattr(adapter, "reason", None):
            log.warning("元素 %s 使用通用路线跟随：%s", name, adapter.reason)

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
    def update(self, state: VehicleState, message, elapsed_s: float) -> Command:
        if not all(map(math.isfinite, (state.x, state.y, state.yaw_rad,
                                       state.speed_mps, elapsed_s))):
            raise ValueError("连续场景收到无效的车辆状态或时间")
        status = getattr(message, "scene_status", None)
        name = str(getattr(status, "sub_scene_name", "") or "")
        if not name and self.session is not None:
            # 部分平台帧会短暂缺少子场景名，沿用当前元素，避免误建兜底会话。
            name = self.session.element.name
        if self._should_restart(name, state, elapsed_s):
            if self.session is not None and self.session.element.name == name:
                self.restarts += 1
                log.warning("检测到场景元素 %s 重新开始或跳回起点", name)
            self._start_element(name, state, message, elapsed_s)

        session = self.session
        element_elapsed = max(0.0, elapsed_s - session.start_time_s)
        if self.previous_time is None or elapsed_s <= self.previous_time:
            step_s = 0.05
        else:
            step_s = min(self.MAX_FRAME_S, elapsed_s - self.previous_time)

        try:
            command = session.adapter.update(
                state, element_elapsed, step_s, message
            )
        except Exception as exc:  # 单个元素失败不应终止整个连续场景
            log.exception("元素 %s 控制失败：%s；改用通用路线跟随", name, exc)
            fallback = self.adapter_factory(
                TaskSpec(("__fallback__",), "", "", "", None, "fallback", 200.0),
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
            command = fallback.update(state, element_elapsed, step_s, message)

        self.previous_time = elapsed_s
        self.previous_xy = (state.x, state.y)
        self.last_command = command
        return command
