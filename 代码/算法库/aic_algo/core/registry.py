"""27 个场景任务的注册表与统一调用入口。

每个任务都对应 ``aic_algo.tasks`` 下的一个独立包，包内至少包含
``controller.py``。注册表只记录任务名、控制器类、参数类和运行方式，
调用方不需要再关心原来的题目目录名、``sys.path`` 或重复导入。
"""

from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass
from typing import Any

TASK_PACKAGE = "aic_algo.tasks"


@dataclass(frozen=True)
class TaskSpec:
    """一个场景任务的静态描述。"""

    names: tuple[str, ...]
    package: str
    controller: str
    settings: str | None
    kind: str = "path"          # start_end/path/hill/parking/slope/green/merge
    speed_cap_break: bool = False

    @property
    def module_name(self) -> str:
        return f"{TASK_PACKAGE}.{self.package}.controller"

    @property
    def label(self) -> str:
        return self.names[0]


#: 27 个任务按题目编号排列。别名用于兼容平台不同的子场景命名。
_TASKS: tuple[TaskSpec, ...] = (
    TaskSpec(("车辆直行",), "straight_drive",
             "StraightController", "DriveSettings", "start_end", speed_cap_break=True),
    TaskSpec(("车辆停止",), "stop_control",
             "StopController", "StopSettings", "start_end"),
    TaskSpec(("车辆跟随",), "follow_control",
             "FollowController", "FollowSettings", "start_end", speed_cap_break=True),
    TaskSpec(("车辆紧急停止",), "emergency_stop",
             "EmergencyStopController", "EmergencyStopSettings", "start_end", speed_cap_break=True),
    TaskSpec(("直角转弯",), "right_turn",
             "RightTurnController", "TurnSettings", "path", speed_cap_break=True),
    TaskSpec(("U型弯", "U 型弯"), "u_turn",
             "UTurnController", "UTurnSettings", "path", speed_cap_break=True),
    TaskSpec(("连续转弯",), "continuous_turn",
             "ContinuousTurnController", "ContinuousTurnSettings", "path", speed_cap_break=True),
    TaskSpec(("环形转弯",), "ring_turn",
             "RingTurnController", "RingTurnSettings", "path", speed_cap_break=True),
    TaskSpec(("限速行驶",), "speed_limit",
             "SpeedLimitController", "SpeedLimitSettings", "path", speed_cap_break=True),
    TaskSpec(("匝道行驶",), "ramp_drive",
             "RampController", "RampSettings", "path", speed_cap_break=True),
    TaskSpec(("车辆变道",), "lane_change",
             "LaneChangeController", "LaneChangeSettings", "path", speed_cap_break=True),
    TaskSpec(("辅路驶入驶出", "辅路驶入、驶出"), "side_road",
             "SideRoadController", "SideRoadSettings", "path", speed_cap_break=True),
    TaskSpec(("环岛驶入驶出", "环岛驶入、驶出"), "roundabout",
             "RoundaboutController", "RoundaboutSettings", "path", speed_cap_break=True),
    TaskSpec(("左侧车道超车",), "overtake",
             "OvertakeController", "OvertakeSettings", "path", speed_cap_break=True),
    TaskSpec(("复杂路况超车",), "complex_overtake",
             "ComplexOvertakeController", "ComplexOvertakeSettings", "path", speed_cap_break=True),
    TaskSpec(("上下坡驻车",), "hill_parking",
             "HillParking", None, "hill", speed_cap_break=True),
    TaskSpec(("丁字路口通行",), "junction",
             "JunctionController", "JunctionSettings", "path", speed_cap_break=True),
    TaskSpec(("十字路口通行",), "crossroad",
             "CrossroadController", "CrossroadSettings", "intersection", speed_cap_break=True),
    TaskSpec(("无保护左转",), "unprotected_left_turn",
             "LeftTurnController", "LeftTurnSettings", "intersection", speed_cap_break=True),
    TaskSpec(("有行人右转",), "pedestrian_right_turn",
             "RightTurnController", "RightTurnSettings", "intersection", speed_cap_break=True),
    TaskSpec(("垂直车道泊车", "垂直泊车"), "perpendicular_parking",
             "ParkingController", "ParkingSettings", "parking"),
    TaskSpec(("平行车道泊车", "平行泊车"), "parallel_parking",
             "ParallelParkingController", "ParallelParkingSettings", "parking"),
    TaskSpec(("异形车道泊车", "异形泊车"), "angled_parking",
             "AngledParkingController", "AngledParkingSettings", "parking"),
    TaskSpec(("斜坡泊车",), "slope_parking",
             "ParkingController", "Settings", "slope"),
    TaskSpec(("绿灯禁行",), "green_no_entry",
             "IntersectionController", "Settings", "green", speed_cap_break=True),
    TaskSpec(("车辆汇入",), "merge",
             "MergeController", "Settings", "merge", speed_cap_break=True),
    TaskSpec(("车辆切出",), "cut_out",
             "CutOutController", "CutOutSettings", "path", speed_cap_break=True),
)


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


def all_specs() -> tuple[TaskSpec, ...]:
    return _TASKS


def load_module(spec: TaskSpec, part: str):
    """导入任务包中的指定模块，例如 ``controller`` 或 ``scene``。"""
    return importlib.import_module(f"{TASK_PACKAGE}.{spec.package}.{part}")


def controller_class(spec: TaskSpec):
    return getattr(load_module(spec, "controller"), spec.controller)


def settings_class(spec: TaskSpec):
    if spec.settings is None:
        return None
    return getattr(load_module(spec, "controller"), spec.settings)


def create_controller(task: str, **kwargs) -> Any:
    """按任务名创建控制器，只传入该控制器构造函数接受的参数。

    这是给离线仿真、单元测试和连续场景共用的便捷入口：

    .. code-block:: python

        from aic_algo import create_controller, get_spec
        path = ...
        controller = create_controller("直角转弯", path=path)
    """
    spec = get_spec(task)
    if spec is None:
        raise KeyError(f"未注册的任务：{task}")
    cls = controller_class(spec)
    accepted = set(inspect.signature(cls).parameters)
    return cls(**{name: value for name, value in kwargs.items() if name in accepted})


def make_settings(task: str, **overrides) -> Any | None:
    """按任务名创建默认参数，并覆盖显式给出的字段。"""
    spec = get_spec(task)
    if spec is None:
        raise KeyError(f"未注册的任务：{task}")
    cls = settings_class(spec)
    if cls is None:
        return None
    try:
        return cls(**overrides)
    except TypeError:
        return cls()
