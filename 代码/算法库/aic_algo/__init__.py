"""AIC 智能驾驶场景算法库：27 个场景元素的统一算法入口。

目录结构::

    aic_algo/
      core/        公共模型、几何、纵向控制、注册表、适配器、调度器
      tasks/       27 个任务包，每个包至少包含 controller.py

常用入口::

    from aic_algo import TASKS, get_task, create_controller, make_settings
    from aic_algo import PolylinePath, PedalTracker
    from aic_algo import ContinuousDispatcher, run_metacar, run_demo

    spec = get_task("直角转弯")
    controller = create_controller("直角转弯", path=path)
    command = controller.update(state, elapsed_s, step_s)
"""

from .core.adapters import build_adapter
from .core.dispatcher import ContinuousDispatcher
from .core.geometry import (
    PolylinePath,
    Projection,
    obb_overlap,
    obb_overlap_axes,
    point_in_obb,
    point_xy,
)
from .core.longitudinal import (
    PedalTracker,
    SignalPedalTracker,
    SoftLaunchPedalTracker,
)
from .core.model import AdapterContext, Command, Element, ElementAdapter, VehicleState
from .core.speed_cap import SpeedCapBreaker, SpeedCapSettings
from .core.registry import (
    TASK_PACKAGE,
    TaskSpec,
    all_specs,
    controller_class,
    create_controller,
    get_spec,
    load_module,
    make_settings,
    settings_class,
)
from .core.runner import run_metacar

#: 27 个任务的只读注册表。
TASKS: tuple[TaskSpec, ...] = all_specs()

#: ``get_task`` 是 ``get_spec`` 的易读别名。
get_task = get_spec

#: 离线演示（直行 → 直角转弯 → 变道）。
from .core.demo import run_demo  # noqa: E402  （放在导入末尾避免循环依赖）

__all__ = [
    "TASKS", "TASK_PACKAGE", "TaskSpec", "get_task", "get_spec", "all_specs",
    "create_controller", "make_settings", "controller_class", "settings_class",
    "load_module",
    "VehicleState", "Element", "Command", "AdapterContext", "ElementAdapter",
    "ContinuousDispatcher", "build_adapter", "run_metacar", "run_demo",
    "PolylinePath", "Projection", "point_xy", "obb_overlap", "obb_overlap_axes",
    "point_in_obb",
    "PedalTracker", "SoftLaunchPedalTracker", "SignalPedalTracker",
    "SpeedCapBreaker", "SpeedCapSettings",
]
