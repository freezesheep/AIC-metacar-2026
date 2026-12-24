"""连续场景调度使用的通用车辆状态、元素和控制数据结构。"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class VehicleState:
    """主车状态。坐标单位为米，航向为数学正方向（逆时针）弧度。"""

    x: float
    y: float
    yaw_rad: float
    speed_mps: float
    signed_speed_mps: float = 0.0
    z: float = 0.0
    length_m: float = 4.8
    width_m: float = 2.0
    travel_yaw_rad: float | None = None
    # 平台原始纵速以车头为正，不受航向或挡位影响。离线状态可只填 signed_speed_mps。
    longitudinal_speed_mps: float | None = None

    @property
    def longitudinal_speed(self) -> float:
        return self.signed_speed_mps if self.longitudinal_speed_mps is None else self.longitudinal_speed_mps


@dataclass(frozen=True)
class ObservedVehicle:
    """场景内其他车辆的位姿、速度与尺寸，使用米和秒。"""

    id: int
    x: float
    y: float
    yaw_rad: float
    vx_mps: float
    vy_mps: float
    length_m: float
    width_m: float


@dataclass
class Element:
    """连续场景中的一个场景元素。"""

    name: str
    start: tuple[float, float]
    end: tuple[float, float]
    route: tuple[tuple[float, float], ...] = ()
    start_z: float = 0.0
    end_z: float = 0.0
    index: int = 0

    @property
    def start_xy(self) -> tuple[float, float]:
        return self.start

    @property
    def end_xy(self) -> tuple[float, float]:
        return self.end


@dataclass
class Command:
    """各任务控制器输出归一化后的单帧控制。"""

    throttle: float = 0.0
    brake: float = 0.45
    steering: float = 0.0
    gear: str = "D"           # D / R / N / P
    phase: str = ""
    remaining_m: float = float("inf")
    target_speed_mps: float | None = None
    lateral_m: float = 0.0
    station_m: float = 0.0
    curvature_1pm: float = 0.0
    left_blinker: bool = False
    right_blinker: bool = False
    done: bool = False
    bumper_gap_m: float | None = None


@dataclass
class AdapterContext:
    """构建和运行元素适配器所需的共享上下文。"""

    element: Element
    static_data: object
    car: object
    route: tuple[tuple[float, float], ...] = ()
    message: object | None = None
    extra: dict = field(default_factory=dict)


class ElementAdapter:
    """场景元素适配器接口；上层调度器只依赖这个接口。"""

    name = "未命名元素"
    remaining_m = float("inf")

    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               message=None) -> Command:
        raise NotImplementedError
