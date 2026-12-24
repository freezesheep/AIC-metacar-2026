"""垂直车道泊车（附件一 2.21）的路径跟踪、倒车入库与驻车保持。

沿平台路线接近，再按真实车位轴线、车身尺寸和周边障碍选择对正位姿。
在倒车起点停稳后，依据实测车姿重新验算直退、圆弧及入位段。

若平台路线本身已经驶入空车位（路线终点落在车位矩形内），则直接沿
路线低速驶入并停车，不再执行倒车圆弧。
"""

import logging
import math
from dataclasses import dataclass, replace

from ...core.curve_planning import signed_path_curvature
from .drive import ApproachPedalTracker, PedalTracker, ReverseSpeed
from .geometry import PolylinePath, point_in_obb
from .planner import (
    BUFFER_M, TRACKING_BUFFER_M, first_obstacle, plan_from_pose, plan_staging,
    pose_clear, pose_obstacle, rear_position, reverse_path,
)
from .slots import OrientedSlot

logger = logging.getLogger(__name__)


def approach_curve_speed(path, station_m: float, stage_station_m: float, *,
                         limit_sq: float, decel: float, response: float,
                         lateral_accel_mps2: float | None = None) -> float:
    """交接前后使用同一进场曲率限速，按可用制动距离反推当前速度。"""
    lateral = min(1.8, lateral_accel_mps2 or math.inf)
    remaining = stage_station_m - station_m
    horizon = max(0.0, min(remaining, response + limit_sq / (2.0 * decel)))
    samples = max(1, math.ceil(horizon))
    # 使用等长弦，避免进场起点的短连接段被当作整个入弯半径。
    radius = min(4.0, 0.5 * stage_station_m)
    for index in range(samples + 1):
        ahead = horizon * index / samples
        center = max(radius, min(stage_station_m - radius, station_m + ahead))
        curvature = abs(signed_path_curvature(path, center, radius))
        if curvature > 1e-4:
            allowed_sq = max(1.0, lateral / curvature) + 2.0 * decel * max(0.0, ahead - response)
            limit_sq = min(limit_sq, allowed_sq)
    return math.sqrt(limit_sq)


@dataclass(frozen=True)
class ParkingSettings:
    """垂直泊车的可调参数，入口通过构造该对象修改。"""

    cruise_speed_kmh: float = 20.0            # 长距离前进接近车位的巡航速度
    approach_entry_speed_kmh: float = 18.0    # 连续场景交接点的速度上限
    route_guided_speed_kmh: float = 6.0       # 平台路线已含入库段时的最高车速
    park_speed_kmh: float = 2.5               # 倒车/前进入库时的最高车速
    entry_mode: str = "reverse"               # reverse：倒车入库；forward：车头朝内
    slot_depth_m: float = 5.3                 # 车位障碍物缺少尺寸时的默认深度
    slot_width_m: float = 2.7                 # 车位障碍物缺少尺寸时的默认宽度
    stage_overshoot_m: float = 0.5            # 倒车起点前多停的距离，抵消制动误差
    approach_decel_mps2: float = 0.8          # 接近倒车起点的规划减速度
    approach_margin_m: float = 0.12           # 接近阶段的速度包络余量
    hold_enter_speed_mps: float = 0.15        # 可以切换到下一阶段的车速
    maneuver_decel_mps2: float = 1.2          # 入库段的规划减速度
    maneuver_margin_m: float = 0.06           # 入库段的速度包络余量
    maneuver_finish_m: float = 0.10           # 距圆弧终点该距离内进入驻车
    max_short_m: float = 0.30                 # 起步点偏差超过该值先重新对准
    lane_heading_hold_m: float = 2.5          # 距倒车起点该距离内保持车道航向
    lookahead_min_m: float = 1.6              # 纯跟踪最小前视距离
    lookahead_speed_gain_s: float = 0.6       # 前视距离随车速增加的比例
    lookahead_max_m: float = 3.5              # 前视距离上限
    wheelbase_m: float = 2.7                  # 主车轴距
    wheel_angle_per_steer_rad: float = 0.70   # 方向盘 ±1 对应的前轮转角
    max_steering: float = 0.95                # 方向盘绝对值上限
    steering_slew_per_s: float = 2.5          # 方向盘变化率上限
    straighten_time_s: float = 1.5            # 到位后停稳+回正的最长时间
    final_arc_assist_m: float = 1.0           # 圆弧末段改用前馈 + 航向修正的距离
    final_heading_gain: float = 2.0           # 圆弧末段航向误差到方向盘的增益
    dock_enter_m: float = 3.0                 # 距车位该距离内切换到精细入库
    dock_speed_mps: float = 0.35              # 精细入库目标速度上限
    dock_along_tol_m: float = 0.03            # 精细入库路径末端判定距离
    dock_align_gain: float = 8.0              # 到位后低速摆正车头的航向增益
    dock_path_heading_gain: float = 2.0       # 沿入库路径跟踪的航向误差增益
    dock_timeout_s: float = 20.0              # 精细入库最长时间
    blinker_distance_m: float = 30.0          # 距入库点该距离内打开对应转向灯
    target_drop_rate_mps2: float = 1.2        # 目标车速最大下降率
    target_rise_rate_mps2: float = 1.0        # 目标车速最大上升率
    hold_time_s: float = 5.0                  # 评分要求的驻车保持时间
    hold_brake: float = 1.0                   # 驻车保持制动力
    hold_brake_ramp_per_s: float = 1.0        # 驻车制动力上升率
    quiet_speed_mps: float = 0.05             # 计入驻车保持的车速上限
    quiet_accel_mps2: float = 0.30            # 计入驻车保持的加速度上限
    maneuver_timeout_s: float = 90.0          # 入库段最长时间，防止原地打转
    min_lateral_m: float = 2.0                # 车位中心到车道的最小距离
    max_lateral_m: float = 15.0               # 车位中心到车道的最大距离
    ego_length_m: float = 4.6
    ego_width_m: float = 1.8
    rear_axle_offset_m: float = 0.0           # 定位参考点在等效后轴前方的距离
    curve_lateral_accel_mps2: float = math.inf  # 全局道路弯速限制，进场时另取 1.8 的较小值

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) and value > 0.0
                   for value in (self.ego_length_m, self.ego_width_m)):
            raise ValueError("主车尺寸无效。")
        if not 0.0 <= self.rear_axle_offset_m <= 0.5 * self.ego_length_m:
            raise ValueError("定位参考点到后轴的距离无效。")
        if not self.curve_lateral_accel_mps2 > 0.0:
            raise ValueError("进场弯道横向加速度上限须为正值。")
        if not (math.isfinite(self.cruise_speed_kmh) and self.cruise_speed_kmh > 0.0):
            raise ValueError("巡航速度应为正的有限数值。")
        if not (math.isfinite(self.approach_entry_speed_kmh) and self.approach_entry_speed_kmh > 0.0):
            raise ValueError("进场交接速度应为正的有限数值。")
        if not 0.0 < self.route_guided_speed_kmh <= self.cruise_speed_kmh:
            raise ValueError("路线引导入库速度应大于 0 且不超过巡航速度。")
        if not 0.0 < self.park_speed_kmh < self.cruise_speed_kmh:
            raise ValueError("泊车速度应大于 0 且低于巡航速度。")
        if self.entry_mode not in ("reverse", "forward"):
            raise ValueError("entry_mode 应为 reverse 或 forward。")
        if not 2.0 <= self.slot_depth_m <= 12.0:
            raise ValueError("默认车位深度应在 2~12 m 内。")
        if not 1.5 <= self.slot_width_m <= 6.0:
            raise ValueError("默认车位宽度应在 1.5~6 m 内。")
        if not 0.0 <= self.stage_overshoot_m <= 2.0:
            raise ValueError("倒车起点余量应在 0~2 m 内。")
        if not 0.2 <= self.approach_decel_mps2 <= 3.0:
            raise ValueError("接近段规划减速度应在 0.2~3 m/s² 内。")
        if not 0.0 <= self.approach_margin_m <= 0.5:
            raise ValueError("接近段速度余量应在 0~0.5 m 内。")
        if not 0.02 <= self.hold_enter_speed_mps <= 0.4:
            raise ValueError("阶段切换车速应在 0.02~0.4 m/s 内。")
        if not 0.2 <= self.maneuver_decel_mps2 <= 3.0:
            raise ValueError("入库段规划减速度应在 0.2~3 m/s² 内。")
        if not 0.0 <= self.maneuver_margin_m <= 0.3:
            raise ValueError("入库段速度余量应在 0~0.3 m 内。")
        if not 0.02 <= self.maneuver_finish_m <= 0.5:
            raise ValueError("入库终点判定距离应在 0.02~0.5 m 内。")
        if not 0.05 <= self.max_short_m <= 1.0:
            raise ValueError("起步点允许偏差应在 0.05~1 m 内。")
        if not 0.3 <= self.lane_heading_hold_m <= 8.0:
            raise ValueError("车道航向保持距离应在 0.3~8 m 内。")
        if not 0.5 < self.lookahead_min_m < self.lookahead_max_m:
            raise ValueError("前视距离应满足 0.5 < 最小值 < 最大值。")
        if not 0.0 < self.wheelbase_m <= 6.0:
            raise ValueError("轴距应在 (0, 6] m 内。")
        if not 0.0 < self.wheel_angle_per_steer_rad <= 1.2:
            raise ValueError("方向盘到前轮转角的比例应在 (0, 1.2] 内。")
        if not 0.0 < self.max_steering <= 1.0:
            raise ValueError("方向盘上限应在 (0, 1] 内。")
        if not 0.0 < self.steering_slew_per_s:
            raise ValueError("方向盘变化率应大于 0。")
        if not 0.2 <= self.straighten_time_s <= 2.0:
            raise ValueError("方向盘回正时间应在 0.2~2 s 内。")
        if not 0.3 <= self.final_arc_assist_m <= 5.0:
            raise ValueError("圆弧末段修正距离应在 0.3~5 m 内。")
        if not 0.2 <= self.final_heading_gain <= 4.0:
            raise ValueError("圆弧末段航向增益应在 0.2~4 内。")
        if not 0.3 <= self.dock_enter_m <= 3.0:
            raise ValueError("精细入库切换距离应在 0.3~3 m 内。")
        if not 0.1 <= self.dock_speed_mps <= 1.2:
            raise ValueError("精细入库速度应在 0.1~1.2 m/s 内。")
        if not 0.02 <= self.dock_along_tol_m <= 0.3:
            raise ValueError("精细入库末端判定距离应在 0.02~0.3 m 内。")
        if not 1.0 <= self.dock_align_gain <= 8.0:
            raise ValueError("精细入库摆正航向增益应在 1~8 内。")
        if not 0.5 <= self.dock_path_heading_gain <= 5.0:
            raise ValueError("精细入库路径航向增益应在 0.5~5 内。")
        if not 2.0 <= self.dock_timeout_s <= 40.0:
            raise ValueError("精细入库超时应在 2~40 s 内。")
        if not 5.0 <= self.blinker_distance_m <= 80.0:
            raise ValueError("转向灯提前距离应在 5~80 m 内。")
        if not (0.0 < self.target_drop_rate_mps2
                and 0.0 < self.target_rise_rate_mps2):
            raise ValueError("目标车速的升降率应大于 0。")
        if self.hold_time_s < 5.0:
            raise ValueError("驻车保持时间不得少于评分要求的 5 s。")
        if not 0.2 <= self.hold_brake <= 1.0:
            raise ValueError("驻车保持制动力应在 0.2~1.0 内。")
        if not 0.2 <= self.hold_brake_ramp_per_s <= 3.0:
            raise ValueError("驻车制动力上升率应在 0.2~3 /s 内。")
        if not 0.0 <= self.quiet_speed_mps <= 0.2:
            raise ValueError("驻车静止车速阈值应在 0~0.2 m/s 内。")
        if not 0.0 < self.quiet_accel_mps2 <= 1.0:
            raise ValueError("驻车静止加速度阈值应在 (0, 1] m/s² 内。")
        if not 10.0 <= self.maneuver_timeout_s <= 150.0:
            raise ValueError("入库段超时应在 10~150 s 内。")
        if not (0.5 <= self.min_lateral_m < self.max_lateral_m <= 30.0):
            raise ValueError("车位横向距离范围无效。")

    @property
    def cruise_speed_mps(self) -> float:
        return self.cruise_speed_kmh / 3.6

    @property
    def route_guided_speed_mps(self) -> float:
        return self.route_guided_speed_kmh / 3.6

    @property
    def park_speed_mps(self) -> float:
        return self.park_speed_kmh / 3.6


@dataclass(frozen=True)
class VehicleState:
    """主车状态：坐标 m，航向为数学正方向弧度，速度带符号。"""

    x: float
    y: float
    yaw_rad: float
    speed_mps: float
    length_m: float = 4.6
    width_m: float = 1.8


@dataclass(frozen=True)
class Control:
    """一帧控制输出，``gear`` 由 runner 映射到 GearMode。"""

    throttle: float
    brake: float
    steering: float
    gear: str                      # drive / reverse / parking
    stage: str                     # route / approach / prep / maneuver / dock / straighten / hold
    phase: str                     # 更细的中文状态，便于日志阅读
    remaining_m: float             # 当前运动路径的剩余弧长
    target_speed_mps: float
    slot_distance_m: float         # 车中心到车位中心的距离
    slot_heading_error_deg: float  # 车头与目标姿态的航向差
    hold_elapsed_s: float
    done: bool = False
    slot_id: int | None = None
    left_blinker: bool = False
    right_blinker: bool = False
    lateral_m: float = 0.0


@dataclass(frozen=True)
class ParkingPlan:
    """构造阶段确定的泊车几何，供 runner 写日志与核对。"""

    entry: str
    route_guided: bool
    stage_station_m: float
    stage_point: tuple[float, float]
    maneuver_start: tuple[float, float] | None
    final_nose_rad: float
    notes: tuple[str, ...] = ()


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class ParkingController:
    """垂直泊车状态机：route/approach → prep → maneuver → hold。"""

    _ACCEL_FILTER_RATE = 0.25
    _STOP_DECEL_MPS2 = 2.5
    _STOP_BRAKE_GAIN = 45.0  # 平台实跑稳态制动 0.14 时减速度约 6.4 m/s²

    def __init__(self, path: PolylinePath, slot: OrientedSlot,
                 settings: ParkingSettings, objects=(), road_edges=()) -> None:
        self.settings = settings
        self.slot = slot
        if not math.isfinite(slot.lateral_m):
            raise ValueError("车位中心到车道的距离无效。")

        cx, cy = slot.slot.x, slot.slot.y
        ux, uy = slot.along
        nx, ny = slot.inward
        self.center = (cx, cy)
        self.lane_heading = slot.along_heading_rad
        self.h = slot.lateral_m
        self.entry = settings.entry_mode
        # 车道方向与车位内向的叉积：正值表示车位在行驶方向左侧。
        self.blinker_left = (ux * ny - uy * nx) > 0.0
        self.notes: list[str] = []
        self.road_edges = tuple(road_edges)
        self.obstacles = self._near_slot_objects(objects)
        self.lane_path = path
        self.staging = None
        self.stage_heading = self.lane_heading
        self.checked_obstacles = None
        self.approach_waiting = False
        self.retry_stopped_s = 0.0
        self.last_blocker = None
        self.block_reason: str | None = None
        self.block_brake = 0.0
        self.reverse_speed = ReverseSpeed()
        self.reverse_progress_m = 0.0
        self.reverse_stall_s = 0.0
        self.gear_echo: str | None = None

        # 两种情况直接沿路线入库：路线终点在车位内，或车位中心正好落在
        # 路线上（平台路线已经驶入目标车位，只是可能继续延伸到车位外）。
        path_end = path.points[-1]
        end_heading = path.point_at(path.length_m)[2]
        end_inside = point_in_obb(
            path_end[0], path_end[1], cx, cy,
            (slot.inward, slot.along),
            (0.5 * slot.depth_m, 0.5 * slot.cross_m), 0.8,
        )
        route_guided = end_inside or slot.on_path
        self.route_guided = route_guided
        if not route_guided and not (
                settings.min_lateral_m <= self.h <= settings.max_lateral_m):
            raise ValueError(
                f"车位中心到车道的距离 {self.h:.2f} m 超出可泊范围。"
            )

        if route_guided:
            self.path = path
            if slot.on_path:
                # 停在车位中心在路线上的投影处，而不是路线终点，避免路线
                # 继续延伸时把车带出车位。
                self.stage_station_m = _clamp(
                    slot.lane_station_m, 0.0, path.length_m
                )
                self.notes.append(
                    "车位中心落在平台路线上，沿路线直接驶入至车位中心"
                )
            else:
                self.stage_station_m = path.length_m
                self.notes.append("平台路线已包含入库段，沿路线直接驶入")
            self.stage_point = path.point_at(self.stage_station_m)[:2]
            self.maneuver_start = None
            self.final_nose_rad = path.point_at(self.stage_station_m)[2]
            self.plan_entry = "route"
        else:
            if self.entry == "reverse":
                start = (cx + ux * self.h - nx * self.h,
                         cy + uy * self.h - ny * self.h)
                stage_station = path.project(*start).station_m \
                    + settings.stage_overshoot_m
            else:
                start = (cx - ux * self.h - nx * self.h,
                         cy - uy * self.h - ny * self.h)
                stage_station = path.project(*start).station_m \
                    - settings.stage_overshoot_m
            start_projection = path.project(*start)
            if start_projection.distance_m > 1.5:
                self.notes.append(
                    f"入库起点偏离车道中心线 {start_projection.distance_m:.2f} m"
                )

            if stage_station > path.length_m:
                path = path.extend_straight(
                    stage_station - path.length_m + 2.0
                )
                self.notes.append("平台路线长度不足，已沿末端切向延伸")
            self.stage_station_m = _clamp(stage_station, 0.0, path.length_m)
            self.path = path
            self.stage_point = path.point_at(self.stage_station_m)[:2]
            self.maneuver_start = start
            self.final_nose_rad = math.atan2(-ny, -nx) \
                if self.entry == "reverse" else math.atan2(ny, nx)
            self.plan_entry = self.entry

        if self.entry == "reverse" and not route_guided:
            staging = plan_staging(path, slot, settings, self.obstacles)
            if staging is None:
                self.block_reason = "无法找到满足转弯半径和车身净距的倒车起点"
                self._log_obstacle("初始进场", first_obstacle(
                    path, self.obstacles, settings.ego_length_m, settings.ego_width_m,
                    center_offset_m=settings.rear_axle_offset_m,
                ))
            else:
                self._set_staging(staging)

        self.plan = ParkingPlan(
            entry=self.plan_entry,
            route_guided=route_guided,
            stage_station_m=self.stage_station_m,
            stage_point=self.stage_point,
            maneuver_start=self.maneuver_start,
            final_nose_rad=self.final_nose_rad,
            notes=tuple(self.notes),
        )

        self.phase = "route" if route_guided else "approach"
        self._approach_tracker = ApproachPedalTracker()
        self.tracker = PedalTracker()
        self.steering = 0.0
        self.last_station: float | None = None
        self.lateral_m = 0.0
        self.last_speed: float | None = None
        self.state_x = 0.0
        self.state_y = 0.0
        self.state_yaw = 0.0
        self.motion_sign = 1.0
        self.stop_elapsed_s = 0.0
        self.accel_filtered = 0.0
        self.previous_target: float | None = None
        self.maneuver_path: PolylinePath | None = None
        self.arc_feedforward_sign = 1.0
        self.maneuver_started_s: float | None = None
        self.prep_elapsed_s = 0.0
        self.prep_park_elapsed_s = 0.0
        self.end_zone_elapsed_s = 0.0
        self.hold_phase_elapsed_s = 0.0
        self.align_retries = 0
        self.hold_elapsed = 0.0
        self.hold_brake = 0.0
        self.straighten_elapsed_s = 0.0
        self.straighten_gear = "drive"
        self.dock_elapsed_s = 0.0
        self.dock_path: PolylinePath | None = None
        self.dock_last_station: float | None = None
        self.done = False

    @property
    def road_tracker(self) -> ApproachPedalTracker | None:
        return self._approach_tracker if self.phase in ("approach", "route") else None

    # ------------------------------------------------------------------ 主循环
    def update(self, state: VehicleState, elapsed_s: float,
               step_s: float, *, objects=None, gear_echo: str | None = None,
               brake_echo: float | None = None, throttle_echo: float | None = None) -> Control:
        if not all(math.isfinite(v) for v in (
            state.x, state.y, state.yaw_rad, state.speed_mps,
            state.length_m, state.width_m, elapsed_s, step_s,
        )):
            raise ValueError("收到无效的车辆位置、航向、速度或仿真时间。")
        if min(state.length_m, state.width_m) <= 0.0:
            raise ValueError("主车尺寸无效。")
        if step_s <= 0.0 or step_s > 1.0:
            raise ValueError("仿真步长应在 (0, 1] s 内。")

        self.state_x, self.state_y, self.state_yaw = (
            state.x, state.y, state.yaw_rad
        )
        self.gear_echo = gear_echo
        self.motion_sign = -1.0 if state.speed_mps < 0.0 else 1.0
        if objects is not None:
            self.obstacles = self._near_slot_objects(objects)
        speed = abs(state.speed_mps)
        if self.last_speed is not None:
            raw_accel = (speed - self.last_speed) / step_s
            self.accel_filtered += self._ACCEL_FILTER_RATE * (
                raw_accel - self.accel_filtered
            )
        self.last_speed = speed

        if self.block_reason is not None:
            # 只有进场临时受阻可以重试。倒车偏离、超时等故障继续保持停车。
            can_retry = self.phase == "approach" and self.entry == "reverse" and (
                self.approach_waiting or self.staging is None
            )
            if can_retry and speed <= 0.05 and gear_echo in (None, "P", "D"):
                self.retry_stopped_s += step_s
            else:
                self.retry_stopped_s = 0.0
            if self.retry_stopped_s < 0.4:
                return self._blocked_output(speed, step_s)
            self.retry_stopped_s = 0.0
            if not self._replan_approach(state):
                return self._blocked_output(speed, step_s)
            self.approach_waiting = False
            self.block_reason = None
            self.block_brake = 0.0
            self.previous_target = 0.0
            self._approach_tracker.resync(0.0, speed)
        if self.done:
            return self._hold_output("已完成")

        if self.phase == "route":
            return self._route_guided_update(state, speed, step_s, elapsed_s, brake_echo, throttle_echo)
        if self.phase == "approach":
            return self._approach_update(state, speed, step_s, elapsed_s, brake_echo, throttle_echo)
        if self.phase == "prep":
            return self._prep_update(state, speed, step_s)
        if self.phase == "maneuver":
            return self._maneuver_update(state, speed, step_s)
        if self.phase == "dock":
            return self._dock_update(state, speed, step_s)
        if self.phase == "straighten":
            return self._straighten_update(state, speed, step_s)
        return self._hold_update(speed, step_s)

    def _near_slot_objects(self, objects):
        # 泊车规划只看车位周围，停车净距还要检查当前车身附近的障碍。
        solids = tuple(obj for obj in objects if obj.kind != "slot")
        self.brake_obstacles = solids + self.road_edges
        return tuple(obj for obj in solids
                     if math.hypot(obj.x - self.center[0], obj.y - self.center[1]) <= 16.0
                     ) + self.road_edges

    def _set_staging(self, staging) -> None:
        self.staging = staging
        self.path = staging.approach
        self.stage_station_m = self.path.length_m
        self.stage_point = staging.stage_xy
        self.stage_heading = staging.heading_rad
        self.maneuver_start = staging.reverse.point_at(staging.lead_m)[:2]

    def _log_obstacle(self, section, obj) -> None:
        if obj is None:
            return
        kind = "道路边界" if obj in self.road_edges else obj.kind
        key = (section, kind, obj.id)
        if key == self.last_blocker:
            return
        self.last_blocker = key
        logger.warning(
            "车位 #%s %s受阻：%s #%s 位于 (%.2f, %.2f)，航向 %.1f°，尺寸 %.2f×%.2f m",
            self.slot.slot.id, section, kind, obj.id, obj.x, obj.y,
            math.degrees(obj.yaw_rad), obj.length_m, obj.width_m,
        )

    def _staging_obstacle(self, station_m):
        dims = self.obstacles, self.settings.ego_length_m, self.settings.ego_width_m
        offset = self.settings.rear_axle_offset_m
        obj = first_obstacle(self.path, *dims, start_m=station_m, center_offset_m=offset)
        if obj is not None:
            self._log_obstacle("前进对正", obj)
            return obj
        obj = first_obstacle(self.staging.reverse, *dims, reverse=True, center_offset_m=offset,
                             buffer_m=TRACKING_BUFFER_M if offset else BUFFER_M)
        self._log_obstacle("计划倒车", obj)
        if obj is not None:
            # 若只影响倒车圆弧，优先在原起点调整直退距离，避免无谓刹停。
            alternative = self._fit_reverse((*self.stage_point, self.stage_heading))
            if alternative is not None:
                path, lead = alternative
                self.staging = replace(self.staging, reverse=path, lead_m=lead)
                self.maneuver_start = path.point_at(lead)[:2]
                self.plan = replace(self.plan, maneuver_start=self.maneuver_start)
                logger.info("车位 #%s 保留对正路线，直退距离改为 %.2f m", self.slot.slot.id, lead)
                return None
        return obj

    def _replan_approach(self, state) -> bool:
        offset = self.settings.rear_axle_offset_m
        x, y = rear_position(state.x, state.y, state.yaw_rad, offset)
        if self.staging is None:
            # 起点即被占用时保留远端推荐线路，避免跨过尚未通过的路障。
            station = self.lane_path.project(x, y).station_m
            staging = plan_staging(self.lane_path, self.slot, self.settings, self.obstacles, station)
        else:
            staging = plan_from_pose(self.slot, (x, y, state.yaw_rad), self.settings, self.obstacles)
        if staging is None:
            if self.approach_waiting:
                projection = self.path.project(x, y)
                # 接近倒车起点时已无距离再横移。原路线解禁且车身仍贴合时可继续。
                if (self._staging_obstacle(projection.station_m) is None
                        and projection.distance_m <= 0.08
                        and abs(math.remainder(state.yaw_rad - projection.heading_rad,
                                               math.tau)) <= math.radians(2.0)
                        and pose_clear(state.x, state.y, state.yaw_rad, self.obstacles,
                                       state.length_m, state.width_m)):
                    self.last_station = projection.station_m
                    self.last_blocker = None
                    return True
            return False
        self._set_staging(staging)
        self.plan = replace(self.plan, stage_station_m=self.stage_station_m,
                            stage_point=self.stage_point, maneuver_start=self.maneuver_start)
        self.last_station = None
        self.checked_obstacles = None
        self.last_blocker = None
        logger.info(
            "车位 #%s 从当前后轴 (%.2f, %.2f) 重规划，倒车起点 (%.2f, %.2f)，航向 %.1f°",
            self.slot.slot.id, x, y, *self.stage_point, math.degrees(self.stage_heading),
        )
        return True

    def plan_summary(self) -> str:
        slot = self.slot
        entry_text = {
            "reverse": "倒车入库", "forward": "车头朝内",
            "route": "沿平台路线入库",
        }[self.plan.entry]
        stage = self.plan.stage_point
        text = (
            f"目标车位 #{slot.slot.id} 中心 ({slot.slot.x:.2f}, {slot.slot.y:.2f})，"
            f"深度 {slot.depth_m:.2f} m / 宽度 {slot.cross_m:.2f} m，"
            f"距车道 {self.h:.2f} m，入位方式 {entry_text}；"
            f"停车阶段弧长 {self.plan.stage_station_m:.2f} m，"
            f"停车点 ({stage[0]:.2f}, {stage[1]:.2f})"
        )
        for note in self.notes:
            text += f"；{note}"
        return text

    # ---------------------------------------------------------- 路线直接入库
    def _route_guided_update(self, state: VehicleState, speed: float,
                             step_s: float, elapsed_s: float, brake_echo, throttle_echo) -> Control:
        projection = self.path.project(state.x, state.y, self.last_station)
        self.last_station = projection.station_m
        remaining = self.stage_station_m - projection.station_m
        if remaining <= self.settings.maneuver_finish_m:
            self.end_zone_elapsed_s += step_s
            # 平台低速回显可能长期在 0.2 m/s 左右跳动；已在终点区内停留
            # 1 s 时按车辆已到位处理，避免一直等不到低车速。
            if speed <= self.settings.hold_enter_speed_mps \
                    or self.end_zone_elapsed_s >= 1.0:
                return self._finish_motion(state, speed, "drive", step_s)
        else:
            self.end_zone_elapsed_s = 0.0

        target = self._speed_envelope(
            remaining, self.settings.maneuver_decel_mps2,
            self.settings.maneuver_margin_m,
            self.settings.route_guided_speed_mps,
        )
        target = self._slew_target(target, step_s)
        steering = self._forward_steering(
            state, projection.station_m, remaining, speed, step_s,
            self.settings.route_guided_speed_mps, hold_lane_heading=False,
            station_limit=self.stage_station_m,
        )
        throttle, brake = self._approach_tracker.drive(
            target, state, elapsed_s, step_s, self.gear_echo, brake_echo, throttle_echo,
        )
        return self._output(
            throttle, brake, steering, "drive", "route", self._approach_tracker.launch_phase or "沿路线入库",
            remaining, target,
        )

    # ------------------------------------------------------------ 接近与对准
    def _approach_update(self, state: VehicleState, speed: float,
                         step_s: float, elapsed_s: float, brake_echo, throttle_echo) -> Control:
        offset = self.settings.rear_axle_offset_m if self.staging is not None else 0.0
        x, y = rear_position(state.x, state.y, state.yaw_rad, offset)
        projection = self.path.project(x, y, self.last_station)
        self.last_station = projection.station_m
        self.lateral_m = projection.lateral_m
        remaining = self.stage_station_m - projection.station_m
        if self.staging is not None and remaining <= 26.0:
            # 障碍物晚出现也要验算剩余进场段和倒车段，静态场景避免重复搜索。
            blocker = pose_obstacle(state.x, state.y, state.yaw_rad, self.obstacles,
                                    state.length_m, state.width_m)
            if blocker is not None:
                self._log_obstacle("当前车身", blocker)
            elif self.checked_obstacles != self.obstacles:
                self.checked_obstacles = self.obstacles
                blocker = self._staging_obstacle(projection.station_m)
            if blocker is not None:
                # 高速或车身已大幅偏离时，先停稳再按实际位置重建对正曲线。
                if speed > 4.5 or projection.distance_m > 1.0 or not self._replan_approach(state):
                    self.approach_waiting = True
                    self.block_reason = "车位进场轨迹受阻，停车等待重新规划"
                    return self._blocked_output(speed, step_s)
                projection = self.path.project(x, y)
                self.last_station = projection.station_m
                self.lateral_m = projection.lateral_m
                remaining = self.stage_station_m - projection.station_m
        if remaining <= self.settings.approach_margin_m \
                and speed <= self.settings.hold_enter_speed_mps:
            self.phase = "prep"
            self.prep_elapsed_s = 0.0
            self.prep_park_elapsed_s = 0.0
            self.tracker.update(0.0, speed, step_s)
            return self._output(
                0.0, 0.04, self.steering, "drive", "prep", "入库前停车",
                max(0.0, remaining), 0.0,
            )

        target = self._slew_target(self._approach_speed(projection.station_m, remaining, speed), step_s)
        if self.staging is not None and remaining <= 16.0:
            steering = self._track_parking_path(self.path, projection, state.yaw_rad, step_s)
        else:
            steering = self._forward_steering(
                replace(state, x=x, y=y), projection.station_m, remaining, speed, step_s,
                self.settings.cruise_speed_mps,
                hold_lane_heading=self.staging is None,
            )
        throttle, brake = self._approach_tracker.drive(
            target, state, elapsed_s, step_s, self.gear_echo, brake_echo, throttle_echo,
        )
        return self._output(
            throttle, brake, steering, "drive", "approach", self._approach_tracker.launch_phase or "接近车位",
            remaining, target,
        )

    def _approach_speed(self, station_m: float, remaining: float, speed: float) -> float:
        """沿进场路线反推减速距离，并在进入最后 6 m 前降到对正速度。"""
        decel = self.settings.approach_decel_mps2
        limit_sq = self._speed_envelope(
            remaining, decel, self.settings.approach_margin_m, self.settings.cruise_speed_mps,
        )**2
        response = 0.35 * max(speed, math.sqrt(limit_sq))
        if self.staging is not None:
            alignment_sq = 1.2**2 + 2.0 * decel * max(0.0, remaining - 6.0 - response)
            limit_sq = min(limit_sq, alignment_sq)
        return approach_curve_speed(
            self.path, station_m, self.stage_station_m, limit_sq=limit_sq, decel=decel, response=response,
            lateral_accel_mps2=self.settings.curve_lateral_accel_mps2,
        )

    def _prep_update(self, state: VehicleState, speed: float,
                     step_s: float) -> Control:
        if self.staging is not None:
            return self._prepare_reverse(state, speed, step_s)
        self.prep_elapsed_s += step_s
        if speed > 0.05:
            self.prep_park_elapsed_s = 0.0
            if self.gear_echo == "P":
                return self._output(0.0, 0.0, self.steering, "parking", "prep",
                                    "驻车对准", 0.0, 0.0)
            # 蠕行未消失时小幅增加保持力，不能超时后直接带速挂 P。
            creep_brake = min(0.055, 0.035 + 0.01 * self.prep_elapsed_s)
            brake = max(creep_brake, self._stop_brake(speed, step_s, max(0.0, -self.tracker.pedal)))
            self.tracker.pedal = -brake
            return self._output(
                0.0, brake, self.steering, "drive", "prep", "等待停稳",
                0.0, 0.0,
            )
        self.prep_park_elapsed_s += step_s
        self.tracker.update(0.0, speed, step_s)
        if self.prep_park_elapsed_s < 0.3:
            return self._output(
                0.0, 0.0, self.steering, "parking", "prep", "驻车对准",
                0.0, 0.0,
            )

        problem = self._check_start_offset(state)
        if problem is not None:
            if self._retry_alignment(problem):
                return self._output(
                    0.0, 0.0, self.steering, "drive", "approach", "重新对准",
                    0.0, 0.0,
                )
        error = self._build_maneuver_path(state)
        if error is not None:
            self.notes.append(error)
            self.block_reason = error
            return self._blocked_output(speed, step_s)

        self.phase = "maneuver"
        self.maneuver_started_s = 0.0
        self.last_station = None
        self.previous_target = 0.0
        self.end_zone_elapsed_s = 0.0
        # 切挡首帧不加油，只保留少量制动，避免带速换挡。
        gear = "reverse" if self.entry == "reverse" else "drive"
        return self._output(
            0.0, 0.035, self.steering, gear, "maneuver", "开始入库",
            self.maneuver_path.length_m if self.maneuver_path else 0.0, 0.0,
        )

    def _fit_reverse(self, pose):
        for lead in (self.staging.lead_m, 0.50, 0.35, 0.20, 0.85, 1.10, 1.40, 1.65):
            path = reverse_path(self.slot, pose, self.settings, self.obstacles, lead)
            if path is not None:
                return path, lead
        return None

    def _prepare_reverse(self, state: VehicleState, speed: float, step_s: float) -> Control:
        if speed > 0.05:
            self.prep_park_elapsed_s = 0.0
            if self.gear_echo == "P":
                return self._output(0.0, 0.0, self.steering, "parking", "prep",
                                    "驻车对准", 0.0, 0.0)
            return self._output(0.0, min(0.09, 0.04 + speed * 0.12),
                                self.steering, "drive", "prep", "入库前停稳", 0.0, 0.0)
        self.prep_park_elapsed_s += step_s
        if self.prep_park_elapsed_s < 0.25 or self.gear_echo not in (None, "P"):
            return self._output(0.0, 0.0, self._apply_steering(0.0, step_s),
                                "parking", "prep", "驻车对准", 0.0, 0.0)
        fitted = self._fit_reverse((state.x, state.y, state.yaw_rad))
        if fitted is None:
            # 在挂 P 等待回显期间也可能有车辆临时进入倒车区域。保持驻车，
            # 仅在实际位姿的完整倒车轨迹重新验算通过后才允许切 R。
            offset = self.settings.rear_axle_offset_m
            obj = first_obstacle(self.staging.reverse, self.obstacles, state.length_m,
                                 state.width_m, reverse=True, center_offset_m=offset,
                                 buffer_m=TRACKING_BUFFER_M if offset else BUFFER_M)
            if obj is not None:
                self._log_obstacle("换挡前倒车", obj)
                return self._output(0.0, 0.0, 0.0, "parking", "prep",
                                    "倒车区域受阻，等待净距", 0.0, 0.0)
            self.block_reason = "实际停车位姿无法安全倒入，已停止入库"
            return self._blocked_output(speed, step_s)
        self.maneuver_path, _ = fitted
        self.phase = "maneuver"
        self.last_station = None
        self.previous_target = 0.0
        self.maneuver_started_s = 0.0
        self.reverse_speed = ReverseSpeed()
        self.tracker.reset()
        return self._output(0.0, 0.0, 0.0, "reverse", "maneuver", "开始入库",
                            self.maneuver_path.length_m, 0.0)

    def _nominal_start(self) -> tuple[float, float]:
        cx, cy = self.center
        ux, uy = self.slot.along
        nx, ny = self.slot.inward
        if self.entry == "reverse":
            return (cx + ux * self.h - nx * self.h,
                    cy + uy * self.h - ny * self.h)
        return (cx - ux * self.h - nx * self.h,
                cy - uy * self.h - ny * self.h)

    def _check_start_offset(self, state: VehicleState) -> str | None:
        ux, uy = self.slot.along
        start = self._nominal_start()
        delta = (state.x - start[0]) * ux + (state.y - start[1]) * uy
        if self.entry == "reverse" and delta < -self.settings.max_short_m:
            return "车辆尚未到达倒车起点"
        if self.entry == "forward" and delta > self.settings.max_short_m:
            return "车辆已越过前进入库起点"
        return None

    def _retry_alignment(self, reason: str) -> bool:
        self.align_retries += 1
        if self.align_retries > 2:
            self.notes.append(f"多次对准失败：{reason}，按现有位置继续")
            return False
        if self.entry == "reverse":
            self.stage_station_m = min(
                self.path.length_m, self.stage_station_m + 0.35
            )
        else:
            self.stage_station_m = max(0.0, self.stage_station_m - 0.35)
        self.phase = "approach"
        self._approach_tracker.reset()
        self.last_station = None
        self.previous_target = None
        self.prep_elapsed_s = 0.0
        self.prep_park_elapsed_s = 0.0
        self.notes.append(f"{reason}，停车点调整到 {self.stage_station_m:.2f} m")
        return True

    # ------------------------------------------------------------ 入库段控制
    def _maneuver_update(self, state: VehicleState, speed: float,
                         step_s: float) -> Control:
        if self.staging is not None:
            return self._reverse_update(state, speed, step_s)
        assert self.maneuver_path is not None
        if self.maneuver_started_s is not None:
            self.maneuver_started_s += step_s
        if self.maneuver_started_s is not None \
                and self.maneuver_started_s > self.settings.maneuver_timeout_s:
            self.block_reason = "入库段超时，已停止入库"
            self.notes.append(self.block_reason)
            return self._blocked_output(speed, step_s)

        projection = self.maneuver_path.project(
            state.x, state.y, self.last_station
        )
        self.last_station = projection.station_m
        remaining = self.maneuver_path.length_m - projection.station_m
        slot_distance = math.hypot(self.center[0] - state.x,
                                   self.center[1] - state.y)
        if remaining <= self.settings.dock_enter_m \
                or slot_distance <= self.settings.dock_enter_m:
            # 末段直接以车位中心/车位长轴为目标做闭环，避免路径投影
            # 已到终点但实际还差几十厘米、车头也没摆正。
            self.phase = "dock"
            self.dock_elapsed_s = 0.0
            self.dock_path = None
            self.dock_last_station = None
            return self._dock_update(state, speed, step_s)
        if remaining <= self.settings.maneuver_finish_m:
            self.end_zone_elapsed_s += step_s
            if speed <= self.settings.hold_enter_speed_mps \
                    or self.end_zone_elapsed_s >= 1.0:
                gear = "reverse" if self.entry == "reverse" else "drive"
                return self._finish_motion(state, speed, gear, step_s)
        else:
            self.end_zone_elapsed_s = 0.0

        target = self._speed_envelope(
            remaining, self.settings.maneuver_decel_mps2,
            self.settings.maneuver_margin_m, self.settings.park_speed_mps,
        )
        target = self._slew_target(target, step_s)
        steering = self._maneuver_steering(
            state, projection.station_m, remaining, speed, step_s
        )
        throttle, brake = self.tracker.update(target, speed, step_s)
        gear = "reverse" if self.entry == "reverse" else "drive"
        return self._output(
            throttle, brake, steering, gear, "maneuver", "泊入车位",
            remaining, target,
        )

    def _reverse_update(self, state: VehicleState, speed: float, step_s: float) -> Control:
        path = self.maneuver_path
        if self.gear_echo not in (None, "R"):
            return self._output(0.0, 0.0, 0.0, "reverse", "maneuver", "等待倒挡",
                                path.length_m, 0.0)
        self.maneuver_started_s += step_s
        offset = self.settings.rear_axle_offset_m
        x, y = rear_position(state.x, state.y, state.yaw_rad, offset)
        projection = path.project(x, y, self.last_station)
        station = self.last_station = projection.station_m
        self.lateral_m = projection.lateral_m
        remaining = path.length_m - station
        obj = pose_obstacle(state.x, state.y, state.yaw_rad, self.obstacles,
                            state.length_m, state.width_m)
        if obj is not None:
            self._log_obstacle("当前车身", obj)
            self.block_reason = "当前车身净距不足，已停止入库"
        elif projection.distance_m > 0.35:
            self.block_reason = f"倒车偏离轨迹 {projection.distance_m:.2f} m，已停止入库"
        elif (obj := first_obstacle(
            path, self.obstacles, self.settings.ego_length_m, self.settings.ego_width_m,
            reverse=True, center_offset_m=offset, start_m=station,
            end_m=station + max(1.5, speed * 1.2),
        )) is not None:
            self._log_obstacle("实际倒车", obj)
            self.block_reason = "倒车轨迹前方净距不足，已停止入库"
        if self.block_reason is not None:
            return self._blocked_output(speed, step_s)
        if self.maneuver_started_s >= self.settings.maneuver_timeout_s:
            self.block_reason = "倒车超时，已停止入库"
            return self._blocked_output(speed, step_s)
        if remaining <= 0.09 and speed <= 0.05:
            if not self._inside_slot(state):
                self.block_reason = "车身未完全进入目标车位，已停止入库"
                return self._blocked_output(speed, step_s)
            return self._finish_motion(state, speed, "reverse", step_s)

        target = self._speed_envelope(remaining, 0.65, 0.075, self.settings.park_speed_mps)
        if station >= self.reverse_progress_m + 0.12 or target < 0.20:
            self.reverse_progress_m = station
            self.reverse_stall_s = 0.0
        else:
            self.reverse_stall_s += step_s
        if self.reverse_stall_s >= 6.0:
            self.block_reason = "倒车持续停滞，已停止加油"
            return self._blocked_output(speed, step_s)
        throttle, brake = self.reverse_speed.update(self._slew_target(target, step_s), speed, step_s)
        steering = self._track_parking_path(path, projection, state.yaw_rad, step_s,
                                             reverse=True)
        return self._output(throttle, brake, steering, "reverse", "maneuver",
                            "泊入车位", remaining, target)

    def _inside_slot(self, state: VehicleState) -> bool:
        ux, uy = math.cos(state.yaw_rad), math.sin(state.yaw_rad)
        half_length, half_width = 0.5 * state.length_m, 0.5 * state.width_m
        return all(
            point_in_obb(state.x + along * ux - side * uy,
                         state.y + along * uy + side * ux,
                         *self.center, (self.slot.inward, self.slot.along),
                         (0.5 * self.slot.depth_m, 0.5 * self.slot.cross_m))
            for along in (-half_length, half_length) for side in (-half_width, half_width)
        )

    def _track_parking_path(self, path, projection, yaw, step_s, *, reverse=False):
        station = projection.station_m
        before = max(0.0, station - 0.20)
        after = min(path.length_m, station + 0.24)
        tangent = path.point_at(station)[2]
        turn = math.remainder(path.point_at(after)[2] - path.point_at(before)[2], math.tau)
        curvature = turn / max(0.15, after - before)
        travel = yaw + math.pi if reverse else yaw
        heading_error = math.remainder(
            tangent - math.atan2(projection.lateral_m, 0.85) - travel, math.tau,
        )
        wheel_angle = math.atan(self.settings.wheelbase_m * curvature)
        demand = wheel_angle / self.settings.wheel_angle_per_steer_rad + 1.6 * heading_error
        return self._apply_steering(demand if reverse else -demand, step_s)

    def _stop_decel(self, speed: float, step_s: float) -> float:
        """回正停车时按真实运动方向验算车身扫掠距离，区分远处轨迹失效与近障。"""
        normal = min(self._STOP_DECEL_MPS2, 0.85 + 1.1 * speed)
        if not self.brake_obstacles:
            return normal
        dx = self.motion_sign * math.cos(self.state_yaw)
        dy = self.motion_sign * math.sin(self.state_yaw)

        def clear(distance: float) -> bool:
            return pose_clear(
                self.state_x + dx * distance / 2, self.state_y + dy * distance / 2,
                self.state_yaw, self.brake_obstacles,
                self.settings.ego_length_m + distance, self.settings.ego_width_m,
            )

        # 初次制动预留 0.22 s 响应，制动力建立后只计追加制动的延迟。
        # 矩形沿运动方向延伸，二分求第一处受阻距离，避免跨过细小路障。
        lag = max(0.10, 0.22 - self.stop_elapsed_s)
        reserve = speed * (lag + step_s) + 0.08
        low, high = 0.0, reserve + 0.5 * speed ** 2 / normal
        if clear(high):
            return normal
        for _ in range(8):
            mid = (low + high) / 2
            if clear(mid):
                low = mid
            else:
                high = mid
        return max(normal, 0.5 * speed ** 2 / max(0.01, low - reserve))

    def _stop_brake(self, speed: float, step_s: float, previous: float) -> float:
        if previous <= 0.0:
            self.stop_elapsed_s = 0.0
        desired = self._stop_decel(speed, step_s)
        self.stop_elapsed_s += step_s
        if desired > self._STOP_DECEL_MPS2:
            # 净距不足时优先刹停，按偏低的踏板增益估算，不再等待缓升。
            return min(0.14, desired / (0.9 * self._STOP_BRAKE_GAIN))
        corrected = desired + 0.20 * (desired + self.accel_filtered)
        target = max(0.015, corrected / self._STOP_BRAKE_GAIN)
        change = _clamp(target - previous, -0.50 * step_s, 0.30 * step_s)
        return min(0.065, previous + change)

    def _blocked_output(self, speed: float, step_s: float) -> Control:
        waiting = self.approach_waiting and self.gear_echo in (None, "D")
        if self.gear_echo == "P" or (speed <= 0.05 and not waiting):
            gear, self.block_brake = "parking", 0.0
        elif speed <= 0.05:
            gear, self.block_brake = "drive", 0.035
        else:
            reversing = self.phase == "maneuver" and self.entry == "reverse"
            gear = {"D": "drive", "R": "reverse"}.get(
                self.gear_echo, "reverse" if reversing else "drive",
            )
            self.block_brake = self._stop_brake(speed, step_s, self.block_brake)
        steering = self._apply_steering(0.0, step_s)
        return self._output(0.0, self.block_brake, steering,
                            gear, "blocked", self.block_reason, 0.0, 0.0)

    def _build_maneuver_path(self, state: VehicleState) -> str | None:
        """构造「直线对准 + 四分之一圆弧」路径，返回几何错误描述。"""
        cx, cy = self.center
        ux, uy = self.slot.along
        nx, ny = self.slot.inward
        h = self.h

        start_nominal = self._nominal_start()
        delta = (state.x - start_nominal[0]) * ux \
            + (state.y - start_nominal[1]) * uy
        # delta 为正值表示车辆沿车道方向越过名义起点。
        if self.entry == "reverse":
            prefix_ok = delta > 0.03
        else:
            prefix_ok = delta < -0.03
        translate = 0.0 if prefix_ok else _clamp(
            delta, -self.settings.max_short_m, self.settings.max_short_m
        )

        target = (cx + ux * translate, cy + uy * translate)
        if self.entry == "reverse":
            center_arc = (cx + ux * (h + translate),
                          cy + uy * (h + translate))
        else:
            center_arc = (cx - ux * (h - translate),
                          cy - uy * (h - translate))
        start = (start_nominal[0] + ux * translate,
                 start_nominal[1] + uy * translate)

        phi0 = math.atan2(start[1] - center_arc[1], start[0] - center_arc[0])
        phi1 = math.atan2(target[1] - center_arc[1], target[0] - center_arc[0])
        sweep = math.remainder(phi1 - phi0, math.tau)
        if abs(abs(sweep) - 0.5 * math.pi) > 0.15:
            return f"圆弧转角 {math.degrees(sweep):.1f}° 不等于 90°"

        points: list[tuple[float, float]] = []
        if prefix_ok:
            points.append((state.x, state.y))
        points.append(start)
        steps = max(16, int(math.ceil(abs(sweep) * h / 0.15)))
        for index in range(1, steps + 1):
            angle = phi0 + sweep * index / steps
            points.append((center_arc[0] + h * math.cos(angle),
                           center_arc[1] + h * math.sin(angle)))
        self.maneuver_path = PolylinePath(points, "垂直泊车圆弧")
        # 圆弧前馈的方向：倒车取行进曲率符号，前进取其相反数。
        turn_sign = 1.0 if sweep >= 0.0 else -1.0
        self.arc_feedforward_sign = turn_sign \
            if self.entry == "reverse" else -turn_sign
        if not prefix_ok and abs(translate) > 0.05:
            self.notes.append(
                f"起步点偏差 {translate:+.2f} m，入库后横向偏移同等距离"
            )
        return None

    def _maneuver_steering(self, state: VehicleState, station: float,
                           remaining: float, speed: float,
                           step_s: float) -> float:
        sign = 1.0 if self.entry == "reverse" else -1.0
        if remaining <= self.settings.final_arc_assist_m:
            # 圆弧末段用「圆弧前馈 + 航向修正」代替纯跟踪：纯跟踪在前视
            # 点被终点钳位后容易把方向盘打满，平台低速大转角时反而推不动。
            heading_error = math.remainder(
                self.final_nose_rad - state.yaw_rad, math.tau
            )
            arc_steer = math.atan(
                self.settings.wheelbase_m / max(self.h, 1.0)
            ) / self.settings.wheel_angle_per_steer_rad
            target = self.arc_feedforward_sign * arc_steer \
                + sign * self.settings.final_heading_gain * heading_error
            return self._apply_steering(target, step_s)

        direction = math.pi if self.entry == "reverse" else 0.0
        travel_heading = state.yaw_rad + direction
        lookahead = self._lookahead(speed)
        target_station = min(self.maneuver_path.length_m, station + lookahead)
        tx, ty, _ = self.maneuver_path.point_at(target_station)
        alpha = math.remainder(
            math.atan2(ty - state.y, tx - state.x) - travel_heading,
            math.tau,
        )
        curvature = 2.0 * math.sin(alpha) / max(lookahead, 0.5)
        wheel_angle = math.atan(self.settings.wheelbase_m * curvature)
        # 倒车时前轮转角与行进方向的曲率符号相反。
        target = sign * wheel_angle / self.settings.wheel_angle_per_steer_rad
        return self._apply_steering(target, step_s)

    # ------------------------------------------------------------ 精细入库
    def _plan_dock_path(self, state: VehicleState) -> PolylinePath:
        """按当前实际位姿规划一条到车位中心的平滑贝塞尔路径。

        起点切向取当前行进方向，终点切向取车位深度方向 `n`，这样车沿
        路径走完时正好停在车位中心、车头与车位长轴平行。规划一次后
        低速跟随，不再用大增益实时纠偏，避免平台转向滞后造成来回打舵。
        """
        cx, cy = self.center
        nx, ny = self.slot.inward
        travel = state.yaw_rad \
            + (math.pi if self.entry == "reverse" else 0.0)
        distance = math.hypot(cx - state.x, cy - state.y)
        # 贝塞尔终点切向取车位深度方向 n，车沿路径走完正好停在车位
        # 中心、车头与车位长轴平行。
        distance = math.hypot(cx - state.x, cy - state.y)
        control_m = _clamp(0.5 * distance, 0.6, 1.5)
        p0 = (state.x, state.y)
        p1 = (p0[0] + math.cos(travel) * control_m,
              p0[1] + math.sin(travel) * control_m)
        p3 = (cx, cy)
        p2 = (p3[0] - nx * control_m, p3[1] - ny * control_m)
        steps = 24
        points: list[tuple[float, float]] = []
        for index in range(steps + 1):
            t = index / steps
            s = 1.0 - t
            points.append((
                s ** 3 * p0[0] + 3 * s * s * t * p1[0]
                + 3 * s * t * t * p2[0] + t ** 3 * p3[0],
                s ** 3 * p0[1] + 3 * s * s * t * p1[1]
                + 3 * s * t * t * p2[1] + t ** 3 * p3[1],
            ))
        return PolylinePath(points, "精细入库贝塞尔")

    def _dock_update(self, state: VehicleState, speed: float,
                     step_s: float) -> Control:
        """按规划好的贝塞尔路径低速倒车到车位中心并摆正车头。"""
        self.dock_elapsed_s += step_s
        gear = "reverse" if self.entry == "reverse" else "drive"
        if self.dock_path is None:
            self.dock_path = self._plan_dock_path(state)
            self.dock_last_station = None
            self.notes.append(
                f"精细入库路径 {self.dock_path.length_m:.2f} m"
            )

        projection = self.dock_path.project(
            state.x, state.y, self.dock_last_station
        )
        self.dock_last_station = projection.station_m
        remaining = self.dock_path.length_m - projection.station_m
        heading_error = math.remainder(
            self.final_nose_rad - state.yaw_rad, math.tau
        )
        if self.dock_elapsed_s >= self.settings.dock_timeout_s:
            self.notes.append("精细入库超时，按当前位姿驻车")
            return self._finish_motion(state, speed, gear, step_s)

        sign = 1.0 if self.entry == "reverse" else -1.0
        if remaining <= self.settings.dock_along_tol_m:
            # 已到车位中心：若车头还没摆正，就沿车位深度方向低速蠕行，
            # 用航向闭环把车头回正；最多再深入 0.25 m，仍留在车位内。
            along = ((self.center[0] - state.x) * self.slot.inward[0]
                     + (self.center[1] - state.y) * self.slot.inward[1])
            if abs(math.degrees(heading_error)) <= 2.0 \
                    and speed <= self.settings.hold_enter_speed_mps:
                return self._finish_motion(state, speed, gear, step_s)
            if along < -0.25 or speed > 0.30:
                self.notes.append("精细入库摆正阶段结束，按当前位姿驻车")
                return self._finish_motion(state, speed, gear, step_s)
            target_speed = 0.20
            target = sign * self.settings.dock_align_gain * heading_error
            steering = self._apply_steering(target, step_s)
            throttle, brake = self.tracker.update(
                target_speed, speed, step_s
            )
            return self._output(
                throttle, brake, steering, gear, "dock", "精细入库摆正",
                max(0.0, along), target_speed,
            )

        target_speed = min(
            self.settings.dock_speed_mps,
            math.sqrt(2.0 * 0.6 * max(remaining - 0.03, 0.0)),
        )
        travel_heading = state.yaw_rad \
            + (math.pi if self.entry == "reverse" else 0.0)
        station = projection.station_m
        _, _, tangent = self.dock_path.point_at(station)
        probe = min(self.dock_path.length_m, station + 0.8)
        _, _, tangent_ahead = self.dock_path.point_at(probe)
        curvature = math.remainder(tangent_ahead - tangent, math.tau) \
            / max(probe - station, 0.2)
        wheel_angle = math.atan(self.settings.wheelbase_m * curvature)
        heading_error_path = math.remainder(tangent - travel_heading, math.tau)
        target = sign * wheel_angle / self.settings.wheel_angle_per_steer_rad \
            + sign * self.settings.dock_path_heading_gain * heading_error_path
        steering = self._apply_steering(target, step_s)
        throttle, brake = self.tracker.update(target_speed, speed, step_s)
        return self._output(
            throttle, brake, steering, gear, "dock", "精细入库",
            remaining, target_speed,
        )

    # ------------------------------------------------------------ 回正与驻车
    def _finish_motion(self, state: VehicleState, speed: float, gear: str,
                       step_s: float) -> Control:
        """到位后先平稳停稳、回正方向盘，再进入驻车保持。

        不能带速直接挂 P 挡：平台会用驻车齿锁硬拽停，实测 0.9 km/h 时
        产生 7.7 m/s² 的减速度。这里先用制动踏板把车速降到 ≤0.06 m/s，
        同时把方向盘回正，再切 PARKING。
        """
        self.straighten_gear = gear
        if abs(self.steering) > 0.02 or speed > 0.06:
            if self.phase != "straighten":
                self.phase = "straighten"
                self.straighten_elapsed_s = 0.0
            return self._straighten_update(state, speed, step_s)
        self._enter_hold(state)
        return self._hold_output("驻车保持")

    def _straighten_update(self, state: VehicleState, speed: float,
                           step_s: float) -> Control:
        self.straighten_elapsed_s += step_s
        steering = self._apply_steering(0.0, step_s)
        # 超时只能放宽回正要求，不能带速挂 P。入库剩余的油门立即清零。
        brake = self._stop_brake(speed, step_s, max(0.0, -self.tracker.pedal))
        self.tracker.pedal = -brake
        if speed <= 0.06 and (abs(self.steering) <= 0.03
                              or self.straighten_elapsed_s >= self.settings.straighten_time_s):
            self._enter_hold(state)
            return self._hold_output("驻车保持")
        return self._output(
            0.0, brake, steering, self.straighten_gear, "straighten",
            "停稳回正", 0.0, 0.0,
        )

    def _enter_hold(self, state: VehicleState) -> None:
        self.phase = "hold"
        slot_distance = math.hypot(
            state.x - self.center[0], state.y - self.center[1]
        )
        heading_error = math.degrees(math.remainder(
            self.final_nose_rad - state.yaw_rad, math.tau
        ))
        self.hold_brake = max(0.0, -self.tracker.pedal)
        if slot_distance > 1.0:
            self.notes.append(f"到位后车位中心距离 {slot_distance:.2f} m 偏大")
        if abs(heading_error) > 20.0:
            self.notes.append(f"到位后航向误差 {heading_error:+.1f}° 偏大")

    def _hold_update(self, speed: float, step_s: float) -> Control:
        self.hold_brake = min(
            self.settings.hold_brake,
            self.hold_brake + self.settings.hold_brake_ramp_per_s * step_s,
        )
        self.hold_phase_elapsed_s += step_s
        quiet = speed <= self.settings.quiet_speed_mps \
            and abs(self.accel_filtered) <= self.settings.quiet_accel_mps2
        self.hold_elapsed = self.hold_elapsed + step_s if quiet else 0.0
        if self.hold_elapsed >= self.settings.hold_time_s:
            self.done = True
        elif self.hold_phase_elapsed_s >= self.settings.hold_time_s + 2.0:
            # 平台车速回显若长期抖动，按总驻车时长兜底完成，不影响平台判定。
            slot_distance = math.hypot(
                self.state_x - self.center[0], self.state_y - self.center[1]
            )
            if slot_distance <= 1.0:
                self.done = True
        return self._hold_output("驻车保持")

    def _hold_output(self, phase: str) -> Control:
        return self._output(
            0.0, self.hold_brake, 0.0, "parking", "hold", phase, 0.0, 0.0,
        )

    # ------------------------------------------------------------ 通用子功能

    def _lookahead(self, speed: float) -> float:
        return _clamp(
            self.settings.lookahead_min_m
            + self.settings.lookahead_speed_gain_s * speed,
            self.settings.lookahead_min_m,
            self.settings.lookahead_max_m,
        )

    def _forward_steering(self, state: VehicleState, station: float,
                          remaining: float, speed: float, step_s: float,
                          speed_cap: float,
                          hold_lane_heading: bool = True,
                          station_limit: float | None = None) -> float:
        if hold_lane_heading \
                and remaining <= self.settings.lane_heading_hold_m:
            heading_error = math.remainder(
                self.lane_heading - state.yaw_rad, math.tau
            )
            target = -1.3 * heading_error
        else:
            tracking_speed = min(speed, speed_cap)
            # 长距离进场可以采用更高巡航速度，按约半秒行程适度拉长前视。
            lookahead = max(self._lookahead(tracking_speed), min(8.0, 0.55 * tracking_speed))
            limit = self.path.length_m if station_limit is None \
                else min(self.path.length_m, station_limit)
            target_station = min(limit, station + lookahead)
            tx, ty, _ = self.path.point_at(target_station)
            alpha = math.remainder(
                math.atan2(ty - state.y, tx - state.x) - state.yaw_rad,
                math.tau,
            )
            curvature = 2.0 * math.sin(alpha) / max(lookahead, 0.5)
            wheel_angle = math.atan(self.settings.wheelbase_m * curvature)
            target = -wheel_angle / self.settings.wheel_angle_per_steer_rad
        return self._apply_steering(target, step_s)

    def _apply_steering(self, target: float, step_s: float) -> float:
        target = _clamp(target, -self.settings.max_steering,
                        self.settings.max_steering)
        max_change = self.settings.steering_slew_per_s * step_s
        self.steering += _clamp(target - self.steering, -max_change, max_change)
        return self.steering

    def _speed_envelope(self, remaining: float, decel: float,
                        margin: float, cap: float) -> float:
        usable = remaining - margin
        if usable <= 0.0:
            return 0.0
        return min(cap, math.sqrt(2.0 * decel * usable))

    def _slew_target(self, target: float, step_s: float) -> float:
        if self.previous_target is None:
            self.previous_target = target
            return target
        max_drop = self.settings.target_drop_rate_mps2 * step_s
        max_rise = self.settings.target_rise_rate_mps2 * step_s
        target = _clamp(target, self.previous_target - max_drop,
                        self.previous_target + max_rise)
        self.previous_target = target
        return target

    def _output(self, throttle: float, brake: float, steering: float,
                gear: str, stage: str, phase: str, remaining: float,
                target: float) -> Control:
        slot_distance = math.hypot(
            self.state_x - self.center[0], self.state_y - self.center[1]
        )
        heading_error = math.degrees(math.remainder(
            self.final_nose_rad - self.state_yaw, math.tau
        ))
        blink = stage in ("prep", "maneuver") or (
            stage == "approach"
            and remaining <= self.settings.blinker_distance_m
        )
        return Control(
            throttle=throttle, brake=brake, steering=steering,
            gear=gear, stage=stage, phase=phase,
            remaining_m=remaining, target_speed_mps=target,
            slot_distance_m=slot_distance,
            slot_heading_error_deg=heading_error,
            hold_elapsed_s=self.hold_elapsed,
            done=self.done,
            slot_id=self.slot.slot.id,
            lateral_m=self.lateral_m,
            left_blinker=blink and self.blinker_left,
            right_blinker=blink and not self.blinker_left,
        )
