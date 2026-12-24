"""异形车道泊车（附件一 2.23）的路径规划与跟踪控制。

适用场景是图 2.23 的斜列式车位：车位长轴与车道成 30°~75°。规划器不做
「先假设一个车位再跟踪」，而是先用解析几何算出完整入库轨迹：

1. 取车位中心 C、长轴 d（指向车位深处）和车道切向 t；
2. 选择转向方式：
   - 正向入库（车头朝车位深处）：行进方向从 t 转到 d，转弯角 β；
   - 倒车入库（车头朝车道）：行进方向从 −t 转到 d，转弯角 π−|β|；
3. 一段圆弧同时切于车道中心线和车位中心线。圆心 O 是两条「到对应直线
   距离为 R」的直线的交点，由此解析得到圆弧起点 S、终点 T 和车位中心
   线剩余距离 q = |C−T|；
4. 后轴路径沿圆弧和末端直线行驶，以定位点和整车轮廓是否入位为终点约束；
5. 在若干半径、两种入库方式上做车辆 OBB 扫掠，排除与相邻停放车辆重叠
   的轨迹，优先选正向、转弯角不超过 95°、起点在车位前方的方案。

关键几何：
    正向：S = E − t·R·tan(|β|/2)，E 为车位中心线与车道中心线交点；
           q = (h − R(1−cos|β|)) / sin|β|，要求 q ≥ 0；
    倒车：转弯角 π−|β|，q = (h − R(1+cos|β|)) / sin|β|，
           因此需要 R ≤ h/(1+cos|β|)，斜列车位通常不满足，程序会在日志中
           说明「倒车方案需要更小半径、不采用」。

正向入库是斜列车位的标准做法（图 2.23 中停放车辆也是车头朝内），车辆
在转弯起点不熄火、不换挡，避免低速静摩擦起步；倒车方案保留给角度接近
垂直或车道几何反向的场景。

执行层（平台实跑后补充）：

- 方向盘按车速预览前方 0.3 s 的路径曲率，补偿执行滞后；
- 倒车末段 2.2 m 内降速到 0.32 m/s；
- 航向已对正但离车位还远时进入 ``checkpoint``，停车回正后按实际位姿
  重构终段（等半径 S 形或短贝塞尔，必要时先前进 1.2 m 拉长纵向余量）；
- 末段对正按入库方向选挡，航向残差大时先向车位口前移再倒回中心。
"""

import logging
import math
from dataclasses import dataclass, replace
from itertools import product

from .drive import PedalTracker
from .geometry import PolylinePath, obb_overlap, point_in_obb
from .slots import OrientedSlot

logger = logging.getLogger(__name__)

PLATFORM_REAR_AXLE_OFFSET_M = 1.55


@dataclass(frozen=True)
class AngledParkingSettings:
    """异形（斜列式）泊车的可调参数。"""

    cruise_speed_kmh: float = 15.0            # 车道巡航速度
    park_speed_kmh: float = 2.5               # 入库段最高车速
    entry_mode: str = "auto"                  # auto / forward / reverse
    lane_width_m: float = 3.5                 # 车道宽度，用于判断车位到车道的合理距离
    slot_long_m: float = 5.5                  # 车位长边默认值
    slot_short_m: float = 2.5                 # 车位短边默认值
    arc_radius_m: float = 4.5                 # 首选圆弧半径
    arc_radius_candidates: tuple = (4.5, 4.0, 5.0, 5.5, 3.9, 6.0)
    radius_max_m: float = 9.0                 # 规划允许的最大圆弧半径
    entry_speed_mps: float = 0.65             # 转入圆弧时的车速
    reverse_lead_m: float = 2.0               # 允许比较的最长直退段，0 m 候选允许就地预转向
    reverse_steering_lag_s: float = 0.55      # 倒车圆弧的执行预瞄时间
    approach_decel_mps2: float = 0.8          # 接近段规划减速度
    approach_margin_m: float = 0.10           # 接近段速度包络余量
    stage_tolerance_m: float = 0.30           # 距转弯起点该距离内切换到入库
    approach_timeout_s: float = 90.0          # 接近段超时（防止绕过车位）
    maneuver_decel_mps2: float = 0.55         # 入库段规划减速度
    maneuver_margin_m: float = 0.05           # 入库段速度包络余量
    maneuver_finish_m: float = 0.10           # 距路径终点该距离内进入对正
    maneuver_timeout_s: float = 35.0          # 入库段最长时间
    hold_enter_speed_mps: float = 0.15        # 可以切换阶段的车速
    lookahead_min_m: float = 2.0
    lookahead_speed_gain_s: float = 0.5
    lookahead_max_m: float = 4.0
    wheelbase_m: float = 2.7
    rear_axle_offset_m: float = 0.0          # 平台定位点在后轴前方的距离
    wheel_angle_per_steer_rad: float = 0.70
    max_steering: float = 0.95
    steering_slew_per_s: float = 2.5
    path_heading_gain: float = 2.0            # 路径切向航向误差增益
    reverse_heading_gain_scale: float = 1.0   # 倒车航向误差增益缩放（平台滞后易多转）
    #: 方向盘执行滞后补偿：按车速预览前方该秒数的路径曲率，提前开始/回正。
    #: 平台实测从下发方向盘到车轮到位约 0.5~0.8 s，再加控制器自身斜率限制；
    #: 入库弧段若按当前位置的曲率打舵，入弧会晚 0.6~0.9 m，只能靠更大的
    #: 方向盘把位置追回来，结果在弧末转过头 15°。
    steering_preview_s: float = 0.30
    steering_preview_max_m: float = 1.2
    #: 倒车末段降速距离：距终点该距离内把目标车速压到 creep 速度。
    finish_creep_distance_m: float = 2.2
    finish_creep_speed_mps: float = 0.32
    #: 倒车途中位姿检查点：车头已转到车位长轴方向时停车回正，再按实际
    #: 位姿重新规划入库。平台实跑会在弧末转过头 15°，继续沿旧弧跟踪只会
    #: 越转越多；位姿检查点把「按路径跟踪」切换成「按目标位姿泊入」。
    checkpoint_enabled: bool = True
    checkpoint_heading_deg: float = 6.0
    checkpoint_min_distance_m: float = 0.5
    checkpoint_distance_m: float = 4.2
    checkpoint_lateral_tol_m: float = 0.28
    checkpoint_time_s: float = 2.5
    #: 检查点处横向偏差较大时，先沿车头方向直行一小段（出车位口，进入
    #: 行车道），把可用的纵向距离拉长，再走 S 形轨迹倒进车位。否则
    #: 从 3~4 m 外、横向偏 1 m 的位置直接倒车，S 形半径小于最小转弯
    #: 半径，车会切内弯擦到相邻停放车辆。
    reposition_forward_m: float = 1.2
    reposition_speed_mps: float = 0.35
    reposition_timeout_s: float = 12.0
    path_lateral_gain: float = 1.0            # 横向偏差到方向盘的修正增益
    align_gain: float = 8.0                   # 末段纵向对正的航向修正增益
    align_speed_mps: float = 0.22             # 末段对正蠕行速度
    align_timeout_s: float = 10.0             # 末段对正最长时间
    align_pullout_m: float = 0.90             # 航向残差大时向车位口方向修正的最大距离
    align_lateral_tol_m: float = 0.22         # 允许的横向残差
    align_heading_tol_deg: float = 3.0        # 允许的航向残差
    align_along_tol_m: float = 0.07           # 允许的纵向残差
    dock_speed_mps: float = 0.30
    dock_timeout_s: float = 8.0
    dock_end_tol_m: float = 0.04
    straighten_time_s: float = 1.5
    hold_time_s: float = 5.0
    hold_brake: float = 1.0
    quiet_speed_mps: float = 0.05
    quiet_accel_mps2: float = 0.30
    time_limit_s: float = 200.0
    timeout_brake_max: float = 0.5
    timeout_brake_ramp_per_s: float = 0.5
    min_lateral_m: float = 1.0
    max_lateral_m: float = 12.0
    min_angle_deg: float = 10.0               # 小于该角度按平行车位处理
    max_angle_deg: float = 170.0
    blinker_distance_m: float = 30.0
    target_drop_rate_mps2: float = 1.2
    target_rise_rate_mps2: float = 1.0
    launch_accel_governor_mps2: float = 4.0
    ego_length_m: float = 4.6
    ego_width_m: float = 1.8
    #: 规划用的车身宽。平台上报的 width 可能含后视镜（本场景 2.18 m），
    #: 而任务 21 实跑证明 1.8 m 车身能停进 2.5 m 车位；按后视镜宽规划
    #: 会把唯一可行路径压到方向盘上限。换场景需按实车核对。
    planning_width_m: float = 1.85
    collision_buffer_m: float = 0.05

    def __post_init__(self) -> None:
        if not 0.0 < self.cruise_speed_kmh < 60.0:
            raise ValueError("巡航速度应大于 0 且低于 60 km/h。")
        if not 0.0 < self.park_speed_kmh < self.cruise_speed_kmh:
            raise ValueError("入库速度应大于 0 且低于巡航速度。")
        if self.entry_mode not in ("auto", "forward", "reverse"):
            raise ValueError("entry_mode 应为 auto、forward 或 reverse。")
        if not 2.0 <= self.lane_width_m <= 8.0:
            raise ValueError("车道宽度应在 2~8 m 内。")
        if not 3.0 <= self.slot_long_m <= 12.0:
            raise ValueError("默认车位长边应在 3~12 m 内。")
        if not 1.8 <= self.slot_short_m <= 5.0:
            raise ValueError("默认车位短边应在 1.8~5 m 内。")
        if not 3.0 <= self.arc_radius_m <= 12.0:
            raise ValueError("首选圆弧半径应在 3~12 m 内。")
        if not 0.2 <= self.entry_speed_mps <= 1.5:
            raise ValueError("转入圆弧的车速应在 0.2~1.5 m/s 内。")
        if not 0.15 <= self.reverse_steering_lag_s <= 1.5:
            raise ValueError("倒车转向预瞄时间应在 0.15~1.5 s 内。")
        if not 0.0 <= self.reverse_lead_m <= 6.0:
            raise ValueError("倒车直退距离应在 0~6 m 内。")
        if not 0.2 <= self.approach_decel_mps2 <= 3.0:
            raise ValueError("接近段规划减速度应在 0.2~3 m/s² 内。")
        if not 0.05 <= self.stage_tolerance_m <= 1.0:
            raise ValueError("转弯起点切换距离应在 0.05~1 m 内。")
        if not 0.05 <= self.maneuver_finish_m <= 0.5:
            raise ValueError("入库终点判定距离应在 0.05~0.5 m 内。")
        if not 10.0 <= self.maneuver_timeout_s <= 120.0:
            raise ValueError("入库段超时应在 10~120 s 内。")
        if not 0.05 <= self.hold_enter_speed_mps <= 0.4:
            raise ValueError("阶段切换车速应在 0.05~0.4 m/s 内。")
        if not 0.0 < self.wheelbase_m <= 6.0:
            raise ValueError("轴距应在 (0, 6] m 内。")
        if not 0.0 <= self.rear_axle_offset_m < self.ego_length_m / 2:
            raise ValueError("定位点到后轴的距离无效。")
        if not 0.0 < self.wheel_angle_per_steer_rad <= 1.2:
            raise ValueError("方向盘到前轮转角比例无效。")
        if not 0.0 < self.max_steering <= 1.0:
            raise ValueError("方向盘上限无效。")
        if not 0.0 < self.path_heading_gain <= 5.0:
            raise ValueError("路径航向增益应在 (0, 5] 内。")
        if not 0.0 < self.reverse_heading_gain_scale <= 1.5:
            raise ValueError("倒车航向增益缩放应在 (0, 1.5] 内。")
        if not 0.0 <= self.steering_preview_s <= 3.0:
            raise ValueError("方向盘预览时间应在 0~3 s 内。")
        if not 0.0 <= self.steering_preview_max_m <= 3.0:
            raise ValueError("方向盘预览距离应在 0~3 m 内。")
        if not 0.0 <= self.finish_creep_distance_m <= 5.0:
            raise ValueError("末段降速距离应在 0~5 m 内。")
        if not 2.0 <= self.checkpoint_heading_deg <= 20.0:
            raise ValueError("位姿检查点航向容差应在 2~20° 内。")
        if not 0.0 <= self.checkpoint_min_distance_m \
                < self.checkpoint_distance_m <= 8.0:
            raise ValueError("位姿检查点距离范围无效。")
        if not 0.2 <= self.reposition_forward_m <= 3.0:
            raise ValueError("检查点前移距离应在 0.2~3 m 内。")
        if not 0.05 <= self.reposition_speed_mps <= 0.6:
            raise ValueError("检查点前移速度应在 0.05~0.6 m/s 内。")
        if not 0.1 <= self.align_speed_mps <= 0.5:
            raise ValueError("末段对正速度应在 0.1~0.5 m/s 内。")
        if self.hold_time_s < 5.0:
            raise ValueError("驻车保持时间不得少于 5 s。")
        if not 0.0 < self.time_limit_s <= 200.0:
            raise ValueError("单项时限应大于 0 且不超过 200 s。")
        if not 0.5 <= self.min_lateral_m < self.max_lateral_m <= 30.0:
            raise ValueError("车位横向距离范围无效。")
        if not 0.0 < self.min_angle_deg < self.max_angle_deg < 180.0:
            raise ValueError("车位角度范围无效。")
        if not 0.0 < self.ego_length_m <= 15.0:
            raise ValueError("主车长度无效。")
        if not 0.0 < self.ego_width_m <= 4.0:
            raise ValueError("主车宽度无效。")
        if not 1.0 <= self.planning_width_m <= 3.0:
            raise ValueError("规划车身宽应在 1~3 m 内。")

    @property
    def cruise_speed_mps(self) -> float:
        return self.cruise_speed_kmh / 3.6

    @property
    def park_speed_mps(self) -> float:
        return self.park_speed_kmh / 3.6

    @property
    def radius_min_m(self) -> float:
        """方向盘打满时能达到的最小圆弧半径。"""
        return self.wheelbase_m / math.tan(
            self.max_steering * self.wheel_angle_per_steer_rad
        )


@dataclass(frozen=True)
class VehicleState:
    x: float
    y: float
    yaw_rad: float
    speed_mps: float
    length_m: float = 4.6
    width_m: float = 1.8


@dataclass(frozen=True)
class Control:
    throttle: float
    brake: float
    steering: float
    gear: str                     # drive / reverse / parking
    stage: str                    # approach / prep / maneuver / align / dock / straighten / hold / timeout
    phase: str
    remaining_m: float
    target_speed_mps: float
    slot_distance_m: float
    slot_heading_error_deg: float
    hold_elapsed_s: float
    done: bool = False
    timeout: bool = False
    slot_id: int | None = None
    left_blinker: bool = False
    right_blinker: bool = False


@dataclass(frozen=True)
class ArcPlan:
    """一种入库方式的一条解析圆弧路径。"""

    reverse: bool
    radius_m: float
    turn_rad: float
    stage_point: tuple[float, float]
    stage_station_m: float
    arc_start: tuple[float, float]
    arc_end: tuple[float, float]
    final_point: tuple[float, float]
    final_nose_rad: float
    straight_m: float
    lead_m: float
    points: tuple[tuple[float, float], ...]
    collision_free: bool
    final_inside: bool
    end_lateral_m: float = 0.0
    clearance_m: float = 0.0
    note: str = ""


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _rot90(vector: tuple[float, float]) -> tuple[float, float]:
    return (-vector[1], vector[0])


def _dot(a: tuple[float, float], b: tuple[float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1]


def limit_stop_brake(brake: float, speed: float, parked: bool = False) -> float:
    if parked:
        return 0.0
    return min(brake, 0.10) if not math.isfinite(speed) or abs(speed) <= 0.10 else brake


class ParkingSafety:
    """两种异形泊车轨迹共用换挡、实体碰撞和最终驻车条件。"""

    _CLEAR_BEFORE_RESUME_S = 0.35
    _BLOCK_TIMEOUT_S = 3.0

    def _init_safety(self, objects, road_edges):
        self.objects = tuple(obj for obj in objects if obj.kind != "slot")
        self.road_edges = tuple(road_edges)
        self.gear_echo = "drive"
        self.steering_echo: float | None = None
        self.pending_shift = None
        self.shift_sent = False
        self.shift_elapsed = 0.0
        self.shift_brake = 0.0
        self.quiet_time = 0.0
        self.previous_position = None
        self.hold_position = None
        self.fault = None
        self.blocked_command = None
        self.blocked_time = 0.0
        self.clear_time = 0.0
        self.blocked_speed = 0.0
        self.block_reason = ""
        self.steering_settle_s = 0.0
        self.progress_position = None
        self.stopped_time = 0.0

    def update(self, state, elapsed_s, step_s, *, objects=None, gear_echo=None, steering_echo=None):
        if not all(math.isfinite(v) for v in (
            state.x, state.y, state.yaw_rad, state.speed_mps,
            state.length_m, state.width_m, elapsed_s, step_s,
        )):
            raise ValueError("收到无效的车辆位置、航向、速度或仿真时间。")
        if min(state.length_m, state.width_m) <= 0.0:
            raise ValueError("主车尺寸无效。")
        if not 0.0 < step_s <= 1.0:
            raise ValueError("仿真步长应在 (0, 1] s 内。")
        if objects is not None:
            self.objects = tuple(obj for obj in objects if obj.kind != "slot")
        if gear_echo is not None:
            self.gear_echo = gear_echo
        self.steering_echo = (steering_echo if steering_echo is not None
                              and math.isfinite(steering_echo) and abs(steering_echo) <= 1.02 else None)

        speed = abs(state.speed_mps)
        position = (state.x, state.y)
        motion = (0.0 if self.previous_position is None
                  else math.dist(position, self.previous_position) / step_s)
        self.previous_position = position
        stable = max(speed, motion) <= 0.07
        self.quiet_time = self.quiet_time + step_s if stable else 0.0
        if elapsed_s >= self.settings.time_limit_s and not self.done:
            self.timeout = True
            self.fault = self.fault or "泊车超时"
        if self.fault:
            command = self._output(0.0, 0.0, 0.0, "parking", "hold", self.fault, 0.0, 0.0)
            if self.pending_shift is not None and self.pending_shift.gear != "parking":
                self.pending_shift = None
        elif self.pending_shift is not None:
            command = self.pending_shift
        elif self.blocked_command is not None:
            command = self.blocked_command
        else:
            command = self._update(state, elapsed_s, step_s)

        if command.gear != self.gear_echo or self.pending_shift is not None:
            if self.pending_shift is None:
                self.pending_shift = command
                self.shift_elapsed = 0.0
                self.shift_sent = False
            self.shift_elapsed += step_s
            requested = self.pending_shift.gear
            if self.shift_sent and self.gear_echo == requested:
                self.pending_shift = None
                self.shift_brake = 0.0
                self.previous_target = None
                self.tracker.begin_launch()
                command = replace(command, throttle=0.0, brake=0.0, phase="换挡已确认")
            elif self.shift_sent or self.quiet_time >= 0.10:
                if self.shift_elapsed > 5.0 and requested != "parking":
                    self.fault = f"换挡等待超时：{requested}"
                self.shift_sent = True
                if gear_echo is None:
                    self.gear_echo = requested
                command = replace(command, gear=requested, throttle=0.0, brake=0.0,
                                  done=False, phase="换挡等待回显")
            else:
                self.shift_brake = self._stop_brake(speed, step_s)
                command = replace(command, gear=self.gear_echo, throttle=0.0,
                                  brake=self.shift_brake, target_speed_mps=0.0,
                                  done=False, phase=f"{command.phase}/换挡前停稳")
        if command.gear in ("drive", "reverse") and command.gear == self.gear_echo and command.target_speed_mps > 0.0:
            command = self._guard_motion(state, command, speed, step_s)
            if self.steering_settle_s > 0.0 and command.target_speed_mps > 0.0:
                self.steering_settle_s = max(0.0, self.steering_settle_s - step_s)
                command = replace(command, throttle=0.0, brake=self._stop_brake(speed, step_s),
                                  target_speed_mps=0.0, phase="精修路径已更新，等待方向稳定")
        if command.target_speed_mps > 0.10 and command.gear == self.gear_echo:
            if self.progress_position is None or math.dist(position, self.progress_position) >= 0.12:
                self.progress_position = position
                self.stopped_time = 0.0
            self.stopped_time += step_s
            if self.stopped_time >= 8.0:
                self.fault = "泊车目标要求行驶，车辆长时间没有推进"
                command = replace(command, throttle=0.0, brake=self._stop_brake(speed, step_s),
                                  target_speed_mps=0.0, phase=self.fault)
        else:
            self.progress_position = None
            self.stopped_time = 0.0
        return replace(command, brake=limit_stop_brake(
            command.brake, state.speed_mps, command.gear == self.gear_echo == "parking"))

    def _guard_motion(self, state, command, speed, step_s):
        # 制动过程中继续用触发时的预测速度，避免刚刹住时仅因扫掠距离缩短就放行。
        preview_speed = max(speed, min(command.target_speed_mps, 0.35), self.blocked_speed)
        conflict = self._motion_conflict(state, command, preview_speed)
        if self.blocked_command is None:
            if conflict is None:
                return command
            self.blocked_command = command
            self.blocked_speed = preview_speed
            self.block_reason = conflict
            logger.info("异形泊车 %s 受阻：%s，当前位姿 (%.2f, %.2f, %.1f°)",
                        command.phase, conflict, state.x, state.y, math.degrees(state.yaw_rad))

        self.blocked_time += step_s
        self.clear_time = self.clear_time + step_s if conflict is None else 0.0
        if self.quiet_time >= 0.10 and self.clear_time >= self._CLEAR_BEFORE_RESUME_S:
            self._resume_after_block()
            phase = "净空确认，准备恢复泊车"
        elif (conflict is not None and self.quiet_time >= 0.15
                and self.blocked_time >= 0.35 and self._replan_blocked_motion(state, command)):
            self._resume_after_block()
            self.steering_settle_s = 0.30
            phase = "精修已重新规划"
        elif self.blocked_time >= self._BLOCK_TIMEOUT_S:
            self.fault = "泊车受阻，安全停车：" + self.block_reason
            phase = self.fault
        else:
            phase = "泊车受阻，停稳复核：" + self.block_reason
        return replace(command, throttle=0.0, brake=self._stop_brake(speed, step_s),
                       target_speed_mps=0.0, phase=phase)

    def _resume_after_block(self):
        self.blocked_command = None
        self.blocked_time = self.clear_time = self.blocked_speed = 0.0
        self.block_reason = ""
        self.tracker.begin_launch()

    def _replan_blocked_motion(self, state, command):
        return False

    def _stop_brake(self, speed, step_s):
        _, brake = self.tracker.update(0.0, speed, step_s)
        return min(0.18 if speed > 0.10 else 0.06, brake)

    def _overlap_object(self, x, y, yaw, length, width, margin):
        for objects, is_edge in ((self.objects, False), (self.road_edges, True)):
            for obj in objects:
                if min(obj.length_m, obj.width_m) <= 0.0:
                    continue
                if obb_overlap(x, y, yaw, length + 2.0 * margin, width + 2.0 * margin,
                               obj.x, obj.y, obj.yaw_rad, obj.length_m, obj.width_m):
                    return obj, is_edge
        return None

    def _rear_axle_xy(self, state):
        offset = self.settings.rear_axle_offset_m
        return state.x - offset * math.cos(state.yaw_rad), state.y - offset * math.sin(state.yaw_rad)

    def _path_collides(self, path, reverse, *, length=None, width=None, margin=None, rear_axle=False):
        length = self.settings.ego_length_m if length is None else length
        width = self.settings.ego_width_m if width is None else width
        margin = self.settings.collision_buffer_m if margin is None else margin
        offset = self.settings.rear_axle_offset_m if rear_axle else 0.0
        steps = max(1, math.ceil(path.length_m / 0.10))
        for i in range(steps + 1):
            x, y, tangent = path.point_at(i * path.length_m / steps)
            yaw = tangent + (math.pi if reverse else 0.0)
            center_x, center_y = x + offset * math.cos(yaw), y + offset * math.sin(yaw)
            if self._overlap_object(center_x, center_y, yaw, length, width, margin):
                return True
        return False

    def _motion_conflict(self, state, command, preview_speed):
        # 按车辆实际位姿和下发舵角扫掠制动距离，精修路径另有整段净空检查。
        x, y = self._rear_axle_xy(state)
        yaw = state.yaw_rad
        offset = self.settings.rear_axle_offset_m
        distance = 0.25 + 0.30 * preview_speed + preview_speed * preview_speed / 3.0
        if command.stage in ("route", "approach", "dock") and command.remaining_m >= 0.0:
            distance = min(distance, command.remaining_m + 0.10)
        steps = max(1, math.ceil(distance / 0.07))
        ds = distance / steps * (-1.0 if command.gear == "reverse" else 1.0)
        dyaw = ds * math.tan(-command.steering * self.settings.wheel_angle_per_steer_rad) / self.settings.wheelbase_m
        for i in range(steps + 1):
            center_x, center_y = x + offset * math.cos(yaw), y + offset * math.sin(yaw)
            hit = self._overlap_object(center_x, center_y, yaw, state.length_m, state.width_m, 0.015)
            if hit is not None:
                obj, is_edge = hit
                kind = "道路边沿" if is_edge else "障碍物"
                area = "当前车身" if i == 0 else "行进方向扫掠"
                return f"{area}{kind} #{obj.id} ({obj.x:.2f}, {obj.y:.2f})"
            x += ds * math.cos(yaw + dyaw / 2)
            y += ds * math.sin(yaw + dyaw / 2)
            yaw += dyaw
        return None

    def _pose_acceptable(self, state, final_nose):
        heading_error = abs(math.remainder(state.yaw_rad - final_nose, math.pi))
        return (heading_error <= math.radians(self.settings.align_heading_tol_deg)
                and self._pose_inside(state.x, state.y, state.yaw_rad, state.length_m, state.width_m))

    def _park_output(self, state, final_nose, step_s):
        valid_pose = self._pose_acceptable(state, final_nose)
        if not valid_pose:
            self.fault = "驻车姿态不合格：车身未完全入位或航向超差"
        position = (state.x, state.y)
        quiet = (
            self.gear_echo == "parking" and self.quiet_time >= 0.10
            and abs(state.speed_mps) <= self.settings.quiet_speed_mps
            and abs(self.accel_filtered) <= self.settings.quiet_accel_mps2
        )
        if not quiet or self.fault or (
            self.hold_position is not None and math.dist(position, self.hold_position) > 0.04
        ):
            self.hold_elapsed = 0.0
            self.hold_position = None
        else:
            if self.hold_position is None:
                self.hold_position = position
            self.hold_elapsed += step_s
        self.done = self.hold_elapsed >= self.settings.hold_time_s
        phase = self.fault or ("已完成" if self.done else "驻车保持")
        return self._output(0.0, 0.0, 0.0, "parking", "hold", phase, 0.0, 0.0)


class AngledParkingController(ParkingSafety):
    """斜列式泊车状态机：approach → （reverse: prep）→ maneuver → align/dock → hold。"""

    _ACCEL_FILTER_RATE = 0.25

    def __init__(self, path: PolylinePath, slot: OrientedSlot,
                 settings: AngledParkingSettings, objects=(), road_edges=()) -> None:
        self.settings = settings
        self.slot = slot
        self._init_safety(objects, road_edges)
        self.notes: list[str] = []
        self.center = (slot.slot.x, slot.slot.y)
        self.h = slot.lateral_m
        self.axis = slot.axis
        self.cross = slot.cross
        self.axis_heading = slot.axis_heading_rad
        self.beta = slot.angle_rad
        self.abs_beta = abs(self.beta)
        if not (math.radians(settings.min_angle_deg)
                <= self.abs_beta <= math.radians(settings.max_angle_deg)):
            raise ValueError(
                f"车位长轴与车道夹角 {slot.angle_deg:.1f}° 不在异形斜列"
                f"车位范围（{settings.min_angle_deg:.0f}°~"
                f"{settings.max_angle_deg:.0f}°）内。"
            )
        if not (settings.min_lateral_m <= self.h <= settings.max_lateral_m):
            raise ValueError(
                f"车位中心到车道距离 {self.h:.2f} m 超出可泊范围。"
            )
        self.lane_heading = slot.lane_heading_rad
        self.tangent = (math.cos(self.lane_heading),
                        math.sin(self.lane_heading))
        toward = (slot.slot.x - slot.lane_point[0],
                  slot.slot.y - slot.lane_point[1])
        self.blinker_left = (self.tangent[0] * toward[1]
                             - self.tangent[1] * toward[0]) > 0.0
        self.entry = slot.entry_point

        self.forward_plans = self._evaluate_plans(False)
        self.reverse_plans = self._evaluate_plans(True)
        self.plan = self._choose_plan()
        # 平台路线可能不够长，按实际选中的转弯/倒车起点沿末端切向延长。
        if self.plan.stage_station_m > path.length_m - 1.0:
            path = path.extend_straight(
                self.plan.stage_station_m - path.length_m + 5.0
            )
            self.notes.append("平台路线长度不足，已沿末端切向延长")
        self.path = path
        self.stage_station_m = self.plan.stage_station_m
        self.maneuver_path: PolylinePath | None = None
        self.maneuver_arc = self.plan
        self.presteer_elapsed_s = 0.0
        self.presteer_ready_s = 0.0
        self.final_nose_rad = self.plan.final_nose_rad

        self.phase = "approach"
        self.tracker = PedalTracker()
        self.steering = 0.0
        self.last_station: float | None = None
        self.last_speed = 0.0
        self.state_x = 0.0
        self.state_y = 0.0
        self.state_yaw = 0.0
        self.accel_filtered = 0.0
        self.stall_time = 0.0
        self.previous_target: float | None = None
        self.maneuver_started_s: float | None = None
        self.maneuver_initial_heading_error: float | None = None
        self.checkpoint_elapsed_s = 0.0
        self.reposition_start: tuple[float, float] | None = None
        self.reposition_elapsed_s = 0.0
        self.reposition_done = False
        self.align_elapsed_s = 0.0
        self.align_corrected = False
        self.dock_replanned = False
        self.dock_path: PolylinePath | None = None
        self.dock_last_station: float | None = None
        self.dock_elapsed_s = 0.0
        self._dock_timeout_s = self.settings.dock_timeout_s
        self.hold_elapsed = 0.0
        self.done = False
        self.timeout = False
        self.approach_elapsed_s = 0.0

    # ----------------------------------------------------------- 几何规划
    def _arc_plan(self, radius: float, reverse: bool, lead_m=0.0,
                  end_lateral_m=0.0) -> ArcPlan | None:
        """解析求一段切于车道与车位中心线的圆弧，返回完整路径。"""
        settings = self.settings
        if not (settings.radius_min_m * 0.98 <= radius <= settings.radius_max_m):
            return None
        wheel_angle = math.atan(settings.wheelbase_m / radius)
        if wheel_angle / settings.wheel_angle_per_steer_rad \
                > settings.max_steering * 0.98:
            return None

        t = self.tangent
        t0 = (-t[0], -t[1]) if reverse else t
        d = self.axis
        beta_turn = math.remainder(math.atan2(d[1], d[0])
                                   - math.atan2(t0[1], t0[0]), math.tau)
        if abs(beta_turn) < math.radians(8.0) \
                or abs(abs(beta_turn) - math.pi) < math.radians(8.0):
            return None
        side = 1.0 if beta_turn > 0.0 else -1.0
        left0 = _rot90(t0)
        leftd = _rot90(d)
        denominator = _dot(t0, leftd)
        if abs(denominator) < 1e-4:
            return None
        p0 = self.slot.lane_point
        final_nose = math.remainder(self.axis_heading + (math.pi if reverse else 0.0), math.tau)
        offset = settings.rear_axle_offset_m
        body_end = tuple(self.center[i] + end_lateral_m * self.cross[i] for i in (0, 1))
        c = (body_end[0] - offset * math.cos(final_nose), body_end[1] - offset * math.sin(final_nose))
        # O 在起点直线的 side*R 侧，也在终点直线的 side*R 侧。
        along = (side * radius * (1.0 - _dot(left0, leftd))
                 - _dot((p0[0] - c[0], p0[1] - c[1]), leftd)) / denominator
        o = (p0[0] + side * radius * left0[0] + along * t0[0],
             p0[1] + side * radius * left0[1] + along * t0[1])
        s = (o[0] - side * radius * left0[0],
             o[1] - side * radius * left0[1])
        t_end = (o[0] - side * radius * leftd[0],
                 o[1] - side * radius * leftd[1])
        q = _dot((c[0] - t_end[0], c[1] - t_end[1]), d)
        if q < -0.02:
            return None
        if q < 0.0:
            q = 0.0

        # 圆弧参数角必须与 beta_turn 一致。
        phi0 = math.atan2(s[1] - o[1], s[0] - o[0])
        phi1 = math.atan2(t_end[1] - o[1], t_end[0] - o[0])
        sweep = math.remainder(phi1 - phi0, math.tau)
        if abs(abs(sweep) - abs(beta_turn)) > math.radians(1.0) \
                or sweep * beta_turn <= 0.0:
            return None

        # 同一圆弧可以从静止直接进入，也可以从车道上的直退段驶入。
        lead = lead_m if reverse else 0.0
        stage = (s[0] + t[0] * lead, s[1] + t[1] * lead)
        points: list[tuple[float, float]] = []
        if lead > 0.0:
            points.append(stage)
            lead_steps = max(1, int(math.ceil(lead / 0.10)))
            for index in range(1, lead_steps + 1):
                ratio = index / lead_steps
                points.append((stage[0] - t[0] * lead * ratio,
                               stage[1] - t[1] * lead * ratio))
        else:
            points.append(s)
        arc_steps = max(24, int(math.ceil(abs(beta_turn) * radius / 0.08)))
        for index in range(1, arc_steps + 1):
            phi = phi0 + beta_turn * index / arc_steps
            points.append((o[0] + radius * math.cos(phi),
                           o[1] + radius * math.sin(phi)))
        straight_steps = max(2, int(math.ceil(max(q, 0.02) / 0.08)))
        for index in range(1, straight_steps + 1):
            ratio = index / straight_steps
            points.append((t_end[0] + (c[0] - t_end[0]) * ratio,
                           t_end[1] + (c[1] - t_end[1]) * ratio))

        # 起点弧长：把圆弧起点投影到车道中心线上；倒车时再加直退段。
        arc_station = _dot((s[0] - p0[0], s[1] - p0[1]), t)
        stage_station = self.slot.lane_station_m + arc_station + lead + offset
        stage_point = (stage[0] + offset * t[0], stage[1] + offset * t[1])
        collision_free = not self._path_collides(PolylinePath(points), reverse, rear_axle=True)
        final_inside = self._pose_inside(*body_end, final_nose, settings.ego_length_m, settings.ego_width_m)
        note = ""
        if lead > 0.0:
            note = f"倒车先沿车道直退 {lead:.1f} m"
        if not final_inside:
            note = (note + "；" if note else "") + "终点车体超出车位边界"
        if not collision_free:
            note = (note + "；" if note else "") + "路径与停放车辆重叠"
        return ArcPlan(
            reverse=reverse, radius_m=radius, turn_rad=beta_turn,
            stage_point=stage_point, stage_station_m=stage_station,
            arc_start=s, arc_end=t_end, final_point=body_end,
            final_nose_rad=final_nose, straight_m=q, lead_m=lead,
            points=tuple(points), collision_free=collision_free,
            final_inside=final_inside, end_lateral_m=end_lateral_m, note=note,
        )

    def _evaluate_plans(self, reverse: bool) -> list[ArcPlan]:
        radii = self.settings.arc_radius_candidates
        if not radii:
            return []
        lo = math.ceil(self.settings.radius_min_m * 20)
        hi = math.floor((self.settings.radius_max_m if reverse else min(self.settings.radius_max_m, max(radii))) * 20)
        configured = list(radii)
        if reverse:
            # 两侧紧凑时，多比较几组半径和安全终点，而不按半径最大直接选。
            configured.extend(index / 20 for index in range(lo, hi + 1, 2)
                              if index / 20 not in radii)
        lateral = max(0.0, min(0.10, (self.slot.short_m - self.settings.ego_width_m) / 2 - 0.055))
        offsets = (0.0, -lateral, lateral) if reverse and lateral >= 0.02 else (0.0,)
        leads = (0.0, self.settings.reverse_lead_m) if reverse and self.settings.reverse_lead_m > 0.0 else (0.0,)
        plans = []
        for radius, offset, lead in product(configured, offsets, leads):
            plan = self._arc_plan(radius, reverse, lead, offset)
            if plan is None or plan.stage_station_m < 0.15:
                continue
            if reverse and plan.collision_free and plan.final_inside:
                path = self._build_path(plan)
                clearance = self.settings.collision_buffer_m
                for extra in (0.025, 0.050, 0.080, 0.120, 0.160, 0.200):
                    margin = self.settings.collision_buffer_m + extra
                    if self._path_collides(path, True, margin=margin, rear_axle=True):
                        break
                    clearance = margin
                plan = replace(plan, clearance_m=clearance)
            plans.append(plan)
        if not reverse and not any(plan.collision_free and plan.final_inside for plan in plans):
            for index in range(hi, lo - 1, -1):
                plan = self._arc_plan(index / 20, False)
                if plan is not None and plan.stage_station_m >= 0.15 and plan.collision_free and plan.final_inside:
                    plans.append(plan)
                    break
        return plans

    def _reverse_score(self, plan: ArcPlan) -> float:
        steering = math.atan(self.settings.wheelbase_m / plan.radius_m) / self.settings.wheel_angle_per_steer_rad
        # 净空是首要指标，保留舵量余量，并减少无法帮助入位的直退距离和终点偏置。
        return plan.clearance_m - 0.065 * steering ** 2 - 0.014 * plan.lead_m - 0.12 * abs(plan.end_lateral_m)

    def _natural(self, plan: ArcPlan) -> bool:
        """起点是否在合理的一侧：正向在车位前、倒车在车位后。"""
        tolerance = 0.5
        if plan.reverse:
            return plan.stage_station_m >= self.slot.lane_station_m - tolerance
        return plan.stage_station_m <= self.slot.lane_station_m + tolerance

    def _gentle(self, plan: ArcPlan) -> bool:
        return abs(plan.turn_rad) <= math.radians(95.0)

    def _choose_plan(self) -> ArcPlan:
        mode = self.settings.entry_mode

        def usable(plans):
            return [p for p in plans if p.collision_free and p.final_inside]

        if mode == "forward":
            pool = usable(self.forward_plans)
            if not pool:
                raise ValueError("正向入库没有可行圆弧，无法规划。")
            return pool[0]
        if mode == "reverse":
            pool = usable(self.reverse_plans)
            if not pool:
                raise ValueError(
                    "倒车入库没有可行圆弧（斜列车位通常需要更小半径），"
                    "请改用 entry_mode='forward' 或 'auto'。"
                )
            return max(pool, key=self._reverse_score)

        forward_ok = [p for p in usable(self.forward_plans)
                      if self._natural(p) and self._gentle(p)]
        reverse_ok = [p for p in usable(self.reverse_plans)
                      if self._natural(p) and self._gentle(p)]
        reverse_ok.sort(key=self._reverse_score, reverse=True)
        if forward_ok:
            return forward_ok[0]
        if reverse_ok:
            return reverse_ok[0]
        forward_ok = usable(self.forward_plans)
        reverse_ok = sorted(usable(self.reverse_plans), key=self._reverse_score, reverse=True)
        if forward_ok:
            return forward_ok[0]
        if reverse_ok:
            return reverse_ok[0]
        raise ValueError(
            "正向和倒车入库都没有可行圆弧；请核对车位尺寸、朝向和主车尺寸。"
        )

    def _build_path(self, plan: ArcPlan) -> PolylinePath:
        return PolylinePath(list(plan.points), "异形泊车圆弧路径")

    def _pose_inside(self, x: float, y: float, yaw: float,
                     length: float, width: float) -> bool:
        cosine, sine = math.cos(yaw), math.sin(yaw)
        for dx, dy in ((length / 2, width / 2), (length / 2, -width / 2),
                       (-length / 2, -width / 2), (-length / 2, width / 2)):
            px = x + cosine * dx - sine * dy
            py = y + sine * dx + cosine * dy
            if not point_in_obb(
                px, py, self.slot.slot.x, self.slot.slot.y,
                (self.axis, self.cross),
                (0.5 * self.slot.long_m, 0.5 * self.slot.short_m), 0.0,
            ):
                return False
        return True

    def _reverse_reason(self) -> str:
        """说明倒车方案为何可行/不可行，供日志核对。"""
        usable = [p for p in self.reverse_plans
                  if p.collision_free and p.final_inside]
        if usable:
            best = self.plan if self.plan.reverse else max(usable, key=self._reverse_score)
            return (
                f"倒车方案可行：R={best.radius_m:.2f} m、转弯 "
                f"{math.degrees(abs(best.turn_rad)):.1f}°，倒车起点 "
                f"({best.stage_point[0]:.2f}, {best.stage_point[1]:.2f})"
            )
        if self.reverse_plans:
            return "倒车几何可行，但所有候选都与停放车辆重叠或车体超出车位"
        sin_beta = math.sin(self.abs_beta)
        if sin_beta < 1e-6:
            return "倒车方案不可行：车位与车道接近平行"
        need_radius = self.h / (1.0 + math.cos(self.abs_beta))
        return (
            f"倒车方案不可行：转弯角 {180.0 - math.degrees(self.abs_beta):.1f}°，"
            f"需要 R≤{need_radius:.2f} m（最小转弯半径 "
            f"{self.settings.radius_min_m:.2f} m），采用正向入库"
        )

    def _forward_reason(self) -> str:
        usable = [p for p in self.forward_plans
                  if p.collision_free and p.final_inside]
        if usable:
            best = usable[0]
            return (
                f"正向方案可行：R={best.radius_m:.2f} m、转弯 "
                f"{math.degrees(abs(best.turn_rad)):.1f}°，转弯起点 "
                f"({best.stage_point[0]:.2f}, {best.stage_point[1]:.2f})"
            )
        if self.forward_plans:
            return "正向几何可行，但所有候选都与停放车辆重叠或车体超出车位"
        need_radius = self.h / (1.0 - math.cos(self.abs_beta))
        return (
            f"正向方案不可行：需要 R≤{need_radius:.2f} m 才能保证圆弧终点"
            f"不越过车位中心"
        )

    def plan_summary(self) -> str:
        slot = self.slot
        plan = self.plan
        mode_text = "倒车入库（车头朝车道）" if plan.reverse \
            else "正向入库（车头朝车位深处）"
        entry = self.entry
        if plan.reverse and plan.lead_m <= 0.01:
            stage_text = f"倒车起点 ({plan.stage_point[0]:.2f}, {plan.stage_point[1]:.2f})，停稳预转向后入弧，"
        elif plan.reverse:
            stage_text = (
                f"倒车起点 ({plan.stage_point[0]:.2f}, "
                f"{plan.stage_point[1]:.2f})，先沿车道直退 "
                f"{plan.lead_m:.2f} m 到后轴圆弧起点 "
                f"({plan.arc_start[0]:.2f}, {plan.arc_start[1]:.2f})，"
            )
        else:
            stage_text = (
                f"转弯起点 ({plan.stage_point[0]:.2f}, "
                f"{plan.stage_point[1]:.2f})，"
            )
        text = (
            f"目标斜列车位 #{slot.slot.id} 中心 "
            f"({slot.slot.x:.2f}, {slot.slot.y:.2f})，"
            f"长×短 {slot.long_m:.2f}×{slot.short_m:.2f} m，"
            f"距车道 {self.h:.2f} m，车位长轴与车道夹角 "
            f"{slot.angle_deg:+.1f}°（{'左' if self.blinker_left else '右'}侧），"
            f"车位中心线与车道交点 ({entry[0]:.2f}, {entry[1]:.2f})；"
            f"入位方式 {mode_text}；半径 {plan.radius_m:.2f} m，"
            f"转弯 {math.degrees(abs(plan.turn_rad)):.1f}°，"
            f"{stage_text}"
            f"后轴圆弧终点 ({plan.arc_end[0]:.2f}, {plan.arc_end[1]:.2f})，"
            f"定位点前置 {self.settings.rear_axle_offset_m:.2f} m，"
            f"终点前直线 {plan.straight_m:.2f} m，"
            f"终态车头 {math.degrees(plan.final_nose_rad):.1f}°；"
            f"{self._forward_reason()}；{self._reverse_reason()}"
        )
        if plan.reverse:
            text += f"；倒车整车碰撞校验外扩量 {plan.clearance_m:.3f} m"
        if plan.note:
            text += f"；{plan.note}"
        for note in self.notes:
            text += f"；{note}"
        return text

    # ------------------------------------------------------------------ 主循环
    def _update(self, state: VehicleState, elapsed_s: float, step_s: float) -> Control:
        self.state_x, self.state_y, self.state_yaw = (
            state.x, state.y, state.yaw_rad
        )
        speed = abs(state.speed_mps)
        self.stall_time = self.stall_time + step_s if speed < 0.10 else 0.0
        raw_accel = (speed - self.last_speed) / step_s
        self.accel_filtered += self._ACCEL_FILTER_RATE * (
            raw_accel - self.accel_filtered
        )
        self.last_speed = speed

        if self.phase == "approach":
            return self._approach_update(state, speed, step_s)
        if self.phase == "prep":
            return self._prep_update(state, speed, step_s)
        if self.phase == "reverse_setup":
            return self._reverse_setup(state, speed, step_s)
        if self.phase == "maneuver":
            return self._maneuver_update(state, speed, step_s)
        if self.phase == "checkpoint":
            return self._checkpoint_update(state, speed, step_s)
        if self.phase == "reposition":
            return self._reposition_update(state, speed, step_s)
        if self.phase == "align":
            return self._align_update(state, speed, step_s)
        if self.phase == "dock":
            return self._dock_update(state, speed, step_s)
        if self.phase == "straighten":
            return self._straighten_update(state, speed, step_s)
        return self._park_output(state, self.final_nose_rad, step_s)

    # ------------------------------------------------------------ 接近与转弯
    def _approach_update(self, state: VehicleState, speed: float,
                         step_s: float) -> Control:
        self.approach_elapsed_s += step_s
        projection = self.path.project(state.x, state.y, self.last_station)
        self.last_station = projection.station_m
        remaining = self.stage_station_m - projection.station_m
        if self.approach_elapsed_s >= self.settings.approach_timeout_s and not self.plan.reverse:
            self.fault = "接近倒车/入库起点超时"
            return self._output(0.0, self._stop_brake(speed, step_s), self.steering,
                                "drive", "approach", self.fault, max(0.0, remaining), 0.0)

        if self.plan.reverse:
            # 倒车入库：先驶过车位，在倒车起点停稳后换倒挡。
            if remaining <= self.settings.approach_margin_m \
                    and speed <= self.settings.hold_enter_speed_mps:
                self.phase = "prep"
                self.tracker.update(0.0, speed, step_s)
                return self._output(
                    0.0, self._stop_brake(speed, step_s), self.steering,
                    "drive", "prep", "倒车起点停车",
                    max(0.0, remaining), 0.0,
                )
            target = self._speed_envelope(
                max(remaining, 0.0), self.settings.approach_decel_mps2,
                self.settings.approach_margin_m, self.settings.cruise_speed_mps,
            )
        else:
            # 正向入库：不熄火、不换挡，以 entry_speed 进入圆弧。
            if (remaining <= self.settings.stage_tolerance_m
                    and speed <= self.settings.entry_speed_mps + 0.45) \
                    or remaining < -0.8:
                return self._start_maneuver(state, speed, step_s)
            target = min(
                self.settings.cruise_speed_mps,
                max(self.settings.entry_speed_mps,
                    math.sqrt(2.0 * self.settings.approach_decel_mps2
                              * max(remaining, 0.0))),
            )
            if remaining <= self.settings.stage_tolerance_m + 0.6:
                target = min(target, self.settings.entry_speed_mps + 0.10)

        target = self._slew_target(target, step_s)
        steering = self._forward_steering(
            state, projection.station_m, remaining, speed, step_s
        )
        throttle, brake = self.tracker.update(target, speed, step_s)
        throttle, brake = self._govern_accel(throttle, brake, speed)
        return self._output(
            throttle, brake, steering, "drive", "approach", "接近车位",
            remaining, target,
        )

    def _prep_update(self, state: VehicleState, speed: float,
                     step_s: float) -> Control:
        if self.quiet_time < 0.10:
            return self._output(0.0, self._stop_brake(speed, step_s), self.steering,
                                "drive", "prep", "倒车起点停稳", 0.0, 0.0)
        return self._start_maneuver(state, speed, step_s)

    def _start_maneuver(self, state: VehicleState, speed: float, step_s: float) -> Control:
        """按实际停稳位姿重建圆弧路径并进入入库阶段。"""
        try:
            candidate, path = self._rebuild_path(state)
        except ValueError as exc:
            self.fault = str(exc)
            return self._output(0.0, 0.0, 0.0, "parking", "hold", self.fault, 0.0, 0.0)
        self.maneuver_arc = candidate
        self.maneuver_path = path
        self.phase = "maneuver"
        self.maneuver_started_s = 0.0
        self.last_station = None
        self.previous_target = None
        gear = "reverse" if self.plan.reverse else "drive"
        if self.plan.reverse:
            if candidate.lead_m <= 0.10:
                self.phase = "reverse_setup"
                self.presteer_elapsed_s = self.presteer_ready_s = 0.0
                return self._reverse_setup(state, speed, step_s)
            # 换倒挡首帧不加油，避免带速换挡。
            return self._output(
                0.0, 0.0, self.steering, "reverse", "maneuver", "开始倒车",
                self.maneuver_path.length_m, 0.0,
            )
        target = min(self.settings.park_speed_mps,
                     max(self.settings.entry_speed_mps, speed))
        return self._output(
            0.0, 0.0, self.steering, gear, "maneuver", "进入圆弧",
            self.maneuver_path.length_m, target,
        )

    def _reverse_setup(self, state: VehicleState, speed: float, step_s: float) -> Control:
        """车辆停稳后预置倒车弧的舵角，带着有效舵角起步。"""
        target = math.copysign(
            math.atan(self.settings.wheelbase_m / self.maneuver_arc.radius_m)
            / self.settings.wheel_angle_per_steer_rad, self.maneuver_arc.turn_rad,
        )
        steering = self._apply_steering(target, step_s)
        self.presteer_elapsed_s += step_s
        if abs(steering - target) <= 0.02 and self.quiet_time >= 0.10:
            if self.steering_echo is not None and abs(self.steering_echo - target) <= 0.12:
                self.presteer_ready_s += step_s
            else:
                self.presteer_ready_s = 0.0

        # 有挡位和转向回显的实车按回显放行；回显缺失时按执行滞后留出时间。
        estimated = self.settings.reverse_steering_lag_s + abs(target) / self.settings.steering_slew_per_s
        ready = self.presteer_ready_s >= 0.08 or (self.steering_echo is None and self.presteer_elapsed_s >= estimated)
        if not ready and self.presteer_elapsed_s >= 2.2:
            self.fault = "倒车预转向未到位，停止起步"
        if ready and self.quiet_time >= 0.10:
            self.phase = "maneuver"
            logger.info("异形泊车预转向完成：转向指令 %+.3f，回显 %s", steering,
                        f"{self.steering_echo:+.3f}" if self.steering_echo is not None else "无")
            return self._output(0.0, 0.0, steering, "reverse", "prep", "预转向完成，换倒挡",
                                self.maneuver_path.length_m, 0.0)
        brake = self._stop_brake(speed, step_s)
        return self._output(0.0, max(brake, 0.02), steering, self.gear_echo, "prep", "倒车起点预转向",
                            self.maneuver_path.length_m, 0.0)

    def _rebuild_path(self, state: VehicleState) -> tuple[ArcPlan, PolylinePath]:
        """用实际停车弧长微调圆弧，保持选中起点类型和终点横向位置。"""
        projection = self.path.project(state.x, state.y)
        base = self.plan
        slope = math.tan(abs(base.turn_rad) / 2.0) * (1.0 if base.reverse else -1.0)
        radius = base.radius_m + (projection.station_m - base.stage_station_m) / slope
        plan = self._arc_plan(radius, base.reverse, base.lead_m, base.end_lateral_m)
        candidates = []
        travel_yaw = state.yaw_rad + (math.pi if base.reverse else 0.0)
        for candidate in (plan, base):
            if candidate is None or not candidate.collision_free or not candidate.final_inside:
                continue
            path = self._build_path(candidate)
            if candidate is plan and base.reverse:
                margin = max(self.settings.collision_buffer_m, min(0.14, base.clearance_m - 0.035))
                if self._path_collides(path, True, margin=margin, rear_axle=True):
                    continue
            initial = path.project(*self._rear_axle_xy(state))
            angle_error = abs(math.remainder(initial.heading_rad - travel_yaw, math.tau))
            if initial.distance_m <= 0.40 and initial.station_m <= 1.0 and angle_error <= 0.30:
                candidates.append((initial.distance_m + 0.75 * angle_error, candidate, path))
        if candidates:
            _, candidate, path = min(candidates, key=lambda item: item[0])
            return candidate, path
        raise ValueError("实际入库起点偏离可行圆弧，或圆弧被阻挡")

    # ------------------------------------------------------------ 入库跟踪
    def _maneuver_update(self, state: VehicleState, speed: float,
                         step_s: float) -> Control:
        assert self.maneuver_path is not None
        self.maneuver_started_s = (self.maneuver_started_s or 0.0) + step_s
        # 单向圆弧路径没有折返。使用最近投影，避免低速时投影粘住上一线段。
        projection = self.maneuver_path.project(*self._rear_axle_xy(state))
        self.last_station = projection.station_m
        remaining = self.maneuver_path.length_m - projection.station_m
        # 位姿检查点：车头已经转到车位长轴方向，但离车位中心还很远，说明
        # 实际转弯半径比规划的紧（平台方向盘响应、车速波动都会造成），
        # 继续按旧圆弧跟踪会一路转过头。此时停车回正，改按实际位姿精修。
        pose_along, pose_lateral, pose_heading = self._pose_errors(state)
        initial_heading = self.maneuver_initial_heading_error
        if initial_heading is None:
            initial_heading = pose_heading
            self.maneuver_initial_heading_error = pose_heading
        if self.settings.checkpoint_enabled and self.plan.reverse:
            turned = abs(initial_heading) - abs(pose_heading)
            distance = math.hypot(
                state.x - self.center[0], state.y - self.center[1]
            )
            if (turned >= math.radians(30.0)
                    and abs(math.degrees(pose_heading))
                    <= self.settings.checkpoint_heading_deg
                    and self.settings.checkpoint_min_distance_m
                    <= distance <= self.settings.checkpoint_distance_m
                    and (distance >= self.plan.straight_m + 0.8
                         or abs(projection.lateral_m)
                         > self.settings.checkpoint_lateral_tol_m)
                    and (self.maneuver_started_s or 0.0) >= 2.0):
                if not self.reposition_done and self._needs_reposition(state):
                    self.notes.append(
                        f"航向已对正但距车位 {distance:.2f} m（车位轴纵向 "
                        f"{pose_along:.2f} m、横向 {pose_lateral:+.2f} m，"
                        f"路径横向 {projection.lateral_m:+.2f} m），停车回正"
                        "后前移精修"
                    )
                    self.phase = "checkpoint"
                    self.checkpoint_elapsed_s = 0.0
                    return self._checkpoint_update(state, speed, step_s)
                # 横向偏差不大：不刹停，直接降到精修速度按实际位姿重规划。
                # 22:34 实跑里检查点强制 0.35 刹车造成了 7.5 m/s² 尖峰；
                # 能不停就不停，用低速精修吸收剩余航向/位置误差。
                self.notes.append(
                    f"航向已对正但距车位 {distance:.2f} m（车位轴纵向 "
                    f"{pose_along:.2f} m、横向 {pose_lateral:+.2f} m），"
                    "直接降速按实际位姿精修"
                )
                self.phase = "dock"
                self.dock_elapsed_s = 0.0
                self.dock_path = None
                self.dock_last_station = None
                return self._dock_update(state, speed, step_s)
        if remaining <= self.settings.maneuver_finish_m \
                and speed <= self.settings.hold_enter_speed_mps + 0.05:
            return self._start_finish(state, speed, step_s)
        if (self.maneuver_started_s or 0.0) >= self.settings.maneuver_timeout_s:
            self.notes.append("入库段超时，转入末段对正")
            return self._start_finish(state, speed, step_s)

        target = min(
            self.settings.park_speed_mps,
            self._speed_envelope(
                remaining, self.settings.maneuver_decel_mps2,
                self.settings.maneuver_margin_m, self.settings.park_speed_mps,
            ),
        )
        if remaining <= self.settings.finish_creep_distance_m:
            # 弧末/末段直退必须慢：方向盘回正有 0.5~1 s 滞后，速度越高
            # 滞后距离越长，越容易在车位口转过头擦到相邻车。
            target = min(target, self.settings.finish_creep_speed_mps)
        if remaining <= 0.6:
            target = min(target, 0.18)
        if self.plan.reverse:
            steering = self._reverse_arc_steering(state, projection, speed, step_s)
            in_turn = projection.station_m <= (self.maneuver_arc.lead_m
                       + abs(self.maneuver_arc.turn_rad) * self.maneuver_arc.radius_m + 0.30)
            if in_turn and abs(steering) >= 0.20:
                turn_speed = 0.48 if self.plan.clearance_m < 0.10 else 0.58
                if self.steering_echo is not None and abs(steering - self.steering_echo) > 0.18:
                    turn_speed = 0.21
                target = min(target, turn_speed)
        else:
            steering = self._path_steering(
                state, self.maneuver_path, projection.station_m, step_s,
                reverse=False, lateral_m=projection.lateral_m, speed_mps=speed,
            )
        target = self._slew_target(target, step_s)
        throttle, brake = self.tracker.update(target, speed, step_s)
        throttle, brake = self._govern_accel(throttle, brake, speed)
        gear = "reverse" if self.plan.reverse else "drive"
        phase = "沿圆弧倒车" if self.plan.reverse else "沿圆弧入库"
        return self._output(
            throttle, brake, steering, gear, "maneuver", phase,
            remaining, target,
        )

    def _checkpoint_update(self, state: VehicleState, speed: float,
                           step_s: float) -> Control:
        """位姿检查点：先停稳回正方向盘，再按当前位姿重新规划精修路径。

        平台方向盘从高舵角回正需要较长时间，带速切换路径会把滞后带进
        车位口；停稳回正后重新起算，精修段从零舵角开始。
        """
        self.checkpoint_elapsed_s += step_s
        if self.checkpoint_elapsed_s >= self.settings.checkpoint_time_s and self.quiet_time < 0.10:
            self.fault = "泊车检查点未能停稳"
        steering = self._apply_steering(0.0, step_s)
        throttle, brake = self.tracker.update(0.0, speed, step_s)
        # 平台刹车增益很高：0.05 的刹车就能产生约 2 m/s²，强制 0.35 的
        # 刹车会在检查点停出 7.5 m/s² 的加速度尖峰（22:34 实跑）。这里
        # 把检查点刹车限到 0.05，让车在 0.3~0.5 s 内平稳停住。
        brake = min(brake, 0.05)
        gear = "reverse" if self.plan.reverse else "drive"
        if self.quiet_time >= 0.10:
            if self._pose_acceptable(state, self.final_nose_rad):
                return self._finish_motion(state, speed, step_s)
            if not self.reposition_done and self._needs_reposition(state):
                self.notes.append("横向偏差大，先前移出车位口再 S 形倒入")
                self.phase = "reposition"
                self.reposition_start = (state.x, state.y)
                self.reposition_elapsed_s = 0.0
                self.tracker.begin_launch()
                return self._reposition_update(state, speed, step_s)
            self.tracker.begin_launch()
            self.phase = "dock"
            self.dock_elapsed_s = 0.0
            self.dock_path = None
            self.dock_last_station = None
            return self._dock_update(state, speed, step_s)
        return self._output(
            0.0, brake, steering, gear, "checkpoint", "停车回正", 0.0, 0.0,
        )

    def _reposition_update(self, state: VehicleState, speed: float,
                           step_s: float) -> Control:
        """从车位口沿车头方向直行一小段，再用 S 形轨迹倒入。

        检查点若横向偏 1 m 而离车位只有 3 m，S 形轨迹所需半径会小于车辆
        最小转弯半径；先驶出车位口 ``reposition_forward_m``（默认 1.2 m），
        把纵向余量拉长，S 形半径回到可行范围。前进方向是车头朝向（倒车
        入库时即驶离车位），不会碰到相邻停放车辆。
        """
        assert self.reposition_start is not None
        self.reposition_elapsed_s += step_s
        travelled = math.hypot(
            state.x - self.reposition_start[0],
            state.y - self.reposition_start[1],
        )
        remaining = self.settings.reposition_forward_m - travelled
        if remaining <= 0.05 \
                or self.reposition_elapsed_s >= self.settings.reposition_timeout_s:
            self.reposition_done = True
            self.phase = "checkpoint"
            self.checkpoint_elapsed_s = 0.5
            return self._checkpoint_update(state, speed, step_s)
        target = min(
            self.settings.reposition_speed_mps,
            math.sqrt(2.0 * 0.4 * max(remaining, 0.0)) + 0.10,
        )
        steering = self._apply_steering(0.0, step_s)
        throttle, brake = self.tracker.update(target, speed, step_s)
        return self._output(
            throttle, brake, steering, "drive", "reposition", "前移出车位口",
            remaining, target,
        )

    def _axis_s_geometry(self, state: VehicleState):
        """返回 (纵向余量 L, 横向偏差 d, S 形半径 R)；不可用时返回 None。"""
        dx = self.center[0] - state.x
        dy = self.center[1] - state.y
        length = dx * self.axis[0] + dy * self.axis[1]
        lateral = dx * self.cross[0] + dy * self.cross[1]
        if length <= 0.25:
            return None
        if abs(lateral) < 0.03:
            return length, lateral, math.inf
        theta = 2.0 * math.atan(abs(lateral) / length)
        sine = math.sin(theta)
        if sine < 1e-6:
            return None
        radius = length / (2.0 * sine)
        return length, lateral, radius

    def _needs_reposition(self, state: VehicleState) -> bool:
        """是否需要先驶出车位口再加长 S 形轨迹。

        横向偏差超过 0.6 m 时，即使 S 形半径可行，第一段弧也会让车尾
        在车位口附近摆向相邻停放车辆；先直行出车位口
        ``reposition_forward_m``，弧段变缓，车尾远离两侧车辆。横向偏差
        小但半径小于最小半径的 1.15 倍时同样需要前移。
        """
        geometry = self._axis_s_geometry(state)
        if geometry is None:
            return False
        length, lateral, radius = geometry
        if not 0.5 <= length <= 7.0:
            return False
        if abs(lateral) > 0.60:
            return True
        return abs(lateral) > 0.20 \
            and radius < self.settings.radius_min_m * 1.15

    def _plan_axis_s_path(self, state: VehicleState) -> PolylinePath | None:
        """以车位长轴为基准的等半径 S 形精修路径。

        起点在位姿处，终点是车位中心 C，两端切向都沿车位长轴。若起点
        纵向余量 L、横向偏差 d，则两段等半径圆弧满足
        ``L = 2R·sinθ``、``|d| = 2R(1−cosθ)``，解出 R 和 θ。这条轨迹的
        曲率是给定两端位姿下的最小值，比三次贝塞尔更容易跟踪。
        """
        geometry = self._axis_s_geometry(state)
        if geometry is None:
            return None
        length, lateral, radius = geometry
        if length < 0.6:
            return None
        if radius < self.settings.radius_min_m * 1.02 or radius > 60.0:
            return None
        axis = self.axis
        if abs(lateral) < 0.03:
            steps = max(2, int(math.ceil(length / 0.10)))
            return PolylinePath(
                [(state.x + axis[0] * length * index / steps,
                  state.y + axis[1] * length * index / steps)
                 for index in range(steps + 1)],
                "车位长轴直入路径",
            )
        theta = 2.0 * math.atan(abs(lateral) / length)
        sine, cosine = math.sin(theta), math.cos(theta)
        side = 1.0 if lateral > 0.0 else -1.0
        # u 沿车位长轴指向车位中心，w 指向横向偏差一侧。
        ux, uy = axis
        wx, wy = side * self.cross[0], side * self.cross[1]
        points: list[tuple[float, float]] = [(state.x, state.y)]

        def append_at(x_local: float, y_local: float) -> None:
            points.append((state.x + ux * x_local + wx * y_local,
                           state.y + uy * x_local + wy * y_local))

        first_steps = max(8, int(math.ceil(radius * theta / 0.08)))
        for index in range(1, first_steps + 1):
            angle = theta * index / first_steps
            append_at(radius * math.sin(angle),
                      radius * (1.0 - math.cos(angle)))
        second_steps = max(8, int(math.ceil(radius * theta / 0.08)))
        for index in range(1, second_steps + 1):
            angle = theta * (1.0 - index / second_steps)
            append_at(
                radius * sine + radius * (sine - math.sin(angle)),
                radius * (1.0 - cosine) + radius * (math.cos(angle) - cosine),
            )
        return PolylinePath(points, "车位长轴 S 形精修路径")

    # ------------------------------------------------------------ 末段对正
    def _pose_errors(self, state: VehicleState) -> tuple[float, float, float]:
        dx = self.center[0] - state.x
        dy = self.center[1] - state.y
        along = dx * self.axis[0] + dy * self.axis[1]
        lateral = dx * self.cross[0] + dy * self.cross[1]
        heading = math.remainder(self.final_nose_rad - state.yaw_rad, math.tau)
        return along, lateral, heading

    def _start_finish(self, state: VehicleState, speed: float,
                      step_s: float) -> Control:
        along, lateral, heading = self._pose_errors(state)
        heading_deg = abs(math.degrees(heading))
        if self._pose_acceptable(state, self.final_nose_rad):
            return self._finish_motion(state, speed, step_s)
        if abs(lateral) <= self._lateral_tolerance() \
                and heading_deg <= self.settings.align_heading_tol_deg + 3.0 \
                and abs(along) >= 0.06:
            # 主要剩纵向误差：沿车位长轴小距离蠕行补正。
            self.phase = "align"
            self.align_elapsed_s = 0.0
            self.align_corrected = False
            return self._align_update(state, speed, step_s)
        # 横向或航向残差较大：按当前位姿重规划一条短贝塞尔精修路径。
        self.phase = "dock"
        self.dock_elapsed_s = 0.0
        self.dock_path = None
        self.dock_last_station = None
        return self._dock_update(state, speed, step_s)

    def _align_update(self, state: VehicleState, speed: float,
                      step_s: float) -> Control:
        self.align_elapsed_s += step_s
        if self._pose_acceptable(state, self.final_nose_rad):
            return self._finish_motion(state, speed, step_s)
        along, _, heading = self._pose_errors(state)
        heading_deg = abs(math.degrees(heading))
        heading_tol = self.settings.align_heading_tol_deg
        if heading_deg <= heading_tol:
            self.align_corrected = True
        # 车已经在车位中心但航向还偏：不能原地打方向，也没有足够纵向
        # 距离边倒边转。先向车位口方向前进一小段（倒车入库时前进是出库
        # 方向，不会撞到相邻车），带转向把车头转正，再沿轴倒回中心。
        correcting = (heading_deg > heading_tol
                      and abs(along) <= self.settings.align_pullout_m
                      and not self.align_corrected)
        if correcting:
            gear = "drive" if self.plan.reverse else "reverse"
        else:
            gear = self._align_gear(along)
        if self.align_elapsed_s >= self.settings.align_timeout_s:
            self.fault = "末段对正超时，车身未达入位要求"
            return self._finish_motion(state, speed, step_s)
        # 前进时车头左偏（航向误差为正）要向左打方向（负）；倒车相反。
        sign = -1.0 if gear == "drive" else 1.0
        gain = self.settings.align_gain
        limit = 0.60 if correcting else 0.35
        target = _clamp(sign * gain * heading, -limit, limit)
        steering = self._apply_steering(target, step_s)
        target_speed = self.settings.align_speed_mps
        throttle, brake = self.tracker.update(target_speed, speed, step_s)
        return self._output(
            throttle, brake, steering, gear, "align", "沿车位中心对正",
            abs(along), target_speed,
        )

    def _align_gear(self, along: float) -> str:
        """沿位姿误差方向选挡。

        ``along = (C − pos)·axis``：为正表示车位中心在车位长轴正方向。
        倒车入库时车头朝 −axis，前进只会让 along 更大，必须挂倒挡；正向
        入库相反。此前按 along 正负直接选 drive 的写法在倒车入库时是反的，
        末段会朝车位外开走。
        """
        if self.plan.reverse:
            return "drive" if along < 0.0 else "reverse"
        return "drive" if along >= 0.0 else "reverse"

    def _lateral_tolerance(self) -> float:
        """按车位宽度和主车宽度取允许的横向残差。"""
        margin = 0.5 * (self.slot.short_m - self.settings.ego_width_m) - 0.05
        return max(0.04, min(self.settings.align_lateral_tol_m, margin))

    def _plan_dock_path(self, state: VehicleState) -> PolylinePath:
        """搜索满足当前/最终航向、车身净空和转向曲率的精修轨迹。"""
        reverse = self.plan.reverse
        travel = state.yaw_rad + (math.pi if reverse else 0.0)
        direction = (math.cos(travel), math.sin(travel))
        start = (state.x, state.y)
        length, width = state.length_m, state.width_m

        def collision_free(path):
            return not self._path_collides(path, reverse, length=length, width=width)

        heading_error = abs(math.remainder(self.axis_heading - travel, math.tau))
        if reverse and heading_error <= math.radians(1.0):
            axis_path = self._plan_axis_s_path(state)
            if axis_path is not None and collision_free(axis_path):
                return axis_path

        # 中心优先，紧凑车位允许在整车仍有余量的位置提前停下。
        along_limit = max(0.0, min(0.20, (self.slot.long_m - length) / 2 - 0.07))
        lateral_limit = max(0.0, min(0.10, (self.slot.short_m - width) / 2 - 0.055))
        offsets = product((0.0, -0.75 * along_limit, along_limit),
                          (0.0, -0.75 * lateral_limit, 0.75 * lateral_limit, -lateral_limit, lateral_limit))
        curvature_limit = 0.97 / self.settings.radius_min_m
        candidates = []
        for along, lateral in offsets:
            end = tuple(self.center[i] + along * self.axis[i] + lateral * self.cross[i] for i in (0, 1))
            distance = math.dist(start, end)
            if distance < 0.50 or not self._pose_inside(*end, self.final_nose_rad, length, width):
                continue
            for first, last in product((0.24, 0.33, 0.40, 0.50), repeat=2):
                points = self._dock_curve(start, end, direction, distance * first, distance * last, curvature_limit)
                if points is None:
                    continue
                shape, curvature = points
                score = curvature + 0.14 * abs(along) + 0.25 * abs(lateral)
                candidates.append((score, shape))

        for _, points in sorted(candidates, key=lambda item: item[0]):
            path = PolylinePath(points, "异形泊车精修路径")
            if collision_free(path):
                return path
        raise ValueError("精修无可行轨迹：请检查车位口净空或车辆位姿")

    def _dock_curve(self, start, end, direction, start_handle, end_handle, curvature_limit):
        p1 = tuple(start[i] + start_handle * direction[i] for i in (0, 1))
        p2 = tuple(end[i] - end_handle * self.axis[i] for i in (0, 1))
        a = tuple(p1[i] - start[i] for i in (0, 1))
        b = tuple(p2[i] - p1[i] for i in (0, 1))
        c = tuple(end[i] - p2[i] for i in (0, 1))
        points = []
        max_curvature = 0.0
        steps = max(40, math.ceil(math.dist(start, end) / 0.08))
        for index in range(steps + 1):
            t = index / steps
            u = 1.0 - t
            vx, vy = (3 * (u * u * a[i] + 2 * u * t * b[i] + t * t * c[i]) for i in (0, 1))
            ax, ay = (6 * (u * (b[i] - a[i]) + t * (c[i] - b[i])) for i in (0, 1))
            tangent = math.hypot(vx, vy)
            if tangent < 1e-4 or vx * self.axis[0] + vy * self.axis[1] <= 0.0:
                return None
            max_curvature = max(max_curvature, abs(vx * ay - vy * ax) / tangent ** 3)
            if max_curvature > curvature_limit:
                return None
            points.append(tuple(u ** 3 * start[i] + 3 * u * u * t * p1[i]
                                + 3 * u * t * t * p2[i] + t ** 3 * end[i] for i in (0, 1)))
        return points, max_curvature

    def _set_dock_path(self, path):
        self.dock_path = path
        self.dock_last_station = None
        self.dock_elapsed_s = 0.0
        self._dock_timeout_s = max(self.settings.dock_timeout_s, 3.0 + path.length_m / 0.15)

    def _replan_blocked_motion(self, state, command):
        if command.stage != "dock" or self.dock_replanned:
            return False
        self.dock_replanned = True
        try:
            path = self._plan_dock_path(state)
        except ValueError as exc:
            if self._prepare_dock_reposition(state):
                logger.info("异形泊车停稳后将前移 %0.2f m 再倒车；%s",
                            self.settings.reposition_forward_m, self.block_reason)
                return True
            logger.info("异形泊车停稳后精修重规划未通过：%s；%s", exc, self.block_reason)
            return False
        self._set_dock_path(path)
        logger.info("异形泊车停稳后重新规划 %.2f m 精修轨迹；原受阻原因 %s",
                    path.length_m, self.block_reason)
        return True

    def _prepare_dock_reposition(self, state):
        if not self.plan.reverse:
            return False
        distance = self.settings.reposition_forward_m
        dx, dy = math.cos(state.yaw_rad), math.sin(state.yaw_rad)
        start = (state.x, state.y)
        next_pose = replace(state, x=state.x + distance * dx, y=state.y + distance * dy)
        steps = max(1, math.ceil(distance / 0.10))
        for i in range(steps + 1):
            advance = distance * i / steps
            if self._overlap_object(state.x + advance * dx, state.y + advance * dy,
                                    state.yaw_rad, state.length_m, state.width_m,
                                    self.settings.collision_buffer_m):
                return False
        try:
            self._plan_dock_path(next_pose)
        except ValueError:
            return False
        self.phase = "reposition"
        self.reposition_start = start
        self.reposition_elapsed_s = 0.0
        return True

    def _dock_update(self, state: VehicleState, speed: float,
                     step_s: float) -> Control:
        if self._pose_acceptable(state, self.final_nose_rad):
            return self._finish_motion(state, speed, step_s)
        self.dock_elapsed_s += step_s
        if self.dock_path is None:
            if math.dist((state.x, state.y), self.center) <= 0.40:
                self.phase = "align"
                self.align_elapsed_s = 0.0
                self.align_corrected = False
                return self._align_update(state, speed, step_s)
            if speed < 0.10:
                self.tracker.begin_launch()
            try:
                self._set_dock_path(self._plan_dock_path(state))
            except ValueError as exc:
                if not self.dock_replanned and speed <= 0.07 and self._prepare_dock_reposition(state):
                    self.dock_replanned = True
                    logger.info("异形泊车精修需要前移 %.2f m 建立净空", self.settings.reposition_forward_m)
                    return self._reposition_update(state, speed, step_s)
                self.fault = str(exc)
                return self._finish_motion(state, speed, step_s)
        projection = self.dock_path.project(
            state.x, state.y, self.dock_last_station
        )
        self.dock_last_station = projection.station_m
        remaining = self.dock_path.length_m - projection.station_m
        _, _, heading = self._pose_errors(state)
        gear = "reverse" if self.plan.reverse else "drive"
        if self.dock_elapsed_s >= getattr(
                self, "_dock_timeout_s", self.settings.dock_timeout_s):
            self.fault = "精修超时，车身未达入位要求"
            return self._finish_motion(state, speed, step_s)
        # 短精修路径上车辆会切内弯、投影停在路径末端，继续倒会越过车位
        # 中心越走越远；按位姿判断已经到达/越过中心就停。
        distance_to_center = math.hypot(
            state.x - self.center[0], state.y - self.center[1]
        )
        heading_deg = abs(math.degrees(heading))
        # 22:34 实跑：精修到车位中心时航向还差 6.3°，左侧间距很小。路径
        # 投影在车切内弯后不可靠，不再靠路径切向纠偏，改用位姿对正：
        # 向车位口前进一点、带转向把航向转正，再倒回中心。
        if distance_to_center <= 0.40 \
                and heading_deg > self.settings.align_heading_tol_deg + 0.5:
            if speed < 0.15:
                self.tracker.begin_launch()
            self.phase = "align"
            self.align_elapsed_s = 0.0
            self.align_corrected = False
            return self._align_update(state, speed, step_s)
        if remaining <= self.settings.dock_end_tol_m and self.dock_elapsed_s > 2.0:
            self.phase = "align"
            self.align_elapsed_s = 0.0
            self.align_corrected = False
            return self._align_update(state, speed, step_s)
        target = min(
            self.settings.dock_speed_mps,
            math.sqrt(2.0 * 0.5 * max(remaining - 0.02, 0.0)),
        )
        target = max(target, 0.12)
        if remaining <= 0.8:
            # 车位口最后不到 1 m 再降到蠕行，避免高速带着残余舵角入位。
            target = min(target, 0.22)
        steering = self._path_steering(
            state, self.dock_path, projection.station_m, step_s,
            reverse=self.plan.reverse,
            lateral_m=projection.lateral_m,
            speed_mps=speed,
        )
        throttle, brake = self.tracker.update(target, speed, step_s)
        return self._output(
            throttle, brake, steering, gear, "dock", "精修入库",
            remaining, target,
        )

    # ------------------------------------------------------------ 停稳与保持
    def _finish_motion(self, state: VehicleState, speed: float,
                       step_s: float) -> Control:
        self.phase = "straighten"
        return self._straighten_update(state, speed, step_s)

    def _straighten_update(self, state: VehicleState, speed: float,
                           step_s: float) -> Control:
        steering = self._apply_steering(0.0, step_s)
        if abs(steering) <= 0.03 and self.quiet_time >= 0.10:
            self.phase = "hold"
            return self._park_output(state, self.final_nose_rad, step_s)
        return self._output(0.0, self._stop_brake(speed, step_s), steering,
                            self.gear_echo, "straighten", "停稳回正", 0.0, 0.0)

    # ------------------------------------------------------------ 通用控制
    def _forward_steering(self, state: VehicleState, station: float,
                          remaining: float, speed: float,
                          step_s: float) -> float:
        if remaining <= 2.0:
            heading_error = math.remainder(
                self.lane_heading - state.yaw_rad, math.tau
            )
            target = -1.3 * heading_error
        else:
            lookahead = _clamp(
                self.settings.lookahead_min_m
                + self.settings.lookahead_speed_gain_s * speed,
                self.settings.lookahead_min_m,
                self.settings.lookahead_max_m,
            )
            tx, ty, _ = self.path.point_at(
                min(self.path.length_m, station + lookahead)
            )
            alpha = math.remainder(
                math.atan2(ty - state.y, tx - state.x) - state.yaw_rad,
                math.tau,
            )
            curvature = 2.0 * math.sin(alpha) / max(lookahead, 0.5)
            wheel_angle = math.atan(self.settings.wheelbase_m * curvature)
            target = -wheel_angle / self.settings.wheel_angle_per_steer_rad
        return self._apply_steering(target, step_s)

    def _reverse_arc_steering(self, state, projection, speed, step_s):
        """按解析曲率预瞄入弧和回正，反馈只补偿实际位置和航向偏差。"""
        arc = self.maneuver_arc
        start = arc.lead_m
        end = start + abs(arc.turn_rad) * arc.radius_m
        preview = min(self.settings.steering_preview_max_m, speed * self.settings.reverse_steering_lag_s)
        station = projection.station_m + preview
        probe_m = 0.18
        overlap = max(0.0, min(station + probe_m, end) - max(station, start))
        curvature = math.copysign(overlap / (probe_m * arc.radius_m), arc.turn_rad)
        feedforward = math.atan(self.settings.wheelbase_m * curvature) / self.settings.wheel_angle_per_steer_rad
        travel_yaw = state.yaw_rad + math.pi
        heading_error = math.remainder(projection.heading_rad - travel_yaw, math.tau)
        gain = self.settings.path_heading_gain * self.settings.reverse_heading_gain_scale
        feedback = _clamp(gain * heading_error - self.settings.path_lateral_gain * projection.lateral_m,
                          -0.27, 0.27)
        return self._apply_steering(feedforward + feedback, step_s)

    def _path_steering(self, state: VehicleState, path: PolylinePath,
                       station: float, step_s: float,
                       reverse: bool, lateral_m: float = 0.0,
                       speed_mps: float = 0.0) -> float:
        """路径曲率前馈 + 航向误差 + 横向偏差；倒车时方向盘符号取反。

        平台的方向盘执行滞后是入库精度的主要误差源：按当前位置的曲率打舵，
        车轮到位时车已经多走 0.5~0.9 m，入弧偏晚、出弧偏早，最后只能靠
        更大的舵角追位置，在弧末转过头。这里按车速预览前方一小段路径的
        切向（Smith 补偿），入弧前提前打舵、出弧前提前回正。

        横向偏差项是平台实跑中倒车弧段擦到北侧停放车后补上的；倒车时行进
        方向与路径切向相反，符号取反。
        """
        preview = _clamp(
            abs(speed_mps) * self.settings.steering_preview_s,
            0.0, self.settings.steering_preview_max_m,
        )
        aim_station = min(path.length_m, station + preview)
        _, _, tangent = path.point_at(aim_station)
        probe = min(path.length_m, aim_station + 0.8)
        _, _, tangent_ahead = path.point_at(probe)
        curvature = math.remainder(tangent_ahead - tangent, math.tau) \
            / max(probe - aim_station, 0.2)
        wheel_angle = math.atan(self.settings.wheelbase_m * curvature)
        travel_heading = state.yaw_rad + (math.pi if reverse else 0.0)
        heading_error = math.remainder(tangent - travel_heading, math.tau)
        sign = 1.0 if reverse else -1.0
        gain = self.settings.path_heading_gain
        if reverse:
            gain *= self.settings.reverse_heading_gain_scale
        target = sign * wheel_angle / self.settings.wheel_angle_per_steer_rad \
            + sign * gain * heading_error
        if reverse:
            target -= self.settings.path_lateral_gain * lateral_m
        else:
            target += self.settings.path_lateral_gain * lateral_m
        if self.stall_time >= 1.5:
            target *= 0.6       # 停滞时减小舵角，降低轮胎侧向刮擦
        return self._apply_steering(target, step_s)

    def _govern_accel(self, throttle: float, brake: float,
                      speed: float) -> tuple[float, float]:
        limit = self.settings.launch_accel_governor_mps2
        if speed < 2.0 and self.accel_filtered > limit:
            throttle = 0.0
        return throttle, brake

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
        blink = stage in ("prep", "maneuver", "align", "dock") or (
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
            done=self.done, timeout=self.timeout,
            slot_id=self.slot.slot.id,
            left_blinker=blink and self.blinker_left,
            right_blinker=blink and not self.blinker_left,
        )
