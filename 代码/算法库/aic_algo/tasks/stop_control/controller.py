"""车辆停止（附件一 2.2）的横向保持与纵向停车控制，只使用 Python 标准库。

控制目标：沿起点到停止线的直线行驶，让车辆中心停在停止线处，速度与加速度
归零并保持规定时间。纵向采用「速度包络 + 加速度闭环」，起步阶段用探测式油门
适应未知的踏板增益，不对平台动力学做硬编码假设；横向用纯跟踪式航向修正。
"""

import math
from dataclasses import dataclass

from ...core.longitudinal import CalibratedLaunchPedalTracker, ParkHold


@dataclass(frozen=True)
class StopSettings:
    """可调参数集中在此，入口通过构造该对象修改。"""

    cruise_speed_kmh: float = 20.0   # 停车任务的默认巡航目标
    accel_mps2: float = 1.2          # 规划加速度，远低于 5 m/s² 的加分明细
    decel_mps2: float = 1.0          # 规划减速度
    stop_margin_m: float = 0.02      # 距停止线该距离内目标速度归零
    hold_time_s: float = 5.0         # 停稳后需要保持的时间
    hold_enter_speed_mps: float = 0.20   # 进入保持阶段的车速上限
    hold_quiet_speed_mps: float = 0.05   # 计入保持时间所需的低速阈值
    hold_quiet_accel_mps2: float = 0.30  # 计入保持时间所需的加速度阈值

    def __post_init__(self) -> None:
        if not (math.isfinite(self.cruise_speed_kmh) and self.cruise_speed_kmh > 0.0):
            raise ValueError("巡航速度应为正的有限数值。")
        if not 0.0 < self.accel_mps2 <= 5.0:
            raise ValueError("规划加速度应大于 0 且不超过 5 m/s²。")
        if not 0.0 < self.decel_mps2 <= 5.0:
            raise ValueError("规划减速度应大于 0 且不超过 5 m/s²。")
        if not 0.0 < self.stop_margin_m <= 0.15:
            raise ValueError("停车目标余量应大于 0 且不超过 0.15 m。")
        if self.hold_time_s < 5.0:
            raise ValueError("保持时间不得少于评分要求的 5 s。")

    @property
    def cruise_speed_mps(self) -> float:
        return self.cruise_speed_kmh / 3.6


@dataclass(frozen=True)
class VehicleState:
    """平台帧转换后的车辆状态，角度用弧度、速度用米每秒。"""

    x: float
    y: float
    yaw_rad: float
    speed_mps: float


@dataclass(frozen=True)
class Control:
    throttle: float                 # 0~1
    brake: float                    # 0~1
    steering: float                 # MetaCar 约定：负数向左、正数向右
    remaining_m: float              # 车中心距停止线的纵向剩余距离
    cross_track_m: float            # 相对参考线的横向偏差，左正右负
    target_speed_mps: float
    speed_error_mps: float
    stop_error_m: float | None      # 停稳后的位置误差，未停稳为 None
    hold_elapsed_s: float
    phase: str
    parking_gear: bool = False      # 已请求驻车挡，回显由下一帧提供

    @property
    def gear(self) -> str:
        return "P" if self.parking_gear else "D"


class StopPedalTracker(CalibratedLaunchPedalTracker):
    """按停车任务标定的静止油门和低速补油上限。"""

    _FF_GAIN = 0.0
    _ACCEL_COMMAND_MAX = 1.5
    START_THROTTLE = 0.0032
    MAX_START_THROTTLE = 0.0044
    LOW_SPEED_THROTTLE_FLOOR = 0.0028
    LOW_SPEED_THROTTLE_MAX = 0.0038


class StopParkHold(ParkHold):
    SETTLE_BRAKE = 0.02


class StopController:
    """直线停车控制器。

    纵向链路：
    1. 按剩余距离给出速度包络 v_des = min(v_cruise, sqrt(2*a*(rem-margin)))。
    2. 由 v_des 的导数给出前馈加速度，再叠加速度误差反馈得到 a_des。
    3. 起步用极小油门逐级探测，实测加速度不足才放大，避免未知增益下过冲。
    4. 正常行驶用在线估计的踏板增益把 a_des 换算成油门/刹车，并用实测加速度
       闭环，因此同一份代码可适配增益差异很大的仿真端。
    5. 到点后轻制动停稳，挂 P 后等平台回显并累计低速、低加速度的保持时间。
    """

    _PARK_TOL_M = 0.15
    _RAMP_ACCEL_SHORT_MPS2 = 1.5    # 短距离起步保留足够的减速区

    def __init__(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        settings: StopSettings,
    ) -> None:
        dx, dy = end[0] - start[0], end[1] - start[1]
        self.length = math.hypot(dx, dy)
        if not math.isfinite(self.length) or self.length < 1.0:
            raise ValueError("起点和停止线距离无效，请检查场景坐标。")
        self.start = start
        self.direction_x = dx / self.length
        self.direction_y = dy / self.length
        self.heading = math.atan2(dy, dx)
        self.settings = settings

        self.phase = "接近"
        self.park_hold = StopParkHold(settings.hold_enter_speed_mps, settings.hold_quiet_speed_mps,
                                      settings.hold_quiet_accel_mps2)
        self.stop_error: float | None = None
        self.tracker = StopPedalTracker()

    @property
    def hold_elapsed(self) -> float:
        return self.park_hold.hold_elapsed

    # ------------------------------------------------------------------ 主循环
    def update(self, state: VehicleState, elapsed_s: float, step_s: float,
               gear_echo: str | None = None, *, brake_echo: float | None = None) -> Control:
        if not all(math.isfinite(v) for v in (
            state.x, state.y, state.yaw_rad, state.speed_mps, elapsed_s, step_s
        )):
            raise ValueError("收到无效的车辆位置、航向、速度或仿真时间。")
        if step_s <= 0.0 or step_s > 1.0:
            raise ValueError("仿真步长应在 (0, 1] s 内。")

        dx = state.x - self.start[0]
        dy = state.y - self.start[1]
        along = self.direction_x * dx + self.direction_y * dy
        cross = self.direction_x * dy - self.direction_y * dx
        remaining = self.length - along
        speed = abs(state.speed_mps)

        steering = self._lateral_control(state, cross, speed)

        # 进入停车容差后不再追赶非零的包络目标车速，防止低速时重新起步。
        in_stop_zone = remaining <= self._PARK_TOL_M
        if self.phase != "保持" \
                and in_stop_zone \
                and speed <= self.settings.hold_enter_speed_mps:
            self.phase = "保持"

        if self.phase == "保持":
            self.tracker.observe(speed, step_s)
            return self._stop_and_hold(state, speed, remaining, cross, elapsed_s, step_s, gear_echo)

        external_target = self._target_speed(remaining, speed)
        start = self.tracker.start_from_rest(
            progress_m=along, speed=speed, target_speed=0.0 if in_stop_zone else external_target,
            elapsed_s=elapsed_s, gear_echo=gear_echo, brake_echo=brake_echo,
        )
        if start is not None:
            throttle, phase = start
            return self._make_control(throttle, 0.0, steering, remaining, cross,
                                      external_target, speed, phase)
        decelerating = external_target < self.settings.cruise_speed_mps - 1e-6
        feed_forward = -self.settings.decel_mps2 if decelerating and speed > 0.05 else 0.0
        throttle, brake = self.tracker.update(
            external_target, speed, step_s, planned_accel_mps2=feed_forward,
            brake_only=in_stop_zone or gear_echo not in (None, "D") or (brake_echo or 0.0) > 0.02,
            launch_ramp_mps2=self._RAMP_ACCEL_SHORT_MPS2 if remaining <= 30.0 else None,
        )
        self.phase = "减速" if decelerating else "接近"
        return self._make_control(throttle, brake, steering, remaining, cross,
                                  self.tracker.last_target, speed, self.phase)

    # -------------------------------------------------------------- 纵向子功能
    def _stop_and_hold(
        self, state: VehicleState, speed: float, remaining: float, cross: float,
        elapsed_s: float, step_s: float, gear_echo: str | None,
    ) -> Control:
        self.stop_error = abs(remaining)
        brake, phase = self.park_hold.update(
            position=(state.x, state.y), speed=speed, accel=self.tracker.accel_filtered,
            elapsed_s=elapsed_s, step_s=step_s, gear_echo=gear_echo,
            in_target=self.stop_error <= self._PARK_TOL_M, previous_brake=-self.tracker.pedal,
        )
        self.tracker.pedal = -brake
        return self._make_control(0.0, brake, 0.0, remaining, cross, 0.0, speed,
                                  phase, parking_gear=self.park_hold.parking)

    def _target_speed(self, remaining_m: float, speed_mps: float) -> float:
        response_distance = 0.35 * max(0.0, speed_mps - 2.0)
        usable = remaining_m - self.settings.stop_margin_m - response_distance
        if usable <= 0.0:
            return 0.0
        return min(self.settings.cruise_speed_mps,
                   math.sqrt(2.0 * self.settings.decel_mps2 * usable))

    # -------------------------------------------------------------- 横向子功能
    def _lateral_control(self, state: VehicleState, cross_m: float, speed: float) -> float:
        lookahead = max(4.5, 0.65 * speed)
        target_heading = self.heading + math.atan2(-cross_m, lookahead)
        heading_error = math.remainder(target_heading - state.yaw_rad, math.tau)
        return max(-0.42, min(0.42, -1.3 * heading_error))

    # ------------------------------------------------------------------ 输出
    def _make_control(
        self, throttle: float, brake: float, steering: float,
        remaining: float, cross: float, target_speed: float,
        speed: float, phase: str, parking_gear: bool = False,
    ) -> Control:
        return Control(
            throttle=throttle,
            brake=brake,
            steering=steering,
            remaining_m=remaining,
            cross_track_m=cross,
            target_speed_mps=target_speed,
            speed_error_mps=target_speed - speed,
            stop_error_m=self.stop_error,
            hold_elapsed_s=self.hold_elapsed,
            phase=phase,
            parking_gear=parking_gear,
        )
