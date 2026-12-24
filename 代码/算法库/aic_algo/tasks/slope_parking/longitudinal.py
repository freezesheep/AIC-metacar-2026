"""坡道纵向控制。坐标用米，速度用 m/s，时间取仿真时钟。"""

import math
from collections import deque
from dataclasses import dataclass, replace
from enum import Enum

from ...core.longitudinal import longitudinal_acceleration


class Gear(Enum):
    D = "D"
    R = "R"
    P = "P"
    N = "N"


def clamp(value, low, high):
    return min(high, max(low, value))


def speed_envelope(remaining_m, limit_mps):
    """给近端预留踏板响应距离，低速蠕行直到调用方锁定停车。"""
    decel, delay = 0.85, 0.30
    speed = math.sqrt((decel * delay) ** 2 + 2 * decel * max(0.0, remaining_m))
    return min(limit_mps, max(0.16, speed - decel * delay))


@dataclass(frozen=True)
class Sample:
    t: float
    x: float
    y: float
    z: float
    yaw: float
    # 平台原始纵速，车头方向为正。防溜仍以连续定位确认。
    signed_speed: float
    speed: float
    gear: Gear
    throttle_echo: float | None = None
    brake_echo: float | None = None


@dataclass(frozen=True)
class Pedals:
    gear: Gear
    throttle: float = 0.0
    brake: float = 0.0
    phase: str = ""
    held_s: float = 0.0


@dataclass(frozen=True, kw_only=True)
class HillStartSettings:
    """D 挡上坡起步。踏板为 0~1 的开度，变化率按仿真秒计。"""

    direct_after_shift: bool = True
    launch_throttle: float | None = None
    launch_accel_mps2: float = 1.5
    launch_rise_per_s: float = 0.010
    recovery_throttle: float = 0.023
    recovery_hold: float = 0.018
    direct_accel_mps2: float = 0.75
    traction_delay_s: float = 0.14
    retry_throttle_step: float = 0.0015
    restart_quiet_s: float = 0.20
    gear_settle_s: float = 0.24
    preload_per_s: float = 0.080
    initial_throttle_max: float = 0.018
    reserve_brake: float = 0.018
    release_per_s: float = 0.14
    trim_per_s: float = 0.027
    free_trim_per_s: float = 0.034
    hold_ratio: float = 0.68
    stall_window_s: float = 0.75
    stall_step: float = 0.0010
    ramp_speed_mps: float = 1.50
    ramp_per_s: float = 0.0012
    feedback_speed_mps: float = 2.50
    stable_s: float = 0.20
    surge_accel_mps2: float = 3.0
    surge_throttle_max: float = 0.014

    def __post_init__(self):
        if type(self.direct_after_shift) is not bool:
            raise ValueError("direct_after_shift 应为 True 或 False")
        for name, value in vars(self).items():
            if name == "direct_after_shift" or (name == "launch_throttle" and value is None):
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"坡道起步 {name} 必须是正的有限数值")
        if not 0.009 <= self.initial_throttle_max <= 0.05 or self.reserve_brake >= 0.08:
            raise ValueError("坡起初始油门上限应在 0.009~0.05，保留制动应小于 0.08")
        if self.hold_ratio > 1.0 or not self.ramp_speed_mps < self.feedback_speed_mps:
            raise ValueError("坡起维持比例不能大于 1，提速速度应低于反馈接管速度")
        if self.retry_throttle_step > 0.003 or not 0.10 <= self.restart_quiet_s <= 1.0:
            raise ValueError("坡起重试增量不能超过 0.003，确认时间应在 0.10~1.0 秒")
        if self.traction_delay_s > 0.30:
            raise ValueError("坡起动力建立时间不能超过 0.30 秒")
        if self.launch_throttle is not None and self.launch_throttle > self.initial_throttle_max:
            raise ValueError("坡起首脚油门不能超过 initial_throttle_max")
        if self.launch_accel_mps2 > 3.0 or self.launch_rise_per_s > 0.03:
            raise ValueError("坡起目标加速度应不超过 3.0 m/s²，每秒补油量应不超过 0.03")
        if not self.recovery_hold <= self.recovery_throttle <= 0.05:
            raise ValueError("坡起恢复维持值不能大于重启开度，重启开度不能超过 0.05")
        if not 1.5 <= self.surge_accel_mps2 <= 3.5 or not 0.010 <= self.surge_throttle_max <= 0.018:
            raise ValueError("坡起补偿后的加速度预保护应在 1.5~3.5，补油上限应在 0.010~0.018")


@dataclass
class _HillRefill:
    """一次防溜补偿后的牵引记录，交给速度环时保留，下一次防溜重新建立。"""

    retreat_on_release: bool = False
    needs_reserve: bool = False
    previous_echo: float = 0.
    peak_gain: float = 0.
    last_gain: float = 0.
    pulses: int = 0
    trim_until: float = -math.inf
    unsteady_at: float | None = None

    def observe(self, now, rate, previous_rate, echo, drag):
        # 实测减速转为提速后，最快两帧就到峰值。减速已经减弱时先收油，
        # 留出一帧踏板回显和两帧动力响应，不等加速度越过上限。
        if previous_rate < 0. and rate > previous_rate + .20 and rate >= -1.70:
            self.trim_until = now + .11
        if self.unsteady_at is None or rate < 0. or rate >= 2.1:
            self.unsteady_at = now
        if rate >= 1.5 and echo >= .005:
            # 轮端可能仍在执行前一帧，用较大的回显避免收油时高估增益。
            gain = (rate + drag) / max(self.previous_echo, echo)
            self.peak_gain = max(self.peak_gain, gain)
        if previous_rate > .5 >= rate and self.peak_gain > 0.:
            self.pulses += 1
            self.last_gain, self.peak_gain = self.peak_gain, 0.
        self.previous_echo = echo
        return now - self.unsteady_at


class GradeEstimator:
    """地图给出初始高程梯度，GNSS 按实际移动方向更新可观测分量。"""

    def __init__(self, gradient: tuple[float, float]):
        if not all(map(math.isfinite, gradient)) or math.hypot(*gradient) > math.tan(math.radians(30)):
            raise ValueError("地图坡度无效")
        self.gx, self.gy = gradient
        self.anchor = None

    def update(self, state: Sample, direction: int) -> float:
        if self.anchor is None:
            self.anchor = (state.x, state.y, state.z)
        x, y, z = self.anchor
        dx, dy = state.x - x, state.y - y
        distance = math.hypot(dx, dy)
        if distance >= 0.75:
            slope = (state.z - z) / distance
            if abs(slope) <= math.tan(math.radians(30)):
                ux, uy = dx / distance, dy / distance
                error = slope - (self.gx * ux + self.gy * uy)
                self.gx += 0.30 * error * ux
                self.gy += 0.30 * error * uy
            self.anchor = (state.x, state.y, state.z)
        grade = self.gx * math.cos(state.yaw) + self.gy * math.sin(state.yaw)
        return math.atan(direction * grade)


class SlopeDrive:
    """前进、倒车和驻车共用一套踏板控制及挡位联锁。"""

    SHIFT_SPEED_MPS = 0.08
    SHIFT_QUIET_S = 0.25
    PARK_SHIFT_SPEED_MPS = 0.035
    PARK_SPEED_ECHO_MPS = 0.06
    PARK_QUIET_S = 0.12
    PARK_BRAKE_LIMIT = 0.075
    GEAR_SETTLE_S = 0.16
    #: 换挡前车速回显必须低于该值并保持一段时间，避免带速换挡造成
    #: 平台判定「加速度低于允许下限」。坡上低速回显会在 0.1~1.0 km/h
    #: 抖动，不能要求严格为 0；接近静止即可，并保留低速兜底。
    SHIFT_ZERO_SPEED_MPS = 0.12
    SHIFT_ZERO_HOLD_S = 0.10
    SHIFT_FALLBACK_SPEED_MPS = 0.20
    SHIFT_FALLBACK_S = 1.0
    #: 换挡前先把制动降到 0，再发挡位：不能在发挡位的当帧把制动阶跃清零
    #: （平台会把该突变判成加速度过高），变化率保持在 1.5/s 以内。
    SHIFT_PRERELEASE_PER_S = 1.0
    #: 换挡门允许的定位位移速度。坡顶停车后不等完全静默：坡上小幅回溜
    #: 会反复重置静默计时，导致长时间踩住制动，平台判成加速度过低。
    SHIFT_ROLL_SPEED_MPS = 0.20
    #: 普通低速起步保留原来的禁刹策略；已确认 R 挡的下坡倒车除外。
    #: 下坡若在此阈值强制松刹，会在约 2.88 km/h 反复滑行/制动，
    #: 实际车速无法降到 1.2 km/h 的目标。
    LOW_SPEED_NO_BRAKE_MPS = 0.80
    DOWNHILL_GRAVITY_MPS2 = 0.35
    HOLD_TIME_S = 5.0
    ROLLBACK_LIMIT_M = 0.05
    MAX_FRAME_S = 0.5
    # 仅用于 D 挡上坡起步。静止时保留制动，实测前移后才释放最后一段。
    HILL_HOLD_BRAKE = 0.080
    HILL_THROTTLE_RISE_PER_S = 0.011
    HILL_THROTTLE_FALL_PER_S = 0.014
    HILL_PROBE_PER_S = 0.006
    HILL_DRIFT_RISE_PER_S = 0.020
    DIRECT_DRIFT_RISE_PER_S = 0.055
    ROLLBACK_TRIM_PER_S = 0.12
    ROLLBACK_TORQUE_S = 0.30
    HILL_DRIFT_BRAKE = 0.042
    HILL_DRIFT_TRIM = 0.0035
    HILL_RETRY_TRIM = 0.0030
    HILL_RETRY_RISE_PER_S = 0.022
    HILL_SLOW_ROLL_MPS = 0.060
    RECOVERY_CREEP_MPS = 0.040
    HILL_DRIFT_THROTTLE_MAX = 0.034
    HILL_THROTTLE_MAX = 0.050
    HILL_EASE_ACCEL_MPS2 = 1.5
    HILL_ACCEL_GUARD_MPS2 = 3.5
    HILL_ACCEL_PREVIEW_S = 0.06
    HILL_PEAK_MARGIN_MPS2 = 4.6
    # 只用于已确认实退的短时牵引补偿。正常 D 挡起步不加制动。
    SHIFT_SUPPORT_MAX = 0.055
    SHIFT_ECHO_FAST_S = 0.08
    SHIFT_BOOST_RATE = 0.16
    # 直接换挡阶段的强动力压力测试上界。车辆仍在后退时，滚阻与牵引同向。
    SHIFT_GAIN_MAX = 380.0

    def __init__(self, gradient: tuple[float, float], throttle_gain=160.0, brake_gain=40.0,
                 *, hill_start: HillStartSettings | None = None, resume_uphill=False):
        if not all(math.isfinite(gain) and gain > 0 for gain in (throttle_gain, brake_gain)):
            raise ValueError("踏板增益必须为正数")
        self.grade = GradeEstimator(gradient)
        self.hill_start = hill_start if hill_start is not None else HillStartSettings()
        # 仅在还需向前行驶的坡段允许 D 挡防溜后恢复。泊车任务保留原挡位联锁。
        self.resume_uphill = resume_uphill
        self.hill_recovering = False
        self.traction_retry = False
        self.recovering_rollback = False
        self.rollback_retries = 0
        self.throttle_gain = self.initial_throttle_gain = throttle_gain
        self.brake_gain = self.initial_brake_gain = brake_gain
        self.last = None
        self.command = None
        self.grade_rad = 0.0
        self.filtered_speed = self.filtered_accel = 0.0
        self.raw_accel = 0.0
        self.direction = 1
        self.motion_anchor = None
        self.body_direction = 0
        self.body_speed = 0.0
        self.motion_speed = 0.0
        self.frame_speed = 0.0
        self.motion_decel = 0.0
        self.position_speed = self.position_accel = 0.0
        self.park_quiet_s = 0.0
        self.quiet_s = self.in_gear_s = self.shift_wait_s = 0.0
        self.requested_gear = None
        self.zero_speed_s = 0.0
        self.shift_request_s = 0.0
        self.shift_active = False
        self.shift_confirm_s = 0.0
        self.shift_prerelease = False
        self.low_speed_no_brake = False
        self.started = False
        self.motion_established = False
        self.launch_bias = self.launch_probe = self.launch_elapsed = 0.0
        self.launch_origin = None
        self.uphill_launch_pedal = 0.0
        self.uphill_retries = 0
        self.uphill_stall_s = 0.0
        self.stopping = True
        self.park_latched = False
        self.park_time = self.park_position = None
        self.pedal = self.mode = 0.0
        self.mode_s = self.applied_s = 0.0
        self.applied_sign = 0
        self.integral = self.target = 0.0
        self.stop_elapsed = 0.0
        self.stop_brake_trim = 0.0
        self.hold_trim = 0.0
        self.hill_active = False
        self.hill_engaging = self.hill_preload = self.hill_direct = False
        self.direct_loaded = False
        self.direct_echo_t = None
        self.shift_assist = False
        self.shift_releasing = False
        self.shift_entry_v = 0.
        self.shift_boost_s = None
        self.surge_start = None
        self._refill = _HillRefill()
        self.launch_aborting = False
        self.release_surge = False
        self.hill_response = deque()
        self.engage_s = self.engage_quiet_s = 0.0
        self.hill_s = self.hill_throttle = self.hill_brake = 0.0
        self.has_throttle_echo = False
        self.hill_roll_origin = None
        self.hill_roll_request = 0.0
        self.hill_ramping = False
        self.hill_blending = False
        self.hill_stable_s = self.hill_roll_peak = 0.0
        self.hill_last_surge = self.hill_last_fast = -math.inf
        self.hill_accel_guard = False
        self.hill_peak_gain = 0.0
        self.hill_catch_armed = False
        self.hill_catch_until = -math.inf
        self.hill_catch_brake = 0.0
        self.speed_rate = 0.0
        self.full_hold = False
        self.rollback_m = self.max_rollback_m = self.episode_rollback_m = 0.0
        self.frame_advance = 0.0
        self.rollback_rest = None
        self.rollback_s = 0.0
        self.fault = None

    @property
    def adaptive_launch(self):
        return (self.resume_uphill and self.hill_start.direct_after_shift
                and self.hill_start.launch_throttle is not None)

    def update(self, state: Sample, target_speed: float, gear: Gear, assist_uphill=False,
               full_hold=False, *, assist_downhill=False, preview_gradient=None) -> Pedals:
        if (not all(map(math.isfinite, (state.t, state.x, state.y, state.z, state.yaw,
                                       state.signed_speed, state.speed, target_speed)))
                or state.t < 0 or min(state.speed, target_speed) < 0
                or not isinstance(state.gear, Gear) or gear not in (Gear.D, Gear.R, Gear.N, Gear.P)):
            raise ValueError("速度、位姿、时间或挡位无效")
        previous = self.last
        dt = 0.0 if previous is None else state.t - previous.t
        if previous is not None and not 0 <= dt <= self.MAX_FRAME_S:
            raise ValueError("仿真时钟倒退或帧间隔过长")
        if previous is not None and dt == 0:
            return self.command
        self.last = state
        if state.throttle_echo is not None:
            self.has_throttle_echo = True
        self.full_hold = full_hold
        if self.requested_gear is None:
            self.requested_gear = state.gear
            self.direction = -1 if state.gear is Gear.R else 1
            self.pedal = -0.10
        forward_speed = self._observe_motion(state)
        # 纵速穿零时也直接作差。控制反馈以当前行驶方向为正，日志始终以车头为正。
        previous_rate = self.speed_rate
        self.previous_rate = previous_rate
        self.speed_rate = longitudinal_acceleration(
            state.signed_speed, previous.signed_speed if previous is not None else None, dt
        ) or 0.0
        self.raw_accel = self.direction * self.speed_rate
        # 换挡静默用定位位移速度判断；低速速度回显在坡上会抖到 0.2 m/s，不能作为停稳依据。
        self.quiet_s = self.quiet_s + dt if self.motion_speed < self.SHIFT_SPEED_MPS else 0.0
        self.park_quiet_s = self.park_quiet_s + dt if self.motion_speed < self.PARK_SHIFT_SPEED_MPS else 0.0
        if previous is None:
            self.filtered_speed = forward_speed
        else:
            self.filtered_accel += -math.expm1(-dt / 0.22) * (self.raw_accel - self.filtered_accel)
            self.filtered_speed += -math.expm1(-dt / 0.13) * (forward_speed - self.filtered_speed)
        self.grade_rad = self.grade.update(state, self.direction)
        gravity = 9.81 * math.sin(self.grade_rad)
        holding_effort = abs(gravity) + 1.45
        uphill_assist = assist_uphill and gravity > (0.35 if self.resume_uphill else 0.70)
        if previous is not None and not self.park_latched and state.gear in (Gear.D, Gear.R):
            ds = self.direction * ((state.x - previous.x) * math.cos(state.yaw)
                                  + (state.y - previous.y) * math.sin(state.yaw))
            self.frame_advance = ds
            self.rollback_m = max(0.0, self.rollback_m - ds)
            self.episode_rollback_m = max(0.0, self.episode_rollback_m - ds)
            self.max_rollback_m = max(self.max_rollback_m, self.rollback_m)

        if self.park_latched or self.fault:
            return self._hold(state, dt, urgent=uphill_assist)

        if self.shift_active:
            if gear is not self.requested_gear:
                self.shift_active = False
                self.stopping = True
            else:
                return self._shift_transition(state, dt)

        if gear is Gear.P:
            return self._prepare_park(state, gravity, holding_effort, forward_speed, dt)

        moving_requested = target_speed > (0.05 if self.adaptive_launch and uphill_assist else 0.0)
        # 坡后换挡可以直接给油。停车、独立 D 挡带刹起步和防溜仍允许在低速制动。
        hill_launch = (uphill_assist and gear is Gear.D
                       and self.requested_gear is Gear.D
                       and (self.stopping or not self.started
                            or not self.motion_established or self.hill_active))
        drive_confirmed = gear is state.gear is self.requested_gear is Gear.D
        if (not drive_confirmed or not uphill_assist or not moving_requested
                or (preview_gradient is not None and preview_gradient <= .07)):
            self.surge_start = None
        self.hill_accel_guard = False
        self.hill_frame_gain = 0.0
        if (self.resume_uphill and uphill_assist and drive_confirmed and moving_requested
                and (self.hill_active or self.hill_roll_origin is not None)):
            self._observe_hill_accel(state, previous, previous_rate, dt)
        if self.adaptive_launch and self.hill_direct:
            if drive_confirmed and uphill_assist and moving_requested:
                launch = self._launch_after_shift(state, gravity, target_speed, preview_gradient, dt)
                if launch is not None:
                    return self._guard_after_boost(launch, target_speed)
            self.hill_active = self.hill_direct = False
        if self.resume_uphill and drive_confirmed:
            if not self.hill_recovering and self.rollback_m == 0.0 and self.position_speed > 0.10:
                self.rollback_retries = 0
            # 在坡顶停车过程中估计坡度可能跨过阈值，仍须完整走完临停恢复。
            if self.hill_recovering or (uphill_assist and not moving_requested) or self._rollback_limit_reached():
                hold = self._recover_uphill(state, gravity, forward_speed, target_speed, dt)
                if hold is not None:
                    return hold
        if uphill_assist and drive_confirmed:
            if not self.resume_uphill and self._rollback_limit_reached():
                self.fault = "检测到反向溜车，锁定制动"
                return self._hold(state, dt, urgent=True)
            self._observe_rollback_rest(state, dt)
            if self.adaptive_launch and previous is None and not self.started and state.speed <= 0.10:
                # 平台切元素时也可能首帧已经是 D 挡，不能落回带刹起步。
                self.hill_engaging = True
            if self.hill_engaging:
                hold = self._engage_uphill(state, gravity, target_speed, dt)
                if hold is not None:
                    return hold
        elif state.gear is Gear.D:
            # 驻车点在平路或下坡时，不把这次换挡等待带到后续上坡路段。
            self.hill_engaging = self.hill_preload = False
        if previous is None and hill_launch and moving_requested and state.speed <= 0.10:
            self.pedal = -clamp(holding_effort / self.brake_gain, self.HILL_HOLD_BRAKE, 0.10)
            # 首帧已确认 D 挡、近乎静止且无残余油门，直接带刹给抗坡油门。
            # 未知踏板、挡位变更和行驶中停车仍走下方的停稳及换挡确认。
            if (state.gear is Gear.D and state.throttle_echo is not None
                    and 0.0 <= state.throttle_echo <= 0.001):
                self.stopping = False
                self.started = True
                self.launch_origin = state.x, state.y
        # 下坡倒车必须用连续制动抵消重力，不能按速度阈值强制松刹。
        downhill_reverse = (moving_requested and gear is Gear.R
                            and state.gear is Gear.R and self.requested_gear is Gear.R
                            and gravity < -self.DOWNHILL_GRAVITY_MPS2)
        # 连续场景坡后 D 挡放行也需在起步确认期间抵住重力，否则车辆先下滑，
        # 停稳窗口无法建立，控制器会反复尝试停车。
        downhill_drive = (assist_downhill and gear is Gear.D and state.gear is Gear.D
                          and gravity < -self.DOWNHILL_GRAVITY_MPS2)
        self.low_speed_no_brake = (
            state.speed <= self.LOW_SPEED_NO_BRAKE_MPS
            and not self.fault
            and moving_requested and gear in (Gear.D, Gear.R)
            and self.requested_gear is gear and not downhill_reverse and not downhill_drive and not hill_launch
        )
        if not moving_requested or self.requested_gear is not gear:
            if self.hill_direct:
                # 前车切入等明确停车请求应当帧开始制动，不能先发一帧双零踏板。
                self.pedal = min(self.pedal, 0.0)
            self.hill_preload = self.hill_direct = False
            self.hill_blending = False
            self.hill_roll_origin = None
            self.stopping = True
            self.hill_active = False
        if self.stopping:
            if self.requested_gear is not gear:
                # 定位位移可能已经“安静”，但平台速度回显仍有 0.1~1 km/h
                # 的抖动。这里以速度回显为准：接近静止并保持 0.10 s 即可
                # 换挡；若长时间等不到严格静止，1 s 后在 ≤0.20 m/s 时兜底
                # 换挡，避免车辆在换挡点一直停着不动。
                self.shift_request_s += dt
                self.zero_speed_s = (
                    self.zero_speed_s + dt
                    if state.speed <= self.SHIFT_ZERO_SPEED_MPS else 0.0
                )
                near_zero = (self.shift_request_s >= self.SHIFT_FALLBACK_S
                             and state.speed <= self.SHIFT_FALLBACK_SPEED_MPS)
                # D→R 不再要求 0.25 s 完全静默（坡上回溜会反复清零）；
                # 只要回显接近静止且定位位移速度不超过允许的小幅滚动，
                # 即开始换挡前松刹并发挡位，缩短坡顶踩制动的时间。
                roll_speed = max(self.motion_speed, self.frame_speed)
                if not self.shift_prerelease:
                    if ((self.zero_speed_s < self.SHIFT_ZERO_HOLD_S and not near_zero)
                            or roll_speed > self.SHIFT_ROLL_SPEED_MPS):
                        return self._stop(gravity, holding_effort, forward_speed, dt)
                    self.shift_prerelease = True
                # 速度门已满足：先在原挡位把制动按 1.0/s 降到 0，下一帧
                # 再发挡位指令。这样挡位帧没有制动阶跃，也不会在换挡回显
                # 期间保持服务制动。
                if self.pedal < -0.005:
                    brake = max(0.0, -self.pedal - self.SHIFT_PRERELEASE_PER_S * dt)
                    return self._output(-brake, dt, "换挡前松刹",
                                        brake_slew=self.SHIFT_PRERELEASE_PER_S)
                self.shift_prerelease = False
                self._request_gear(gear, state)
                if gear in (Gear.D, Gear.R) and self.grade_rad <= 0.03:
                    self.shift_active = True
                    self.shift_confirm_s = 0.0
                    return self._shift_transition(state, dt)
                if (moving_requested and gear in (Gear.D, Gear.R)
                        and state.speed <= self.LOW_SPEED_NO_BRAKE_MPS):
                    self.low_speed_no_brake = True
                gravity = 9.81 * math.sin(self.grade_rad)
                uphill_assist = assist_uphill and gravity > 0.70
            if not moving_requested and gear is Gear.R:
                return self._stop(gravity, holding_effort, forward_speed, dt, final_parking=True)
            if self.quiet_s < self.SHIFT_QUIET_S:
                if uphill_assist and self.uphill_retries:
                    return self._hold_brake(holding_effort, dt, "坡道起步重新保持", 0.060,
                                            immediate=state.speed <= 0.25)
                return self._stop(gravity, holding_effort, forward_speed, dt)
            if not moving_requested:
                return self._hold_brake(holding_effort, dt, "换挡点保持")
            self.stopping = False
            self.started = False
            self.motion_established = False
            self.motion_speed = 0.0
            self.launch_bias = self.launch_probe = self.launch_elapsed = 0.0
            self.uphill_launch_pedal = 0.0
            self.uphill_stall_s = 0.0
            self.mode = self.mode_s = 0.0
            self.stop_elapsed = self.stop_brake_trim = 0.0
            self.hold_trim = 0.0
            self.hill_active = False
            self.hill_s = self.hill_throttle = self.hill_brake = 0.0

        if not self.started:
            self.in_gear_s = self.in_gear_s + dt if state.gear is gear else 0.0
            self.shift_wait_s += dt
            if self.shift_wait_s > 2.0 and state.gear is not gear:
                self.fault = "挡位确认超时"
                return self._hold(state, dt)
            if self.in_gear_s < self.GEAR_SETTLE_S or (uphill_assist and self.quiet_s < self.SHIFT_QUIET_S):
                return self._hold_brake(holding_effort, dt, "制动确认挡位",
                                        self.HILL_HOLD_BRAKE if uphill_assist else 0.06)
            self.started = True
            self.launch_origin = state.x, state.y

        # 小幅慢速溜车按位移触发，速度持续反向时仍须有实际位移印证。
        self.rollback_s = self.rollback_s + dt if self.filtered_speed < -0.10 else 0.0
        if self._rollback_limit_reached():
            if self.resume_uphill and drive_confirmed:
                return self._recover_uphill(state, gravity, forward_speed, target_speed, dt)
            self.fault = "检测到反向溜车，锁定制动"
        elif state.gear is not gear:
            self.fault = "行驶中挡位异常，锁定制动"
        if self.fault:
            return self._hold(state, dt, urgent=uphill_assist)
        # 换挡后瞬时纵速会穿零。用定位窗口确认退速，不能把一个尖峰外推 0.30 秒。
        fast_retreat = (
            self.hill_direct and self.direct_echo_t is not None and previous is not None
            and (not self.resume_uphill or self.episode_rollback_m >= 0.012
                 or state.t - self.direct_echo_t >= self.hill_start.traction_delay_s)
            and self.episode_rollback_m >= 0.004 and self.position_speed < -self.PARK_SHIFT_SPEED_MPS
            and previous.signed_speed < -0.03 and state.signed_speed < -0.075
            and self.episode_rollback_m - 0.30 * state.signed_speed >= 0.6 * self.ROLLBACK_LIMIT_M
        )
        # 退速已经在下降时，不要在动力刚传到轮端的同一刻叠加制动。
        # 持续倒退及上方的距离保护不依赖油门回显。
        catching = (self.resume_uphill and self.hill_direct and self.episode_rollback_m < 0.025
                    and state.signed_speed < 0.05 and self.speed_rate > 0.30)
        if self.resume_uphill and self.hill_direct:
            # 松刹抢先、尚无油门回显，且实测位移和加速度都符合无动力后滑。
            # 只有这种情况提前建压，不能把仍有制动回显的换挡抖动当作自由下滑。
            if (self.hill_s < 0.10 and self.direct_echo_t is None
                    and state.throttle_echo is not None and 0.0 <= state.throttle_echo <= 0.001
                    and (state.brake_echo is None or state.brake_echo <= 0.001)
                    and state.signed_speed < -0.04 and self.frame_advance <= -0.001
                    and abs(self.speed_rate + gravity) < 0.45):
                fast_retreat = True
            # 已有油门回显的短暂传动延迟内，保留在途动力，最多允许半个保护距离。
            if (self.direct_echo_t is not None and self.episode_rollback_m < 0.5 * self.ROLLBACK_LIMIT_M
                    and (self.hill_s + dt < self.hill_start.traction_delay_s
                         or state.t - self.direct_echo_t < 0.05)):
                catching = True
        # 带刹重试的微溜由松刹控制器处理，不能在建立牵引前因第 12 mm 再次撤油。
        if (uphill_assist and not (self.adaptive_launch and self.hill_roll_origin is not None)
                and not catching and not self._retry_progress() and not self._moving_out_of_rollback()
                and (not self.motion_established or self.hill_roll_origin is not None)
                and (fast_retreat or (self.uphill_retries == 0 and self.episode_rollback_m >= 0.012))):
            self.uphill_retries = 1
            # 已有牵引力的微溜先补一帧制动。只保留确认生效的油门，避免反复从零起步。
            # 更快的反向运动仍重新制动，累计反向位移和持续后溜保护始终有效。
            # 厘米级定位跳动会短暂放大反向速度，速度回显也很小时才允许继续轻补压。
            slow_limit = self.HILL_SLOW_ROLL_MPS if state.speed < 0.03 else self.PARK_SHIFT_SPEED_MPS
            if (self.hill_direct and self.hill_active and not fast_retreat
                    and self.position_speed >= -self.HILL_SLOW_ROLL_MPS and state.speed <= 0.10):
                # 已发出驱动且只有缓慢微溜时继续建立牵引力，不在换挡后重新叠加制动。
                return self._direct_start(gravity, dt)
            # 刚换挡时，油门尚未回显也可能已发生微溜。仍带足保持制动时只补压、
            # 暂停一帧加载，不把在途的小油门清零。松刹后仍严格依赖实际回显。
            preloading = self.hill_preload and self.hill_brake >= self.HILL_HOLD_BRAKE
            powered = state.throttle_echo is not None and 0.0 < state.throttle_echo <= 1.0
            if (self.hill_active and not self.hill_direct and -slow_limit <= self.position_speed < 0.0
                    and state.speed <= 0.10 and (preloading or powered)):
                self.hill_brake = min(0.10, self.hill_brake + self.hill_start.release_per_s * dt)
                if not preloading:
                    self.hill_throttle = min(self.hill_throttle, state.throttle_echo)
                self.pedal = -self.hill_brake
                self.command = Pedals(Gear.D, self.hill_throttle, self.hill_brake, "坡道起步防溜补压")
                return self.command
            if self.resume_uphill and drive_confirmed:
                return self._recover_uphill(state, gravity, forward_speed, target_speed, dt)
            self.hill_roll_origin = None
            direct = self.hill_direct
            self.hill_direct = False
            self.low_speed_no_brake = False
            self.stopping = True
            self.quiet_s = self.in_gear_s = self.shift_wait_s = self.rollback_s = 0.0
            if direct:
                # 动力比松刹更晚到且已明显后退，当帧建压，避免制动生效前越过保护距离。
                self.hill_active = False
                effort = min(4.1, gravity + 0.15 - state.signed_speed / 0.10)
                brake = clamp(effort / self.brake_gain, 0.075, 0.11)
                return self._output(-brake, dt, "坡道起步重新保持", immediate=True)
            return self._hold_brake(holding_effort, dt, "坡道起步重新保持", 0.060, immediate=state.speed <= 0.25)

        ox, oy = self.launch_origin
        advance = self.direction * ((state.x - ox) * math.cos(state.yaw) + (state.y - oy) * math.sin(state.yaw))
        output = self._follow(forward_speed, gravity, target_speed, advance, dt, uphill_assist,
                              preview_gradient)
        return self._guard_after_boost(output, target_speed)

    def _retry_progress(self):
        """正在带刹重启，且仍为受控微溜或已开始前移。"""
        if not (self.traction_retry and self.hill_active):
            return False
        if self.frame_advance > 0.0 and self.last.signed_speed > 0.0:
            return True
        return (self.frame_speed <= self.HILL_SLOW_ROLL_MPS
                and self.motion_speed <= self.RECOVERY_CREEP_MPS and self.last.speed <= 0.10)

    def _moving_out_of_rollback(self):
        # 重新向前走但还未回到起点时，累计后溜量仍大，两个防溜分支都不能再撤油。
        return (self.adaptive_launch and self.frame_advance > 0.0
                and self.position_speed > 0.01 and self.last.signed_speed > 0.04)

    def _rollback_limit_reached(self):
        # 重启后本次从已确认的停车点算起。距最前位置的实测后溜量仍保留。
        if self._moving_out_of_rollback():
            return False
        if self.adaptive_launch and self.hill_roll_origin is not None:
            return self._uncontrolled_retreat()
        if self._retry_progress():
            return self.episode_rollback_m >= self.ROLLBACK_LIMIT_M
        return ((self.rollback_m >= self.ROLLBACK_LIMIT_M and not self.rollback_retries)
                or self.episode_rollback_m >= 0.7 * self.ROLLBACK_LIMIT_M
                or (self.episode_rollback_m >= 0.012 and self.rollback_s >= 0.19))

    def _uncontrolled_retreat(self, coupling=False):
        """起步、松刹后共用相同的后溜判据。用本次位移，不累加已经处理过的旧后退量。"""
        retreat, v = self.episode_rollback_m, self.last.signed_speed
        if v >= 0.0 or self.frame_advance > 0.0:
            return False
        # 已有回正趋势时估算停车距离，避免过零前正好断油。持续滑退仍有距离兜底。
        if (self.speed_rate > 0.20 and
                retreat + v*v / (2 * self.speed_rate) < 4 * self.ROLLBACK_LIMIT_M):
            return False
        if retreat >= 2 * self.ROLLBACK_LIMIT_M:
            return True
        if coupling:
            return False
        falling = self.position_speed < -0.04 and v < -0.05 and self.speed_rate <= 0.0
        if (retreat >= self.ROLLBACK_LIMIT_M and self.position_speed < -0.10
                and v < -0.10 and self.speed_rate <= 0.0):
            return True
        return (self.hill_roll_origin is not None and falling and self.rollback_s >= 0.19
                and retreat >= 0.5 * self.ROLLBACK_LIMIT_M)

    def _recover_uphill(self, state, gravity, speed, target, dt):
        """行驶中的临停和防溜只制动。确认低速稳定且上游已放行才重新建立牵引。"""
        self.surge_start = None
        if not self.hill_recovering:
            self.hill_recovering = self.stopping = True
            self.traction_retry = False
            self.hill_engaging = self.hill_direct = self.hill_preload = False
            self.hill_active = self.hill_blending = self.motion_established = False
            self.hill_roll_origin = self.rollback_rest = None
            self.low_speed_no_brake = False
            self.pedal = min(0.0, self.pedal)
            self.integral = self.target = self.stop_elapsed = self.stop_brake_trim = 0.0

        self.recovering_rollback |= (self.episode_rollback_m >= 0.012 or self.uphill_retries > 0)
        if (self.recovering_rollback and target > 0.05 and state.signed_speed > 0.03
                and self.frame_advance > 0.0
                and (self.position_speed > 0.03 or self.speed_rate > 0.30)):
            # 迟到的驱动力开始推动车辆前行，立即取消防溜补压。上游停车不走此分支。
            self.rollback_rest = None
            return self._output(0.0, dt, "坡道防溜卸压", immediate=True)
        if speed > 0.10 and self.episode_rollback_m < 0.012:
            self.rollback_rest = None
            return self._stop(gravity, abs(gravity) + 1.45, speed, dt)

        # 坡上制动时回显仍会抖动。要求上一帧已制动、无残余油门、定位窗口内
        # 的净位移和速度都很小；不能凭某一帧穿零或一次长帧就重新松刹。
        repeated = self.rollback_retries >= 2 and self.rollback_m >= 2 * self.ROLLBACK_LIMIT_M
        # 紧急制动高压未退时禁止再给油。D 挡未变化，受控微溜可在保持制动的同时建立牵引。
        assisted = self.adaptive_launch and self.recovering_rollback and gravity > 0.35
        quiet_speed = self.RECOVERY_CREEP_MPS if assisted else self.PARK_SHIFT_SPEED_MPS
        quiet = (0.0 < dt <= 0.20 and self.command is not None
                 and self.command.brake >= 0.06 and self.command.throttle == 0.0
                 and (state.throttle_echo is None or 0.0 <= state.throttle_echo <= 0.001)
                 and state.speed <= 0.10 and self.motion_speed <= quiet_speed
                 and self.frame_speed <= self.HILL_SLOW_ROLL_MPS)
        rest = self.rollback_rest
        # 多次重试仍要观察较长窗口。平台刹车回显 0.10 时每半秒仍会退约 13 mm。
        # 必须有定位和制动共同佐证，快速后滑、油门未卸载和外部停车均不放行。
        rest_s = max(0.50, self.hill_start.restart_quiet_s) if repeated else self.hill_start.restart_quiet_s
        if assisted:
            quiet &= state.brake_echo is None or 0.06 <= state.brake_echo <= 0.11
            rest_m = self.RECOVERY_CREEP_MPS * rest_s
        else:
            quiet &= not repeated or max(state.speed, self.motion_speed) <= 0.012
            rest_m = 0.001 if repeated else 0.006
        if not quiet:
            self.rollback_rest = None
        elif rest is None or math.hypot(state.x - rest.x, state.y - rest.y) > rest_m:
            self.rollback_rest = state
        elif target > 0.05 and state.t - rest.t >= rest_s:
            if self.recovering_rollback:
                self.rollback_retries += 1
            # 制动能稳住车时，已失败的直接起步改为先建立牵引再缓松制动。
            # 若制动下仍在缓慢后移，首轮用限幅补油接住，不能原地反复等待绝对静止。
            drift = (rest.x - state.x) * math.cos(state.yaw) + (rest.y - state.y) * math.sin(state.yaw)
            preload = assisted or (self.recovering_rollback and (drift <= 0.002 or self.rollback_retries > 1))
            self.traction_retry = assisted
            self.episode_rollback_m = self.rollback_s = 0.0
            self.uphill_retries = 0
            self.rollback_rest = None
            self.hill_recovering = self.recovering_rollback = False
            self.hill_engaging = True
            self.hill_preload = preload
            self.release_surge = False
            self.engage_s = self.engage_quiet_s = 0.0
            self.hill_s = self.hill_throttle = self.hill_brake = 0.0
            self.filtered_speed = self.filtered_accel = 0.0
            self.hold_trim = self.uphill_stall_s = 0.0
            return None

        brake = clamp((abs(gravity) + 1.45) / self.brake_gain, self.HILL_HOLD_BRAKE, 0.10)
        if self.recovering_rollback:
            # 后退时按实测速度补压。低速制动上限仍由 _output 统一执行。
            brake = max(0.10, (gravity - min(0.0, self.position_speed) / 0.10) / self.brake_gain)
            recent_power = (self.direct_echo_t is not None
                            and state.t - self.direct_echo_t <= self.ROLLBACK_TORQUE_S + dt)
            if self.adaptive_launch or (target > 0.05 and recent_power):
                # 后退时驱动和制动都在向前加速。残余动力尚未消退时分步建压。
                brake = min(brake, max(0.04, -self.pedal + 0.60 * dt))
            if self.adaptive_launch:
                # 上一脚防溜制动也可能触发高压回显。禁止由此解除限压，外部急停另行取大值。
                brake = min(brake, max(0.08, (gravity + 2.8) / self.brake_gain))
                if recent_power:
                    # 首次油门回显后轮端仍可能晚数帧发力。后退时制动力和牵引力同向，
                    # 只在这段短暂的重叠期预压，随后按实测加速度限制额外制动力。
                    brake = min(brake, 0.002)
                elif self.speed_rate > 2.50 and state.signed_speed < -0.10:
                    brake = min(brake, max(0.0, -self.pedal))
                elif self.direct_echo_t is not None and self.speed_rate > 0.0 and state.signed_speed <= 0.0:
                    current = state.brake_echo if state.brake_echo is not None else -self.pedal
                    brake = min(brake, max(0.0, current + (4.0 - self.speed_rate) / self.brake_gain))
        phase = "坡道防溜制动" if self.recovering_rollback else "坡道临停保持"
        if repeated:
            phase = "坡道连续后溜保持"
        return self._output(-brake, dt, phase, immediate=True)

    def _observe_rollback_rest(self, state, dt):
        """只有带刹停稳后重置本次微溜计数。保留相对最前位置的累计后退量。"""
        if self.episode_rollback_m == 0.0 and self.position_speed > 0.10:
            # 已向前驶回本次溜车起点，下一次微溜可重新补压。
            self.uphill_retries = 0
        if (self.episode_rollback_m <= 0.0 or self.command is None
                or self.command.brake < 0.06 or self.command.throttle > 0.0
                or (state.throttle_echo is not None and not 0.0 <= state.throttle_echo <= 0.001)
                or state.speed > 0.012 or self.motion_speed > 0.012 or dt > 0.20):
            self.rollback_rest = None
            return
        rest = self.rollback_rest
        if rest is None or math.hypot(state.x - rest.x, state.y - rest.y) > 0.001:
            self.rollback_rest = state
        elif state.t - rest.t >= 0.20:
            self.episode_rollback_m = self.rollback_s = 0.0
            self.uphill_retries = 0
            self.rollback_rest = None

    def _engage_uphill(self, state, gravity, target, dt):
        """坡后实际换入 D 挡。零目标和制动请求始终优先。"""
        brake = clamp((gravity + 1.45) / self.brake_gain, self.HILL_HOLD_BRAKE, 0.10)
        if self.hill_start.direct_after_shift and not self.hill_preload:
            if target <= 0.05 or state.speed > 0.10 or self.motion_speed > 0.10:
                return self._output(-brake, dt, "坡起等待放行", immediate=True)
            restarting = self.started
            self.shift_assist = False
            self.shift_releasing = False
            self.shift_entry_v = state.signed_speed
            self.shift_boost_s = None
            self.surge_start = None
            self.hill_engaging = self.stopping = False
            self.hill_direct = self.hill_active = self.started = True
            self.direct_loaded = False
            self.direct_echo_t = None
            self.launch_origin = state.x, state.y
            self.hill_throttle = self._direct_throttle(gravity)
            self.hill_s = self.hill_brake = self.hill_roll_request = 0.0
            self.mode = 1
            if self.adaptive_launch:
                # 首脚随坡度增加。高增益时，0.018 在 18% 坡上可能超过 5 m/s²。
                self.launch_aborting = False
                self.release_surge = False
                self.hill_throttle = self._shift_throttle(gravity)
                return self._output(self.hill_throttle, dt, "坡道换挡直接起步", immediate=True)
            phase = "坡道防溜后重新起步" if self.rollback_retries else (
                "坡道临停后重新起步" if restarting else "坡道换挡直接起步")
            return self._output(self.hill_throttle, dt, phase, immediate=True)

        if self.traction_retry:
            # D 挡已经持续确认，复用防溜的稳定窗口；保持当前制动，不重复等待换挡。
            self.hill_engaging = self.stopping = False
            self.started = self.hill_active = True
            self.hill_brake = clamp(-self.pedal, brake, 0.10)
            self.hill_roll_request = 0.0
            self.direct_echo_t = None
            self.launch_origin = state.x, state.y
            return None

        # 备选带刹模式从实际 D 挡回显开始计时，换挡间隙不计入。
        if dt > 0.20:
            self.engage_s = self.engage_quiet_s = dt = 0.0
        self.engage_s += dt
        idle = state.throttle_echo is None or 0.0 <= state.throttle_echo <= 0.001
        quiet = (abs(state.signed_speed) <= 0.10 and abs(self.speed_rate) <= 3.0
                 and self.motion_speed <= 0.06 and idle)
        self.engage_quiet_s = self.engage_quiet_s + dt if quiet else 0.0
        # 低速回显持续抖动时，仍须有连续定位静止、无残余油门和低速回显佐证。
        stationary = (self.engage_s >= max(0.60, self.hill_start.gear_settle_s)
                      and self.motion_speed < 0.012 and state.speed <= 0.10 and idle)
        if (target <= 0.0 or self.engage_s < self.hill_start.gear_settle_s
                or (self.engage_quiet_s < 0.10 and not stationary)):
            return self._output(-brake, dt, "坡起等待D挡稳定", immediate=True)
        self.hill_engaging = self.stopping = False
        self.hill_preload = self.started = True
        self.launch_origin = state.x, state.y
        self.pedal = -brake
        return None

    def _observe_motion(self, state):
        """定位与地图同坐标，速度回显只取幅值，方向用短窗内的实际位移确认。"""
        anchor = self.motion_anchor
        if anchor is None:
            self.motion_anchor = state
        else:
            travel = ((state.x - anchor.x) * math.cos(state.yaw)
                      + (state.y - anchor.y) * math.sin(state.yaw))
            elapsed = state.t - anchor.t
            if abs(travel) >= 0.004 or elapsed >= 0.14:
                if elapsed > 1e-6:
                    measured = travel / elapsed
                    self.frame_speed = abs(measured)
                    alpha = -math.expm1(-elapsed / 0.14)
                    signed_change = alpha * (measured - self.position_speed)
                    self.position_speed += signed_change
                    self.position_accel = signed_change / elapsed
                    change = alpha * (abs(measured) - self.motion_speed)
                    self.motion_speed += change
                    self.motion_decel = -change / elapsed
                if abs(travel) >= 0.004:
                    self.body_direction = 1 if travel > 0.0 else -1
                elif state.speed < self.SHIFT_SPEED_MPS:
                    self.body_direction = 0
                self.motion_anchor = state
        body_direction = self.body_direction or (-1 if state.gear is Gear.R else 1)
        signed_speed = body_direction * state.speed
        self.body_speed = signed_speed
        return self.direction * signed_speed

    def _prepare_park(self, state, gravity, holding_effort, speed, dt):
        self.stopping = True
        self.hill_blending = False
        self.hill_roll_origin = None
        self.hill_active = self.low_speed_no_brake = False
        if self.requested_gear is Gear.P:
            self.park_latched = True
            return self._hold(state, dt)
        if (self.park_quiet_s < self.PARK_QUIET_S or self.frame_speed > self.PARK_SHIFT_SPEED_MPS
                or state.speed > self.PARK_SPEED_ECHO_MPS):
            return self._stop(gravity, holding_effort, speed, dt, final_parking=True)

        # 每帧重新检查车速和位移。最后一小步松刹与挂 P 同帧发送，减少坡上空放时间。
        release = self.SHIFT_PRERELEASE_PER_S * dt
        shift_brake = min(release, 0.035)
        if self.pedal < -shift_brake - 1e-6:
            return self._output(min(-shift_brake, self.pedal + release), dt, "驻车前松刹")
        self._request_gear(Gear.P, state)
        self.shift_active = True
        self.shift_confirm_s = 0.0
        return self._shift_transition(state, dt)

    def _shift_transition(self, state, dt):
        """挡位确认期间保持零油门、零服务制动。"""
        self.low_speed_no_brake = False
        self.shift_wait_s += dt
        if state.gear is not self.requested_gear:
            self.shift_confirm_s = 0.0
            if self.shift_wait_s > 2.0:
                self.fault = "挡位确认超时"
                self.shift_active = False
                return self._hold(state, dt)
            return self._output(0.0, dt, "换挡等待回显", immediate=True)
        self.shift_confirm_s += dt
        if self.shift_confirm_s < self.GEAR_SETTLE_S:
            return self._output(0.0, dt, "换挡确认保持", immediate=True)
        self._finish_shift(state)
        return self._output(0.0, dt, "换挡完成", immediate=True)

    def _finish_shift(self, state):
        """挡位回显已确认：直接进入新挡位，不再回到换挡前的静止保持。"""
        self.shift_active = False
        self.shift_prerelease = False
        self.shift_wait_s = self.in_gear_s = 0.0
        # 换挡回显窗口内的少量移动不计入新挡位的溜车累计。
        self.episode_rollback_m = self.rollback_m = self.rollback_s = 0.0
        self.rollback_rest = None
        if self.requested_gear is Gear.P:
            self.park_latched = True
            return
        # 前进/倒车：跳过 GEAR_SETTLE 的保持制动，直接从当前位姿起步。
        self.stopping = False
        self.started = True
        self.motion_established = False
        self.motion_speed = 0.0
        self.launch_origin = (state.x, state.y)
        self.launch_bias = self.launch_probe = self.launch_elapsed = 0.0
        self.uphill_launch_pedal = 0.0
        self.uphill_stall_s = 0.0
        self.mode = self.mode_s = 0.0
        self.stop_elapsed = self.stop_brake_trim = 0.0
        self.hold_trim = 0.0
        self.hill_active = False
        self.hill_s = self.hill_throttle = self.hill_brake = 0.0

    def _request_gear(self, gear, state):
        self.hill_roll_origin = None
        self.hill_blending = False
        self.requested_gear = gear
        self.shift_prerelease = False
        if gear is not Gear.P:
            self.direction = -1 if gear is Gear.R else 1
        self.grade_rad = self.grade.update(state, self.direction)
        self.in_gear_s = self.shift_wait_s = 0.0
        self.zero_speed_s = 0.0
        self.shift_request_s = 0.0
        self.episode_rollback_m = self.rollback_s = self.rollback_m = 0.0
        self.rollback_rest = None
        self.uphill_retries = 0
        self.motion_anchor = state
        self.body_direction = 0
        self.motion_speed = 0.0
        self.motion_decel = 0.0
        self.park_quiet_s = 0.0
        self.filtered_speed = self.direction * self.body_speed
        self.filtered_accel = self.integral = self.target = 0.0
        self.applied_s = 0.0
        self.hill_active = False
        self.hill_s = self.hill_throttle = self.hill_brake = 0.0

    def _follow(self, speed, gravity, target, advance, dt, uphill_assist, preview_gradient):
        # 低速修正不能等走完固定 1.5 cm 才退出起步：那会把 0.16 m/s 的修正推到 0.8 m/s。
        # 倒车/巡航等较高目标仍保留原来的起步判据，避免改变已验证的倒车轨迹。
        establish_speed = 0.105 if target >= 0.40 else clamp(0.8 * target, 0.08, 0.16)
        establish_distance = 0.015 if target >= 0.40 else 0.006
        advanced = advance >= establish_distance or (self.traction_retry and self.position_speed > 0.08)
        self.motion_established |= advanced and self.filtered_speed >= establish_speed
        launch = not self.motion_established
        if (uphill_assist and launch and not self.hill_active and self.requested_gear is Gear.D
                and self.motion_speed < self.SHIFT_SPEED_MPS and self.pedal < -0.005):
            # 停稳以定位为准，避免单帧速度噪声绕过坡起、直接松刹给油。
            self.hill_active = True
            self.hill_s = 0.0
            self.hill_brake = clamp(-self.pedal, self.HILL_HOLD_BRAKE, 0.10)
            self.hill_throttle = self.hill_roll_request = 0.0
        if self.hill_active:
            if self.hill_direct:
                return self._direct_start(gravity, dt)
            return self._hill_start(speed, gravity, dt)
        if self.hill_roll_origin is not None:
            cfg = self.hill_start
            if self.resume_uphill and uphill_assist and speed > 0.80:
                # 交接前学习实际动力增益，避免速度环接管时突然补油。
                self._learn_gain(gravity, 0.15 + 0.065 * speed, speed, dt)
            # 瞬时冲高不算稳定。低目标、限速、坡顶或停车请求直接让原控制器接手。
            stable = min(speed, self.filtered_speed) >= cfg.feedback_speed_mps
            self.hill_stable_s = self.hill_stable_s + dt if stable else 0.0
            # 跟车限速有时低于正常交接速度。按在途动力提前收油，不能一直等到
            # 距目标仅差 0.30 m/s 才切到速度环的低开度。
            approaching_limit = (self.resume_uphill and speed > cfg.ramp_speed_mps
                                 and self.filtered_accel > 1.0
                                 and speed + 0.30 * self.filtered_accel + 0.30 >= target)
            if (uphill_assist and self.requested_gear is Gear.D and self.motion_established
                    and self.pedal > 0.0 and self.hill_stable_s < cfg.stable_s and not approaching_limit
                    and target > max(0.40, speed + 0.30)
                    and (preview_gradient is None or preview_gradient > 0.07)):
                return self._hill_roll(speed, gravity, target, dt)
            self.hill_roll_origin = None
            if uphill_assist and speed < target:
                # 交接时给速度环保留与当前油门对应的提速需求，避免再次从零加速请求起算。
                effort = self.pedal * self.throttle_gain - gravity - 0.15 - 0.065 * speed
                self.target = min(target, self.filtered_speed + clamp(effort, 0.0, 0.85) / 1.90)
                self.integral = 0.0
                if self.hill_stable_s >= cfg.stable_s or approaching_limit:
                    self.hill_blending = True
                    return self._output(self.pedal, dt, "坡道反馈接管")
        rise = max(self.target, min(0.21, target)) if launch else self.target + 0.60 * dt
        catch_up = self.hill_start.feedback_speed_mps if uphill_assist else 1.20
        if self.adaptive_launch and uphill_assist:
            # 交接后在途扭矩还会继续提速。速度环内部斜坡不能低于已经达到的车速。
            catch_up = target
        if not launch and self.target < catch_up and self.target < speed < target:
            # 脱离静摩擦后将起步斜坡抬到实速，防止刚起步就因内部目标滞后而切刹车。
            rise = max(rise, speed)
        self.target = min(target, rise)
        error = self.target - self.filtered_speed
        if self.resume_uphill and uphill_assist and not launch and speed > 1.0:
            # 测速低通和执行延迟会叠加。接近速度上限时预留在途油门的提速量。
            projected = speed + clamp(0.18 * self.filtered_accel, -0.25, 0.65)
            error = min(error, target - projected)
        if not launch and abs(error) > 0.035:
            self.integral = clamp(self.integral + 0.52 * error * dt, -0.75, 0.75)
        desired = clamp(1.90 * error + self.integral, -1.9, 0.95)
        if launch:
            self.launch_bias = min(0.42, self.launch_bias + 0.18 * dt)
            desired = clamp(desired + 0.25 + self.launch_bias, 0.30, 0.90)
        drag = 0.15 + 0.065 * max(0.0, speed)
        if not launch:
            self._learn_gain(gravity, drag, speed, dt)
        # 预览只减小坡顶前馈。实测坡度仍用于学习踏板增益、停车和判断是否交还控制。
        feedforward = gravity
        if not launch and speed > 2.0 and gravity > 0.0 and preview_gradient is not None:
            feedforward = min(gravity, 9.81 * math.sin(math.atan(max(0.0, preview_gradient))))
            if (uphill_assist and feedforward < 0.75 * gravity and self.integral < 0.0
                    and abs(error) < 0.25):
                # 坡顶补偿已在退坡，随之消除爬坡期间累积的负偏差，避免滤波加速度滞后造成断油。
                self.integral *= math.exp(-dt / 0.10)
                desired = clamp(1.90 * error + self.integral, -1.9, 0.95)
        effort = desired + feedforward + drag
        # 轻量加速度反馈抑制踏板延迟后的超调；坡度前馈负责稳态踏板。
        if abs(speed) > 0.04:
            effort += 0.16 * (desired - self.filtered_accel)
        if launch and advance < 0.015 and abs(self.filtered_speed) < 0.085:
            self.launch_elapsed += dt
            if self.launch_elapsed >= 0.70:
                # 用等效加速度缓慢增加起步请求。下坡先松刹，平路或上坡再逐步补油。
                self.launch_probe = min(2.8, self.launch_probe + 0.28 * dt)
        elif not launch:
            decay = 3.5 if self.filtered_accel > 1.1 else 1.4
            self.launch_probe = max(0.0, self.launch_probe - decay * dt)
        # 平路前进起步在首段运动中主动收掉探测油门，防止平台开始移动后仍用静摩擦补偿。
        soft_launch = self.requested_gear is Gear.D and abs(gravity) <= 0.70 and advance < 0.85
        if soft_launch:
            if speed >= 0.075:
                self.launch_probe = max(0.0, self.launch_probe - 4.5 * dt)
            effort = min(effort, gravity + drag + 0.50)
        effort += self.launch_probe
        if launch and self.mode == 0:
            self.mode = 1 if effort >= 0 else -1
        self._select_mode(effort, dt)
        hill_roll = (uphill_assist and self.requested_gear is Gear.D and not launch
                     and self.pedal > 0.0 and speed < min(self.hill_start.feedback_speed_mps, target))
        if self.mode > 0:
            target_pedal = clamp(effort / self.throttle_gain, 0.0, 0.12)
            if uphill_assist:
                gain = min(self.throttle_gain, 1.10 * self.initial_throttle_gain)
                if launch:
                    self.uphill_stall_s = self.uphill_stall_s + dt if abs(speed) < 0.075 else 0.0
                    # 强起步油门只用于破静摩擦和防后溜；车一旦真正移动就交给速度环。
                    breakaway = abs(speed) < 0.6 * establish_speed
                    if breakaway or self.uphill_stall_s >= 0.25:
                        reserve = 2.45 + 0.55 * self.uphill_retries
                        minimum = (gravity + reserve) / gain
                        self.uphill_launch_pedal = min(0.028, max(
                            minimum, self.uphill_launch_pedal + 0.007 * dt))
                    else:
                        rolling_floor = (gravity + 0.75) / gain if speed < target - 0.035 else 0.0
                        self.uphill_launch_pedal = clamp(
                            max(rolling_floor, self.uphill_launch_pedal - 0.20 * dt), 0.0, 0.028)
                        if speed > target + 0.05:
                            self.uphill_launch_pedal = 0.0
                else:
                    # 车已建立运动：上坡下限只服务起步/防溜，不能在目标速度
                    # 包络主动减速时继续补油，否则会在换挡点前把车推着走。
                    self.uphill_stall_s = 0.0
                    self.uphill_launch_pedal = max(0.0, self.uphill_launch_pedal - 0.20 * dt)
                target_pedal = max(target_pedal, self.uphill_launch_pedal)
            if not hill_roll and self.raw_accel > 3.8 and speed > 0.15 and advance >= 0.015:
                target_pedal = min(target_pedal, max(0.0, self.pedal * 0.70))
        elif self.mode < 0:
            target_pedal = clamp(effort / self.brake_gain, -0.20, 0.0)
        else:
            target_pedal = 0.0
        if uphill_assist and launch and self.pedal < 0.0 and target_pedal > 0.0:
            # 挡位与静止均已确认。同一帧撤除制动并发出限幅油门，省去坡上无踏板帧。
            return self._output(min(target_pedal, 0.028), dt, "坡道制动切换驱动", immediate=True)
        phase = "起步油门探测" if launch and self.launch_probe > 0.0 else "坡道起步" if launch else "速度跟踪"
        if self.hill_blending:
            if (self.resume_uphill and uphill_assist and 0.0 <= target_pedal < self.pedal
                    and self.raw_accel < 3.8 and speed <= target + 0.30
                    and (preview_gradient is None or preview_gradient > 0.07)):
                # 高增益时早一点连续退油，避免临近目标时一次切掉余下的驱动。
                applied = max(target_pedal, self.pedal - self.hill_start.free_trim_per_s * dt)
                self.hill_blending = applied != target_pedal
                return self._output(applied, dt, phase, immediate=True)
            # 接管后的首个反馈目标可能偏离实发油门。只平滑正常提速，减速需求优先。
            if (uphill_assist and target > speed + 0.30 and target_pedal > 0.0
                    and self.raw_accel < 3.8 and (preview_gradient is None or preview_gradient > 0.07)):
                applied = self._hill_throttle_step(self.pedal, target_pedal, dt)
                self.hill_blending = applied != target_pedal
                return self._output(applied, dt, phase, immediate=True)
            self.hill_blending = False
        if hill_roll and target_pedal >= 0.0:
            # 前进初段油门有滞后，按同一变化率接续松刹前的扭矩。
            # 连续高加速度帧只向抗坡平衡值回收，避免每帧乘 0.7 后再猛补油。
            if self.raw_accel > 2.4 or self.filtered_accel > self.HILL_EASE_ACCEL_MPS2:
                balance = (gravity + drag) / self.throttle_gain
                target_pedal = min(self.pedal, target_pedal, balance)
            target_pedal = self._hill_throttle_step(self.pedal, target_pedal, dt)
            return self._output(target_pedal, dt, phase, immediate=True)
        if soft_launch:
            if self.raw_accel >= 2.4 and speed >= 0.12:
                target_pedal = min(max(0.0, target_pedal), max(0.0, self.pedal) * 0.70)
                return self._output(target_pedal, dt, phase, immediate=True)
            return self._output(target_pedal, dt, phase, throttle_slew=0.035)
        return self._output(target_pedal, dt, phase, throttle_slew=0.65 if launch else 0.09)

    def _observe_hill_accel(self, state, previous, previous_rate, dt):
        """松刹、直接起步和低速接管共用一套加速记录。换挡抖动不能触发卸力。"""
        if (previous is None or not 0.0 < dt <= 0.10 or state.signed_speed < 0.12
                or self.frame_advance < 0.0 or self.position_speed <= 0.015
                or (not self.motion_established and self.frame_advance == 0.0)):
            return
        rate = self.speed_rate
        # 只用松刹后、踏板回显已稳定的正向牵引估计峰值。不要用静止跳速或带刹样本估计。
        if (self.traction_retry and self.hill_roll_origin is not None and rate > 2.5
                and state.brake_echo == previous.brake_echo == 0.0
                and state.throttle_echo is not None and previous.throttle_echo is not None
                and 0.005 <= state.throttle_echo <= self.HILL_THROTTLE_MAX
                and abs(previous.throttle_echo - state.throttle_echo) <= 0.0011):
            effort = rate + 9.81 * math.sin(self.grade_rad) + 0.15 + 0.065 * state.speed
            self.hill_frame_gain = effort / max(previous.throttle_echo, state.throttle_echo)
        # 只外推连续两次正向提速，限制单个差分噪声对提前量的影响。
        if previous.signed_speed > 0.0 and previous_rate > 0.0 and rate > 1.5:
            rate += clamp((rate - previous_rate) * min(2.0, self.HILL_ACCEL_PREVIEW_S / dt), 0.0, 2.0)
        if rate >= self.HILL_ACCEL_GUARD_MPS2:
            self.hill_accel_guard = True
            self.hill_last_fast = self.hill_last_surge = state.t

    def _shift_throttle(self, gravity):
        cfg = self.hill_start
        # launch_throttle 是约 18% 坡的标定值，坡阻超过标定点时继续补偿。
        seed = cfg.launch_throttle + max(0.0, gravity - 1.75) / self.initial_throttle_gain
        gain_limit = (gravity + 4.80) / self.SHIFT_GAIN_MAX
        # 平台按千分位回显，舍入也不能把在途首脚推过上限。
        gain_limit = min(gain_limit, math.floor(gain_limit * 1000) / 1000 + 0.00049)
        return min(seed, cfg.initial_throttle_max, (gravity + 1.15) / self.initial_throttle_gain,
                   gain_limit)

    def _assist_weak_pull(self, state, gravity, dt):
        """仅在已经滑退时抵消坡阻，保留驱动。外部停车及持续失控仍优先。"""
        cfg = self.hill_start
        v, rate, echo = state.signed_speed, self.speed_rate, state.throttle_echo
        if not self.shift_assist:
            # 位置和两帧纵速变化均确认实退。接近完全失去动力的自由下滑时，
            # 轮端可能还未收到首脚，沿用原防溜保护，不能追加未经确认的开度。
            if not (self.hill_s <= cfg.traction_delay_s and self.frame_advance < 0.
                    and self.episode_rollback_m >= .001 and v < -.05
                    and max(rate, self.previous_rate) < -.20
                    and (gravity - .32) * self.hill_s > self.shift_entry_v - v
                    and echo is not None and state.brake_echo is not None and state.brake_echo <= .001):
                return None
            self.shift_assist = True
        # 只处理换挡初期。迟迟没有向前运动时仍须能进入原有停滞探测和失控保护。
        if self.hill_s > cfg.stall_window_s:
            return None
        step = min(dt, .05)
        pressure = 0.
        predicted_v = v + cfg.traction_delay_s * max(0., rate)
        if v >= -.02 or self.frame_advance >= 0. or predicted_v >= -.015:
            # 一次实退只允许一次补压，速度回显穿零不能反复触发。
            self.shift_releasing = True
        if not self.shift_releasing:
            pressure = min(self.SHIFT_SUPPORT_MAX, (gravity + min(.8, -4.*v)) / self.initial_brake_gain)
        # 确认牵引已建立且预测能够止退，才加快卸掉剩余的防溜压力。
        # 保留原来的开始松刹条件、补压速度及上限，弱动力仍按原速松刹。
        release = 1.5 if (self.surge_start is not None and self.shift_releasing
                          and predicted_v >= 0. and rate >= 1.5) else 1.2
        self.hill_brake += clamp(pressure - self.hill_brake, -release * step, 1.8 * step)
        if v >= 0. or self.frame_advance > 0.:
            self.hill_brake = 0.

        # 已有踏板回显才补足首脚。回显迟到时，先等退速减缓，避免驱动力
        # 与防溜制动力同时到达。发过的补偿不在响应窗口中重复叠加。
        effort = min(cfg.recovery_throttle, (gravity + 1.8) / self.initial_throttle_gain)
        delayed = self.hill_s > self.SHIFT_ECHO_FAST_S
        if v > .05 and rate > 2.4:
            # 强牵引开始时定位滤波还可能处于负值，提前收油，不等速度环接手。
            self.hill_throttle = max(cfg.hold_ratio * self._shift_throttle(gravity),
                                     self.pedal - cfg.free_trim_per_s * step)
        elif (self.shift_boost_s is not None and self.shift_boost_s > self.SHIFT_ECHO_FAST_S
                and self.hill_s - self.shift_boost_s <= .10):
            self.hill_throttle = max(self._shift_throttle(gravity), self.pedal - self.SHIFT_BOOST_RATE * step)
        elif rate >= 1.25 or self.hill_accel_guard:
            self.hill_throttle = max(min(self.pedal, self._shift_throttle(gravity)),
                                     self.pedal - self.ROLLBACK_TRIM_PER_S * step)
        elif v > 0. and self.frame_advance > 0.:
            if rate > 1.0:
                self.hill_throttle = max(min(self.pedal, self._shift_throttle(gravity)),
                                         self.pedal - cfg.free_trim_per_s * step)
        elif echo is not None and echo >= self.pedal - .0015 and self.pedal < effort:
            if self.shift_boost_s is None:
                if not delayed or (rate > 0. and v > -.12):
                    self.shift_boost_s = self.hill_s
                    self.hill_throttle = min(effort, self.pedal + self.SHIFT_BOOST_RATE * step)
            elif self.hill_s > .25 and rate < .55:
                self.hill_throttle = min(effort, self.pedal + cfg.launch_rise_per_s * step)
        self.pedal = self.hill_throttle
        self.command = Pedals(Gear.D, self.pedal, self.hill_brake, "坡道实退牵引补偿")
        return self.command

    def _trim_on_release(self, v, rate):
        """按刹车命令、残余制动、刹车已松三个阶段卸掉防溜补偿。"""
        cap, refill = self.hill_start.surge_throttle_max, self._refill
        if not self.shift_releasing:
            return cap - .0036
        if self.hill_brake > .001:
            return cap - .0056
        if (self.last.brake_echo or 0.) > .001:
            # 仍有退速时首波动力可能还在途中。不能在撤刹的同一帧补回首脚。
            refill.retreat_on_release = v < -.002
            return cap - (.007 if refill.retreat_on_release else .0046)
        # 有残余退速时即使此刻已明显提速，也不能把在途动力当作缺油。
        if refill.retreat_on_release or rate < 1.5:
            return cap
        refill.needs_reserve = True
        return cap + (.004 if rate < 2.4 else .003)

    def _resume_pull(self, v, rate, elapsed):
        """先让已经下发的油门生效，避免车速刚过零就把补偿油门全部加回。"""
        cfg, refill = self.hill_start, self._refill
        if refill.retreat_on_release:
            if elapsed < .19:
                return cfg.surge_throttle_max
            return cfg.initial_throttle_max + .002
        # 松刹时已经止退，但前进速度不足以渡过下一段牵引中断。
        if refill.needs_reserve:
            return cfg.initial_throttle_max + .004 if v < .60 else cfg.initial_throttle_max
        if v < .15 and rate < cfg.surge_accel_mps2 + .2:
            refill.needs_reserve = True
            return cfg.surge_throttle_max + .002
        if v < .20 or rate > 4.:
            return cfg.surge_throttle_max + .001
        return cfg.initial_throttle_max

    def _limit_hill_refill(self, requested, target, v, rate, echo):
        """根据已完成的牵引波和当前减速趋势限油，稳定提速后才退出。"""
        cfg, refill = self.hill_start, self._refill
        now = self.last.t
        gravity = 9.81 * math.sin(self.grade_rad)
        drag = gravity + .15 + .065 * max(0., v)
        steady = refill.observe(now, rate, self.previous_rate, echo, drag)
        if min(v, self.filtered_speed) >= cfg.feedback_speed_mps and steady >= cfg.stable_s:
            self.surge_start = None
            return requested

        # 用实测牵引增益决定可恢复的开度。首两波样本少，保留初始上限。
        cap = cfg.surge_throttle_max
        if refill.pulses >= 2:
            weak = max(0., (490. - refill.last_gain) / 150.)
            cap = min(.025, cfg.initial_throttle_max + weak * .006)
        stable_s = max(0., steady - .15)
        cap += self.HILL_THROTTLE_RISE_PER_S * stable_s
        gas = min(requested, cap)
        if now < refill.trim_until:
            # 牵引回升前限制在途油门，留出千分位回显误差。不要在同帧再补油。
            if refill.pulses < 3:
                limit = cfg.surge_throttle_max
                if refill.retreat_on_release:
                    limit -= .0016
                elif v >= .20:
                    # 有足够前进速度才多收一步，低速时保留抗坡余量。
                    limit -= .0006
            else:
                predicted = (drag + 4.45) / max(385., refill.last_gain)
                limit = max(cfg.surge_throttle_max + .0004, predicted - .0008)
            if v >= .25 and echo >= .005:
                limit = min(limit, echo)
            return min(gas, limit)

        # 已过峰值或进入持续爬升时，按回显小步接续，避免长期限油拖慢爬坡。
        if self.previous_rate > rate and .4 < rate < cfg.surge_accel_mps2 + .7 and v > .40:
            if refill.retreat_on_release:
                # 松刹时仍有退速的分支收油更深，过峰后按首脚开度恢复抗坡余量。
                cap = max(cap, self._shift_throttle(gravity))
            gas = max(gas, min(cap, echo + .0025))
        if stable_s > 0. and v + .8 < target and rate < cfg.launch_accel_mps2 and v > .5:
            gas = max(gas, min(cap, echo + .001))
        return gas

    def _guard_after_boost(self, output, target):
        """实退补偿的动力恢复可延续到速度跟踪。把两个阶段的实发油门一起约束。"""
        if self.surge_start is None:
            return output
        state, cfg = self.last, self.hill_start
        v, rate = state.signed_speed, self.speed_rate
        elapsed = state.t - self.surge_start
        if (self.launch_aborting or self.hill_recovering or output.throttle <= 0.
                or output.gear is not Gear.D or self.fault or target <= .05
                or (not self.hill_direct and output.brake > 0.)
                or (elapsed > cfg.traction_delay_s and v < -.03)
                or (elapsed > .38 and v < .10 and self.frame_advance <= 0.)):
            self.surge_start = None
            return output

        echo = state.throttle_echo or 0.
        if elapsed < .12 and v < .12:
            gas = self._trim_on_release(v, rate)
            phase = "坡道止退提前收油"
        elif elapsed < .38 and v > 0.:
            gas = self._resume_pull(v, rate, elapsed)
            phase = "坡道牵引恢复"
        else:
            gas = self._limit_hill_refill(output.throttle, target, v, rate, echo)
            if self.surge_start is None:
                return output
            phase = "坡道补油限幅" if gas < output.throttle else "坡道平稳提速"

        # 外部减速、前车接近、实测强牵引及尚无回显时不额外加油。
        gas = min(gas, cfg.recovery_throttle)
        if rate >= self.HILL_PEAK_MARGIN_MPS2 or v + .30 >= target or echo < .005:
            gas = min(output.throttle, gas)
        self.hill_throttle = self.pedal = gas
        if gas != output.throttle:
            self.applied_s = 0.
            self.command = replace(output, throttle=gas, phase=phase)
        return self.command

    def _launch_after_shift(self, state, gravity, target, preview_gradient, dt):
        """D 挡确认后直接给油。区分尚未响应、动力不足和已经向前提速。"""
        # 轻微后滑期间撤油会中断动力建立。仅在持续后滑达到保护距离，
        # 或位置与纵速均确认快速后滑时介入。外部停车始终优先。
        if (self.direct_echo_t is None and state.throttle_echo is not None
                and state.throttle_echo >= 0.9 * self.hill_throttle):
            self.direct_echo_t = state.t
        coupling = (self.direct_echo_t is not None
                    and state.t - self.direct_echo_t < self.hill_start.traction_delay_s)
        runaway = self._uncontrolled_retreat(coupling)
        if (self.launch_aborting and not runaway and self.speed_rate > 0.30
                and state.signed_speed < 0.0):
            # 收油期间轮端动力刚到且足以止退，取消尚未下发的刹车，接续当前开度。
            self.launch_aborting = False
            self.hill_throttle = max(self.pedal, 0.75 * self._direct_throttle(gravity))
        if self.launch_aborting or runaway:
            # 防溜切换期间，轮端可能还在响应第一脚油门。只在等待扭矩的窗口内
            # 逐帧撤去牵引，避免先瞬时断油、再与迟到的牵引同时强制动。
            # 真正的外部停车在 update 中直接中断起步，不走此过渡。
            remaining = self.pedal - self.ROLLBACK_TRIM_PER_S * dt
            if (self.direct_echo_t is not None and state.t - self.direct_echo_t <= self.ROLLBACK_TORQUE_S
                    and remaining > 0.0):
                self.launch_aborting = True
                return self._output(remaining, dt, "坡道防溜平顺收油", immediate=True)
            return self._recover_uphill(state, gravity, self.body_speed, target, dt)

        ox, oy = self.launch_origin
        advance = (state.x - ox) * math.cos(state.yaw) + (state.y - oy) * math.sin(state.yaw)
        self.motion_established |= ((advance >= 0.015 or self.position_speed > 0.10)
                                    and self.filtered_speed >= 0.105)
        moving = self.position_speed > 0.05 and state.signed_speed > 0.10
        approaching = moving and (
            state.speed + max(0.0, self.filtered_accel) * 0.45 + 0.30 >= target
            or (preview_gradient is not None and preview_gradient <= 0.07))
        if self.motion_established or approaching:
            # 真实前移就开始调油，和防溜重启后的爬坡共用反馈，不重放第一脚。
            self.hill_active = self.hill_direct = False
            # 实退补偿后也会有间歇性强牵引，沿用带刹松开后的峰值保护。
            self.traction_retry |= self.shift_assist
            self.motion_established = True
            self.integral = 0.0
            self._begin_hill_roll(state.t, state.signed_speed, self.pedal)
            if approaching:
                self.hill_roll_origin = None
                self.hill_blending = True
                self.target = min(target, max(0.0, state.signed_speed) + 0.30)
                return None
            return self._hill_roll(state.signed_speed, gravity, target, dt)

        self.hill_s += dt
        cfg = self.hill_start
        echo = state.throttle_echo
        assist = self._assist_weak_pull(state, gravity, dt)
        if assist is not None:
            # 制动本身也能使退速变小。要求补偿已回显一段时间、制动力尚未
            # 释放且连续两帧止退在加快，避免把弱动力下的静止抖动当作强牵引。
            if (self.surge_start is None and self.shift_boost_s is not None
                    and self.hill_s - self.shift_boost_s >= cfg.traction_delay_s
                    and not self.shift_releasing and state.signed_speed < -.03
                    and echo is not None and echo > cfg.initial_throttle_max
                    and self.previous_rate > .12 and self.speed_rate >= .40
                    and self.speed_rate > self.previous_rate + .15
                    and (preview_gradient is None or preview_gradient > .07)):
                if self.previous_rate > .25 and self.speed_rate >= .60:
                    self.surge_start = state.t
                    self._refill = _HillRefill()
                elif self.speed_rate < .60:
                    # 趋势刚出现，先轻收一步。未持续增强时仍允许原防溜逻辑接管。
                    trim = cfg.free_trim_per_s * min(dt, .05)
                    self.hill_throttle = self.pedal = max(0., assist.throttle - trim)
                    self.command = assist = replace(assist, throttle=self.pedal, phase="坡道止退预收油")
            return assist
        if self.direct_echo_t is None and not self.has_throttle_echo and self.hill_s >= 0.50:
            self.direct_echo_t = state.t
        settled = self.direct_echo_t is not None and state.t - self.direct_echo_t >= cfg.traction_delay_s
        ready = ((not self.has_throttle_echo or echo is not None and echo >= self.pedal - 0.0015)
                 and (state.brake_echo is None or state.brake_echo <= 0.001))
        # 纵速反复穿零不等于动力不足。只有连续实退或确实静止才追加油门。
        drifting = (self.frame_advance < 0.0 and self.position_speed < -0.020
                    and state.signed_speed < -0.05 and max(self.speed_rate, self.previous_rate) < -0.15)
        stalled = (self.motion_speed < 0.12 and state.signed_speed >= -0.02 and state.speed < min(target, 0.12)
                   and abs(self.speed_rate) < 0.50)
        phase = "坡道等待牵引"
        # 已确认油门回显、位移和纵速均在后退，不必等满动力观察窗。
        early = (drifting and self.direct_echo_t is not None and state.t - self.direct_echo_t >= 0.05
                 and self.hill_s >= 0.095 and self.episode_rollback_m >= 0.004)
        if ready and (early or settled and (drifting or stalled)) and not self.hill_accel_guard:
            rate = self.HILL_DRIFT_RISE_PER_S if drifting else self.HILL_PROBE_PER_S
            cap = self.HILL_DRIFT_THROTTLE_MAX if drifting else self.HILL_THROTTLE_MAX
            # 只看最近两帧是否开始止退，避免微小坡度误差随时间累积成虚假的动力。
            traction_seen = min(self.speed_rate, self.previous_rate) > -0.5 * gravity
            if (not settled or (drifting and not traction_seen
                                and state.t - self.direct_echo_t <= self.ROLLBACK_TORQUE_S + dt)):
                cap = min(cfg.initial_throttle_max, (gravity + 5.10) / self.SHIFT_GAIN_MAX)
            self.hill_throttle = min(cap, self.pedal + rate * min(dt, 0.05))
            phase = "坡道直接起步补油"
        return self._output(self.hill_throttle, dt, phase, immediate=True)

    def _direct_throttle(self, gravity):
        # 无制动时只补偿坡阻、滚阻并留少量提速余量，不再计入保留制动的阻力。
        cfg = self.hill_start
        base = (gravity + 0.15 + cfg.direct_accel_mps2) / self.initial_throttle_gain
        return min(cfg.initial_throttle_max, base + min(1, self.rollback_retries) * cfg.retry_throttle_step)

    def _direct_start(self, gravity, dt):
        """换挡首帧已给油。回显滞后时保持原油门，实际前移后平滑交给低速段。"""
        self.hill_s += dt
        if self.motion_established:
            self.hill_active = self.hill_direct = False
            # 首次前移可能只是短暂的牵引脉冲。继续保持抗坡动力，避免按带刹比例过早收油。
            hold = max(self._direct_throttle(gravity), self.hill_throttle - self.hill_start.stall_step)
            self._begin_hill_roll(self.last.t, self.last.signed_speed, min(self.hill_throttle, hold))
            self.target = max(0.10, self.filtered_speed)
            return self._output(self.hill_throttle, dt, "坡道直接起步完成", immediate=True)

        echo = self.last.throttle_echo
        loaded = (echo is not None and 0.90 * self.hill_throttle <= echo <= 1.0
                  or not self.has_throttle_echo and self.hill_s >= 0.50)
        if loaded and self.direct_echo_t is None:
            self.direct_echo_t = self.last.t
        # 位移与带符号纵速一致时，轻微后溜要尽早补油。只凭换挡时的变号不加油。
        retreat = self.episode_rollback_m >= 0.004 and self.position_speed < -0.01
        drifting = (self.direct_loaded and self.episode_rollback_m >= 0.001
                    and self.last.signed_speed < -0.015
                    and (-3.0 if retreat else -0.80) < self.speed_rate < 0.15)
        self.direct_loaded = loaded
        phase = "坡道直接起步"
        if (loaded and (drifting or self.hill_s >= 0.25)
                and self.position_speed < 0.055 and self.last.signed_speed < 0.08):
            # 踏板回显早于实际驱动力。轮端可能还在响应第一脚，先按小斜率补油。
            settled = self.last.t - self.direct_echo_t >= self.hill_start.traction_delay_s
            rate = self.DIRECT_DRIFT_RISE_PER_S if drifting and settled else self.HILL_PROBE_PER_S
            self.hill_throttle = min(self.HILL_THROTTLE_MAX, self.hill_throttle + rate * dt)
            phase = "坡道直接起步补油"
        return self._output(self.hill_throttle, dt, phase, immediate=True)

    def _hill_base(self, gravity):
        # 只抵消坡阻、低速阻力和保留的轻刹，第一脚与帧长无关。
        cfg = self.hill_start
        balance = gravity + 0.15 + cfg.reserve_brake * self.initial_brake_gain
        return clamp(balance / self.initial_throttle_gain, 0.009, cfg.initial_throttle_max)

    def _hill_hold(self, base, speed):
        """前移时只算一次。起步很慢或靠额外补油才移动时，给弱动力车辆保留扭矩。"""
        hold = self.hill_start.hold_ratio * base
        # 微溜补油会暂时抬高踏板。只有实速仍低，或起步开度超出坡度估计一半时才保留额外动力。
        if speed < 0.20 or self.hill_throttle > 1.50 * base:
            hold = max(hold, 0.82 * self.hill_throttle)
        if self.traction_retry:
            # 重试时已经证明原开度带不动车。不要因为速度刚过 0.20 就突然减半。
            # 若尚有较大制动就已前移，说明驱动力偏强，仍按实际起步开度收油。
            if self.hill_brake <= self.HILL_DRIFT_BRAKE and self.filtered_accel < 2.5:
                hold = max(hold, min(self.hill_start.recovery_hold, 1.12 * base),
                           0.78 * self.hill_throttle)
        return min(hold, self.hill_throttle)

    def _begin_hill_roll(self, t, speed, hold):
        """松刹结束时接续实发踏板和速度，同一次坡起的加速保护继续计时。"""
        self.pedal = self.hill_throttle
        self.hill_roll_request = hold
        self.hill_response.clear()
        self.climb_echo = None
        self.hill_roll_origin = t, speed
        self.hill_roll_peak = speed
        self.hill_ramping = False
        self.hill_stable_s = 0.0
        self.hill_peak_gain = self.hill_catch_brake = 0.0
        self.hill_catch_armed = False
        self.hill_catch_until = -math.inf
        if not self.resume_uphill:
            self.hill_last_surge = self.hill_last_fast = -math.inf
        self.hill_blending = False

    def _climb_throttle(self, speed, gravity, target, dt):
        """按短窗提速趋势调油，用两轮牵引的实际峰值约束下一次补油。"""
        cfg, now = self.hill_start, self.last.t
        echo = self.last.throttle_echo
        drag = gravity + 0.15 + 0.065 * max(0.0, speed)
        window = self.hill_response
        # 一次牵引脉冲约 0.67 s。单帧外推用于提前收油，不反复重置补油计时。
        gain = 0.0
        if (echo is not None and 0.005 <= echo <= self.HILL_THROTTLE_MAX
                and not self.last.brake_echo and self.speed_rate > 1.5 and dt <= 0.10):
            # 回显也可能比轮端快一帧。增油时避免把上一帧的车速变化归给更大的新开度。
            previous = self.climb_echo
            applied = min(echo, previous) if previous is not None and previous >= 0.005 else echo
            gain = (self.speed_rate + drag) / applied
        self.climb_echo = echo
        window.append((now, speed, gain, self.hill_frame_gain))
        # 保留两轮峰值，避免上一波刚离开窗口，控制器就在下一波之前把油门补满。
        while now - window[0][0] > 2 * cfg.stall_window_s:
            window.popleft()
        start, v0, _, _ = next(row for row in window if now - row[0] <= cfg.stall_window_s)
        # 抗坡开度只参考近期无刹且回显稳定的样本。旧强牵引不能一直压住后续弱动力。
        measured_peak = max(row[3] for row in window)
        if measured_peak > 0.0:
            self.hill_peak_gain = measured_peak
            self.release_surge = False
        elif now - self.hill_last_surge >= cfg.stall_window_s:
            self.hill_peak_gain = 0.0
        elapsed = now - start
        trend = (speed - v0) / elapsed if elapsed > 0.20 else self.filtered_accel
        peak_gain = max(row[2] for row in window)
        step = min(0.05, dt)
        headroom = target - max(speed, self.filtered_speed) - 0.25 * max(0.0, self.filtered_accel)
        desired = clamp(1.25 * headroom, 0.0, cfg.launch_accel_mps2)
        # 达到目标加速度后停止追加。回显落后时限制在途增量，避免持续累加。
        rate = clamp((desired - trend) / (0.85 * self.throttle_gain),
                     -cfg.free_trim_per_s, cfg.launch_rise_per_s)
        ceiling = self.HILL_THROTTLE_MAX
        if peak_gain > 0.0:
            ceiling = min(ceiling, (drag + 4.35) / peak_gain)
        if self.has_throttle_echo:
            pending = self.pedal - (echo or 0.0)
            if pending >= 0.0015:
                rate = min(rate, 0.0)
        if self.hill_accel_guard or now - self.hill_last_surge < cfg.traction_delay_s:
            # 高增益时先卸掉已经过量的开度。预测触发但实测峰值仍低时只暂停补油。
            rate = min(rate, 0.0)
            if (self.speed_rate >= self.HILL_ACCEL_GUARD_MPS2 and trend > desired) or elapsed < 0.20:
                ceiling = min(ceiling, max(0.0, self.pedal - cfg.trim_per_s * step))
        elif self.speed_rate > 2.4 or self.filtered_accel > desired + 0.45:
            rate = min(rate, 0.0)
        # 长延迟下连续几帧读到的仍是旧油门的效果。保留抗坡动力，避免先收到零
        # 再被速度环猛补。仅用持续且踏板稳定的实测牵引修正交接时的初始增益。
        # 仅取最近一段连续无刹牵引，避免起步前的零回显阻止高增益提前传给速度环。
        steady_gain = min(row[2] for row in window if now - row[0] <= 0.14)
        if (elapsed >= 0.10 and steady_gain > self.throttle_gain and echo is not None
                and (abs(echo - self.pedal) < 0.003 or self.speed_rate >= self.HILL_ACCEL_GUARD_MPS2)):
            self.throttle_gain = min(steady_gain, 2.5 * self.initial_throttle_gain)
        floor = (drag + 0.50 * desired) / max(self.throttle_gain, peak_gain)
        if self.traction_retry:
            # 一次外推告警只减掉过量部分。尚无稳定无刹样本时，优先保留克服坡阻的力。
            reserve = (gravity + 0.80) / self.initial_throttle_gain
            if self.hill_peak_gain == 0.0 and speed < self.LOW_SPEED_NO_BRAKE_MPS:
                if self.speed_rate < -1.0 or (0.0 <= speed < 0.25 and trend < 0.0):
                    ceiling = min(ceiling, reserve)
                # 重启时轮端还可能响应原先的带刹油门。保留反馈，先限制追加斜率。
                rate = min(rate, cfg.launch_rise_per_s * 0.25)
            if not self.release_surge and self.hill_peak_gain <= 2 * self.initial_throttle_gain:
                floor = max(floor, min(cfg.recovery_hold, (drag + 0.55 * desired) / self.initial_throttle_gain))
            # 实测强牵引突发才收至保守开度。确认无刹峰值后立刻据实反馈，
            # 不等车速超过某一门槛，也不因单个加速度尖峰重启整段等待。
            if self.release_surge and self.hill_peak_gain == 0.0:
                if now - self.hill_last_surge < 0.55:
                    return min(self.pedal, cfg.hold_ratio * self._hill_base(gravity))
                self.release_surge = False
            if (self.hill_peak_gain > 1.50 * self.initial_throttle_gain and
                    now - self.hill_last_surge < cfg.stall_window_s and speed < cfg.ramp_speed_mps):
                # 低速动力间歇时，按实际峰值留加速度余量，避开下一波恢复时的冲击。
                safe = (gravity + 0.15 + self.HILL_PEAK_MARGIN_MPS2) / self.hill_peak_gain
                if now - self.hill_roll_origin[0] <= 3 * cfg.stall_window_s:
                    # 破静摩擦后的前几波峰值会逐次抬高。确认动力范围后只使用实测峰值。
                    safe = min(safe, 1.16 * cfg.hold_ratio * self._hill_base(gravity))
                    # 只在弱牵引且还没有足够速度抵过一次动力空窗时暂缓收油。
                    # 一旦已有惯性，提前收至下一波牵引的上限，不再用抗坡保底抬高它。
                    coast_speed = (gravity + 0.15) * self.ROLLBACK_TORQUE_S
                    if (self.hill_peak_gain < 2 * self.initial_throttle_gain
                            and self.hill_roll_peak < coast_speed and not self.hill_accel_guard):
                        safe = min(self.pedal, (drag + 0.5 * desired) / self.initial_throttle_gain)
                if self.hill_accel_guard or self.speed_rate > 2.4:
                    safe = min(self.pedal, safe)
                return min(safe, self.pedal + cfg.launch_rise_per_s * step)
        request = min(ceiling, self.pedal + rate * step)
        return max(min(floor, self.pedal), self.pedal - cfg.free_trim_per_s * step, request)

    def _hill_roll(self, speed, gravity, target, dt):
        """坡后正常提速按反馈控制。松刹初期和独立泊车保留各自的低速控制。"""
        cfg = self.hill_start
        now = self.last.t
        start_t, start_speed = self.hill_roll_origin
        self.hill_roll_peak = max(self.hill_roll_peak, speed)
        if self.adaptive_launch:
            request = self._climb_throttle(speed, gravity, target, dt)
            self.target = min(target, max(speed, self.filtered_speed))
            self.hill_roll_request = request
            phase = "坡道加速预保护" if self.hill_accel_guard else "坡道动态提速"
            output = self._output(request, dt, phase, throttle_slew=cfg.launch_rise_per_s,
                                  brake_slew=cfg.free_trim_per_s)
            if self.traction_retry and self.hill_peak_gain > 0.0:
                return self._guard_traction_loss(output, gravity, cfg.hold_ratio * self._hill_base(gravity), dt)
            return output
        if min(speed, self.filtered_speed) >= cfg.ramp_speed_mps:
            self.hill_ramping = True

        phase = "坡道定油门维持"
        # 冲高后留出一个观察窗，避免间歇牵引期间下一帧就继续加油。
        may_increase = now - self.hill_last_surge > cfg.stall_window_s
        if self.speed_rate > 4.0 and self.last.speed > 0.15:
            self.hill_last_fast = now
        hold = cfg.hold_ratio * self._hill_base(gravity)
        if self.hill_accel_guard:
            # 破静摩擦的重试开度不能一直带到下一次牵引恢复。
            self.hill_roll_request = min(self.hill_roll_request, self.pedal, hold)
            phase = "坡道加速预保护"
        elif self.speed_rate > 4.25 and self.last.speed > 0.15:
            # 保护只取消补油或收油，不用低通加速度作触发前提，不叠加制动。
            self.hill_last_surge = now
            self.hill_roll_request = min(self.hill_roll_request, self.pedal)
            if self.speed_rate > 4.5:
                floor = 0.80 * cfg.hold_ratio * self._hill_base(gravity)
                self.hill_roll_request = min(self.hill_roll_request, max(floor, self.pedal - 0.008 * dt))
            phase = "坡道加速保护"
        elif self.hill_ramping:
            if may_increase:
                self.hill_roll_request += cfg.ramp_per_s * dt
                phase = "坡道匀增油门"
        elif (now - start_t >= 0.35 and start_speed >= 0.30 and max(self.last.speed, self.filtered_speed) < 0.24
              and self.speed_rate < 2.75 and may_increase):
            # 接近停住时补偿坡阻。近期已出现快速提速时只允许小步补油，正在快速恢复时不补。
            recovery = (gravity + 0.30) / self.initial_throttle_gain
            if now - self.hill_last_fast <= cfg.stall_window_s:
                recovery = self.hill_roll_request + cfg.stall_step
            self.hill_roll_request = max(self.hill_roll_request, recovery)
            self.hill_roll_origin = now, self.filtered_speed
            phase = "坡道防停滞"
        elif now - start_t >= cfg.stall_window_s:
            # 比较相邻窗口的最高车速。若整窗仍低于约 2 km/h，下一次掉速可能再次停住。
            if self.hill_roll_peak < max(0.55, start_speed + 0.10) and may_increase:
                self.hill_roll_request += cfg.stall_step
                phase = "坡道停滞补油"
            self.hill_roll_origin = now, self.hill_roll_peak
            self.hill_roll_peak = 0.0

        self.hill_roll_request = min(self.hill_roll_request, self.HILL_THROTTLE_MAX)
        self.target = min(target, max(speed, self.filtered_speed))
        rise = cfg.ramp_per_s if self.hill_ramping else 0.024
        return self._output(self.hill_roll_request, dt, phase, throttle_slew=rise,
                            brake_slew=cfg.free_trim_per_s)

    def _guard_traction_loss(self, output, gravity, base_hold, dt):
        """带刹重启后牵引间歇中断时，短时抵住坡阻。每次实测提速最多介入一次。"""
        now, v = self.last.t, self.last.signed_speed
        # 只在维持油门的峰值牵引不足以覆盖约三倍坡阻时考虑防溜。
        # 牵引足够或只是短时速度起伏时，保持原踏板，不跟着单帧速度反复补压。
        weak = self.hill_peak_gain * base_hold < 3.0 * (gravity + 0.15)
        if v > 0.12 and self.speed_rate > 2.0 and now - self.hill_last_surge < 0.12:
            self.hill_catch_armed = weak
        # 必须观察到连续两帧的减速都接近无牵引下滑，并且在执行延迟内将反向。
        # 单次掉速、普通缓爬或有动力的低速前移都不能触发补压。
        lost = (max(self.speed_rate, self.previous_rate) < -gravity - 0.04
                and (self.last.brake_echo is None or self.last.brake_echo <= 0.001))
        if (self.hill_catch_armed and weak and self.hill_catch_brake == 0.0 and lost
                and 0.0 <= v < (gravity + 0.15) * 0.18
                and now - self.hill_last_surge < self.hill_start.stall_window_s):
            self.hill_catch_armed = False
            self.hill_catch_until = now + self.hill_start.traction_delay_s
        if self.speed_rate > 0.10:
            self.hill_catch_until = -math.inf
        target = min(0.055, gravity / self.initial_brake_gain) if now < self.hill_catch_until else 0.0
        self.hill_catch_brake += clamp(target - self.hill_catch_brake, -0.65 * dt, 0.65 * dt)
        if self.hill_catch_brake > 0.0:
            self.command = Pedals(Gear.D, output.throttle, self.hill_catch_brake, "坡道牵引中断防溜")
        return self.command

    def _hill_throttle_step(self, current, target, dt, *, drifting=False):
        rise = self.HILL_THROTTLE_RISE_PER_S
        if drifting:
            rise = self.HILL_RETRY_RISE_PER_S if self.uphill_retries else self.HILL_DRIFT_RISE_PER_S
        return current + clamp(target - current, -self.HILL_THROTTLE_FALL_PER_S * dt,
                               rise * dt)

    def _hill_start(self, speed, gravity, dt):
        """第一脚由局部坡度决定，待回显确认后再松刹并按位移反馈补油。"""
        self.hill_s += dt
        base = self._hill_base(gravity)
        if self.traction_retry:
            # 第一段仍受首脚限幅，确认回显后才继续补足破静摩擦所需的动力。
            base = min(self.hill_start.initial_throttle_max, self.hill_start.recovery_throttle,
                       base + self.hill_start.retry_throttle_step)
        echo = self.last.throttle_echo
        # 仅无回显接口用时间兜底。实际回显为零时必须继续保持。
        if self.has_throttle_echo:
            loaded = echo is not None and math.isfinite(echo) and 0.90 * base <= echo <= 1.0
        else:
            loaded = self.hill_s >= 0.50
        target = base
        drifting = False
        trimming = False
        if self.hill_preload:
            # 只在实际换挡后的首次加载限速，达到基准开度后再由回显决定何时松刹。
            target = min(base, self.hill_throttle + self.hill_start.preload_per_s * dt)
            self.hill_throttle = target
            self.hill_preload = target < base
        elif self.hill_throttle == 0.0:
            # 首帧 dt 可以为零。初值不受帧长或后续补油变化率影响，且本帧保持制动。
            self.hill_throttle = base
        elif (loaded and self.hill_throttle >= 0.90 * base) or self.motion_established:
            reserve = 0.0 if self.motion_established else self.hill_start.reserve_brake
            if self.traction_retry:
                # 已回显重启开度仍在缓退，继续按原斜率卸掉余压，不能一边加油一边
                # 永久保留制动。释放后不因定位窗口刚转正又补回同一脚制动。
                loaded_retry = (echo is not None and echo >= self.hill_start.recovery_throttle
                                and self.episode_rollback_m > 0.010 and self.position_speed < -0.005)
                if loaded_retry or self.hill_brake < reserve:
                    reserve = 0.0
            release = self.hill_start.release_per_s
            if (self.resume_uphill and self.motion_established and self.last.signed_speed > 0.35
                    and self.last.t - self.hill_last_surge < 0.30 and self.speed_rate < 2.0
                    and self.hill_brake <= 0.025):
                # 已向前运动且提速回落，用较短的尾段卸掉余压，避免收油后刹车仍拖住车。
                release = max(release, 0.36)
            self.hill_brake = max(reserve, self.hill_brake - release * dt)
            drifting = (not self.motion_established and self.episode_rollback_m >= 0.003
                        and self.position_speed < -0.005 and self.body_direction <= 0)
            if self.motion_established:
                # 车身确认前移就同步收油松刹，不等加速度反馈。锁存维持值，避免逐帧连乘。
                if not self.hill_roll_request:
                    self.hill_roll_request = self._hill_hold(base, speed)
                target = self.hill_roll_request
                trimming = True
            elif (self.traction_retry and self.hill_throttle < self.hill_start.recovery_throttle
                  and self.hill_brake <= self.HILL_DRIFT_BRAKE and self.position_speed < 0.055
                  and (echo is None or echo >= 0.90 * self.hill_throttle)):
                target = self.hill_start.recovery_throttle
            elif self.hill_brake <= self.hill_start.reserve_brake or drifting:
                target = max(base, self.hill_throttle)
                if (self.body_direction <= 0 and self.position_speed < 0.055
                        and (echo is None or echo >= 0.90 * self.hill_throttle)):
                    # 已测到反向位移时提早补油，仍要等上一脚生效，避免执行延迟让踏板越积越大。
                    if drifting and target < self.HILL_DRIFT_THROTTLE_MAX:
                        # 还在松刹时先限制额外扭矩，避免减刹和补油同时越过静摩擦。
                        target = (base + self.HILL_DRIFT_TRIM if self.hill_brake > self.HILL_DRIFT_BRAKE
                                  else self.HILL_DRIFT_THROTTLE_MAX)
                    elif self.hill_brake <= self.hill_start.reserve_brake:
                        target = min(self.HILL_THROTTLE_MAX, target + self.HILL_PROBE_PER_S * dt)
        elif self.hill_brake < self.HILL_HOLD_BRAKE and self.motion_speed < 0.02:
            # 松刹中途动力回显丢失且仍在原地，先恢复制动，不能靠计时继续松刹。
            self.hill_brake = self.HILL_HOLD_BRAKE
        if self.uphill_retries and not self.motion_established and self.hill_brake > self.hill_start.reserve_brake:
            # 刚补过制动时，轮端可能还没有响应上一脚油门。松到保留制动前不再堆积扭矩。
            target = min(target, base + self.HILL_RETRY_TRIM)
        if self.hill_accel_guard:
            # 即使定位低通尚差一帧才确认前移，也不能在快速提速时继续补油。
            self.release_surge |= self.speed_rate >= self.HILL_ACCEL_GUARD_MPS2
            if self.adaptive_launch and not self.release_surge:
                # 只是短时外推超限时按斜率退一小步，不锁定很低的维持油门。
                limit = max(self._direct_throttle(gravity), self.hill_throttle - self.hill_start.trim_per_s * dt)
            else:
                limit = self.hill_start.hold_ratio * self._hill_base(gravity)
            self.hill_roll_request = min(self.hill_throttle, limit)
            target = self.hill_roll_request
            trimming = True
        if trimming:
            self.hill_throttle = max(target, self.hill_throttle - self.hill_start.trim_per_s * dt)
        else:
            self.hill_throttle = self._hill_throttle_step(self.hill_throttle, target, dt, drifting=drifting)
        # 若中途收到停车请求，从当前已发制动接续，不继承松刹前的旧值。
        self.pedal = -self.hill_brake
        phase = "坡道同步收油松刹" if trimming else "坡道起步叠加"
        if self.hill_preload:
            phase = "坡道带刹渐增油门"
        if self.traction_retry and not self.motion_established:
            phase = "坡道防溜带刹重启"
        if self.hill_accel_guard:
            phase = "坡道松刹加速预保护"
        if self.motion_established and self.hill_brake <= 1e-6:
            self.hill_active = False
            self.hill_brake = 0.0
            # 跨过模式切换的 0.30 s 滞回，首帧就由已建立的驱动力继续跟踪。
            self.mode, self.mode_s = 1, 0.0
            self.target = max(0.10, self.filtered_speed, speed)
            self._begin_hill_roll(self.last.t, speed, self.hill_roll_request)
            self.applied_sign, self.applied_s = 1, 0.0
            if self.pedal > base + 0.004:
                # 弱动力时用实际起步油门初始化速度环，避免一接管就把油门降回标称值。
                self.throttle_gain = clamp((gravity + 1.25) / self.pedal,
                                           0.53 * self.initial_throttle_gain, self.initial_throttle_gain)
            phase = "坡道起步叠加完成"
        self.command = Pedals(self.requested_gear, self.hill_throttle, self.hill_brake, phase)
        return self.command

    def _select_mode(self, effort, dt):
        # 跨过较宽的进入门限才换侧；穿过零位时保持当前模式，避免噪声触发翻转。
        if self.mode_s >= 0.30:
            if effort >= 0.34 and self.mode != 1:
                self.mode, self.mode_s = 1, 0.0
            elif effort <= -0.34 and self.mode != -1:
                self.mode, self.mode_s = -1, 0.0
        self.mode_s += dt

    def _learn_gain(self, gravity, drag, speed, dt):
        if self.applied_s < 0.35 or speed < 0.28 or abs(self.pedal) < 0.002 or dt == 0.0:
            return
        applied = self.pedal
        if applied > 0. and self.requested_gear is Gear.D and gravity > 0.70 and self.has_throttle_echo:
            echo = self.last.throttle_echo
            if echo is None or not math.isfinite(echo) or abs(echo - applied) > 0.001:
                return
            applied = echo
        estimate = (self.filtered_accel + gravity + drag) / applied
        if (self.resume_uphill and self.hill_roll_origin is not None
                and applied > 0.0
                and self.has_throttle_echo and self.position_speed > 0.40
                and abs(self.raw_accel - self.filtered_accel) < 0.60
                and 0.0 < self.raw_accel < 4.0):
            # 仅在实车已前移、回显与指令吻合、加速度平稳时加快学习。
            value = clamp(estimate, 0.5 * self.initial_throttle_gain, 2.5 * self.initial_throttle_gain)
            self.throttle_gain += -math.expm1(-dt / 0.25) * (value - self.throttle_gain)
            return
        label = "throttle_gain" if self.pedal > 0 else "brake_gain"
        gain = getattr(self, label)
        if estimate <= 0 or not 0.50 * gain <= estimate <= 2.0 * gain:
            return
        initial = getattr(self, "initial_" + label)
        value = gain + (estimate - gain) * min(0.35 * dt, 1.0)
        setattr(self, label, clamp(value, 0.45 * initial, 2.5 * initial))

    def _stop(self, gravity, holding_effort, speed, dt, final_parking=False):
        self.hill_roll_origin = None
        self.target = self.integral = 0.0
        desired_decel = 1.85
        effort = clamp(desired_decel - gravity, 0.0, 5.0)
        if gravity > 0.4 and speed < 0.65:
            # 上坡低速时，利用重力减速的同时提前建立一部分防溜制动。
            effort = max(effort, min(1.7, holding_effort) * clamp((0.65 - speed) / 0.53, 0.0, 1.0))
        if speed <= 0.12:
            blend = clamp(1.0 - speed / 0.12, 0.0, 1.0)
            effort += blend * (holding_effort - effort)
        brake = effort / self.brake_gain
        self.stop_elapsed += dt
        if speed > 0.10 and self.stop_elapsed >= (0.12 if gravity < -0.35 else 0.08):
            # 目标为 0 时按实测减速度闭环补压。前馈按“上坡重力会帮助减速”
            # 计算，但 D 挡低速残余扭矩/蠕行、踏板滞后都可能让车在停车
            # 末段反而加速；只靠随速度调度的前馈会在此时把制动目标放掉。
            error = clamp(desired_decel + self.filtered_accel, -2.5, 4.0)
            if gravity < -0.35:
                # 倒车下坡：重力本身在加速，沿用原来的小步长补偿。
                self.stop_brake_trim = clamp(self.stop_brake_trim + 0.035 * error * dt,
                                             -0.025, 0.08)
                brake = clamp(brake + self.stop_brake_trim + 0.015 * error, 0.0, 0.20)
            else:
                # 上坡/平路：减速度不足时逐步建立补压，恢复减速后再回退。
                # 积分只负责补偿持续性偏差（如 D 挡残余扭矩），比例项负责
                # 快速响应；两者都受变化率限制，避免停在零速前反向超调。
                if error > 0.15:
                    self.stop_brake_trim = clamp(
                        self.stop_brake_trim + (0.08 + 0.06 * error) * dt, 0.0, 0.20)
                elif error < -0.30:
                    self.stop_brake_trim = max(0.0, self.stop_brake_trim - 0.20 * dt)
                brake = clamp(brake + self.stop_brake_trim + 0.006 * error, 0.0, 0.26)
        if final_parking and self.last.speed <= 0.15:
            # 在接近零速前压低制动，避免定位速度滤波的滞后让补压持续到停住。
            balance = (abs(gravity) + 0.35) / self.brake_gain
            brake = min(self.PARK_BRAKE_LIMIT, max(brake, balance))
        elif ((gravity > 0.4 and abs(speed) < 0.35)
              or (self.stop_elapsed >= self.SHIFT_QUIET_S and self.motion_speed < self.SHIFT_SPEED_MPS)):
            brake = max(brake, self._holding_brake(holding_effort, 0.06, dt))
        # 停车过程中若实测仍在加速，快速建立制动；正常减速时保持原来的
        # 缓变率，避免在接近零速时产生负向加速度尖峰。
        urgent = self.filtered_accel > 0.30 and speed > 0.10
        return self._brake_output(brake, dt, "停车制动", urgent=urgent)

    def _holding_brake(self, effort, minimum, dt):
        # 减速阶段与保持阶段分开补压。停稳后保留已建立的压力，防止反复泄压再补压。
        base = max(minimum, effort / self.brake_gain)
        if self.motion_speed > 0.012 and self.motion_decel < 0.35:
            self.hold_trim += 0.22 * dt
        brake = min(0.85, base + self.hold_trim)
        self.hold_trim = max(0.0, brake - base)
        return max(brake, -self.pedal) if self.full_hold else brake

    def _brake_output(self, brake, dt, phase, held_s=0.0, urgent=False):
        if self.motion_speed > self.PARK_SHIFT_SPEED_MPS and self.motion_decel > 3.0:
            brake = min(brake, max(0.0, -self.pedal - 0.30 * dt))
        slew = (0.95 if urgent
                else 0.55 if self.motion_speed < 0.18 and self.motion_decel < 1.4
                else 0.32)
        return self._output(-brake, dt, phase, held_s, brake_slew=slew)

    def _hold_brake(self, effort, dt, phase, minimum=0.06, immediate=False):
        brake = self._holding_brake(effort, minimum, dt)
        if immediate and self.motion_speed <= self.PARK_SHIFT_SPEED_MPS:
            return self._output(-brake, dt, phase, immediate=True)
        return self._brake_output(brake, dt, phase)

    def _hold(self, state, dt, urgent=False):
        if self.fault and not self.park_latched:
            if self.park_quiet_s >= self.SHIFT_QUIET_S:
                self.requested_gear = Gear.P
                self.park_latched = True
            else:
                # 锁止后直接压到最大制动；坡度保持补压只作用在正常保持，避免低踏板区长期粘滑。
                return self._output(-1.0, dt, self.fault, brake_slew=3.0 if urgent else 2.0)
        held_s = 0.0
        if (state.gear is Gear.P and state.speed <= 0.005 and abs(self.raw_accel) <= 0.03
                and not self.fault):
            if self.park_time is None or math.dist((state.x, state.y, state.z), self.park_position) > 0.01:
                self.park_time = state.t
                self.park_position = (state.x, state.y, state.z)
            held_s = state.t - self.park_time
        else:
            self.park_time = self.park_position = None
        if self.fault:
            return self._output(-1.0, dt, self.fault)
        return self._output(0.0, dt, "驻车保持", held_s, immediate=True)

    def _output(self, target, dt, phase, held_s=0.0, throttle_slew=0.09, immediate=False,
                brake_slew=0.65):
        target = clamp(target, -1.0, 1.0)
        if immediate:
            applied = target
        elif self.pedal * target < 0.0:
            if self.pedal > 0.0:
                # 油门切制动：先把油门立即归零。坡上低速停车时若按变化率
                # 慢慢减油门，残余扭矩会继续把车推着加速，随后还要跨过
                # 零位才能建立制动，正好错过停车窗口。
                applied = 0.0
            else:
                target = 0.0
                applied = self.pedal + clamp(target - self.pedal, -1.8 * dt, 1.8 * dt)
        else:
            rate = brake_slew if target <= self.pedal else 1.8 if self.pedal < 0 else throttle_slew
            applied = self.pedal + clamp(target - self.pedal, -rate * dt, rate * dt)
        if self.low_speed_no_brake and applied < 0.0:
            applied = 0.0
        if self.last.gear is Gear.P and self.requested_gear is Gear.P:
            applied = 0.0
        elif self.last.speed <= 0.10:
            applied = max(-0.10, applied)
        sign = (applied > 1e-8) - (applied < -1e-8)
        stable = sign == self.applied_sign and abs(applied - self.pedal) < 0.0008
        self.applied_s = self.applied_s + dt if stable else 0.0
        self.applied_sign, self.pedal = sign, applied
        self.command = Pedals(self.requested_gear, max(0.0, applied), max(0.0, -applied), phase, held_s)
        return self.command
