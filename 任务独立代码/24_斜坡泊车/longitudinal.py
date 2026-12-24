"""坡道纵向控制。坐标用米，速度用 m/s，时间取仿真时钟。"""

import math
from dataclasses import dataclass
from enum import Enum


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
    # 接口按车头投影的带符号回显。控制方向由连续定位确认。
    signed_speed: float
    speed: float
    gear: Gear


@dataclass(frozen=True)
class Pedals:
    gear: Gear
    throttle: float = 0.0
    brake: float = 0.0
    phase: str = ""
    held_s: float = 0.0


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
    GEAR_SETTLE_S = 0.16
    HOLD_TIME_S = 5.0
    ROLLBACK_LIMIT_M = 0.05
    MAX_FRAME_S = 0.5

    def __init__(self, gradient: tuple[float, float], throttle_gain=160.0, brake_gain=40.0):
        if not all(math.isfinite(gain) and gain > 0 for gain in (throttle_gain, brake_gain)):
            raise ValueError("踏板增益必须为正数")
        self.grade = GradeEstimator(gradient)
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
        self.motion_decel = 0.0
        self.position_speed = self.position_accel = 0.0
        self.park_quiet_s = 0.0
        self.quiet_s = self.in_gear_s = self.shift_wait_s = 0.0
        self.requested_gear = None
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
        self.hill_s = self.hill_throttle = self.hill_brake = 0.0
        self.full_hold = False
        self.rollback_m = self.max_rollback_m = 0.0
        self.rollback_s = 0.0
        self.fault = None

    def update(self, state: Sample, target_speed: float, gear: Gear, assist_uphill=False,
               full_hold=False) -> Pedals:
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
        self.full_hold = full_hold
        if self.requested_gear is None:
            self.requested_gear = state.gear
            self.direction = -1 if state.gear is Gear.R else 1
            self.pedal = -0.10
        forward_speed = self._observe_motion(state, dt)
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
        uphill_assist = assist_uphill and gravity > 0.70
        if previous is not None and not self.park_latched and state.gear in (Gear.D, Gear.R):
            ds = self.direction * ((state.x - previous.x) * math.cos(state.yaw)
                                  + (state.y - previous.y) * math.sin(state.yaw))
            self.rollback_m = max(0.0, self.rollback_m - ds)
            self.max_rollback_m = max(self.max_rollback_m, self.rollback_m)

        if self.park_latched or self.fault:
            return self._hold(state, holding_effort, dt, urgent=uphill_assist)

        moving_requested = target_speed > 0.0 and gear is not Gear.P
        if not moving_requested:
            self.uphill_retries = 0
        elif uphill_assist and self.uphill_retries and self.rollback_m >= 0.7 * self.ROLLBACK_LIMIT_M:
            # 重新制动等候停稳期间，累计的反向位移仍受同一保护门限约束。
            self.fault = "检测到反向溜车，锁定制动"
            return self._hold(state, holding_effort, dt, urgent=True)
        if not moving_requested or self.requested_gear is not gear:
            self.stopping = True
            self.hill_active = False
        if self.stopping:
            quiet_s = self.park_quiet_s if gear is Gear.P else self.quiet_s
            if quiet_s < self.SHIFT_QUIET_S:
                if uphill_assist and self.uphill_retries:
                    return self._hold_brake(holding_effort, dt, "坡道起步重新保持", 0.060,
                                            immediate=state.speed <= 0.25)
                return self._stop(gravity, holding_effort, forward_speed, dt)
            if self.requested_gear is not gear:
                self._request_gear(gear, state)
                gravity = 9.81 * math.sin(self.grade_rad)
                uphill_assist = assist_uphill and gravity > 0.70
            if not moving_requested:
                if gear is Gear.P:
                    self.park_latched = True
                    return self._hold(state, holding_effort, dt)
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
                return self._hold(state, holding_effort, dt)
            if self.in_gear_s < self.GEAR_SETTLE_S or (uphill_assist and self.quiet_s < self.SHIFT_QUIET_S):
                return self._hold_brake(holding_effort, dt, "制动确认挡位", 0.085 if uphill_assist else 0.06)
            self.started = True
            self.launch_origin = state.x, state.y

        # 小幅慢速溜车按位移触发，速度持续反向时仍须有实际位移印证。
        self.rollback_s = self.rollback_s + dt if self.filtered_speed < -0.10 else 0.0
        if self.rollback_m >= 0.7 * self.ROLLBACK_LIMIT_M or (self.rollback_m >= 0.012 and self.rollback_s >= 0.19):
            self.fault = "检测到反向溜车，锁定制动"
        elif state.gear is not gear:
            self.fault = "行驶中挡位异常，锁定制动"
        if self.fault:
            return self._hold(state, holding_effort, dt, urgent=uphill_assist)
        if uphill_assist and not self.motion_established and self.uphill_retries == 0 and self.rollback_m >= 0.012:
            # 在反向位移继续扩大前先恢复制动，停稳后以稍高的起步油门试一次。
            self.uphill_retries = 1
            self.stopping = True
            self.quiet_s = self.in_gear_s = self.shift_wait_s = self.rollback_s = 0.0
            return self._hold_brake(holding_effort, dt, "坡道起步重新保持", 0.060, immediate=state.speed <= 0.25)

        ox, oy = self.launch_origin
        advance = self.direction * ((state.x - ox) * math.cos(state.yaw) + (state.y - oy) * math.sin(state.yaw))
        return self._follow(forward_speed, gravity, target_speed, advance, dt, uphill_assist)

    def _observe_motion(self, state, dt):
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
        if dt > 0.0:
            self.raw_accel = self.direction * (signed_speed - self.body_speed) / dt
        self.body_speed = signed_speed
        return self.direction * signed_speed

    def _request_gear(self, gear, state):
        self.requested_gear = gear
        if gear is not Gear.P:
            self.direction = -1 if gear is Gear.R else 1
        self.grade_rad = self.grade.update(state, self.direction)
        self.in_gear_s = self.shift_wait_s = 0.0
        self.rollback_s = self.rollback_m = 0.0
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

    def _follow(self, speed, gravity, target, advance, dt, uphill_assist):
        # 低速修正不能等走完固定 1.5 cm 才退出起步：那会把 0.16 m/s 的修正推到 0.8 m/s。
        # 倒车/巡航等较高目标仍保留原来的起步判据，避免改变已验证的倒车轨迹。
        establish_speed = 0.105 if target >= 0.40 else clamp(0.8 * target, 0.08, 0.16)
        establish_distance = 0.015 if target >= 0.40 else 0.006
        self.motion_established = self.motion_established or (
            advance >= establish_distance and self.filtered_speed >= establish_speed)
        launch = not self.motion_established
        if (uphill_assist and launch and not self.hill_active and self.requested_gear is Gear.D
                and abs(speed) < 0.08 and self.pedal < -0.005):
            # 坡上起步先保留制动，同时缓慢建立油门；油门足以抵消重力后再松刹车。
            self.hill_active = True
            self.hill_s = 0.0
            self.hill_brake = max(0.05, -self.pedal)
            self.hill_throttle = 0.0
        if self.hill_active:
            return self._hill_start(speed, gravity, dt)
        rise = max(self.target, min(0.21, target)) if launch else self.target + 0.60 * dt
        if not launch and self.target < 1.20 and self.target < speed < target:
            # 脱离静摩擦后将起步斜坡抬到实速，防止刚起步就因内部目标滞后而切刹车。
            rise = max(rise, speed)
        self.target = min(target, rise)
        error = self.target - self.filtered_speed
        if not launch and abs(error) > 0.035:
            self.integral = clamp(self.integral + 0.52 * error * dt, -0.75, 0.75)
        desired = clamp(1.90 * error + self.integral, -1.9, 0.95)
        if launch:
            self.launch_bias = min(0.42, self.launch_bias + 0.18 * dt)
            desired = clamp(desired + 0.25 + self.launch_bias, 0.30, 0.90)
        drag = 0.15 + 0.065 * max(0.0, speed)
        if not launch:
            self._learn_gain(gravity, drag, speed, dt)
        effort = desired + gravity + drag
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
        if self.mode > 0:
            target_pedal = clamp(effort / self.throttle_gain, 0.0, 0.12)
            if uphill_assist:
                gain = min(self.throttle_gain, 1.10 * self.initial_throttle_gain)
                self.uphill_stall_s = self.uphill_stall_s + dt if abs(speed) < 0.075 else 0.0
                # 强起步油门只用于破静摩擦和防后溜；车一旦真正移动就交给速度环。
                breakaway = launch and abs(speed) < 0.6 * establish_speed
                if breakaway or self.uphill_stall_s >= 0.25:
                    reserve = 2.45 + 0.55 * self.uphill_retries
                    minimum = (gravity + reserve) / gain
                    self.uphill_launch_pedal = min(0.028, max(minimum, self.uphill_launch_pedal + 0.007 * dt))
                else:
                    rolling_floor = (gravity + 0.75) / gain if speed < target - 0.035 else 0.0
                    self.uphill_launch_pedal = clamp(max(rolling_floor, self.uphill_launch_pedal - 0.20 * dt),
                                                    0.0, 0.028)
                    if speed > target + 0.05:
                        self.uphill_launch_pedal = 0.0
                target_pedal = max(target_pedal, self.uphill_launch_pedal)
            if self.raw_accel > 3.8 and speed > 0.15 and advance >= 0.015:
                target_pedal = min(target_pedal, max(0.0, self.pedal * 0.70))
        elif self.mode < 0:
            target_pedal = clamp(effort / self.brake_gain, -0.20, 0.0)
        else:
            target_pedal = 0.0
        if uphill_assist and launch and self.pedal < 0.0 and target_pedal > 0.0:
            # 挡位与静止均已确认。同一帧撤除制动并发出限幅油门，省去坡上无踏板帧。
            return self._output(min(target_pedal, 0.028), dt, "坡道制动切换驱动", immediate=True)
        phase = "起步油门探测" if launch and self.launch_probe > 0.0 else "坡道起步" if launch else "速度跟踪"
        if soft_launch:
            if self.raw_accel >= 2.4 and speed >= 0.12:
                target_pedal = min(max(0.0, target_pedal), max(0.0, self.pedal) * 0.70)
                return self._output(target_pedal, dt, phase, immediate=True)
            return self._output(target_pedal, dt, phase, throttle_slew=0.035)
        return self._output(target_pedal, dt, phase, throttle_slew=0.65 if launch else 0.09)

    def _hill_start(self, speed, gravity, dt):
        """坡道起步叠加控制：制动保持，油门爬升，车辆开始前移后逐步松刹。"""
        self.hill_s += dt
        brake_force = self.hill_brake * self.brake_gain
        balance = (gravity + brake_force + 0.35) / max(self.throttle_gain, 1e-6)
        target = clamp(max(balance, 0.020), 0.0, 0.055)
        self.hill_throttle = min(target, self.hill_throttle + 0.12 * dt)
        if self.hill_s >= 0.10 and speed >= -0.02:
            release = 0.45 if speed > 0.04 else 0.25
            self.hill_brake = max(0.0, self.hill_brake - release * dt)
        if speed < -0.04 or self.rollback_m > 0.02:
            self.hill_brake = min(0.22, self.hill_brake + 0.30 * dt)
        if self.hill_s > 2.0:
            target = min(0.060, target + 0.015 * dt)
            self.hill_throttle = min(target, self.hill_throttle + 0.015 * dt)
        if self.hill_brake <= 1e-3 and (speed > 0.02 or self.hill_s >= 1.0):
            self.hill_active = False
            self.pedal = self.hill_throttle
            self.applied_sign = 1
            self.applied_s = 0.0
            self.command = Pedals(self.requested_gear, self.hill_throttle, 0.0,
                                  "坡道起步叠加完成", 0.0)
            return self.command
        brake = min(self.hill_brake, 0.10) if self.last.speed <= 0.10 else self.hill_brake
        self.command = Pedals(self.requested_gear, self.hill_throttle, brake,
                              "坡道起步叠加", 0.0)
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
        estimate = (self.filtered_accel + gravity + drag) / self.pedal
        label = "throttle_gain" if self.pedal > 0 else "brake_gain"
        gain = getattr(self, label)
        if estimate <= 0 or not 0.50 * gain <= estimate <= 2.0 * gain:
            return
        initial = getattr(self, "initial_" + label)
        value = gain + (estimate - gain) * min(0.35 * dt, 1.0)
        setattr(self, label, clamp(value, 0.45 * initial, 2.5 * initial))

    def _stop(self, gravity, holding_effort, speed, dt):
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
        if gravity < -0.35 and speed > 0.12 and self.stop_elapsed >= 0.12:
            # 倒车下坡时用实测减速度补偿踏板增益偏差，避免以很小减速度滑过车位。
            error = clamp(desired_decel + self.filtered_accel, -2.5, 2.5)
            self.stop_brake_trim = clamp(self.stop_brake_trim + 0.035 * error * dt, -0.025, 0.08)
            brake = clamp(brake + self.stop_brake_trim + 0.015 * error, 0.0, 0.20)
        if ((gravity > 0.4 and abs(speed) < 0.35)
                or (self.stop_elapsed >= self.SHIFT_QUIET_S and self.motion_speed < self.SHIFT_SPEED_MPS)):
            brake = max(brake, self._holding_brake(holding_effort, 0.06, dt))
        return self._brake_output(brake, dt, "停车制动")

    def _holding_brake(self, effort, minimum, dt):
        # 减速阶段与保持阶段分开补压。停稳后保留已建立的压力，防止反复泄压再补压。
        base = max(minimum, effort / self.brake_gain)
        if self.motion_speed > 0.012 and self.motion_decel < 0.35:
            self.hold_trim += 0.22 * dt
        brake = min(0.85, base + self.hold_trim)
        self.hold_trim = max(0.0, brake - base)
        return max(brake, -self.pedal) if self.full_hold else brake

    def _brake_output(self, brake, dt, phase, held_s=0.0):
        if self.motion_speed > self.PARK_SHIFT_SPEED_MPS and self.motion_decel > 3.0:
            brake = min(brake, max(0.0, -self.pedal - 0.30 * dt))
        slew = 0.55 if self.motion_speed < 0.18 and self.motion_decel < 1.4 else 0.32
        return self._output(-brake, dt, phase, held_s, brake_slew=slew)

    def _hold_brake(self, effort, dt, phase, minimum=0.06, immediate=False):
        brake = self._holding_brake(effort, minimum, dt)
        if immediate and self.motion_speed <= self.PARK_SHIFT_SPEED_MPS:
            return self._output(-brake, dt, phase, immediate=True)
        return self._brake_output(brake, dt, phase)

    def _hold(self, state, effort, dt, urgent=False):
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
        brake = max(-self.pedal, self._holding_brake(effort, 0.06, dt))
        if state.gear is Gear.P and self.park_quiet_s >= self.SHIFT_QUIET_S:
            brake = max(brake, 0.85)
        return self._brake_output(brake, dt, "驻车保持", held_s)

    def _output(self, target, dt, phase, held_s=0.0, throttle_slew=0.09, immediate=False,
                brake_slew=0.65):
        target = clamp(target, -1.0, 1.0)
        if immediate:
            applied = target
        else:
            if self.pedal * target < 0.0:
                target = 0.0
            rate = brake_slew if target <= self.pedal else 1.8 if self.pedal < 0 else throttle_slew
            applied = self.pedal + clamp(target - self.pedal, -rate * dt, rate * dt)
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
