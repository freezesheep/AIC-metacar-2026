"""纵向踏板控制：把期望车速换算为油门/刹车，并在线适应平台踏板增益。

平台低速踏板增益可能比离线模型高上千倍，因此起步用极小油门逐级探测；
正常行驶用「上一帧踏板 → 实测加速度」估计增益，再按期望加速度换算踏板。
本模块不依赖任何场景几何，可被跟随、停车等控制复用。
"""

import math

from ...core.launch import LoadAwareStart
from ...core.parking_approach import ApproachPedalTracker


class ParallelApproachTracker(ApproachPedalTracker):
    """按位移探测静止起步；驶向摆车点时保留克服滚动阻力所需的油门。"""

    LOW_SPEED_THROTTLE_MAX = 0.0074
    ROLLING_ENTRY_MPS = 0.18
    HANDOFF_SPEED_MPS = 0.03    # 已经在走时，接近静止才退出滚动控制
    ROLLING_RISE_PER_S = 0.014
    # 静止首动后轮端动力仍有滞后。限制领先回显的开度，同时留足千分位量化余量。
    LAUNCH_ECHO_LEAD = 0.0008
    LAUNCH_RECOVERY_RISE_PER_S = 0.005
    LAUNCH_EASE_MPS2 = 1.4
    LAUNCH_RELEASE_MPS2 = 4.0
    _BRAKE_ECHO_RELEASED = 0.001
    _BRAKE_COMMAND_MAX = 0.055
    # 摆车点前仍须补行时，制动包络可能已把车速压到 1 m/s 以下。入库对正另走蠕行控制。
    RESTART_MIN_TARGET_MPS = 0.45
    LOADED_START_MAX = 0.030   # 极低速大阻力下的探测上限，不能作为第一脚油门

    def __init__(self):
        super().__init__()
        self.release_until = None
        self.limit_since = None
        self.launch_peak = 0.0
        self.gentle_launch = False

    def _new_standing_start(self):
        return LoadAwareStart(self.START_THROTTLE, self.MAX_START_THROTTLE)

    _new_restart = _new_standing_start

    def accept_launch(self, speed, throttle):
        super().accept_launch(speed, throttle)
        # 普通起步首次掉速时仍在建立驱动力，保留低速观察窗。高阻力探测后
        # 可能已经收油，用本轮最大探测量区分，避免把重载恢复误当成轻载首动。
        self.gentle_launch = (not self.restarting and not self.rolling_entry
                              and max(self.launch_peak, throttle) <= self.MAX_START_THROTTLE
                              and speed < self.LOW_SPEED_RELEASE_MPS)
        self.approach_at_speed = not self.gentle_launch and speed >= self._CREEP_SPEED_MPS

    def _stalled_limit(self, probe, seconds):
        # 仅在 D 挡、无制动、开度已回显且位移不足时调用。首次静止起步多观察一段。
        if probe.throttle < self.RESTART_PROBE_MAX:
            wait = 0.60 if self.restarting or self.rolling_entry else 1.5
            return self.RESTART_PROBE_MAX if seconds >= wait else probe.ceiling
        if seconds >= 0.8:
            # 仍由 ProgressStart 每个完整观察窗最多增加 0.0004。
            return self.LOADED_START_MAX
        return probe.ceiling

    def drive(self, target, state, elapsed_s, step_s, gear_echo, brake_echo, throttle_echo):
        speed = abs(state.speed_mps)
        if self.standing_start is not None and self.standing_start.throttle == 0.:
            self.launch_peak = 0.
        if speed >= self.LOW_SPEED_RELEASE_MPS or self.standing_start is not None:
            self.gentle_launch = False
        if (speed < self.HANDOFF_SPEED_MPS and min(target, self.speed_ceiling_mps) > 0.05
                and (gear_echo not in (None, "D") or max(brake_echo or 0., self.brake_echo) > 0.)):
            self.limit_since = self.stuck_since = None
            self.standing_start = self._new_standing_start()
            self.resync(0., speed)
            self.launch_phase = "起步等待挡位和松刹"
            return 0., 0.
        if self.release_until is not None:
            if speed >= self.HANDOFF_SPEED_MPS or min(target, self.speed_ceiling_mps) <= 0.05:
                self.release_until = None
            elif elapsed_s < self.release_until or throttle_echo is None or throttle_echo > 0.001:
                self.launch_phase = "重新起步/等待油门释放"
                return 0., 0.
            else:
                self.release_until = None
        throttle, brake = super().drive(target, state, elapsed_s, step_s, gear_echo,
                                        brake_echo, throttle_echo)
        probe = self.standing_start
        if probe is not None:
            self.launch_peak = max(self.launch_peak, throttle)
            if throttle > self.RESTART_PROBE_MAX:
                self.launch_phase = "重新起步/高阻力探测"
        if (probe is not None and throttle >= self.LOADED_START_MAX
                and self.stuck_since is not None and throttle_echo is not None
                and abs(throttle_echo - self.LOADED_START_MAX) < 1e-7):
            if self.limit_since is None:
                self.limit_since = elapsed_s
            elif elapsed_s - self.limit_since >= 1.2:
                # 不持续顶住无响应的踏板。确认卸载后从小油门重新判断。
                self.resync(0., speed)
                self.standing_start = self._new_standing_start()
                self.restarting = True
                self.limit_since = self.stuck_since = None
                self.release_until = elapsed_s + 0.60
                self.launch_phase = "重新起步/等待油门释放"
                return 0., 0.
        else:
            self.limit_since = None
        return throttle, brake

    def _rolling_request(self, target, accel_des, speed, step_s):
        pedal = super()._rolling_request(target, accel_des, speed, step_s)
        # 交接后仍在掉速时提前补偿，不等到停住后再克服静摩擦。
        if (self.approach_at_speed and self.HANDOFF_SPEED_MPS <= speed < 1.8
                and self.road_target_speed_mps > speed + 0.35 and self.accel_filtered < -0.06
                and self.rolling_frame_accel < 0.0 and accel_des > 0.0):
            self._rolling_pedal = max(self._rolling_pedal, self.pedal + self.ROLLING_RISE_PER_S * step_s)
            pedal = max(pedal, self._rolling_pedal)
        return pedal

    def _rolling_throttle_limits(self, rolling, blend):
        ceiling, rise = super()._rolling_throttle_limits(rolling, blend)
        if self.gentle_launch:
            # 仍按窗口内的速度增量补油。持续掉速时留出克服滚阻的余量。
            if self.accel_filtered < -0.06:
                rise = max(rise, self.LAUNCH_RECOVERY_RISE_PER_S)
            return ceiling, rise
        # 低速环按实测加速度调节。刚克服阻力时也要能承接已经验证过的起步油门。
        if (self.rolling_window_speed is not None and self.last_speed >= 0.025
                and self.road_target_speed_mps > self.last_speed + 0.35):
            ceiling = max(ceiling, self.LOADED_START_MAX)
            if self.accel_filtered < -0.06:
                rise = max(rise, 0.010)
        return ceiling, rise

    def _limit_launch_pedal(self, target, step_s):
        previous = max(0., self.pedal)
        if self.applied_throttle is not None:
            target = min(target, max(previous, self.applied_throttle + self.LAUNCH_ECHO_LEAD))

        # 加速度刚开始快速上升时缓收，避免动力滞后期间每帧都大幅减油而再次滑停。
        rising = (self.last_speed < 1.8 and self.rolling_frame_accel > 0.40
                  and self.rolling_frame_accel - self.accel_filtered > 0.30)
        predicted = self.rolling_accel_prediction
        if rising or predicted >= self.LAUNCH_EASE_MPS2 or self.accel_filtered > 1.2:
            if self.rolling_frame_accel >= self.LAUNCH_RELEASE_MPS2 or predicted >= 5.0:
                target = 0.
            else:
                hard = self.rolling_frame_accel >= self.ROLLING_FRAME_ACCEL_GUARD_MPS2
                fall = 0.035 if hard else self.LOW_SPEED_FALL_PER_S
                target = min(target, max(0., previous - fall * step_s))
            # 同步清掉两个速度环里等着执行的补油量，观察收油后的实际响应。
            self._rolling_pedal = min(self._rolling_pedal, target)
            self.rolling_pedal = min(self.rolling_pedal, target)
            self.rolling_recovery_s = self.ROLLING_RECOVERY_S
            self.rolling_window_speed = self.last_speed
            self.rolling_window_s = 0.
        return target

    def _apply_pedal(self, target, step_s, *, slew_per_s=None):
        # 覆盖滚动、起步和速度环的交接。已经攒下的巡航请求不能在越过速度门槛时一次发出。
        if self.gentle_launch and target > 0.:
            target = self._limit_launch_pedal(target, step_s)
        elif target > 0.:
            previous = max(0., self.pedal)
            rise = self.recovery_rise_per_s if self.last_speed >= 1.8 else self.ROLLING_RISE_PER_S
            if self.last_speed < self.ROLLING_ENTRY_MPS:
                rise = 0.009
            target = min(target, previous + rise * step_s)
            if self.applied_throttle is not None:
                target = min(target, self.applied_throttle + 0.002)
            if previous >= 0.012 and self.last_speed < 1.8 and self.rolling_frame_accel > 0.25:
                target = min(target, previous)
                self._rolling_pedal = min(self._rolling_pedal, target)
            if self.accel_filtered > 1.2 or self.rolling_accel_prediction > 2.2:
                target = min(target, max(0., previous - 0.035 * step_s))
                self._rolling_pedal = min(self._rolling_pedal, target)
        return super()._apply_pedal(target, step_s, slew_per_s=slew_per_s)


class ParallelIngressTracker(ParallelApproachTracker):
    """连续场景远距离进场用，近车位和倒车沿用原控制器。"""

    _BRAKE_COMMAND_MAX = 0.050  # 常规调速；进场路径受阻时适配器单独制动


class PedalTracker:
    """速度跟踪器，输入目标车速，输出互斥的油门和刹车。"""

    _SPEED_GAIN = 3.5          # 速度误差到加速度的增益，1/s
    _FF_GAIN = 0.5             # 目标车速变化率前馈权重
    _DECEL_COMMAND_MAX = 2.5   # 最大减速度指令，m/s²
    _ACCEL_COMMAND_MAX = 1.2   # 最大加速度指令，m/s²
    _THROTTLE_GAIN_INIT = 400.0
    _BRAKE_GAIN_INIT = 20.0
    _GAIN_MIN = 0.5
    _GAIN_MAX = 5000.0
    _GAIN_LEARN_RATE = 0.25
    _GAIN_LEARN_MIN_ACCEL = 0.3
    _ACCEL_FILTER_RATE = 0.25
    _PEDAL_SLEW_PER_S = 1.5
    _PEDAL_COMMAND_MAX = 0.60
    _BRAKE_COMMAND_MAX = 0.80
    _DRAG_ACCEL_MPS2 = 0.15
    _RAMP_ACCEL_MPS2 = 0.6          # 起步目标车速上升率，限制起步整体加速度
    _RAMP_START_SPEED_MPS = 0.15    # 低于该车速且目标较高时启用起步斜坡
    _LAUNCH_START_SPEED_MPS = 0.3
    _LAUNCH_MIN_TARGET_MPS = 0.05   # 泊车蠕行目标（0.28 m/s）也要走起步限幅
    _LAUNCH_EXIT_SPEED_MPS = 4.0    # 低速段一直由起步调节器控制，避免交接抖动
    # 起步探测：先用固定小步长逼近静摩擦阈值，越过阈值时的过冲不超过
    # 一个步长，避免平台释放静摩擦瞬间出现 10 m/s² 级的冲击；超过阈值
    # 仍未起步时再按 ×1.2 放大作为兜底。
    _LAUNCH_PEDAL_MIN = 0.004
    _LAUNCH_PEDAL_STEP = 0.0002
    _LAUNCH_PEDAL_STEP_MAX = 0.03
    _LAUNCH_PEDAL_GROWTH = 1.2
    _LAUNCH_PEDAL_MAX = 0.15
    _LAUNCH_PEDAL_SHRINK = 0.75
    _LAUNCH_PROBE_HOLD_S = 0.12
    _LAUNCH_CREEP_S = 0.3          # 起步先零油门蠕行的时间，避免硬顶静摩擦
    _LAUNCH_ACCEL_LOW_RATIO = 0.7
    _LAUNCH_ACCEL_HIGH_RATIO = 1.25
    _LAUNCH_MOVE_SPEED_MPS = 0.05   # 判定已经起步的车速
    _LAUNCH_HOLD_WINDOW_S = 0.25    # 低速段每 0.25 s 微调一次，避免 1 s 大阶跃
    _LAUNCH_HOLD_TRIM_GAIN = 0.5    # 加速度误差到油门比例的增益
    _LAUNCH_HOLD_TRIM_MAX = 0.05    # 每次最多调整 ±5%
    _LAUNCH_HOLD_TRIM_DEADBAND_MPS2 = 0.4  # 加速度误差小于该值时不调整油门
    _LAUNCH_HOLD_UNTIL_SPEED_MPS = 2.0  # 该车速以下用低速微调，以上再进入正常闭环
    _LAUNCH_ACCEL_REF_MPS2 = 0.8    # 低速段参考加速度
    _LAUNCH_TRIM_GAIN = 1.0         # 加速度误差到油门比例的增益，1/(m/s²·s)
    # ---- 脉冲破静摩擦（stiction kick）----
    _KICK_STALL_S = 1.5             # 目标要动但车速仍低于阈值持续该时间即踢一脚
    _KICK_TARGET_MPS = 0.4          # 只有目标车速明显时才踢，避免精修摆正误触发
    _KICK_SPEED_MPS = 0.12          # 低于该车速视为停滞
    _KICK_DURATION_S = 0.25         # 每脚脉冲持续时间
    _KICK_PEDAL_START = 0.015       # 第一脚油门
    _KICK_PEDAL_MAX = 0.05
    _KICK_PEDAL_GROWTH = 1.25       # 连续踢不动时逐步加高
    _KICK_COOLDOWN_S = 0.7

    def __init__(self) -> None:
        self.phase = "跟踪"
        self.last_speed = 0.0
        self.last_target = 0.0
        self._has_sample = False
        self.accel_filtered = 0.0
        self.pedal = 0.0
        self.throttle_gain = self._THROTTLE_GAIN_INIT
        self.brake_gain = self._BRAKE_GAIN_INIT
        self.launch_pedal = self._LAUNCH_PEDAL_MIN
        self.launch_timer = 0.0
        self.stall_time = 0.0
        self.feedback_gain = 0.35
        self.ramp_active = False
        self.ramped_target = 0.0
        self.launch_moving = False
        self.creep_elapsed = 0.0
        self.creep_moved = False
        self.launch_hold = self._LAUNCH_PEDAL_MIN
        self.launch_floor = self._LAUNCH_PEDAL_MIN
        self.hold_window_start_speed = 0.0
        self.hold_window_elapsed = 0.0
        self.kick_remaining = 0.0
        self.kick_pedal = self._KICK_PEDAL_START
        self.kick_cooldown = 0.0
        self.creep_command = 0.0
        self.creep_speed = 0.0
        self.creep_window_s = 0.0
        self.creep_origin = 0.0
        self.creep_moving = False
        self.rolling_throttle = 0.0
        self.reverse_speed = 0.0
        self.reverse_throttle = 0.0

    def update(
        self,
        target_speed_mps: float,
        speed_mps: float,
        step_s: float,
        emergency_decel_mps2: float | None = None,
        allow_kick: bool = False,
    ) -> tuple[float, float]:
        if step_s <= 0.0 or step_s > 1.0:
            raise ValueError("仿真步长应在 (0, 1] s 内。")

        speed = abs(speed_mps)
        if not self._has_sample:
            # 连续场景会在车辆仍有车速时新建泊车控制器；首帧不能把
            # “0 → 当前车速”当成一个仿真步的加速度。
            raw_accel = 0.0
            self._has_sample = True
        else:
            raw_accel = (speed - self.last_speed) / step_s
        self.accel_filtered += self._ACCEL_FILTER_RATE * (raw_accel - self.accel_filtered)
        self.last_speed = speed
        self.stall_time = self.stall_time + step_s if speed < 0.12 else 0.0

        # 起步时目标车速按 0.6 m/s² 的斜坡上升，避免低速扭矩越过静摩擦后
        # 继续按 16 km/h 的速度误差给油，形成 4~6 m/s² 的持续加速。
        external_target_mps = target_speed_mps

        # 停滞时给一脚短促油门脉冲，突破静摩擦后再交回正常速度环。
        if self.kick_remaining > 0.0:
            self.kick_remaining -= step_s
            pedal = self.kick_pedal
            if self.kick_remaining <= 0.0:
                self._finish_kick()
            return self._apply_pedal(pedal, step_s)
        if self.kick_cooldown > 0.0:
            self.kick_cooldown -= step_s
        if speed > 0.5:
            self.kick_pedal = self._KICK_PEDAL_START
        if allow_kick \
                and external_target_mps > self._KICK_TARGET_MPS \
                and self.stall_time >= self._KICK_STALL_S \
                and speed < self._KICK_SPEED_MPS \
                and self.kick_cooldown <= 0.0:
            self.stall_time = 0.0
            self.kick_remaining = self._KICK_DURATION_S
            self.kick_cooldown = self._KICK_COOLDOWN_S
            self.phase = "起步"
            self.creep_moved = False
            self.launch_moving = False
            self.launch_pedal = max(self._LAUNCH_PEDAL_MIN,
                                    self.kick_pedal * 0.65)
            return self._apply_pedal(self.kick_pedal, step_s)

        target_speed_mps = self._ramp_target(target_speed_mps, speed, step_s)

        target_rate = (target_speed_mps - self.last_target) / step_s
        self.last_target = target_speed_mps
        target_rate = max(-3.0, min(3.0, target_rate))

        decel_cap = self._DECEL_COMMAND_MAX
        if emergency_decel_mps2 is not None:
            decel_cap = max(decel_cap, min(4.5, emergency_decel_mps2))
        # 紧急制动时踏板增益误差可能很大，用更强的加速度反馈逼近目标减速度；
        # 常规跟踪仍用温和反馈，避免延迟引起抖动。
        self.feedback_gain = 2.0 if decel_cap > self._DECEL_COMMAND_MAX else 0.35

        accel_des = self._FF_GAIN * target_rate \
            + self._SPEED_GAIN * (target_speed_mps - speed)
        accel_des = max(-decel_cap, min(self._ACCEL_COMMAND_MAX, accel_des))

        starting = speed < self._LAUNCH_START_SPEED_MPS \
            and external_target_mps >= self._LAUNCH_MIN_TARGET_MPS \
            and accel_des > 0.3
        restarting = self.phase != "起步" and self.stall_time >= 0.3 \
            and external_target_mps > self._LAUNCH_MIN_TARGET_MPS
        keeping_launch = self.phase == "起步" \
            and speed < self._LAUNCH_EXIT_SPEED_MPS \
            and external_target_mps > speed + 0.05
        if not self.creep_moved and (keeping_launch or starting or restarting):
            if self.phase != "起步":
                self.phase = "起步"
                self.launch_moving = False
                self.creep_elapsed = 0.0
                self.launch_hold = self._LAUNCH_PEDAL_MIN
                self.launch_floor = self._LAUNCH_PEDAL_MIN
                self.hold_window_start_speed = 0.0
                self.hold_window_elapsed = 0.0
                if speed < 0.1:
                    self.launch_pedal = self._LAUNCH_PEDAL_MIN
                    self.launch_timer = 0.0
            # 先零油门松刹车：平台 DRIVE 挡的蠕行通常能把车平稳带起来，
            # 不必用油门硬顶静摩擦；蠕行没起来再改用探测油门。只有
            # 「蠕行期间」就动起来才切换到普通速度环；探测油门把车推着
            # 之后必须继续走起步保持段，否则会立刻掉油门、掉速、重新滑动。
            if not self.launch_moving and self.creep_elapsed < self._LAUNCH_CREEP_S:
                self.creep_elapsed += step_s
                if speed > 0.05:
                    self.creep_moved = True
                    self.phase = "跟踪"
                    return self._pedal_command(accel_des, speed, step_s)
                return self._apply_pedal(0.0, step_s)
            return self._launch_step(accel_des, speed, step_s)

        self._learn_pedal_gain(self.pedal, self.accel_filtered)
        self.phase = "跟踪"
        return self._pedal_command(accel_des, speed, step_s)

    def reset(self) -> None:
        self.__init__()

    def creep(self, target_speed: float, speed: float, step_s: float) -> tuple[float, float]:
        """换挡后的短距离对正用慢速油门探测和超速滑行。"""
        self.creep_speed += -math.expm1(-step_s / 0.22) * (speed - self.creep_speed)
        self.creep_window_s += step_s
        if self.creep_speed > target_speed + 0.09:
            self.creep_command = 0.0
            self.creep_window_s = 0.0
            brake = min(0.05, (self.creep_speed - target_speed) * 0.10) \
                if self.creep_speed > target_speed + 0.25 else 0.0
            return self._apply_pedal(-brake, step_s)
        if self.creep_window_s >= 0.28:
            if self.creep_speed < target_speed - 0.055:
                self.creep_command = min(0.010, max(0.002, self.creep_command + 0.00035))
            self.creep_window_s = 0.0
        return self._apply_pedal(self.creep_command, step_s)

    def pull_up(self, target, speed, step_s, remaining, throttle_echo, brake_echo):
        """紧凑车位的 D 挡补正。只在踏板已执行且前移不足时继续探测阻力。"""
        change = -math.expm1(-step_s / 0.16) * (speed - self.creep_speed)
        self.creep_speed += change
        trend = change / step_s
        applied = abs(self.creep_command - throttle_echo) <= 0.00051
        if not applied or brake_echo or step_s > 0.2:
            self.creep_window_s = 0.0
        else:
            if not self.creep_window_s:
                self.creep_origin = remaining
            self.creep_window_s += step_s
        if self.creep_window_s >= 0.28:
            if speed < target - 0.025 and trend < 0.14:
                limit = max(0.010, self.rolling_throttle * 1.2, self.creep_command)
                if abs(remaining - self.creep_origin) < 0.012:
                    limit = ParallelApproachTracker.LOADED_START_MAX
                # 只在恢复已经验证过的维持油门时加快，新的探测仍每窗至多增加 0.0004。
                step = 0.002 if self.creep_command + 0.002 < 0.85 * self.rolling_throttle else 0.0004
                self.creep_command = min(limit, max(0.002, self.creep_command + step))
            self.creep_window_s = 0.0

        if speed < 0.02:
            self.creep_moving = False
        if not self.creep_moving and (speed >= 0.04 or (speed > 0.022 and trend > 0.23)):
            self.creep_moving = True
            # 轻负载也记录维持前移所需的油门，微小超调时避免收至零再从头探测。
            self.rolling_throttle = self.creep_command * 0.80
            if self.creep_command > ParallelApproachTracker.RESTART_PROBE_MAX:
                self.creep_command = self.rolling_throttle
        if speed > target or (speed > 0.05 and speed + 0.25 * trend > target + 0.04):
            self.creep_command = min(self.creep_command, self.rolling_throttle * 0.96)
        # 破静摩擦后驱动力还会持续几帧。先滑行消耗余速，避免微小超调就刹停重启。
        # 车身入框或路径受阻时仍由控制器立即接管停车。
        brake = min(0.045, max(0.0, speed - target - 0.26) * 0.16)
        if speed > target + 0.09 or brake_echo:
            self.creep_command = 0.0
            self.creep_window_s = 0.0
        return self._apply_pedal(-brake if brake else self.creep_command, step_s)

    def track_reverse(self, target_speed: float, speed: float, step_s: float) -> tuple[float, float]:
        """保留克服弯道阻力所需的油门，用小变化率补偿持续的车速偏差。"""
        change = -math.expm1(-step_s / 0.14) * (speed - self.reverse_speed)
        self.reverse_speed += change
        trend = max(-1.5, min(1.5, change / step_s))
        error = target_speed - self.reverse_speed - 0.70 * trend
        braking = target_speed < 0.25 and self.reverse_speed > target_speed + 0.12
        if target_speed <= 0.01 or braking:
            self.reverse_throttle = 0.0
            brake = min(0.075, max(0.0, speed - target_speed - 0.035) * 0.32)
            return self._apply_pedal(-brake, step_s)
        if abs(error) > 0.025:
            rate = max(-0.015, min(0.0045, 0.018 * error))
            self.reverse_throttle = max(0.0, min(0.023, self.reverse_throttle + rate * step_s))
        return self._apply_pedal(self.reverse_throttle, step_s)

    def _ramp_target(self, target: float, speed: float, step_s: float) -> float:
        """低速起步时按固定加速度抬升目标车速。

        平台越过静摩擦后可能瞬间给出 4~5 m/s²，目标车速若直接指向巡航值，
        速度环会继续补油。斜坡限制目标车速的上升率，并在实测车速被平台
        冲高时让目标跟随实测值，避免速度环反向刹车。
        """
        if not self.ramp_active and speed < 2.0 and target - speed > 1.0:
            self.ramp_active = True
            self.ramped_target = speed
        if not self.ramp_active:
            return target
        if speed < 0.1:
            # 车还没真正移动时不让斜坡空跑，否则探测 2 s 后目标已抬高 1 m/s
            # 以上，车一动速度环又会补出 1~2 m/s²。保持一个很小的起步需求即可。
            self.ramped_target = min(target, max(self.ramped_target, 0.3))
            return self.ramped_target
        if target <= speed + 0.3:
            self.ramp_active = False
            self.ramped_target = target
            return target
        if speed > self.ramped_target:
            self.ramped_target = speed
        self.ramped_target = min(target, self.ramped_target + self._RAMP_ACCEL_MPS2 * step_s)
        return self.ramped_target

    def _launch_step(self, accel_des: float, speed: float, step_s: float) -> tuple[float, float]:
        moving = speed > self._LAUNCH_MOVE_SPEED_MPS
        if moving:
            if not self.launch_moving:
                self.launch_moving = True
                # 越过静摩擦后保持一个恒定的、略高于阈值的油门。平台低速
                # 是粘滑运动：油门在阈值上下反复调整会让车速 3.3→2.7→3.3
                # 来回掉速再重新突破，每次重新突破都会冒出 5~6 m/s² 的冲击。
                # 恒定油门避免“掉落-重滑”，只在持续掉速时向上补一点。
                self.launch_hold = max(self._LAUNCH_PEDAL_MIN,
                                       self.launch_pedal * 0.65)
                self.launch_floor = self.launch_hold
                self.hold_window_start_speed = speed
                self.hold_window_elapsed = 0.0

            if speed < self._LAUNCH_HOLD_UNTIL_SPEED_MPS:
                self.hold_window_elapsed += step_s
                if self.hold_window_elapsed >= 0.5:
                    if speed < 0.20:
                        # 真停滞：平台低速回显在 0~0.2 m/s 抖动，按速度
                        # 增量判断会被反复重置。这里只要车速仍低于 0.2 m/s
                        # 就每 0.5 s 补 15% 油门，直到推动为止。
                        self.launch_hold = min(
                            self._LAUNCH_PEDAL_MAX,
                            self.launch_hold * 1.15,
                        )
                    elif speed - self.hold_window_start_speed < 0.02:
                        self.launch_hold = min(
                            self._LAUNCH_PEDAL_MAX,
                            self.launch_hold * 1.05,
                        )
                    self.hold_window_start_speed = speed
                    self.hold_window_elapsed = 0.0
                self.launch_pedal = self.launch_hold
            else:
                if self.accel_filtered > self._GAIN_LEARN_MIN_ACCEL:
                    sample = (self.accel_filtered + self._DRAG_ACCEL_MPS2) / self.launch_pedal
                    sample = max(0.5 * self.throttle_gain,
                                 min(2.0 * self.throttle_gain, sample))
                    self.throttle_gain = 0.8 * self.throttle_gain + 0.2 * sample
                error = self._LAUNCH_ACCEL_REF_MPS2 - self.accel_filtered
                factor = 1.0 + max(-0.15, min(0.02, self._LAUNCH_TRIM_GAIN * error * step_s))
                self.launch_pedal = max(self.launch_floor,
                                        min(self._LAUNCH_PEDAL_MAX,
                                            self.launch_pedal * factor))
            return self._apply_pedal(self.launch_pedal, step_s)

        self.launch_timer += step_s
        if self.launch_timer >= self._LAUNCH_PROBE_HOLD_S:
            if self.accel_filtered < self._LAUNCH_ACCEL_LOW_RATIO * accel_des:
                if self.launch_pedal < self._LAUNCH_PEDAL_STEP_MAX:
                    self.launch_pedal = min(
                        self._LAUNCH_PEDAL_MAX,
                        self.launch_pedal + self._LAUNCH_PEDAL_STEP,
                    )
                else:
                    self.launch_pedal = min(
                        self._LAUNCH_PEDAL_MAX,
                        self.launch_pedal * self._LAUNCH_PEDAL_GROWTH,
                    )
            elif self.accel_filtered > self._LAUNCH_ACCEL_HIGH_RATIO * accel_des:
                self.launch_pedal = max(self._LAUNCH_PEDAL_MIN,
                                        self.launch_pedal * self._LAUNCH_PEDAL_SHRINK)
            self.launch_timer = 0.0
        return self._apply_pedal(self.launch_pedal, step_s)

    def _finish_kick(self) -> None:
        self.kick_pedal = min(
            self._KICK_PEDAL_MAX,
            self.kick_pedal * self._KICK_PEDAL_GROWTH,
        )

    def _learn_pedal_gain(self, applied_pedal: float, accel_mps2: float) -> None:
        if abs(applied_pedal) < 4e-3 or abs(accel_mps2) < self._GAIN_LEARN_MIN_ACCEL:
            return
        # 踏板与加速度必须同号，避免指令延迟把刹车响应当成油门样本。
        if applied_pedal > 0.0:
            if accel_mps2 <= 0.0:
                return
            sample = (accel_mps2 + self._DRAG_ACCEL_MPS2) / applied_pedal
            gain = self.throttle_gain
        else:
            if accel_mps2 >= 0.0:
                return
            sample = -accel_mps2 / -applied_pedal
            gain = self.brake_gain
        sample = max(0.5 * gain, min(2.0 * gain, sample))
        sample = max(self._GAIN_MIN, min(self._GAIN_MAX, sample))
        learned = gain + self._GAIN_LEARN_RATE * (sample - gain)
        if applied_pedal > 0.0:
            self.throttle_gain = learned
        else:
            self.brake_gain = learned

    def _pedal_command(self, accel_des: float, speed: float, step_s: float) -> tuple[float, float]:
        if accel_des >= 0.0:
            gain = max(self.throttle_gain, self._GAIN_MIN)
            target = (accel_des + self._DRAG_ACCEL_MPS2) / gain
            target += self.feedback_gain * (accel_des - self.accel_filtered) / gain
            target = max(0.0, min(self._PEDAL_COMMAND_MAX, target))
        else:
            gain = max(self.brake_gain, self._GAIN_MIN)
            target = accel_des / gain
            target += self.feedback_gain * (accel_des - self.accel_filtered) / gain
            target = max(-self._BRAKE_COMMAND_MAX, min(0.0, target))
        throttle, brake = self._apply_pedal(target, step_s)
        if speed < 0.05 and accel_des <= 0.0:
            self.pedal = min(self.pedal, 0.0)
            throttle, brake = 0.0, max(0.0, -self.pedal)
        return throttle, brake

    def _apply_pedal(self, target: float, step_s: float) -> tuple[float, float]:
        max_step = self._PEDAL_SLEW_PER_S * step_s
        change = max(-max_step, min(max_step, target - self.pedal))
        self.pedal += change
        return max(0.0, self.pedal), max(0.0, -self.pedal)
