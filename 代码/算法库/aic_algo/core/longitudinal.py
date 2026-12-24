"""统一纵向踏板控制：把期望车速换算为油门/刹车，并在线适应平台踏板增益。

合并自各任务重复的 ``drive.py``。各任务通过子类选择预设：

- :class:`PedalTracker`：标准版。
- :class:`ForwardPedalTracker`：连续补油版（跟车、环岛、十字路口）。
- :class:`SoftLaunchPedalTracker`：柔和起步版，起步保持窗口
  更长、探测步进更大。
- :class:`SignalPedalTracker`：信号路口版（25/26），小油门等幅探测，并支持
  红灯停车时的 ``hold``、只踩刹车和快速通过路口。

平台低速踏板增益可能比离线模型高上千倍，因此起步用极小油门逐级探测；
正常行驶用「上一帧踏板 → 实测加速度」估计增益，再按期望加速度换算踏板。
本模块不依赖场景几何与平台 SDK。
"""

import math

from .launch import ProgressStart, StandingStart


ROAD_ROLLING_ACCEL_MPS2 = 2.0


def longitudinal_acceleration(speed: float, previous: float | None, dt: float | None) -> float | None:
    """按车头为正的原始纵速差分。首帧、重复时刻及长间断没有有效加速度。"""
    if previous is None or dt is None or not 0.0 < dt <= 0.20:
        return None
    return (speed - previous) / dt


def limit_stop_brake(brake: float, speed_mps: float, *, parked: bool = False) -> float:
    """限制对平台的制动指令，给零速回显抖动留出余量。"""
    if parked:
        return 0.0
    speed = abs(speed_mps)
    limit = 0.10 if not math.isfinite(speed) or speed <= 0.10 else 1.0
    return max(0.0, min(limit, brake)) if math.isfinite(brake) else limit


class ParkHold:
    """任务已到停车目标后，从轻制动交接到 P 挡，再累计停稳时间。"""

    SETTLE_BRAKE = 0.035
    SETTLE_BRAKE_MAX = 0.10
    PARK_SPEED_MPS = 0.05
    _QUIET_BEFORE_P_S = 0.10
    _MAX_DRIFT_M = 0.01
    _BRAKE_SLEW_PER_S = 1.5

    def __init__(self, enter_speed_mps: float, quiet_speed_mps: float,
                 quiet_accel_mps2: float) -> None:
        self.enter_speed_mps = enter_speed_mps
        self.quiet_speed_mps = quiet_speed_mps
        self.quiet_accel_mps2 = quiet_accel_mps2
        self.parking = False
        self.hold_elapsed = 0.0
        self._still_since: float | None = None
        self._still_position: tuple[float, float] | None = None

    def update(self, *, position: tuple[float, float], speed: float, accel: float,
               elapsed_s: float, step_s: float, gear_echo: str | None,
               in_target: bool, previous_brake: float) -> tuple[float, str]:
        if self.parking and gear_echo != "P" and speed > self.enter_speed_mps:
            self.parking = False

        if self.parking:
            quiet = (gear_echo == "P" and in_target and speed <= self.quiet_speed_mps
                     and abs(accel) <= self.quiet_accel_mps2)
            self.hold_elapsed = self._quiet_elapsed(position, elapsed_s, quiet)
        else:
            self.hold_elapsed = 0.0
            quiet = self._quiet_elapsed(position, elapsed_s, in_target and speed <= self.PARK_SPEED_MPS)
            if quiet >= self._QUIET_BEFORE_P_S:
                self.parking = True
                self._still_since = self._still_position = None

        if self.parking:
            return 0.0, "驻车保持" if gear_echo == "P" else "等待P挡回显"

        brake = max(0.0, min(self.SETTLE_BRAKE_MAX, previous_brake))
        limit = self._BRAKE_SLEW_PER_S * step_s
        brake += max(-limit, min(limit, self.SETTLE_BRAKE - brake))
        return brake, "停稳轻刹"

    def _quiet_elapsed(self, position: tuple[float, float], elapsed_s: float,
                       eligible: bool) -> float:
        if not eligible:
            self._still_since = self._still_position = None
            return 0.0
        if (self._still_since is None or self._still_position is None or elapsed_s < self._still_since
                or math.dist(self._still_position, position) > self._MAX_DRIFT_M):
            self._still_since, self._still_position = elapsed_s, position
        return elapsed_s - self._still_since


class PedalTracker:
    """速度跟踪器，输入目标车速，输出互斥的油门和刹车。"""

    #: 子类可覆盖的预设名称，仅用于日志/诊断。
    _PRESET = "standard"
    #: 起步保持阶段的微调方式：``trim`` 按加速度误差微调；``stall`` 按
    #: 保持窗口内的速度增量放大。
    _LAUNCH_HOLD_MODE = "trim"
    #: 静止探测方式：``growth`` 按倍数放大；``step`` 按等幅步进。
    _LAUNCH_PROBE_MODE = "growth"
    #: 信号路口版专有行为（只踩刹车、路口加速上限、hold 接口）。
    _SIGNAL = False
    _USE_LAUNCH_PROBE = True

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
    _DRIVE_RESPONSE_S = 0.30
    _LOW_SPEED_DRIVE_RESPONSE_S = 0.90
    _DRIVE_RISE_PER_S = 0.008
    # 仅指定任务在带速恢复巡航时启用，静止起步和蠕行不使用。
    recovery_rise_per_s = 0.0
    _START_RISE_PER_S = 0.004
    _FAST_DRIVE_RISE_PER_S = 0.050
    _DRIVE_PEDAL_MAX = 0.10
    _FAST_DRIVE_PEDAL_MAX = 0.15
    _DRIVE_FALL_PER_S = 0.08
    _ROLLING_MIN_SPEED_MPS = 0.30
    _PEDAL_RESPONSE_S = 0.20
    _ACCEL_FILTER_RATE = 0.25
    _EMERGENCY_FEEDBACK_GAIN = 2.0
    _PEDAL_SLEW_PER_S = 1.5
    _PEDAL_COMMAND_MAX = 0.60
    _BRAKE_COMMAND_MAX = 0.80
    _DRAG_ACCEL_MPS2 = 0.15
    _RAMP_ACCEL_MPS2 = 0.6          # 起步目标车速上升率，限制起步整体加速度
    _RAMP_START_SPEED_MPS = 0.15    # 低于该车速且目标较高时启用起步斜坡
    _RAMP_WAIT_SPEED_MPS = 0.10
    _LAUNCH_START_SPEED_MPS = 0.3
    _LAUNCH_EXIT_SPEED_MPS = 4.0    # 低速段一直由起步调节器控制，避免交接抖动
    # 本场景直接从 0.01 油门起步；若仍推不动，再按倍数放大作为兜底。
    _LAUNCH_PEDAL_MIN = 0.01
    _LAUNCH_PEDAL_GROWTH = 1.2
    _LAUNCH_PEDAL_STEP = 0.00045
    _LAUNCH_PEDAL_STEP_FINE = 0.00015
    _LAUNCH_PEDAL_MAX = 0.15
    _LAUNCH_PEDAL_SHRINK = 0.75
    # 静止兜底：推不动时每 0.15 s 探测一次。
    _LAUNCH_PROBE_HOLD_S = 0.15
    _LAUNCH_ACCEL_LOW_RATIO = 0.7
    _LAUNCH_ACCEL_HIGH_RATIO = 1.25
    _LAUNCH_MOVE_SPEED_MPS = 0.03   # 判定已经起步的车速
    _LAUNCH_FIRST_MOVE_RATIO = 1.0   # 首次滚动时保留的探测油门比例
    _LAUNCH_HOLD_FLOOR_RATIO = 1.0   # 低速微调可回落到初始滚动油门的比例
    _LAUNCH_PROBE_PULSE_THRESHOLD = math.inf
    _LAUNCH_PROBE_PULSE_S = math.inf
    _CROSSING_MIN_SPEED_MPS = 1.0   # 低于该车速不使用路口加速档
    _LAUNCH_HOLD_WINDOW_S = 0.25    # 低速段微调窗口，避免大阶跃
    _LAUNCH_HOLD_TRIM_GAIN = 0.5    # 加速度误差到油门比例的增益
    _LAUNCH_HOLD_TRIM_MAX = 0.05    # 每次最多调整 ±5%
    _LAUNCH_HOLD_STALL_SPEED_MPS = 0.10  # 窗口内速度增量低于该值才放大
    _LAUNCH_HOLD_GROWTH = 1.2       # 卡滞时油门的放大倍数
    _LAUNCH_HOLD_UNTIL_SPEED_MPS = 2.0  # 该车速以下用低速微调，以上再进入正常闭环
    _LAUNCH_ACCEL_REF_MPS2 = 0.8    # 低速段参考加速度
    _LAUNCH_TRIM_GAIN = 1.0         # 加速度误差到油门比例的增益，1/(m/s²·s)

    def __init__(self) -> None:
        self.phase = "跟踪"
        self.last_speed = 0.0
        self.last_target = 0.0
        # 连续场景在元素切换时可能带着车速重建控制器；第一帧不能把
        # “0 → 当前车速”当成一个仿真步的加速度，否则会触发一次假的高
        # 加速度反馈和重刹。
        self._has_sample = False
        self.accel_filtered = 0.0
        self.pedal = 0.0
        self.throttle_gain = self._THROTTLE_GAIN_INIT
        self.brake_gain = self._BRAKE_GAIN_INIT
        self.launch_pedal = self._LAUNCH_PEDAL_MIN
        self.breakaway_pedal = self._LAUNCH_PEDAL_MIN
        self.launch_timer = 0.0
        self.stall_time = 0.0
        self.feedback_gain = 0.35
        self.emergency_braking = False
        self.ramp_active = False
        self.ramped_target = 0.0
        self.launch_moving = False
        self.launch_hold = self._LAUNCH_PEDAL_MIN
        self.launch_floor = self._LAUNCH_PEDAL_MIN
        self.hold_window_start_speed = 0.0
        self.hold_window_elapsed = 0.0
        self.speed_ceiling_mps = math.inf
        self.brake_echo = 0.0
        self._handoff_pedal = 0.0
        self._rolling_pedal = 0.0
        self._rolling_start_speed = 0.0
        self._rolling_elapsed = 0.0
        self._rolling_demand = 0.0

    def prepare_handoff(self, speed_mps: float, throttle: float) -> None:
        """保存连续行驶的常规踏板，首帧由新任务速度目标决定是否采用。"""
        speed = abs(speed_mps)
        if not self._has_sample and speed >= self._ROLLING_MIN_SPEED_MPS and 0.0 < throttle < 0.5:
            # 低速只接续巡航油门，高速可带入更多的滚动扭矩。
            rolling = min(1.0, (speed - self._ROLLING_MIN_SPEED_MPS) / 0.9)
            high_speed = max(0.0, min(1.0, (speed - 4.9) / 2.6))
            self._handoff_pedal = min(throttle, 0.010 + 0.015 * rolling + 0.035 * high_speed)

    def update(
        self,
        target_speed_mps: float,
        speed_mps: float,
        step_s: float,
        emergency_decel_mps2: float | None = None,
        *,
        brake_only: bool = False,
        crossing: bool = False,
        planned_accel_mps2: float = 0.0,
        launch_ramp_mps2: float | None = None,
    ) -> tuple[float, float]:
        if step_s <= 0.0 or step_s > 1.0:
            raise ValueError("仿真步长应在 (0, 1] s 内。")

        speed = abs(speed_mps)
        brake_only = brake_only or self.brake_echo > 0.02
        target_speed_mps = min(target_speed_mps, self.speed_ceiling_mps)
        first_sample = not self._has_sample
        if first_sample:
            # 控制器在元素切换时可能以非零车速新建；把首帧作为基准点。
            raw_accel = 0.0
            self._has_sample = True
        else:
            raw_accel = (speed - self.last_speed) / step_s
        self.accel_filtered += self._ACCEL_FILTER_RATE * (raw_accel - self.accel_filtered)
        self.last_speed = speed
        self.stall_time = self.stall_time + step_s if speed < 0.12 else 0.0

        # 路口加速只在车辆真正动起来后启用。起步瞬间仍按普通起步的
        # 0.8 m/s² 参考加速度，避免 breakaway 时“大油门 + 1.65 m/s²”
        # 叠加成平台上的 5 m/s² 以上冲击。
        crossing_effective = crossing and speed >= self._CROSSING_MIN_SPEED_MPS
        # 起步时目标车速按固定加速度斜坡上升，避免低速扭矩越过静摩擦后
        # 继续按巡航速度误差给油，形成 4~6 m/s² 的持续加速。
        external_target_mps = target_speed_mps
        ramp_rate = 1.65 if crossing_effective else (launch_ramp_mps2 or self._RAMP_ACCEL_MPS2)
        ramp_was_active = self.ramp_active
        # 已经带速可直接用滚动增益，从静止起步时先保留已验证的低速斜坡。
        rolling_start, rolling_span = (4.9, 2.6) if ramp_was_active else (0.5, 2.5)
        rolling = max(0.0, min(1.0, (speed - rolling_start) / rolling_span))
        if ramp_was_active and not crossing_effective and launch_ramp_mps2 is None:
            ramp_rate += rolling * (ROAD_ROLLING_ACCEL_MPS2 - ramp_rate)
        target_speed_mps = self._ramp_target(target_speed_mps, speed, step_s, ramp_rate)
        if first_sample or (self.ramp_active and not ramp_was_active):
            # 新建控制器和真实起步都从本帧目标建立前馈基准。
            self.last_target = target_speed_mps

        target_rate = (target_speed_mps - self.last_target) / step_s
        self.last_target = target_speed_mps
        target_rate = max(-3.0, min(3.0, target_rate))

        decel_cap = self._DECEL_COMMAND_MAX
        if emergency_decel_mps2 is not None:
            decel_cap = max(decel_cap, min(4.5, emergency_decel_mps2))
        # 紧急制动时踏板增益误差可能很大，用更强的加速度反馈逼近目标减速度；
        # 常规跟踪仍用温和反馈，避免延迟引起抖动。
        self.emergency_braking = decel_cap > self._DECEL_COMMAND_MAX
        self.feedback_gain = self._EMERGENCY_FEEDBACK_GAIN if self.emergency_braking else 0.35

        accel_des = planned_accel_mps2 + self._FF_GAIN * target_rate \
            + self._SPEED_GAIN * (target_speed_mps - speed)
        accel_cap = self._ACCEL_COMMAND_MAX
        if crossing_effective:
            accel_cap = 1.75
        else:
            accel_cap += rolling * max(0.0, ROAD_ROLLING_ACCEL_MPS2 - accel_cap)
        accel_des = max(-decel_cap, min(accel_cap, accel_des))

        if first_sample:
            if (not brake_only and emergency_decel_mps2 is None
                    and accel_des >= 0.0 and external_target_mps >= speed):
                self.pedal = self._rolling_pedal = self._handoff_pedal
            self._handoff_pedal = 0.0

        starting = speed < self._LAUNCH_START_SPEED_MPS \
            and external_target_mps >= self._LAUNCH_START_SPEED_MPS and accel_des > 0.3
        restarting = self.phase != "起步" and self.stall_time >= 0.3 \
            and external_target_mps > 0.1
        keeping_launch = self.phase == "起步" \
            and speed < self._LAUNCH_EXIT_SPEED_MPS \
            and external_target_mps > speed + 0.2
        if (self._USE_LAUNCH_PROBE and not brake_only and emergency_decel_mps2 is None
                and (keeping_launch or starting or restarting)):
            if self.phase != "起步":
                self.phase = "起步"
                self.launch_moving = False
                self.launch_hold = self._LAUNCH_PEDAL_MIN
                self.launch_floor = self._LAUNCH_PEDAL_MIN
                self.hold_window_start_speed = 0.0
                self.hold_window_elapsed = 0.0
                if speed < 0.1:
                    if self._SIGNAL:
                        # 不直接从上次 breakaway 踏板重启：那会在绿灯放行
                        # 瞬间接近静摩擦阈值，速度阶跃更大。从 60% 起步，
                        # 再用等幅探测逼近阈值。
                        self.launch_pedal = max(
                            self._LAUNCH_PEDAL_MIN,
                            min(self._LAUNCH_PEDAL_MAX,
                                self.breakaway_pedal * 0.6),
                        )
                    else:
                        self.launch_pedal = self._LAUNCH_PEDAL_MIN
                    self.launch_timer = 0.0
            return self._launch_step(accel_des, speed, step_s, crossing_effective)

        if not self._SIGNAL or speed >= 0.35:
            self._learn_pedal_gain(self.pedal, self.accel_filtered)
        self.phase = "跟踪"
        return self._pedal_command(accel_des, speed, step_s, brake_only)

    def hold(self, brake: float, speed: float, step_s: float, *,
             fixed: bool = False) -> tuple[float, float]:
        """退出速度闭环，记录实际发送的制动踏板值。"""
        self.phase = "保持制动"
        self.last_speed = speed
        self.last_target = self.ramped_target = self.accel_filtered = 0.0
        self.ramp_active = False
        self.stall_time = 0.0
        self._clear_rolling_response()
        if fixed:
            self.pedal = -brake
            return 0.0, brake
        self.pedal = min(self.pedal, 0.0)
        return self._apply_pedal(-brake, step_s, slew_per_s=0.55)

    def observe(self, speed_mps: float, step_s: float) -> None:
        """外部直接输出踏板时，只同步速度历史，不生成踏板指令。

        连续转弯的换挡脉冲会绕过速度环直接给满油门；脉冲期间调用本方法，
        让 ``last_speed`` 和滤波加速度保持连续，避免脉冲结束后的第一帧把
        多帧速度差当成一帧的加速度。
        """
        if step_s <= 0.0 or step_s > 1.0:
            raise ValueError("仿真步长应在 (0, 1] s 内。")
        speed = abs(float(speed_mps))
        if not self._has_sample:
            self._has_sample = True
            self.last_speed = speed
            self.accel_filtered = 0.0
            return
        raw_accel = (speed - self.last_speed) / step_s
        self.accel_filtered += self._ACCEL_FILTER_RATE * (
            raw_accel - self.accel_filtered
        )
        self.last_speed = speed
        self.stall_time = self.stall_time + step_s if speed < 0.12 else 0.0

    def resync(self, pedal: float, speed_mps: float, *,
               keep_accel: bool = False) -> None:
        """外部踏板覆盖结束后，把内部踏板和速度基准对齐。

        脉冲结束后不能从 1.0 油门按常规斜率慢慢回落：平台在 0.3~0.6 s
        内仍会输出大扭矩。把踏板直接放到常规巡航量级，再从当前车速重新
        计算加速度反馈。``keep_accel`` 用于脉冲后的观察段：保留观察到的
        升挡加速度，让下一次 ``update`` 的增益学习使用这个样本。
        """
        self.pedal = max(0.0, min(1.0, float(pedal)))
        self.last_speed = abs(float(speed_mps))
        self._has_sample = True
        if not keep_accel:
            self.accel_filtered = 0.0
        self.phase = "跟踪"
        self.stall_time = 0.0
        self._clear_rolling_response()
        self._rolling_pedal = self.pedal

    def reset(self) -> None:
        self.__init__()

    def _ramp_target(self, target: float, speed: float, step_s: float,
                     ramp_rate: float) -> float:
        """低速起步时按固定加速度抬升目标车速。

        平台越过静摩擦后可能瞬间给出 4~5 m/s²，目标车速若直接指向巡航值，
        速度环会继续补油。斜坡限制目标车速的上升率，并在实测车速被平台
        冲高时让目标跟随实测值，避免速度环反向刹车。
        """
        if not self.ramp_active and speed < self._RAMP_START_SPEED_MPS and target - speed > 1.0:
            self.ramp_active = True
            self.ramped_target = speed
        if not self.ramp_active:
            return target
        if speed < self._RAMP_WAIT_SPEED_MPS:
            # 车还没真正移动时不让斜坡空跑，否则探测 2 s 后目标已抬高 1 m/s
            # 以上，车一动速度环又会补出 1~2 m/s²。保持很小的起步需求即可。
            self.ramped_target = min(target, max(self.ramped_target, 0.3))
            return self.ramped_target
        if target <= speed + 0.3:
            self.ramp_active = False
            self.ramped_target = target
            return target
        if speed > self.ramped_target:
            self.ramped_target = speed
        self.ramped_target = min(target, self.ramped_target + ramp_rate * step_s)
        return self.ramped_target

    def _launch_step(self, accel_des: float, speed: float, step_s: float,
                     crossing: bool) -> tuple[float, float]:
        moving = speed > self._LAUNCH_MOVE_SPEED_MPS
        accel_ref = 1.65 if crossing else self._LAUNCH_ACCEL_REF_MPS2
        if moving:
            if not self.launch_moving:
                self.launch_moving = True
                if self._SIGNAL:
                    self.breakaway_pedal = max(
                        self.breakaway_pedal,
                        min(0.009, self.launch_pedal),
                    )
                self.launch_hold = self._LAUNCH_FIRST_MOVE_RATIO * self.launch_pedal
                self.launch_floor = self._LAUNCH_HOLD_FLOOR_RATIO * self.launch_hold
                self.hold_window_start_speed = speed
                self.hold_window_elapsed = 0.0

            if speed < self._LAUNCH_HOLD_UNTIL_SPEED_MPS:
                self.hold_window_elapsed += step_s
                if self.hold_window_elapsed >= self._LAUNCH_HOLD_WINDOW_S:
                    if self._LAUNCH_HOLD_MODE == "stall":
                        if (speed - self.hold_window_start_speed
                                < self._LAUNCH_HOLD_STALL_SPEED_MPS):
                            self.launch_hold = min(
                                self._LAUNCH_PEDAL_MAX,
                                self.launch_hold * self._LAUNCH_HOLD_GROWTH,
                            )
                            self.launch_floor = max(self.launch_floor,
                                                    self.launch_hold)
                    else:
                        # 按实测加速度微调，每次最多 ±5%，把原来每秒 20% 的
                        # 阶跃拆成 0.25 s 一次的小步，减少起步“一顿一顿”。
                        error = accel_ref - self.accel_filtered
                        factor = 1.0 + max(-self._LAUNCH_HOLD_TRIM_MAX,
                                           min(self._LAUNCH_HOLD_TRIM_MAX,
                                               self._LAUNCH_HOLD_TRIM_GAIN * error))
                        self.launch_hold = max(
                            self.launch_floor * 0.95,
                            min(self._LAUNCH_PEDAL_MAX,
                                self.launch_hold * factor),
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
                error = accel_ref - self.accel_filtered
                factor = 1.0 + max(-0.15, min(0.02,
                                             self._LAUNCH_TRIM_GAIN * error * step_s))
                self.launch_pedal = max(self.launch_floor,
                                        min(self._LAUNCH_PEDAL_MAX,
                                            self.launch_pedal * factor))
            return self._apply_pedal(self.launch_pedal, step_s)

        self.launch_timer += step_s
        if self.launch_timer >= self._LAUNCH_PROBE_HOLD_S:
            if self.accel_filtered < self._LAUNCH_ACCEL_LOW_RATIO * accel_des:
                if self._LAUNCH_PROBE_MODE == "step":
                    # 已知 breakaway 踏板后，接近阈值时改用更细的步进，
                    # 减小越过静摩擦瞬间的速度阶跃（平台 |a| ≤ 5 限值）。
                    step = self._LAUNCH_PEDAL_STEP
                    if (self._SIGNAL
                            and self.breakaway_pedal > 1.2 * self._LAUNCH_PEDAL_MIN
                            and self.launch_pedal
                            >= 0.85 * self.breakaway_pedal):
                        step = self._LAUNCH_PEDAL_STEP_FINE
                    self.launch_pedal = min(self._LAUNCH_PEDAL_MAX,
                                            self.launch_pedal + step)
                else:
                    self.launch_pedal = min(self._LAUNCH_PEDAL_MAX,
                                            self.launch_pedal * self._LAUNCH_PEDAL_GROWTH)
            elif self.accel_filtered > self._LAUNCH_ACCEL_HIGH_RATIO * accel_des:
                self.launch_pedal = max(self._LAUNCH_PEDAL_MIN,
                                        self.launch_pedal * self._LAUNCH_PEDAL_SHRINK)
            self.launch_timer = 0.0
        probe = self.launch_pedal
        if probe > self._LAUNCH_PROBE_PULSE_THRESHOLD and self.launch_timer >= self._LAUNCH_PROBE_PULSE_S:
            probe *= self._LAUNCH_FIRST_MOVE_RATIO
        return self._apply_pedal(probe, step_s)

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

    def _pedal_command(self, accel_des: float, speed: float, step_s: float,
                       brake_only: bool = False) -> tuple[float, float]:
        target = self._tracking_pedal(accel_des)
        if brake_only or accel_des < 0.0 or self.last_target <= 0.05:
            self._clear_rolling_response()
            self.pedal = min(self.pedal, 0.0)
            target = min(target, 0.0)
        elif speed >= self._ROLLING_MIN_SPEED_MPS and (not self.ramp_active or speed >= 4.9):
            target = self._rolling_request(target, accel_des, speed, step_s)
        throttle, brake = self._apply_pedal(target, step_s)
        if speed < 0.05 and accel_des <= 0.0:
            self.pedal = min(self.pedal, 0.0)
            throttle, brake = 0.0, max(0.0, -self.pedal)
        return throttle, brake

    def _clear_rolling_response(self) -> None:
        self._rolling_pedal = 0.0
        self._rolling_elapsed = 0.0
        self._rolling_demand = 0.0

    def _rolling_request(self, target: float, accel_des: float, speed: float, step_s: float) -> float:
        predicted_speed = speed + max(0.0, self.accel_filtered) * self._PEDAL_RESPONSE_S
        if predicted_speed > self.last_target + 0.03:
            self._clear_rolling_response()
            return 0.0
        if self._rolling_elapsed == 0.0:
            self._rolling_start_speed = speed
        self._rolling_elapsed += step_s
        self._rolling_demand += accel_des * step_s
        blend = max(0.0, min(1.0, (speed - 4.9) / 2.6))
        window = self._LOW_SPEED_DRIVE_RESPONSE_S + blend * (
            self._DRIVE_RESPONSE_S - self._LOW_SPEED_DRIVE_RESPONSE_S
        )
        recovering = (self.recovery_rise_per_s > 0.0 and not self.ramp_active
                      and 1.8 <= speed < 5.5 and self.last_target - predicted_speed > 0.45
                      and accel_des > 0.5 and self.accel_filtered < 1.2)
        if recovering:
            window = min(window, 0.15)
        if self._rolling_elapsed >= window:
            observed_gain = speed - self._rolling_start_speed
            error = (self._rolling_demand - observed_gain) / self._rolling_elapsed
            if error > 0.12:
                # 跨出低速区后，持续偏差应在仍滚动时补偿，避免掉到起步阈值。
                rate = self._DRIVE_RISE_PER_S + blend * (self._FAST_DRIVE_RISE_PER_S - self._DRIVE_RISE_PER_S)
                if recovering:
                    rate = max(rate, self.recovery_rise_per_s)
                if speed < self._ROLLING_MIN_SPEED_MPS and self._rolling_pedal < 0.015:
                    rate = self._START_RISE_PER_S
                pedal_limit = self._DRIVE_PEDAL_MAX + blend * (self._FAST_DRIVE_PEDAL_MAX - self._DRIVE_PEDAL_MAX)
                self._rolling_pedal = min(
                    pedal_limit,
                    max(target, self._rolling_pedal) + rate * self._rolling_elapsed * min(1.0, error / 0.5),
                )
            elif error < -0.12:
                self._rolling_pedal = max(0.0, self._rolling_pedal - self._DRIVE_FALL_PER_S * self._rolling_elapsed)
            self._rolling_elapsed = 0.0
            self._rolling_demand = 0.0
        if speed >= self._ROLLING_MIN_SPEED_MPS and self.accel_filtered > max(1.5, accel_des):
            self._rolling_pedal = max(0.0, self._rolling_pedal - self._DRIVE_FALL_PER_S * step_s)
        return max(target, self._rolling_pedal)

    def _tracking_pedal(self, accel_des: float) -> float:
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
        return target

    def _apply_pedal(self, target: float, step_s: float, *,
                     slew_per_s: float | None = None) -> tuple[float, float]:
        if slew_per_s is None:
            slew_per_s = self._PEDAL_SLEW_PER_S
        max_step = slew_per_s * step_s
        change = max(-max_step, min(max_step, target - self.pedal))
        self.pedal += change
        return max(0.0, self.pedal), max(0.0, -self.pedal)


class ForwardPedalTracker(PedalTracker):
    """普通前进油门跟踪，从起步到滚动共用同一份补油状态。"""

    _PRESET = "forward"
    _USE_LAUNCH_PROBE = False
    _MIN_THROTTLE_GAIN = 260.0
    _MIN_NORMAL_BRAKE_GAIN = 30.0
    _CREEP_SPEED_MPS = 0.20
    _RAMP_WAIT_SPEED_MPS = _CREEP_SPEED_MPS
    _CREEP_WAIT_S = 0.30
    _START_PEDAL = 0.007
    _STATIONARY_PEDAL_MAX = 0.0074  # 静止时滚动补油的封顶，与 StandingStart 的 MAX_START_THROTTLE 一致
    _HANDOFF_MAX = 0.025
    _ROLLING_SEED = 0.0
    _BRAKE_ECHO_RELEASED = 0.02
    _ROLLING_MIN_SPEED_MPS = _CREEP_SPEED_MPS
    _LOW_SPEED_DRIVE_RESPONSE_S = PedalTracker._DRIVE_RESPONSE_S

    def __init__(self) -> None:
        super().__init__()
        self._creep_elapsed = 0.0
        self._launch_moving = False

    def update(
        self, target_speed_mps: float, speed_mps: float, step_s: float,
        emergency_decel_mps2: float | None = None, *,
        brake_only: bool = False, crossing: bool = False,
        throttle_echo: float | None = None, brake_echo: float | None = None,
    ) -> tuple[float, float]:
        blocked = (brake_only or emergency_decel_mps2 is not None
                   or target_speed_mps <= 0.05
                   or (brake_echo is not None and brake_echo > self._BRAKE_ECHO_RELEASED))
        speed = abs(speed_mps)
        if (not self._has_sample and not blocked and speed >= self._CREEP_SPEED_MPS
                and self._handoff_pedal == 0.0 and throttle_echo is not None
                and throttle_echo < 0.5):
            # 只继承巡航量级。上一段的动力补偿或满油门脉冲不能带入新场景。
            self.prepare_handoff(speed, min(self._HANDOFF_MAX, throttle_echo))
        return super().update(
            target_speed_mps, speed, step_s, emergency_decel_mps2,
            brake_only=blocked, crossing=crossing,
        )

    def resync(self, pedal: float, speed_mps: float, *, keep_accel: bool = False) -> None:
        super().resync(pedal, speed_mps, keep_accel=keep_accel)
        self._creep_elapsed = 0.0

    def accept_launch(self, speed: float, throttle: float) -> None:
        """承接 ``StandingStart`` 交接：以破静摩擦踏板作为滚动起点。"""
        self.resync(throttle, speed)
        self.ramp_active = True
        self.ramped_target = self.last_target = speed
        self._launch_moving = True

    def _pedal_command(self, accel_des: float, speed: float, step_s: float,
                       brake_only: bool = False) -> tuple[float, float]:
        if brake_only or accel_des < 0.0 or self.pedal < 0.0 or self.last_target <= 0.05:
            self._creep_elapsed = 0.0
            self._launch_moving = False
            if not self.emergency_braking:
                self.brake_gain = max(self._MIN_NORMAL_BRAKE_GAIN, self.brake_gain)
            throttle, brake = super()._pedal_command(
                accel_des, speed, step_s, brake_only or self.pedal < 0.0,
            )
            limited_brake = limit_stop_brake(brake, speed)
            if brake != limited_brake:
                brake = limited_brake
                self.pedal = -brake
            return throttle, brake

        if speed < self._CREEP_SPEED_MPS and self._creep_elapsed < self._CREEP_WAIT_S:
            self._creep_elapsed += step_s
            return self._apply_pedal(0.0, step_s)
        self._creep_elapsed = self._CREEP_WAIT_S

        seed = self._ROLLING_SEED * min(1.0, speed / 2.0)
        self._rolling_pedal = max(self._START_PEDAL, self._rolling_pedal, seed)
        self.throttle_gain = max(self._MIN_THROTTLE_GAIN, self.throttle_gain)
        target = self._rolling_request(self._tracking_pedal(accel_des), accel_des, speed, step_s)
        if speed >= 0.015:
            self._launch_moving = True
        if not self._launch_moving:
            # 破静摩擦前滚动补油封顶，避免油门爬升越过 0.0074 造成起步尖峰；
            # 首次移动后解除封顶，之后即使回显抖动到 0 也不再重置，让滚动补油正常爬升。
            target = min(target, self._STATIONARY_PEDAL_MAX)
            self._rolling_pedal = min(self._rolling_pedal, self._STATIONARY_PEDAL_MAX)
        return self._apply_pedal(target, step_s)


class SoftLaunchPedalTracker(PedalTracker):
    """柔和起步版：更大的探测步进和更长的保持窗口（03/04/05）。"""

    _PRESET = "soft"
    _LAUNCH_HOLD_MODE = "stall"
    _LAUNCH_PEDAL_GROWTH = 1.35
    _LAUNCH_PROBE_HOLD_S = 0.20
    _LAUNCH_HOLD_WINDOW_S = 1.0
    _LAUNCH_HOLD_STALL_SPEED_MPS = 0.10
    _LAUNCH_HOLD_GROWTH = 1.2


class SignalPedalTracker(PedalTracker):
    """信号路口版：小油门等幅探测，支持红灯保持和路口加速（25/26）。"""

    _PRESET = "signal"
    _SIGNAL = True
    _LAUNCH_PROBE_MODE = "step"
    _LAUNCH_PEDAL_MIN = 0.004
    _LAUNCH_PEDAL_STEP = 0.00045
    _LAUNCH_PEDAL_MAX = 0.045
    _LAUNCH_FIRST_MOVE_RATIO = 0.70
    _LAUNCH_HOLD_FLOOR_RATIO = 0.60


class SmoothRoadPedalTracker(SignalPedalTracker):
    """环岛和十字路口按低速踏板响应调度油门与刹车；高速降低增益下限。"""

    _LAUNCH_PROBE_HOLD_S = 0.20
    _LAUNCH_FIRST_MOVE_RATIO = 0.65
    _LAUNCH_HOLD_FLOOR_RATIO = 0.55
    _ACCEL_COMMAND_MAX = 0.90
    _DECEL_COMMAND_MAX = 1.80
    _BRAKE_GAIN_INIT = 34.0
    _GAIN_LEARN_RATE = 0.12
    # 保留紧急减速目标和踏板接入速度，限制执行滞后中叠加的反馈制动力。
    _EMERGENCY_FEEDBACK_GAIN = 0.20
    _MIN_THROTTLE_GAIN = 260.0
    _MIN_BRAKE_GAIN = 30.0
    _THROTTLE_APPLY_PER_S = 0.018
    _THROTTLE_RELEASE_PER_S = 0.12
    _BRAKE_APPLY_PER_S = 0.40
    _BRAKE_RELEASE_PER_S = 0.80
    # 平台低速踏板增益很高，高速明显降低。原来固定 260 的油门增益下限
    # 在 25 km/h 会把油门压到 0.001–0.004，车辆会一路滑行到 0；这里按
    # 车速把下限从 260 平滑降到 10，低速平顺性保留，高速能给出足够油门。
    _HIGH_SPEED_GAIN_KNEE_MPS = 4.0       # 约 14.4 km/h 开始过渡
    _THROTTLE_GAIN_FADE_SPAN_MPS = 2.5    # 到 6.5 m/s（约 23.4 km/h）完成
    _HIGH_SPEED_GAIN_FLOOR = 10.0
    _HIGH_SPEED_THROTTLE_APPLY_PER_S = 0.15

    def _learn_pedal_gain(self, applied_pedal: float, accel_mps2: float) -> None:
        super()._learn_pedal_gain(applied_pedal, accel_mps2)
        # 踏板尚在起效的滞后帧会低估增益，防止连续补油或补刹放大下一段响应。
        self.throttle_gain = max(self._MIN_THROTTLE_GAIN, self.throttle_gain)
        self.brake_gain = max(self._MIN_BRAKE_GAIN, self.brake_gain)

    def _throttle_gain_for_speed(self, speed_mps: float) -> float:
        speed = abs(float(speed_mps))
        if speed <= self._HIGH_SPEED_GAIN_KNEE_MPS:
            return self._MIN_THROTTLE_GAIN
        ratio = min(
            1.0,
            (speed - self._HIGH_SPEED_GAIN_KNEE_MPS)
            / self._THROTTLE_GAIN_FADE_SPAN_MPS,
        )
        return (self._MIN_THROTTLE_GAIN
                + (self._HIGH_SPEED_GAIN_FLOOR - self._MIN_THROTTLE_GAIN)
                * ratio)

    def _pedal_command(self, accel_des: float, speed: float, step_s: float,
                       brake_only: bool = False) -> tuple[float, float]:
        # 用速度相关的油门增益，避免高速时沿用低速的大增益把油门压死。
        self.throttle_gain = self._throttle_gain_for_speed(speed)
        return super()._pedal_command(accel_des, speed, step_s, brake_only)

    def _apply_pedal(self, target: float, step_s: float, *,
                     slew_per_s: float | None = None) -> tuple[float, float]:
        if slew_per_s is not None or self.emergency_braking:
            return super()._apply_pedal(target, step_s, slew_per_s=slew_per_s)

        # 先卸掉当前踏板，经过零位再按另一踏板的速率接入。
        if self.pedal * target < 0.0:
            target = 0.0
        if target > 0.0 or self.pedal > 0.0:
            if (target > self.pedal
                    and abs(self.last_speed) > self._HIGH_SPEED_GAIN_KNEE_MPS):
                # 高速油门需要较快建立，否则从 0.001 爬到维持油门要 1.8 s，
                # 车会先掉 0.5 m/s 再恢复；低速仍保持原来的平滑速率。
                rate = self._HIGH_SPEED_THROTTLE_APPLY_PER_S
            else:
                rate = (self._THROTTLE_APPLY_PER_S if target > self.pedal
                        else self._THROTTLE_RELEASE_PER_S)
        else:
            rate = self._BRAKE_APPLY_PER_S if target < self.pedal else self._BRAKE_RELEASE_PER_S
        return super()._apply_pedal(target, step_s, slew_per_s=rate)


class LaunchPedalTracker(PedalTracker):
    """平路起步 + 低速滚动提速预设（任务 1 实测标定）。

    与 :class:`PedalTracker`（standard）的区别：关闭 core 的起步探测，静止
    起步交给 :mod:`aic_algo.core.launch` 的 ``StandingStart``；滚动后只要道路
    目标仍有提速需求就保持正向滚动扭矩，用 0.30 s 窗口的实测速度增量估算
    平均加速度并调整油门，目标约 0.70→1.15 m/s²。预测冲击偏高时暂停补油、
    必要时分级收油并留 0.20 s 观察期；踏板幅值和上升率仍随车速限制。

    适用于平路 D 挡的向前提速，目标车速和制动条件由任务控制器决定。
    """

    _PRESET = "launch"
    _USE_LAUNCH_PROBE = False

    # 低速滚动提速参数，均来自任务 1 平路实跑标定。
    LOW_SPEED_LIMIT_MPS = 2.4
    LOW_SPEED_RELEASE_MPS = 3.3
    LOW_SPEED_THROTTLE_FLOOR = 0.0046
    LOW_SPEED_THROTTLE_MAX = 0.0064
    LOW_SPEED_RISE_PER_S = 0.0024
    LOW_SPEED_FALL_PER_S = 0.004
    LOW_SPEED_TARGET_LEAD_MPS = 0.24
    ROLLING_ACCEL_START_MPS = 1.2
    ROLLING_TARGET_ACCEL_MPS2 = 1.15
    ROLLING_ACCEL_GUARD_MPS2 = 3.0
    ROLLING_ACCEL_HARD_GUARD_MPS2 = 4.5
    ROLLING_FRAME_ACCEL_GUARD_MPS2 = 3.8
    ROLLING_GUARD_THROTTLE = 0.0036
    ROLLING_RESPONSE_WINDOW_S = 0.30
    ROLLING_RECOVERY_S = 0.20
    ROLLING_DROP_WINDOW_S = 0.14
    ROLLING_DROP_SPEED_MPS = 0.035

    def __init__(self) -> None:
        super().__init__()
        self.road_target_speed_mps = 0.0
        self.previous_rolling_speed: float | None = None
        self.rolling_frame_accel = 0.0
        self.rolling_accel_prediction = 0.0
        self.rolling_window_speed: float | None = None
        self.rolling_window_s = 0.0
        self.rolling_pedal = 0.0
        self.rolling_recovery_s = 0.0

    def accept_launch(self, speed: float, throttle: float) -> None:
        self.resync(throttle, speed)
        self.ramp_active = True
        self.ramped_target = self.last_target = speed
        self.previous_rolling_speed = speed
        self.rolling_window_speed = None
        self.rolling_recovery_s = 0.0

    def _ramp_target(self, target: float, speed: float, step_s: float,
                     ramp_rate: float) -> float:
        self.road_target_speed_mps = target
        if self.previous_rolling_speed is not None:
            self.rolling_frame_accel = (speed - self.previous_rolling_speed) / step_s
            self.rolling_accel_prediction = self.rolling_frame_accel + max(
                0.0, self.rolling_frame_accel - self.accel_filtered,
            )
        self.previous_rolling_speed = speed
        rolling = self._rolling_accel_blend(speed)
        if self.ramp_active:
            ramp_rate = max(ramp_rate, self._RAMP_ACCEL_MPS2
                            + (self.ROLLING_TARGET_ACCEL_MPS2 - self._RAMP_ACCEL_MPS2) * rolling)
        reference = super()._ramp_target(target, speed, step_s, ramp_rate)
        if self.ramp_active and speed < self.LOW_SPEED_RELEASE_MPS:
            # 粘滑期间车速暂时不涨时，限制速度参考领先量，避免速度误差持续积累。
            blend = self._low_speed_blend(speed)
            lead = self.LOW_SPEED_TARGET_LEAD_MPS + 0.16 * rolling + 0.29 * blend
            self.ramped_target = reference = min(reference, speed + lead)
        return reference

    def _pedal_command(self, accel_des: float, speed: float, step_s: float,
                       brake_only: bool = False) -> tuple[float, float]:
        wants_accel = self.road_target_speed_mps > speed + 0.35
        rolling = speed >= 0.12 or self.rolling_window_speed is not None
        if (rolling and self._in_low_speed_range(speed) and wants_accel
                and not brake_only and not self.emergency_braking):
            return self._hold_rolling_torque(accel_des, speed, step_s)
        self.rolling_window_speed = None
        self.rolling_recovery_s = 0.0
        return super()._pedal_command(accel_des, speed, step_s, brake_only)

    def _hold_rolling_torque(self, accel_des: float, speed: float,
                             step_s: float) -> tuple[float, float]:
        rolling = self._rolling_accel_blend(speed)
        blend = self._low_speed_blend(speed)
        floor = self.LOW_SPEED_THROTTLE_FLOOR + 0.0006 * rolling
        ceiling, rise = self._rolling_throttle_limits(rolling, blend)
        opening_window = self.rolling_window_speed is None
        if opening_window:
            self.rolling_window_speed = speed
            self.rolling_window_s = 0.0
            self.rolling_pedal = max(floor, self.pedal)

        if self.rolling_accel_prediction >= self.ROLLING_ACCEL_GUARD_MPS2:
            self.rolling_recovery_s = self.ROLLING_RECOVERY_S
            self.rolling_window_speed = speed
            self.rolling_window_s = 0.0
            self.rolling_pedal = min(self.rolling_pedal, self.pedal)
            if self.rolling_frame_accel >= self.ROLLING_FRAME_ACCEL_GUARD_MPS2:
                self.rolling_pedal *= 0.65
            elif self.rolling_accel_prediction >= self.ROLLING_ACCEL_HARD_GUARD_MPS2:
                self.rolling_pedal = max(min(self.rolling_pedal, self.ROLLING_GUARD_THROTTLE),
                                         self.rolling_pedal - 0.010 * step_s)
        elif self.rolling_recovery_s > 0.0:
            self.rolling_recovery_s -= step_s
            self.rolling_window_speed = speed
        else:
            # 等当前踏板作用一个短窗，再按实际速度增量补油或缓收油。
            if not opening_window:
                self.rolling_window_s += step_s
            losing_speed = (
                self.rolling_window_s >= self.ROLLING_DROP_WINDOW_S
                and self.rolling_window_speed - speed >= self.ROLLING_DROP_SPEED_MPS
                and self.rolling_frame_accel < 0.0
                and self.accel_filtered < 0.0
            )
            if self.rolling_window_s >= self.ROLLING_RESPONSE_WINDOW_S or losing_speed:
                measured = (speed - self.rolling_window_speed) / self.rolling_window_s
                goal = 0.70 + (self.ROLLING_TARGET_ACCEL_MPS2 - 0.70) * rolling
                correction = max(-self.LOW_SPEED_FALL_PER_S, min(
                    rise, (0.0036 + 0.010 * blend) * (goal - measured),
                ))
                self.rolling_pedal = max(floor, self.rolling_pedal + correction * self.rolling_window_s)
                self.rolling_window_speed = speed
                self.rolling_window_s = 0.0

        self.rolling_pedal = min(self.rolling_pedal, ceiling)
        target = self.rolling_pedal
        if self.rolling_recovery_s <= 0.0:
            # 过渡到巡航时逐渐引入普通速度环的油门请求。
            target = max(target, blend * self._tracking_pedal(accel_des))
        return self._apply_pedal(target, step_s)

    def _apply_pedal(self, target: float, step_s: float, *,
                     slew_per_s: float | None = None) -> tuple[float, float]:
        speed = self.last_speed
        if target > 0.0 and self._in_low_speed_range(speed):
            rolling = self._rolling_accel_blend(speed)
            blend = self._low_speed_blend(speed)
            ceiling, rise = self._rolling_throttle_limits(rolling, blend)
            target = min(target, ceiling, max(self.pedal, 0.0) + rise * step_s)
        return super()._apply_pedal(target, step_s, slew_per_s=slew_per_s)

    def _rolling_throttle_limits(self, rolling: float, blend: float) -> tuple[float, float]:
        ceiling = self.LOW_SPEED_THROTTLE_MAX + 0.0016 * rolling + 0.0184 * blend
        rise = self.LOW_SPEED_RISE_PER_S + 0.0028 * rolling + 0.0222 * blend
        return ceiling, rise

    def _in_low_speed_range(self, speed: float) -> bool:
        return speed < self.LOW_SPEED_RELEASE_MPS

    def _low_speed_blend(self, speed: float) -> float:
        return max(0.0, (speed - self.LOW_SPEED_LIMIT_MPS)
                   / (self.LOW_SPEED_RELEASE_MPS - self.LOW_SPEED_LIMIT_MPS))

    def _rolling_accel_blend(self, speed: float) -> float:
        return max(0.0, min(1.0, (speed - self.ROLLING_ACCEL_START_MPS)
                           / (self.LOW_SPEED_LIMIT_MPS - self.ROLLING_ACCEL_START_MPS)))


class CalibratedLaunchPedalTracker(LaunchPedalTracker):
    """按任务标定静止油门及滚动上限，复用限速行驶的低速速度环。"""

    START_THROTTLE: float
    MAX_START_THROTTLE: float
    START_PROBE_WAIT_S = 0.70
    HANDOFF_SPEED_MPS = 0.35
    PROBE_WINDOW_DRIFT_M = 0.0
    RECOVER_SLOW_ROLL = False
    ROLLING_THROTTLE_GAIN = 0.0
    RESTART_PEDAL_MAX = 0.0
    LOW_SPEED_RISE_PER_S = 0.0018
    ROLLING_ACCEL_GUARD_MPS2 = 2.2
    ROLLING_ACCEL_HARD_GUARD_MPS2 = 2.8
    ROLLING_FRAME_ACCEL_GUARD_MPS2 = 3.4
    ROLLING_GUARD_THROTTLE = 0.0028

    def __init__(self) -> None:
        super().__init__()
        self.standing_start: StandingStart | ProgressStart | None = self._new_standing_start()
        self.low_speed_control_active = True

    def _new_standing_start(self) -> StandingStart | ProgressStart:
        return StandingStart(
            start_throttle=self.START_THROTTLE,
            max_start_throttle=self.MAX_START_THROTTLE,
            boost_after_s=self.START_PROBE_WAIT_S,
            rolling_throttle=self.LOW_SPEED_THROTTLE_FLOOR,
            probe_stationary_speed_mps=0.03,
            handoff_speed_mps=self.HANDOFF_SPEED_MPS,
            probe_window_drift_m=self.PROBE_WINDOW_DRIFT_M,
            recover_slow_roll=self.RECOVER_SLOW_ROLL,
        )

    def start_from_rest(self, *, progress_m: float, speed: float, target_speed: float,
                        elapsed_s: float, gear_echo: str | None,
                        brake_echo: float | None,
                        throttle_echo: float | None = None) -> tuple[float, str] | None:
        allowed_target = min(target_speed, self.speed_ceiling_mps)
        if allowed_target <= max(0.05, speed):
            if self.standing_start is not None and self.standing_start.throttle > 0.0:
                self.standing_start = None
            return None
        if (self.standing_start is None and speed < 0.03 and self.stall_time >= 0.25
                and self.pedal <= self.RESTART_PEDAL_MAX):
            self.standing_start = self._new_standing_start()
        launch = self.standing_start
        if launch is None:
            return None
        phase = launch.update(
            progress_m=progress_m, speed=speed, target_speed=allowed_target,
            elapsed_s=elapsed_s,
            throttle_echo=throttle_echo,
            drive_ready=gear_echo in (None, "D")
            and max(brake_echo or 0.0, self.brake_echo) <= 0.01,
        )
        if phase is not None:
            return launch.throttle, phase
        self.standing_start = None
        if launch.throttle > 0.0:
            self.accept_launch(speed, launch.throttle)
            return self.pedal, "交接低速控制"
        return None

    def _rolling_throttle_limits(self, rolling: float, blend: float) -> tuple[float, float]:
        rolling_ceiling = self.LOW_SPEED_THROTTLE_MAX + self.ROLLING_THROTTLE_GAIN * rolling
        ceiling = rolling_ceiling + (0.0264 - rolling_ceiling) * blend
        rise = self.LOW_SPEED_RISE_PER_S + 0.0028 * rolling + 0.009 * blend
        return ceiling, rise

    def _apply_pedal(self, target: float, step_s: float, *,
                     slew_per_s: float | None = None) -> tuple[float, float]:
        if self.ramp_active and 3.3 <= self.last_speed < 4.65 and target > self.pedal >= 0.0:
            # 接回巡航后仍留一段给油斜坡，避免执行滞后把两段油门叠成峰值。
            target = min(target, self.pedal + 0.012 * step_s)
            if self.rolling_accel_prediction >= self.ROLLING_ACCEL_GUARD_MPS2:
                target = self.pedal
        return super()._apply_pedal(target, step_s, slew_per_s=slew_per_s)

    def _in_low_speed_range(self, speed: float) -> bool:
        # 退出后允许少量回落，保留带速入场继承的巡航油门。
        limit = self.LOW_SPEED_RELEASE_MPS if self.low_speed_control_active else self.LOW_SPEED_LIMIT_MPS
        self.low_speed_control_active = speed < limit
        return self.low_speed_control_active


class JunctionLaunchPedalTracker(CalibratedLaunchPedalTracker):
    """丁字路口实跑使用的静止起步和低速滚动标定。"""

    START_THROTTLE = 0.0042
    MAX_START_THROTTLE = 0.0056
    LOW_SPEED_THROTTLE_FLOOR = 0.0032
    LOW_SPEED_THROTTLE_MAX = 0.0044
    LOW_SPEED_RISE_PER_S = 0.0024
    HANDOFF_SPEED_MPS = 0.18
    ROLLING_THROTTLE_GAIN = 0.0012
    ROLLING_RESPONSE_WINDOW_S = 0.24


class ProgressLaunchPedalTracker(JunctionLaunchPedalTracker):
    """汇入与切出按实际前移交接，蠕行时连续调节油门。"""

    def __init__(self) -> None:
        super().__init__()
        self.still_since = None
        self.still_station = 0.0
        self.recent_roll_speed = 0.0

    def _new_standing_start(self) -> ProgressStart:
        return ProgressStart(self.START_THROTTLE, self.MAX_START_THROTTLE)

    def start_from_rest(self, *, progress_m, speed, target_speed, elapsed_s,
                        gear_echo, brake_echo, throttle_echo=None):
        if self.standing_start is None and speed < 0.03 and min(target_speed, self.speed_ceiling_mps) > 0.05:
            if self.still_since is None or abs(progress_m - self.still_station) > 0.003:
                self.still_since, self.still_station = elapsed_s, progress_m
            elif elapsed_s - self.still_since >= 0.45:
                self.standing_start = self._new_standing_start()
                self.still_since = None
        else:
            self.still_since = None
        return super().start_from_rest(progress_m=progress_m, speed=speed, target_speed=target_speed,
                                       elapsed_s=elapsed_s, gear_echo=gear_echo, brake_echo=brake_echo,
                                       throttle_echo=throttle_echo)

    def accept_launch(self, speed: float, throttle: float) -> None:
        super().accept_launch(speed, throttle)
        # 已通过位移确认滚动，首帧低于 0.12 m/s 也直接接续速度反馈窗口。
        self.rolling_window_speed = speed
        self.rolling_window_s = 0.0
        self.rolling_pedal = throttle
        self.recent_roll_speed = speed

    def _hold_rolling_torque(self, accel_des: float, speed: float,
                             step_s: float) -> tuple[float, float]:
        # 蠕行时速度回显反复落到零。只回到刚达到过的速度时，用滤波加速度；
        # 继续创出新速度或单帧冲击较大时，沿用原有预测保护。
        if (self.ramp_active and speed < 0.40 and speed <= self.recent_roll_speed + 0.012
                and self.rolling_frame_accel < self.ROLLING_FRAME_ACCEL_GUARD_MPS2):
            self.rolling_accel_prediction = min(self.rolling_accel_prediction, max(0.0, self.accel_filtered))
        self.recent_roll_speed = (max(speed, self.recent_roll_speed - 0.12 * step_s)
                                  if self.ramp_active and speed < 0.40 else 0.0)
        return super()._hold_rolling_torque(accel_des, speed, step_s)


class CalibratedForwardPedalTracker(CalibratedLaunchPedalTracker, ForwardPedalTracker):
    """真实静止按标定起步，已有滚动油门时按原前进控制接管。"""

    def __init__(self) -> None:
        super().__init__()
        self._rolling_handoff = False

    def prepare_handoff(self, speed_mps: float, throttle: float) -> None:
        super().prepare_handoff(speed_mps, throttle)
        if not self._has_sample:
            self._rolling_handoff = self._handoff_pedal > self.LOW_SPEED_THROTTLE_MAX

    def _in_low_speed_range(self, speed: float) -> bool:
        if self._rolling_handoff:
            self._rolling_handoff = (
                speed >= 0.65 and not self.ramp_active and self.pedal > 0.0
            )
            if self._rolling_handoff:
                return False
        return super()._in_low_speed_range(speed)


class CurvePedalTracker(CalibratedLaunchPedalTracker):
    """按加速度误差增减当前踏板，保留弯中维持车速所需的扭矩。"""

    _SPEED_GAIN = 1.35
    _FF_GAIN = 0.80
    _CURVE_ACCEL_MAX = ROAD_ROLLING_ACCEL_MPS2
    _CURVE_DECEL_MAX = 1.65
    _COAST_ACCEL_MPS2 = 0.28
    _DRIVE_RELEASE_PER_S = 0.26
    _BRAKE_APPLY_PER_S = 0.22
    _BRAKE_RELEASE_PER_S = 0.42

    def _drive_response_blend(self, speed: float) -> float:
        return max(0.0, min(1.0, (speed - 4.65) / 2.55))

    def _pedal_command(self, accel_des: float, speed: float, step_s: float,
                       brake_only: bool = False) -> tuple[float, float]:
        if self._in_low_speed_range(speed) or self.emergency_braking or self.last_target <= 0.05:
            return super()._pedal_command(accel_des, speed, step_s, brake_only)

        self.rolling_window_speed = None
        self.rolling_recovery_s = 0.0
        if brake_only:
            self.pedal = min(self.pedal, 0.0)

        # 低速油门灵敏，高速的维持扭矩更大。给油速率随车速逐渐放开，
        # 但不给每帧车速误差直接换算成一次较大的踏板阶跃。
        high_speed = self._drive_response_blend(speed)
        drive_rate = 0.016 + 0.105 * high_speed
        drive_response = 0.009 + 0.018 * high_speed
        desired = max(-self._CURVE_DECEL_MAX, min(self._CURVE_ACCEL_MAX, accel_des))
        if brake_only:
            desired = min(0.0, desired)
        # 用部分本帧差分补偿滤波滞后。抗尖峰保护先于下一次补油/加刹生效。
        measured = self.accel_filtered + 0.35 * (self.rolling_frame_accel - self.accel_filtered)
        error = desired - measured
        if self.pedal >= 0.0 and not brake_only:
            # 持续提速时，同一踏板的加速度会随车速升高而衰减。
            # 按已实现的加速度少量增加油门，进入目标车速的响应窗口后撤掉补偿。
            rate = drive_response * error
            if desired > 0.0 and speed + max(0.0, measured) * self._PEDAL_RESPONSE_S < self.last_target:
                rate += 0.007 * high_speed * max(0.0, min(measured, desired))
            if self.rolling_accel_prediction > self.ROLLING_ACCEL_GUARD_MPS2:
                rate = min(rate, drive_response * (self.ROLLING_ACCEL_GUARD_MPS2 - self.rolling_accel_prediction))
            release = self._DRIVE_RELEASE_PER_S * (0.25 + 0.75 * high_speed)
            rate = max(-release, min(drive_rate, rate))
            target = min(self._PEDAL_COMMAND_MAX, self.pedal + rate * step_s)
            if self.pedal > 0.0 or desired >= -self._COAST_ACCEL_MPS2:
                return self._apply_pedal(max(0.0, target), step_s, slew_per_s=max(release, drive_rate))

        # 接入制动前先经过零踏板，并确认滑行仍不足以完成减速。
        if desired < -self._COAST_ACCEL_MPS2:
            rate = max(-self._BRAKE_APPLY_PER_S, min(self._BRAKE_RELEASE_PER_S, 0.065 * error))
            target = max(-self._BRAKE_COMMAND_MAX, min(0.0, self.pedal + rate * step_s))
        else:
            target = 0.0
        return self._apply_pedal(target, step_s, slew_per_s=self._BRAKE_RELEASE_PER_S)


class SignalTurnPedalTracker(CurvePedalTracker):
    """通行时连续调节弯道踏板，停车或让行按原路口控制器响应。"""

    stop_or_yield = False

    def _pedal_command(self, accel_des: float, speed: float, step_s: float,
                       brake_only: bool = False) -> tuple[float, float]:
        if self.stop_or_yield and (accel_des <= 0.0 or brake_only):
            return CalibratedLaunchPedalTracker._pedal_command(self, accel_des, speed, step_s, brake_only)
        return super()._pedal_command(accel_des, speed, step_s, brake_only)
