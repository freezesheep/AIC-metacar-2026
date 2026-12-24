"""纵向踏板控制：把期望车速换算为油门/刹车，并在线适应平台踏板增益。

平台低速踏板增益可能比离线模型高上千倍，因此起步用极小油门逐级探测；
正常行驶用「上一帧踏板 → 实测加速度」估计增益，再按期望加速度换算踏板。
本模块不依赖任何场景几何，可被跟随、停车等控制复用。
"""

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
    _LAUNCH_MIN_TARGET_MPS = 0.05   # 泊车蠕行目标（约 0.22 m/s）也要走起步限幅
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

    def begin_launch(self) -> None:
        """停车换段后重新允许走起步蠕行/探测，避免直接大油门起步。

        平台在停车后再起步时，普通速度环会按速度误差给油，实测容易冒出
        3 m/s² 以上的尖峰（22:34 检查点停车后精修起步 3.33 m/s²）。重新
        置起步标志，让下一段先零油门蠕行/小步探测。
        """
        self.creep_moved = False
        self.launch_moving = False
        self.creep_elapsed = 0.0
        self.pedal = self.last_target = self.stall_time = 0.0
        self.ramp_active = False
        self.kick_remaining = 0.0
        self.phase = "跟踪"

    def reset(self) -> None:
        self.__init__()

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
                                       self.launch_pedal * 0.82)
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
