"""纵向踏板控制：把期望车速换算为油门/刹车，并在线适应平台踏板增益。

平台低速踏板增益可能比离线模型高上千倍，因此起步用极小油门逐级探测；
正常行驶用「上一帧踏板 → 实测加速度」估计增益，再按期望加速度换算踏板。
本模块不依赖任何场景几何，可被跟随、停车等控制复用。
"""

import math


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
    _LAUNCH_EXIT_SPEED_MPS = 4.0    # 低速段一直由起步调节器控制，避免交接抖动
    # 从小油门用等幅步进探测，限制起步及红灯后的重新起步冲击。
    _LAUNCH_PEDAL_MIN = 0.004
    _LAUNCH_PEDAL_STEP = 0.00045
    _LAUNCH_PEDAL_STEP_FINE = 0.00015
    _LAUNCH_PEDAL_MAX = 0.045
    _LAUNCH_PEDAL_SHRINK = 0.75
    _LAUNCH_PROBE_HOLD_S = 0.15
    _LAUNCH_ACCEL_LOW_RATIO = 0.7
    _LAUNCH_ACCEL_HIGH_RATIO = 1.25
    _LAUNCH_MOVE_SPEED_MPS = 0.03   # 判定已经起步的车速
    _LAUNCH_HOLD_WINDOW_S = 0.25    # 低速段每 0.25 s 微调一次，避免 1 s 大阶跃
    _LAUNCH_HOLD_TRIM_GAIN = 0.5    # 加速度误差到油门比例的增益
    _LAUNCH_HOLD_TRIM_MAX = 0.05    # 每次最多调整 ±5%
    _LAUNCH_HOLD_UNTIL_SPEED_MPS = 2.0  # 该车速以下用低速微调，以上再进入正常闭环
    _LAUNCH_ACCEL_REF_MPS2 = 0.8    # 低速段参考加速度
    _LAUNCH_TRIM_GAIN = 1.0         # 加速度误差到油门比例的增益，1/(m/s²·s)

    def __init__(self) -> None:
        self.phase = "跟踪"
        self.last_speed = 0.0
        self.last_target = 0.0
        self.accel_filtered = 0.0
        self.pedal = 0.0
        self.throttle_gain = self._THROTTLE_GAIN_INIT
        self.brake_gain = self._BRAKE_GAIN_INIT
        self.launch_pedal = self._LAUNCH_PEDAL_MIN
        self.breakaway_pedal = self._LAUNCH_PEDAL_MIN
        self.launch_timer = 0.0
        self.stall_time = 0.0
        self.feedback_gain = 0.35
        self.ramp_active = False
        self.ramped_target = 0.0
        self.launch_moving = False
        self.launch_hold = self._LAUNCH_PEDAL_MIN
        self.launch_floor = self._LAUNCH_PEDAL_MIN
        self.hold_window_elapsed = 0.0

    def update(
        self,
        target_speed_mps: float,
        speed_mps: float,
        step_s: float,
        emergency_decel_mps2: float | None = None,
        *,
        brake_only: bool = False,
        crossing: bool = False,
    ) -> tuple[float, float]:
        if step_s <= 0.0 or step_s > 1.0:
            raise ValueError("仿真步长应在 (0, 1] s 内。")

        speed = abs(speed_mps)
        raw_accel = (speed - self.last_speed) / step_s
        self.accel_filtered += self._ACCEL_FILTER_RATE * (raw_accel - self.accel_filtered)
        self.last_speed = speed
        self.stall_time = self.stall_time + step_s if speed < 0.12 else 0.0

        # 起步时目标车速按 0.6 m/s² 的斜坡上升，避免低速扭矩越过静摩擦后
        # 继续按 16 km/h 的速度误差给油，形成 4~6 m/s² 的持续加速。
        # 路口加速只在车辆真正动起来后启用，避免 breakaway 瞬间
        # “大油门 + 1.65 m/s²” 在平台上叠加成 5 m/s² 以上冲击。
        crossing_effective = crossing and speed >= 1.0
        external_target_mps = target_speed_mps
        ramp_rate = 1.65 if crossing_effective else self._RAMP_ACCEL_MPS2
        target_speed_mps = self._ramp_target(target_speed_mps, speed, step_s, ramp_rate)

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
        accel_cap = 1.75 if crossing_effective else self._ACCEL_COMMAND_MAX
        accel_des = max(-decel_cap, min(accel_cap, accel_des))

        starting = speed < self._LAUNCH_START_SPEED_MPS \
            and external_target_mps >= self._LAUNCH_START_SPEED_MPS and accel_des > 0.3
        restarting = self.phase != "起步" and self.stall_time >= 0.3 \
            and external_target_mps > 0.1
        keeping_launch = self.phase == "起步" \
            and speed < self._LAUNCH_EXIT_SPEED_MPS \
            and external_target_mps > speed + 0.2
        if not brake_only and (keeping_launch or starting or restarting):
            if self.phase != "起步":
                self.phase = "起步"
                self.launch_moving = False
                self.launch_hold = self._LAUNCH_PEDAL_MIN
                self.launch_floor = self._LAUNCH_PEDAL_MIN
                self.hold_window_elapsed = 0.0
                if speed < 0.1:
                    # 绿灯重启不要直接跳到上次 breakaway 踏板，从 60% 起探测。
                    self.launch_pedal = max(
                        self._LAUNCH_PEDAL_MIN,
                        min(self._LAUNCH_PEDAL_MAX, self.breakaway_pedal * 0.6),
                    )
                    self.launch_timer = 0.0
            return self._launch_step(accel_des, speed, step_s, crossing_effective)

        if speed >= 0.35:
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
        if fixed:
            self.pedal = -brake
            return 0.0, brake
        self.pedal = min(self.pedal, 0.0)
        return self._apply_pedal(-brake, step_s, slew_per_s=0.55)

    def reset(self) -> None:
        self.__init__()

    def _ramp_target(self, target: float, speed: float, step_s: float, ramp_rate: float) -> float:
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
        self.ramped_target = min(target, self.ramped_target + ramp_rate * step_s)
        return self.ramped_target

    def _launch_step(self, accel_des: float, speed: float, step_s: float, crossing: bool) -> tuple[float, float]:
        moving = speed > self._LAUNCH_MOVE_SPEED_MPS
        accel_ref = 1.65 if crossing else self._LAUNCH_ACCEL_REF_MPS2
        if moving:
            if not self.launch_moving:
                self.launch_moving = True
                self.breakaway_pedal = max(self.breakaway_pedal, min(0.009, self.launch_pedal))
                # 越过静摩擦后先保持油门恒定：平台低速扭矩对 0.001 级
                # 油门阶跃都会产生明显冲击，低速段不做连续微调。
                # 越过静摩擦后回退到 70% 油门，避免 breakaway 速度阶跃
                # 叠加成 |a|>5 m/s²；随后由保持窗口按实测加速度微调。
                self.launch_hold = 0.70 * self.launch_pedal
                self.launch_floor = 0.60 * self.launch_hold
                self.hold_window_elapsed = 0.0

            if speed < self._LAUNCH_HOLD_UNTIL_SPEED_MPS:
                self.hold_window_elapsed += step_s
                if self.hold_window_elapsed >= self._LAUNCH_HOLD_WINDOW_S:
                    # 按实测加速度微调，每次最多 ±5%，把原来每秒 20% 的
                    # 阶跃拆成 0.25 s 一次的小步，减少起步“一顿一顿”。
                    error = accel_ref - self.accel_filtered
                    factor = 1.0 + max(-self._LAUNCH_HOLD_TRIM_MAX,
                                       min(self._LAUNCH_HOLD_TRIM_MAX,
                                           self._LAUNCH_HOLD_TRIM_GAIN * error))
                    self.launch_hold = max(self.launch_floor * 0.95,
                                           min(self._LAUNCH_PEDAL_MAX,
                                               self.launch_hold * factor))
                    self.hold_window_elapsed = 0.0
                self.launch_pedal = self.launch_hold
            else:
                if self.accel_filtered > self._GAIN_LEARN_MIN_ACCEL:
                    sample = (self.accel_filtered + self._DRAG_ACCEL_MPS2) / self.launch_pedal
                    sample = max(0.5 * self.throttle_gain,
                                 min(2.0 * self.throttle_gain, sample))
                    self.throttle_gain = 0.8 * self.throttle_gain + 0.2 * sample
                error = accel_ref - self.accel_filtered
                factor = 1.0 + max(-0.15, min(0.02, self._LAUNCH_TRIM_GAIN * error * step_s))
                self.launch_pedal = max(self.launch_floor,
                                        min(self._LAUNCH_PEDAL_MAX,
                                            self.launch_pedal * factor))
            return self._apply_pedal(self.launch_pedal, step_s)

        self.launch_timer += step_s
        if self.launch_timer >= self._LAUNCH_PROBE_HOLD_S:
            if self.accel_filtered < self._LAUNCH_ACCEL_LOW_RATIO * accel_des:
                # 已知 breakaway 踏板后，接近阈值时用更细的步进，减小
                # 越过静摩擦瞬间的速度阶跃（平台 |a| ≤ 5 m/s² 限值）。
                step = self._LAUNCH_PEDAL_STEP
                if (self.breakaway_pedal > 1.2 * self._LAUNCH_PEDAL_MIN
                        and self.launch_pedal >= 0.85 * self.breakaway_pedal):
                    step = self._LAUNCH_PEDAL_STEP_FINE
                self.launch_pedal = min(self._LAUNCH_PEDAL_MAX,
                                        self.launch_pedal + step)
            elif self.accel_filtered > self._LAUNCH_ACCEL_HIGH_RATIO * accel_des:
                self.launch_pedal = max(self._LAUNCH_PEDAL_MIN,
                                        self.launch_pedal * self._LAUNCH_PEDAL_SHRINK)
            self.launch_timer = 0.0
        return self._apply_pedal(self.launch_pedal, step_s)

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
                       brake_only: bool) -> tuple[float, float]:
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
        if brake_only:
            self.pedal = min(self.pedal, 0.0)
            target = min(target, 0.0)
        throttle, brake = self._apply_pedal(target, step_s)
        if speed < 0.05 and accel_des <= 0.0:
            self.pedal = min(self.pedal, 0.0)
            throttle, brake = 0.0, max(0.0, -self.pedal)
        return throttle, brake

    def _apply_pedal(self, target: float, step_s: float, *,
                     slew_per_s: float = _PEDAL_SLEW_PER_S) -> tuple[float, float]:
        max_step = slew_per_s * step_s
        change = max(-max_step, min(max_step, target - self.pedal))
        self.pedal += change
        return max(0.0, self.pedal), max(0.0, -self.pedal)
