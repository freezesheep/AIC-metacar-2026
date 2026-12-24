"""车辆停止（附件一 2.2）的横向保持与纵向停车控制，只使用 Python 标准库。

控制目标：沿起点到停止线的直线行驶，让车辆中心停在停止线处，速度与加速度
归零并保持规定时间。纵向采用「速度包络 + 加速度闭环」，起步阶段用探测式油门
适应未知的踏板增益，不对平台动力学做硬编码假设；横向用纯跟踪式航向修正。
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class StopSettings:
    """可调参数集中在此，入口通过构造该对象修改。"""

    cruise_speed_kmh: float = 20.0   # 巡航速度，低于 60 km/h 的默认限速
    accel_mps2: float = 1.2          # 规划加速度，远低于 5 m/s² 的加分明细
    decel_mps2: float = 1.0          # 规划减速度
    stop_margin_m: float = 0.02      # 距停止线该距离内目标速度归零
    hold_time_s: float = 5.0         # 停稳后需要保持的时间
    time_limit_s: float = 100.0      # 单项时限
    hold_enter_speed_mps: float = 0.20   # 进入保持阶段的车速上限
    hold_quiet_speed_mps: float = 0.05   # 计入保持时间所需的低速阈值
    hold_quiet_accel_mps2: float = 0.30  # 计入保持时间所需的加速度阈值

    def __post_init__(self) -> None:
        if not 0.0 < self.cruise_speed_kmh < 60.0:
            raise ValueError("巡航速度应大于 0 且低于默认限速 60 km/h。")
        if not 0.0 < self.accel_mps2 <= 5.0:
            raise ValueError("规划加速度应大于 0 且不超过 5 m/s²。")
        if not 0.0 < self.decel_mps2 <= 5.0:
            raise ValueError("规划减速度应大于 0 且不超过 5 m/s²。")
        if not 0.0 < self.stop_margin_m <= 0.15:
            raise ValueError("停车目标余量应大于 0 且不超过 0.15 m。")
        if self.hold_time_s < 5.0:
            raise ValueError("保持时间不得少于评分要求的 5 s。")
        if not 0.0 < self.time_limit_s <= 100.0:
            raise ValueError("停车单项时限应大于 0 且不超过 100 s。")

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
    parking_gear: bool = False      # 保持阶段锁定驻车挡，抑制近零速蠕行抖动


class StopController:
    """直线停车控制器。

    纵向链路：
    1. 按剩余距离给出速度包络 v_des = min(v_cruise, sqrt(2*a*(rem-margin)))。
    2. 由 v_des 的导数给出前馈加速度，再叠加速度误差反馈得到 a_des。
    3. 起步用极小油门逐级探测，实测加速度不足才放大，避免未知增益下过冲。
    4. 正常行驶用在线估计的踏板增益把 a_des 换算成油门/刹车，并用实测加速度
       闭环，因此同一份代码可适配增益差异很大的仿真端。
    5. 进入目标区且车速足够低后进入保持阶段，累计「低速且低加速度」的时间。
    """

    _SPEED_GAIN = 3.5        # 速度误差到加速度的增益，1/s
    _DECEL_COMMAND_MAX = 2.5  # 下发的最大减速度，m/s²
    _ACCEL_COMMAND_MAX = 1.5  # 下发的最大加速度，m/s²
    _THROTTLE_GAIN_INIT = 400.0  # 正常阶段的初始踏板增益估计，m/s² / 1
    _BRAKE_GAIN_INIT = 20.0
    _GAIN_MIN = 0.5
    _GAIN_MAX = 5000.0
    _GAIN_LEARN_RATE = 0.25
    _GAIN_LEARN_MIN_ACCEL = 0.3  # 加速度响应太弱时样本不可信，不用于学习
    _ACCEL_FILTER_RATE = 0.25
    _PEDAL_SLEW_PER_S = 1.5   # 踏板指令变化率上限，1/s
    _PEDAL_COMMAND_MAX = 0.60 # 油门绝对上限，防止低增益模型被长期打满
    _BRAKE_COMMAND_MAX = 0.80
    _DRAG_ACCEL_MPS2 = 0.15   # 油门前馈里补偿的滚动阻力估计
    _HOLD_BRAKE = 0.75        # 保持阶段制动力：需压住 DRIVE 挡的低速蠕行
    _PARK_SPEED_MPS = 0.05    # 车速低于该值即驻车挡锁定
    _PARK_TIMEOUT_SPEED_MPS = 0.12  # 保持超时后允许锁定的车速上限
    _PARK_AFTER_S = 1.0       # 保持阶段超过该时间仍未完全静止也锁定驻车挡
    _PARK_TOL_M = 0.15        # 停车位置误差在此范围内才允许切换驻车挡
    # 本场景直接从 0.01 油门起步；若仍推不动，再按 ×1.35 放大作为兜底。
    _LAUNCH_START_SPEED_MPS = 0.3
    _LAUNCH_EXIT_SPEED_MPS = 4.0    # 低速段由起步调节器连续控制，避免交接抖动
    _LAUNCH_PEDAL_MIN = 0.01
    _LAUNCH_PEDAL_MAX = 0.15
    _LAUNCH_PEDAL_GROWTH = 1.35
    _LAUNCH_PEDAL_SHRINK = 0.75
    _LAUNCH_PROBE_HOLD_S = 0.20
    _LAUNCH_ACCEL_LOW_RATIO = 0.7   # 实测加速度低于目标的该比例就加大油门
    _LAUNCH_ACCEL_HIGH_RATIO = 1.25  # 实测加速度高于目标的该比例就减小油门
    _LAUNCH_MOVE_SPEED_MPS = 0.03   # 判定已经起步的车速
    _LAUNCH_HOLD_WINDOW_S = 1.0     # 起步油门保持窗口：窗口内不再调整油门
    _LAUNCH_HOLD_STALL_SPEED_MPS = 0.10  # 窗口内速度增量低于该值才放大油门
    _LAUNCH_HOLD_GROWTH = 1.2       # 卡滞时油门的放大倍数
    _LAUNCH_HOLD_UNTIL_SPEED_MPS = 2.0  # 该车速以下保持油门恒定，以上再闭环微调
    _LAUNCH_ACCEL_REF_MPS2 = 0.8    # 保持段之后的参考加速度
    _LAUNCH_TRIM_GAIN = 1.0         # 加速度误差到油门比例的增益，1/(m/s²·s)
    _RAMP_ACCEL_MPS2 = 0.6          # 长距离起步目标车速上升率，限制起步整体加速度
    _RAMP_ACCEL_SHORT_MPS2 = 1.5    # 剩余距离较短时用更快斜坡，避免压缩减速区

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
        self.hold_elapsed = 0.0
        self.stop_error: float | None = None
        self.last_speed = 0.0
        self.accel_filtered = 0.0
        self.pedal = 0.0
        self.throttle_gain = self._THROTTLE_GAIN_INIT
        self.brake_gain = self._BRAKE_GAIN_INIT
        self.launch_pedal = self._LAUNCH_PEDAL_MIN
        self.launch_timer = 0.0
        self.stall_time = 0.0
        self.hold_duration = 0.0
        self.parking = False
        self.ramp_active = False
        self.ramped_target = 0.0
        self.launch_moving = False
        self.launch_hold = self._LAUNCH_PEDAL_MIN
        self.launch_floor = self._LAUNCH_PEDAL_MIN
        self.hold_window_start_speed = 0.0
        self.hold_window_elapsed = 0.0

    # ------------------------------------------------------------------ 主循环
    def update(self, state: VehicleState, elapsed_s: float, step_s: float) -> Control:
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

        # 用相邻帧车速差分估计实际加速度，低通后用于踏板闭环。
        raw_accel = (speed - self.last_speed) / step_s
        self.accel_filtered += self._ACCEL_FILTER_RATE * (raw_accel - self.accel_filtered)
        self.last_speed = speed
        self.stall_time = self.stall_time + step_s if speed < 0.12 else 0.0

        steering = self._lateral_control(state, cross, speed)

        if elapsed_s >= self.settings.time_limit_s:
            self.phase = "超时"
            return self._make_control(0.0, self._HOLD_BRAKE, steering, remaining,
                                      cross, 0.0, speed, "超时")

        # 到点且低速：进入保持阶段。保持阶段不再追速度，只用刹车驻车。
        if self.phase != "保持" \
                and remaining <= self.settings.stop_margin_m + 0.02 \
                and speed <= self.settings.hold_enter_speed_mps:
            self.phase = "保持"
            self.hold_elapsed = 0.0
            self.hold_duration = 0.0
            self.stop_error = abs(remaining)

        if self.phase == "保持":
            self.hold_duration += step_s
            # 低速蠕行时 DRIVE 挡的驱动扭矩会让车在零速附近粘滑抖动，
            # 平台按逐帧车速差算出的 |a| 会一直大幅摆动。停稳后切驻车挡
            # 锁住车身，可让速度与加速度真正归零。
            if not self.parking:
                stopped = speed <= self._PARK_SPEED_MPS
                timed_out = self.hold_duration >= self._PARK_AFTER_S \
                    and speed <= self._PARK_TIMEOUT_SPEED_MPS
                if abs(remaining) <= self._PARK_TOL_M and (stopped or timed_out):
                    self.parking = True
            quiet = speed <= self.settings.hold_quiet_speed_mps \
                and abs(self.accel_filtered) <= self.settings.hold_quiet_accel_mps2
            self.hold_elapsed = self.hold_elapsed + step_s if quiet else 0.0
            self.stop_error = abs(remaining)
            # 制动力经斜坡接入，避免 0.02 → 0.75 的阶跃造成制动尖峰。
            throttle, brake = self._apply_pedal(-self._HOLD_BRAKE, step_s)
            return self._make_control(throttle, brake, 0.0, remaining,
                                      cross, 0.0, speed, "保持",
                                      parking_gear=self.parking)

        # ---------------------------------------------------------- 速度包络
        external_target = self._target_speed(remaining)
        # 起步时目标车速按 0.6 m/s² 斜坡上升，避免平台越过静摩擦后的扭矩
        # 冲高叠加速度误差，形成 4~6 m/s² 的起步尖峰。
        ramp_accel = self._RAMP_ACCEL_MPS2 if remaining > 30.0 else self._RAMP_ACCEL_SHORT_MPS2
        target_speed = self._ramp_target(external_target, speed, step_s, ramp_accel)
        decelerating = external_target < self.settings.cruise_speed_mps - 1e-6
        feed_forward = -self.settings.decel_mps2 if decelerating and speed > 0.05 else 0.0
        accel_des = feed_forward + self._SPEED_GAIN * (target_speed - speed)
        accel_des = max(-self._DECEL_COMMAND_MAX, min(self._ACCEL_COMMAND_MAX, accel_des))

        # 低速且速度目标仍较高，说明需要起步或从短暂停顿中恢复：用探测油门。
        # 若车辆在途中被阻力拖停（速度长时间低于 0.12 m/s），也重新进入探测，
        # 避免增益估计偏大时一直给小油门却推不动车。
        starting = speed < self._LAUNCH_START_SPEED_MPS \
            and external_target >= self._LAUNCH_START_SPEED_MPS and accel_des > 0.3
        restarting = self.phase != "起步" and self.stall_time >= 0.3 \
            and external_target > 0.1
        keeping_launch = self.phase == "起步" \
            and speed < self._LAUNCH_EXIT_SPEED_MPS \
            and external_target > speed + 0.2
        if keeping_launch or starting or restarting:
            if self.phase != "起步":
                self.phase = "起步"
                self.launch_moving = False
                self.launch_hold = self._LAUNCH_PEDAL_MIN
                self.launch_floor = self._LAUNCH_PEDAL_MIN
                self.hold_window_start_speed = 0.0
                self.hold_window_elapsed = 0.0
                if speed < 0.1:
                    self.launch_pedal = self._LAUNCH_PEDAL_MIN
                    self.launch_timer = 0.0
            throttle, brake = self._launch_step(accel_des, speed, step_s)
            return self._make_control(throttle, brake, steering, remaining, cross,
                                      target_speed, speed, "起步")

        self._learn_pedal_gain(self.pedal, self.accel_filtered)
        throttle, brake = self._pedal_command(accel_des, speed, step_s)
        self.phase = "接近" if not decelerating else "减速"
        return self._make_control(throttle, brake, steering, remaining, cross,
                                  target_speed, speed, self.phase)

    # -------------------------------------------------------------- 纵向子功能
    def _target_speed(self, remaining_m: float) -> float:
        usable = remaining_m - self.settings.stop_margin_m
        if usable <= 0.0:
            return 0.0
        return min(self.settings.cruise_speed_mps,
                   math.sqrt(2.0 * self.settings.decel_mps2 * usable))

    def _ramp_target(self, target: float, speed: float, step_s: float, accel_mps2: float) -> float:
        """低速起步时按固定加速度抬升目标车速。

        平台越过静摩擦后可能瞬间给出 4~5 m/s²。斜坡限制目标车速的上升率，
        并在实测车速被平台冲高时让目标跟随实测值，避免速度环反向刹车。
        """
        if not self.ramp_active and speed < 2.0 and target - speed > 1.0:
            self.ramp_active = True
            self.ramped_target = speed
        if not self.ramp_active:
            return target
        if speed < 0.1:
            # 车还没真正移动时不让斜坡空跑，否则探测 2 s 后目标已抬高 1 m/s
            # 以上，车一动速度环又会补出 1~2 m/s²。
            self.ramped_target = min(target, max(self.ramped_target, 0.3))
            return self.ramped_target
        if target <= speed + 0.3:
            self.ramp_active = False
            self.ramped_target = target
            return target
        if speed > self.ramped_target:
            self.ramped_target = speed
        self.ramped_target = min(target, self.ramped_target + accel_mps2 * step_s)
        return self.ramped_target

    def _launch_step(self, accel_des: float, speed: float, step_s: float) -> tuple[float, float]:
        """起步探测：静止时逐级放大油门；车动后围绕参考加速度平滑微调油门。"""
        moving = speed > self._LAUNCH_MOVE_SPEED_MPS
        if moving:
            if not self.launch_moving:
                self.launch_moving = True
                # 越过静摩擦后先保持油门恒定：平台低速扭矩对 0.001 级
                # 油门阶跃都会产生明显冲击，低速段不做连续微调。
                self.launch_hold = self.launch_pedal
                self.launch_floor = self.launch_pedal
                self.hold_window_start_speed = speed
                self.hold_window_elapsed = 0.0

            if speed < self._LAUNCH_HOLD_UNTIL_SPEED_MPS:
                self.hold_window_elapsed += step_s
                if self.hold_window_elapsed >= self._LAUNCH_HOLD_WINDOW_S:
                    if speed - self.hold_window_start_speed < self._LAUNCH_HOLD_STALL_SPEED_MPS:
                        self.launch_hold = min(self._LAUNCH_PEDAL_MAX,
                                               self.launch_hold * self._LAUNCH_HOLD_GROWTH)
                        self.launch_floor = max(self.launch_floor, self.launch_hold)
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
                self.launch_pedal = min(self._LAUNCH_PEDAL_MAX,
                                        self.launch_pedal * self._LAUNCH_PEDAL_GROWTH)
            elif not moving and self.accel_filtered > self._LAUNCH_ACCEL_HIGH_RATIO * accel_des:
                self.launch_pedal = max(self._LAUNCH_PEDAL_MIN,
                                        self.launch_pedal * self._LAUNCH_PEDAL_SHRINK)
            self.launch_timer = 0.0
        return self._apply_pedal(self.launch_pedal, step_s)

    def _learn_pedal_gain(self, applied_pedal: float, accel_mps2: float) -> None:
        """根据「上一帧踏板 → 当前加速度」更新踏板增益估计。

        只使用足够明显的样本，且对样本做上下限裁剪，避免延迟帧和噪声把估计
        带偏。增益的含义是 1 单位踏板对应的稳态加速度。
        """
        if abs(applied_pedal) < 4e-3 or abs(accel_mps2) < self._GAIN_LEARN_MIN_ACCEL:
            return
        # 踏板与加速度必须同号：指令延迟会让「上一帧油门」对应到刹车响应，
        # 若仍用该样本会把增益估计拉到下限。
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
        # 单帧样本受延迟影响可能偏离数倍，限制每次允许的修正范围。
        sample = max(0.5 * gain, min(2.0 * gain, sample))
        sample = max(self._GAIN_MIN, min(self._GAIN_MAX, sample))
        learned = gain + self._GAIN_LEARN_RATE * (sample - gain)
        if applied_pedal > 0.0:
            self.throttle_gain = learned
        else:
            self.brake_gain = learned

    def _pedal_command(self, accel_des: float, speed: float, step_s: float) -> tuple[float, float]:
        """把期望加速度换算为油门/刹车。正踏板表示油门，负踏板表示刹车。"""
        if accel_des >= 0.0:
            gain = max(self.throttle_gain, self._GAIN_MIN)
            # 前馈抵消滚动阻力，反馈校正模型误差。
            target = (accel_des + self._DRAG_ACCEL_MPS2) / gain
            target += 0.35 * (accel_des - self.accel_filtered) / gain
            target = max(0.0, min(self._PEDAL_COMMAND_MAX, target))
        else:
            gain = max(self.brake_gain, self._GAIN_MIN)
            target = accel_des / gain
            target += 0.35 * (accel_des - self.accel_filtered) / gain
            target = max(-self._BRAKE_COMMAND_MAX, min(0.0, target))

        throttle, brake = self._apply_pedal(target, step_s)
        # 低速时避免残留油门指令把车顶出停止线。
        if speed < 0.05 and accel_des <= 0.0:
            self.pedal = min(self.pedal, 0.0)
            throttle, brake = 0.0, max(0.0, -self.pedal)
        return throttle, brake

    def _apply_pedal(self, target: float, step_s: float) -> tuple[float, float]:
        max_step = self._PEDAL_SLEW_PER_S * step_s
        change = max(-max_step, min(max_step, target - self.pedal))
        self.pedal += change
        return max(0.0, self.pedal), max(0.0, -self.pedal)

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
