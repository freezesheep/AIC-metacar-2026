"""丁字路口起步与出弯踏板控制。"""

from ...core.longitudinal import JunctionLaunchPedalTracker, SignalTurnPedalTracker


class PedalTracker(JunctionLaunchPedalTracker, SignalTurnPedalTracker):
    """起步沿用丁字路口标定，行驶时按加速度反馈逐帧增减油门。"""

    # 保留原速度环增益，避免改变低速交接和让行制动的响应。
    _SPEED_GAIN = JunctionLaunchPedalTracker._SPEED_GAIN
    _FF_GAIN = JunctionLaunchPedalTracker._FF_GAIN
    RESTART_PEDAL_MAX = JunctionLaunchPedalTracker.LOW_SPEED_THROTTLE_MAX + 0.0001
    _BRAKE_RESPONSE_S = 0.30
    _BRAKE_RESPONSE_GAIN = 55.0
    TURN_ROLLING_LIMIT = 0.065
    TURN_RESTART_LIMIT = 0.012

    def __init__(self):
        super().__init__()
        self.emergency_s = 0.0
        self.uphill_pedal_control = False
        self.rolling_turn = False
        self.turn_load = False

    def prepare_turn(self, steering, curvature, speed, target, brake_only):
        """带速过弯沿用行驶中的踏板反馈，真正停下后才能重新探测起步油门。"""
        clear = not (brake_only or self.stop_or_yield) and min(target, self.speed_ceiling_mps) > 0.05
        self.turn_load = clear and (abs(steering) >= 0.12 or abs(curvature) >= 0.03)
        if (not clear and self.standing_start is not None
                and self.standing_start.max_start_throttle > 0.007):
            # 制动、让行或挡位变化后不保留此前带舵探测出的高油门。
            self.standing_start = None
        if not clear or speed < 0.10:
            self.rolling_turn = False
        elif self.turn_load and speed >= self.HANDOFF_SPEED_MPS:
            self.rolling_turn = True
        elif speed >= self.LOW_SPEED_RELEASE_MPS:
            self.rolling_turn = False

    def _in_low_speed_range(self, speed):
        if self.rolling_turn:
            # 转向阻力使车速跌破 2.4 m/s 时，不让平路起步上限突然截断当前油门。
            self.low_speed_control_active = False
            return False
        return super()._in_low_speed_range(speed)

    def _new_standing_start(self):
        start = super()._new_standing_start()
        if self.stall_time >= 0.25:
            # 刹停后速度环可能已有 0.0044 油门，但没有前移。按实发踏板重新探测，
            # 接受平台三位小数回显，避免 0.0046 等指令永远等不到完全相同的值。
            start.start_throttle = max(self.START_THROTTLE, min(self.pedal, self.RESTART_PEDAL_MAX))
            start.max_start_throttle = self.TURN_RESTART_LIMIT if self.turn_load else 0.0070
            if self.turn_load:
                # 只在原地带舵、允许通行且踏板已回显时逐级试探，首动仍按原起步逻辑收油。
                start.boost_after_s = 0.26
            start.echo_tolerance = 0.00051
            start.probe_window_drift_m = 0.003
            start.recover_slow_roll = True
        return start

    def _pedal_command(self, accel_des, speed, step_s, brake_only=False):
        if not self.emergency_braking:
            self.emergency_s = 0.0
            previous = self.pedal
            throttle, brake = super()._pedal_command(accel_des, speed, step_s, brake_only)
            if (self.rolling_turn and not brake_only and throttle > 0.0
                    and speed < self.LOW_SPEED_RELEASE_MPS):
                # 方向盘有负载且仍在掉速时，原来已经给出的油门不能随车速一起缩小。
                # 仅当速度目标允许、两种加速度都确认动力不足时才增加补偿。
                losing = (self.turn_load and previous >= 0.010 and speed >= 0.30
                          and self.last_target > speed + 0.10 and self.accel_filtered < -0.18
                          and self.rolling_frame_accel < 0.0 and accel_des > 0.0)
                if losing:
                    rise = min(0.040, 0.016 - 0.022 * self.accel_filtered)
                    throttle = max(throttle, min(self.TURN_ROLLING_LIMIT, previous + rise * step_s))
                elif speed < self.LOW_SPEED_LIMIT_MPS:
                    rise = 0.004 + 0.012 * speed / self.LOW_SPEED_LIMIT_MPS
                    throttle = min(throttle, max(0., previous) + rise * step_s)
                self.pedal = throttle = min(throttle, max(previous, self.TURN_ROLLING_LIMIT))
            return throttle, brake

        # 立即停车仍优先。等待制动响应时不按滞后的速度误差逐帧叠刹，
        # 持续有危险且减速度不足时，再根据实际减速度继续加压。
        self.emergency_s += step_s
        self.pedal = min(0.0, self.pedal)
        decel = min(4.2, max(0.0, -accel_des))
        if self.emergency_s <= self._BRAKE_RESPONSE_S:
            target = -decel / self._BRAKE_RESPONSE_GAIN
            if self.accel_filtered > -decel:
                target = min(target, self.pedal)
        else:
            correction = (decel + self.accel_filtered) * min(1.0, step_s / self._BRAKE_RESPONSE_S)
            target = min(0.0, max(-self._BRAKE_COMMAND_MAX, self.pedal - correction / self._BRAKE_RESPONSE_GAIN))
        if speed <= .10:
            self.pedal = max(self.pedal, -.10)
            target = max(target, -.10)
        return self._apply_pedal(target, step_s)
