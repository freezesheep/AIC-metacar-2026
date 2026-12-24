"""复用平路静止起步和低速滚动控制。"""

import logging
import math

from ...core.longitudinal import CalibratedForwardPedalTracker

log = logging.getLogger(__name__)


class PedalTracker(CalibratedForwardPedalTracker):
    _BRAKE_GAIN_INIT = 36.0
    _MAX_BRAKE_GAIN = 48.0
    _BRAKE_LEARNING_SCALE = 0.20
    _BRAKE_LEARNING_MIN = 0.015
    _SOFT_BRAKE_FEEDBACK = 0.15
    _SOFT_BRAKE_LIMIT_MPS2 = 3.6
    _RELEASE_RISE_PER_S = 0.028
    START_THROTTLE = 0.0048
    # 保留停线再起步的破静摩擦余量，仍从小油门逐级探测。
    MAX_START_THROTTLE = 0.0070
    LOW_SPEED_THROTTLE_FLOOR = 0.0036
    LOW_SPEED_THROTTLE_MAX = 0.0054
    # 放行时车仍在滑行，可能先走滚动控制再停住。允许从该踏板重新探测静摩擦。
    RESTART_PEDAL_MAX = MAX_START_THROTTLE
    rolling_release = False
    RECOVER_SLOW_ROLL = True
    PROBE_WINDOW_DRIFT_M = 0.003
    # 首动保护结束后，稳定前移即可按速度闭环补油，避免停线放行后持续蠕行。
    HANDOFF_SPEED_MPS = 0.16
    START_PROBE_WAIT_S = 0.55
    LOW_SPEED_RISE_PER_S = 0.0028
    ROLLING_RESPONSE_WINDOW_S = 0.24
    ROLLING_THROTTLE_GAIN = 0.0016
    RETRY_PARK = "起步重试驻车"
    STALLED_AT_MAX_S = 0.60
    RETRY_TIMEOUT_S = 1.5
    # 线前重试换挡后留足动力重建时间。线后禁止挂 P，直接观察当前小油门。
    AFTER_PARK_STALL_S = 4.0
    RESTART_RESERVE_S = 7.0
    PROBE_THROTTLES = (0.0074, 0.0080)
    PROBE_HOLD_S = 0.45
    PROBE_TIMEOUT_S = 1.6
    STALL_DRIFT_M = 0.005
    STALL_SPEED_MPS = 0.01

    def __init__(self):
        super().__init__()
        self._stall_origin = None
        self._retry_since = None
        self._parked_since = None
        self._retry_used = False
        self._await_drive = False
        self.park_retry_allowed = False
        self.green_left_s = None
        self._park_confirmed = False
        self._probe_since = None
        self._probe_failed = False
        self._last_retry_sample_s = None

    def _learn_pedal_gain(self, applied_pedal, accel_mps2):
        # 松刹时残余减速仍在，不能把它除以接近零的刹车。制动增益慢于执行延迟更新。
        if applied_pedal < 0.0:
            if -applied_pedal < self._BRAKE_LEARNING_MIN:
                return
            sample = accel_mps2 / applied_pedal
            if not 0.5 * self._MIN_NORMAL_BRAKE_GAIN < sample < 1.5 * self._MAX_BRAKE_GAIN:
                return
        before = self.brake_gain
        super()._learn_pedal_gain(applied_pedal, accel_mps2)
        if applied_pedal < 0.0:
            learned = before + self._BRAKE_LEARNING_SCALE * (self.brake_gain - before)
            self.brake_gain = max(self._MIN_NORMAL_BRAKE_GAIN, min(self._MAX_BRAKE_GAIN, learned))

    def _tracking_pedal(self, accel_des):
        # 刚越过普通减速上限时，避免以紧急反馈反复放大尚未生效的制动。
        # 接近车身冲突时保留 4.5 m/s² 的全部制动请求和原反馈增益。
        if self.emergency_braking and accel_des < 0.0:
            soft = self._SOFT_BRAKE_LIMIT_MPS2
            weight = min(1.0, max(0.0, (-accel_des - soft) / (4.5 - soft)))
            self.feedback_gain = self._SOFT_BRAKE_FEEDBACK + weight * (
                self._EMERGENCY_FEEDBACK_GAIN - self._SOFT_BRAKE_FEEDBACK
            )
        return super()._tracking_pedal(accel_des)

    def _rolling_request(self, target, accel_des, speed, step_s):
        request = super()._rolling_request(target, accel_des, speed, step_s)
        # 跟车接近目标时，松刹后的滞后掉速会被误当成油门不足。分步恢复，已有响应就停加。
        if speed >= self.LOW_SPEED_LIMIT_MPS and self.last_target - speed < 1.0:
            rise = 0.0 if self.rolling_frame_accel > max(accel_des, 1.0) else self._RELEASE_RISE_PER_S
            request = min(request, max(0.0, self.pedal) + rise * step_s)
            self._rolling_pedal = min(self._rolling_pedal, request)
        return request

    def _cancel_probe(self):
        # 一有前移、移交制动或信号失效就撤掉额外油门。首动减半由 StandingStart 执行。
        launch = self.standing_start
        if launch is not None and launch.throttle > self.MAX_START_THROTTLE:
            launch.throttle = self.START_THROTTLE
            launch.drive_time_s = 0.0
        self._stall_origin = self._probe_since = None

    def _stop_probe(self, reason):
        self._cancel_probe()
        self.standing_start = None
        self._probe_failed = True
        log.warning("十字路口绿灯起步探测终止，%s，收油等待下次放行", reason)
        return "起步探测终止"

    def green_retry(self, *, allowed, red_stop, position, speed, elapsed_s,
                    gear_echo, brake_echo, throttle_echo):
        """放行后核实停滞。仅在线前尝试一次 P→D，线后仅允许小步探测。"""
        if red_stop or speed >= self.HANDOFF_SPEED_MPS:
            self._retry_used = self._park_confirmed = self._probe_failed = False
        continuous = (self._last_retry_sample_s is not None
                      and 0.0 < elapsed_s - self._last_retry_sample_s <= 0.20)
        self._last_retry_sample_s = elapsed_s
        if (red_stop or not allowed or not continuous or speed > self.STALL_SPEED_MPS
                or (self._stall_origin is not None
                    and math.dist(position, self._stall_origin[1]) > self.STALL_DRIFT_M)):
            self._cancel_probe()
            self._retry_since = self._parked_since = None
            return None
        if self._probe_failed:
            return "起步探测终止"
        if not self.park_retry_allowed:
            self._retry_since = self._parked_since = None
        if self._await_drive and self._retry_since is None:
            if gear_echo != "D" or brake_echo is None or not 0.0 <= brake_echo <= 0.01:
                return "起步重试等待D挡松刹"
            self._await_drive = False
        if self._retry_since is None:
            launch = self.standing_start
            if (launch is None or launch.moving or launch.throttle < self.MAX_START_THROTTLE
                    or gear_echo != "D" or brake_echo is None or not 0.0 <= brake_echo <= 0.01
                    or throttle_echo is None or not math.isfinite(throttle_echo)):
                self._cancel_probe()
                return None
            if throttle_echo > self.PROBE_THROTTLES[-1] + launch.echo_tolerance:
                return self._stop_probe("油门回显超过探测上限")
            if self._probe_since is not None and elapsed_s - self._probe_since >= self.PROBE_TIMEOUT_S:
                return self._stop_probe("踏板响应超时")
            if abs(throttle_echo - launch.throttle) > launch.echo_tolerance + 1e-9:
                self._stall_origin = None
                return None
            if self._stall_origin is None:
                self._stall_origin = elapsed_s, position
            wait = self.STALLED_AT_MAX_S
            if self._probe_since is not None:
                wait = self.PROBE_HOLD_S
            elif (self.park_retry_allowed and self._park_confirmed
                  and not (self.green_left_s is not None and 0.0 < self.green_left_s <= self.RESTART_RESERVE_S)):
                # 余时充分或无可信倒计时时保守等待。短绿灯仍要求完整的无位移和回显确认。
                wait = self.AFTER_PARK_STALL_S
            if elapsed_s - self._stall_origin[0] < wait:
                return None
            if not self.park_retry_allowed or self._park_confirmed:
                # 原车只回显到千分位。每档必须实际生效并完成整段无位移观察才进下一档。
                for value in self.PROBE_THROTTLES:
                    if value > launch.throttle:
                        if self._probe_since is None:
                            self._probe_since = elapsed_s
                        self._stall_origin = None
                        launch.throttle = value
                        launch.drive_time_s = 0.0
                        log.info("十字路口绿灯起步无位移 | 回显 %.4f | 试探 %.4f", throttle_echo, value)
                        return None
                return self._stop_probe("达到探测上限仍无位移")
            if self._retry_used:
                return None
            self._retry_used = True
            self._retry_since = elapsed_s
            self.standing_start = None
            log.info("十字路口绿灯起步无位移 | 油门回显 %.4f | 收油后尝试一次 P→D", throttle_echo)

        if elapsed_s - self._retry_since >= self.RETRY_TIMEOUT_S:
            log.warning("十字路口起步重试超时，退出驻车请求并等待 D 挡")
        elif gear_echo == "P":
            if self._parked_since is None:
                self._parked_since = elapsed_s
            if elapsed_s - self._parked_since < 0.20:
                return self.RETRY_PARK
            self._park_confirmed = True
            log.info("十字路口起步重试已确认 P 挡，等待 D 挡和刹车释放")
        elif gear_echo == "D" and self._parked_since is None:
            # 油门回零后再交给适配器的 ParkHold 复核静止和挡位。
            if throttle_echo is None or not 0.0 <= throttle_echo <= 0.0005:
                return "起步重试收油"
            self._await_drive = True
            return self.RETRY_PARK
        else:
            return "起步重试等待挡位"
        self._stall_origin = self._retry_since = self._parked_since = None
        return "起步重试回D挡"

    def _new_standing_start(self):
        launch = super()._new_standing_start()
        # 日志中 0.0054 回显为 0.005，按平台千分位的半格确认，仍须等完整观察窗。
        launch.echo_tolerance = 0.0005
        if self._has_sample:
            launch.boost_after_s = 0.28
        return launch

    def _rolling_throttle_limits(self, rolling, blend):
        ceiling, rise = super()._rolling_throttle_limits(rolling, blend)
        # 绿灯时还在滚动却持续掉速，允许反馈环小步越过原 0.0054 上限。
        # 一旦有正加速度就停止扩张，保留原有加速度保护和静止探测。
        if self.rolling_release and not self.ramp_active and self.last_speed >= 0.12:
            recovery = self.MAX_START_THROTTLE if self.accel_filtered <= 0.0 else self.pedal
            ceiling = max(ceiling, min(recovery, self.MAX_START_THROTTLE))
        return ceiling, rise
