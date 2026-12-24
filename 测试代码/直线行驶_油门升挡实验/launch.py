"""平地前进起步控制。输入车速、沿路线的位置和仿真步长。"""

from dataclasses import dataclass
import math


def clip(value: float, lower: float, upper: float) -> float:
    return min(max(value, lower), upper)


@dataclass(frozen=True)
class LaunchSettings:
    acceleration_mps2: float = 0.85
    jerk_mps3: float = 1.10
    probe_start: float = 0.0040
    probe_first_dwell_s: float = 3.0
    probe_step: float = 0.00025
    probe_limit: float = 0.0105
    rolling_throttle: float = 0.00465
    rolling_rise_per_s: float = 0.00045

    def __post_init__(self) -> None:
        if not (0.2 <= self.acceleration_mps2 <= 2.0
                and 0.2 <= self.jerk_mps3 <= 4.0
                and 0.0 < self.probe_start < self.probe_limit <= 0.020
                and 0.30 <= self.probe_first_dwell_s <= 8.0
                and 0.0 < self.probe_step <= 0.001
                and 0.0 < self.rolling_throttle <= self.probe_limit
                and 0.0 < self.rolling_rise_per_s <= 0.0035):
            raise ValueError("起步参数超出适用范围，请检查加速度、加加速度和油门设置。")


@dataclass(frozen=True)
class Pedals:
    throttle: float
    brake: float
    phase: str
    frame_accel: float | None = None
    filtered_accel: float = 0.0
    target_accel: float = 0.0
    filtered_jerk: float = 0.0
    motion_confirmed: bool = False


class SmoothLaunch:
    CREEP_S = 0.30
    PROBE_DWELL_S = 0.30
    ROLLING_WINDOW_S = 0.65
    RELEASE_RATE_PER_S = 0.012
    ACCEL_FILTER_S = 0.18
    LOW_SPEED_MPS = 2.4
    MAX_STEP_S = 0.25

    def __init__(self, settings: LaunchSettings) -> None:
        self.settings = settings
        self.pedal = 0.0
        self.target_accel = 0.0
        self.accel = 0.0
        self.previous_speed: float | None = None
        self.origin_m: float | None = None
        self.wait_s = 0.0
        self.release_s = 0.0
        self.probe_s = 0.0
        self.rolling_pedal: float | None = None
        self.rolling_sample: tuple[float, float] | None = None
        self.rolling_s = 0.0
        self.stalled_s = 0.0
        self.tracking = False

    def update(self, speed: float, progress_m: float, target_speed: float,
               step_s: float, *, in_drive: bool, brake_released: bool) -> Pedals:
        if (not all(map(math.isfinite, (speed, progress_m, target_speed, step_s)))
                or not 0.0 <= step_s <= self.MAX_STEP_S
                or speed < 0.0 or target_speed <= 0.0):
            raise ValueError("车速、位置或仿真步长无效，已停止起步控制。")

        frame_accel = None
        filtered_jerk = 0.0
        if self.previous_speed is not None and step_s > 0.0:
            frame_accel = (speed - self.previous_speed) / step_s
            change = (frame_accel - self.accel) * step_s / (self.ACCEL_FILTER_S + step_s)
            self.accel += change
            filtered_jerk = change / step_s
        self.previous_speed = speed
        if not in_drive or (self.rolling_pedal is None and not brake_released):
            if self.rolling_pedal is not None:
                raise ValueError("行驶中失去 D 挡。")
            self.wait_s += step_s
            self.release_s = 0.0
            self.probe_s = 0.0
            self.origin_m = progress_m
            self.pedal = 0.0
            if self.wait_s > 2.0:
                raise ValueError("平台未在 2 s 内回显 D 挡及刹车释放。")
            phase = "等待松刹车"
        else:
            phase = self._drive(speed, progress_m, target_speed, step_s)
        return Pedals(max(0.0, self.pedal), max(0.0, -12.0 * self.pedal), phase,
                      frame_accel, self.accel, self.target_accel, filtered_jerk,
                      self.rolling_pedal is not None)

    def _drive(self, speed: float, progress_m: float, target_speed: float,
               step_s: float) -> str:
        if self.rolling_pedal is None:
            if self.origin_m is None:
                self.origin_m = progress_m
            advance = progress_m - self.origin_m
            if advance < -0.10:
                raise ValueError("起步时沿赛道方向后溜超过 0.10 m。")
            # 旧日志静止时速度回显最高 0.006 m/s。首次前进约 1 mm 时已达到 0.020 m/s。
            if speed < 0.015 or advance < 0.0008:
                return self._probe(step_s)
            self.rolling_pedal = min(self.pedal, self.settings.rolling_throttle)

        # 在低速区只保持或缓慢补油。延迟加速度反馈留到稳定滚动后使用。
        if not self.tracking:
            near_target = speed >= 0.85 * target_speed
            if not near_target and (speed < self.LOW_SPEED_MPS or self.accel > 1.4):
                return self._roll(speed, progress_m, step_s)
            self.tracking = True
            self.target_accel = clip(self.accel, 0.0, self.settings.acceleration_mps2)

        desired = clip(0.85 * (target_speed - speed), -0.85, self.settings.acceleration_mps2)
        ramp = self.settings.jerk_mps3 * step_s
        self.target_accel += clip(desired - self.target_accel, -ramp, ramp)
        error = self.target_accel - self.accel
        correction = math.copysign(max(0.0, abs(error) - 0.13), error)
        rate = clip(0.0034 * correction, -0.003, 0.0035)
        braking = speed > self.LOW_SPEED_MPS and (self.pedal < 0.0 or speed > target_speed + 0.40)
        floor = -0.012 if braking else 0.0
        self.pedal = clip(self.pedal + rate * step_s, floor, 0.024)
        return "速度跟踪"

    def _probe(self, step_s: float) -> str:
        self.release_s += step_s
        if self.release_s < self.CREEP_S:
            return "松刹车蠕行"
        if self.pedal == 0.0:
            self.pedal = self.settings.probe_start
        else:
            self.probe_s += step_s
            dwell = (self.settings.probe_first_dwell_s if self.pedal == self.settings.probe_start
                     else self.PROBE_DWELL_S)
            if self.pedal >= self.settings.probe_limit:
                if self.probe_s >= 1.4:
                    raise ValueError("达到探测油门上限后仍未起步，请查看逐帧日志。")
            elif self.probe_s >= dwell:
                self.pedal = min(self.settings.probe_limit, self.pedal + self.settings.probe_step)
                self.probe_s = 0.0
        return "逐级探测"

    def _roll(self, speed: float, progress_m: float, step_s: float) -> str:
        if self.pedal > self.rolling_pedal:
            self.pedal = max(self.rolling_pedal, self.pedal - self.RELEASE_RATE_PER_S * step_s)
            return "衔接油门"

        if self.rolling_pedal < self.settings.rolling_throttle:
            # 0.004 油门已经能起步。首动后逐步提高驱动力，避免一直停留在慢速爬行区。
            self.rolling_pedal = min(self.settings.rolling_throttle,
                                     self.rolling_pedal + self.settings.rolling_rise_per_s * step_s)
            self.pedal = self.rolling_pedal
            return "低速缓提油门"

        if self.rolling_sample is None:
            self.rolling_sample = (speed, progress_m)
            return "低速稳油门"
        self.rolling_s += step_s
        if self.rolling_s >= self.ROLLING_WINDOW_S:
            previous_speed, previous_progress = self.rolling_sample
            stalled = speed < 0.12 and progress_m - previous_progress < 0.025
            self.stalled_s = self.stalled_s + self.rolling_s if stalled else 0.0
            if speed - previous_speed < 0.05:
                if self.rolling_pedal >= self.settings.probe_limit and self.stalled_s >= 1.4:
                    raise ValueError("低速稳油门已到上限，车辆仍未恢复移动。")
                increment = 0.00030 if stalled else 0.00015
                if self.rolling_pedal < 0.004:
                    increment = 0.00060  # 零油门自然蠕行时也能逐步建立驱动力。
                self.rolling_pedal = min(self.settings.probe_limit, self.rolling_pedal + increment)
            self.pedal = self.rolling_pedal
            self.rolling_sample = (speed, progress_m)
            self.rolling_s = 0.0
        return "低速稳油门"
