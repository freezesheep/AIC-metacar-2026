"""规则 2.16。坐标单位 m，速度 m/s，时间取自仿真时钟。"""

import math
from dataclasses import dataclass

from ...core.longitudinal import PedalTracker, longitudinal_acceleration
from ..slope_parking.longitudinal import Gear, Sample, SlopeDrive


class _ApproachTracker(PedalTracker):
    """坡前有充分减速距离，给踏板回显延迟留出收油余量。"""

    _SPEED_GAIN = 2.0
    _BRAKE_GAIN_INIT = 40.0
    _BRAKE_COMMAND_MAX = 0.065
    _PEDAL_COMMAND_MAX = 0.21
    _PEDAL_RESPONSE_S = 0.32
    _FAST_DRIVE_RISE_PER_S = 0.02

    def _apply_pedal(self, target, step_s, *, slew_per_s=None):
        # 仅限制补油，松油和制动不等待油门爬升。
        if target > 0.0:
            target = min(target, max(0.0, self.pedal) + 0.03 * step_s)
        return super()._apply_pedal(target, step_s, slew_per_s=slew_per_s)


def approach_speed(remaining, speed, cruise):
    """坡道巡航与上游预览使用同一停车包络，单位 m、m/s。"""
    response_distance = 0.35 * max(0.0, speed - 4.9)
    envelope = math.sqrt(2 * 0.75 * max(0.0, remaining - 0.06 - response_distance))
    return min(cruise, max(0.85, envelope))


@dataclass(frozen=True)
class Command:
    phase: str
    throttle: float = 0.0
    brake: float = 1.0
    steering: float = 0.0
    park: bool = False
    held_s: float = 0.0


class HillParking:
    #: 起步阶段：平台在越过静摩擦时把踏板放大成 5~9 m/s² 的速度阶跃，
    #: 而且驱动力建立还有约 0.5 s 的滞后。检测到运动后先把油门压到破静
    #: 摩擦踏板的 25% 保持 0.30 s，越过摩擦过渡区；再以 70% 的维持踏板
    #: 把驱动力慢慢建立起来，直到车速 1.5 m/s 才交还正常闭环。2 m/s 以下
    #: 冻结速度积分。
    LAUNCH_MOVE_SPEED_MPS = 0.02
    LAUNCH_HOLD_RATIO = 0.25
    LAUNCH_HOLD_S = 0.30
    LAUNCH_SUSTAIN_RATIO = 0.70
    LAUNCH_EXIT_SPEED_MPS = 1.5
    LAUNCH_MAX_S = 4.0
    #: 终点前的低速蠕行阻力：平台在 0.5~1.2 m/s 需要约 0.85 m/s² 的额外
    #: 踏板才能维持前进，否则会在距终点 0.5 m 左右提前停住；随后速度
    #: 误差补油时又会触发破静摩擦尖峰（22:57 日志的 6.99/7.67）。
    CREEP_RESISTANCE_MPS2 = 0.85
    CREEP_ZONE_M = 3.0
    CREEP_FADE_SPEED_MPS = (0.8, 1.6)
    #: 终点停车点提前量：规则对位置误差 e 只扣 20*max(e-0.2,0)，提前停下
    #: 比在坡上最后半米反复「停住→补油」安全。停车区一锁到底，不再微调。
    STOP_COMMIT_M = 0.30
    STOP_STALL_ZONE_M = 0.80
    STOP_STALL_SPEED_MPS = 0.08
    #: 终点前 2 m 的近零速油门上限，防止重力前馈在破静摩擦时引起尖峰。
    APPROACH_THROTTLE_ZONE_M = 2.0
    APPROACH_THROTTLE_MAX = 0.014

    def __init__(self, start, end, cruise_kmh, *, hill_start=None):
        if not all(math.isfinite(v) for v in (*start, *end)):
            raise ValueError("起终点坐标无效")
        dx, dy, dz = (b - a for a, b in zip(start, end))
        horizontal = math.hypot(dx, dy)
        if horizontal < 0.1 or not (math.isfinite(cruise_kmh) and cruise_kmh > 0.0):
            raise ValueError("参考直线过短或巡航速度无效")
        self.end = end
        self.ux, self.uy = dx / horizontal, dy / horizontal
        self.heading = math.atan2(dy, dx)
        self.grade = math.atan2(dz, horizontal)
        # 整段平均坡度不能直接当作起步点的局部坡度：本场景起步段是平路，
        # 若按 5° 叠加 0.87 m/s² 的重力前馈，起步油门会越过静摩擦阈值，
        # 平台测到 7 m/s² 以上的加速度。先用 0，行驶 0.6 m 后按实际高差
        # 测量；只有起步就后溜时才立即采用平均坡度先验。
        self.local_grade = 0.0
        self.grade_sample = None
        self.cruise = cruise_kmh / 3.6
        self.hill_start = hill_start
        self.road_tracker = _ApproachTracker()
        self.road_mode = False
        self.fast_approach = False
        self.weak_drive_s = 0.0
        self.climb_assist = False
        self.recovery = None
        self.rollback_hold = False
        self.previous_xy = None
        self.target_mps = 0.0
        self.speed_integral = 0.0
        self.previous_time = None
        self.previous_speed = 0.0
        self.moved = False
        self.launch_base = 0.0
        self.launch_cap = 0.0
        self.launch_hold_s = 0.0
        self.launch_for_s = 0.0
        self.launch_done = False
        self.quiet_since = None
        self.quiet_position = None
        self.finished = False
        self.stopping = False
        self.park_latched = False
        self.command = Command("等待首帧")

    def update(self, t, x, y, yaw, signed_speed, speed, z=None, *, throttle_echo=None):
        """signed_speed 沿行进方向有符号，speed 为车速大小，独立用于驻车确认。"""
        if not all(math.isfinite(v) for v in (t, x, y, yaw, signed_speed, speed)):
            raise ValueError("定位、车速或时间包含无效值")
        if z is not None and not math.isfinite(z):
            raise ValueError("定位高程无效")
        if t < 0 or speed < 0:
            raise ValueError("仿真时间和车速大小必须非负")
        dt = None if self.previous_time is None else t - self.previous_time
        if dt is not None and (dt < 0 or dt > 0.5):
            raise ValueError("仿真帧不连续，无法确认车辆状态")
        if dt == 0:
            return self.command
        accel = longitudinal_acceleration(signed_speed, self.previous_speed, dt)
        self.previous_time, self.previous_speed = t, signed_speed

        dx, dy = self.end[0] - x, self.end[1] - y
        reverse = False
        if self.previous_xy is not None:
            px, py = self.previous_xy
            travel = (x - px) * self.ux + (y - py) * self.uy
            reverse = travel < -0.003 and speed * dt > 0.003
        self.previous_xy = x, y
        if z is not None:
            # 用行驶一段距离的高差估算脚下的坡度，停车时避免放大定位噪声。
            if self.grade_sample is None:
                self.grade_sample = (x, y, z)
            if signed_speed < -0.02 or reverse:
                # 只在没有局部测量时使用整段坡度，避免后溜时把陡坡误当成缓坡。
                if not self.launch_done and abs(self.local_grade) < 0.01:
                    self.local_grade = self.grade
                self.grade_sample = (x, y, z)
            else:
                px, py, pz = self.grade_sample
                advance = (x - px) * self.ux + (y - py) * self.uy
                if abs(advance) >= 0.6:
                    self.local_grade = math.atan2(z - pz, advance)
                    self.grade_sample = (x, y, z)
        remaining = (dx * self.ux + dy * self.uy) / math.cos(self.grade)
        cross = self.uy * dx - self.ux * dy
        self.error_m = math.hypot(remaining, cross)
        # 停车点提前一点并一锁到底：规则对位置误差 e 只扣 20*max(e-0.2,0)，
        # 提前 0.3~0.5 m 只损失几分；但坡上最后半米反复「停住→补油」会
        # 触发破静摩擦尖峰，损失更大。
        stop_distance = 0.19 if signed_speed >= 0.7 else 0.16
        if self.local_grade < 0 and signed_speed > 0:
            # 下坡踏板有响应延迟，车速偏高时须在目标区前就建立制动力。
            stop_distance = max(stop_distance, min(0.6, 0.06 + signed_speed**2 / (2 * 2.2)))
        stop_distance = max(stop_distance, self.STOP_COMMIT_M)
        if remaining <= stop_distance:
            self.stopping = True
        elif remaining <= self.STOP_STALL_ZONE_M \
                and speed <= self.STOP_STALL_SPEED_MPS:
            # 已经在停车点附近几乎停住：直接制动驻车，不再补油微调。
            self.stopping = True
        if self.finished:
            self.command = Command("完成", brake=self.command.brake, park=True, held_s=5.0)
        elif self.stopping:
            self.target_mps = 0.0
            self.command = self._stop(t, x, y, speed, accel, remaining, dt or 0.0)
        elif (self.rollback_hold or self.recovery is not None
              or (self.launch_done and (reverse or (speed < 0.12 and self.local_grade > 0.04)))):
            self.command = self._recover(t, x, y, z, yaw, signed_speed, speed, remaining, throttle_echo)
        else:
            self.quiet_since = None
            self.command = self._approach(remaining, cross, yaw, signed_speed,
                                         dt or 0.0)
        return self.command

    def _recover(self, t, x, y, z, yaw, signed_speed, speed, remaining, throttle_echo):
        """到位前意外停下或后溜。先制动，确认静止后用原有坡起控制重新建立牵引。"""
        if self.recovery is None:
            self.rollback_hold = True
            self.fast_approach = self.climb_assist = False
            self.weak_drive_s = self.speed_integral = 0.0
            self.target_mps = 0.0
            slope = max(-0.55, min(0.55, math.tan(self.local_grade)))
            self.recovery = SlopeDrive((slope * self.ux, slope * self.uy),
                                       hill_start=self.hill_start, resume_uphill=True)
            self.recovery.hill_recovering = True
            self.recovery.recovering_rollback = signed_speed < -0.035
            self.rollback_hold = False
        self.target_mps = min(1.1, self.road_tracker.speed_ceiling_mps,
                              approach_speed(remaining, speed, self.cruise))
        sample = Sample(t, x, y, z or 0.0, yaw, signed_speed, speed, Gear.D, throttle_echo)
        pedals = self.recovery.update(sample, self.target_mps, Gear.D, assist_uphill=True)
        if self.recovery.fault:
            return Command("坡中防溜保护", brake=0.09)
        if self.recovery.motion_established and self.recovery.position_speed > 0.65:
            self.road_tracker.resync(pedals.throttle, speed)
            self.recovery = None
        return Command("坡中恢复/" + pedals.phase, pedals.throttle, pedals.brake)

    def _approach(self, remaining, cross, yaw, speed, dt):
        # 末段按制动距离连续降速。停车区前保留进场速度，避免坡上提前停住再起步。
        approach = approach_speed(remaining, speed, self.cruise)
        target = min(approach, self.road_tracker.speed_ceiling_mps)
        self.target_mps = target
        slowing = approach < self.cruise and approach <= self.road_tracker.speed_ceiling_mps
        error = target - speed
        in_launch = not self.launch_done and self.moved and speed < self.LAUNCH_EXIT_SPEED_MPS \
            and self.launch_for_s < self.LAUNCH_MAX_S
        self.fast_approach = self.fast_approach or speed > 5.05
        # 升挡后平路油门增益明显降低，沿用公共滚动反馈。进坡前退回坡度前馈。
        road_mode = (remaining > 40.0 and abs(self.local_grade) < 0.04
                     and speed > (4.7 if self.road_mode else 4.9))
        if road_mode:
            self.climb_assist = False
            self.weak_drive_s = 0.0
            self.speed_integral = 0.0
            if not self.road_mode and self.road_tracker.last_speed > 0.0:
                self.road_tracker.resync(min(self.command.throttle, 0.02),
                                         self.road_tracker.last_speed, keep_accel=True)
                self.road_tracker.last_target = target
            throttle, brake = self.road_tracker.update(target, speed, dt or 1 / 30)
            throttle = self._launch_limit(throttle, speed, dt)
        else:
            self.road_tracker.observe(speed, dt or 1 / 30)
            throttle, brake = self._slope_pedals(remaining, speed, dt, error, in_launch, slowing)
        self.road_mode = road_mode
        target_heading = self.heading + math.atan2(-cross, max(4.5, 0.65 * abs(speed)))
        heading_error = math.remainder(target_heading - yaw, math.tau)
        steering = max(-0.42, min(0.42, -1.3 * heading_error))
        if self.climb_assist:
            phase = "上坡扭矩补偿"
        elif not self.moved or in_launch or self.launch_hold_s > 0.0:
            phase = "起步"
        else:
            phase = "减速" if slowing else "巡航"
        return Command(phase, throttle, brake, steering)

    def _slope_pedals(self, remaining, speed, dt, error, in_launch, slowing):
        decel = 0.75
        # 起步时冻结积分。减速段只有车速明显低于目标时才学习额外爬坡阻力。
        if (not slowing or error > 0.15) and not in_launch and not (4.7 <= speed <= 4.9 and error > 1.5):
            correction = max(-0.6, min(0.6, error)) * dt
            self.speed_integral = max(-9.0, min(9.0, self.speed_integral + correction))
        feedback = 2.2 * error
        integral_accel = 0.55 * self.speed_integral
        planned_decel = 0.0
        if slowing:
            planned_decel = min(decel, max(0.0, 2 * (speed - 0.75)))
            # 车速达到降速曲线后，巡航时积累的补油不能抵消减速指令。
            # 低于曲线时逐步恢复补油，坡向重力仍由前馈处理。
            integral_accel = min(max(0.0, feedback), max(0.0, integral_accel))
        accel = max(-2.5, min(1.2, feedback - planned_decel)) + integral_accel
        if speed >= 4.7:
            # 升档后的滞后扭矩和低挡平台期的积分不能叠加。
            accel = min(accel, 2.0) - 0.5 * max(0.0, self.road_tracker.accel_filtered - 2.0)
            accel = max(-2.5, accel)
        # 重力沿坡分量提供基础踏板，速度反馈修正局部坡度与阻力的偏差。
        gravity = 9.81 * math.sin(self.local_grade)
        effort = accel + gravity
        # 终点前的低速段补上平台蠕行阻力，避免在距终点半米处提前停住再
        # 补油，触发破静摩擦尖峰。
        if speed > 0.02 and remaining < self.CREEP_ZONE_M:
            fade_start, fade_end = self.CREEP_FADE_SPEED_MPS
            factor = min(1.0, max(0.0, (fade_end - speed)
                                   / (fade_end - fade_start)))
            effort += self.CREEP_RESISTANCE_MPS2 * factor
        throttle = min(1.0, max(0.0, effort / 160.0))
        brake = min(1.0, max(0.0, -effort / 45.0))
        throttle = self._launch_limit(throttle, speed, dt)
        if remaining < self.APPROACH_THROTTLE_ZONE_M:
            # 已在移动时给陡坡留下维持蠕行的油门，接近静止时恢复原上限。
            uphill_throttle = (gravity + self.CREEP_RESISTANCE_MPS2) / 160.0
            moving = min(1.0, max(0.0, speed / self.CREEP_FADE_SPEED_MPS[0]))
            extra_throttle = max(0.0, uphill_throttle - self.APPROACH_THROTTLE_MAX)
            throttle = min(throttle, self.APPROACH_THROTTLE_MAX + moving * extra_throttle)
        # 升挡后减速到 17.2 km/h 以下，驱动力也可能仍然偏弱。确认持续欠速且
        # 已给油仍在过快掉速，才按加速度偏差补偿。起步、下坡和停车不沿用补偿。
        actual = self.road_tracker.accel_filtered
        previous = self.command.throttle
        if (not self.fast_approach or self.local_grade <= 0.055 or speed <= 0.45
                or brake > 0.0 or actual > 2.0 or error < -0.38):
            self.weak_drive_s = 0.0
            self.climb_assist = False
        elif not self.climb_assist:
            weak = (speed < 4.7 and error > 0.25 and previous >= 0.010
                    and actual < -0.90 and remaining > self.APPROACH_THROTTLE_ZONE_M)
            self.weak_drive_s = self.weak_drive_s + dt if weak else 0.0
            self.climb_assist = self.weak_drive_s >= 0.20
        if self.climb_assist:
            desired = max(-2.0, min(0.10, 1.15 * error - planned_decel))
            rate = max(-0.35, min(0.20, 0.16 * (desired - actual)))
            throttle = min(0.29, max(throttle, previous + rate * min(dt, 0.10)))
        return throttle, brake

    def _launch_limit(self, throttle, speed, dt):
        """限制起步瞬间的加速度。

        平台在越过静摩擦的瞬间会把踏板放大成 5~9 m/s² 的速度阶跃，
        驱动力建立还有约 0.5 s 滞后。检测到运动后先把油门压到破静摩擦
        踏板的 25% 保持 0.30 s：靠滞后的驱动力把车速带到 0.7 m/s 以上，
        越过摩擦过渡区；再以 70% 的维持踏板建立驱动力，直到车速
        1.5 m/s 退出起步窗口。
        """
        if self.launch_done:
            return throttle
        if not self.moved:
            if speed <= self.LAUNCH_MOVE_SPEED_MPS:
                return throttle
            self.moved = True
            self.launch_base = max(self.command.throttle, throttle)
            self.launch_cap = self.LAUNCH_HOLD_RATIO * self.launch_base
            self.launch_hold_s = self.LAUNCH_HOLD_S
            self.launch_for_s = 0.0
        if speed >= self.LAUNCH_EXIT_SPEED_MPS \
                or self.launch_for_s >= self.LAUNCH_MAX_S:
            # 起步窗口只开一次：终点前车速再次降到 1.5 m/s 以下时不能
            # 重新套用起步油门上限，否则会把末段维持油门压回 0.007，
            # 车辆在距终点半米处停住、窗口超时后又突然补油。
            self.launch_done = True
            self.launch_hold_s = 0.0
            return throttle
        self.launch_for_s += dt
        if self.launch_hold_s > 0.0:
            self.launch_hold_s = max(0.0, self.launch_hold_s - dt)
            if self.launch_hold_s == 0.0:
                self.launch_cap = self.LAUNCH_SUSTAIN_RATIO * self.launch_base
        return min(throttle, self.launch_cap)

    def _stop(self, t, x, y, speed, accel, remaining, dt):
        # 换 P 的速度随帧间隔收紧，限制锁止瞬间的速度阶跃。P 挡在一次停车内保持。
        if speed <= min(0.035, 1.5 * dt):
            self.park_latched = True
        quiet = (self.error_m <= self.STOP_STALL_ZONE_M + 0.05
                 and speed <= 0.005
                 and accel is not None and abs(accel) <= 0.03)
        if not quiet:
            self.quiet_since = None
        elif (self.quiet_since is None
              or math.dist((x, y), self.quiet_position) > 0.005):
            self.quiet_since, self.quiet_position = t, (x, y)
        held = 0.0 if self.quiet_since is None else t - self.quiet_since
        self.finished = held >= 5.0
        if self.finished:
            phase = "完成"
        elif self.error_m > self.STOP_COMMIT_M + 0.15:
            phase = "目标区外制动"
        else:
            phase = "驻车" if self.park_latched else "制动"
        # 正向停车按可用距离分配制动力。接近零速时平滑转为克服坡向重力的保持力。
        gravity = 9.81 * math.sin(self.local_grade)
        required = speed**2 / (2 * max(0.02, remaining - 0.04))
        decel = max(1.4, min(2.8, required))
        braking = max(0.3, decel - gravity) / 45.0
        holding = (abs(gravity) + 1.0) / 35.0
        blend = max(0.0, min(1.0, 1.0 - speed / 0.18))
        target = braking + blend * (holding - braking)
        previous_brake = self.command.brake if self.command.phase != "等待首帧" else 0.0
        if self.park_latched or self.previous_speed < 0:
            target = holding
            if not self.park_latched:
                phase = "防溜制动"
        elif accel is not None and accel < -3.0:
            # 上一帧已减速过快时释放部分踏板，给平台的 -5 m/s² 下限留余量。
            target = min(target, max(0.0, self.command.brake + (accel + 3.0) / 45.0))
        elif accel is not None and speed > 0.18 and accel > -decel + 0.3:
            # 弱制动模型需要持续补偿踏板增益误差，补偿只在车速仍明显偏高时生效。
            target = max(target, min(0.25, previous_brake + 0.08 * (accel + decel) * dt))
        brake = min(target, previous_brake + 0.65 * dt)
        return Command(phase, brake=brake, park=self.park_latched, held_s=held)
