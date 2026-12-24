"""平地低速离线车模。只接收执行器命令，不使用控制器的目标速度或加速度。

实跑数据范围及校验误差见 artifacts/patrol/plant_fit.json。经验模型无法重现
碰撞、轮胎打滑、换挡冲击或平台物理引擎的全部瞬态。
"""
from collections import deque
import math
from random import Random


class Plant:
    """以 GNSS 点为位置，yaw 逆时针为正，speed 是车身纵向有符号速度。"""

    axle_offset = 1.45

    def __init__(self, x=0., y=0., yaw=0., speed=0., gear=3, delay_s=.12, gain=1.,
                 *, jitter_s=.015, seed=0, startup_s=0.):
        if min(delay_s, jitter_s, startup_s) < 0 or gain <= 0 or gear not in range(4):
            raise ValueError("车模参数无效")
        self.x, self.y, self.yaw = float(x), float(y), float(yaw)
        self.speed, self.gear = float(speed), gear
        self.t = self.accel = self.peak_accel = 0.
        self.throttle = self.brake = self.steering = 0.
        self.delay_s, self.jitter_s, self.gain = delay_s, jitter_s, gain
        self.startup_s = startup_s
        self._rng = Random(seed)
        self._queue = deque()
        self._target = (gear, 0., 0., 0.)
        self._drive = self._braking = 0.

    def sample(self):
        """返回既有日志格式。GNSS 的 ori_z 是顺时针角度。"""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        lateral = self.axle_offset * self.speed * self._curvature()
        return {
            "pose_gnss": dict(pos_x=self.x, pos_y=self.y, pos_z=0.,
                              vel_x=self.speed*c - lateral*s, vel_y=self.speed*s + lateral*c,
                              vel_z=0., ori_x=0., ori_y=0., ori_z=(-math.degrees(self.yaw)) % 360),
            "main_vehicle": dict(id=16162, speed=self.speed, gear=self.gear,
                                 throttle=self.throttle, brake=self.brake, steering=self.steering,
                                 length=4.814, width=2.18, height=1.908,
                                 brake_lights_on=self.brake > 0, left_blinker_on=False,
                                 right_blinker_on=False, hazard_lights_on=False, headlights_on=False),
            "scene_status": dict(sub_scene_name="sub-vla_IllegalParkingDetection_03-1",
                                 used_time=self.t, time_limit=120., end_point=None),
        }

    def step(self, command, dt):
        """一条命令保持 dt 秒，按实际到达顺序在积分子步间切换。"""
        gear = command["gear"]
        controls = (command["throttle"], command["brake"], command["steering"])
        if (gear not in range(4) or dt <= 0 or
                not all(math.isfinite(v) for v in (dt, *controls))):
            raise ValueError("车模时间步长或控制命令无效")
        throttle, brake, steer = controls
        delay = self.delay_s + self._rng.uniform(-self.jitter_s, self.jitter_s)
        due = max(self.t + max(0., delay), self._queue[-1][0] if self._queue else self.t)
        self._queue.append((due, (gear, min(1., max(0., throttle)),
                                  min(1., max(0., brake)), min(1., max(-1., steer)))))
        end = self.t + dt
        while self.t < end:
            while self._queue and self._queue[0][0] <= self.t:
                _, self._target = self._queue.popleft()
            next_t = min(end, self.t + .01, self._queue[0][0] if self._queue else end)
            self._advance(next_t - self.t)
            self.t = next_t

    def _curvature(self):
        return -self.steering * (.24 + .038 * abs(self.steering))

    def _advance(self, dt):
        gear, throttle, brake, steer = self._target
        # P 或反向切挡只在接近静止时生效，不能直接把行驶速度清零。
        if gear == 0 or abs(self.speed) < .05 or (gear == 1 and self.speed > 0) or (
                gear == 2 and self.speed < 0):
            self.gear = gear
        self.steering += (steer - self.steering) * (1. - math.exp(-dt / .03))
        self.throttle, self.brake = throttle, brake
        turn = self.steering ** 2
        direction = (0, 1, -1, 0)[self.gear]
        # 实跑油门在 0.005 附近出现显著非线性。制动、惯性与滚阻单独计算。
        demand = 900. * max(0., throttle - .0051 - .002 * turn)
        # 九轮起步时约 0.007 油门的实测峰值为 3 m/s² 左右，高于行驶中。
        # 低速附加驱动力随车速消退。gain 仍作用于总驱动力，峰值没有截断。
        launch = min(1., max(0., (.75 - abs(self.speed)) / .40))
        drive = direction * (demand + launch * min(1.7, 1.1 * demand))
        if self.t < self.startup_s or self.gear != gear:
            drive = 0.
        response = 1. - math.exp(-dt / .06)
        self._drive += (drive - self._drive) * response
        self._braking += (42. * brake - self._braking) * response
        resistance = .25 + 1.2 * turn + self.gain * self._braking
        if self.gear == 3:
            resistance += 4.
        v0 = self.speed
        unbraked = v0 + self.gain * self._drive * dt
        # 阻力只耗散能量，符号跨零时不能因制动产生反向驱动力。
        self.speed = math.copysign(max(0., abs(unbraked) - resistance * dt), unbraked)
        self.accel = (self.speed - v0) / dt
        self.peak_accel = max(self.peak_accel, abs(self.accel))
        distance = .5 * (v0 + self.speed) * dt
        change = distance * self._curvature()
        mid = self.yaw + .5 * change
        lateral = self.axle_offset * 2 * math.sin(.5 * change)
        self.x += distance * math.cos(mid) - lateral * math.sin(mid)
        self.y += distance * math.sin(mid) + lateral * math.cos(mid)
        self.yaw = (self.yaw + change + math.pi) % math.tau - math.pi
