"""停车区训练端单次短程直行。以开场位姿为基准，只使用区域、主车和相机信息。"""
from __future__ import annotations

import math

import cv2
import numpy as np
from metacar import GearMode, VehicleControl
from shapely import box
from shapely.affinity import rotate, translate

import config as cfg
from platform_api import Standstill


ARRIVAL = "目标制动"


def corridor_check(static, msg):
    """保留整段车身扫掠和停车余量。世界坐标以 X 为零，SDK 航向顺时针。"""
    ext = static.vla_extension
    if ext is None or not ext.regions:
        raise ValueError("缺少停车区域，无法核对直行净空")
    if not any(r.type.value == 1 for r in ext.regions):
        raise ValueError("本轮未检测到禁停区，请核对场景")
    car, p = msg.main_vehicle, msg.pose_gnss
    if not all(math.isfinite(v) and v > 0 for v in (car.length, car.width)):
        raise ValueError("主车尺寸无效")
    half_w = car.width / 2 + cfg.SURVEY_MAX_CROSS_M + 0.4
    sweep = box(-car.length/2 - 0.2, -half_w, 4.0 + car.length/2, half_w)
    sweep = translate(rotate(sweep, -p.ori_z, origin=(0, 0)), p.pos_x, p.pos_y)
    for obj in [*ext.regions, *ext.buildings]:
        if not all(math.isfinite(x) for x in (obj.pos_x, obj.pos_y, obj.ori_z, obj.length, obj.width)) \
                or min(obj.length, obj.width) <= 0:
            raise ValueError("建筑或停车区几何无效")
        a, b = obj.length / 2, obj.width / 2
        footprint = translate(rotate(box(-a, -b, a, b), -obj.ori_z), obj.pos_x, obj.pos_y)
        if sweep.distance(footprint) < 1.0:
            raise ValueError("直行及停车范围离已知区域或建筑过近")


def cameras(msg):
    result = {}
    for cam in msg.sensor.ego_rgb_cams:
        ori = cam.orientation
        if not all(math.isfinite(v) for v in (ori.ori_x, ori.ori_y, ori.ori_z, cam.fov)):
            raise ValueError("相机角度无效")
        for name, yaw in (("front", 0), ("right", 90), ("left", 270), ("rear", 180)):
            if abs(math.remainder(ori.ori_z-yaw, 360)) <= 3:
                if name in result or cam.id in result.values():
                    raise ValueError("相机方向或编号重复")
                if name == "front" and any(abs(math.remainder(v, 360)) > 3 for v in (ori.ori_x, ori.ori_y)):
                    raise ValueError("前视相机不是水平安装")
                result[name] = cam.id
    if len(result) != 4:
        raise ValueError("缺少前、右、左、后相机")
    return result


def ground_score(frame):
    """近处路面颜色检查。远处停车排在视野内，不能把整幅画面当通行区域。"""
    small = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA)
    h, s, v = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
    ok = (s < 110) & (v > 45) & (v < 250) & ((s < 26) | (h < 41))
    return min(float(ok[y:y+4, 80-(y-60):80+(y-60)].mean()) for y in range(72, 95, 4))


class SurveyDrive:
    launch_station = 0.0  # 重新起步时以本次停车处为原点，不能把此前里程算作刚起步的位移。

    def __init__(self, static, msg):
        p, car, status = msg.pose_gnss, msg.main_vehicle, msg.scene_status
        self.start, self.scene = status.used_time, status.sub_scene_name
        if not 0 <= self.start <= 2 or not abs(car.speed) <= 0.25:
            raise ValueError("需要从静止开场启动")
        if not all(math.isfinite(v) for v in (p.pos_x, p.pos_y, p.ori_z)):
            raise ValueError("开场定位无效")
        self.limit, self.speed = cfg.SURVEY_DISTANCE_M, cfg.SURVEY_SPEED_MPS
        if not 3 <= self.limit <= 4 or not 0.6 <= self.speed <= 1.2:
            raise ValueError("仅允许 3～4 m 短程，目标速度 0.6～1.2 m/s")
        corridor_check(static, msg)
        self.cams = cameras(msg)
        self.origin = (p.pos_x, p.pos_y)
        self.heading = p.ori_z
        self.c, self.s = math.cos(math.radians(self.heading)), math.sin(math.radians(self.heading))
        self.stage = "开场检查"
        self.station = self.cross = self.yaw_error = 0.0
        self.peak_speed = self.peak_station = self.peak_cross = self.peak_accel = 0.0
        self.ref = self.pedal = 0.0
        self.previous = self.first_move = self.started = self.reason = self.ground = self.accel = None
        self.stale = 0
        self.parked = False
        self.settle = Standstill()
        self.last_progress = (self.start, 0.0)

    def settings(self):
        return dict(distance_m=self.limit, speed_mps=self.speed, spacing_m=cfg.SURVEY_SPACING_M,
                    heading_deg=self.heading, start_xy=list(self.origin), cameras=self.cams,
                    finish_xy=[self.origin[0]+self.limit*self.c, self.origin[1]-self.limit*self.s])

    def telemetry(self):
        return dict(phase=self.stage, progress_m=self.station, offset_m=self.cross,
                    yaw_error_deg=self.yaw_error, accel_mps2=self.accel, target_mps=self.ref,
                    ground_fraction=self.ground, reason=self.reason)

    def result(self):
        return dict(completed=self.parked and self.reason == ARRIVAL and 3 <= self.station <= 4
                    and self.peak_station <= 4, parked=self.parked, reason=self.reason,
                    progress_m=self.station, max_progress_m=self.peak_station,
                    max_abs_cross_m=self.peak_cross, max_speed_mps=self.peak_speed,
                    max_abs_accel_mps2=self.peak_accel)

    def halt(self, reason):
        # 一旦制动，任何原因都不能再次起步。异常优先于普通到站。
        if self.reason is None or (self.reason == ARRIVAL and not self.parked):
            self.reason = reason
        self.stage = "正常制动" if self.reason == ARRIVAL else "保护停车"
        self.ref = self.pedal = 0.0

    def _check(self, msg, images):
        status, p, car = msg.scene_status, msg.pose_gnss, msg.main_vehicle
        t, v = status.used_time, car.speed
        self.ground = self.accel = None
        if status.sub_scene_name != self.scene:
            return "场景切换"
        if not all(math.isfinite(x) for x in (t, p.pos_x, p.pos_y, p.ori_z, v, car.brake, status.time_limit)):
            return "时间、位置或车况无效"
        dx, dy = p.pos_x-self.origin[0], p.pos_y-self.origin[1]
        station, cross = dx*self.c-dy*self.s, dx*self.s+dy*self.c
        if self.previous:
            last, speed, x, y = self.previous
            dt = t-last
            self.stale = self.stale+1 if dt <= 0 else 0
            if dt < 0 or dt > 0.40 or self.stale > 2:
                return "时间回退或帧间隔异常"
            if math.hypot(station-x, cross-y) > 0.12+2.0*dt:
                return "定位跳变"
            if dt > 0:
                self.accel = (v-speed)/dt
                self.peak_accel = max(self.peak_accel, abs(self.accel))
        self.station, self.cross = station, cross
        self.yaw_error = math.remainder(p.ori_z-self.heading, 360)
        self.peak_speed = max(self.peak_speed, abs(v))
        self.peak_station = max(self.peak_station, station)
        self.peak_cross = max(self.peak_cross, abs(cross))
        if self.reason and self.reason != ARRIVAL:
            return self.reason
        if t-self.start >= cfg.SURVEY_TIMEOUT_S or t >= status.time_limit-cfg.RESERVE_S:
            return "测绘超时"
        if station < -0.10 or v < -0.25:
            return "检测到后溜"
        if abs(cross) > cfg.SURVEY_MAX_CROSS_M or abs(self.yaw_error) > cfg.SURVEY_MAX_YAW_DEG:
            return "横向偏差或航向超限"
        if v > cfg.SURVEY_MAX_SPEED_MPS or station > 4:
            return "速度或前移超限"
        if car.gear == GearMode.REVERSE:
            return "非预期倒挡"
        if not self.reason and self.started is not None and car.gear != GearMode.DRIVE:
            return "行驶中挡位变化"
        if cameras(msg) != self.cams:
            return "相机配置变化"
        frames = {im.id: im.frame for im in images}
        for cam in msg.sensor.ego_rgb_cams:
            if cam.id not in self.cams.values():
                continue
            f = frames.get(cam.id)
            if not isinstance(f, np.ndarray) or f.size == 0 or f.dtype != np.uint8 or \
                    f.shape != (cam.image_height, cam.image_width, 3):
                return "相机缺帧或尺寸不符"
        self.ground = ground_score(frames[self.cams["front"]])
        if self.ground < cfg.SURVEY_GROUND_MIN:
            return "前方近处地面异常"
        if self.reason:
            return self.reason
        if station >= self.last_progress[1]+0.08:
            self.last_progress = (t, station)
        if t-self.last_progress[0] > 6:
            return "长时间未前移"
        # 用当前的前向速度预留指令响应和停车距离。绝不以运行秒数替代测距。
        u = max(0.0, v)
        if self.limit-station <= 0.11 + 0.17*u + u*u/(2*cfg.SURVEY_STOP_DECEL):
            return ARRIVAL
        return None

    def stopped_command(self, msg):
        car = msg.main_vehicle
        v = car.speed
        if not math.isfinite(v):
            return VehicleControl(gear=car.gear, brake=0.10)
        if abs(v) > cfg.QUIET_SPEED_MPS:
            self.settle = Standstill()
            if self.reason == ARRIVAL:
                # 上一项 VLA 的制动初估，按实际速度和距离逐帧修正。
                remaining = max(0.045, self.limit-self.station-0.06-0.10*abs(v))
                decel = v*v/(2*remaining)
                brake = min(0.06, max(0.012, (decel-0.25)/45))
            else:
                brake = min(0.25, 0.05+0.045*abs(v))
            return VehicleControl(gear=car.gear, brake=brake)
        cmd = self.settle.update(msg)
        if car.gear == GearMode.PARKING:
            self.parked = True
            self.stage = "已驻车"
        return cmd

    def update(self, msg, images):
        t, car = msg.scene_status.used_time, msg.main_vehicle
        if self.parked:
            return self.settle.update(msg)
        try:
            reason = self._check(msg, images)
        except (TypeError, ValueError, cv2.error) as exc:
            reason = f"传感器异常 {exc}"
        dt = min(max(t-self.previous[0],0),0.15) if self.previous else 0.0
        self.previous = (t, car.speed, self.station, self.cross)
        if reason:
            self.halt(reason)
            return self.stopped_command(msg)
        if t-self.start < 0.5 or car.gear != GearMode.DRIVE:
            if t-self.start > 2.5:
                self.halt("未确认 D 挡")
                return self.stopped_command(msg)
            return VehicleControl(gear=GearMode.DRIVE, brake=cfg.HOLD_BRAKE)
        if self.started is None:
            self.started = t
        age = t-self.started
        if age < 0.16 or car.brake > 0.1 or (self.first_move is None and car.brake > 0.005):
            self.stage = "松刹"
            self.pedal = 0
            return VehicleControl(gear=GearMode.DRIVE)
        if self.first_move is None and (self.station-self.launch_station > 0.025 or car.speed > 0.22):
            self.first_move = t
        moving_s = t-self.first_move if self.first_move is not None else 0
        self.ref = min(self.speed, 0.85+moving_s, math.sqrt(1.7*max(0, self.limit-self.station)))
        error = self.ref-car.speed
        accel = self.accel or 0.0
        brake = 0.0
        # 沿用实采验证过的微油门起步，避免用静止时的噪声积分累加油门。
        if self.first_move is None:
            self.stage = "起步"
            self.pedal = 0.0074 if age >= 2 and abs(car.speed) < 0.03 else 0.007
        elif error < -0.08 or (accel > 2.0 and error < 0.35):
            self.stage = "调速"
            self.pedal = 0
            if error < -0.2:
                brake = min(0.035, -0.018*error)
        elif moving_s < 0.20:
            self.stage = "起步"
            self.pedal = 0.0035
        else:
            self.stage = "低速直行"
            desired = max(-0.8, min(1.0, 1.8*error))
            change = max(-0.002, min(0.00065, 0.006*(desired-accel)*dt))
            self.pedal = min(0.025, max(0.0, self.pedal+change))
            if accel > 2.0:
                self.pedal *= 0.55
            if moving_s < 1.1 or car.speed < 0.12:
                self.pedal = min(0.0074, self.pedal)
        if accel >= 4.2:
            self.pedal = 0
        return VehicleControl(gear=GearMode.DRIVE, throttle=self.pedal, brake=brake)

