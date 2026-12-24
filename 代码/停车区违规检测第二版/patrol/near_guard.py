"""近车被画面裁掉时的起步保护。只消费遥测和观测，不修改感知及规划快照。"""
import math

import numpy as np


def with_front_surface(vision, observation):
    """只使用当前前相机已分割且已屏蔽检测框的地面，避开最底部的自车引擎盖。"""
    if observation.get("warnings") or "0" not in observation.get("fresh_cameras", ()):
        return observation
    surfaces = getattr(vision, "surfaces", None)
    if surfaces is None:  # 仅有轨迹的离线回放
        return observation
    surface = surfaces.get("0")
    if not isinstance(surface, np.ndarray) or surface.ndim != 2 or surface.dtype != np.uint8:
        return dict(observation, front_ground_ratio=0.)
    h, w = surface.shape
    patch = surface[int(.65*h):int(.88*h), int(.40*w):int(.60*w)]
    if not patch.size:
        return dict(observation, front_ground_ratio=0.)
    # SurfaceModel 的 1、2、3 分别是地面、黄线、白线。网格和标线同样表明视野恢复。
    ratio = np.count_nonzero((patch >= 1) & (patch <= 3)) / patch.size
    return dict(observation, front_ground_ratio=round(ratio, 3))


class NearGuard:
    def __init__(self):
        self.previous = None
        self.last_front = self.last_near = -math.inf
        self.near_id = self.reason = self.forward = None
        self.clear_since = None
        self.front_ground = None

    def _forward(self, sample):
        pose, car, scene = sample["pose_gnss"], sample["main_vehicle"], sample["scene_status"]
        t = scene["used_time"]
        key = (scene.get("sub_scene_name"), car.get("id"))
        x, y = pose["pos_x"], pose["pos_y"]
        yaw = -math.radians(pose["ori_z"])
        self.forward = None
        if self.previous is not None:
            when, old, ax, ay, angle = self.previous
            dt = t-when
            if key != old or dt < 0. or dt > 1.65 or math.hypot(x-ax, y-ay) > 1.+10.*dt:
                self.__init__()
            elif .001 < dt <= .65:
                angle += .5*math.remainder(yaw-angle, math.tau)
                self.forward = ((x-ax)*math.cos(angle)+(y-ay)*math.sin(angle))/dt
        self.previous = t, key, x, y, yaw

    def _front(self, sample, observation, now):
        """返回新前视是否显示车头仍有邻车。重复图、超时和缺帧都不能证明已清空。"""
        if not observation:
            return None
        if observation.get("warnings") or "tracks" not in observation:
            self.clear_since = None
            return None
        t = sample["scene_status"]["used_time"]
        front_time = observation.get("camera_time_s", {}).get("0")
        stamp = front_time if front_time is not None else t
        if not (self.last_front < stamp <= t <= now and now-stamp <= .35):
            return None
        fresh = observation.get("fresh_cameras")
        new_frame = "0" in fresh if fresh is not None else front_time == t
        if not new_frame and stamp >= t:
            return None
        if new_frame:
            if stamp-self.last_front > .65:
                self.clear_since = None
            self.last_front = stamp
            self.front_ground = observation.get("front_ground_ratio")
        pose, car = sample["pose_gnss"], sample["main_vehicle"]
        yaw = -math.radians(pose["ori_z"])
        c, s = math.cos(yaw), math.sin(yaw)
        occupied = departed = False
        for obj in observation["tracks"]:
            if obj["label"] != "vehicle" or abs(obj.get("missed_s", 0.)-(t-stamp)) > .001:
                continue
            # 控制可能跳过了唯一的新前图。仍记住来自这次采集的近车，不用旧图放行。
            if not new_frame and "0" not in obj.get("cameras", ()):
                continue
            x, y = obj["xy_m"][0]-pose["pos_x"], obj["xy_m"][1]-pose["pos_y"]
            front, side = c*x+s*y, abs(c*y-s*x)
            reach = .5*(car.get("length", 4.81)+obj.get("length_m", 4.82))
            overlap = .5*(car.get("width", 2.18)+obj.get("width_m", 2.18))
            if not (0. < front < reach+1.6 and side < overlap-.2):
                if self.near_id is not None and self.near_id == obj.get("id"):
                    departed = True
                continue
            occupied = True
            # 只用可靠观测启动记忆。近距离重新出现的半框即使换号也不能算作空帧。
            if obj.get("confirmed") or obj.get("confidence", 0.) >= .65:
                self.last_near = stamp
                self.near_id = obj.get("id")
        if not new_frame:
            return None
        if departed and not occupied:
            self.last_near = -math.inf
        return occupied

    def update(self, sample, observation=None, *, source=None):
        """控制时钟记录 GNSS，感知时钟记录近车。近车消失本身不能打断正常行驶。"""
        self._forward(sample)
        now = sample["scene_status"]["used_time"]
        speed = sample["main_vehicle"].get("speed", 0.)
        occupied = self._front(source or sample, observation, now)
        recent = now-self.last_near <= 1.2
        # 顶推时轮速可能接近零而车身持续倒退。只在前方确有近车的上下文中接管。
        pushed = (self.forward is not None and self.forward < -.60
                  and self.forward < speed-.75)
        if pushed and (recent or self.reason):
            self.reason = "pushed"
        elif not self.reason and recent and occupied is False and abs(speed) < .35:
            self.reason = "vehicle_lost"
        if self.reason:
            # 至少两张独立的前视图，且期间纵向位移与底盘回显恢复一致。
            if (occupied or self.forward is None or self.forward < -.18
                    or (self.front_ground is not None and not .50 <= self.front_ground <= 1.)
                    or abs(self.forward-speed) > .45 or now-self.last_front > .65):
                self.clear_since = None
            elif occupied is False:
                if self.clear_since is None:
                    self.clear_since = self.last_front
                elif self.last_front-self.clear_since >= .35:
                    self.reason = self.clear_since = self.near_id = None
                    self.last_near = -math.inf
        return self.reason

    def diagnostics(self):
        return dict(near_reason=self.reason, front_ground_ratio=self.front_ground,
                    gnss_forward_mps=None if self.forward is None else round(self.forward, 3))
