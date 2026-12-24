"""按仿真时间决定侧视路障和车辆检测的最短间隔。"""

import math

from metacar import ObstacleType
from shapely import Point

import config
from navigation.map_builder import CAR_TYPES, ROAD_USER_TYPES


def _near(pose, tracks):
    """直接复用规划器缓存的轮廓，包含护栏两端、多镜头观测范围和测距误差。"""
    if not tracks:
        return False
    center = Point(pose[:2])
    return any(o.shape.dwithin(center, config.SIDE_NEAR_M) for o in tracks)


def _near_sdk(pose, car, objects):
    # 只作提频判据，用外接圆快速筛查，平台车位和自车不能让两路侧视一直高速刷新。
    for obj in objects:
        if obj.type.value in CAR_TYPES:
            if obj.id == car.id:
                continue
        elif obj.type != ObstacleType.ROAD_OBSTACLE and obj.type.value not in ROAD_USER_TYPES:
            continue
        reach = config.SIDE_NEAR_M + .5 * math.hypot(obj.length, obj.width)
        if math.hypot(obj.pos_x - pose[0], obj.pos_y - pose[1]) <= reach:
            return True
    return False


class SideRate:
    """两路共用侧视频率。前视堵塞优先降频，短时回正或丢帧时保持原模式。"""

    def __init__(self):
        self.previous = None
        self.fast_until = self.busy_until = -math.inf
        self.reason = self.fast_reason = "cruise"

    def update(self, t, pose, car, tracks, vehicles, objects=()):
        yaw = pose[2]
        turning = abs(car.steering) >= .10
        if self.previous is not None:
            stamp, old_yaw = self.previous
            dt = t - stamp
            if dt < 0:
                self.fast_until = self.busy_until = -math.inf
            elif .001 <= dt <= .5:
                sweep = abs(math.remainder(yaw - old_yaw, math.tau))
                turning |= sweep >= math.radians(5.) * dt
        self.previous = t, yaw
        if turning or _near(pose, tracks) or _near_sdk(pose, car, objects):
            self.fast_reason = "turn" if turning else "near"
            self.fast_until = t + config.SIDE_RATE_HOLD_S
        if vehicles is not None and vehicles.overloaded(t):
            self.busy_until = t + config.SIDE_RATE_HOLD_S

        if t < self.busy_until:
            self.reason, period = "busy", config.SIDE_BUSY_PERIOD_S
        elif t < self.fast_until:
            self.reason, period = self.fast_reason, config.SIDE_FAST_PERIOD_S
        else:
            self.reason, period = "cruise", config.SIDE_VIEW_PERIOD_S
        if vehicles is not None:
            vehicles.side_period = period
        return period
