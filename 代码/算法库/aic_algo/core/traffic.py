"""交通车的速度回显和世界坐标位移校验。速度单位均为 m/s。"""

import math


MAX_TRAFFIC_SPEED_MPS = 45.0


def reliable_velocity(vx: float, vy: float,
                      estimate: tuple[float, float] | None) -> tuple[float, float]:
    """只用同一条轨迹的近期差分纠正回显，保留真实的侧向运动。"""
    speed = math.hypot(vx, vy)
    valid = speed <= MAX_TRAFFIC_SPEED_MPS
    if estimate is not None:
        measured = math.hypot(*estimate)
        # 容许帧间时差和位置量化。速率相近但方向错误同样会破坏相遇时间预测。
        deviation = math.hypot(vx - estimate[0], vy - estimate[1])
        if measured <= MAX_TRAFFIC_SPEED_MPS and (
                not valid or speed < 0.1 or deviation > max(1.0, 0.30 * measured)):
            return estimate
    return (vx, vy) if valid else (0.0, 0.0)
