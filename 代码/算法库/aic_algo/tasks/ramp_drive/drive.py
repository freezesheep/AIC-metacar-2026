"""匝道纵向控制，限幅低速补油并沿用带速跟踪。"""

from ...core.longitudinal import CalibratedLaunchPedalTracker, ForwardPedalTracker


class PedalTracker(CalibratedLaunchPedalTracker, ForwardPedalTracker):
    START_THROTTLE = 0.0044
    MAX_START_THROTTLE = 0.0060
    LOW_SPEED_THROTTLE_FLOOR = 0.0036
    LOW_SPEED_THROTTLE_MAX = 0.0048
    # 仅在起步斜坡结束、车速落后且实测加速度不足时启用公共滚动恢复。
    recovery_rise_per_s = 0.024
