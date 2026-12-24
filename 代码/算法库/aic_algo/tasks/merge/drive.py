"""车辆汇入的静止起步和低速滚动控制。"""

from ...core.longitudinal import ProgressLaunchPedalTracker


class PedalTracker(ProgressLaunchPedalTracker):
    LOW_SPEED_THROTTLE_MAX = 0.0052
