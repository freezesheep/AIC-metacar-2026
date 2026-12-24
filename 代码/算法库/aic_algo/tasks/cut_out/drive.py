"""复用平路静止起步和低速滚动控制。"""

from ...core.longitudinal import ProgressLaunchPedalTracker


class PedalTracker(ProgressLaunchPedalTracker):
    MAX_START_THROTTLE = 0.0064
    LOW_SPEED_THROTTLE_MAX = 0.0064
