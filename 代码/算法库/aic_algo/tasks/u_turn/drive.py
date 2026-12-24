"""兼容层：复用统一纵向踏板控制（launch 预设，平路起步 + 低速滚动提速）。"""

from ...core.bend_drive import BendPedalTracker


class PedalTracker(BendPedalTracker):
    """按本任务起步日志标定静止油门和低速上限。"""

    START_THROTTLE = 0.0044
    MAX_START_THROTTLE = 0.0056
    LOW_SPEED_THROTTLE_FLOOR = 0.0032
    LOW_SPEED_THROTTLE_MAX = 0.0043
