"""兼容层：复用统一纵向踏板控制（launch 预设，平路起步 + 低速滚动提速）。"""

from ...core.longitudinal import CalibratedLaunchPedalTracker


class PedalTracker(CalibratedLaunchPedalTracker):
    """按本任务起步日志标定静止油门和低速上限。"""

    START_THROTTLE = 0.0044
    MAX_START_THROTTLE = 0.0056
    LOW_SPEED_THROTTLE_FLOOR = 0.0032
    # 连续场景 1 首段已经前移时，等待 0.35 m/s 会让车辆维持首动油门数秒。
    # 首动卸力、位移和加速度稳定条件满足后，交给按实测速差补油的滚动控制。
    HANDOFF_SPEED_MPS = 0.16
    LOW_SPEED_THROTTLE_MAX = 0.0048
    LOW_SPEED_RISE_PER_S = 0.0024
    ROLLING_THROTTLE_GAIN = 0.0012
    ROLLING_RESPONSE_WINDOW_S = 0.24
