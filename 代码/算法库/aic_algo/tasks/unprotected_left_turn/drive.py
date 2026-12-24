"""复用平路静止起步和低速滚动控制。"""

from ...core.longitudinal import SignalTurnPedalTracker


class PedalTracker(SignalTurnPedalTracker):
    START_THROTTLE = 0.0042
    MAX_START_THROTTLE = 0.0056
    # 放行后确认稳定前移，再把踏板交给按实速反馈的滚动控制。
    HANDOFF_SPEED_MPS = 0.16
    START_PROBE_WAIT_S = 0.55
    LOW_SPEED_THROTTLE_FLOOR = 0.0036
    LOW_SPEED_THROTTLE_MAX = 0.0050
    LOW_SPEED_RISE_PER_S = 0.0028
    ROLLING_THROTTLE_GAIN = 0.0012
    ROLLING_RESPONSE_WINDOW_S = 0.24
