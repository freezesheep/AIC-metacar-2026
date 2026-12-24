"""兼容层：复用统一纵向踏板控制（signal 预设）。"""

from ...core.longitudinal import SignalPedalTracker


class PedalTracker(SignalPedalTracker):
    """任务原有接口保持不变；调参由统一核心的预设提供。"""
