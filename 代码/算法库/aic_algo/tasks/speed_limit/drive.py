"""兼容层：复用统一纵向踏板控制（launch 预设，平路起步 + 低速滚动提速）。"""

from ...core.longitudinal import LaunchPedalTracker


class PedalTracker(LaunchPedalTracker):
    """任务原有接口保持不变；调参由统一核心的 launch 预设提供。"""
