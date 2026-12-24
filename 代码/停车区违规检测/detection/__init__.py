"""停车区检测的时序状态、违规判定及提交对象。"""

from .result import make_payload, score
from .tracking import Tracker
from .violation import classify

__all__ = ["Tracker", "classify", "make_payload", "score"]
