"""供依赖外圈站距、弯道或闭环接缝的离线回归使用。"""
from unittest.mock import patch

from patrol import begin_loop


def begin_perimeter(static, msg, images):
    # 仅关闭内部候选生成，仍经过正式选路、净空检查和控制器初始化。
    with patch("navigation.coverage._sweeps", return_value=()):
        return begin_loop(static, msg, images)


def begin_reference_sweep(static, msg, images):
    """复现旧记录经过 y=-6 的三段扫查，锁定回放所用站距和横穿冲突位置。"""
    def reference(span):
        if span > 45.:
            yield 3, -3., (span-4.)/2.

    with patch("navigation.coverage._lanes", reference), \
            patch("navigation.coverage._corridors", return_value=()):
        return begin_loop(static, msg, images)
