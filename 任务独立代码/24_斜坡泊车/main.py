"""任务 24 入口。运行参数集中在这里，离线模式无需 MetaCar。"""

import argparse
import logging
import os
import sys

from controller import Settings

MODE = "metacar"             # metacar / diagnostic / demo / control
CRUISE_SPEED_KMH = 12.0
REVERSE_SPEED_KMH = 2.5
SCENE_TIME_LIMIT_S = 200.0
THROTTLE_GAIN_INIT = 160.0    # 有效加速度／单位踏板，行驶时适应回显
BRAKE_GAIN_INIT = 40.0
WHEELBASE_M = 2.70
MAX_WHEEL_ANGLE_RAD = 0.70
LOG_INTERVAL_S = 0.50


def _configure_stdio():
    """Windows 控制台默认 GBK，日志和演示里的 m/s² 需要 UTF-8 输出。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError, ValueError):
            pass


def main(argv=None):
    _configure_stdio()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser(description="AiC 任务 24　斜坡泊车")
    modes = ("metacar", "diagnostic", "demo", "control")
    default = "diagnostic" if os.getenv("AIC_DIAG") == "1" else os.getenv("AIC_MODE", MODE)
    parser.add_argument("mode", nargs="?", choices=modes, default=default,
                        help="平台、静态诊断、完整演示或纵向控制验收")
    args = parser.parse_args(argv)
    if args.mode not in modes:
        parser.error(f"AIC_MODE 无效：{args.mode}")
    settings = Settings(CRUISE_SPEED_KMH, REVERSE_SPEED_KMH, SCENE_TIME_LIMIT_S,
                        THROTTLE_GAIN_INIT, BRAKE_GAIN_INIT)
    if args.mode == "control":
        import unittest
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName("test_control"))
        return 0 if result.wasSuccessful() else 1
    if args.mode == "demo":
        from demo import run_demo
        return run_demo(settings)
    try:
        from metacar_runner import run_metacar
        return run_metacar(settings, WHEELBASE_M, MAX_WHEEL_ANGLE_RAD, args.mode == "diagnostic", LOG_INTERVAL_S)
    except (ImportError, OSError, ValueError) as exc:
        logging.error("MetaCar 运行中止：%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
