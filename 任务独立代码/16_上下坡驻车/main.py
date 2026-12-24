"""任务 16 上下坡驻车。修改顶部参数后直接运行。"""

import logging
import sys

MODE = "metacar"       # metacar 连接训练端，demo 离线验证两种坡向
CRUISE_SPEED_KMH = 14.0


def main(mode=MODE):
    if mode == "demo":
        from hill_parking.demo import run_demo
        return run_demo(CRUISE_SPEED_KMH)
    if mode == "metacar":
        from hill_parking.runner import run_metacar
        return run_metacar(CRUISE_SPEED_KMH)
    raise ValueError("模式应为 metacar 或 demo")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if len(sys.argv) > 2:
            raise ValueError("用法为 python main.py [metacar|demo]")
        sys.exit(main(sys.argv[1] if sys.argv[1:] else MODE))
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        logging.error("%s", exc)
        sys.exit(1)
