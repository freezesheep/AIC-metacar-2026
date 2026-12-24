"""限速行驶（附件一 2.9）入口。修改顶部参数，然后直接运行此文件。"""

import logging
import sys

from speed_limit.controller import SpeedLimitSettings

MODE = "metacar"                  # demo：离线演示；metacar：连接本机仿真端
INITIAL_SPEED_KMH = 25           # 尚未观测到限速牌时的保守目标车速
SIGN_DEFAULT_KMH = 10.0           # 看到限速牌但解析不到数值时使用的保守限速
SPEED_MARGIN_KMH = 1.0            # 目标车速比限速牌低至少 1 km/h
SCENE_TIME_LIMIT_S = 200.0        # 单项时限；平台下发更短时限时从其规定
LOG_INTERVAL_S = 0.5              # 平台模式下状态日志的间隔，单位为仿真秒


def main() -> int:
    settings = SpeedLimitSettings(
        initial_speed_kmh=INITIAL_SPEED_KMH,
        sign_default_kmh=SIGN_DEFAULT_KMH,
        speed_margin_kmh=SPEED_MARGIN_KMH,
        time_limit_s=SCENE_TIME_LIMIT_S,
    )

    if MODE == "demo":
        from speed_limit.demo import run_demo

        return run_demo(settings)

    if MODE == "metacar":
        from speed_limit.metacar_runner import run_metacar

        run_metacar(settings, LOG_INTERVAL_S)
        return 0

    raise ValueError(f"MODE 应为 demo 或 metacar，当前为 {MODE!r}。")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        logging.info("已停止运行。")
        sys.exit(130)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        logging.error("%s", exc)
        sys.exit(1)
