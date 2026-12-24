"""直角转弯（附件一 2.5）入口。修改顶部参数，然后直接运行此文件。"""

import logging
import sys

from right_turn.controller import TurnSettings

MODE = "metacar"                  # demo：离线演示；metacar：连接本机仿真端
CRUISE_SPEED_KMH = 12.0           # 直线段巡航速度，远低于 60 km/h 限速
TURN_RADIUS_M = 3.0               # 赛题的直角转弯半径，仅用于路线缺失时的兜底
SCENE_TIME_LIMIT_S = 100.0        # 单项时限；平台下发更短时限时从其规定
LOG_INTERVAL_S = 0.5              # 平台模式下状态日志的间隔，单位为仿真秒


def main() -> int:
    settings = TurnSettings(
        cruise_speed_kmh=CRUISE_SPEED_KMH,
        time_limit_s=SCENE_TIME_LIMIT_S,
    )

    if MODE == "demo":
        from right_turn.demo import run_demo

        return run_demo(settings, TURN_RADIUS_M)

    if MODE == "metacar":
        from right_turn.metacar_runner import run_metacar

        run_metacar(settings, TURN_RADIUS_M, LOG_INTERVAL_S)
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
