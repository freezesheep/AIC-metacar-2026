"""车辆直行入口。修改顶部参数，然后直接运行此文件。"""

import logging
import sys

from straight_drive.controller import DriveSettings

MODE = "metacar"                  # demo：离线演示；metacar：连接仿真端
TARGET_SPEED_KMH = 28.8        # 巡航目标速度，默认远低于 60 km/h
SCENE_TIME_LIMIT_S = 100.0     # 直行单项时限，平台下发更短时限时从其规定
LOG_INTERVAL_S = 0.1          # 平台模式下状态输出的间隔


def main() -> int:
    settings = DriveSettings(
        target_speed_kmh=TARGET_SPEED_KMH,
        time_limit_s=SCENE_TIME_LIMIT_S,
    )

    if MODE == "demo":
        from straight_drive.demo import run_demo

        return run_demo(settings)

    if MODE == "metacar":
        from straight_drive.metacar_runner import run_metacar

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
