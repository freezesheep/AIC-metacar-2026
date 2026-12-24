"""车辆跟随（附件一 2.3）入口。修改顶部参数，然后直接运行此文件。"""

import logging
import sys

from follow_control.controller import FollowSettings

MODE = "metacar"                  # demo：离线演示；metacar：连接本机仿真端
TARGET_SPEED_KMH = 16.0           # 无前车/间距充足时的巡航速度
DESIRED_GAP_M = 8.0               # 目标车身净距，评分下限为 5 m，留 3 m 余量
MIN_GAP_M = 5.0                   # 评分要求的最小间隔
SCENE_TIME_LIMIT_S = 100.0        # 单项时限；平台下发更短时限时从其规定
LOG_INTERVAL_S = 0.5              # 平台模式下状态日志的间隔，单位为仿真秒


def main() -> int:
    settings = FollowSettings(
        cruise_speed_kmh=TARGET_SPEED_KMH,
        desired_bumper_gap_m=DESIRED_GAP_M,
        min_bumper_gap_m=MIN_GAP_M,
        time_limit_s=SCENE_TIME_LIMIT_S,
    )

    if MODE == "demo":
        from follow_control.demo import run_demo

        return run_demo(settings)

    if MODE == "metacar":
        from follow_control.metacar_runner import run_metacar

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
