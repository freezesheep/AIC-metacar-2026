"""车辆紧急停止（附件一 2.4）入口。修改顶部参数，然后直接运行此文件。"""

import logging
import sys

from emergency_stop.controller import EmergencyStopSettings

MODE = "metacar"                  # demo：离线演示；metacar：连接本机仿真端
TARGET_SPEED_KMH = 16           # 跟随巡航速度
FOLLOW_CENTER_GAP_M = 12.0        # 行驶中的目标中心距，给前车急停留余量
STOP_CENTER_GAP_M = 5.0           # 评分要求：距前车中心 5 m
STOP_MARGIN_M = 0.05              # 多留 5 cm，避免贴碰
SCENE_TIME_LIMIT_S = 100.0        # 单项时限；平台下发更短时限时从其规定
LOG_INTERVAL_S = 0.5              # 平台模式下状态日志的间隔，单位为仿真秒


def main() -> int:
    settings = EmergencyStopSettings(
        cruise_speed_kmh=TARGET_SPEED_KMH,
        follow_center_gap_m=FOLLOW_CENTER_GAP_M,
        stop_center_gap_m=STOP_CENTER_GAP_M,
        stop_margin_m=STOP_MARGIN_M,
        time_limit_s=SCENE_TIME_LIMIT_S,
    )

    if MODE == "demo":
        from emergency_stop.demo import run_demo

        return run_demo(settings)

    if MODE == "metacar":
        from emergency_stop.metacar_runner import run_metacar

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
