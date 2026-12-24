"""车辆停止（附件一 2.2）入口。修改顶部参数，然后直接运行此文件。"""

import logging
import sys

from stop_control.controller import StopSettings

MODE = "metacar"                  # demo：离线演示；metacar：连接本机仿真端
TARGET_SPEED_KMH = 16.0            # 巡航速度；训练端实测有约 17 km/h 的物理上限，留余量
PLANNING_ACCEL_MPS2 = 1         # 起步/巡航加速度，评分要求 |a| ≤ 5 m/s²
PLANNING_DECEL_MPS2 = 1.0          # 接近停止线的规划减速度
STOP_MARGIN_M = 0.02               # 目标速度在距停止线该距离处归零
HOLD_TIME_S = 5.0                  # 评分要求停稳保持 5 s
SCENE_TIME_LIMIT_S = 100.0         # 单项时限；平台下发更短时限时从其规定
LOG_INTERVAL_S = 0.5               # 平台模式下状态日志的间隔，单位为仿真秒


def main() -> int:
    settings = StopSettings(
        cruise_speed_kmh=TARGET_SPEED_KMH,
        accel_mps2=PLANNING_ACCEL_MPS2,
        decel_mps2=PLANNING_DECEL_MPS2,
        stop_margin_m=STOP_MARGIN_M,
        hold_time_s=HOLD_TIME_S,
        time_limit_s=SCENE_TIME_LIMIT_S,
    )

    if MODE == "demo":
        from stop_control.demo import run_demo

        return run_demo(settings)

    if MODE == "metacar":
        from stop_control.metacar_runner import run_metacar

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
