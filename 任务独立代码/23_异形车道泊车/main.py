"""异形车道泊车（附件一 2.23）入口。修改顶部参数，然后直接运行此文件。

PyCharm 运行配置：
- 「23 异形车道泊车」直接运行本文件连接平台；
- 「23 异形车道泊车（离线演示）」通过环境变量 ``AIC_MODE=demo`` 运行
  离线演示，不需要改 ``MODE``。
"""

import logging
import os
import sys

from angled_parking.controller import AngledParkingSettings

# 环境变量优先，便于 PyCharm 用两个运行配置切换平台/离线；未设置时按
# 下面的默认值运行。
MODE = os.environ.get("AIC_MODE", "metacar")  # demo：离线演示；metacar：连接本机仿真端
DIAGNOSTIC_ONLY = os.environ.get("AIC_DIAG", "0") == "1"  # 只打印静态道路/边界/车位数据，不动车
ENTRY_MODE = "auto"               # auto/forward/reverse；斜列车位通常自动选正向
CRUISE_SPEED_KMH = 15.0           # 车道巡航速度
PARK_SPEED_KMH = 2.5              # 入库段最高车速
ARC_RADIUS_M = 4.5                # 首选圆弧半径
STAGE_TOLERANCE_M = 0.30          # 距转弯起点该距离内进入圆弧
HOLD_TIME_S = 5.0                 # 评分要求的驻车保持时间
HOLD_BRAKE = 1.0                  # 驻车保持制动力（挂驻车挡）
SLOT_LONG_M = 5.5                 # 车位长边默认值
SLOT_SHORT_M = 2.5                # 车位短边默认值
BLINKER_DISTANCE_M = 30.0         # 距入库点该距离内打开对应转向灯
SCENE_TIME_LIMIT_S = 200.0        # 规则 2.23 的时限
LOG_INTERVAL_S = 0.5              # 平台模式下状态日志的间隔，单位为仿真秒
TRAINING_SPEED_CAP_KMH = 17.2     # 训练端持续限速实测值


def main() -> int:
    if CRUISE_SPEED_KMH > TRAINING_SPEED_CAP_KMH:
        logging.warning(
            "目标 %.1f km/h 高于训练端实测持续限速 %.1f km/h，油门可能长期饱和；"
            "时间允许时建议降低巡航速度。",
            CRUISE_SPEED_KMH, TRAINING_SPEED_CAP_KMH,
        )

    settings = AngledParkingSettings(
        entry_mode=ENTRY_MODE,
        cruise_speed_kmh=CRUISE_SPEED_KMH,
        park_speed_kmh=PARK_SPEED_KMH,
        arc_radius_m=ARC_RADIUS_M,
        stage_tolerance_m=STAGE_TOLERANCE_M,
        hold_time_s=HOLD_TIME_S,
        hold_brake=HOLD_BRAKE,
        slot_long_m=SLOT_LONG_M,
        slot_short_m=SLOT_SHORT_M,
        blinker_distance_m=BLINKER_DISTANCE_M,
        time_limit_s=SCENE_TIME_LIMIT_S,
    )

    if MODE == "demo":
        from angled_parking.demo import run_demo

        return run_demo(settings)

    if MODE == "metacar":
        from angled_parking.metacar_runner import run_metacar

        return run_metacar(
            settings, LOG_INTERVAL_S, diagnostic=DIAGNOSTIC_ONLY
        )

    raise ValueError(f"MODE 应为 demo 或 metacar，当前为 {MODE!r}。")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        logging.info("已停止运行。")
        sys.exit(130)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        logging.error("%s", exc)
        sys.exit(1)
