"""丁字路口通行（附件一 2.17）入口。修改顶部参数，然后直接运行此文件。"""

import logging
import sys

from junction.controller import JunctionSettings

MODE = "metacar"                  # demo：离线演示；metacar：连接本机仿真端
CRUISE_SPEED_KMH = 20.0           # 无阻碍时的巡航速度
JUNCTION_SPEED_KMH = 12.0         # 距路口和转弯时的最高车速
FINISH_DECEL_MPS2 = 0.7           # 终点降速区的规划减速度
FINISH_ZONE_M = 0.0               # 0：按巡航速度自动取最小安全降速区
STOP_MARGIN_M = 0.10              # 与 JunctionSettings 的默认余量一致
SCENE_TIME_LIMIT_S = 200.0        # 规则 2.17 的时限
LOG_INTERVAL_S = 0.5              # 平台模式下状态日志的间隔，单位为仿真秒

LANE_WIDTH_M = 3.5                # 道路数据不可用时的车道宽度
YIELD_OFFSET_M = 5.0              # 让行停车线在转弯起点之前的位置
YIELD_ACTIVATION_M = 15.0         # 距让行线该距离内才因冲突停车
YIELD_HORIZON_S = 10.0            # 冲突预测时间窗
TRAINING_SPEED_CAP_KMH = 17.2     # 训练端持续限速实测值
MIN_FINISH_ZONE_M = 18.0          # 低速巡航时的最小降速区


def finish_zone_m() -> float:
    """按巡航速度计算最小安全降速区，避免进入降速区时目标车速跳变。"""
    if FINISH_ZONE_M > 0.0:
        return FINISH_ZONE_M
    required = (CRUISE_SPEED_KMH / 3.6) ** 2 / (2.0 * FINISH_DECEL_MPS2) \
        + STOP_MARGIN_M
    return max(MIN_FINISH_ZONE_M, required + 0.5)


def main() -> int:
    if CRUISE_SPEED_KMH > TRAINING_SPEED_CAP_KMH:
        logging.warning(
            "目标 %.1f km/h 高于训练端实测持续限速 %.1f km/h，油门可能长期饱和；"
            "时间允许时建议降低巡航速度。",
            CRUISE_SPEED_KMH, TRAINING_SPEED_CAP_KMH,
        )

    settings = JunctionSettings(
        cruise_speed_kmh=CRUISE_SPEED_KMH,
        junction_speed_kmh=JUNCTION_SPEED_KMH,
        finish_decel_mps2=FINISH_DECEL_MPS2,
        finish_zone_m=finish_zone_m(),
        stop_margin_m=STOP_MARGIN_M,
        time_limit_s=SCENE_TIME_LIMIT_S,
        lane_width_m=LANE_WIDTH_M,
        yield_offset_m=YIELD_OFFSET_M,
        yield_activation_m=YIELD_ACTIVATION_M,
        yield_horizon_s=YIELD_HORIZON_S,
    )

    if MODE == "demo":
        from junction.demo import run_demo

        return run_demo(settings)

    if MODE == "metacar":
        from junction.metacar_runner import run_metacar

        run_metacar(settings, LOG_INTERVAL_S)
        return 0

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
