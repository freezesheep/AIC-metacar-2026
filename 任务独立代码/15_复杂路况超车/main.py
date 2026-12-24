"""复杂路况超车（附件一 2.15）入口。修改顶部参数，然后直接运行此文件。"""

import logging
import sys

from complex_overtake.controller import ComplexOvertakeSettings

MODE = "metacar"                  # demo：离线演示；metacar：连接本机仿真端
CRUISE_SPEED_KMH = 20.0           # 无前车阻碍时的巡航速度
FINISH_DECEL_MPS2 = 0.7           # 终点降速区的规划减速度
FINISH_ZONE_M = 0.0               # 0：按巡航速度自动取最小安全降速区
STOP_MARGIN_M = 0.10              # 与 ComplexOvertakeSettings 的默认余量一致
SCENE_TIME_LIMIT_S = 200.0        # 规则 2.15 的时限
LOG_INTERVAL_S = 0.5              # 平台模式下状态日志的间隔，单位为仿真秒

LANE_WIDTH_M = 3.5                # 道路数据不可用时的车道宽度和兜底横移量
MAX_LEFT_LANES = 3                # 最多从起点车道向左跨越几条车道
LANE_CHANGE_LENGTH_M = 32.0       # 跨两条车道时的横移长度；平台模式按车道数重算
TRIGGER_CENTER_GAP_M = 55.0       # 同车道前车中心距小于该值时考虑超车
LOW_LANE_PASS_GAP_M = 12.0        # 低速车道内距其他车辆小于该值就限速
MIN_OVERTAKE_REMAINING_M = 110.0  # 剩余距离不足时不开始跨车道超车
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

    settings = ComplexOvertakeSettings(
        cruise_speed_kmh=CRUISE_SPEED_KMH,
        finish_decel_mps2=FINISH_DECEL_MPS2,
        finish_zone_m=finish_zone_m(),
        time_limit_s=SCENE_TIME_LIMIT_S,
        lane_width_m=LANE_WIDTH_M,
        max_left_lanes=MAX_LEFT_LANES,
        lane_change_length_m=LANE_CHANGE_LENGTH_M,
        trigger_center_gap_m=TRIGGER_CENTER_GAP_M,
        low_lane_pass_gap_m=LOW_LANE_PASS_GAP_M,
        min_overtake_remaining_m=MIN_OVERTAKE_REMAINING_M,
    )

    if MODE == "demo":
        from complex_overtake.demo import run_demo

        return run_demo(settings)

    if MODE == "metacar":
        from complex_overtake.metacar_runner import run_metacar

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
