"""左侧车道超车（附件一 2.14）入口。修改顶部参数，然后直接运行此文件。"""

import logging
import sys

from overtake.controller import OvertakeSettings

MODE = "metacar"                  # demo：离线演示；metacar：连接本机仿真端
CRUISE_SPEED_KMH = 20.0           # 无前车阻碍时的巡航速度
FINISH_DECEL_MPS2 = 0.7           # 终点降速区的规划减速度
FINISH_ZONE_M = 0.0               # 0：按巡航速度自动取最小安全降速区
STOP_MARGIN_M = 0.10              # 与 OvertakeSettings 的默认余量一致
SCENE_TIME_LIMIT_S = 200.0        # 规则 2.14 的时限；训练端显示的 60 s 不作为超时依据
LOG_INTERVAL_S = 0.5              # 平台模式下状态日志的间隔，单位为仿真秒

LANE_WIDTH_M = 3.5                # 平台道路数据不可用时的车道宽度
LANE_CHANGE_LENGTH_M = 20.0       # 一次超车横移的纵向距离
TRIGGER_CENTER_GAP_M = 32.0       # 与前车中心距小于该值时考虑超车
PASS_CLEARANCE_M = 6.0            # 超越前车后车身净距达到该值时返回原车道
RETURN_START_CENTER_GAP_M = 1.5   # 终点前至少领先前车中心该距离就强制回移
MIN_RETURN_LENGTH_M = 3.5         # 回移段最短纵向距离；短场景按剩余距离压缩
TRAINING_SPEED_CAP_KMH = 25.0     # 训练端部分场景实测车速约 17.2 km/h，不是硬上限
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
            "目标 %.1f km/h 高于训练端常见车速上限 %.1f km/h，油门可能长期饱和；"
            "时间允许时建议降低巡航速度。",
            CRUISE_SPEED_KMH, TRAINING_SPEED_CAP_KMH,
        )

    settings = OvertakeSettings(
        cruise_speed_kmh=CRUISE_SPEED_KMH,
        finish_decel_mps2=FINISH_DECEL_MPS2,
        finish_zone_m=finish_zone_m(),
        time_limit_s=SCENE_TIME_LIMIT_S,
        lane_width_m=LANE_WIDTH_M,
        lane_change_length_m=LANE_CHANGE_LENGTH_M,
        trigger_center_gap_m=TRIGGER_CENTER_GAP_M,
        pass_clearance_m=PASS_CLEARANCE_M,
        return_start_center_gap_m=RETURN_START_CENTER_GAP_M,
        min_return_length_m=MIN_RETURN_LENGTH_M,
    )

    if MODE == "demo":
        from overtake.demo import run_demo

        return run_demo(settings)

    if MODE == "metacar":
        from overtake.metacar_runner import run_metacar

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
