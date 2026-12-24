"""默认连接任务 1 训练端。修改顶部参数后直接运行。"""

import argparse
import logging

from launch import LaunchSettings

MODE = "metacar"                 # metacar：训练端，demo：离线模型
TARGET_SPEED_KMH = 16.0         # 平台旧日志的稳定车速约为 17.2 km/h
TRACK_ACCEL_MPS2 = 0.85         # 进入速度跟踪后的规划加速度
TRACK_JERK_MPS3 = 1.10          # 速度跟踪时加速度指令的最大变化率
PROBE_START = 0.0040            # 任务 1 的低冲击起步踏板
PROBE_FIRST_DWELL_S = 3.0       # 等待第一档响应。0.004 固定油门实测约 2.3 s 首动
PROBE_STEP = 0.00025            # 静止探测每级增加的油门比例
PROBE_LIMIT = 0.0105            # 起步探测油门上限，0.0105 代表 1.05%
ROLLING_THROTTLE = 0.00465      # 首动后低速加油斜坡到达的踏板值
ROLLING_RISE_PER_S = 0.00045    # 首动后每秒增加的油门比例


def main() -> int:
    parser = argparse.ArgumentParser(description="AiC 任务 1 平顺起步")
    parser.add_argument("--demo", action="store_true", help="运行离线模型")
    args = parser.parse_args()
    if not 0.0 < TARGET_SPEED_KMH < 60.0:
        raise ValueError("目标车速应大于 0 且低于 60 km/h。")
    settings = LaunchSettings(
        acceleration_mps2=TRACK_ACCEL_MPS2, jerk_mps3=TRACK_JERK_MPS3,
        probe_start=PROBE_START, probe_first_dwell_s=PROBE_FIRST_DWELL_S,
        probe_step=PROBE_STEP, probe_limit=PROBE_LIMIT, rolling_throttle=ROLLING_THROTTLE,
        rolling_rise_per_s=ROLLING_RISE_PER_S,
    )
    cruise_mps = TARGET_SPEED_KMH / 3.6
    if args.demo or MODE == "demo":
        from demo import run_demo

        return run_demo(cruise_mps, settings)
    if MODE == "metacar":
        from platform_run import run_platform

        return run_platform(cruise_mps, settings)
    raise ValueError("MODE 应为 metacar 或 demo。")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        logging.info("已停止运行。")
        raise SystemExit(130)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        logging.error("%s", exc)
        raise SystemExit(1)
