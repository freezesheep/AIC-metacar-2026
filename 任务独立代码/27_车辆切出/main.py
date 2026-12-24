"""车辆切出（附件一 2.27）入口。可传 metacar/demo，或直接修改 MODE。"""

import argparse
import logging
import os
import sys

from cut_out.controller import CutOutSettings

MODE = "metacar"                  # demo：离线演示；metacar：连接本机仿真端
CRUISE_SPEED_KMH = 20.0           # 主路巡航速度；切出段由曲率前视自动降速
FINISH_DECEL_MPS2 = 0.7           # 终点降速区的规划减速度
FINISH_ZONE_M = 0.0               # 0：按巡航速度自动取最小安全降速区
STOP_MARGIN_M = 0.10              # 与 CutOutSettings 的默认余量一致
SCENE_TIME_LIMIT_S = 200.0        # 规则 2.27 的时限；训练端显示的 60 s 不作为超时依据
LOG_INTERVAL_S = 0.5              # 平台模式下状态日志的间隔，单位为仿真秒

TRAINING_SPEED_CAP_KMH = 25.0     # 训练端部分场景实测车速约 17.2 km/h，不是硬上限
MIN_FINISH_ZONE_M = 18.0          # 低速巡航时的最小降速区


def finish_zone_m() -> float:
    """按巡航速度计算最小安全降速区，避免进入降速区时目标车速跳变。

    要求 ``finish_zone >= v_cruise²/(2·a) + 余量``；否则进入降速区时
    包络速度已低于巡航速度，目标车速会阶跃下降并触发一次急刹。
    """
    if FINISH_ZONE_M > 0.0:
        return FINISH_ZONE_M
    required = (CRUISE_SPEED_KMH / 3.6) ** 2 / (2.0 * FINISH_DECEL_MPS2) \
        + STOP_MARGIN_M
    return max(MIN_FINISH_ZONE_M, required + 0.5)


def _configure_stdio() -> None:
    """Windows 控制台默认 GBK，日志里的 m/s² 和中文需要 UTF-8 输出。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError, ValueError):
            pass


def main(argv=None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(description="AiC 任务 27　车辆切出")
    modes = ("metacar", "demo")
    parser.add_argument(
        "mode", nargs="?", choices=modes,
        default=os.getenv("AIC_MODE", MODE),
        help="metacar：连接平台；demo：离线演示",
    )
    args = parser.parse_args(argv)
    if args.mode not in modes:
        parser.error(f"AIC_MODE 无效：{args.mode}")
    mode = args.mode

    if CRUISE_SPEED_KMH > TRAINING_SPEED_CAP_KMH:
        logging.warning(
            "目标 %.1f km/h 高于训练端常见车速上限 %.1f km/h，油门可能长期饱和；"
            "时间允许时建议降低巡航速度。",
            CRUISE_SPEED_KMH, TRAINING_SPEED_CAP_KMH,
        )

    settings = CutOutSettings(
        cruise_speed_kmh=CRUISE_SPEED_KMH,
        finish_decel_mps2=FINISH_DECEL_MPS2,
        finish_zone_m=finish_zone_m(),
        time_limit_s=SCENE_TIME_LIMIT_S,
    )

    if mode == "demo":
        from cut_out.demo import run_demo

        return run_demo(settings)

    from cut_out.metacar_runner import run_metacar

    run_metacar(settings, LOG_INTERVAL_S)
    return 0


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
