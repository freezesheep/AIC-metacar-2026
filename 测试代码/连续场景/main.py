"""AIC 连续场景入口：一个主循环里按 sub_scene_name 调度各任务算法。"""

import argparse
import logging
import os
import sys

MODE = "metacar"          # metacar：连接平台；demo：离线连续场景
LOG_INTERVAL_S = 0.5
# 连续场景统一巡航目标（km/h）。None 表示沿用各任务默认的 12~20 km/h；
# 填 6~59 时写入 cruise_speed_kmh / target_speed_kmh，并按任务规划减速度
# 扩大终点降速区。连续场景元素比单项长得多，17 km/h 跑不完 600 m 级的
# 连续转弯（约需 138 s），建议 25~40；弯道曲率仍由各任务自动降速。
CRUISE_SPEED_KMH = 18


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError, ValueError):
            pass


def main(argv=None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(description="AiC 连续场景调度")
    modes = ("metacar", "demo")
    parser.add_argument(
        "mode", nargs="?", choices=modes,
        default=os.getenv("AIC_MODE", MODE),
        help="metacar：连接平台；demo：离线演示",
    )
    parser.add_argument(
        "--speed", type=float, default=CRUISE_SPEED_KMH,
        help="连续场景巡航目标 km/h（6~59）；不填则沿用各任务默认值",
    )
    args = parser.parse_args(argv)

    if args.mode == "demo":
        from continuous.demo import run_demo

        return run_demo(args.speed)

    from continuous.runner import run_metacar

    run_metacar(None, LOG_INTERVAL_S, args.speed)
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
